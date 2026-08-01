#!/usr/bin/env python3
"""
env.py -- SDNRoutingEnv, the offline-training DQN environment
(config: episode.mode=offline_replay). Ties together:
    rl/path_precompute.py     -- k candidate paths per (src,dst) switch pair
    rl/state_builder.py       -- state vector (shared with live serving)
    rl/reward.py              -- reward (shared with live serving)
    rl/link_state_simulator.py -- training-time network proxy

Episode structure (config/rl_config.yaml `episode`):
    reset()  -> pick a new episode seed, reset link_state_simulator, sample
                the first flow (src_switch, dst_switch, traffic_class,
                classifier_confidence) to route
    step(a)  -> a in [0, k_paths-1] selects one of the CURRENT flow's
                candidate paths; reward computed against that path's metrics;
                link_state_simulator applies the flow's demand and advances
                dynamics one step; a new flow is sampled for the next state;
                episode ends after `episode.steps_per_episode` decisions

Traffic-class distribution per episode is uniform over the canonical class
list by default (config: episode.flow_arrival_classes_distribution) -- see
docs/rl_design.md Section 4 for why uniform (not traffic-mix-weighted) is
the deliberate choice for TRAINING even though real deployment traffic mix
is uneven: uniform sampling guarantees the agent sees enough episodes of
rare-but-important classes (voip, dns) to learn their distinct reward
shaping, rather than being dominated by whatever's most common live.

`classifier_confidence` during offline training defaults to SIMULATED
(config: episode.confidence_source="simulated", distribution parameters in
episode.simulated_confidence -- see `_sample_simulated_confidence`) since
there isn't always a real classifier log available to train against. Every
info dict this env returns from reset()/step() carries an explicit
`confidence_source` field so downstream logs/checkpoints/reports can never
silently present results "trained against simulated confidence" as if they
were measured on real classifier output.

episode.confidence_source="replayed" resamples real classifier confidences
from results/logs/online_predictions.csv (written by
online_classifier/serving_api.py's _log_prediction) instead of simulating
them -- see `_load_replayed_confidence` / `_sample_replayed_confidence`.
This IS supported, but still gated on real data volume: __init__ raises
immediately (rather than silently falling back to simulation) if
"replayed" is configured before that log holds at least
episode.replayed_confidence.min_total_samples real rows -- as of this
codebase online_predictions.csv holds only 3 synthetic-test rows, so
"replayed" cannot be used until the log is populated from real captures.
Per traffic class, replay draws from that class's own logged confidences
once it has episode.replayed_confidence.min_samples_per_class samples;
below that (including zero), it falls back to the pooled cross-class
distribution (config: replayed_confidence.fallback_when_class_missing) and
tags the flow's confidence_source "replayed_global_fallback" instead of
"replayed" so a fallback draw is never mistaken for a real per-class
measurement downstream -- see `_validate_confidence_source`.
"""
import csv
import json
import random
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from state_builder import build_state, state_dim, canonical_traffic_classes
from reward import compute_reward
from link_state_simulator import LinkStateSimulator
from path_precompute import load_precomputed_paths

try:
    import gymnasium as gym
    from gymnasium import spaces
    _GYMNASIUM_AVAILABLE = True
except ImportError:
    _GYMNASIUM_AVAILABLE = False
    # Minimal fallback base class so this module and its logic are testable
    # in environments without gymnasium installed (e.g. this dev sandbox).
    # Real training MUST use gymnasium (add to requirements.txt) -- this
    # fallback exists for unit-testing rl/env.py's decision logic only.
    class gym:
        class Env:
            pass


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


class SDNRoutingEnv(gym.Env):
    def __init__(self, topo_config_path="config/topology_config.yaml",
                 rl_config_path="config/rl_config.yaml",
                 traffic_config_path="config/traffic_config.yaml",
                 cache_path_override=None, cutoff_hops_override=None):
        """cache_path_override / cutoff_hops_override: PART OF THE PROBLEM-3
        FIX (multi-topology generalization support, see
        docs/generalization_design.md and config/topology_variants.yaml).
        rl_config.yaml stays the SINGLE canonical source of DQN
        hyperparameters, reward weights, and the state/action contract for
        EVERY topology (per this module's design principle -- one
        implementation, not a drifting copy per topology); only the
        per-topology candidate-path cache location and precompute cutoff
        need to vary, since those are properties of the topology's own size/
        diameter, not of the DQN. Both default to None, which reproduces the
        exact previous behavior (cache_path/cutoff read only from
        rl_config.yaml) for every existing single-topology caller
        (rl/train_dqn.py, rl/compare_dqn_vs_dijkstra.py, rl/agent_server.py's
        own separate load_precomputed_paths call all still work unmodified)."""
        self.rl_cfg = load_yaml(rl_config_path)
        self.topo_cfg = load_yaml(topo_config_path)
        self.traffic_config_path = traffic_config_path
        self.class_list = canonical_traffic_classes(traffic_config_path)
        self.k_paths = self.rl_cfg["paths"]["k_paths"]
        self.min_confidence = self.rl_cfg["reward"]["min_confidence"]

        # FIX (methodological gap flagged in docs/rl_design.md Section 5.3 /
        # Section 8 item 2): classifier_confidence source is now an explicit,
        # validated config choice instead of an invisible hard-coded
        # distribution -- see module docstring and
        # config/rl_config.yaml's episode.confidence_source.
        episode_cfg = self.rl_cfg["episode"]
        self.confidence_source = episode_cfg.get("confidence_source", "simulated")
        self._sim_conf_cfg = episode_cfg.get("simulated_confidence", {})
        self._replay_conf_cfg = episode_cfg.get("replayed_confidence", {})
        # Populated by _load_replayed_confidence() only when
        # confidence_source="replayed" -- left empty/unused otherwise so the
        # default "simulated" path never touches the filesystem for this.
        self._replay_pool_per_class = {}
        self._replay_pool_global = []
        self._replay_fallback = self._replay_conf_cfg.get("fallback_when_class_missing", "global_pool")
        self._validate_confidence_source()

        cache_path = Path(cache_path_override) if cache_path_override else Path(self.rl_cfg["paths"]["cache_path"])
        if not cache_path.exists():
            raise FileNotFoundError(
                f"{cache_path} not found -- run `python3 rl/path_precompute.py` "
                f"(with --out-path/--cutoff-hops matching this topology, if this "
                f"is not the default topology) first."
            )
        # FIX (silent drift): validates the cache's stamped config
        # fingerprint against the CURRENT topo/rl config instead of trusting
        # a bare json.load() -- see path_precompute.load_precomputed_paths.
        self.all_paths = load_precomputed_paths(cache_path, topo_config_path, rl_config_path,
                                                  cutoff_hops_override=cutoff_hops_override)
        self.switch_pairs = [tuple(map(int, k.split("-"))) for k, v in self.all_paths.items()
                              if len(v) == self.k_paths]
        if not self.switch_pairs:
            raise RuntimeError("No switch pairs have the full k_paths candidate set -- "
                                "re-run rl/path_precompute.py or lower k_paths in rl_config.yaml.")

        self.sim = LinkStateSimulator(topo_config_path, rl_config_path)

        dim = state_dim(len(self.class_list), self.k_paths)
        if _GYMNASIUM_AVAILABLE:
            self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(dim,), dtype="float32")
            self.action_space = spaces.Discrete(self.k_paths)
        self._state_dim = dim

        self.steps_per_episode = self.rl_cfg["episode"]["steps_per_episode"]
        self._episode_step = 0
        self._rng = random.Random(self.rl_cfg["episode"]["seed_base"])
        self._current_flow = None

    # ------------------------------------------------------------------ #
    def _validate_confidence_source(self):
        """Fail loudly on an unsupported/misconfigured confidence_source
        instead of silently training on a proxy the caller didn't ask for.

        "replayed" IS implemented (_load_replayed_confidence /
        _sample_replayed_confidence below), but still refuses to run until
        results/logs/online_predictions.csv holds at least
        replayed_confidence.min_total_samples real rows -- as of this
        codebase that log holds only 3 synthetic-test rows, nowhere near
        enough to resample classifier confidences from responsibly (see
        docs/rl_design.md Section 8 item 2). Raising here means a config
        edit alone can never silently switch a training run onto a
        too-small/unrepresentative real sample, and can never silently fall
        back to simulation without the caller noticing."""
        if self.confidence_source == "simulated":
            dist = self._sim_conf_cfg.get("distribution", "triangular")
            if dist != "triangular":
                raise ValueError(
                    f"[env] episode.simulated_confidence.distribution="
                    f"{dist!r} is not implemented (only 'triangular' is "
                    f"supported). Add support in _sample_simulated_confidence "
                    f"before using it, or set it back to 'triangular'."
                )
        elif self.confidence_source == "replayed":
            fallback = self._replay_conf_cfg.get("fallback_when_class_missing", "global_pool")
            if fallback not in ("global_pool", "error"):
                raise ValueError(
                    f"[env] episode.replayed_confidence.fallback_when_class_missing="
                    f"{fallback!r} is not recognized (expected 'global_pool' or 'error')."
                )
            # Loads and validates volume up front (not lazily on first
            # _sample_flow) so a misconfigured/undersized log is caught at
            # construction time, same fail-fast contract as the cache_path
            # / precomputed_paths checks above.
            self._load_replayed_confidence()
        else:
            raise ValueError(
                f"[env] episode.confidence_source={self.confidence_source!r} "
                f"is not recognized (expected 'simulated' or 'replayed')."
            )

    def _load_replayed_confidence(self):
        """Load real classifier confidences from
        results/logs/online_predictions.csv (config:
        episode.replayed_confidence.log_path), written by
        online_classifier/serving_api.py's _log_prediction, and group them
        by predicted_label so _sample_replayed_confidence can resample a
        REAL measured confidence for a flow of a given traffic_class instead
        of drawing from the synthetic triangular distribution.

        Fails loudly (does not silently fall back to "simulated") if:
          - log_path doesn't exist yet, or
          - it has fewer than replayed_confidence.min_total_samples valid
            rows total -- e.g. the 3 synthetic-test rows shipped in this
            repo, which are nowhere near enough to resample from.
        This is the same "the data doesn't exist yet, so refuse rather than
        fabricate" guard the previous, unimplemented "replayed" branch used
        -- now applied to actual per-class pool construction instead of
        blocking the feature outright."""
        cfg = self._replay_conf_cfg
        log_path = Path(cfg.get("log_path", "results/logs/online_predictions.csv"))
        if not log_path.exists():
            raise FileNotFoundError(
                f"[env] episode.confidence_source='replayed' is configured, but "
                f"{log_path} does not exist. Run the live classifier serving "
                f"stack (online_classifier/serving_api.py) against real or "
                f"replayed traffic first to populate it, or set "
                f"episode.confidence_source back to 'simulated'."
            )

        by_class = {c: [] for c in self.class_list}
        pooled = []
        total_rows = 0
        with open(log_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    conf = float(row["confidence"])
                except (KeyError, TypeError, ValueError):
                    continue  # skip malformed/blank rows rather than crash on them
                if not (0.0 <= conf <= 1.0):
                    continue
                total_rows += 1
                pooled.append(conf)
                label = row.get("predicted_label", "")
                if label in by_class:
                    by_class[label].append(conf)

        min_total = cfg.get("min_total_samples", 100)
        if total_rows < min_total:
            raise NotImplementedError(
                f"[env] episode.confidence_source='replayed' is configured, but "
                f"{log_path} only has {total_rows} valid confidence row(s), below "
                f"episode.replayed_confidence.min_total_samples={min_total}. This "
                f"env refuses to silently fall back to 'simulated' or resample "
                f"from too small a real sample -- either set "
                f"episode.confidence_source back to 'simulated' in "
                f"config/rl_config.yaml, or populate {log_path} from real "
                f"captures until it has enough rows."
            )

        min_per_class = cfg.get("min_samples_per_class", 30)
        self._replay_pool_per_class = {c: vals for c, vals in by_class.items()
                                        if len(vals) >= min_per_class}
        self._replay_pool_global = pooled
        self._replay_fallback = cfg.get("fallback_when_class_missing", "global_pool")

        missing = [c for c in self.class_list if c not in self._replay_pool_per_class]
        if missing and self._replay_fallback == "error":
            raise RuntimeError(
                f"[env] episode.confidence_source='replayed' with "
                f"fallback_when_class_missing='error': class(es) "
                f"{missing} have fewer than min_samples_per_class="
                f"{min_per_class} real rows in {log_path}. Populate more "
                f"real captures for those classes, lower "
                f"min_samples_per_class, or set fallback_when_class_missing "
                f"to 'global_pool'."
            )

    def _sample_replayed_confidence(self, traffic_class: str):
        """Real classifier confidence for offline training, resampled from
        results/logs/online_predictions.csv -- see module docstring and
        _load_replayed_confidence. Returns (confidence, source_tag) where
        source_tag is "replayed" when drawn from that class's own real
        samples, or "replayed_global_fallback" when the class didn't have
        enough real samples and the pooled cross-class distribution was
        used instead -- callers must use this tag as the flow's
        confidence_source, never hard-code "replayed", so a fallback draw
        can never be mistaken for a real per-class measurement downstream."""
        pool = self._replay_pool_per_class.get(traffic_class)
        if pool:
            return self._rng.choice(pool), "replayed"
        # _validate_confidence_source already enforced fallback == "global_pool"
        # whenever a class is missing (fallback == "error" would have raised
        # at construction time), so self._replay_pool_global is guaranteed
        # non-empty here (min_total_samples was already checked >= 1 row).
        return self._rng.choice(self._replay_pool_global), "replayed_global_fallback"

    def _sample_simulated_confidence(self) -> float:
        """Simulated classifier confidence for offline training -- see
        module docstring. Distribution shape/parameters now come from
        config/rl_config.yaml's episode.simulated_confidence (previously a
        hard-coded triangular(0, 1, 0.85) with no config visibility).
        Skewed toward high confidence by default since a reasonably-trained
        classifier should usually be confident; occasional low-confidence
        draws let the agent practice the default_weights fallback path
        (reward.min_confidence) too."""
        low = self._sim_conf_cfg.get("low", 0.0)
        high = self._sim_conf_cfg.get("high", 1.0)
        mode = self._sim_conf_cfg.get("mode", 0.85)
        return min(1.0, max(0.0, self._rng.triangular(low, high, mode)))

    def _sample_flow(self):
        src, dst = self._rng.choice(self.switch_pairs)
        traffic_class = self._rng.choice(self.class_list)
        # confidence_source is validated in __init__ -- both "simulated" and
        # "replayed" are supported. The per-flow confidence_source tag comes
        # from the sampler itself (not just self.confidence_source) so a
        # replayed-but-fallback-pooled draw is tagged
        # "replayed_global_fallback" rather than being indistinguishable
        # from a real per-class "replayed" measurement.
        if self.confidence_source == "simulated":
            confidence = self._sample_simulated_confidence()
            confidence_source = "simulated"
        elif self.confidence_source == "replayed":
            confidence, confidence_source = self._sample_replayed_confidence(traffic_class)
        else:  # pragma: no cover -- unreachable, _validate_confidence_source
               # already raised in __init__ for any other value
            raise AssertionError(
                f"unreachable: confidence_source={self.confidence_source!r}"
            )
        candidate_paths = self.all_paths[f"{src}-{dst}"]
        return {"src": src, "dst": dst, "traffic_class": traffic_class,
                "confidence": confidence,
                "confidence_source": confidence_source,
                "candidate_paths": candidate_paths}

    def _observe(self):
        flow = self._current_flow
        link_metrics = self.sim.get_link_metrics()
        return build_state(flow["candidate_paths"], link_metrics, flow["traffic_class"],
                            flow["confidence"], self.class_list, self.min_confidence,
                            k_paths=self.k_paths)

    # ------------------------------------------------------------------ #
    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng = random.Random(seed)
        # FIX (Problem-3 congestion-diversity gap, see
        # rl/link_state_simulator.py's reset() docstring for the full
        # before/after): pass the SAME seed through so the congestion-
        # injection trajectory actually varies per episode seed instead of
        # being frozen to whatever the simulator's construction-time default
        # (seed=0) produced. Passing None when seed is None preserves the
        # exact previous behavior for any caller that resets without a seed.
        self.sim.reset(seed=seed)
        self._episode_step = 0
        self._current_flow = self._sample_flow()
        obs = self._observe()
        info = {"src": self._current_flow["src"], "dst": self._current_flow["dst"],
                "traffic_class": self._current_flow["traffic_class"],
                "confidence_source": self._current_flow["confidence_source"]}
        return obs, info

    def step(self, action: int):
        flow = self._current_flow
        candidate_paths = flow["candidate_paths"]
        raw_action = int(action)
        # FIX (methodological gap found in review, round 2): the previous
        # handling here logged a one-time warning and then STILL executed
        # the step by silently remapping the invalid action via
        # `% len(candidate_paths)` -- so an action_space/candidate_paths
        # mismatch (e.g. k_paths in rl_config.yaml changed after
        # path_precompute.py was last run, or a stale checkpoint loaded
        # with a different action_dim -- see rl/dqn_agent.py's
        # DoubleDQNAgent.load()) still produced a transition on a WRONG
        # path index that looked like normal training/evaluation data.
        # After the first occurrence, the warning was even suppressed
        # (`_warned_bad_action`), so training could run to completion
        # entirely on corrupted action->path assignments with no visible
        # trace in logs/CSVs.
        #
        # This is the same "fail loudly instead of silently corrupting
        # data" principle already applied elsewhere in this project (see
        # rl/dqn_agent.py::DoubleDQNAgent.load_full's comment: "Buffer
        # capacity mismatch must fail loudly ... not silently corrupt
        # data"). An out-of-range action here means the caller's
        # action-space assumption disagrees with this env's actual
        # candidate_paths for the current flow -- there is no path index
        # step() can pick on the caller's behalf without fabricating data,
        # so this now raises immediately instead of continuing the episode
        # on a remapped/incorrect index.
        if not (0 <= raw_action < len(candidate_paths)):
            raise ValueError(
                f"[env] Invalid action {raw_action} for {len(candidate_paths)} "
                f"candidate paths (k_paths={self.k_paths}) on flow "
                f"{flow['src']}->{flow['dst']}. This indicates an action_space/"
                f"candidate_paths mismatch (e.g. a stale rl/precomputed_paths.json, "
                f"config/rl_config.yaml's paths.k_paths changed since the last "
                f"path_precompute.py run, or an agent/checkpoint trained with a "
                f"different action_dim). Refusing to remap this action via modulo, "
                f"since doing so would silently route the flow along a path the "
                f"caller never actually selected and corrupt training/evaluation "
                f"data without any visible trace."
            )
        action = raw_action
        chosen_path = candidate_paths[action]

        result = compute_reward(chosen_path, candidate_paths, self.sim.get_link_metrics(),
                                 flow["traffic_class"], flow["confidence"], self.rl_cfg)
        reward = result["reward"]

        self.sim.route_flow(chosen_path, flow["traffic_class"])
        self.sim.step_dynamics()

        self._episode_step += 1
        terminated = False
        truncated = self._episode_step >= self.steps_per_episode

        info = {"chosen_path": chosen_path, "reward_components": result["components"],
                "src": flow["src"], "dst": flow["dst"], "traffic_class": flow["traffic_class"],
                "confidence": flow["confidence"],
                "confidence_source": flow["confidence_source"]}

        if not (terminated or truncated):
            self._current_flow = self._sample_flow()
            obs = self._observe()
        else:
            obs = self._observe()  # last valid obs; caller should reset next

        return obs, reward, terminated, truncated, info

    def render(self):
        flow = self._current_flow
        print(f"[step {self._episode_step}] {flow['src']}->{flow['dst']} "
              f"class={flow['traffic_class']} conf={flow['confidence']:.2f} "
              f"(confidence_source={flow['confidence_source']})")
