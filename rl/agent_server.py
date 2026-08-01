#!/usr/bin/env python3
"""
agent_server.py -- the live routing-decision REST service Ryu calls into
(config/rl_config.yaml `ryu_integration`), same separate-process design as
online_classifier/serving_api.py and for the same reason: Ryu's event loop
must not block on inference.

POLICY IS PLUGGABLE ON PURPOSE. This file defines the `Policy` interface
and ships THREE policies: RandomPolicy and ShortestHopPolicy (baselines,
useful for A/B comparison and as a fallback), and DQNPolicy, which loads a
trained checkpoint (`DQNPolicy(checkpoint_path, class_list, min_confidence, k_paths)`,
see its class docstring below) and is what's actually selected via
config/rl_config.yaml `ryu_integration.policy` once a checkpoint exists
from rl/train_dqn.py. All three implement the same
`select_action(state) -> int` method, so swapping which one is active is a
config change, not a rewrite of this file, Ryu's integration code, or the
request/response contract below.

BUG FIX (review finding #10): this docstring previously said DQNPolicy
"doesn't exist yet" ("ships two placeholder policies... because the
trained DQN doesn't exist yet"), directly contradicted by the fully
implemented DQNPolicy class a few dozen lines below in this same file --
misleading to anyone reading the module docstring first, which is usually
the first thing a new reader does.

ONLINE TRAINING (online-training-plan.md): a FOURTH policy, `dqn_live`
(--policy dqn_live), is also available. Unlike DQNPolicy (frozen weights,
inference only), `dqn_live` wraps a full rl/dqn_agent.py::DoubleDQNAgent
that keeps learning after it's deployed: it holds state across requests
(this server becomes a stateful process, not a stateless `QNetwork.load()`-
per-request wrapper), runs training in a background thread so gradient
steps never block /route, and exposes GET/POST /mode across THREE modes
(see LiveDQNPolicy for details):
  - "train": Mininet-generated traffic. Explore + learn on 100% of flows.
  - "test": Mininet. Greedy, frozen weights, 100% of flows -- clean A/B
    measurement against Dijkstra.
  - "production": a real (or real-company-simulating) network. Explore +
    learn, but ONLY on a `traffic_rollout` percentage of flows (config
    online_training.traffic_rollout) -- the rest go straight to Dijkstra.
    A circuit breaker can auto-pause production (STATE["production_paused"])
    without leaving production mode -- see /feedback, /mode.

Contract (config: ryu_integration.decision_endpoint = "/route"):
    POST /route
    {
      "src_switch": 3, "dst_switch": 8,
      "traffic_class": "video", "classifier_confidence": 0.91,
      "link_metrics": { "1-4": {"bandwidth_mbps":..., "delay_ms":...,
                                  "loss_percent":..., "jitter_ms":...,
                                  "utilization":...}, ... }
    }
    -> { "action": 1, "path": [3, 2, 1, 4, 5, 8], "policy_used": "...",
         "decision_latency_ms": 4.2 }

`link_metrics` is supplied BY Ryu (from its own live port/queue stats poll,
ryu_app/stats_and_forwarding.py), not fetched by this server -- keeps this
service network-topology-agnostic and trivially testable (see
tests/test_rl_env_validation.py's use of synthetic link_metrics).
"""
import argparse
import csv
import json
import os
import queue
import random
import threading
import time
import uuid
from collections import deque, OrderedDict
from pathlib import Path

import numpy as np
import yaml
from flask import Flask, request, jsonify

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from state_builder import build_state, canonical_traffic_classes, state_dim as compute_state_dim
from reward import compute_reward
from q_network import QNetwork
from path_precompute import load_precomputed_paths
from dqn_agent import DoubleDQNAgent

app = Flask(__name__)
STATE = {}
# Guards STATE["live_agent"] (numpy weight updates + PER buffer) against the
# Flask dev server's threaded request handling racing the background
# trainer/feedback-worker threads, and STATE["pending_decisions"] against
# /route inserting, /feedback popping, and _cleanup_pending_decisions
# iterating it concurrently (threaded=True means these really do run on
# different OS threads at once).
# BUG FIX (review finding): this comment used to claim pending_decisions was
# already guarded by LOCK when NONE of its three mutation sites actually
# took it -- purely accidental thread-safety (relying on the GIL making each
# individual dict op atomic) until _cleanup_pending_decisions's .items()
# iteration could still race a concurrent insert/pop into a
# "RuntimeError: dictionary changed size during iteration". All three sites
# now explicitly take LOCK (see /route, /feedback, _cleanup_pending_decisions).
LOCK = threading.RLock()


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


class Policy:
    """Interface every routing policy implements. select_action receives the
    RAW decision context (not just the state vector) so simple baseline
    policies (ShortestHopPolicy) don't need to reason about the state
    encoding at all, while a DQNPolicy would build the state via
    state_builder.build_state() internally and run it through its network."""
    def select_action(self, src, dst, candidate_paths, traffic_class,
                       confidence, link_metrics) -> int:
        raise NotImplementedError


class ShortestHopPolicy(Policy):
    """Placeholder / fallback: always picks candidate 0, which
    rl/path_precompute.py ranks by config/rl_config.yaml's
    paths.ranking_weight -- set to "delay_ms" (FIX: baseline/live-routing
    methodology mismatch) so candidate 0 is the same delay-weighted
    shortest path as ryu_app/stats_and_forwarding.py::shortest_path(), the
    live controller's real Dijkstra. This IS the Dijkstra baseline,
    usable as agent_server's default so Ryu integration is testable
    end-to-end before any DQN is trained."""
    def select_action(self, src, dst, candidate_paths, traffic_class,
                       confidence, link_metrics) -> int:
        return 0


class RandomPolicy(Policy):
    """Placeholder for exploration testing -- NOT used as the fallback
    (ShortestHopPolicy is, since it's at least a sane baseline)."""
    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def select_action(self, src, dst, candidate_paths, traffic_class,
                       confidence, link_metrics) -> int:
        return self.rng.randint(0, len(candidate_paths) - 1)


class DQNPolicy(Policy):
    """Wraps a trained rl/dqn_agent.py::DoubleDQNAgent checkpoint (Phase 4).
    Loads ONLY the online network (rl/q_network.py::QNetwork.load) -- the
    target network is a training-time-only construct, irrelevant for
    inference/serving. Builds the state via the SAME
    rl/state_builder.py::build_state used during training (Phase 3's
    "one shared module" discipline) -- but sharing the function alone
    does NOT guarantee a matching state length if the number of candidate
    paths passed in differs between train and serve time (REVIEW FIX,
    finding #1: this docstring previously claimed such a mismatch was
    impossible, which was wrong -- see build_state's own docstring for the
    real fix). Both this policy and LiveDQNPolicy now pass k_paths through
    to build_state explicitly so the emitted vector is always padded/
    truncated to the trained network's expected dimension, closing that
    gap for real.

    Acts GREEDILY (epsilon=0, argmax over Q-values) -- exploration noise has
    no place in a deployed/live-tested policy; epsilon-greedy exploration is
    a training-only concern of DoubleDQNAgent, not of this serving wrapper.
    """
    def __init__(self, checkpoint_path: str, class_list: list, min_confidence: float,
                 k_paths: int):
        self.net = QNetwork.load(checkpoint_path)
        self.class_list = class_list
        self.min_confidence = min_confidence
        # REVIEW FIX (finding #1): k_paths is threaded through to build_state
        # so the live state vector is always padded/truncated to the same
        # fixed length the network was trained on, even when
        # STATE["all_paths"] hands back fewer than k_paths candidates for a
        # given switch pair (undersized precompute, or a live topology
        # change) -- see state_builder.build_state's docstring.
        self.k_paths = k_paths
        print(f"[agent_server] DQNPolicy loaded from {checkpoint_path} "
              f"(state_dim={self.net.state_dim}, action_dim={self.net.action_dim})")

    def select_action(self, src, dst, candidate_paths, traffic_class,
                       confidence, link_metrics) -> int:
        state = build_state(candidate_paths, link_metrics, traffic_class,
                             confidence, self.class_list, self.min_confidence,
                             k_paths=self.k_paths)
        q_values = self.net.forward(state)
        action = int(np.argmax(q_values[0]))
        # Defensive clamp: candidate_paths may have fewer than k_paths entries
        # for a switch pair near the cutoff (shouldn't happen post-Phase-3
        # validation -- all 132 pairs got exactly k=3 -- but a live topology
        # change could reduce that, and silently indexing out of range is
        # worse than clamping with a loud warning).
        if action >= len(candidate_paths):
            print(f"[agent_server] WARNING: DQN selected action {action} but "
                  f"only {len(candidate_paths)} candidate(s) exist for {src}-{dst}; "
                  f"clamping to last candidate.")
            action = len(candidate_paths) - 1
        return action


class LiveDQNPolicy:
    """The online-training-plan.md policy: NOT a `Policy` subclass on
    purpose -- select_action's fixed 5-arg signature has nowhere to return
    the state vector and decision_id a live transition needs later, so
    /route special-cases this policy instead of forcing that through the
    shared interface. Wraps a full rl/dqn_agent.py::DoubleDQNAgent (online
    net + target net + PER buffer + epsilon), not just QNetwork, because
    unlike DQNPolicy this one keeps learning after it's deployed.

    Three modes now (STATE["mode"], see /mode endpoint) -- split per the
    user's explicit architecture, replacing the earlier train/test-only
    design:
      - "train": Mininet-generated traffic/scripts. epsilon-greedy
        exploration + learning, 100% of decisions go through the DQN --
        no rollout gating, since Mininet traffic carries no real cost.
      - "test": Mininet, greedy (epsilon=0), no remember()/train_step() --
        weights frozen, 100% DQN, for clean A/B measurement vs Dijkstra.
      - "production": a real (or real-company-simulating) network.
        epsilon-greedy exploration + learning STILL happen (per explicit
        decision -- production is not frozen), but ONLY on the sampled
        `traffic_rollout` percentage of flows (see /route); the rest are
        served by ShortestHopPolicy directly, no exploration risk. The
        circuit breaker and rollout ramp-up/pullback
        (_maybe_adjust_rollout_and_breaker) apply ONLY in this mode --
        Mininet train/test never touch rollout_percent or get auto-paused.
        A tripped breaker sets STATE["production_paused"] (forces greedy +
        stops learning + pulls rollout back) WITHOUT leaving "production"
        mode -- unlike the old design, which used to jump to "test".
    """
    def __init__(self, agent: DoubleDQNAgent, online_cfg: dict, class_list: list,
                 min_confidence: float, k_paths: int):
        self.agent = agent
        self.cfg = online_cfg
        self.class_list = class_list
        self.min_confidence = min_confidence
        # REVIEW FIX (finding #1): see DQNPolicy.__init__ / build_state's
        # docstring -- same train/serve state-length fix applies to the
        # online live-training policy.
        self.k_paths = k_paths

    def effective_epsilon(self, traffic_class: str) -> float:
        eps = self.agent.epsilon
        if traffic_class in self.cfg.get("sensitive_classes", []):
            eps = min(eps, self.cfg.get("sensitive_epsilon_cap", eps))
        return eps

    def decide(self, candidate_paths, link_metrics, traffic_class, confidence):
        """Returns (action, state_vector). Caller (the /route handler) owns
        stashing state_vector + action into STATE["pending_decisions"] --
        this method only knows how to think, not how to remember requests.

        greedy iff mode=="test" OR production_paused is set (breaker-tripped
        production) -- "train" and a healthy "production" both explore."""
        state = build_state(candidate_paths, link_metrics, traffic_class,
                             confidence, self.class_list, self.min_confidence,
                             k_paths=self.k_paths)
        greedy = (STATE["mode"] == "test") or STATE.get("production_paused", False)
        with LOCK:
            if not greedy:
                eps = self.effective_epsilon(traffic_class)
                if self.agent._rng.random() < eps:
                    action = int(self.agent._rng.integers(0, len(candidate_paths)))
                else:
                    q_values = self.agent.online_net.forward(np.asarray(state, dtype=np.float64))
                    action = int(np.argmax(q_values[0]))
                self.agent.env_step_count += 1
                frac = min(1.0, self.agent.env_step_count / self.cfg["epsilon_live_decay_steps"])
                self.agent.epsilon = (self.cfg["epsilon_live_start"]
                                       + frac * (self.cfg["epsilon_live_end"] - self.cfg["epsilon_live_start"]))
            else:
                q_values = self.agent.online_net.forward(np.asarray(state, dtype=np.float64))
                action = int(np.argmax(q_values[0]))
        if action >= len(candidate_paths):
            action = len(candidate_paths) - 1
        return action, state


def _trainer_loop():
    """Background thread (Step 1 of the plan): keeps calling
    live_agent.train_step() so gradient computation never sits on the
    /route request path (which decision_timeout_ms bounds tightly) or on
    the /feedback request path (which Ryu's feedback_loop.py also doesn't
    want to block on). Simply idles when there's nothing to train on yet
    (buffer under min_buffer_size), when mode == 'test', or when
    production has been auto-paused by the circuit breaker."""
    while True:
        live = STATE.get("live_agent")
        if live is None:
            time.sleep(1.0)
            continue
        if STATE.get("mode") not in ("train", "production") or STATE.get("production_paused", False):
            time.sleep(0.5)
            continue
        with LOCK:
            loss = live.train_step()
        if loss is None:
            time.sleep(0.2)
            continue
        STATE["train_steps_since_checkpoint"] = STATE.get("train_steps_since_checkpoint", 0) + 1
        every = STATE["online_cfg"].get("checkpoint_every_train_steps", 500)
        if STATE["train_steps_since_checkpoint"] >= every:
            _checkpoint_live_agent()
            STATE["train_steps_since_checkpoint"] = 0


def _checkpoint_live_agent():
    """Rotates the previous live checkpoint to *_prev before overwriting
    (plan step 5.3: always keep a way back to the last-known-good live
    checkpoint if online learning degrades performance).

    TRUE PAIR ATOMICITY (fixes review finding: per-file rename was atomic
    for EACH of online.npz/target.npz individually, but not for the PAIR --
    a crash between the two renames could leave live_latest as online=new +
    target=old, a mismatched/invalid checkpoint). Fix: the new online+target
    pair is written together into its own fresh, immutable version directory
    (ckpt_dir/versions/v<ts>/) that nothing points to yet -- a crash while
    writing it just leaves an orphaned, harmless directory. Only once BOTH
    files in that directory are confirmed written does `live_latest` get
    atomically repointed to it via a single symlink rename (os.replace on a
    symlink is one atomic syscall on POSIX -- there is no partial/mismatched
    state the pair can be caught in, unlike two independent file renames).
    `live_prev` is repointed the same way, to whatever `live_latest` pointed
    to just before. DoubleDQNAgent.load()/save() are untouched -- they just
    see live_latest/live_prev as directories (transparently resolved through
    the symlink) containing a `live_online.npz`/`live_target.npz` pair, same
    as before this fix.
    """
    live = STATE.get("live_agent")
    if live is None:
        return
    ckpt_dir = Path(STATE["online_cfg"].get("checkpoint_dir", "results/models_rl/live"))
    versions_dir = ckpt_dir / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)

    version_name = f"v{int(time.time() * 1000)}"
    version_dir = versions_dir / version_name
    version_dir.mkdir(parents=True, exist_ok=False)
    prefix = version_dir / "live"

    with LOCK:
        # TRAINING-RESUME FIX: save_training_state=True also writes
        # live_meta.json (epsilon/train_step_count/env_step_count) and
        # live_buffer.npz (full PrioritizedReplayBuffer incl. PER
        # priorities), so a later warm-start via load_full() below can
        # resume mid-training instead of restarting exploration and the
        # replay buffer from scratch on every process restart.
        live.save(str(prefix), save_training_state=True)  # writes version_dir/live_online.npz,
        # live_target.npz, live_meta.json, live_buffer.npz

    for suffix in ("_online.npz", "_target.npz"):
        if not Path(f"{prefix}{suffix}").exists():
            print(f"[agent_server] WARNING: checkpoint save did not produce "
                  f"{prefix}{suffix}; leaving {version_dir} orphaned and "
                  f"live_latest untouched to avoid losing the last good checkpoint.")
            return

    latest_link = ckpt_dir / "live_latest"
    prev_link = ckpt_dir / "live_prev"

    if latest_link.is_symlink():
        # Repoint live_prev to whatever live_latest pointed to, atomically,
        # BEFORE we move live_latest itself -- same tmp-then-replace pattern,
        # just for a symlink instead of a regular file.
        old_target = os.readlink(latest_link)
        tmp_prev = ckpt_dir / "live_prev.tmp_link"
        if tmp_prev.exists() or tmp_prev.is_symlink():
            tmp_prev.unlink()
        os.symlink(old_target, tmp_prev)
        os.replace(tmp_prev, prev_link)  # atomic

    tmp_latest = ckpt_dir / "live_latest.tmp_link"
    if tmp_latest.exists() or tmp_latest.is_symlink():
        tmp_latest.unlink()
    os.symlink(Path("versions") / version_name, tmp_latest)  # relative symlink
    os.replace(tmp_latest, latest_link)  # atomic -- the ONE moment live_latest changes

    print(f"[agent_server] live checkpoint saved to {latest_link} -> {version_name} "
          f"(train_step_count={live.train_step_count}, epsilon={live.epsilon:.4f})")

    # Best-effort cleanup: keep only the versions live_latest/live_prev
    # actually point to; a failure here must never affect the swap above.
    try:
        keep = set()
        for link in (latest_link, prev_link):
            if link.is_symlink():
                keep.add(Path(os.readlink(link)).name)
        for d in versions_dir.iterdir():
            if d.is_dir() and d.name not in keep:
                for f in d.iterdir():
                    f.unlink()
                d.rmdir()
    except OSError as e:
        print(f"[agent_server] WARNING: old checkpoint version cleanup failed "
              f"(harmless, just wastes disk): {e}")


def _resolve_checkpoint_prefix(path: str) -> str:
    """A checkpoint path may be either:
      - the OLD/offline scheme: a flat file PREFIX (e.g.
        "results/models_rl/dqn_ep500") where f"{prefix}_online.npz" exists
        directly -- used as-is.
      - the NEW live-checkpoint scheme (_checkpoint_live_agent): a
        DIRECTORY (e.g. ".../live/live_latest", a symlink into
        versions/vN/, transparently resolved by the filesystem) containing
        a live_online.npz/live_target.npz pair -- needs "/live" appended to
        become a valid DoubleDQNAgent.load() prefix.
    Centralizing this here means callers (load_state's warm-start, any
    future script wanting to warm-start from a live-learned checkpoint)
    don't need to know which scheme produced a given path."""
    if Path(path).is_dir():
        return str(Path(path) / "live")
    return path


def _cleanup_pending_decisions():
    """LOCK FIX (review finding): with threaded=True, /route (inserts) and
    /feedback (pops) run concurrently on different request threads against
    the SAME STATE["pending_decisions"] dict. Iterating .items() here while
    another thread inserts/pops concurrently can raise "RuntimeError:
    dictionary changed size during iteration" -- the LOCK docstring already
    claimed this dict was protected; it wasn't. Now it actually is, matching
    every other mutation site (/route's insert, /feedback's pop, below)."""
    ttl = STATE["online_cfg"].get("decision_ttl_sec", 30)
    now = time.time()
    with LOCK:
        pending = STATE["pending_decisions"]
        expired = [did for did, d in pending.items() if now - d["timestamp"] > ttl]
        for did in expired:
            pending.pop(did, None)


def load_state(rl_config_path: str, topo_config_path: str, traffic_config_path: str,
                policy_name: str = "shortest_hop", dqn_checkpoint: str = None,
                start_mode: str = "test", cache_path_override: str = None,
                cutoff_hops_override: int = None):
    rl_cfg = load_yaml(rl_config_path)
    STATE["rl_cfg"] = rl_cfg
    STATE["class_list"] = canonical_traffic_classes(traffic_config_path)
    STATE["min_confidence"] = rl_cfg["reward"]["min_confidence"]
    STATE["online_cfg"] = rl_cfg.get("online_training", {})
    STATE["pending_decisions"] = {}
    STATE["reward_window"] = deque(maxlen=STATE["online_cfg"].get("circuit_breaker", {}).get("window", 40))
    STATE["train_steps_since_checkpoint"] = 0

    # FIX (silent drift): validates the cache's stamped config fingerprint
    # against the CURRENT topo/rl config instead of trusting a bare
    # json.load() -- see path_precompute.load_precomputed_paths.
    #
    # cache_path_override/cutoff_hops_override: PART OF THE PROBLEM-3 FIX
    # (see docs/generalization_design.md). Previously agent_server.py ALWAYS
    # read cache_path from rl_config.yaml's paths.cache_path regardless of
    # --topo-config -- launching it against any topology other than the
    # default one would load the WRONG topology's precomputed-paths cache
    # and (correctly) raise a fingerprint-mismatch error from
    # load_precomputed_paths, rather than silently serving wrong paths. That
    # made agent_server.py unable to serve any of the new
    # topology_variants.yaml topologies at all -- this override fixes that.
    # Both default to None, reproducing the exact previous behavior for
    # every existing single-topology invocation.
    cache_path = Path(cache_path_override) if cache_path_override else Path(rl_cfg["paths"]["cache_path"])
    STATE["all_paths"] = load_precomputed_paths(cache_path, topo_config_path, rl_config_path,
                                                  cutoff_hops_override=cutoff_hops_override)

    policies = {"shortest_hop": ShortestHopPolicy(), "random": RandomPolicy()}
    STATE["shortest_hop_policy"] = policies["shortest_hop"]
    if policy_name == "dqn":
        if not dqn_checkpoint:
            raise ValueError("policy_name='dqn' requires --dqn-checkpoint "
                              "(path to a *_online.npz file from rl/train_dqn.py)")
        policies["dqn"] = DQNPolicy(dqn_checkpoint, STATE["class_list"], STATE["min_confidence"],
                                     rl_cfg["paths"]["k_paths"])
    elif policy_name == "dqn_live":
        online_cfg = STATE["online_cfg"]
        state_dim_val = compute_state_dim(len(STATE["class_list"]), rl_cfg["paths"]["k_paths"])
        warm_start = dqn_checkpoint or online_cfg.get("warm_start_checkpoint")
        if warm_start:
            resolved_warm_start = _resolve_checkpoint_prefix(warm_start)
            # TRAINING-RESUME FIX: load_full() restores epsilon,
            # train_step_count, env_step_count, and the full replay buffer
            # (incl. PER priorities) IF this checkpoint was written with
            # save_training_state=True (i.e. by _checkpoint_live_agent
            # above). If it's an older checkpoint or an offline-only one
            # from rl/train_dqn.py, load_full() transparently falls back
            # to the exact same weights-only behavior as load() always
            # had -- nothing breaks on old checkpoints. agent.resumed
            # tells us which case we're in.
            live_agent = DoubleDQNAgent.load_full(resolved_warm_start, rl_cfg["dqn"])
            if live_agent.state_dim != state_dim_val:
                raise ValueError(f"warm_start_checkpoint state_dim={live_agent.state_dim} "
                                  f"doesn't match current state contract dim={state_dim_val} "
                                  f"-- re-run rl/train_dqn.py or fix config/rl_config.yaml `state`")
            if live_agent.resumed:
                print(f"[agent_server] dqn_live RESUMED from {warm_start} "
                      f"(epsilon={live_agent.epsilon:.4f}, "
                      f"train_step_count={live_agent.train_step_count}, "
                      f"env_step_count={live_agent.env_step_count}, "
                      f"buffer_size={len(live_agent.buffer)}) -- continuing "
                      f"training exactly where it left off, not restarting "
                      f"exploration/replay buffer.")
            else:
                print(f"[agent_server] dqn_live warm-started from {warm_start} "
                      f"(weights only -- no saved training state found, or "
                      f"this is an offline-trained checkpoint)")
        else:
            print("[agent_server] WARNING: dqn_live starting from a randomly "
                  "initialized network -- online-training-plan.md says this should "
                  "be an offline-trained checkpoint (config online_training."
                  "warm_start_checkpoint or --dqn-checkpoint). Proceeding anyway.")
            live_agent = DoubleDQNAgent(state_dim_val, rl_cfg["paths"]["k_paths"], rl_cfg["dqn"])

        if live_agent.resumed:
            # A real training-state resume: epsilon/env_step_count above
            # were just restored to their exact last-known-live values --
            # do NOT overwrite them with the "first time starting live
            # training" defaults below, or resuming would silently discard
            # the very state we just loaded.
            pass
        else:
            live_agent.epsilon = online_cfg.get("epsilon_live_start", live_agent.epsilon)
            # BUG FIX: DoubleDQNAgent.load() sets env_step_count to the OFFLINE
            # checkpoint's epsilon_decay_steps (rl_cfg["dqn"], e.g. 15000) so a
            # continued *offline* run would resume post-decay. LiveDQNPolicy.decide()
            # divides this same counter by epsilon_live_decay_steps (a DIFFERENT,
            # larger schedule, e.g. 20000) to anneal epsilon_live_start ->
            # epsilon_live_end. Without resetting it here, a warm-started live agent
            # inherits frac = 15000/20000 = 0.75 on its very FIRST live decision --
            # epsilon collapses to near epsilon_live_end almost immediately instead
            # of decaying over epsilon_live_decay_steps live steps as configured,
            # silently defeating the "slow, controlled live exploration" safety
            # goal in online-training-plan.md. The live decay counter must start
            # at 0 regardless of how many offline steps the warm-start checkpoint
            # had already taken -- it tracks LIVE steps only.
            live_agent.env_step_count = 0
        STATE["live_agent"] = live_agent
        # traffic_rollout + production_paused are consulted ONLY when
        # STATE["mode"] == "production" (see /route, /feedback). Mininet
        # "train"/"test" always run the DQN on 100% of decisions.
        rollout_cfg = online_cfg.get("traffic_rollout", {})
        STATE["rollout_cfg"] = rollout_cfg
        STATE["rollout_percent"] = (rollout_cfg.get("start_percent", 100)
                                     if rollout_cfg.get("enabled", False) else 100)
        STATE["feedback_count_since_rollout_check"] = 0
        STATE["production_paused"] = False
        # Reviewer feedback, step B:
        STATE["feedback_queue"] = queue.Queue()   # /feedback enqueues here;
                                                    # _feedback_worker (own
                                                    # thread) does the actual
                                                    # remember()/breaker/
                                                    # rollout/logging work, so
                                                    # the HTTP request/response
                                                    # cycle never waits on it.
        STATE["completed_decisions"] = OrderedDict()  # decision_id -> result
                                                         # dict, bounded FIFO
                                                         # (see completed_decisions_maxlen).
                                                         # FIX (review low-
                                                         # priority items): was
                                                         # a deque of bare IDs
                                                         # (O(n) linear "in"
                                                         # scan on every
                                                         # lookup, and a
                                                         # duplicate POST got
                                                         # only {"already_
                                                         # processed": true}
                                                         # with no real
                                                         # reward/baseline/
                                                         # mode/epsilon). Now
                                                         # O(1) dict lookup,
                                                         # and the cached
                                                         # value IS the real
                                                         # result.
        STATE["completed_decisions_maxlen"] = 2000
        STATE["consecutive_good_checks"] = 0   # hysteresis: N-in-a-row needed
        STATE["cooldown_remaining"] = 0        # hysteresis: post-pause cooldown
        worker = threading.Thread(target=_feedback_worker, daemon=True, name="dqn_live_feedback_worker")
        worker.start()
        policies["dqn_live"] = LiveDQNPolicy(live_agent, online_cfg, STATE["class_list"],
                                              STATE["min_confidence"], rl_cfg["paths"]["k_paths"])
        STATE["mode"] = start_mode
        trainer = threading.Thread(target=_trainer_loop, daemon=True, name="dqn_live_trainer")
        trainer.start()
    STATE["policy_name"] = policy_name
    STATE["policy"] = policies[policy_name]

    log_path = Path(rl_cfg["ryu_integration"]["log_decisions_path"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    STATE["log_path"] = log_path
    if not log_path.exists():
        with open(log_path, "w", newline="") as f:
            # Full decision tracing (reviewer feedback): "mode"/"source"/
            # "rollout_percent"/"production_paused" let a later analysis
            # tell apart a DQN decision from a rollout-bypass decision
            # without cross-referencing rl_feedback.csv or guessing from
            # policy alone -- essential once dqn_live only decides a
            # FRACTION of production traffic.
            csv.writer(f).writerow(["timestamp", "src", "dst", "traffic_class",
                                     "confidence", "action", "path", "policy",
                                     "reward_estimate", "decision_latency_ms",
                                     "mode", "source", "rollout_percent",
                                     "production_paused"])

    if policy_name == "dqn_live":
        feedback_log_path = log_path.parent / "rl_feedback.csv"
        STATE["feedback_log_path"] = feedback_log_path
        if not feedback_log_path.exists():
            with open(feedback_log_path, "w", newline="") as f:
                csv.writer(f).writerow(["timestamp", "decision_id", "src", "dst",
                                         "traffic_class", "action", "mode", "epsilon",
                                         "reward", "baseline_reward", "buffer_size",
                                         "production_paused"])

    print(f"[agent_server] loaded policy={policy_name}, "
          f"{len(STATE['all_paths'])} switch-pair path sets, "
          f"{len(STATE['class_list'])} traffic classes"
          + (f", mode={STATE.get('mode')}" if policy_name == "dqn_live" else ""))


@app.route("/route", methods=["POST"])
def route():
    t0 = time.time()
    payload = request.get_json(force=True)
    src, dst = payload["src_switch"], payload["dst_switch"]
    traffic_class = payload.get("traffic_class", "unknown")
    confidence = float(payload.get("classifier_confidence", 0.0))
    link_metrics = payload.get("link_metrics", {})

    key = f"{src}-{dst}"
    candidate_paths = STATE["all_paths"].get(key)
    if not candidate_paths:
        return jsonify({"error": f"no precomputed paths for {key}; "
                                  f"re-run rl/path_precompute.py"}), 404

    decision_id = None
    source = "policy"
    if STATE["policy_name"] == "dqn_live":
        rollout_cfg = STATE.get("rollout_cfg", {})
        # Rollout gating applies ONLY in production mode. Mininet "train"
        # (100% exploration/learning on generated traffic) and "test" (100%
        # greedy eval) never bypass to the baseline -- there's no real-traffic
        # cost to gate against in a simulator.
        use_live = True
        if STATE["mode"] == "production" and rollout_cfg.get("enabled", False):
            use_live = (random.random() * 100.0) < STATE["rollout_percent"]
        if use_live:
            source = "dqn_live"
            action, state_vector = STATE["policy"].decide(candidate_paths, link_metrics,
                                                            traffic_class, confidence)
            decision_id = uuid.uuid4().hex
            with LOCK:
                STATE["pending_decisions"][decision_id] = {
                    "state": state_vector, "action": action, "candidate_paths": candidate_paths,
                    "src": src, "dst": dst, "traffic_class": traffic_class,
                    "confidence": confidence, "timestamp": time.time(),
                    # MODE-CONTAMINATION FIX (review finding): captured NOW,
                    # at decision time -- /feedback and _feedback_worker use
                    # THIS value (not whatever STATE["mode"] happens to be
                    # feedback_delay_sec later) to decide whether this
                    # transition counts toward production's reward_window/
                    # circuit-breaker/rollout stats. Without this, a mode
                    # switch during the in-flight window between /route and
                    # /feedback could attribute a Mininet train-mode decision
                    # to production's stats, or vice versa.
                    "mode_at_decision": STATE["mode"],
                }
            if len(STATE["pending_decisions"]) % 50 == 0:
                _cleanup_pending_decisions()
        else:
            # Rolled outside the experimental percentage: this flow is NOT
            # exposed to live exploration or training risk at all -- routed
            # by the same Dijkstra-equivalent baseline the fallback path
            # uses, and no decision_id is issued (nothing to feed back).
            source = "baseline_bypass"
            action = STATE["shortest_hop_policy"].select_action(
                src, dst, candidate_paths, traffic_class, confidence, link_metrics)
    else:
        action = STATE["policy"].select_action(src, dst, candidate_paths, traffic_class,
                                                confidence, link_metrics)
    chosen_path = candidate_paths[action]

    reward_estimate = None
    if link_metrics:
        result = compute_reward(chosen_path, candidate_paths, link_metrics,
                                 traffic_class, confidence, STATE["rl_cfg"])
        reward_estimate = result["reward"]

    latency_ms = (time.time() - t0) * 1000
    _log_decision(src, dst, traffic_class, confidence, action, chosen_path,
                  reward_estimate, latency_ms, source=source)

    response = {"action": action, "path": chosen_path,
                "policy_used": STATE["policy_name"],
                "source": source,
                "reward_estimate": reward_estimate,
                "decision_latency_ms": round(latency_ms, 3)}
    if STATE["policy_name"] == "dqn_live" and STATE["mode"] == "production":
        response["rollout_percent"] = STATE["rollout_percent"]
    if decision_id:
        response["decision_id"] = decision_id
        response["mode"] = STATE["mode"]
        response["epsilon"] = round(STATE["live_agent"].epsilon, 4)
    return jsonify(response)


def _path_edges(path):
    return list(zip(path[:-1], path[1:]))


def _lookup_edge_metrics(u, v, link_metrics):
    for key in (f"{u}-{v}", f"{v}-{u}"):
        if key in link_metrics:
            return link_metrics[key]
    return None


def _worst_latency_and_loss(chosen_path, link_metrics):
    """For the rule-based safety guards: worst-case delay_ms/loss_percent
    actually measured across the edges of the chosen path. Returns
    (None, None) if no metrics are available for any edge (can't guard on
    data that isn't there -- same "hide the gap, don't fake it" stance as
    state_builder.py's own missing-metrics warning)."""
    worst_delay, worst_loss = None, None
    for u, v in _path_edges(chosen_path):
        m = _lookup_edge_metrics(u, v, link_metrics)
        if m is None:
            continue
        delay, loss = m.get("delay_ms"), m.get("loss_percent")
        if delay is not None:
            worst_delay = delay if worst_delay is None else max(worst_delay, delay)
        if loss is not None:
            worst_loss = loss if worst_loss is None else max(worst_loss, loss)
    return worst_delay, worst_loss


@app.route("/feedback", methods=["POST"])
def feedback():
    """Step 2 of the plan (rl/feedback_loop.py's counterpart): closes the
    loop for a decision previously returned by /route with a decision_id.
    Expects {"decision_id": ..., "link_metrics": {...}} where link_metrics
    is the POST-decision measurement (taken feedback_delay_sec later, by
    the caller) -- never the metrics from decision-time, since scoring a
    decision against its own inputs can't tell a good decision from a bad
    one (see online-training-plan.md step 0, question 2).

    Reviewer feedback (step B): this handler now ONLY does cheap, lock-free
    work (reward arithmetic, no model access) and returns immediately.
    Everything that touches the shared DoubleDQNAgent or safety state
    (remember(), the circuit breaker, rollout ramp/pullback, CSV logging)
    is handed to _feedback_worker on a queue -- the decision path and the
    training/bookkeeping path are separate, matching the reviewer's top
    recommendation (more fundamental than threaded=True, which only adds
    parallelism without removing the coupling)."""
    if STATE.get("policy_name") != "dqn_live":
        return jsonify({"error": "no dqn_live policy loaded; /feedback is a no-op "
                                  "for baseline policies"}), 400

    payload = request.get_json(force=True)
    decision_id = payload.get("decision_id")
    link_metrics = payload.get("link_metrics", {})

    with LOCK:
        pending = STATE["pending_decisions"].pop(decision_id, None)
    if pending is None:
        # IDEMPOTENCY (reviewer feedback): distinguish "this decision_id was
        # already fed back" (benign -- e.g. Ryu retried after a timeout that
        # actually succeeded) from "this decision_id never existed / genuinely
        # expired" (a real problem worth investigating), instead of collapsing
        # both into the same ambiguous 404. FIX: completed_decisions is now an
        # OrderedDict of decision_id -> the ACTUAL result (O(1) lookup instead
        # of a linear scan through a deque, AND a duplicate POST gets the real
        # reward/baseline_reward/mode/epsilon back instead of a bare
        # confirmation with none of them -- rl/feedback_loop.py logs those
        # fields regardless of which path returned them).
        cached = STATE["completed_decisions"].get(decision_id)
        if cached is not None:
            return jsonify({**cached, "already_processed": True, "decision_id": decision_id}), 200
        return jsonify({"error": f"unknown or expired decision_id {decision_id}"}), 404

    candidate_paths = pending["candidate_paths"]
    chosen_path = candidate_paths[pending["action"]]
    traffic_class, confidence = pending["traffic_class"], pending["confidence"]
    rl_cfg = STATE["rl_cfg"]

    # Reward arithmetic is pure computation over the metrics already in the
    # request body -- no lock, no shared model state -- so it's cheap enough
    # to do synchronously and return a meaningful, immediate response
    # (rl/feedback_loop.py logs reward/baseline_reward/mode from it).
    reward_result = compute_reward(chosen_path, candidate_paths, link_metrics,
                                    traffic_class, confidence, rl_cfg)
    reward = reward_result["reward"]
    baseline_result = compute_reward(candidate_paths[0], candidate_paths, link_metrics,
                                      traffic_class, confidence, rl_cfg)
    baseline_reward = baseline_result["reward"]

    live_agent_now = STATE["live_agent"]
    result = {"reward": reward, "baseline_reward": baseline_reward,
              "mode": pending["mode_at_decision"], "epsilon": round(live_agent_now.epsilon, 4),
              "buffer_size": len(live_agent_now.buffer)}
    completed = STATE["completed_decisions"]
    completed[decision_id] = result
    if len(completed) > STATE["completed_decisions_maxlen"]:
        completed.popitem(last=False)  # evict oldest (FIFO)

    STATE["feedback_queue"].put({
        "decision_id": decision_id, "pending": pending, "link_metrics": link_metrics,
        "chosen_path": chosen_path, "traffic_class": traffic_class,
        "confidence": confidence, "reward": reward, "baseline_reward": baseline_reward,
        # MODE-CONTAMINATION FIX: this used to be STATE["mode"] read HERE (at
        # /feedback-arrival time) and then never even used by the worker,
        # which re-read STATE["mode"] a THIRD time at processing time -- three
        # different possible mode snapshots for one transition. Now it's the
        # single value captured at decision time in /route (pending["mode_at_decision"]),
        # carried through unchanged.
        "mode_at_decision": pending["mode_at_decision"],
    })

    live_agent = STATE["live_agent"]
    return jsonify({**result, "queued": True})


def _feedback_worker():
    """Dedicated background thread: the ONLY place that calls
    live_agent.remember(), evaluates the circuit breaker / rollout / safety
    guards, and writes rl_feedback.csv. /feedback (the HTTP path) never does
    any of this itself -- it just enqueues and returns. Runs regardless of
    mode (train/test/production) since /feedback only enqueues for dqn_live
    decisions that had a decision_id in the first place (test mode issues
    those too, just with learning_active=False below)."""
    q = STATE["feedback_queue"]
    while True:
        item = q.get()
        pending = item["pending"]
        link_metrics = item["link_metrics"]
        reward, baseline_reward = item["reward"], item["baseline_reward"]
        # MODE-CONTAMINATION FIX: attribute this transition to the mode that
        # was ACTUALLY active when the decision was made (captured in /route,
        # threaded through /feedback), not whatever STATE["mode"] happens to
        # be right now -- otherwise a mode switch during the feedback_delay_sec
        # gap between /route and /feedback could mix Mininet train-mode
        # decisions into production's circuit-breaker/rollout stats, or vice
        # versa. production_paused, in contrast, IS read live/current here on
        # purpose -- it's an emergency stop meant to halt learning immediately
        # for every decision still in flight the moment it trips, regardless
        # of which mode those decisions were made under.
        mode_at_decision = item["mode_at_decision"]

        next_state = build_state(pending["candidate_paths"], link_metrics, item["traffic_class"],
                                  item["confidence"], STATE["class_list"], STATE["min_confidence"],
                                  k_paths=STATE["rl_cfg"]["paths"]["k_paths"])
        live_agent = STATE["live_agent"]
        learning_active = (mode_at_decision in ("train", "production")
                            and not STATE.get("production_paused", False))

        if mode_at_decision == "production":
            STATE["reward_window"].append(reward - baseline_reward)
            _apply_safety_guards(item["chosen_path"], link_metrics, mode_at_decision,
                                  pending_backlog=len(STATE["pending_decisions"]),
                                  feedback_queue_backlog=q.qsize())
            _maybe_adjust_rollout_and_breaker()

        if learning_active:
            with LOCK:
                live_agent.remember(pending["state"], pending["action"], reward, next_state, False)

        with open(STATE["feedback_log_path"], "a", newline="") as f:
            csv.writer(f).writerow([time.time(), item["decision_id"], pending["src"], pending["dst"],
                                     item["traffic_class"], pending["action"], mode_at_decision,
                                     round(live_agent.epsilon, 4), reward, baseline_reward,
                                     len(live_agent.buffer), STATE.get("production_paused", False)])
        q.task_done()


def _apply_safety_guards(chosen_path, link_metrics, mode_at_decision,
                          pending_backlog, feedback_queue_backlog):
    """PRODUCTION-ONLY, reviewer feedback: hard rule-based checks that are
    completely INDEPENDENT of the model/reward -- react instantly on a single
    bad sample instead of waiting for the circuit breaker's averaged window.
    Any breach pauses production the same way a breaker trip does (see
    _maybe_adjust_rollout_and_breaker), but is logged separately so an
    operator can tell "the model degraded" apart from "the network itself
    is unhealthy right now" or "feedback isn't keeping up".

    BUG FIX (review finding): this used to take a single `queue_backlog`
    (the _feedback_worker queue's size) and check it against
    `max_pending_backlog` -- but that config key's own comment describes
    STATE["pending_decisions"] (decisions awaiting a /feedback POST at all,
    e.g. because feedback_loop.py/Ryu stopped calling back), a COMPLETELY
    DIFFERENT backlog from "feedback arrived but the worker hasn't processed
    it yet" -- the config's documented scenario was never actually being
    guarded. Now checks both, each against its own threshold, so the
    "feedback isn't keeping up with route volume" case the config always
    described is actually covered, alongside the worker-queue backlog."""
    cfg = STATE["online_cfg"].get("safety_guards", {})
    if not cfg.get("enabled", False) or STATE.get("production_paused", False):
        return
    if mode_at_decision != "production":
        # DEFENSIVE CHECK (review low-priority finding): this function is
        # documented as production-only and today is only ever called from
        # _feedback_worker's `if mode_at_decision == "production":` branch --
        # but nothing previously stopped some future call site from invoking
        # it under train/test by mistake, applying production pause/rollout
        # semantics somewhere they don't belong. Checks the DECISION-time
        # mode passed in (not STATE["mode"] live) so it stays consistent with
        # the mode-attribution fix elsewhere -- a decision correctly
        # attributed to production must still be checked even if the
        # operator switches modes moments later. Loud and fails safe (no-op)
        # rather than silently doing the wrong thing.
        print(f"[agent_server] WARNING: _apply_safety_guards called with "
              f"mode_at_decision={mode_at_decision!r}, not 'production' -- "
              f"ignoring (this function should only ever be invoked for "
              f"production decisions).")
        return
    worst_delay, worst_loss = _worst_latency_and_loss(chosen_path, link_metrics)
    # FIX (review low-priority finding): collect EVERY violated guard instead
    # of if/elif's "first match wins" -- if latency AND loss are both bad at
    # once, the old code silently dropped the loss reason from the log,
    # making the operator's job harder for no reason.
    reasons = []
    if worst_delay is not None and worst_delay > cfg.get("max_latency_ms", 150):
        reasons.append(f"latency {worst_delay:.1f}ms > max_latency_ms={cfg.get('max_latency_ms')}")
    if worst_loss is not None and worst_loss > cfg.get("max_loss_percent", 5.0):
        reasons.append(f"loss {worst_loss:.2f}% > max_loss_percent={cfg.get('max_loss_percent')}")
    if pending_backlog > cfg.get("max_pending_backlog", 200):
        reasons.append(f"pending_decisions backlog {pending_backlog} (routed, awaiting "
                        f"/feedback) > max_pending_backlog={cfg.get('max_pending_backlog')} "
                        f"-- feedback isn't keeping up with route volume")
    if feedback_queue_backlog > cfg.get("max_feedback_queue_backlog", 500):
        reasons.append(f"feedback_queue backlog {feedback_queue_backlog} (received, awaiting "
                        f"worker processing) > max_feedback_queue_backlog="
                        f"{cfg.get('max_feedback_queue_backlog')}")
    if not reasons:
        return
    STATE["production_paused"] = True
    STATE["cooldown_remaining"] = STATE["rollout_cfg"].get("cooldown_checks_after_pause", 3)
    STATE["consecutive_good_checks"] = 0
    rollout_cfg = STATE.get("rollout_cfg", {})
    if rollout_cfg.get("enabled", False):
        STATE["rollout_percent"] = rollout_cfg.get("start_percent", 15)
        STATE["feedback_count_since_rollout_check"] = 0
    print(f"[agent_server] SAFETY GUARD TRIPPED (production, model-independent): "
          f"{'; '.join(reasons)}. production_paused=True, rollout pulled back. "
          f"Clear with POST /mode {{'production_paused': false}} once investigated.")


def _maybe_adjust_rollout_and_breaker():
    """PRODUCTION-ONLY (called only when STATE["mode"] == "production"; see
    /feedback). Plan step 5, both halves, sharing one reward_window so they
    can never disagree about "is the live agent doing okay right now":
      5.2 circuit breaker: if measurably worse than Dijkstra, set
          STATE["production_paused"] = True (forces greedy, stops
          remember()/train_step(), pulls rollout back to start_percent) --
          WITHOUT leaving "production" mode. A human clears it via
          POST /mode {"production_paused": false} once investigated.
      5.1 traffic rollout: if clearly NOT worse, grow the % of production
          flows the dqn_live policy actually decides, a step at a time,
          instead of exposing 100% of real traffic from the start.
    """
    if STATE["mode"] != "production":
        # DEFENSIVE CHECK (review low-priority finding): unlike
        # _apply_safety_guards (which is about attributing a SINGLE past
        # decision and correctly uses that decision's mode_at_decision),
        # this function adjusts GLOBAL, forward-looking state
        # (rollout_percent, production_paused) that only makes sense while
        # currently in production -- so checking the LIVE mode here is
        # correct, not a contradiction of the mode-attribution fix. Today
        # this is only ever called from _feedback_worker's
        # `if mode_at_decision == "production":` branch, but that doesn't
        # guarantee STATE["mode"] is STILL "production" by the time this
        # runs (the operator could have switched away in between) --
        # fail safe rather than silently adjusting rollout for a mode
        # nothing is currently being gated by.
        print(f"[agent_server] WARNING: _maybe_adjust_rollout_and_breaker called "
              f"while mode={STATE['mode']!r}, not 'production' -- ignoring.")
        return
    breaker_cfg = STATE["online_cfg"].get("circuit_breaker", {})
    rollout_cfg = STATE.get("rollout_cfg", {})
    window = STATE["reward_window"]

    tripped = False
    if breaker_cfg.get("enabled", False) and len(window) >= breaker_cfg.get("min_samples", 20):
        mean_gap = sum(window) / len(window)
        threshold = breaker_cfg.get("reward_gap_threshold", 0.15)
        if mean_gap < -threshold:
            STATE["production_paused"] = True
            tripped = True
            STATE["cooldown_remaining"] = rollout_cfg.get("cooldown_checks_after_pause", 3)
            STATE["consecutive_good_checks"] = 0
            print(f"[agent_server] CIRCUIT BREAKER TRIPPED (production): "
                  f"mean(reward - baseline)={mean_gap:.4f} over last {len(window)} "
                  f"decisions is below -{threshold}. production_paused=True "
                  f"(greedy only, learning stopped, still serving). Clear with "
                  f"POST /mode {{'production_paused': false}} once investigated.")
            if rollout_cfg.get("enabled", False):
                pulled_back_to = rollout_cfg.get("start_percent", 15)
                STATE["rollout_percent"] = pulled_back_to
                STATE["feedback_count_since_rollout_check"] = 0
                print(f"[agent_server] traffic_rollout pulled back to "
                      f"{pulled_back_to}% following the breaker trip.")

    if tripped or STATE.get("production_paused", False) or not rollout_cfg.get("enabled", False):
        return
    if STATE["rollout_percent"] >= rollout_cfg.get("max_percent", 100):
        return

    STATE["feedback_count_since_rollout_check"] = STATE.get("feedback_count_since_rollout_check", 0) + 1
    every = rollout_cfg.get("increase_every_feedback_count", 100)
    if STATE["feedback_count_since_rollout_check"] < every:
        return
    STATE["feedback_count_since_rollout_check"] = 0

    # HYSTERESIS, part 1: after a pause, learning must run cleanly for
    # cooldown_checks_after_pause evaluation cycles before ramp-up is even
    # considered again -- prevents an immediate re-trip/re-ramp oscillation.
    if STATE.get("cooldown_remaining", 0) > 0:
        STATE["cooldown_remaining"] -= 1
        print(f"[agent_server] traffic_rollout ramp-up on cooldown "
              f"({STATE['cooldown_remaining']} evaluation(s) remaining).")
        return

    if len(window) < breaker_cfg.get("min_samples", 20):
        return  # not enough signal yet to justify raising exposure
    mean_gap = sum(window) / len(window)
    if mean_gap < rollout_cfg.get("min_reward_gap_to_increase", 0.0):
        STATE["consecutive_good_checks"] = 0  # reset the streak, not just hold
        return  # not clearly at-or-above baseline yet -- hold, don't ramp up

    # HYSTERESIS, part 2: one good window isn't enough evidence to raise
    # real-traffic exposure -- require require_consecutive_good_checks passing
    # evaluations IN A ROW before actually increasing.
    STATE["consecutive_good_checks"] = STATE.get("consecutive_good_checks", 0) + 1
    needed = rollout_cfg.get("require_consecutive_good_checks", 1)
    if STATE["consecutive_good_checks"] < needed:
        print(f"[agent_server] traffic_rollout: good window "
              f"({STATE['consecutive_good_checks']}/{needed} consecutive) -- "
              f"holding at {STATE['rollout_percent']}%.")
        return
    STATE["consecutive_good_checks"] = 0

    step = rollout_cfg.get("increase_percent", 10)
    old_pct = STATE["rollout_percent"]
    STATE["rollout_percent"] = min(rollout_cfg.get("max_percent", 100), old_pct + step)
    print(f"[agent_server] traffic_rollout increased {old_pct}% -> "
          f"{STATE['rollout_percent']}% (mean reward gap={mean_gap:.4f} "
          f"over last {len(window)} decisions)")


@app.route("/mode", methods=["GET", "POST"])
def mode():
    """GET: current mode/epsilon/buffer/rollout/pause state.
    POST body may include:
      {"mode": "train"|"test"|"production"} -- switching modes clears any
          prior production_paused (a fresh start in the new mode).
      {"production_paused": true|false} -- manual override/clear of the
          circuit breaker's auto-pause; independent of "mode" so it can be
          sent alone (e.g. to clear a trip without also changing mode)."""
    if STATE.get("policy_name") != "dqn_live":
        return jsonify({"error": "no dqn_live policy loaded"}), 400
    live_agent = STATE["live_agent"]
    if request.method == "POST":
        payload = request.get_json(force=True)
        new_mode = payload.get("mode")
        if new_mode is not None:
            if new_mode not in ("train", "test", "production"):
                return jsonify({"error": "mode must be 'train', 'test', or 'production'"}), 400
            STATE["mode"] = new_mode
            STATE["production_paused"] = False
            print(f"[agent_server] mode switched to '{new_mode}'")
        if "production_paused" in payload:
            STATE["production_paused"] = bool(payload["production_paused"])
            print(f"[agent_server] production_paused set to {STATE['production_paused']}")
    return jsonify({"mode": STATE["mode"], "epsilon": round(live_agent.epsilon, 4),
                     "buffer_size": len(live_agent.buffer),
                     "train_step_count": live_agent.train_step_count,
                     "pending_decisions": len(STATE["pending_decisions"]),
                     "rollout_percent": STATE.get("rollout_percent"),
                     "production_paused": STATE.get("production_paused", False)})


def _log_decision(src, dst, traffic_class, confidence, action, path, reward_estimate,
                   latency_ms, source="policy"):
    """source: "dqn_live" (the live agent actually decided this), "baseline_
    bypass" (rolled outside traffic_rollout's percentage in production, so
    ShortestHopPolicy decided instead), or "policy" (any non-dqn_live
    baseline policy is simply itself, no ambiguity)."""
    mode = STATE.get("mode") if STATE.get("policy_name") == "dqn_live" else None
    with open(STATE["log_path"], "a", newline="") as f:
        csv.writer(f).writerow([time.time(), src, dst, traffic_class, confidence,
                                 action, json.dumps(path), STATE["policy_name"],
                                 reward_estimate, latency_ms, mode, source,
                                 STATE.get("rollout_percent"),
                                 STATE.get("production_paused", False)])


@app.route("/checkpoint", methods=["POST"])
def checkpoint():
    """Force an immediate live checkpoint save, bypassing the periodic
    checkpoint_every_train_steps interval in _trainer_loop. Needed for a
    correct train->test handoff on Mininet: call this BEFORE POSTing
    /mode {"mode":"test"} so the frozen model reflects every training
    step actually taken, not just the last periodic checkpoint."""
    if STATE.get("policy_name") != "dqn_live":
        return jsonify({"error": "no dqn_live policy loaded"}), 400
    _checkpoint_live_agent()
    live_agent = STATE["live_agent"]
    return jsonify({"checkpointed": True, "train_step_count": live_agent.train_step_count,
                     "epsilon": round(live_agent.epsilon, 4), "buffer_size": len(live_agent.buffer)})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "policy": STATE.get("policy_name")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl-config", default="config/rl_config.yaml")
    parser.add_argument("--topo-config", default="config/topology_config.yaml")
    parser.add_argument("--traffic-config", default="config/traffic_config.yaml")
    parser.add_argument("--policy", default="shortest_hop",
                         choices=["shortest_hop", "random", "dqn", "dqn_live"])
    parser.add_argument("--dqn-checkpoint", default=None,
                         help="For --policy dqn: path to a *_online.npz checkpoint. "
                              "For --policy dqn_live: path PREFIX (no _online/_target "
                              "suffix) to warm-start from; overrides "
                              "online_training.warm_start_checkpoint in rl_config.yaml.")
    parser.add_argument("--mode", default="test", choices=["train", "test", "production"],
                         help="Starting mode for --policy dqn_live (default 'test' -- "
                              "training/production must be explicitly enabled via "
                              "--mode or POST /mode, never on by default, per the "
                              "plan's safety rails). 'train'/'test' target Mininet "
                              "(100%% DQN, no rollout gating); 'production' targets "
                              "a real/company network and is gated by "
                              "online_training.traffic_rollout.")
    parser.add_argument("--port", type=int, default=None)
    # PART OF THE PROBLEM-3 FIX -- see load_state()'s docstring comment
    # above. Both default to None (old behavior: always use rl_config.yaml's
    # own paths.cache_path/cutoff_hops).
    parser.add_argument("--paths-cache", default=None,
                         help="Override rl_config.yaml's paths.cache_path -- "
                              "required when --topo-config points at a topology "
                              "other than the default (see "
                              "config/topology_variants.yaml's per-entry cache_path).")
    parser.add_argument("--cutoff-hops", type=int, default=None,
                         help="Override rl_config.yaml's paths.cutoff_hops for cache "
                              "fingerprint validation -- must match whatever value "
                              "rl/path_precompute.py --cutoff-hops used to build "
                              "--paths-cache (see config/topology_variants.yaml's "
                              "per-entry cutoff_hops).")
    args = parser.parse_args()

    load_state(args.rl_config, args.topo_config, args.traffic_config, args.policy,
               args.dqn_checkpoint, start_mode=args.mode,
               cache_path_override=args.paths_cache,
               cutoff_hops_override=args.cutoff_hops)
    port = args.port or STATE["rl_cfg"]["ryu_integration"]["agent_server_port"]
    # BUG FIX: without threaded=True, Werkzeug's dev server handles ONE
    # request at a time. Against a real Mininet/Ryu deployment, rl_bridge.py's
    # /route calls (tight decision_timeout_ms budget) and feedback_loop.py's
    # delayed /feedback POSTs (fired from independent Ryu greenlets/timers)
    # arrive concurrently and would otherwise queue behind each other,
    # inflating decision latency past decision_timeout_ms and/or causing
    # feedback POSTs to time out and be silently dropped (see feedback_loop.py
    # exception handling). LOCK already guards the shared DoubleDQNAgent state
    # for concurrent access, so threading here is safe.
    app.run(host="0.0.0.0", port=port, threaded=True)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
