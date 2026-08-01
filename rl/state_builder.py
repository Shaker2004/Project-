#!/usr/bin/env python3
"""
state_builder.py -- THE single implementation of the DQN state vector,
used by both rl/env.py (offline training, driven by the link_state_simulator)
and rl/agent_server.py (live, driven by real Ryu port/queue stats). Same
"one shared module, not two drifting implementations" discipline that fixed
the classifier's train/serve skew (feature_extraction/flow_math.py) --
applied here from the start instead of after the fact.

Path-level metric aggregation follows the DRSIR-style formulas credited in
docs/rl_design.md Section 2 (bottleneck bandwidth, summed delay, combined
loss probability), extended with jitter (summed) and utilization (max, i.e.
the path's worst/most-congested link governs) since our topology carries
those signals too (config/topology_config.yaml link_overrides).

State layout (config/rl_config.yaml `state` section is the contract):
    [ traffic_class_onehot (len = num_classes) ,
      classifier_confidence (1) ,
      per_path_features (k_paths x 5): bottleneck_bw_norm, delay_norm,
                                        loss_norm, jitter_norm, util_norm ,
      hop_count_norm (k_paths) ]
"""
import yaml


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def canonical_traffic_classes(traffic_config_path: str = "config/traffic_config.yaml") -> list:
    """Same canonical-order contract as ml/train_classifiers.py's
    canonical_class_list() -- deliberately reusing the identical sort()
    convention so the classifier's class index and this state vector's
    one-hot slot for that class always agree, without importing across the
    ml/ and rl/ module boundary (keeps rl/ deployable standalone on the Ryu
    host, which may not have scikit-learn installed)."""
    cfg = load_yaml(traffic_config_path)
    return sorted(c["name"] for c in cfg["classes"])


def aggregate_path_metrics(path: list, link_metrics: dict) -> dict:
    """path: list of switch numbers, e.g. [1, 4, 3, 6, 5].
    link_metrics: dict keyed by 'u-v' or 'v-u' ->
    {'bandwidth_mbps', 'delay_ms', 'loss_percent', 'jitter_ms', 'utilization'}
    utilization in [0,1]; if missing for a link, assumed idle with a printed
    warning -- silent zero-fill would hide a real monitoring gap.
    """
    bw_vals, delay_total, loss_survival, jitter_total, util_vals = [], 0.0, 1.0, 0.0, []
    for u, v in zip(path[:-1], path[1:]):
        metrics = _lookup_link(link_metrics, u, v)
        bw_vals.append(metrics["bandwidth_mbps"])
        delay_total += metrics["delay_ms"]
        loss_survival *= (1 - metrics["loss_percent"] / 100.0)
        jitter_total += metrics.get("jitter_ms", 0.0)
        util_vals.append(metrics.get("utilization", 0.0))

    return {
        "bottleneck_bandwidth": min(bw_vals) if bw_vals else 0.0,
        "total_delay": delay_total,
        "total_loss": 1 - loss_survival,          # combined loss PROBABILITY along path
        "total_jitter": jitter_total,
        "max_utilization": max(util_vals) if util_vals else 0.0,
        "hop_count": len(path) - 1,
    }


def _lookup_link(link_metrics: dict, u: int, v: int) -> dict:
    for key in (f"{u}-{v}", f"{v}-{u}"):
        if key in link_metrics:
            return link_metrics[key]
    print(f"[state_builder] WARNING: no live metrics for link {u}-{v}, "
          f"treating as idle/default -- this hides a real monitoring gap and "
          f"should be investigated, not relied upon.")
    return {"bandwidth_mbps": 100.0, "delay_ms": 1.0, "loss_percent": 0.0,
            "jitter_ms": 0.0, "utilization": 0.0}


def _minmax_normalize_across_candidates(values: list, higher_is_better: bool) -> list:
    """DRSIR-style per-decision normalization (docs/rl_design.md Section 2):
    normalize each candidate path's metric against the OTHER candidates for
    this SAME sd-pair-decision, not a fixed global scale -- necessary because
    link capacities vary ~20x across the heterogeneous topology
    (config/topology_config.yaml link_overrides), so a single global min/max
    would make the 20 Mbps bottleneck links and 200 Mbps fast links
    incomparable. If all candidates tie, DRSIR's convention is 0.5 for all."""
    lo, hi = min(values), max(values)
    if hi - lo < 1e-9:
        return [0.5] * len(values)
    norm = [(v - lo) / (hi - lo) for v in values]
    return norm if higher_is_better else [1 - n for n in norm]


def build_state(candidate_paths: list, link_metrics: dict, traffic_class: str,
                 classifier_confidence: float, class_list: list,
                 min_confidence: float = 0.0, k_paths: int = None):
    """Returns the fixed-length state vector as a plain Python list (callers
    convert to numpy/torch as needed -- kept dependency-light here). If
    traffic_class isn't in class_list or confidence < min_confidence, the
    one-hot is all-zero (an explicit "unknown class" signal the network can
    learn to treat like reward.py's default_weights fallback -- state and
    reward stay consistent about what "low confidence" means).

    k_paths (REVIEW FIX -- train/serve state-length mismatch, code_review
    finding #1): the per-path block's length only matches
    state_dim(num_classes, k_paths) if len(candidate_paths) == k_paths.
    During offline training (env.py) that invariant is enforced upstream by
    construction (switch_pairs filtered to len(v) == k_paths), but
    agent_server.py's live /route path reads candidate_paths straight from
    precomputed_paths.json with no such filter -- and path_precompute.py's
    own printed warning about switch pairs landing short of k within
    cutoff_hops, plus DQNPolicy's own comment ("a live topology change could
    reduce that"), already acknowledge this can happen. When it did, the
    old code returned a shorter vector than the network's fixed weight
    matrix expected, and X @ W raised ValueError inside QNetwork.forward --
    before the "defensive" action>=len(candidate_paths) clamp downstream
    ever ran, since forward() never returned.

    Passing k_paths closes that gap: real candidates are still normalized
    only against each other (unaffected), but the emitted per-path block
    and hop-count block are now always padded/truncated to exactly k_paths
    entries, so build_state's output length is fixed regardless of how many
    candidates were actually available. Padded slots use 0.0 across all 5
    metrics plus hop-count -- consistent with this module's normalization
    convention where 0.0 always means "worst of the candidates", so a
    padded slot can never look attractive to the network. If argmax still
    lands on a padded slot, the existing action >= len(candidate_paths)
    clamp in agent_server.py (which compares against the REAL
    candidate_paths, not the padded state) catches it and falls back to the
    last real candidate -- that safety net was always fine, it just never
    got the chance to fire.

    k_paths defaults to None (old behavior: length matches
    len(candidate_paths) exactly) so callers that don't need a fixed
    contract keep working, but every production call site (env.py,
    agent_server.py) now passes it explicitly.
    """
    onehot = [0.0] * len(class_list)
    if traffic_class in class_list and classifier_confidence >= min_confidence:
        onehot[class_list.index(traffic_class)] = 1.0

    if k_paths is not None and len(candidate_paths) > k_paths:
        print(f"[state_builder] WARNING: {len(candidate_paths)} candidate paths "
              f"were passed in but the state contract's k_paths={k_paths}; "
              f"truncating to the first {k_paths} for state-vector purposes. "
              f"This should be investigated -- it means more candidates were "
              f"precomputed/supplied than the trained network's action space "
              f"supports.")
        candidate_paths = candidate_paths[:k_paths]

    per_path = [aggregate_path_metrics(p, link_metrics) for p in candidate_paths]

    bw_norm = _minmax_normalize_across_candidates(
        [m["bottleneck_bandwidth"] for m in per_path], higher_is_better=True)
    delay_norm = _minmax_normalize_across_candidates(
        [m["total_delay"] for m in per_path], higher_is_better=False)
    loss_norm = _minmax_normalize_across_candidates(
        [m["total_loss"] for m in per_path], higher_is_better=False)
    jitter_norm = _minmax_normalize_across_candidates(
        [m["total_jitter"] for m in per_path], higher_is_better=False)
    util_norm = _minmax_normalize_across_candidates(
        [m["max_utilization"] for m in per_path], higher_is_better=False)
    hop_norm = _minmax_normalize_across_candidates(
        [float(m["hop_count"]) for m in per_path], higher_is_better=False)

    per_path_block = []
    for i in range(len(per_path)):
        per_path_block.extend([bw_norm[i], delay_norm[i], loss_norm[i],
                                jitter_norm[i], util_norm[i]])

    if k_paths is not None and len(per_path) < k_paths:
        missing = k_paths - len(per_path)
        print(f"[state_builder] WARNING: only {len(per_path)} candidate path(s) "
              f"available for this decision but the state contract expects "
              f"k_paths={k_paths} -- padding the state vector with {missing} "
              f"worst-case placeholder slot(s) so its length stays fixed "
              f"(train/serve dimension consistency). This does NOT mean "
              f"{missing} extra real path option(s) exist -- action indices "
              f"landing on a padded slot are clamped by the caller to the "
              f"last real candidate. Root cause is likely too few candidate "
              f"paths in precomputed_paths.json for this switch pair; "
              f"re-run rl/path_precompute.py or investigate the topology.")
        per_path_block.extend([0.0] * (5 * missing))
        hop_norm = hop_norm + [0.0] * missing

    return onehot + [classifier_confidence] + per_path_block + hop_norm


def state_dim(num_classes: int, k_paths: int) -> int:
    return num_classes + 1 + (k_paths * 5) + k_paths
