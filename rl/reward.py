#!/usr/bin/env python3
"""
reward.py -- THE single reward implementation, shared by rl/env.py (offline
training) and rl/agent_server.py (live, for logging/monitoring what reward a
live decision *would* have scored -- see docs/rl_design.md Section 6 on why
live reward is observational only during initial deployment).

Design: adapts DRSIR's normalized weighted-cost formula (docs/rl_design.md
Section 2 credits) from three fixed weights to PER-TRAFFIC-CLASS weights
(config/rl_config.yaml `reward.weights`), which is what actually encodes the
spec's requirement that video/voip/ftp/dns/http get different routing
priorities -- as numbers the agent optimizes against, not branching logic.

Convention: this module computes a COST in [0, ~1+congestion_penalty] that
the agent should minimize; rl/env.py negates it to a maximized reward
(`reward = -cost`) so the codebase uses standard DQN argmax conventions
throughout rather than DRSIR's original argmin -- documented explicitly here
so nobody re-derives the sign convention by accident later.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from state_builder import aggregate_path_metrics, _minmax_normalize_across_candidates


def compute_cost(chosen_path: list, all_candidate_paths: list, link_metrics: dict,
                  traffic_class: str, classifier_confidence: float, rl_cfg: dict) -> dict:
    """Returns {"cost": float, "components": {...}} -- components broken out
    for logging/debugging (results/logs/rl_decisions.csv), not just the
    scalar, so a bad policy can be diagnosed (e.g. "always picking low-delay
    at the cost of high loss") instead of only seeing an opaque number.
    """
    reward_cfg = rl_cfg["reward"]
    min_conf = reward_cfg["min_confidence"]
    weights = reward_cfg["weights"].get(traffic_class) if classifier_confidence >= min_conf else None
    if weights is None:
        weights = reward_cfg["default_weights"]
    w_bw, w_delay, w_loss, w_jitter, w_hop = weights

    per_path = [aggregate_path_metrics(p, link_metrics) for p in all_candidate_paths]
    chosen_idx = all_candidate_paths.index(chosen_path)

    bw_norm = _minmax_normalize_across_candidates(
        [m["bottleneck_bandwidth"] for m in per_path], higher_is_better=True)
    delay_norm = _minmax_normalize_across_candidates(
        [m["total_delay"] for m in per_path], higher_is_better=False)
    loss_norm = _minmax_normalize_across_candidates(
        [m["total_loss"] for m in per_path], higher_is_better=False)
    jitter_norm = _minmax_normalize_across_candidates(
        [m["total_jitter"] for m in per_path], higher_is_better=False)
    hop_norm = _minmax_normalize_across_candidates(
        [float(m["hop_count"]) for m in per_path], higher_is_better=False)

    # _minmax_normalize_across_candidates returns a "goodness" score (1=best)
    # uniformly for every metric regardless of its higher_is_better direction
    # -- that's the whole point of the parameter. So every cost term here is
    # (1 - goodness), not just bandwidth's. (Caught by
    # tests/test_rl_reward_differentiation.py: Path A, objectively best on
    # delay/loss/jitter/hops, was scoring as the WORST option for every
    # traffic class until this was fixed -- see that test file's history.)
    bw_cost = 1 - bw_norm[chosen_idx]
    delay_cost = 1 - delay_norm[chosen_idx]
    loss_cost = 1 - loss_norm[chosen_idx]
    jitter_cost = 1 - jitter_norm[chosen_idx]
    hop_cost = 1 - hop_norm[chosen_idx]

    base_cost = (w_bw * bw_cost + w_delay * delay_cost + w_loss * loss_cost
                 + w_jitter * jitter_cost + w_hop * hop_cost)

    chosen_util = per_path[chosen_idx]["max_utilization"]
    congestion_penalty = 0.0
    if chosen_util >= reward_cfg["congestion_utilization_threshold"]:
        congestion_penalty = base_cost * (reward_cfg["congestion_penalty"] - 1.0)

    total_cost = base_cost + congestion_penalty

    return {
        "cost": total_cost,
        "components": {
            "bw_cost": bw_cost, "delay_cost": delay_cost, "loss_cost": loss_cost,
            "jitter_cost": jitter_cost, "hop_cost": hop_cost,
            "congestion_penalty": congestion_penalty,
            "weights_used": weights, "chosen_utilization": chosen_util,
        },
    }


def compute_reward(chosen_path: list, all_candidate_paths: list, link_metrics: dict,
                    traffic_class: str, classifier_confidence: float, rl_cfg: dict) -> dict:
    """Sign-flipped wrapper -- see module docstring on the argmin->argmax
    convention change. Use THIS function from rl/env.py and rl/agent_server.py,
    not compute_cost directly, so the sign convention lives in exactly one place."""
    result = compute_cost(chosen_path, all_candidate_paths, link_metrics,
                           traffic_class, classifier_confidence, rl_cfg)
    result["reward"] = -result["cost"]
    return result
