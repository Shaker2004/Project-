#!/usr/bin/env python3
"""
test_congestion_seed_diversity.py -- PART OF THE PROBLEM-3 FIX. Regression
test for the bug documented in rl/link_state_simulator.py's reset()
docstring and docs/code_review_findings.md Round 10: LinkStateSimulator's
rng used to be seeded once at construction (default seed=0) and never
reseeded on reset(), so EVERY episode across the entire codebase replayed
the identical congestion-injection sequence regardless of episode seed.

Proves, on the real SDNRoutingEnv (not a mock):
  1. env.reset(seed=X) twice in a row, stepped identically, produces the
     SAME utilization trace both times (reproducibility -- and the
     precondition rl/compare_dqn_vs_dijkstra.py's paired-fairness design
     depends on).
  2. env.reset(seed=X) vs env.reset(seed=Y) with X != Y produces a
     DIFFERENT utilization trace (the actual fix -- this assertion would
     have FAILED before the fix, since both traces were always identical
     regardless of seed).
  3. env.reset() with NO seed argument still runs without raising (the
     backward-compatibility guarantee for any caller that never passes a
     seed).

Run: python3 tests/test_congestion_seed_diversity.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rl"))
from env import SDNRoutingEnv


def _utilization_trace(seed, n_steps=40, action=0):
    env = SDNRoutingEnv()
    env.reset(seed=seed)
    trace = []
    for _ in range(n_steps):
        env.step(action)
        total_util = sum(l["utilization"] for l in env.sim.get_link_metrics().values())
        trace.append(round(total_util, 8))
    return trace


def test_same_seed_is_reproducible():
    t1 = _utilization_trace(4242)
    t2 = _utilization_trace(4242)
    assert t1 == t2, "same seed produced two different congestion traces -- reproducibility broken"


def test_different_seeds_diverge():
    t1 = _utilization_trace(1)
    t2 = _utilization_trace(2)
    assert t1 != t2, ("different seeds produced IDENTICAL congestion traces -- this is exactly "
                       "the Round-10 bug (LinkStateSimulator rng never reseeded), it should be fixed")
    # Not just different at t=0 by luck -- check meaningful divergence across the trace.
    n_diff = sum(1 for a, b in zip(t1, t2) if a != b)
    assert n_diff > len(t1) * 0.5, \
        f"only {n_diff}/{len(t1)} steps differ between seeds -- suspiciously close to identical"


def test_reset_without_seed_still_works():
    env = SDNRoutingEnv()
    obs, info = env.reset()  # no seed argument at all
    obs2, reward, terminated, truncated, info2 = env.step(0)
    assert obs is not None and obs2 is not None


def test_fix_holds_across_a_holdout_topology_too():
    """Same property, but on one of the Problem-3 holdout topologies -- the
    fix lives in link_state_simulator.py/env.py, not in any
    topology-specific code, so it should hold everywhere."""
    def trace_on(topo_config, cache_path, cutoff, seed):
        env = SDNRoutingEnv(topo_config_path=topo_config, cache_path_override=cache_path,
                             cutoff_hops_override=cutoff)
        env.reset(seed=seed)
        vals = []
        for _ in range(20):
            env.step(0)
            vals.append(round(sum(l["utilization"] for l in env.sim.get_link_metrics().values()), 8))
        return vals

    args = ("config/topology_config_holdout_large.yaml",
             "rl/precomputed_paths_mesh20_holdout.json", 8)
    t1 = trace_on(*args, seed=11)
    t2 = trace_on(*args, seed=11)
    t3 = trace_on(*args, seed=12)
    assert t1 == t2, "same-seed reproducibility fails on holdout topology"
    assert t1 != t3, "different-seed diversity fails on holdout topology"


def run():
    checks = [
        ("same seed -> reproducible congestion trace", test_same_seed_is_reproducible),
        ("different seeds -> diverging congestion traces (the fix)", test_different_seeds_diverge),
        ("reset() with no seed still works (backward compat)", test_reset_without_seed_still_works),
        ("fix also holds on a holdout topology", test_fix_holds_across_a_holdout_topology_too),
    ]
    all_ok = True
    for name, fn in checks:
        try:
            fn()
            print(f"[PASS] {name}")
        except Exception as e:
            print(f"[FAIL] {name} -- {e}")
            all_ok = False
    return all_ok


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    ok = run()
    sys.exit(0 if ok else 1)
