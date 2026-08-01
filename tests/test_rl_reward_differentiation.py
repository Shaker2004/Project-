#!/usr/bin/env python3
"""
test_rl_reward_differentiation.py -- proves the class-dependent reward
weights (config/rl_config.yaml `reward.weights`) actually produce DIFFERENT
preferred paths for different traffic classes given the EXACT SAME three
candidate paths and network conditions. This is the concrete, testable form
of the spec requirement "routing must depend on traffic class" -- not just a
weights table that looks reasonable, but one that provably changes behavior.

Scenario: three candidate paths with a clear tradeoff --
  Path A: low delay, low bandwidth, low jitter   (short, thin link)
  Path B: high bandwidth, higher delay             (long, fat link)
  Path C: balanced, but worse loss

Expect (given config/rl_config.yaml's weights): voip and video prefer Path A
(delay/jitter-sensitive), ftp/bulk_tcp prefer Path B (bandwidth-sensitive),
dns prefers whichever has fewer hops.

Run: python3 tests/test_rl_reward_differentiation.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rl"))
from reward import compute_reward  # noqa: E402
import yaml


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def run():
    rl_cfg = load_yaml(str(Path(__file__).resolve().parent.parent / "config" / "rl_config.yaml"))

    # Synthetic 3-hop / 4-hop / 2-hop candidate paths over a small link set.
    path_A = [1, 2, 3]         # 2 hops -- low delay, thin bandwidth
    path_B = [1, 4, 5, 3]      # 3 hops -- high bandwidth, higher delay
    path_C = [1, 6, 7, 8, 3]   # 4 hops -- balanced but lossy
    candidates = [path_A, path_B, path_C]

    link_metrics = {
        "1-2": {"bandwidth_mbps": 20, "delay_ms": 2, "loss_percent": 0.1, "jitter_ms": 0.5, "utilization": 0.2},
        "2-3": {"bandwidth_mbps": 20, "delay_ms": 2, "loss_percent": 0.1, "jitter_ms": 0.5, "utilization": 0.2},
        "1-4": {"bandwidth_mbps": 150, "delay_ms": 8, "loss_percent": 0.2, "jitter_ms": 1.0, "utilization": 0.1},
        "4-5": {"bandwidth_mbps": 150, "delay_ms": 8, "loss_percent": 0.2, "jitter_ms": 1.0, "utilization": 0.1},
        "5-3": {"bandwidth_mbps": 150, "delay_ms": 8, "loss_percent": 0.2, "jitter_ms": 1.0, "utilization": 0.1},
        "1-6": {"bandwidth_mbps": 60, "delay_ms": 5, "loss_percent": 2.0, "jitter_ms": 3.0, "utilization": 0.3},
        "6-7": {"bandwidth_mbps": 60, "delay_ms": 5, "loss_percent": 2.0, "jitter_ms": 3.0, "utilization": 0.3},
        "7-8": {"bandwidth_mbps": 60, "delay_ms": 5, "loss_percent": 2.0, "jitter_ms": 3.0, "utilization": 0.3},
        "8-3": {"bandwidth_mbps": 60, "delay_ms": 5, "loss_percent": 2.0, "jitter_ms": 3.0, "utilization": 0.3},
    }

    labels = {0: "Path A (2-hop, low-delay, thin)", 1: "Path B (3-hop, fat pipe)",
              2: "Path C (4-hop, lossy)"}

    print(f"{'Class':10s} | {'Best path':35s} | rewards for A / B / C")
    print("-" * 90)
    preferred = {}
    for traffic_class in sorted(rl_cfg["reward"]["weights"].keys()):
        rewards = []
        for path in candidates:
            result = compute_reward(path, candidates, link_metrics, traffic_class,
                                     classifier_confidence=0.95, rl_cfg=rl_cfg)
            rewards.append(result["reward"])
        best_idx = max(range(3), key=lambda i: rewards[i])
        preferred[traffic_class] = best_idx
        r_str = " / ".join(f"{r:.3f}" for r in rewards)
        print(f"{traffic_class:10s} | {labels[best_idx]:35s} | {r_str}")

    print()
    all_ok = True

    check1 = preferred["voip"] == 0  # low delay/jitter -> Path A
    all_ok &= check1
    print(f"Test: voip prefers low-delay/jitter Path A -> {'PASS' if check1 else 'FAIL'}")

    check2 = preferred["ftp"] == 1 and preferred["bulk_tcp"] == 1  # high bw -> Path B
    all_ok &= check2
    print(f"Test: ftp/bulk_tcp prefer high-bandwidth Path B -> {'PASS' if check2 else 'FAIL'}")

    check3 = preferred["dns"] == 0  # fewest hops -> Path A (2 hops)
    all_ok &= check3
    print(f"Test: dns prefers shortest-hop Path A -> {'PASS' if check3 else 'FAIL'}")

    check4 = len(set(preferred.values())) > 1  # not all classes agree
    all_ok &= check4
    print(f"Test: different classes actually disagree on the best path "
          f"(not a coincidence where weights don't matter) -> {'PASS' if check4 else 'FAIL'}")

    print(f"\n=== Overall: {'ALL TESTS PASSED' if all_ok else 'FAILURES DETECTED'} ===")
    return all_ok


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    ok = run()
    sys.exit(0 if ok else 1)
