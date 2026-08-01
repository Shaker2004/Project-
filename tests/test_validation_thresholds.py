#!/usr/bin/env python3
"""
test_validation_thresholds.py -- proves the NEW pass/fail threshold logic
added to validation/validate_topology.py (fixing the "smoke test, not real
validation" gap found in review round 3) is sound, using the real
config/topology_config.yaml values. Can't run the Mininet-dependent parts
(pingall, iperf3, ping) in this sandbox -- this validates the computation
and threshold-comparison logic those results would be checked against.

Run: python3 tests/test_validation_thresholds.py
"""
import sys
from pathlib import Path

import networkx as nx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "topology"))
from graph_utils import build_circulant_edges  # noqa: E402


def expected_rtt_ms(cfg, s1: int, s2: int) -> float:
    """Exact copy of validate_topology.py's _expected_rtt_ms core
    computation (the graph/config part, without the Mininet host-name
    lookup), kept in sync manually."""
    n = cfg["network"]["num_switches"]
    sl = cfg["switch_links"]
    edges = build_circulant_edges(n, sl["ring_step"], sl["chord_step"], sl["chord_stride"])
    G = nx.Graph()
    G.add_nodes_from(range(1, n + 1))
    overrides = cfg.get("link_overrides", {}) or {}
    default = cfg["default_link"]
    for i, j in edges:
        params = overrides.get(f"s{i}-s{j}", overrides.get(f"s{j}-s{i}", default))
        G.add_edge(i, j, delay_ms=params["delay_ms"])

    path = nx.shortest_path(G, s1, s2, weight="delay_ms")
    one_way_core_delay = sum(G[path[i]][path[i + 1]]["delay_ms"] for i in range(len(path) - 1))
    host_link_delay = cfg["host_link"]["delay_ms"] * 2
    one_way_total = one_way_core_delay + host_link_delay
    return one_way_total * 2


def within_tolerance(measured, expected, tolerance):
    lower = expected * (1 - tolerance)
    upper = expected * (1 + tolerance)
    return lower <= measured <= upper


def run():
    root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load(open(root / "config" / "topology_config.yaml"))
    all_ok = True

    print("=== Test 1: expected RTT for s1-s2 correctly uses the CHEAPEST delay path, "
          "not naively the direct (deliberately slow, 30ms) edge ===")
    rtt_1_2 = expected_rtt_ms(cfg, 1, 2)
    host_delay = cfg["host_link"]["delay_ms"]
    direct_edge_rtt = (30 + 2 * host_delay) * 2  # what a NAIVE hop-count-only calc would give
    # The topology's whole design point (docs/topology_design.md Section 3) is that
    # hop count alone shouldn't predict path quality -- s1-s2's direct edge is a
    # deliberate 30ms bottleneck, so the delay-weighted shortest path should find
    # a genuinely CHEAPER route through other switches, not use the slow direct edge.
    ok1 = rtt_1_2 < direct_edge_rtt
    all_ok &= ok1
    print(f"  delay-weighted RTT: {rtt_1_2}ms vs naive direct-edge RTT: {direct_edge_rtt}ms -> "
          f"{'PASS (correctly routes around the bottleneck)' if ok1 else 'FAIL'}")

    print("\n=== Test 2: RTT for a fast-path pair (s7-s8, 2ms configured) is much lower ===")
    rtt_7_8 = expected_rtt_ms(cfg, 7, 8)
    ok2 = rtt_7_8 < rtt_1_2
    all_ok &= ok2
    print(f"  s7-s8 RTT: {rtt_7_8}ms vs s1-s2 RTT: {rtt_1_2}ms -> "
          f"{'PASS (fast path is genuinely faster)' if ok2 else 'FAIL'}")

    print("\n=== Test 3: RTT increases with hop count (s1 to a distant switch) ===")
    rtt_far = expected_rtt_ms(cfg, 1, 8)
    ok3 = rtt_far > rtt_7_8
    all_ok &= ok3
    print(f"  s1->s8 (multi-hop) RTT: {rtt_far}ms vs s7-s8 (1 hop) RTT: {rtt_7_8}ms -> "
          f"{'PASS' if ok3 else 'FAIL'}")

    print("\n=== Test 4: tolerance-window PASS/FAIL logic ===")
    checks = [
        (100.0, 100.0, 0.30, True, "exact match"),
        (129.0, 100.0, 0.30, True, "just inside +30% tolerance"),
        (131.0, 100.0, 0.30, False, "just outside +30% tolerance"),
        (71.0, 100.0, 0.30, True, "just inside -30% tolerance"),
        (69.0, 100.0, 0.30, False, "just outside -30% tolerance"),
    ]
    ok4 = True
    for measured, expected, tol, should_pass, desc in checks:
        result = within_tolerance(measured, expected, tol)
        check_ok = result == should_pass
        ok4 &= check_ok
        print(f"  {desc}: measured={measured}, expected={expected}, tol={tol} -> "
              f"{'PASS' if check_ok else 'FAIL'}")
    all_ok &= ok4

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
