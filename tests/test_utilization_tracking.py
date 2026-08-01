#!/usr/bin/env python3
"""
test_utilization_tracking.py -- proves the utilization-computation algorithm
used in ryu_app/stats_and_forwarding.py::_update_utilization() is correct.

Can't import the real method directly (the module requires `ryu`, unavailable
in this sandbox), so this is an exact manual copy of the algorithm -- same
pattern as tests/test_static_link_config.py, kept in sync by hand. If
_update_utilization's logic changes, update both places.

Fixes the bug found in review: estimated_utilization was never computed
anywhere, so RLBridge/_build_link_metrics always read back the 0.0 default,
making the 'utilization' feature in rl/state_builder.py's state vector
structurally dead in live mode.

Run: python3 tests/test_utilization_tracking.py
"""
import networkx as nx


def update_utilization(net_graph, prev_samples: dict, dpid, port_no, ts, tx_bytes):
    """Exact copy of ryu_app/stats_and_forwarding.py::_update_utilization's
    algorithm (post round-3 fix: stores per-direction util_from_<dpid> keys
    instead of a single shared key), parameterized to take net_graph/
    prev_samples explicitly instead of via self, so it's testable without a
    Ryu app instance."""
    key = (dpid, port_no)
    prev = prev_samples.get(key)
    prev_samples[key] = (ts, tx_bytes)
    if prev is None:
        return
    prev_ts, prev_tx_bytes = prev
    dt = ts - prev_ts
    if dt <= 0:
        return
    delta_bytes = tx_bytes - prev_tx_bytes
    if delta_bytes < 0:
        return
    rate_mbps = (delta_bytes * 8) / (dt * 1e6)

    for neighbor in list(net_graph.neighbors(dpid)):
        data = net_graph.get_edge_data(dpid, neighbor)
        if data.get("dpid_port_map", {}).get(dpid) != port_no:
            continue
        link_bw_mbps = data.get("bandwidth_mbps", 100.0)
        utilization = min(1.0, rate_mbps / max(link_bw_mbps, 1e-6))
        net_graph.add_edge(dpid, neighbor, **{f"util_from_{dpid}": utilization})
        break


def build_link_metrics(net_graph):
    """Exact copy of the fixed _build_link_metrics: max of both directions."""
    link_metrics = {}
    for u, v, data in net_graph.edges(data=True):
        util_u = data.get(f"util_from_{u}", 0.0)
        util_v = data.get(f"util_from_{v}", 0.0)
        link_metrics[f"{u}-{v}"] = {"utilization": max(util_u, util_v)}
    return link_metrics


def run():
    all_ok = True
    net_graph = nx.Graph()
    net_graph.add_edge(1, 2, dpid_port_map={1: 3, 2: 5}, bandwidth_mbps=100.0)
    prev_samples = {}

    print("=== Test 1: first sample computes nothing (no rate from a single point) ===")
    update_utilization(net_graph, prev_samples, dpid=1, port_no=3, ts=1000.0, tx_bytes=1_000_000)
    util_after_first = net_graph.get_edge_data(1, 2).get("util_from_1")
    ok1 = util_after_first is None
    all_ok &= ok1
    print(f"  util_from_1 after 1 sample: {util_after_first} -> "
          f"{'PASS' if ok1 else 'FAIL'}")

    print("\n=== Test 2: second sample computes a real rate ===")
    bytes_transferred = int(50_000_000 / 8)  # 50 Mbit in bytes over 5s -> 10 Mbps
    update_utilization(net_graph, prev_samples, dpid=1, port_no=3, ts=1005.0,
                        tx_bytes=1_000_000 + bytes_transferred)
    util = net_graph.get_edge_data(1, 2)["util_from_1"]
    expected = 0.10
    ok2 = abs(util - expected) < 0.01
    all_ok &= ok2
    print(f"  computed utilization: {util:.4f} (expected ~{expected}) -> "
          f"{'PASS' if ok2 else 'FAIL'}")

    print("\n=== Test 3: utilization clamps at 1.0 for a saturated/over-capacity link ===")
    update_utilization(net_graph, prev_samples, dpid=1, port_no=3, ts=1006.0,
                        tx_bytes=1_000_000 + bytes_transferred + 50_000_000)
    util_saturated = net_graph.get_edge_data(1, 2)["util_from_1"]
    ok3 = util_saturated == 1.0
    all_ok &= ok3
    print(f"  utilization for a massive burst: {util_saturated} -> "
          f"{'PASS' if ok3 else 'FAIL'}")

    print("\n=== Test 4: counter reset/wrap is detected and skipped, not reported as garbage ===")
    prev_util = net_graph.get_edge_data(1, 2)["util_from_1"]
    update_utilization(net_graph, prev_samples, dpid=1, port_no=3, ts=1007.0, tx_bytes=100)
    util_after_reset = net_graph.get_edge_data(1, 2)["util_from_1"]
    ok4 = util_after_reset == prev_util
    all_ok &= ok4
    print(f"  utilization unchanged after a counter reset (not corrupted): "
          f"{'PASS' if ok4 else 'FAIL'}")

    print("\n=== Test 5 (round 3 fix): asymmetric bidirectional traffic -- neither "
          "direction overwrites the other ===")
    # Node 2's port (port 5) sees a MUCH lower rate than node 1's port (port 3)
    # measured above -- e.g. a video download (1->2 heavy) vs light ACKs (2->1).
    update_utilization(net_graph, prev_samples, dpid=2, port_no=5, ts=1000.0, tx_bytes=500_000)
    update_utilization(net_graph, prev_samples, dpid=2, port_no=5, ts=1005.0,
                        tx_bytes=500_000 + int(5_000_000 / 8))  # 5 Mbit/5s = 1 Mbps = 0.01 util
    edge_data = net_graph.get_edge_data(1, 2)
    util_1 = edge_data.get("util_from_1")
    util_2 = edge_data.get("util_from_2")
    both_present = util_1 is not None and util_2 is not None
    genuinely_different = abs(util_1 - util_2) > 0.5  # 1.0 (clamped) vs ~0.01
    ok5 = both_present and genuinely_different
    all_ok &= ok5
    print(f"  util_from_1={util_1}, util_from_2={util_2}")
    print(f"  both directions present AND genuinely different (neither overwrote "
          f"the other) -> {'PASS' if ok5 else 'FAIL'}")

    print("\n=== Test 6: build_link_metrics reports the max of both directions ===")
    metrics = build_link_metrics(net_graph)
    reported = metrics["1-2"]["utilization"]
    ok6 = reported == max(util_1, util_2)
    all_ok &= ok6
    print(f"  reported utilization: {reported} (expected max({util_1}, {util_2})="
          f"{max(util_1, util_2)}) -> {'PASS' if ok6 else 'FAIL'}")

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
