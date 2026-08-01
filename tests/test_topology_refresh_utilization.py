#!/usr/bin/env python3
"""
test_topology_refresh_utilization.py -- proves the fix for the audit finding
that _refresh_topology() wiped util_from_<dpid> attributes for EVERY edge on
ANY topology event, not just the affected link.

Can't import the real method directly (the module requires `ryu`, unavailable
in this sandbox), so this is a manual copy of the fixed rebuild-and-restore
logic from ryu_app/stats_and_forwarding.py::_refresh_topology() -- same
pattern as tests/test_utilization_tracking.py and
tests/test_static_link_config.py, kept in sync by hand. If _refresh_topology's
rebuild/restore logic changes, update both places.

Run: python3 tests/test_topology_refresh_utilization.py
"""
import networkx as nx


def refresh_topology(net_graph, switches, links, static_link_config):
    """Exact copy of the fixed clear+rebuild+restore body of
    ryu_app/stats_and_forwarding.py::_refresh_topology() (the lock itself
    isn't exercised here -- this test is about the clear/restore logic, the
    serialization fix is a concurrency property, not a data-shape one).

    `links` is a list of (u, v, port_u, port_v) tuples standing in for the
    two directional Link objects Ryu's get_link() would return for one
    physical link.
    """
    prev_util_by_edge = {}
    for u, v, data in net_graph.edges(data=True):
        util_attrs = {k: val for k, val in data.items() if k.startswith("util_from_")}
        if util_attrs:
            prev_util_by_edge[frozenset((u, v))] = (data.get("dpid_port_map", {}), util_attrs)

    net_graph.clear()
    for sw in switches:
        net_graph.add_node(sw)
    for (u, v, port_u, port_v) in links:
        existing = net_graph.get_edge_data(u, v, default={})
        port_map = dict(existing.get("dpid_port_map", {}))
        port_map[u] = port_u
        port_map[v] = port_v
        static_params = static_link_config.get((u, v)) or static_link_config.get((v, u)) or {}
        net_graph.add_edge(u, v, dpid_port_map=port_map, **static_params)

    for u, v, data in net_graph.edges(data=True):
        prev = prev_util_by_edge.get(frozenset((u, v)))
        if prev is None:
            continue
        prev_port_map, util_attrs = prev
        if prev_port_map == data.get("dpid_port_map", {}):
            net_graph.add_edge(u, v, **util_attrs)
    return net_graph


def run():
    all_ok = True
    net_graph = nx.Graph()

    print("=== Setup: 3 switches, links 1-2 and 2-3, both with measured utilization ===")
    net_graph = refresh_topology(net_graph, [1, 2, 3],
                                  [(1, 2, 10, 20), (2, 3, 21, 30)], {})
    net_graph.add_edge(1, 2, util_from_1=0.42)
    net_graph.add_edge(2, 3, util_from_2=0.77)

    print("\n=== Test 1 (audit finding #1): an UNRELATED topology event (switch 4 "
          "joins via a new link 3-4) must not wipe utilization on 1-2 / 2-3 ===")
    net_graph = refresh_topology(net_graph, [1, 2, 3, 4],
                                  [(1, 2, 10, 20), (2, 3, 21, 30), (3, 4, 31, 40)], {})
    util_1_2 = net_graph.get_edge_data(1, 2).get("util_from_1")
    util_2_3 = net_graph.get_edge_data(2, 3).get("util_from_2")
    ok1 = util_1_2 == 0.42 and util_2_3 == 0.77
    all_ok &= ok1
    print(f"  util_from_1 on 1-2: {util_1_2} (expected 0.42), "
          f"util_from_2 on 2-3: {util_2_3} (expected 0.77) -> {'PASS' if ok1 else 'FAIL'}")

    print("\n=== Test 2: the brand-new edge 3-4 must start with NO stale utilization ===")
    new_edge_data = net_graph.get_edge_data(3, 4)
    ok2 = not any(k.startswith("util_from_") for k in new_edge_data)
    all_ok &= ok2
    print(f"  edge 3-4 data: {new_edge_data} -> {'PASS' if ok2 else 'FAIL'}")

    print("\n=== Test 3 (safety net for the fix): a port-remap on 1-2 (e.g. after a "
          "flap where port_no got reused for a different neighbor) MUST drop the "
          "old utilization rather than misattribute it to the new mapping ===")
    net_graph = refresh_topology(net_graph, [1, 2, 3, 4],
                                  [(1, 2, 99, 20), (2, 3, 21, 30), (3, 4, 31, 40)], {})
    util_1_2_after_remap = net_graph.get_edge_data(1, 2).get("util_from_1")
    ok3 = util_1_2_after_remap is None
    all_ok &= ok3
    print(f"  util_from_1 on remapped 1-2: {util_1_2_after_remap} (expected None) "
          f"-> {'PASS' if ok3 else 'FAIL'}")

    print("\n=== Test 4: the port remap on 1-2 must not affect the unrelated 2-3 edge ===")
    util_2_3_after_remap = net_graph.get_edge_data(2, 3).get("util_from_2")
    ok4 = util_2_3_after_remap == 0.77
    all_ok &= ok4
    print(f"  util_from_2 on 2-3: {util_2_3_after_remap} (expected 0.77) -> "
          f"{'PASS' if ok4 else 'FAIL'}")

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
