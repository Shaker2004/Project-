#!/usr/bin/env python3
"""
test_forwarding_logic.py -- proves the loop-prevention fix actually prevents
loops on the REAL 12-switch topology (which has 7 independent cycles,
confirmed during review), and that path_to_hop_actions() produces a valid,
usable hop sequence.

Run: python3 tests/test_forwarding_logic.py
"""
import sys
from pathlib import Path

import networkx as nx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "topology"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ryu_app"))
from graph_utils import build_circulant_edges  # noqa: E402
from forwarding_logic import (compute_spanning_tree, is_edge_port,  # noqa: E402
                               tree_ports_for_switch, path_to_hop_actions)


def build_real_net_graph():
    """Mirrors exactly what stats_and_forwarding.py's _refresh_topology()
    builds from live Ryu discovery, but from the static config (no Ryu
    needed) -- same graph, same dpid_port_map contract, arbitrary but
    consistent port numbers (1, 2, 3... per switch in edge-add order,
    which is what real OpenFlow port numbers would also look like)."""
    root = Path(__file__).resolve().parent.parent
    cfg = yaml.safe_load(open(root / "config" / "topology_config.yaml"))
    n = cfg["network"]["num_switches"]
    sl = cfg["switch_links"]
    edges = build_circulant_edges(n, sl["ring_step"], sl["chord_step"], sl["chord_stride"])

    G = nx.Graph()
    G.add_nodes_from(range(1, n + 1))
    next_port = {i: 1 for i in range(1, n + 1)}
    for u, v in edges:
        port_u, port_v = next_port[u], next_port[v]
        next_port[u] += 1
        next_port[v] += 1
        G.add_edge(u, v, dpid_port_map={u: port_u, v: port_v})
    return G


def test_spanning_tree_is_loop_free():
    print("=== Test 1: spanning tree of the real topology is loop-free ===")
    G = build_real_net_graph()
    print(f"  original graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges "
          f"(cyclomatic complexity: {G.number_of_edges() - G.number_of_nodes() + 1})")
    tree = compute_spanning_tree(G)
    is_tree = nx.is_tree(tree) if tree.number_of_nodes() > 0 else False
    covers_all = set(tree.nodes()) == set(G.nodes())
    print(f"  spanning tree: {tree.number_of_nodes()} nodes, {tree.number_of_edges()} edges")
    print(f"  is actually a tree (loop-free): {'PASS' if is_tree else 'FAIL'}")
    print(f"  covers all 12 switches: {'PASS' if covers_all else 'FAIL'}")
    return is_tree and covers_all


def test_flood_restricted_to_tree_has_no_cycle():
    print("\n=== Test 2: flooding restricted to tree ports cannot loop ===")
    G = build_real_net_graph()
    tree = compute_spanning_tree(G)

    allowed_edges = set()
    for dpid in G.nodes():
        tree_ports = tree_ports_for_switch(tree, G, dpid)
        for neighbor in G.neighbors(dpid):
            data = G.get_edge_data(dpid, neighbor)
            port = data["dpid_port_map"].get(dpid)
            if port in tree_ports:
                allowed_edges.add(tuple(sorted((dpid, neighbor))))

    restricted_graph = nx.Graph()
    restricted_graph.add_nodes_from(G.nodes())
    restricted_graph.add_edges_from(allowed_edges)
    no_cycle = nx.is_forest(restricted_graph)
    print(f"  restricted flood graph: {len(allowed_edges)} edges "
          f"(down from {G.number_of_edges()} in full topology)")
    print(f"  restricted flood graph is a forest (no possible loop): "
          f"{'PASS' if no_cycle else 'FAIL'}")
    return no_cycle


def test_path_to_hop_actions_correctness():
    print("\n=== Test 3: path_to_hop_actions produces a valid, consistent hop sequence ===")
    G = build_real_net_graph()
    path = nx.shortest_path(G, 1, 8)
    hops = path_to_hop_actions(G, path)

    correct_length = len(hops) == len(path) - 1
    correct_dpids = [h[0] for h in hops] == path[:-1]

    ports_valid = True
    for i, (dpid, out_port) in enumerate(hops):
        next_dpid = path[i + 1]
        data = G.get_edge_data(dpid, next_dpid)
        if data["dpid_port_map"][dpid] != out_port:
            ports_valid = False

    ok = correct_length and correct_dpids and ports_valid
    print(f"  path: {path}")
    print(f"  hops: {hops}")
    print(f"  correct length (len(path)-1): {'PASS' if correct_length else 'FAIL'}")
    print(f"  dpids match path prefix: {'PASS' if correct_dpids else 'FAIL'}")
    print(f"  each out_port genuinely faces the next switch in path: "
          f"{'PASS' if ports_valid else 'FAIL'}")
    return ok


def test_is_edge_port():
    print("\n=== Test 4: is_edge_port correctly distinguishes inter-switch vs host ports ===")
    G = build_real_net_graph()
    inter_switch_port = G.get_edge_data(1, list(G.neighbors(1))[0])["dpid_port_map"][1]
    is_inter_switch = not is_edge_port(G, 1, inter_switch_port)
    is_host_port = is_edge_port(G, 1, 99)
    ok = is_inter_switch and is_host_port
    print(f"  known inter-switch port correctly identified as NOT edge: "
          f"{'PASS' if is_inter_switch else 'FAIL'}")
    print(f"  unknown port (99) correctly identified as edge/host port: "
          f"{'PASS' if is_host_port else 'FAIL'}")
    return ok


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    results = [test_spanning_tree_is_loop_free(), test_flood_restricted_to_tree_has_no_cycle(),
               test_path_to_hop_actions_correctness(), test_is_edge_port()]
    all_ok = all(results)
    print(f"\n=== Overall: {'ALL TESTS PASSED' if all_ok else 'FAILURES DETECTED'} ===")
    sys.exit(0 if all_ok else 1)
