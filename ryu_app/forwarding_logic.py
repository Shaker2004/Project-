#!/usr/bin/env python3
"""
forwarding_logic.py -- pure-graph forwarding logic, no Ryu/OpenFlow imports,
so it's testable in any Python environment (tests/test_forwarding_logic.py),
same separation-of-concerns reason topology/graph_utils.py exists.

FIX (critical bug found during review): stats_and_forwarding.py's
packet_in_handler previously used plain OFPP_FLOOD for any unknown
destination MAC, with no loop prevention, on a topology
(config/topology_config.yaml's circulant mesh) that has 7 independent
cycles (18 edges, 12 nodes -- confirmed via networkx during review: NOT a
tree). Flooding on a cyclic topology with no spanning tree causes a
broadcast storm -- this is the textbook failure mode plain Ryu
"simple_switch_13"-style tutorials explicitly warn only works on loop-free
topologies. This module provides the pieces to flood safely instead:
restrict flooding to a spanning tree of the inter-switch links, plus all
host-facing (edge) ports, which is loop-free by construction.

ALSO FIXES: shortest_path() existed in stats_and_forwarding.py but was never
called from packet_in_handler -- multi-hop path installation across every
switch on a path wasn't actually wired in, meaning a naive per-switch
learning table was the only thing doing any forwarding decision at all.
`path_to_hop_actions()` below turns a path (list of dpids) into "on switch
X, output port Y" instructions for every hop, used by
stats_and_forwarding.py's `_install_path()`.

CONTRACT: every edge in `net_graph` MUST carry a `dpid_port_map` attribute:
    {dpid_a: port_on_a_facing_dpid_b, dpid_b: port_on_b_facing_dpid_a}
stats_and_forwarding.py's `_refresh_topology()` populates this explicitly
when building the graph from Ryu's discovered links (Ryu reports each
physical link as two directional Link objects, both of which carry enough
info to build this unambiguously -- no "guess which endpoint is which"
heuristic needed, which is what an earlier draft of this file mistakenly did
and was corrected before being used anywhere).
"""
import networkx as nx


def compute_spanning_tree(net_graph: "nx.Graph") -> "nx.Graph":
    """Any spanning tree works for loop-prevention purposes (we don't need
    a MINIMUM spanning tree by any particular cost metric -- just loop-free
    coverage of every switch). weight=None treats every edge as equal cost."""
    if net_graph.number_of_nodes() == 0:
        return nx.Graph()
    return nx.minimum_spanning_tree(net_graph, weight=None)


def is_edge_port(net_graph: "nx.Graph", dpid, port: int) -> bool:
    """True if `port` on switch `dpid` is NOT one of its known inter-switch
    links -- i.e. it's a host-facing access port (or at least not a
    Ryu-discovered inter-switch link, which is the safe assumption for
    flooding purposes either way: only known inter-switch ports are ever
    excluded from unrestricted flood eligibility)."""
    if dpid not in net_graph:
        return True
    for neighbor in net_graph.neighbors(dpid):
        data = net_graph.get_edge_data(dpid, neighbor)
        port_map = data.get("dpid_port_map", {})
        if port_map.get(dpid) == port:
            return False
    return True


def tree_ports_for_switch(spanning_tree: "nx.Graph", net_graph: "nx.Graph", dpid) -> set:
    """Returns the set of `dpid`'s port numbers that are part of the
    spanning tree -- i.e. safe to flood out without creating a loop."""
    if dpid not in spanning_tree:
        return set()
    ports = set()
    for neighbor in spanning_tree.neighbors(dpid):
        data = net_graph.get_edge_data(dpid, neighbor)
        if data is None:
            continue
        port_map = data.get("dpid_port_map", {})
        if dpid in port_map:
            ports.add(port_map[dpid])
    return ports


def path_to_hop_actions(net_graph: "nx.Graph", path: list) -> list:
    """path: list of switch dpids, e.g. [1, 4, 3, 6, 5] (source switch to
    destination switch, both inclusive). Returns a list of (dpid, out_port)
    for every hop's OUTGOING switch (i.e. for every switch except the
    last), telling `_install_path()` which port to output on at each switch
    to follow this path toward the next switch. The last switch's out_port
    (toward the destination HOST, not another switch) must be supplied
    separately by the caller (from host_location), since that's not part
    of the inter-switch graph at all.
    """
    hops = []
    for i in range(len(path) - 1):
        dpid, next_dpid = path[i], path[i + 1]
        data = net_graph.get_edge_data(dpid, next_dpid)
        if data is None:
            raise ValueError(f"No edge between {dpid} and {next_dpid} in net_graph -- "
                              f"path is stale relative to current topology.")
        port_map = data.get("dpid_port_map", {})
        if dpid not in port_map:
            raise ValueError(f"Edge {dpid}-{next_dpid} missing dpid_port_map entry "
                              f"for {dpid} -- _refresh_topology() should always populate "
                              f"this; a partial/malformed topology discovery is the "
                              f"likely cause.")
        hops.append((dpid, port_map[dpid]))
    return hops
