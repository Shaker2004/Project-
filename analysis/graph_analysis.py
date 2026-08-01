#!/usr/bin/env python3
"""
graph_analysis.py -- Validate the topology's routing-diversity properties
BEFORE any Mininet/Ryu code runs. Pure networkx, no SDN dependencies, so it
can be run in any Python environment to sanity-check a topology change.

Produces:
  results/graphs/topology_diagram.png
  results/logs/topology_analysis_report.txt  (also printed to stdout)
"""
import itertools
import statistics
import sys
from pathlib import Path

import networkx as nx
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "topology"))
from graph_utils import build_circulant_edges  # reuse the exact same generator as topo.py


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_graph(cfg: dict) -> nx.Graph:
    n = cfg["network"]["num_switches"]
    sl = cfg["switch_links"]
    edges = build_circulant_edges(n, sl["ring_step"], sl["chord_step"], sl["chord_stride"])
    G = nx.Graph()
    G.add_nodes_from([f"s{i}" for i in range(1, n + 1)])
    G.add_edges_from([(f"s{i}", f"s{j}") for i, j in edges])
    return G


def analyze(G: nx.Graph, max_paths_per_pair: int = 20):
    report = []
    n = G.number_of_nodes()
    m = G.number_of_edges()
    report.append(f"Nodes (switches): {n}")
    report.append(f"Edges (inter-switch links): {m}")
    degrees = dict(G.degree())
    report.append(f"Degree sequence: {sorted(degrees.values())}")
    report.append(f"Min degree: {min(degrees.values())}, Max degree: {max(degrees.values())}")

    report.append(f"Is connected: {nx.is_connected(G)}")
    report.append(f"Node connectivity (min switches to disconnect graph): {nx.node_connectivity(G)}")
    report.append(f"Edge connectivity (min links to disconnect graph): {nx.edge_connectivity(G)}")
    articulation_points = list(nx.articulation_points(G))
    report.append(f"Articulation points (single points of failure): "
                   f"{articulation_points if articulation_points else 'NONE'}")
    bridges = list(nx.bridges(G))
    report.append(f"Bridges (single links whose loss disconnects graph): "
                   f"{bridges if bridges else 'NONE'}")

    diam = nx.diameter(G)
    radius = nx.radius(G)
    avg_sp = nx.average_shortest_path_length(G)
    report.append(f"Diameter: {diam}")
    report.append(f"Radius: {radius}")
    report.append(f"Average shortest path length: {avg_sp:.3f} hops")

    # Path redundancy: for every pair, count of edge-disjoint paths (Menger),
    # count of simple paths up to length diam+2 (bounded for tractability),
    # AND genuine shortest-path multiplicity (for ECMP relevance specifically)
    pairs = list(itertools.combinations(G.nodes(), 2))
    edge_disjoint_counts = []
    simple_path_counts = []
    shortest_path_counts = []
    shortest_lengths = []
    for u, v in pairs:
        edp = len(list(nx.edge_disjoint_paths(G, u, v)))
        edge_disjoint_counts.append(edp)
        sl_ = nx.shortest_path_length(G, u, v)
        shortest_lengths.append(sl_)
        paths = list(itertools.islice(
            nx.all_simple_paths(G, u, v, cutoff=diam + 2), max_paths_per_pair))
        simple_path_counts.append(len(paths))
        # FIX (mislabeled metric found in review): the line below is the
        # metric that's actually relevant to "does this pair have an ECMP
        # choice" -- genuine SHORTEST-path multiplicity via
        # nx.all_shortest_paths, NOT a count of all_simple_paths bounded by
        # an arbitrary cutoff+cap (which was being reported under a
        # "shortest path" label further down despite measuring something
        # different -- a simple-path count is always >= the shortest-path
        # count, so the old "<=1" check was a weaker, non-equivalent
        # condition that happened to still read 0/66 on this topology, but
        # would not necessarily be correct on a different one).
        n_shortest = len(list(nx.all_shortest_paths(G, u, v)))
        shortest_path_counts.append(n_shortest)

    report.append(f"\n--- Path redundancy across all {len(pairs)} switch pairs ---")
    report.append(f"Avg edge-disjoint paths per pair: {statistics.mean(edge_disjoint_counts):.2f}")
    report.append(f"Min edge-disjoint paths per pair: {min(edge_disjoint_counts)}")
    report.append(f"Avg simple paths per pair (capped at {max_paths_per_pair}, "
                   f"cutoff={diam+2} hops, NOT shortest paths specifically): "
                   f"{statistics.mean(simple_path_counts):.2f}")
    report.append(f"Avg GENUINE shortest paths per pair (nx.all_shortest_paths, "
                   f"exact hop-count ties only): {statistics.mean(shortest_path_counts):.2f}")
    report.append(f"Pairs with only 1 genuine shortest path (no ECMP choice at "
                   f"hop-count level): "
                   f"{sum(1 for c in shortest_path_counts if c <= 1)} / {len(pairs)}")

    # Betweenness centrality -> which switches would carry disproportionate
    # load under shortest-path routing (link-utilization balance indicator)
    bc = nx.betweenness_centrality(G, normalized=True)
    bc_sorted = sorted(bc.items(), key=lambda x: -x[1])
    report.append(f"\n--- Betweenness centrality (shortest-path load concentration) ---")
    for node, val in bc_sorted:
        report.append(f"  {node}: {val:.3f}")
    spread = max(bc.values()) - min(bc.values())
    report.append(f"Betweenness spread (max-min): {spread:.3f} "
                   f"({'balanced' if spread < 0.15 else 'some hot switches -- expected, gives RL agent something to route around'})")

    return "\n".join(report), {
        "diameter": diam, "avg_shortest_path": avg_sp,
        "avg_edge_disjoint": statistics.mean(edge_disjoint_counts),
        "min_edge_disjoint": min(edge_disjoint_counts),
        "articulation_points": articulation_points, "bridges": bridges,
    }


def draw(G: nx.Graph, outfile: str):
    pos = nx.circular_layout(G)
    plt.figure(figsize=(9, 9))
    nx.draw_networkx_nodes(G, pos, node_size=900, node_color="#2b6cb0")
    nx.draw_networkx_labels(G, pos, font_color="white", font_weight="bold")
    ring_edges, chord_edges = [], []
    nodes_order = [f"s{i}" for i in range(1, G.number_of_nodes() + 1)]
    idx = {name: i for i, name in enumerate(nodes_order)}
    for u, v in G.edges():
        if abs(idx[u] - idx[v]) in (1, G.number_of_nodes() - 1):
            ring_edges.append((u, v))
        else:
            chord_edges.append((u, v))
    nx.draw_networkx_edges(G, pos, edgelist=ring_edges, width=2, edge_color="#2d3748")
    nx.draw_networkx_edges(G, pos, edgelist=chord_edges, width=1.5, edge_color="#e53e3e",
                            style="dashed")
    plt.title("12-Switch Resilient Mesh Topology -- Circulant Graph C12(1,3)\n"
              "solid = ring links, dashed red = redundancy chords", fontsize=11)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(outfile, dpi=160)
    plt.close()


def main():
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(str(root / "config" / "topology_config.yaml"))
    G = build_graph(cfg)
    report, metrics = analyze(G)

    out_dir = root / "results"
    (out_dir / "graphs").mkdir(parents=True, exist_ok=True)
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)

    draw(G, str(out_dir / "graphs" / "topology_diagram.png"))
    with open(out_dir / "logs" / "topology_analysis_report.txt", "w") as f:
        f.write(report + "\n")

    print(report)
    print(f"\nDiagram saved to {out_dir / 'graphs' / 'topology_diagram.png'}")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
