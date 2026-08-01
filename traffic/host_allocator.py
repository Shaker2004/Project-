#!/usr/bin/env python3
"""
host_allocator.py -- decide which host pairs generate which traffic class.

Reuses the exact same graph (graph_utils.build_circulant_edges) and the exact
same host<->switch numbering scheme as topology/topo.py, so a host pair chosen
here maps to the real deployed topology with no drift between "what we asked
for" and "what actually exists in Mininet".

Strategy (config: traffic_placement.strategy = "max_switch_distance"):
  For each traffic class, pick a (src, dst) host pair whose home switches are
  at graph distance >= min_hop_distance apart, deterministically seeded so
  runs are reproducible but different classes don't all collapse onto the
  same pair.
"""
import random
import sys
from pathlib import Path

import networkx as nx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "topology"))
from graph_utils import build_circulant_edges  # noqa: E402


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def build_switch_graph(topo_cfg: dict) -> nx.Graph:
    n = topo_cfg["network"]["num_switches"]
    sl = topo_cfg["switch_links"]
    edges = build_circulant_edges(n, sl["ring_step"], sl["chord_step"], sl["chord_stride"])
    G = nx.Graph()
    G.add_nodes_from(range(1, n + 1))
    G.add_edges_from(edges)
    return G


def host_to_switch_map(topo_cfg: dict) -> dict:
    """Must mirror topology/topo.py's build_network host numbering exactly:
    hosts are numbered sequentially, hosts_per_switch per switch, in switch order.
    """
    n = topo_cfg["network"]["num_switches"]
    hps = topo_cfg["network"]["hosts_per_switch"]
    mapping = {}
    host_num = 1
    for s in range(1, n + 1):
        for _ in range(hps):
            mapping[f"h{host_num}"] = s
            host_num += 1
    return mapping


class HostAllocator:
    def __init__(self, topo_config_path: str, traffic_config_path: str):
        self.topo_cfg = load_config(topo_config_path)
        self.traffic_cfg = load_config(traffic_config_path)
        self.G = build_switch_graph(self.topo_cfg)
        self.host_switch = host_to_switch_map(self.topo_cfg)
        self.hosts_by_switch = {}
        for h, s in self.host_switch.items():
            self.hosts_by_switch.setdefault(s, []).append(h)

        placement = self.topo_cfg.get("traffic_placement", {})
        self.min_hop_distance = placement.get("min_hop_distance", 2)

    def switch_distance(self, s1: int, s2: int) -> int:
        return nx.shortest_path_length(self.G, s1, s2)

    def pick_pair(self, traffic_class: str, seed: int) -> tuple:
        """Deterministic pick of (src_host, dst_host) for a given class+seed.
        Guarantees src switch != dst switch and graph distance >= min_hop_distance
        whenever the topology allows it (always true here: diameter=4, min
        distance requirement of 2 is satisfiable for the large majority of pairs).
        """
        rng = random.Random(f"{traffic_class}-{seed}")
        switches = list(self.hosts_by_switch.keys())
        candidates = []
        for s1 in switches:
            for s2 in switches:
                if s1 == s2:
                    continue
                if self.switch_distance(s1, s2) >= self.min_hop_distance:
                    candidates.append((s1, s2))
        if not candidates:  # fallback: relax constraint rather than fail
            candidates = [(s1, s2) for s1 in switches for s2 in switches if s1 != s2]

        s1, s2 = rng.choice(candidates)
        src_host = rng.choice(self.hosts_by_switch[s1])
        dst_host = rng.choice(self.hosts_by_switch[s2])
        return src_host, dst_host

    def allocate_all(self, seed: int) -> dict:
        """One (src, dst) pair per configured traffic class for this seed/cycle."""
        classes = [c["name"] for c in self.traffic_cfg["classes"]]
        return {cls: self.pick_pair(cls, seed) for cls in classes}


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    root = Path(__file__).resolve().parent.parent
    alloc = HostAllocator(str(root / "config" / "topology_config.yaml"),
                           str(root / "config" / "traffic_config.yaml"))
    for seed in (1000, 1001):
        print(f"--- seed {seed} ---")
        for cls, (src, dst) in alloc.allocate_all(seed).items():
            d = alloc.switch_distance(alloc.host_switch[src], alloc.host_switch[dst])
            print(f"  {cls:10s}: {src} (s{alloc.host_switch[src]}) -> "
                  f"{dst} (s{alloc.host_switch[dst]})  [switch distance {d}]")
