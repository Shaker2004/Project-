#!/usr/bin/env python3
"""
graph_utils.py -- pure-Python topology generation logic, no Mininet import.
Kept separate from topo.py so analysis/graph_analysis.py can validate the
topology's graph properties without needing Mininet/OVS installed.
"""


def build_circulant_edges(num_switches: int, ring_step: int, chord_step: int,
                           chord_stride: int):
    """Generate circulant-graph edges C_n(ring_step, chord_step), chords only
    applied every `chord_stride`-th node. Returns sorted list of 1-indexed
    (i, j) tuples, deduplicated.
    """
    n = num_switches
    edges = set()

    for i in range(1, n + 1):
        j = ((i - 1 + ring_step) % n) + 1
        edges.add(tuple(sorted((i, j))))

    for i in range(1, n + 1, chord_stride):
        j = ((i - 1 + chord_step) % n) + 1
        if i != j:
            edges.add(tuple(sorted((i, j))))

    return sorted(edges)
