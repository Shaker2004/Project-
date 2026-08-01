#!/usr/bin/env python3
"""
test_topology_variants.py -- PART OF THE PROBLEM-3 FIX. Verifies:
  1. The real config/topology_variants.yaml loads and passes all integrity
     checks (no train/holdout overlap, no cache_path/name collisions, every
     topo_config file exists).
  2. Each declared topology's underlying circulant graph is actually
     connected/biconnected (a config typo could otherwise produce a
     disconnected "topology" that would silently break routing).
  3. validate_variants() actually REJECTS a synthetic train/holdout overlap
     and a synthetic cache_path collision -- not just that the real file
     happens to pass (a validator that always says "ok" regardless of input
     would also make check #1 pass).

Run: python3 tests/test_topology_variants.py
"""
import sys
from pathlib import Path

import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "topology"))
from topology_variants import load_variants, validate_variants, TopologyVariant, load_yaml
from graph_utils import build_circulant_edges


def test_real_variants_file_loads_and_validates():
    variants = load_variants("config/topology_variants.yaml")
    assert len(variants["train"]) >= 2, "expected at least 2 train topologies"
    assert len(variants["holdout"]) >= 2, "expected at least 2 holdout topologies"
    return variants


def test_no_overlap_between_train_and_holdout(variants):
    train_configs = {v.topo_config for v in variants["train"]}
    holdout_configs = {v.topo_config for v in variants["holdout"]}
    assert not (train_configs & holdout_configs), \
        f"a topology is listed in BOTH train and holdout: {train_configs & holdout_configs}"


def test_every_topology_graph_is_connected_and_biconnected(variants):
    for v in variants["train"] + variants["holdout"]:
        cfg = load_yaml(v.topo_config)
        n = cfg["network"]["num_switches"]
        sl = cfg["switch_links"]
        edges = build_circulant_edges(n, sl["ring_step"], sl["chord_step"], sl["chord_stride"])
        G = nx.Graph()
        G.add_nodes_from(range(1, n + 1))
        G.add_edges_from(edges)
        assert nx.is_connected(G), f"{v.name}'s topology graph is not connected"
        assert nx.is_biconnected(G), f"{v.name}'s topology graph is not biconnected " \
                                      f"(a single link failure could partition it)"


def test_validator_rejects_synthetic_overlap():
    """Proves validate_variants() actually enforces the no-overlap rule
    instead of being a no-op that only ever says 'fine'."""
    base_dir = Path(".")
    shared = TopologyVariant("dup", "config/topology_config.yaml",
                              "rl/precomputed_paths.json", 6, "train")
    also_shared = TopologyVariant("dup_holdout", "config/topology_config.yaml",
                                   "rl/precomputed_paths_other.json", 6, "holdout")
    try:
        validate_variants([shared], [also_shared], base_dir)
        raise AssertionError("validate_variants() should have raised on train/holdout overlap")
    except ValueError as e:
        assert "BOTH train and holdout" in str(e)


def test_validator_rejects_synthetic_cache_path_collision():
    base_dir = Path(".")
    a = TopologyVariant("a", "config/topology_config.yaml", "rl/same_cache.json", 6, "train")
    b = TopologyVariant("b", "config/topology_config_small.yaml", "rl/same_cache.json", 4, "holdout")
    try:
        validate_variants([a], [b], base_dir)
        raise AssertionError("validate_variants() should have raised on cache_path collision")
    except ValueError as e:
        assert "duplicate cache_path" in str(e)


def test_validator_rejects_missing_topo_config_file():
    base_dir = Path(".")
    bad = TopologyVariant("nope", "config/this_file_does_not_exist.yaml",
                           "rl/x.json", 6, "train")
    try:
        validate_variants([bad], [], base_dir)
        raise AssertionError("validate_variants() should have raised on missing topo_config file")
    except FileNotFoundError:
        pass


def run():
    checks = []
    try:
        variants = test_real_variants_file_loads_and_validates()
        checks.append(("real config/topology_variants.yaml loads + validates", True, ""))
    except Exception as e:
        checks.append(("real config/topology_variants.yaml loads + validates", False, str(e)))
        variants = None

    if variants is not None:
        for name, fn in [
            ("no overlap between train and holdout", lambda: test_no_overlap_between_train_and_holdout(variants)),
            ("every topology graph connected + biconnected", lambda: test_every_topology_graph_is_connected_and_biconnected(variants)),
        ]:
            try:
                fn()
                checks.append((name, True, ""))
            except Exception as e:
                checks.append((name, False, str(e)))

    for name, fn in [
        ("validator rejects synthetic train/holdout overlap", test_validator_rejects_synthetic_overlap),
        ("validator rejects synthetic cache_path collision", test_validator_rejects_synthetic_cache_path_collision),
        ("validator rejects missing topo_config file", test_validator_rejects_missing_topo_config_file),
    ]:
        try:
            fn()
            checks.append((name, True, ""))
        except Exception as e:
            checks.append((name, False, str(e)))

    all_ok = True
    for name, ok, msg in checks:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}" + (f" -- {msg}" if msg else ""))
        all_ok = all_ok and ok
    return all_ok


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    ok = run()
    sys.exit(0 if ok else 1)
