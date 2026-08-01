#!/usr/bin/env python3
"""
topology_variants.py -- loads and validates config/topology_variants.yaml
(PART OF THE PROBLEM-3 FIX, see docs/generalization_design.md). Pure
Python/PyYAML, no Mininet/Ryu import, same separation-of-concerns pattern as
topology/graph_utils.py -- so this can be validated in this sandbox and by
tests/test_topology_variants.py without a live lab.

Enforces, at load time (fail loudly, same "don't silently corrupt"
principle used elsewhere in this project -- e.g.
rl/path_precompute.py::load_precomputed_paths's stale-cache check):
  1. Every listed topo_config file actually exists.
  2. No topology (by resolved topo_config path) appears in BOTH "train" and
     "holdout" -- the whole point of a holdout set is that it was never
     trained on.
  3. No two entries (within or across splits) share a cache_path -- a
     collision would mean one topology's precomputed_paths.json silently
     overwrites another's.
  4. No duplicate `name` values.
"""
import sys
from pathlib import Path

import yaml


class TopologyVariant:
    __slots__ = ("name", "topo_config", "cache_path", "cutoff_hops", "split")

    def __init__(self, name: str, topo_config: str, cache_path: str,
                 cutoff_hops: int, split: str):
        self.name = name
        self.topo_config = topo_config
        self.cache_path = cache_path
        self.cutoff_hops = cutoff_hops
        self.split = split  # "train" | "holdout"

    def __repr__(self):
        return (f"TopologyVariant(name={self.name!r}, split={self.split!r}, "
                f"topo_config={self.topo_config!r}, cutoff_hops={self.cutoff_hops})")


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def _parse_split(raw_entries: list, split: str, base_dir: Path) -> list:
    variants = []
    for entry in raw_entries or []:
        for required in ("name", "topo_config", "cache_path", "cutoff_hops"):
            if required not in entry:
                raise ValueError(
                    f"[topology_variants] {split} entry {entry!r} is missing "
                    f"required field '{required}'."
                )
        variants.append(TopologyVariant(
            name=entry["name"],
            topo_config=entry["topo_config"],
            cache_path=entry["cache_path"],
            cutoff_hops=int(entry["cutoff_hops"]),
            split=split,
        ))
    return variants


def load_variants(path: str = "config/topology_variants.yaml",
                   base_dir: str = None) -> dict:
    """Returns {"train": [TopologyVariant, ...], "holdout": [TopologyVariant, ...]}.

    Raises ValueError/FileNotFoundError on any of the integrity problems
    documented in the module docstring -- never returns a silently-invalid
    registry.
    """
    path = Path(path)
    base_dir = Path(base_dir) if base_dir else path.resolve().parent.parent
    raw = load_yaml(path)

    train = _parse_split(raw.get("train"), "train", base_dir)
    holdout = _parse_split(raw.get("holdout"), "holdout", base_dir)
    all_variants = train + holdout

    validate_variants(train, holdout, base_dir)
    return {"train": train, "holdout": holdout}


def validate_variants(train: list, holdout: list, base_dir: Path) -> None:
    """Standalone so tests can feed synthetic (good/bad) lists directly
    without needing a real YAML file on disk for every case."""
    all_variants = train + holdout

    # 1. Every topo_config file must exist.
    missing = []
    for v in all_variants:
        p = Path(v.topo_config)
        full = p if p.is_absolute() else (base_dir / p)
        if not full.exists():
            missing.append((v.name, str(full)))
    if missing:
        raise FileNotFoundError(
            f"[topology_variants] topo_config file(s) not found: {missing}"
        )

    # 2. No topology may appear in both splits (resolved by real path, not
    # just string equality, so "config/x.yaml" and "./config/x.yaml"
    # wouldn't slip past as "different").
    def _resolved(v):
        p = Path(v.topo_config)
        return str((p if p.is_absolute() else (base_dir / p)).resolve())

    train_paths = {_resolved(v) for v in train}
    holdout_paths = {_resolved(v) for v in holdout}
    overlap = train_paths & holdout_paths
    if overlap:
        raise ValueError(
            f"[topology_variants] the following topology config(s) appear in "
            f"BOTH train and holdout, which defeats the purpose of a holdout "
            f"set: {sorted(overlap)}"
        )

    # 3. No two entries may share a cache_path.
    cache_paths = [v.cache_path for v in all_variants]
    dupes = {c for c in cache_paths if cache_paths.count(c) > 1}
    if dupes:
        raise ValueError(
            f"[topology_variants] duplicate cache_path value(s) across "
            f"entries -- each topology must precompute to its own file: "
            f"{sorted(dupes)}"
        )

    # 4. No duplicate names.
    names = [v.name for v in all_variants]
    dup_names = {n for n in names if names.count(n) > 1}
    if dup_names:
        raise ValueError(
            f"[topology_variants] duplicate name(s): {sorted(dup_names)}"
        )


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    variants = load_variants()
    print(f"train topologies ({len(variants['train'])}):")
    for v in variants["train"]:
        print(f"  {v}")
    print(f"holdout topologies ({len(variants['holdout'])}):")
    for v in variants["holdout"]:
        print(f"  {v}")
    print("\nAll integrity checks passed (no train/holdout overlap, "
          "no cache_path or name collisions, all topo_config files exist).")
