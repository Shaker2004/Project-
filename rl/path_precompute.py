#!/usr/bin/env python3
"""
path_precompute.py -- computes and caches K candidate paths for every
(src_switch, dst_switch) pair in the topology, ONCE, exactly like the
reference ns-3 project's env/path_precompute.py (see docs/rl_design.md
Section 2 for the credited design pattern) -- adapted here to our 12-switch
circulant mesh instead of a 6-node toy topology, and to switch-pairs instead
of a fixed 2-SD-pair setup.

Candidates are chosen from `nx.shortest_simple_paths` (Yen's algorithm,
increasing path length/weight order) up to `paths.cutoff_hops`, matching
what analysis/graph_analysis.py already validated: every switch pair has
>=3 edge-disjoint paths within the topology's diameter+2, so k_paths=3 is
achievable for all 66 switch pairs without relaxation.

Output: rl/precomputed_paths.json, keyed "src-dst" (both directions stored
separately since a path isn't necessarily symmetric under asymmetric link
costs), each a list of up to k_paths path lists (switch numbers).

Run: python3 rl/path_precompute.py --config config/rl_config.yaml
"""
import argparse
import hashlib
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "topology"))
from graph_utils import build_circulant_edges  # noqa: E402


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


# --------------------------------------------------------------------- #
# FIX (silent drift found in review): rl/precomputed_paths.json used to be
# loaded as raw JSON everywhere (env.py, agent_server.py) with NO check that
# it was still generated from the CURRENT topology_config.yaml / paths
# section of rl_config.yaml. After any topology edit, ranking_weight change,
# or reuse of an old cache file, everything downstream (training, live
# routing, the DQN-vs-Dijkstra baseline comparison) silently kept assuming
# candidate_paths[0] was still the current delay-weighted-Dijkstra baseline
# -- no crash, just quietly wrong rewards/comparisons. Fix: stamp a hash of
# the exact inputs that determine the cache's contents into the cache file
# itself, and make every consumer verify it via load_precomputed_paths()
# below instead of a bare json.load().
def _cache_fingerprint(topo_config_path: str, rl_config_path: str,
                        cutoff_hops_override: int = None) -> str:
    """Hash of the topology config file's raw bytes plus the `paths` section
    of rl_config.yaml (the only two inputs that determine precompute_all's
    output) -- not the whole rl_config.yaml, so unrelated config changes
    (e.g. DQN hyperparameters) don't force an unnecessary cache miss.

    cutoff_hops_override: PART OF THE PROBLEM-3 FIX. When a topology was
    precomputed with a per-topology cutoff (config/topology_variants.yaml's
    cutoff_hops, via rl/path_precompute.py's --cutoff-hops), the EFFECTIVE
    cutoff differs from rl_config.yaml's own paths.cutoff_hops value -- the
    fingerprint must reflect the value actually used, or a later cutoff
    change for that same topology would silently look "still fresh" to
    load_precomputed_paths(). Default None means "use rl_config.yaml's own
    value as-is", producing BYTE-IDENTICAL output to the original
    implementation for every caller that doesn't pass this."""
    h = hashlib.sha256()
    with open(topo_config_path, "rb") as f:
        h.update(f.read())
    rl_cfg = load_yaml(rl_config_path)
    paths_section = dict(rl_cfg["paths"])
    if cutoff_hops_override is not None:
        paths_section["cutoff_hops"] = cutoff_hops_override
    h.update(json.dumps(paths_section, sort_keys=True).encode("utf-8"))
    return h.hexdigest()


def load_precomputed_paths(cache_path, topo_config_path="config/topology_config.yaml",
                            rl_config_path="config/rl_config.yaml",
                            cutoff_hops_override: int = None):
    """Shared, validating loader for rl/precomputed_paths.json -- use this
    instead of a bare json.load() anywhere this cache is consumed (env.py,
    agent_server.py, and anything else that reads candidate paths).

    Raises RuntimeError if the cache's stamped fingerprint doesn't match the
    CURRENT topology_config.yaml / rl_config.yaml `paths` section, i.e. the
    cache is stale and must be regenerated -- fails loudly instead of
    silently serving paths that no longer match the current baseline
    ranking/topology (same "fail loudly, don't silently corrupt" principle
    used elsewhere in this project, e.g. PrioritizedReplayBuffer.load_into's
    capacity-mismatch check).

    Cache files written before this fix have no "meta"/"paths" envelope
    (just the flat {"src-dst": [...]} dict) -- those are accepted with a
    loud WARNING (freshness can't be verified) rather than a hard failure,
    so existing deployments don't break on upgrade; regenerate via
    `python3 rl/path_precompute.py` to get a verifiable cache.
    """
    cache_path = Path(cache_path)
    with open(cache_path) as f:
        raw = json.load(f)

    if "meta" not in raw or "paths" not in raw:
        print(f"[path_precompute] WARNING: {cache_path} has no freshness metadata "
              f"(written before the cache-validation fix) -- cannot verify it still "
              f"matches the current topology/paths config. Re-run "
              f"`python3 rl/path_precompute.py` to regenerate a verifiable cache.")
        return raw

    expected = _cache_fingerprint(topo_config_path, rl_config_path, cutoff_hops_override)
    actual = raw["meta"].get("config_fingerprint")
    if actual != expected:
        raise RuntimeError(
            f"[path_precompute] STALE CACHE: {cache_path} was generated from a "
            f"different topology_config.yaml / rl_config.yaml `paths` section "
            f"than the one currently in effect (fingerprint {actual} != "
            f"{expected}). Using it would silently drift the routing baseline, "
            f"reward computation, and DQN-vs-Dijkstra comparisons out of sync "
            f"with the current config. Re-run "
            f"`python3 rl/path_precompute.py --topo-config {topo_config_path} "
            f"--rl-config {rl_config_path}` to regenerate it."
        )
    return raw["paths"]


def build_switch_graph(topo_cfg: dict) -> nx.Graph:
    n = topo_cfg["network"]["num_switches"]
    sl = topo_cfg["switch_links"]
    edges = build_circulant_edges(n, sl["ring_step"], sl["chord_step"], sl["chord_stride"])
    G = nx.Graph()
    G.add_nodes_from(range(1, n + 1))
    for i, j in edges:
        params = (topo_cfg.get("link_overrides", {}) or {}).get(
            f"s{i}-s{j}", topo_cfg.get("link_overrides", {}).get(f"s{j}-s{i}",
            topo_cfg["default_link"]))
        G.add_edge(i, j, bandwidth_mbps=params["bandwidth_mbps"],
                   delay_ms=params["delay_ms"], loss_percent=params["loss_percent"],
                   jitter_ms=params.get("jitter_ms", 0),
                   queue_size_packets=params["queue_size_packets"])
    return G


def k_candidate_paths(G: nx.Graph, src: int, dst: int, k: int, cutoff: int,
                       ranking_weight: str):
    """Returns up to k paths, ranked by `ranking_weight`. 'hop_count' uses
    unweighted shortest_simple_paths (path length order); any edge attribute
    name (e.g. 'delay_ms') uses that as the Yen's-algorithm weight instead."""
    weight = None if ranking_weight == "hop_count" else ranking_weight
    paths = []
    try:
        generator = nx.shortest_simple_paths(G, src, dst, weight=weight)
        for path in generator:
            if len(path) - 1 > cutoff:
                if weight is None:
                    # Unweighted (hop_count) ranking: shortest_simple_paths()
                    # yields paths in non-decreasing hop-count order here, so
                    # once one path exceeds cutoff, every subsequent path is
                    # guaranteed to be >= that length too -- break is correct
                    # and avoids enumerating paths we'd never use.
                    break
                # Weighted ranking (e.g. ranking_weight="delay_ms"):
                # shortest_simple_paths() yields paths in increasing WEIGHT
                # order, not increasing hop-count order, so a longer-hop but
                # cheaper path can appear before a shorter-hop but costlier
                # one. This one path exceeds cutoff, but a later (higher
                # weight) path could still be within cutoff hops -- skip it
                # and keep scanning instead of aborting the whole search.
                continue
            paths.append(path)
            if len(paths) >= k:
                break
    except nx.NetworkXNoPath:
        pass
    return paths


def precompute_all(topo_config_path: str, rl_config_path: str,
                    cutoff_hops_override: int = None) -> dict:
    """cutoff_hops_override: PART OF THE PROBLEM-3 FIX (generalization across
    topologies of different sizes, see docs/generalization_design.md).
    cutoff_hops must scale with a topology's diameter (diameter + margin) --
    rl_config.yaml's paths.cutoff_hops is tuned for the ORIGINAL 12-switch
    topology (diameter 4) and is too small to guarantee k=3 candidate paths
    for a larger topology (e.g. the 20-switch holdout, diameter 6 -- verified
    empirically: 20/380 directed pairs fall short at cutoff=6). Default
    (None) preserves the exact previous behavior (always read from
    rl_config.yaml) for every existing caller that doesn't pass this."""
    topo_cfg = load_yaml(topo_config_path)
    rl_cfg = load_yaml(rl_config_path)
    G = build_switch_graph(topo_cfg)

    k = rl_cfg["paths"]["k_paths"]
    cutoff = cutoff_hops_override if cutoff_hops_override is not None else rl_cfg["paths"]["cutoff_hops"]
    ranking = rl_cfg["paths"]["ranking_weight"]

    result = {}
    switches = list(G.nodes())
    short_pairs = []
    for src, dst in itertools.permutations(switches, 2):
        paths = k_candidate_paths(G, src, dst, k, cutoff, ranking)
        result[f"{src}-{dst}"] = paths
        if len(paths) < k:
            short_pairs.append((src, dst, len(paths)))

    if short_pairs:
        print(f"[path_precompute] WARNING: {len(short_pairs)} pair(s) got fewer "
              f"than k={k} candidate paths within cutoff={cutoff} hops: "
              f"{short_pairs[:10]}{'...' if len(short_pairs) > 10 else ''}")
    else:
        print(f"[path_precompute] all {len(result)} switch pairs got exactly "
              f"k={k} candidate paths within cutoff={cutoff} hops.")

    return result, G


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topo-config", default="config/topology_config.yaml")
    parser.add_argument("--rl-config", default="config/rl_config.yaml")
    # PART OF THE PROBLEM-3 FIX (multi-topology generalization support, see
    # docs/generalization_design.md). Both default to None, which reproduces
    # the exact previous behavior (cache_path/cutoff_hops read only from
    # rl_config.yaml) -- existing single-topology invocations of this script
    # are completely unaffected.
    parser.add_argument("--out-path", default=None,
                         help="Override rl_config.yaml's paths.cache_path -- "
                              "needed when precomputing paths for a topology "
                              "OTHER than the default one, so each topology's "
                              "candidate-path cache goes to its own file "
                              "instead of colliding on rl/precomputed_paths.json "
                              "(see config/topology_variants.yaml).")
    parser.add_argument("--cutoff-hops", type=int, default=None,
                         help="Override rl_config.yaml's paths.cutoff_hops -- "
                              "needed for topologies whose diameter differs "
                              "materially from the topology rl_config.yaml's "
                              "default was tuned for (see "
                              "config/topology_variants.yaml's per-entry "
                              "cutoff_hops and this module's precompute_all "
                              "docstring).")
    args = parser.parse_args()

    rl_cfg = load_yaml(args.rl_config)
    result, G = precompute_all(args.topo_config, args.rl_config,
                                cutoff_hops_override=args.cutoff_hops)

    effective_cutoff = args.cutoff_hops if args.cutoff_hops is not None else rl_cfg["paths"]["cutoff_hops"]
    out_path = Path(args.out_path) if args.out_path else Path(rl_cfg["paths"]["cache_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    envelope = {
        "meta": {
            "config_fingerprint": _cache_fingerprint(args.topo_config, args.rl_config,
                                                       cutoff_hops_override=args.cutoff_hops),
            "k_paths": rl_cfg["paths"]["k_paths"],
            "cutoff_hops": effective_cutoff,
            "ranking_weight": rl_cfg["paths"]["ranking_weight"],
            "generated_at": datetime.now(timezone.utc).isoformat(),
        },
        "paths": result,
    }
    with open(out_path, "w") as f:
        json.dump(envelope, f, indent=2)
    print(f"Wrote {len(result)} switch-pair entries to {out_path}")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
