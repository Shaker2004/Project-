#!/usr/bin/env python3
"""
generalization_benchmark_mininet.py -- PART OF THE PROBLEM-3 FIX (see
docs/generalization_design.md and docs/code_review_findings.md Round 10).
REAL Mininet counterpart of rl/benchmark_generalization.py (which only ever
runs against rl/link_state_simulator.py's mathematical model -- see that
script's docstring and this project's own discussion of the difference).

WHAT THIS SCRIPT DOES
----------------------------------------------------------------
Runs experiments/compare_rl_dijkstra_hops_mininet.py's REAL Mininet A/B
(real ryu-manager, real OVS, real Mininet hosts, real iperf3 + ping) once
per topology declared in config/topology_variants.yaml -- both "train"
(topologies the checkpoint was trained on) and "holdout" (topologies it has
NEVER seen) -- against the SAME frozen, live-trained DQN checkpoint, then
aggregates all runs into one CSV/summary tagged seen=True/False. This is
the live-network equivalent of rl/benchmark_generalization.py's seen-vs-
unseen comparison; the actual proof of generalization for the paper has to
come from THIS script's numbers, not the simulator's -- the simulator can
only tell you the training/benchmarking *machinery* works end-to-end (which
it does, see docs/code_review_findings.md Round 10), not that the policy
transfers to real network behavior.

REQUIREMENTS -- SAME AS experiments/compare_rl_dijkstra_hops_mininet.py and
experiments/mininet_ab_test.py: run as root on a real Linux host with
Mininet, Open vSwitch, Ryu, and iperf3 installed. This project's own sandbox
has networking disabled and cannot run Mininet at all, so THIS SCRIPT WAS
SYNTAX-CHECKED (py_compile) AND CODE-REVIEWED BUT NOT EXECUTED END-TO-END --
same disclosed limitation as experiments/mininet_ab_test.py's own docstring
already states for itself. Read the printed output of each stage carefully
on your first run, and treat this like any other first run of new lab code.

DIFFERENCES FROM compare_rl_dijkstra_hops_mininet.py (beyond looping over
topologies), READ BEFORE YOU RUN THIS:
  - The checkpoint under test must have been trained with the SAME
    (traffic_class_count, k_paths) as every topology here -- true for any
    checkpoint from rl/train_dqn.py or rl/train_dqn_multi_topology.py,
    since neither changes those (see docs/generalization_design.md Section
    3). It does NOT need to have been trained on a topology's specific
    switch count to be evaluated on it -- that is the entire point of this
    benchmark: to check whether it still performs well on switch counts
    it never trained on (mesh16_holdout, mesh20_holdout).
  - Each topology needs its own precomputed-paths cache already generated
    (rl/path_precompute.py --out-path ... --cutoff-hops ..., or simply
    re-run python3 rl/path_precompute.py for each entry in
    config/topology_variants.yaml if the shipped rl/precomputed_paths_*.json
    files are missing/stale on your machine).
  - Runs are SEQUENTIAL across topologies too (same reasoning as
    compare_rl_dijkstra_hops_mininet.py's own docstring: two live Mininet
    topologies cannot run "at the same time" and still be a fair
    comparison) -- a full run over 4 topologies x 2 modes x N pairs will
    take roughly 4x as long as a single-topology compare_rl_dijkstra_hops_mininet.py
    run. Reduce --pairs/--duration for a quick smoke run first.

USAGE (root required):
    sudo python3 experiments/generalization_benchmark_mininet.py \\
        --dqn-checkpoint results/models_rl/live/live_latest
    sudo python3 experiments/generalization_benchmark_mininet.py \\
        --dqn-checkpoint results/models_rl_multi_topology/dqn_multi_ep500 \\
        --pairs 4 --duration 5   # quick smoke run
"""
import argparse
import csv
import os
import statistics
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "topology"))

# Reuse the already-reviewed, already-run single-topology script instead of
# re-implementing any of its Mininet/agent_server/ryu-manager orchestration.
from compare_rl_dijkstra_hops_mininet import (  # noqa: E402
    run_mode, host_switch_map, load_yaml as _load_yaml_compare,
)
from mininet_ab_test import fixed_host_pairs  # noqa: E402
from topology_variants import load_variants  # noqa: E402


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def summarize(all_rows: list):
    """Same shape as rl/benchmark_generalization.py's summarize(), but on
    REAL Mininet-measured metrics (hop_count/throughput/rtt/loss) instead
    of the simulator's reward -- so the two can be read side by side."""
    metrics = [("hop_count", "lower_better"), ("throughput_mbps", "higher_better"),
               ("rtt_ms", "lower_better"), ("loss_percent", "lower_better")]

    topologies = sorted(set(r["topology"] for r in all_rows))
    print(f"\n{'='*70}\nSUMMARY: real Mininet, dijkstra vs dqn, across ALL topologies "
          f"(train + holdout)\n{'='*70}")
    for topo in topologies:
        seen = next(r["seen_during_training"] for r in all_rows if r["topology"] == topo)
        print(f"\n--- {topo} (seen_during_training={seen}) ---")
        dij = {(r["src"], r["dst"]): r for r in all_rows
               if r["topology"] == topo and r["mode"] == "dijkstra"}
        rl = {(r["src"], r["dst"]): r for r in all_rows
              if r["topology"] == topo and r["mode"] == "dqn"}
        for metric, direction in metrics:
            deltas = []
            for pair in dij:
                d, r = dij.get(pair), rl.get(pair)
                if not d or not r or d[metric] is None or r[metric] is None:
                    continue
                delta = r[metric] - d[metric]
                deltas.append(delta if direction == "higher_better" else -delta)
            if not deltas:
                print(f"  {metric}: no comparable pairs (missing/unparsed data)")
                continue
            wins = sum(1 for d in deltas if d > 0)
            print(f"  {metric}: n={len(deltas)}  DQN better in {wins}/{len(deltas)} pairs  "
                  f"mean improvement (+ = DQN better) = {statistics.mean(deltas):+.3f}")

    # Seen-vs-unseen roll-up, mirroring rl/benchmark_generalization.py's
    # "oracle minus DQN gap" table but on real throughput here, since there
    # is no "oracle" policy available on the real network (only dijkstra
    # and dqn are actually run against real traffic).
    print(f"\n{'-'*70}\nSeen vs. unseen roll-up (mean DQN-over-Dijkstra improvement per metric)\n{'-'*70}")
    for metric, direction in metrics:
        seen_deltas, unseen_deltas = [], []
        for topo in topologies:
            seen = next(r["seen_during_training"] for r in all_rows if r["topology"] == topo)
            dij = {(r["src"], r["dst"]): r for r in all_rows
                   if r["topology"] == topo and r["mode"] == "dijkstra"}
            rl = {(r["src"], r["dst"]): r for r in all_rows
                  if r["topology"] == topo and r["mode"] == "dqn"}
            for pair in dij:
                d, r = dij.get(pair), rl.get(pair)
                if not d or not r or d[metric] is None or r[metric] is None:
                    continue
                delta = r[metric] - d[metric]
                delta = delta if direction == "higher_better" else -delta
                (seen_deltas if seen else unseen_deltas).append(delta)
        seen_mean = statistics.mean(seen_deltas) if seen_deltas else float("nan")
        unseen_mean = statistics.mean(unseen_deltas) if unseen_deltas else float("nan")
        print(f"  {metric:16s} seen={seen_mean:+.3f}  unseen={unseen_mean:+.3f}  "
              f"(a much worse 'unseen' number indicates the policy doesn't transfer)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants-config", default="config/topology_variants.yaml")
    parser.add_argument("--rl-config", default="config/rl_config.yaml")
    parser.add_argument("--traffic-config", default="config/traffic_config.yaml")
    parser.add_argument("--dqn-checkpoint", required=True,
                         help="Frozen checkpoint to test on EVERY topology -- see this "
                              "module's docstring for the (traffic_class_count, k_paths) "
                              "compatibility requirement.")
    parser.add_argument("--modes", default="dijkstra,dqn")
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--duration", type=int, default=8, help="iperf3 seconds per pair")
    parser.add_argument("--agent-port", type=int, default=9092)
    parser.add_argument("--log-dir", default="results/logs/generalization_benchmark_mininet")
    parser.add_argument("--out-csv", default="results/logs/generalization_benchmark_mininet.csv")
    parser.add_argument("--seed", type=int, default=1234,
                         help="Host-pair selection seed -- SAME pairs used in every "
                              "mode WITHIN a topology (pair count/identity naturally "
                              "differs ACROSS topologies of different sizes).")
    args = parser.parse_args()

    if os.geteuid() != 0:
        print("ERROR: this script needs root (Mininet requires it to create "
              "namespaces/OVS bridges). Re-run with sudo.")
        sys.exit(1)

    os.chdir(ROOT)
    policy_by_mode = {"dijkstra": "shortest_hop", "dqn": "dqn_live"}
    modes = [m.strip() for m in args.modes.split(",")]
    for m in modes:
        if m not in policy_by_mode:
            print(f"ERROR: unknown mode {m!r}, expected one of {list(policy_by_mode)}")
            sys.exit(1)

    variants = load_variants(args.variants_config)
    all_topologies = [(v, True) for v in variants["train"]] + [(v, False) for v in variants["holdout"]]
    print(f"Will benchmark {len(all_topologies)} topologies: "
          f"{[v.name for v, _ in all_topologies]} "
          f"(train={len(variants['train'])}, holdout={len(variants['holdout'])})")

    all_rows = []
    for v, seen in all_topologies:
        cache_path = Path(v.cache_path)
        if not cache_path.exists():
            print(f"ERROR: {cache_path} not found for topology {v.name!r} -- run "
                  f"`python3 rl/path_precompute.py --topo-config {v.topo_config} "
                  f"--out-path {v.cache_path} --cutoff-hops {v.cutoff_hops}` first.")
            sys.exit(1)

        topo_cfg = load_yaml(v.topo_config)
        pairs = fixed_host_pairs(topo_cfg, args.pairs, seed=args.seed)
        hop_map = host_switch_map(topo_cfg)
        print(f"\n{'#'*70}\n# Topology: {v.name}  (seen_during_training={seen}, "
              f"{topo_cfg['network']['num_switches']} switches)\n"
              f"# Fixed host pairs: {pairs}\n{'#'*70}")

        # Namespace shaped like compare_rl_dijkstra_hops_mininet.py's own
        # argparse Namespace, since run_mode() reads attributes off it --
        # reused as-is rather than re-implemented, per this module's
        # docstring on why it imports run_mode() instead of duplicating it.
        topo_args = argparse.Namespace(
            topo_config=v.topo_config, rl_config=args.rl_config,
            traffic_config=args.traffic_config, dqn_checkpoint=args.dqn_checkpoint,
            agent_port=args.agent_port, log_dir=str(Path(args.log_dir) / v.name),
            duration=args.duration,
        )

        for mode in modes:
            rows = run_mode(mode, policy_by_mode[mode], topo_args, topo_cfg, pairs, hop_map,
                             cache_path_override=v.cache_path,
                             cutoff_hops_override=v.cutoff_hops)
            for r in rows:
                r["topology"] = v.name
                r["seen_during_training"] = seen
            all_rows.extend(rows)

    if all_rows:
        Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nRaw per-pair, per-topology results written to {args.out_csv}")

    if "dijkstra" in modes and "dqn" in modes:
        summarize(all_rows)


if __name__ == "__main__":
    try:
        from banner import print_banner
        print_banner(__file__)
    except ImportError:
        pass
    main()
