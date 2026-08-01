#!/usr/bin/env python3
"""
compare_rl_dijkstra_hops_mininet.py -- REAL Mininet A/B comparison of
route hop-count (plus throughput/RTT/loss) between the Dijkstra baseline
and a FROZEN, live-trained DQN checkpoint (produced by
experiments/train_dqn_mininet.py). This is the live counterpart to the
uploaded compare_rl_dijkstra_hops.py, which only ever compares against
rl/link_state_simulator.py -- never against a real network.

METHODOLOGICAL DESIGN, AND WHY IT DIFFERS FROM experiments/mininet_ab_test.py
--------------------------------------------------------------------------
experiments/mininet_ab_test.py's "dijkstra" arm bypasses agent_server.py
entirely (SDN_ROUTING_MODE=dijkstra -> ryu_app/stats_and_forwarding.py's
own internal shortest_path() decides, with NO decision logged to
rl_decisions.csv). Its "rl" arm goes through agent_server.py, which DOES
log every decision (src/dst/path/...) to that CSV. That asymmetry is fine
for throughput/RTT/loss (measured independently by iperf3/ping either
way) but would make a HOP-COUNT comparison unsound: hop counts would come
from two different code paths with two different (and differently
complete) instrumentation, not from one shared, verifiable log.

Fix used here: BOTH arms are routed through rl/agent_server.py --
"dijkstra" via --policy shortest_hop (candidate 0, which
agent_server.py's own DQNPolicy docstring documents as the SAME
delay-weighted path ryu_app/stats_and_forwarding.py::shortest_path()
would install -- config/rl_config.yaml's paths.ranking_weight="delay_ms"
is what guarantees this equivalence), and "dqn" via --policy dqn_live
--mode test with the checkpoint YOU trained live. Both arms therefore log
every decision identically to results/logs/rl_decisions.csv (per
config/rl_config.yaml ryu_integration.log_decisions_path), so hop counts
for both sides come from the exact same instrumentation -- no
Ryu-internal vs agent-server asymmetry.

Other safeguards:
  - --dqn-mode is hard-locked to "test": greedy, epsilon bypassed
    entirely, learning off (see agent_server.py's LiveDQNPolicy.decide /
    _trainer_loop / _feedback_worker) -- this script refuses to compare
    against a still-learning model.
  - SAME fixed host pairs, SAME iperf3 duration, SAME topology config in
    both arms (reusing experiments/mininet_ab_test.py's own
    fixed_host_pairs()/parse_ping()/parse_iperf3_json() helpers instead
    of re-implementing them, so this script can't silently drift from the
    already-reviewed A/B logic).
  - Runs are SEQUENTIAL, not simultaneous (two live Mininet topologies
    fighting over the same host's CPU/NICs cannot be made "the same
    conditions" -- sequential-with-identical-seeded-congestion is the
    honest choice here, same as mininet_ab_test.py already makes). The
    congestion injector is seeded identically in both arms
    (traffic/congestion_injector.py derives its RNG from the seed alone),
    which bounds -- but does not eliminate -- run-to-run variance from
    real hardware/OS timing. Report this limitation, don't hide it.
  - This script does NOT touch /feedback or training in either arm -- it
    only reads what agent_server.py already logged.

USAGE (root required):
    sudo python3 experiments/compare_rl_dijkstra_hops_mininet.py \\
        --dqn-checkpoint results/models_rl/live/live_latest
"""
import argparse
import csv
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "topology"))

# Reuse the already-reviewed helpers instead of re-implementing them.
from mininet_ab_test import (  # noqa: E402
    fixed_host_pairs, wait_for_tcp, wait_for_http_health, terminate,
    parse_ping, parse_iperf3_json,
)

OFP_PORT = 6653
AGENT_PORT_DEFAULT = 9092


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def http_get(url: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def host_switch_map(topo_cfg: dict) -> dict:
    """h<N> -> switch id, computed straight from config (matches
    fixed_host_pairs' own internal logic and topology/topo.py's real
    assignment -- no Mininet needed to compute this)."""
    n_sw = topo_cfg["network"]["num_switches"]
    hps = topo_cfg["network"]["hosts_per_switch"]
    n_hosts = n_sw * hps
    return {f"h{h}": ((h - 1) // hps) + 1 for h in range(1, n_hosts + 1)}


def read_hop_counts(log_decisions_path: Path, src_sw: int, dst_sw: int,
                     window_start: float, window_end: float):
    """Reads agent_server.py's own decision log (written for EVERY
    dqn_live/shortest_hop/dqn/random decision, regardless of --policy --
    see agent_server.py::_log_decision) and returns the hop count of the
    LAST decision for this switch pair inside [window_start, window_end].
    Returns None if no matching decision was logged (e.g. the flow reused
    an already-installed flow table entry and never triggered a fresh
    /route call -- reported as missing, never guessed at)."""
    if not log_decisions_path.exists():
        return None
    best = None
    with open(log_decisions_path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                ts = float(row["timestamp"])
            except (TypeError, ValueError):
                continue
            if not (window_start - 1.0 <= ts <= window_end + 1.0):
                continue
            if row["src"] not in (str(src_sw), str(dst_sw)):
                continue
            if row["dst"] not in (str(src_sw), str(dst_sw)):
                continue
            if best is None or ts > best[0]:
                try:
                    path = json.loads(row["path"])
                except (TypeError, ValueError, json.JSONDecodeError):
                    continue
                best = (ts, len(path) - 1)
    return best[1] if best else None


def run_mode(mode: str, policy: str, args, topo_cfg: dict, pairs: list,
             hop_map: dict, cache_path_override: str = None,
             cutoff_hops_override: int = None) -> list:
    """cache_path_override/cutoff_hops_override: PART OF THE PROBLEM-3 FIX
    (multi-topology generalization, see docs/generalization_design.md and
    experiments/generalization_benchmark_mininet.py, the new script that
    passes these). agent_server.py always read its precomputed-paths cache
    from rl_config.yaml's paths.cache_path regardless of --topo-config --
    launching it against any topology other than the default would load the
    WRONG topology's cache and (correctly) fail a fingerprint check rather
    than serve wrong paths. Both default to None here, reproducing the
    exact previous single-topology behavior for this script's own
    unmodified `main()`/CLI."""
    print(f"\n{'='*60}\nMODE = {mode} (agent_server --policy {policy})\n{'='*60}")
    print("[1/6] Cleaning up any stale Mininet/OVS state (mn -c)...")
    subprocess.run(["mn", "-c"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    env = os.environ.copy()
    env["SDN_ROUTING_MODE"] = "rl"  # both arms go through agent_server -- see module docstring
    env["SDN_TOPO_CONFIG"] = args.topo_config
    env["SDN_RL_CONFIG"] = args.rl_config
    env["SDN_TRAFFIC_CONFIG"] = args.traffic_config

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    ryu_log = open(log_dir / f"ryu_{mode}.log", "w")
    agent_log = open(log_dir / f"agent_{mode}.log", "w")

    print("[2/6] Starting real ryu-manager (ryu_app/stats_and_forwarding.py)...")
    # BUG FIX: without --observe-links, ryu.topology.switches never loads,
    # EventSwitchEnter/EventLinkAdd never fire, and net_graph stays empty
    # for the whole run -- shortest_path() then returns None for every
    # flow (dijkstra baseline included). See train_dqn_mininet.py for the
    # full explanation.
    ryu_proc = subprocess.Popen(
        ["ryu-manager", "--observe-links", "--ofp-tcp-listen-port", str(OFP_PORT),
         "ryu_app/stats_and_forwarding.py"],
        cwd=str(ROOT), env=env, stdout=ryu_log, stderr=subprocess.STDOUT,
    )
    wait_for_tcp("127.0.0.1", OFP_PORT, timeout_sec=20, label="ryu-manager (OpenFlow)")

    agent_cmd = [sys.executable, "rl/agent_server.py", "--policy", policy,
                 "--rl-config", args.rl_config, "--topo-config", args.topo_config,
                 "--traffic-config", args.traffic_config, "--port", str(args.agent_port)]
    if policy == "dqn_live":
        agent_cmd += ["--mode", "test", "--dqn-checkpoint", args.dqn_checkpoint]
    if cache_path_override:
        agent_cmd += ["--paths-cache", cache_path_override]
    if cutoff_hops_override is not None:
        agent_cmd += ["--cutoff-hops", str(cutoff_hops_override)]
    print(f"[3/6] Starting rl/agent_server.py --policy {policy}"
          f"{' --mode test (frozen, greedy, no learning)' if policy == 'dqn_live' else ''}...")
    agent_proc = subprocess.Popen(agent_cmd, cwd=str(ROOT), env=env,
                                   stdout=agent_log, stderr=subprocess.STDOUT)
    agent_base_url = f"http://127.0.0.1:{args.agent_port}"
    wait_for_http_health(f"{agent_base_url}/health", timeout_sec=25, label="agent_server.py")

    if policy == "dqn_live":
        mode_info = http_get(f"{agent_base_url}/mode")
        if mode_info["mode"] != "test":
            terminate(agent_proc, "agent_server.py")
            terminate(ryu_proc, "ryu-manager")
            raise RuntimeError(f"agent_server reports mode={mode_info['mode']!r}, expected "
                                f"'test' -- refusing to benchmark a model that might still "
                                f"be exploring/learning.")
        print(f"    Confirmed frozen: mode=test, epsilon={mode_info['epsilon']} (unused -- "
              f"greedy bypasses it), train_step_count={mode_info['train_step_count']} "
              f"(will not increase during this run).")

    rl_cfg = load_yaml(args.rl_config)
    log_decisions_path = Path(rl_cfg["ryu_integration"]["log_decisions_path"])

    net = None
    results = []
    try:
        print("[4/6] Building the real Mininet topology...")
        from topo import build_network, wait_for_network_ready
        net, edges, host_to_switch = build_network(topo_cfg, "127.0.0.1", OFP_PORT)
        net.build()
        net.start()
        print(f"    Topology up: {len(net.switches)} switches, {len(net.hosts)} hosts, "
              f"{len(edges)} inter-switch links.")

        print("[5/6] Waiting for topology discovery to converge, then pingAll()...")
        wait_for_network_ready(net)
        net.pingAll()

        print(f"[6/6] Running real iperf3 + ping on {len(pairs)} fixed host pairs "
              f"({args.duration}s iperf each)...")
        for (src_name, dst_name) in pairs:
            h_src = net.get(src_name)
            h_dst = net.get(dst_name)
            dst_ip = h_dst.IP()
            src_sw, dst_sw = hop_map[src_name], hop_map[dst_name]

            window_start = time.time()
            server = h_dst.popen("iperf3 -s -1 -p 5201 -J")
            time.sleep(0.5)
            client_out = h_src.cmd(f"iperf3 -c {dst_ip} -p 5201 -t {args.duration} -J")
            server.wait(timeout=args.duration + 10)
            mbps, retransmits = parse_iperf3_json(client_out)

            ping_out = h_src.cmd(f"ping -c 20 -i 0.2 {dst_ip}")
            rtt_ms, loss_pct = parse_ping(ping_out)
            window_end = time.time()

            hop_count = read_hop_counts(log_decisions_path, src_sw, dst_sw,
                                         window_start, window_end)

            row = {"mode": mode, "src": src_name, "dst": dst_name,
                   "src_switch": src_sw, "dst_switch": dst_sw,
                   "hop_count": hop_count,
                   "throughput_mbps": mbps, "retransmits": retransmits,
                   "rtt_ms": rtt_ms, "loss_percent": loss_pct}
            results.append(row)
            print(f"    {src_name}->{dst_name}: hops={hop_count}  "
                  f"throughput={mbps if mbps is None else f'{mbps:.1f}'}Mbps  "
                  f"rtt={rtt_ms if rtt_ms is None else f'{rtt_ms:.2f}'}ms  "
                  f"loss={loss_pct if loss_pct is None else f'{loss_pct:.1f}'}%")
    finally:
        if net is not None:
            print("    Stopping Mininet...")
            net.stop()
        terminate(agent_proc, "agent_server.py")
        terminate(ryu_proc, "ryu-manager")
        ryu_log.close()
        agent_log.close()
        subprocess.run(["mn", "-c"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return results


def summarize(rows_by_mode: dict, pairs: list):
    print(f"\n{'='*60}\nSUMMARY: real Mininet A/B, dijkstra vs dqn (frozen, live-trained)\n{'='*60}")
    dij = {(r["src"], r["dst"]): r for r in rows_by_mode.get("dijkstra", [])}
    rl = {(r["src"], r["dst"]): r for r in rows_by_mode.get("dqn", [])}

    metrics = [("hop_count", "lower_better"), ("throughput_mbps", "higher_better"),
               ("rtt_ms", "lower_better"), ("loss_percent", "lower_better")]
    for metric, direction in metrics:
        deltas = []
        for pair in pairs:
            d, r = dij.get(pair), rl.get(pair)
            if not d or not r or d[metric] is None or r[metric] is None:
                continue
            delta = r[metric] - d[metric]
            deltas.append(delta if direction == "higher_better" else -delta)
        if not deltas:
            print(f"  {metric}: no comparable pairs (missing/unparsed data on one side)")
            continue
        wins = sum(1 for d in deltas if d > 0)
        ties = sum(1 for d in deltas if d == 0)
        mean_delta = sum(deltas) / len(deltas)
        print(f"  {metric}: n={len(deltas)}  DQN better in {wins}/{len(deltas)} pairs "
              f"({ties} tied)  mean improvement (DQN over Dijkstra, + = DQN better) = "
              f"{mean_delta:+.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topo-config", default="config/topology_config.yaml")
    parser.add_argument("--rl-config", default="config/rl_config.yaml")
    parser.add_argument("--traffic-config", default="config/traffic_config.yaml")
    parser.add_argument("--dqn-checkpoint", required=True,
                         help="Frozen checkpoint to test -- typically "
                              "results/models_rl/live/live_latest, printed by "
                              "experiments/train_dqn_mininet.py.")
    parser.add_argument("--modes", default="dijkstra,dqn")
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--duration", type=int, default=8, help="iperf3 seconds per pair")
    parser.add_argument("--agent-port", type=int, default=AGENT_PORT_DEFAULT)
    parser.add_argument("--log-dir", default="results/logs/compare_rl_dijkstra_hops_mininet")
    parser.add_argument("--out-csv", default="results/logs/compare_rl_dijkstra_hops_mininet.csv")
    parser.add_argument("--seed", type=int, default=1234,
                         help="Host-pair selection seed -- SAME pairs used in every mode.")
    parser.add_argument("--paths-cache", default=None,
                         help="Override rl_config.yaml's paths.cache_path for a "
                              "non-default topology (see config/topology_variants.yaml).")
    parser.add_argument("--cutoff-hops", type=int, default=None,
                         help="Override rl_config.yaml's paths.cutoff_hops to match "
                              "--paths-cache (see config/topology_variants.yaml).")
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

    topo_cfg = load_yaml(args.topo_config)
    pairs = fixed_host_pairs(topo_cfg, args.pairs, seed=args.seed)
    hop_map = host_switch_map(topo_cfg)
    print(f"Fixed host pairs for this A/B run (identical in every mode): {pairs}")

    rows_by_mode = {}
    for mode in modes:
        rows_by_mode[mode] = run_mode(mode, policy_by_mode[mode], args, topo_cfg, pairs, hop_map,
                                       cache_path_override=args.paths_cache,
                                       cutoff_hops_override=args.cutoff_hops)

    all_rows = [r for rows in rows_by_mode.values() for r in rows]
    if all_rows:
        Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nRaw per-pair results written to {args.out_csv}")

    if "dijkstra" in rows_by_mode and "dqn" in rows_by_mode:
        summarize(rows_by_mode, pairs)


if __name__ == "__main__":
    try:
        from banner import print_banner
        print_banner(__file__)
    except ImportError:
        pass
    main()
