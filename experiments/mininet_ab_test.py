#!/usr/bin/env python3
"""
mininet_ab_test.py -- REAL A/B test on the actual Mininet/Ryu/OVS stack
(not the offline numeric simulator in rl/env.py or rl/compare_dqn_vs_dijkstra.py).

For each routing mode ("dijkstra" then "rl"), this script:
  1. `mn -c` to guarantee a clean slate (stale OVS bridges/namespaces from a
     previous crashed run are the #1 cause of "weird" Mininet results).
  2. Launches the REAL ryu-manager process running ryu_app/stats_and_forwarding.py,
     with SDN_ROUTING_MODE set via env var (exactly how that file reads it --
     see its `os.environ.get("SDN_ROUTING_MODE", "dijkstra")`).
  3. For mode="rl", also launches the REAL rl/agent_server.py Flask process
     with --policy dqn (frozen, greedy checkpoint -- see DQNPolicy docstring:
     "Acts GREEDILY, epsilon=0" -- no exploration noise contaminating a test).
  4. Builds the REAL 12-switch/24-host Mininet topology via
     topology/topo.py::build_network() (same function `sudo python3
     topology/topo.py` uses), waits for OpenFlow + topology-discovery to
     settle, then net.pingAll() once (connectivity smoke test + ARP warm-up).
  5. Runs REAL iperf3 (throughput, retransmits) and REAL ping (RTT, loss %)
     between a FIXED set of host pairs -- same pairs, same order, same
     duration in both modes, so the two runs differ ONLY in routing_mode.
  6. Tears everything down (net.stop(), kill ryu-manager/agent_server) before
     the next mode, so no state leaks between the dijkstra and rl runs.

After both modes: writes a per-pair CSV and prints a paired comparison
(dijkstra vs rl) on throughput/RTT/loss, since it's the exact same physical
demand pattern run through two different routing decisions.

REQUIREMENTS (this is a REAL test, not a simulation -- run as root on a
Linux host with Mininet, Open vSwitch, Ryu, and iperf3 installed):
    sudo python3 experiments/mininet_ab_test.py
    sudo python3 experiments/mininet_ab_test.py --modes dijkstra,rl --pairs 8 --duration 8
    sudo python3 experiments/mininet_ab_test.py --dqn-checkpoint results/models_rl/dqn_ep150_online.npz

This script CANNOT be executed inside a sandbox with no Mininet/root/OVS --
it is meant to run on your actual Mininet lab machine. It was syntax-checked
(py_compile) but not run end-to-end for that reason; check the printed
output of each stage carefully on first run.
"""
import argparse
import csv
import json
import os
import re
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
sys.path.insert(0, str(ROOT / "topology"))
sys.path.insert(0, str(ROOT / "common"))

OFP_PORT = 6653
AGENT_PORT_DEFAULT = 9092


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def fixed_host_pairs(topo_cfg: dict, n_pairs: int, seed: int = 1234):
    """Deterministic host pairs computed straight from config numbers (no
    Mininet needed) so the EXACT same pairs are used in both modes. Only
    picks pairs whose hosts sit on DIFFERENT switches (same-switch pairs
    never leave the local OVS bridge, so routing_mode can't affect them --
    testing those would silently dilute any real difference)."""
    import random
    n_sw = topo_cfg["network"]["num_switches"]
    hps = topo_cfg["network"]["hosts_per_switch"]
    n_hosts = n_sw * hps
    host_switch = {h: ((h - 1) // hps) + 1 for h in range(1, n_hosts + 1)}

    rng = random.Random(seed)
    all_pairs = [(a, b) for a in range(1, n_hosts + 1) for b in range(1, n_hosts + 1)
                 if a != b and host_switch[a] != host_switch[b]]
    rng.shuffle(all_pairs)

    chosen, seen_unordered = [], set()
    for a, b in all_pairs:
        key = tuple(sorted((a, b)))
        if key in seen_unordered:
            continue
        seen_unordered.add(key)
        chosen.append((f"h{a}", f"h{b}"))
        if len(chosen) >= n_pairs:
            break
    return chosen


def wait_for_tcp(host: str, port: int, timeout_sec: float, label: str):
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                print(f"    {label} is up (port {port}).")
                return True
        except OSError:
            time.sleep(0.5)
    print(f"    WARNING: {label} did not open port {port} within {timeout_sec}s.")
    return False


def wait_for_http_health(url: str, timeout_sec: float, label: str):
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    print(f"    {label} /health OK.")
                    return True
        except Exception:
            time.sleep(0.5)
    print(f"    WARNING: {label} /health not reachable within {timeout_sec}s.")
    return False


def terminate(proc: subprocess.Popen, name: str, grace_sec: float = 5.0):
    if proc is None or proc.poll() is not None:
        return
    print(f"    Stopping {name} (pid {proc.pid})...")
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=grace_sec)
    except subprocess.TimeoutExpired:
        print(f"    {name} did not exit in {grace_sec}s -- SIGKILL.")
        proc.kill()
        proc.wait(timeout=5.0)


def parse_ping(output: str):
    """Returns (avg_rtt_ms, loss_percent) or (None, None) if unparsable."""
    loss_match = re.search(r"(\d+(?:\.\d+)?)% packet loss", output)
    rtt_match = re.search(r"= [\d.]+/([\d.]+)/[\d.]+/[\d.]+ ms", output)
    loss = float(loss_match.group(1)) if loss_match else None
    rtt = float(rtt_match.group(1)) if rtt_match else None
    return rtt, loss


def parse_iperf3_json(raw: str):
    """Returns (mbps, retransmits) or (None, None) on any parse failure --
    never fabricates a number for a run that didn't actually complete."""
    try:
        data = json.loads(raw)
        bps = data["end"]["sum_received"]["bits_per_second"]
        retransmits = data.get("end", {}).get("sum_sent", {}).get("retransmits")
        return bps / 1e6, retransmits
    except Exception as e:
        print(f"    WARNING: could not parse iperf3 JSON output ({e}).")
        return None, None


def run_mode(mode: str, args, topo_cfg: dict, pairs: list) -> list:
    print(f"\n{'='*60}\nMODE = {mode}\n{'='*60}")
    print("[1/5] Cleaning up any stale Mininet/OVS state (mn -c)...")
    subprocess.run(["mn", "-c"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    env = os.environ.copy()
    env["SDN_ROUTING_MODE"] = "rl" if mode == "rl" else mode
    env["SDN_TOPO_CONFIG"] = args.topo_config
    env["SDN_RL_CONFIG"] = args.rl_config
    env["SDN_TRAFFIC_CONFIG"] = args.traffic_config

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    ryu_log = open(log_dir / f"ryu_{mode}.log", "w")
    agent_log = open(log_dir / f"agent_{mode}.log", "w")

    print("[2/5] Starting real ryu-manager (ryu_app/stats_and_forwarding.py)...")
    # BUG FIX: without --observe-links, ryu.topology.switches never loads,
    # EventSwitchEnter/EventLinkAdd never fire, and net_graph stays empty
    # for the whole run -- shortest_path() then returns None for every
    # flow. See train_dqn_mininet.py for the full explanation.
    ryu_proc = subprocess.Popen(
        ["ryu-manager", "--observe-links", "--ofp-tcp-listen-port", str(OFP_PORT),
         "ryu_app/stats_and_forwarding.py"],
        cwd=str(ROOT), env=env, stdout=ryu_log, stderr=subprocess.STDOUT,
    )
    wait_for_tcp("127.0.0.1", OFP_PORT, timeout_sec=20, label="ryu-manager (OpenFlow)")

    agent_proc = None
    if mode == "rl":
        print("[2b/5] Starting real rl/agent_server.py (--policy dqn, greedy)...")
        agent_proc = subprocess.Popen(
            [sys.executable, "rl/agent_server.py", "--policy", "dqn",
             "--dqn-checkpoint", args.dqn_checkpoint,
             "--rl-config", args.rl_config, "--topo-config", args.topo_config,
             "--traffic-config", args.traffic_config,
             "--port", str(args.agent_port)],
            cwd=str(ROOT), env=env, stdout=agent_log, stderr=subprocess.STDOUT,
        )
        wait_for_http_health(f"http://127.0.0.1:{args.agent_port}/health",
                              timeout_sec=20, label="agent_server.py")

    net = None
    results = []
    try:
        print("[3/5] Building the real 12-switch/24-host Mininet topology...")
        from topo import build_network, wait_for_network_ready  # topology/topo.py; needs mininet installed
        net, edges, host_to_switch = build_network(topo_cfg, "127.0.0.1", OFP_PORT)
        net.build()
        net.start()
        print(f"    Topology up: {len(net.switches)} switches, {len(net.hosts)} hosts, "
              f"{len(edges)} inter-switch links.")

        print("[4/5] Waiting for topology discovery to converge, then pingAll()...")
        wait_for_network_ready(net)
        net.pingAll()

        print(f"[5/5] Running real iperf3 + ping on {len(pairs)} fixed host pairs "
              f"({args.duration}s iperf each)...")
        for (src_name, dst_name) in pairs:
            h_src = net.get(src_name)
            h_dst = net.get(dst_name)
            dst_ip = h_dst.IP()

            server = h_dst.popen(f"iperf3 -s -1 -p 5201 -J")
            time.sleep(0.5)  # let the server bind before the client connects
            client_out = h_src.cmd(f"iperf3 -c {dst_ip} -p 5201 -t {args.duration} -J")
            server.wait(timeout=args.duration + 10)
            mbps, retransmits = parse_iperf3_json(client_out)

            ping_out = h_src.cmd(f"ping -c 20 -i 0.2 {dst_ip}")
            rtt_ms, loss_pct = parse_ping(ping_out)

            row = {"mode": mode, "src": src_name, "dst": dst_name,
                   "throughput_mbps": mbps, "retransmits": retransmits,
                   "rtt_ms": rtt_ms, "loss_percent": loss_pct}
            results.append(row)
            print(f"    {src_name}->{dst_name}: "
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
    print(f"\n{'='*60}\nSUMMARY: real Mininet A/B, dijkstra vs rl\n{'='*60}")
    dij = {(r["src"], r["dst"]): r for r in rows_by_mode.get("dijkstra", [])}
    rl = {(r["src"], r["dst"]): r for r in rows_by_mode.get("rl", [])}

    metrics = [("throughput_mbps", "higher_better"), ("rtt_ms", "lower_better"),
               ("loss_percent", "lower_better")]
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
        mean_delta = sum(deltas) / len(deltas)
        print(f"  {metric}: n={len(deltas)}  RL better in {wins}/{len(deltas)} pairs  "
              f"mean improvement (RL over Dijkstra, signed so + = RL better) = {mean_delta:+.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topo-config", default="config/topology_config.yaml")
    parser.add_argument("--rl-config", default="config/rl_config.yaml")
    parser.add_argument("--traffic-config", default="config/traffic_config.yaml")
    parser.add_argument("--dqn-checkpoint", default="results/models_rl/dqn_ep150_online.npz")
    parser.add_argument("--modes", default="dijkstra,rl")
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--duration", type=int, default=8, help="iperf3 seconds per pair")
    parser.add_argument("--agent-port", type=int, default=AGENT_PORT_DEFAULT)
    parser.add_argument("--log-dir", default="results/logs/mininet_ab")
    parser.add_argument("--out-csv", default="results/logs/mininet_ab_test.csv")
    args = parser.parse_args()

    if os.geteuid() != 0:
        print("ERROR: this script needs root (Mininet requires it to create "
              "namespaces/OVS bridges). Re-run with sudo.")
        sys.exit(1)

    topo_cfg = load_yaml(args.topo_config)
    pairs = fixed_host_pairs(topo_cfg, args.pairs)
    print(f"Fixed host pairs for this A/B run (identical in every mode): {pairs}")

    rows_by_mode = {}
    for mode in args.modes.split(","):
        mode = mode.strip()
        rows_by_mode[mode] = run_mode(mode, args, topo_cfg, pairs)

    all_rows = [r for rows in rows_by_mode.values() for r in rows]
    if all_rows:
        Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nRaw per-pair results written to {args.out_csv}")

    if "dijkstra" in rows_by_mode and "rl" in rows_by_mode:
        summarize(rows_by_mode, pairs)


if __name__ == "__main__":
    try:
        from banner import print_banner
        print_banner(__file__)
    except ImportError:
        pass
    main()
