#!/usr/bin/env python3
"""
train_dqn_mininet.py -- REAL online DQN training inside a live Mininet
network (as opposed to rl/train_dqn.py and the uploaded train_dqn_monitor.py,
both of which train against rl/link_state_simulator.py::LinkStateSimulator
and never touch Mininet at all).

WHY THIS SCRIPT EXISTS
-----------------------
The project already ships everything needed for real online training --
rl/agent_server.py's `dqn_live` policy (train/test/production modes),
ryu_app/rl_bridge.py (wires real flow decisions into /route + /feedback),
and rl/feedback_loop.py (closes decision -> real measured effect -> reward).
Nothing previously *drove* that stack end-to-end on a live Mininet topology
with real, diverse traffic. This script is that driver. It does NOT
reimplement training -- it only orchestrates: start the real controller,
start agent_server.py in dqn_live/train mode, generate real traffic via the
project's own traffic/scheduler.py (real iperf3/hping/etc. through Mininet,
real congestion injection), let the live agent learn from REAL post-decision
measurements, then freeze it.

METHODOLOGICAL SAFEGUARDS THIS SCRIPT ENFORCES
------------------------------------------------
1. TRAIN/TEST SEPARATION IN TIME (not just in code): training runs to
   completion first. Only AFTER the traffic-generation phase ends does this
   script call POST /checkpoint (force-save every learned step, not just
   the last periodic checkpoint) and THEN POST /mode {"mode":"test"}. Once
   in "test" mode, agent_server.py's _trainer_loop stops calling
   train_step() and _feedback_worker stops calling remember() entirely
   (see agent_server.py) -- learning provably cannot leak into evaluation.
2. WARM START, NOT RANDOM INIT: online-training-plan.md (and
   config/rl_config.yaml online_training.warm_start_checkpoint) says live
   training must start from an offline-trained checkpoint, not a random
   network -- wide random exploration has a real cost once it's routing
   real traffic. This script requires --dqn-checkpoint (an *_online.npz
   prefix from rl/train_dqn.py or train_dqn_monitor.py) unless
   --allow-random-init is explicitly passed.
3. REAL, DIVERSE TRAFFIC: reuses traffic/scheduler.py::run_experiment
   unchanged (same generators, same seeded congestion injector the rest of
   the project already validates) instead of a handful of iperf3 flows --
   a handful of flows between a few fixed host pairs would let the agent
   overfit to those specific paths and give a false sense of coverage.
4. EPSILON-GREEDY EXPLORATION IS BOUNDED: agent_server.py's LiveDQNPolicy
   anneals epsilon_live_start -> epsilon_live_end over
   epsilon_live_decay_steps live steps (config/rl_config.yaml
   online_training) -- this script does not touch that schedule, it only
   makes sure enough real decisions happen for it to matter (see
   --train-minutes).
5. NOTHING IS FAKED: every reward the live agent learns from comes from
   rl/agent_server.py's /feedback endpoint, computed from link_metrics
   re-measured feedback_delay_sec AFTER the routing decision, on the real
   Mininet topology -- never from LinkStateSimulator.

USAGE (run as root -- Mininet requires namespaces/OVS):
    sudo python3 experiments/train_dqn_mininet.py \\
        --dqn-checkpoint results/models_rl/dqn_ep500 \\
        --train-minutes 20

The final frozen checkpoint directory this script prints (e.g.
results/models_rl/live/live_latest) is what you pass as --dqn-checkpoint to
experiments/compare_rl_dijkstra_hops_mininet.py.
"""
import argparse
import csv
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "traffic"))
sys.path.insert(0, str(ROOT / "topology"))

OFP_PORT = 6653
AGENT_PORT_DEFAULT = 9092


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def wait_for_tcp(host: str, port: int, timeout_sec: float, label: str) -> bool:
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


def wait_for_http_health(url: str, timeout_sec: float, label: str) -> bool:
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


def http_post(url: str, payload: dict, timeout: float = 5.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                  method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get(url: str, timeout: float = 5.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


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


def make_scaled_traffic_config(traffic_config_path: str, train_minutes: float) -> str:
    """Writes a temp copy of traffic_config.yaml with experiment.repeats
    scaled so the run takes roughly --train-minutes, WITHOUT touching
    window_seconds/gap_seconds (those control per-flow realism -- shrinking
    them to hit a time budget would make flows too short for the DQN to
    see any real post-decision effect, defeating feedback_delay_sec)."""
    cfg = load_yaml(traffic_config_path)
    exp_cfg = cfg["experiment"]
    enabled_classes = sum(1 for c in cfg["classes"] if c.get("enabled", True))
    per_repeat_sec = enabled_classes * (exp_cfg["window_seconds"] + exp_cfg["gap_seconds"])
    target_sec = train_minutes * 60.0
    repeats = max(1, round(target_sec / per_repeat_sec))
    cfg["experiment"] = dict(exp_cfg)
    cfg["experiment"]["repeats"] = repeats
    print(f"    Scaling traffic_config: {enabled_classes} enabled classes x "
          f"{per_repeat_sec:.0f}s/repeat x {repeats} repeats "
          f"~= {repeats * per_repeat_sec / 60.0:.1f} min (target {train_minutes} min).")
    tmp_path = "/tmp/sdn_train_dqn_mininet_traffic_config.yaml"
    with open(tmp_path, "w") as f:
        yaml.safe_dump(cfg, f)
    return tmp_path


class FeedbackDashboard:
    """Background poller: tails results/logs/rl_feedback.csv for mode=train
    rows and prints a rolling summary every --dashboard-interval-sec, purely
    for visibility during a run that can take many minutes. Read-only --
    never touches agent_server's state, so it cannot itself introduce a
    train/test-separation bug."""
    def __init__(self, feedback_log_path: Path, agent_base_url: str, interval_sec: float = 15.0):
        self.feedback_log_path = feedback_log_path
        self.agent_base_url = agent_base_url
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._rows_seen = 0

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=self.interval_sec + 5)

    def _run(self):
        while not self._stop.is_set():
            self._stop.wait(self.interval_sec)
            self._print_summary()

    def _print_summary(self):
        if not self.feedback_log_path.exists():
            print("[dashboard] waiting for first /feedback rows...")
            return
        train_rows = []
        with open(self.feedback_log_path, newline="") as f:
            for row in csv.DictReader(f):
                if row.get("mode") == "train":
                    train_rows.append(row)
        window = train_rows[-200:]
        try:
            mode_info = http_get(f"{self.agent_base_url}/mode", timeout=3.0)
        except Exception as e:
            mode_info = {"epsilon": None, "train_step_count": None, "buffer_size": None}
            print(f"[dashboard] WARNING: could not reach agent_server /mode: {e}")
        if not window:
            print(f"[dashboard] {len(train_rows)} train-mode feedback rows so far "
                  f"(epsilon={mode_info.get('epsilon')}, "
                  f"train_step_count={mode_info.get('train_step_count')}, "
                  f"buffer_size={mode_info.get('buffer_size')})")
            return
        gaps = [float(r["reward"]) - float(r["baseline_reward"]) for r in window]
        mean_gap = sum(gaps) / len(gaps)
        wins = sum(1 for g in gaps if g > 0)
        print(f"[dashboard] total_train_decisions={len(train_rows)}  "
              f"last{len(window)}: mean(reward-baseline)={mean_gap:+.4f}  "
              f"agent_better={wins}/{len(window)} ({100*wins/len(window):.0f}%)  "
              f"epsilon={mode_info.get('epsilon')}  "
              f"train_step_count={mode_info.get('train_step_count')}  "
              f"buffer_size={mode_info.get('buffer_size')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topo-config", default="config/topology_config.yaml")
    parser.add_argument("--rl-config", default="config/rl_config.yaml")
    parser.add_argument("--traffic-config", default="config/traffic_config.yaml")
    parser.add_argument("--dqn-checkpoint", default=None,
                         help="Offline-trained checkpoint prefix (e.g. "
                              "results/models_rl/dqn_ep500) to warm-start live "
                              "training from. Required unless --allow-random-init.")
    parser.add_argument("--allow-random-init", action="store_true",
                         help="Explicitly permit starting live training from a "
                              "randomly initialized network. Off by default: the "
                              "project's own online-training-plan.md says live "
                              "training should never start from random weights.")
    parser.add_argument("--train-minutes", type=float, default=20.0,
                         help="Approximate wall-clock duration of the real-traffic "
                              "training phase (via traffic/scheduler.py).")
    parser.add_argument("--agent-port", type=int, default=AGENT_PORT_DEFAULT)
    parser.add_argument("--dashboard-interval-sec", type=float, default=15.0)
    parser.add_argument("--log-dir", default="results/logs/train_dqn_mininet")
    args = parser.parse_args()

    if os.geteuid() != 0:
        print("ERROR: this script needs root (Mininet requires it to create "
              "namespaces/OVS bridges). Re-run with sudo.")
        sys.exit(1)

    if not args.dqn_checkpoint and not args.allow_random_init:
        print("ERROR: --dqn-checkpoint is required (live training must warm-start "
              "from an offline-trained model, not random weights -- see "
              "online-training-plan.md). Pass --allow-random-init to override "
              "deliberately, e.g. for a from-scratch experiment.")
        sys.exit(1)

    os.chdir(ROOT)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Cleaning up any stale Mininet/OVS state (mn -c)...")
    subprocess.run(["mn", "-c"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    env = os.environ.copy()
    env["SDN_ROUTING_MODE"] = "rl"
    env["SDN_TOPO_CONFIG"] = args.topo_config
    env["SDN_RL_CONFIG"] = args.rl_config
    env["SDN_TRAFFIC_CONFIG"] = args.traffic_config

    ryu_log = open(log_dir / "ryu_train.log", "w")
    agent_log = open(log_dir / "agent_train.log", "w")

    print("[2/6] Starting real ryu-manager (ryu_app/stats_and_forwarding.py, "
          "SDN_ROUTING_MODE=rl so ryu_app/rl_bridge.py drives every real flow "
          "decision into agent_server.py)...")
    # BUG FIX (root cause of "no path X->Y, flooding instead" on EVERY
    # inter-switch flow, and zero /route calls ever reaching agent_server):
    # stats_and_forwarding.py only IMPORTS ryu.topology.event/api -- it never
    # loads ryu.topology.switches, the separate Ryu app that actually emits
    # EventSwitchEnter/EventLinkAdd and answers get_switch()/get_link().
    # Without --observe-links, that app is never loaded, those events never
    # fire, _refresh_topology() is never called, and self.net_graph stays
    # permanently empty (0 nodes/edges) for the whole run. Every
    # shortest_path() call then hits nx.NodeNotFound and silently returns
    # None -- caught cleanly, no traceback, no path, for every single flow.
    # --observe-links tells ryu-manager to auto-load ryu.topology.switches
    # and enable real LLDP-based link discovery.
    ryu_proc = subprocess.Popen(
        ["ryu-manager", "--observe-links", "--ofp-tcp-listen-port", str(OFP_PORT),
         "ryu_app/stats_and_forwarding.py"],
        cwd=str(ROOT), env=env, stdout=ryu_log, stderr=subprocess.STDOUT,
    )
    if not wait_for_tcp("127.0.0.1", OFP_PORT, timeout_sec=20, label="ryu-manager (OpenFlow)"):
        terminate(ryu_proc, "ryu-manager")
        sys.exit(1)

    agent_cmd = [sys.executable, "rl/agent_server.py", "--policy", "dqn_live", "--mode", "train",
                 "--rl-config", args.rl_config, "--topo-config", args.topo_config,
                 "--traffic-config", args.traffic_config, "--port", str(args.agent_port)]
    if args.dqn_checkpoint:
        agent_cmd += ["--dqn-checkpoint", args.dqn_checkpoint]
    print(f"[3/6] Starting rl/agent_server.py --policy dqn_live --mode train"
          f"{' --dqn-checkpoint ' + args.dqn_checkpoint if args.dqn_checkpoint else ' (RANDOM INIT)'}...")
    agent_proc = subprocess.Popen(agent_cmd, cwd=str(ROOT), env=env,
                                   stdout=agent_log, stderr=subprocess.STDOUT)
    agent_base_url = f"http://127.0.0.1:{args.agent_port}"
    if not wait_for_http_health(f"{agent_base_url}/health", timeout_sec=25, label="agent_server.py"):
        terminate(agent_proc, "agent_server.py")
        terminate(ryu_proc, "ryu-manager")
        sys.exit(1)

    mode_info = http_get(f"{agent_base_url}/mode")
    print(f"    Confirmed agent_server mode={mode_info['mode']} "
          f"(must be 'train' for real learning to happen).")
    if mode_info["mode"] != "train":
        print("    ERROR: agent_server did not start in train mode -- aborting "
              "before generating any traffic.")
        terminate(agent_proc, "agent_server.py")
        terminate(ryu_proc, "ryu-manager")
        sys.exit(1)

    rl_cfg = load_yaml(args.rl_config)
    feedback_log_path = Path(rl_cfg["ryu_integration"]["log_decisions_path"]).parent / "rl_feedback.csv"
    dashboard = FeedbackDashboard(feedback_log_path, agent_base_url,
                                   interval_sec=args.dashboard_interval_sec)
    dashboard.start()

    tmp_traffic_config = make_scaled_traffic_config(args.traffic_config, args.train_minutes)

    net_ok = True
    try:
        print(f"[4/6] Generating REAL, diverse traffic through Mininet for "
              f"~{args.train_minutes:.1f} min via traffic/scheduler.py "
              f"(this is what actually drives real flows -> real routing "
              f"decisions -> real measured effect -> learning)...")
        from scheduler import run_experiment  # traffic/scheduler.py
        run_experiment(args.topo_config, tmp_traffic_config)
    except Exception as e:
        net_ok = False
        print(f"    ERROR during traffic generation: {e}")
    finally:
        dashboard.stop()

    print("[5/6] Training traffic phase complete. Freezing the model for "
          "evaluation -- separating train and test IN TIME, not just in code...")
    try:
        ckpt_resp = http_post(f"{agent_base_url}/checkpoint", {}, timeout=10.0)
        print(f"    Forced final checkpoint: train_step_count="
              f"{ckpt_resp.get('train_step_count')}, epsilon={ckpt_resp.get('epsilon')}, "
              f"buffer_size={ckpt_resp.get('buffer_size')}")
        mode_resp = http_post(f"{agent_base_url}/mode", {"mode": "test"}, timeout=10.0)
        print(f"    agent_server mode switched to '{mode_resp['mode']}' -- "
              f"_trainer_loop and _feedback_worker.remember() are now both "
              f"no-ops; every subsequent decision is greedy (epsilon bypassed "
              f"entirely, not just set to 0) and frozen.")
    except Exception as e:
        print(f"    WARNING: could not force final checkpoint / mode switch via "
              f"HTTP ({e}) -- the periodic checkpoint (every "
              f"{rl_cfg['online_training'].get('checkpoint_every_train_steps', 500)} "
              f"train steps) is still on disk, but may be slightly stale.")

    checkpoint_dir = rl_cfg["online_training"].get("checkpoint_dir", "results/models_rl/live")
    live_latest = Path(checkpoint_dir) / "live_latest"

    print("[6/6] Tearing down agent_server.py and ryu-manager...")
    terminate(agent_proc, "agent_server.py")
    terminate(ryu_proc, "ryu-manager")
    ryu_log.close()
    agent_log.close()
    subprocess.run(["mn", "-c"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print(f"\n{'='*60}")
    if net_ok and live_latest.exists():
        print(f"DONE. Frozen, live-trained checkpoint: {live_latest}")
        print("Pass this to experiments/compare_rl_dijkstra_hops_mininet.py via "
              f"--dqn-checkpoint {live_latest}")
    else:
        print("FINISHED WITH WARNINGS -- check "
              f"{log_dir}/ryu_train.log and {log_dir}/agent_train.log, and confirm "
              f"{live_latest} exists before using it for evaluation.")
    print(f"{'='*60}")


if __name__ == "__main__":
    try:
        from banner import print_banner
        print_banner(__file__)
    except ImportError:
        pass
    main()
