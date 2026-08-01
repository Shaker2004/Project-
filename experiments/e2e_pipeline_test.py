#!/usr/bin/env python3
"""
e2e_pipeline_test.py -- drives the REAL, complete pipeline on a live
Mininet/Ryu stack: Traffic Generation -> Classification -> RL Decision ->
Route Installation -> Feedback Collection, then snapshots reproducible logs
for validation/verify_e2e_pipeline.py to check.

WHY THIS SCRIPT EXISTS (code-review finding #2)
------------------------------------------------
docs/code_review_findings.md and docs/rl_design.md both flag the same
open item: no script in this project actually exercised all five stages
of the live pipeline in one run and proved it with logs. Individually:
  - experiments/mininet_ab_test.py launches ryu-manager + agent_server.py
    and runs real iperf3/ping, but NEVER launches
    online_classifier/serving_api.py -- so in its "rl" mode, flows are
    never actually classified (ryu_app/stats_and_forwarding.py's
    `_maybe_classify` would hit a connection-refused error every time and
    keep flows in the table, per its own docstring). It also never
    inspects rl_decisions.csv, rl_feedback.csv, or online_predictions.csv
    to prove those stages ran.
  - experiments/train_dqn_mininet.py and compare_rl_dijkstra_hops_mininet.py
    are training/comparison tools, not stage-by-stage verification tools.
This script does NOT reimplement any of the above -- it reuses
traffic/scheduler.py::run_experiment() UNCHANGED for real traffic
generation (same generators, same seeded congestion injector every other
part of this project already relies on), reuses
experiments/mininet_ab_test.py's own wait_for_tcp/wait_for_http_health/
terminate helpers instead of re-implementing them (same convention
experiments/compare_rl_dijkstra_hops_mininet.py already established), and
does not touch ryu_app/stats_and_forwarding.py, rl/agent_server.py, or
online_classifier/serving_api.py at all. It only adds the ONE thing that
was missing: launching every process required for all five stages
together, then reading back the real logs each of those processes already
writes on its own.

STAGE -> EVIDENCE SOURCE (all pre-existing, unmodified files; nothing here
invents a new log format)
------------------------------------------------------------------------
  1. Traffic Generation   -> results/logs/experiment_log.csv
                              (traffic_config.yaml experiment.metadata_log,
                              written by traffic/scheduler.py::run_experiment)
  2. Classification        -> results/logs/online_predictions.csv
                              (written by online_classifier/serving_api.py's
                              /predict handler)
  3. RL Decision            -> results/logs/rl_decisions.csv
                              (rl_config.yaml ryu_integration.log_decisions_path,
                              written by rl/agent_server.py's /route handler)
  4. Route Installation     -> results/ryu_stats/flow_stats.csv, priority=10
                              rows (traffic_config.yaml experiment.stats_root,
                              written by ryu_app/stats_and_forwarding.py's
                              periodic OFPFlowStatsRequest poll -- priority 10
                              is the per-flow rule install_path()/_add_flow()
                              uses; priority 0 is the table-miss rule and
                              priority 5 is the LLDP probe rule, see
                              stats_and_forwarding.py switch_features_handler)
  5. Feedback Collection    -> results/logs/rl_feedback.csv
                              (log_decisions_path's sibling, written by
                              rl/agent_server.py's _feedback_worker)

All five files are APPENDED to across every run of this project (none of
them are per-run by design -- changing that would touch files well outside
finding #2's scope). This script does not change that. Instead it records
[run_start_ts, run_end_ts] in run_manifest.json and copies only the rows
that fall inside that window into a timestamped snapshot directory, so the
snapshot is reproducible evidence of THIS run specifically, and re-running
the script never overwrites a previous run's evidence.

WHAT THIS SCRIPT DOES NOT CLAIM
--------------------------------
Like every other *_mininet.py script in experiments/, this cannot be
executed in this sandbox (no Mininet/OVS/Ryu/root here -- see
docs/code_review_findings.md's repeated, explicit statements on this).
It has been syntax-checked (py_compile) and its log-parsing/verification
logic is covered by tests/test_e2e_pipeline_verification.py against
synthetic fixtures, but running THIS script is what still has to happen
on a real Mininet lab machine to close finding #2 -- this script is the
missing tool for doing that, not a substitute for actually doing it.

USAGE (run as root on a real Mininet/Ryu lab machine):
    sudo python3 experiments/e2e_pipeline_test.py
    sudo python3 experiments/e2e_pipeline_test.py --minutes 5 \\
        --policy dqn --dqn-checkpoint results/models_rl/live/live_latest

Default --policy is "dqn_live" (--mode test, greedy, no learning) because
it is the ONLY policy that issues a decision_id for each routed flow
(ryu_app/rl_bridge.py: "dqn_live (baseline policies don't return a
decision_id, and FeedbackScheduler.schedule() no-ops without one)") --
every other policy, including shortest_hop, never triggers the Feedback
Collection stage at all. agent_server.py's own load_state() already
tolerates dqn_live with no --dqn-checkpoint (random-init network, printed
warning), so this script can validate the FULL PIPELINE MECHANICS
(traffic -> classify -> decide -> install -> feedback) out of the box,
without depending on a trained checkpoint being present or fresh. NOTE:
the six checkpoints currently shipped in results/models_rl/ are marked
stale by results/models_rl/STALE_CHECKPOINTS_WARNING.txt (trained against
a hop_count-ranked path cache, current cache is delay_ms-ranked) -- do
not pass one of those via --dqn-checkpoint without retraining first; this
script does not check for that itself (agent_server.py's own checkpoint
loading is unchanged), it just avoids depending on one by default.

After a run, verify what actually happened with:
    python3 validation/verify_e2e_pipeline.py --run-dir <printed path>
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "traffic"))

# Reuse the already-reviewed helpers instead of re-implementing them (same
# convention experiments/compare_rl_dijkstra_hops_mininet.py established).
from mininet_ab_test import wait_for_tcp, wait_for_http_health, terminate  # noqa: E402

OFP_PORT = 6653
AGENT_PORT_DEFAULT = 9092
CLASSIFIER_PORT_DEFAULT = 9091


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def make_scaled_traffic_config(traffic_config_path: str, minutes: float) -> str:
    """Same scaling approach as experiments/train_dqn_mininet.py's
    make_scaled_traffic_config: only experiment.repeats is scaled, never
    window_seconds/gap_seconds, so per-flow realism (and feedback_delay_sec's
    post-decision measurement window) is unaffected."""
    cfg = load_yaml(traffic_config_path)
    exp_cfg = cfg["experiment"]
    enabled_classes = sum(1 for c in cfg["classes"] if c.get("enabled", True))
    per_repeat_sec = enabled_classes * (exp_cfg["window_seconds"] + exp_cfg["gap_seconds"])
    target_sec = minutes * 60.0
    repeats = max(1, round(target_sec / per_repeat_sec))
    cfg["experiment"] = dict(exp_cfg)
    cfg["experiment"]["repeats"] = repeats
    print(f"    Scaling traffic_config: {enabled_classes} enabled classes x "
          f"{per_repeat_sec:.0f}s/repeat x {repeats} repeats "
          f"~= {repeats * per_repeat_sec / 60.0:.1f} min (target {minutes} min).")
    tmp_path = "/tmp/sdn_e2e_pipeline_traffic_config.yaml"
    with open(tmp_path, "w") as f:
        yaml.safe_dump(cfg, f)
    return tmp_path


def snapshot_logs(run_dir: Path, run_start_ts: float, run_end_ts: float,
                   metadata_log: str, stats_root: str, decisions_log: str,
                   predictions_log: str):
    """Copies only the rows whose own timestamp column falls inside
    [run_start_ts, run_end_ts] from each of the five stage logs (all of
    which are appended-to across every run of this project, by design
    unrelated to finding #2) into run_dir, so the snapshot is scoped
    evidence for exactly this run. Returns per-stage row counts."""
    import csv

    counts = {}

    def _copy_windowed(src_path: Path, dst_name: str, ts_col: str, ts_is_index=False):
        dst_path = run_dir / dst_name
        if not src_path.exists():
            counts[dst_name] = 0
            with open(dst_path, "w", newline="") as f:
                pass
            return
        with open(src_path, newline="") as f_in:
            reader = csv.reader(f_in)
            rows = list(reader)
        if not rows:
            counts[dst_name] = 0
            with open(dst_path, "w", newline="") as f:
                pass
            return
        header = rows[0]
        ts_idx = 0 if ts_is_index else header.index(ts_col)
        kept = [header]
        n = 0
        for row in rows[1:]:
            try:
                ts = float(row[ts_idx])
            except (ValueError, IndexError):
                continue
            if run_start_ts <= ts <= run_end_ts:
                kept.append(row)
                n += 1
        with open(dst_path, "w", newline="") as f_out:
            csv.writer(f_out).writerows(kept)
        counts[dst_name] = n

    _copy_windowed(Path(metadata_log), "experiment_log.csv", "start_ts")
    _copy_windowed(Path(predictions_log), "online_predictions.csv", "timestamp")
    _copy_windowed(Path(decisions_log), "rl_decisions.csv", ts_col=None, ts_is_index=True)
    feedback_log = Path(decisions_log).parent / "rl_feedback.csv"
    _copy_windowed(feedback_log, "rl_feedback.csv", ts_col=None, ts_is_index=True)
    _copy_windowed(Path(stats_root) / "flow_stats.csv", "flow_stats.csv", "timestamp")

    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topo-config", default="config/topology_config.yaml")
    parser.add_argument("--rl-config", default="config/rl_config.yaml")
    parser.add_argument("--traffic-config", default="config/traffic_config.yaml")
    parser.add_argument("--policy", default="dqn_live",
                         choices=["shortest_hop", "random", "dqn", "dqn_live"],
                         help="Default dqn_live -- see module docstring: it is the ONLY "
                              "policy that issues a decision_id (ryu_app/rl_bridge.py "
                              "line ~79), so it's the only one that exercises the "
                              "Feedback Collection stage at all. Works without "
                              "--dqn-checkpoint (agent_server.py's load_state falls back "
                              "to a random-init network with a printed warning) -- fine "
                              "for validating PIPELINE MECHANICS, not decision quality.")
    parser.add_argument("--dqn-checkpoint", default=None,
                         help="Required for --policy dqn (agent_server.py raises "
                              "ValueError otherwise). Optional warm-start for --policy "
                              "dqn_live. Do not pass a checkpoint from results/models_rl/ "
                              "without first reading "
                              "results/models_rl/STALE_CHECKPOINTS_WARNING.txt.")
    parser.add_argument("--minutes", type=float, default=5.0,
                         help="Approximate wall-clock duration of the real-traffic "
                              "phase (traffic_config.yaml repeats scaled to hit this).")
    parser.add_argument("--agent-port", type=int, default=AGENT_PORT_DEFAULT)
    parser.add_argument("--classifier-port", type=int, default=CLASSIFIER_PORT_DEFAULT)
    parser.add_argument("--classifier-model-dir", default="results/models_online")
    parser.add_argument("--classifier-ml-results", default="results/logs/ml_results_online.csv")
    parser.add_argument("--out-dir", default="results/logs/e2e_runs")
    args = parser.parse_args()

    if os.geteuid() != 0:
        print("ERROR: this script needs root (Mininet requires it to create "
              "namespaces/OVS bridges). Re-run with sudo.")
        sys.exit(1)
    if args.policy == "dqn" and not args.dqn_checkpoint:
        print("ERROR: --policy dqn requires --dqn-checkpoint "
              "(agent_server.py's load_state raises on this itself; checked here too "
              "so the failure surfaces before any process is even launched).")
        sys.exit(1)

    os.chdir(ROOT)
    rl_cfg = load_yaml(args.rl_config)
    traffic_cfg = load_yaml(args.traffic_config)
    decisions_log = rl_cfg["ryu_integration"]["log_decisions_path"]
    stats_root = traffic_cfg["experiment"].get("stats_root", "results/ryu_stats")
    metadata_log = traffic_cfg["experiment"]["metadata_log"]
    predictions_log = "results/logs/online_predictions.csv"

    run_id = time.strftime("run_%Y%m%d_%H%M%S")
    run_dir = Path(args.out_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    print("[1/7] Cleaning up any stale Mininet/OVS state (mn -c)...")
    subprocess.run(["mn", "-c"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    env = os.environ.copy()
    env["SDN_ROUTING_MODE"] = "rl"
    env["SDN_TOPO_CONFIG"] = args.topo_config
    env["SDN_RL_CONFIG"] = args.rl_config
    env["SDN_TRAFFIC_CONFIG"] = args.traffic_config
    env["SDN_CLASSIFIER_URL"] = f"http://127.0.0.1:{args.classifier_port}/predict"

    classifier_log = open(run_dir / "classifier.log", "w")
    ryu_log = open(run_dir / "ryu.log", "w")
    agent_log = open(run_dir / "agent.log", "w")

    print("[2/7] Starting online_classifier/serving_api.py -- THIS is the process "
          "experiments/mininet_ab_test.py never launches, which is why classification "
          "was never actually exercised in that script's live runs...")
    classifier_proc = subprocess.Popen(
        [sys.executable, "online_classifier/serving_api.py",
         "--model-dir", args.classifier_model_dir,
         "--ml-results", args.classifier_ml_results,
         "--port", str(args.classifier_port)],
        cwd=str(ROOT), env=env, stdout=classifier_log, stderr=subprocess.STDOUT,
    )
    if not wait_for_http_health(f"http://127.0.0.1:{args.classifier_port}/health",
                                 timeout_sec=25, label="serving_api.py (classifier)"):
        terminate(classifier_proc, "serving_api.py")
        sys.exit(1)

    print("[3/7] Starting real ryu-manager (ryu_app/stats_and_forwarding.py, "
          "SDN_ROUTING_MODE=rl, SDN_CLASSIFIER_URL pointed at the process above)...")
    # BUG FIX: without --observe-links, ryu.topology.switches never loads,
    # EventSwitchEnter/EventLinkAdd never fire, and net_graph stays empty
    # for the whole run -- shortest_path() then returns None for every
    # flow. See train_dqn_mininet.py for the full explanation.
    ryu_proc = subprocess.Popen(
        ["ryu-manager", "--observe-links", "--ofp-tcp-listen-port", str(OFP_PORT),
         "ryu_app/stats_and_forwarding.py"],
        cwd=str(ROOT), env=env, stdout=ryu_log, stderr=subprocess.STDOUT,
    )
    if not wait_for_tcp("127.0.0.1", OFP_PORT, timeout_sec=20, label="ryu-manager (OpenFlow)"):
        terminate(ryu_proc, "ryu-manager")
        terminate(classifier_proc, "serving_api.py")
        sys.exit(1)

    agent_cmd = [sys.executable, "rl/agent_server.py", "--policy", args.policy,
                 "--rl-config", args.rl_config, "--topo-config", args.topo_config,
                 "--traffic-config", args.traffic_config, "--port", str(args.agent_port)]
    if args.policy == "dqn_live":
        agent_cmd += ["--mode", "test"]  # greedy, no live learning during this smoke test
    if args.dqn_checkpoint:
        agent_cmd += ["--dqn-checkpoint", args.dqn_checkpoint]
    print(f"[4/7] Starting rl/agent_server.py --policy {args.policy}...")
    agent_proc = subprocess.Popen(agent_cmd, cwd=str(ROOT), env=env,
                                   stdout=agent_log, stderr=subprocess.STDOUT)
    if not wait_for_http_health(f"http://127.0.0.1:{args.agent_port}/health",
                                 timeout_sec=25, label="agent_server.py"):
        terminate(agent_proc, "agent_server.py")
        terminate(ryu_proc, "ryu-manager")
        terminate(classifier_proc, "serving_api.py")
        sys.exit(1)

    tmp_traffic_config = make_scaled_traffic_config(args.traffic_config, args.minutes)

    run_start_ts = time.time()
    net_ok = True
    error_msg = None
    try:
        print(f"[5/7] Generating REAL, diverse traffic through Mininet for "
              f"~{args.minutes:.1f} min via traffic/scheduler.py::run_experiment "
              f"(unchanged) -- this is what drives real flows through every stage...")
        from scheduler import run_experiment  # traffic/scheduler.py
        run_experiment(args.topo_config, tmp_traffic_config)
    except Exception as e:
        net_ok = False
        error_msg = f"{type(e).__name__}: {e}"
        print(f"    ERROR during traffic generation: {error_msg}")
    finally:
        run_end_ts = time.time()
        print("[6/7] Stopping classifier / agent_server / ryu-manager...")
        terminate(agent_proc, "agent_server.py")
        terminate(ryu_proc, "ryu-manager")
        terminate(classifier_proc, "serving_api.py")
        classifier_log.close()
        ryu_log.close()
        agent_log.close()
        subprocess.run(["mn", "-c"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    print("[7/7] Snapshotting the 5 stage logs for this run's time window "
          f"[{run_start_ts:.0f}, {run_end_ts:.0f}] into {run_dir}...")
    stage_counts = snapshot_logs(run_dir, run_start_ts, run_end_ts, metadata_log,
                                  stats_root, decisions_log, predictions_log)

    manifest = {
        "run_id": run_id,
        "net_ok": net_ok,
        "error": error_msg,
        "run_start_ts": run_start_ts,
        "run_end_ts": run_end_ts,
        "topo_config": args.topo_config,
        "rl_config": args.rl_config,
        "traffic_config": args.traffic_config,
        "scaled_traffic_config": tmp_traffic_config,
        "minutes_requested": args.minutes,
        "policy": args.policy,
        "dqn_checkpoint": args.dqn_checkpoint,
        "agent_port": args.agent_port,
        "classifier_port": args.classifier_port,
        "stage_row_counts": stage_counts,
    }
    with open(run_dir / "run_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDone. net_ok={net_ok}")
    print(f"Row counts this run: {json.dumps(stage_counts)}")
    print(f"Run directory: {run_dir}")
    print(f"Verify with: python3 validation/verify_e2e_pipeline.py --run-dir {run_dir}")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
