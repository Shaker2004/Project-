#!/usr/bin/env python3
"""
test_e2e_pipeline_verification.py -- proves validation/verify_e2e_pipeline.py's
stage-checking logic is correct, using synthetic run_dir fixtures instead of
a live Mininet/Ryu run (unavailable in this sandbox).

validation/verify_e2e_pipeline.py has no mininet/ryu import at module scope
(unlike validation/validate_topology.py, which imports mininet.log and can't
be imported directly here -- see tests/test_bandwidth_spotcheck_default_link_
coverage.py's docstring for that same limitation) -- it only parses the CSV/
JSON files experiments/e2e_pipeline_test.py produces, so it CAN be imported
and exercised directly.

Like every other test in this suite that touches the live pipeline, this
proves the CHECKING LOGIC is correct against known-good and known-bad inputs
-- it does NOT prove a real Mininet/Ryu/OVS run happened, and does not claim
to. That remains the single open item stated in verify_e2e_pipeline.py's own
LIMITATIONS section and in docs/code_review_findings.md.

Scenarios:
  1. A fully synthetic "good" run (plausible values, correct ordering) ->
     every stage check must PASS.
  2. Six independent "broken" variants of the same good run, each violating
     exactly one stage's evidence requirement -> that ONE check must FAIL
     while the others still PASS (proves each check is actually checking
     its own stage, not passing regardless of input).

Run: python3 tests/test_e2e_pipeline_verification.py
"""
import csv
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "validation"))
from verify_e2e_pipeline import (  # noqa: E402
    check_traffic_generation, check_classification, check_rl_decision,
    check_route_installation, check_feedback_collection, check_window_containment,
    _read_csv_rows,
)

RUN_START = 1000.0
RUN_END = 2000.0


def _write_csv(path: Path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow(row)


def make_good_run(run_dir: Path):
    """A synthetic but internally-consistent 'good' run: one flow generated,
    classified, decided by the live agent, installed, and fed back -- in
    that order, all within [RUN_START, RUN_END]."""
    _write_csv(run_dir / "experiment_log.csv",
               ["run_id", "class", "seed", "src_host", "dst_host", "src_switch",
                "dst_switch", "start_ts", "end_ts", "window_seconds", "pcap_prefix",
                "status", "error"],
               [["video_001", "video", 1000, "h1", "h5", 1, 3, 1010.0, 1100.0,
                 90, "video_001", "ok", ""]])
    _write_csv(run_dir / "online_predictions.csv",
               ["timestamp", "predicted_label", "confidence", "five_tuple"],
               [[1020.0, "video", 0.91, "10.0.0.1:5000-10.0.0.5:6000-tcp"],
                [1030.0, "video", 0.87, "10.0.0.1:5001-10.0.0.5:6001-tcp"]])
    _write_csv(run_dir / "rl_decisions.csv",
               ["timestamp", "src", "dst", "traffic_class", "confidence", "action",
                "path", "policy", "reward_estimate", "decision_latency_ms", "mode",
                "source", "rollout_percent", "production_paused"],
               [[1025.0, 1, 3, "video", 0.91, 1, "[1, 2, 3]", "dqn_live", 0.4, 2.1,
                 "test", "dqn_live", "", False]])
    _write_csv(run_dir / "rl_feedback.csv",
               ["timestamp", "decision_id", "src", "dst", "traffic_class", "action",
                "mode", "epsilon", "reward", "baseline_reward", "buffer_size",
                "production_paused"],
               [[1040.0, "abc123", 1, 3, "video", 1, "test", 0.05, 0.42, 0.1, 500, False]])
    _write_csv(run_dir / "flow_stats.csv",
               ["timestamp", "dpid", "priority", "match", "packet_count",
                "byte_count", "duration_sec"],
               [[1050.0, 1, 10, "eth_dst=...", 42, 60000, 5.0],
                [1050.0, 1, 0, "match=all (table-miss)", 3, 300, 5.0]])
    manifest = {"run_start_ts": RUN_START, "run_end_ts": RUN_END, "net_ok": True, "error": None}
    with open(run_dir / "run_manifest.json", "w") as f:
        json.dump(manifest, f)


def run_all_checks(run_dir: Path):
    window = (RUN_START, RUN_END)
    decision_rows = _read_csv_rows(run_dir / "rl_decisions.csv")
    results = {
        "traffic_generation": check_traffic_generation(run_dir, window),
        "classification": check_classification(run_dir, window),
        "rl_decision": check_rl_decision(run_dir, window),
        "route_installation": check_route_installation(run_dir, window),
        "feedback_collection": check_feedback_collection(run_dir, window, decision_rows),
    }
    results["window_containment"] = check_window_containment(
        run_dir, window,
        [(_read_csv_rows(run_dir / "experiment_log.csv"), "start_ts"),
         (_read_csv_rows(run_dir / "online_predictions.csv"), "timestamp"),
         (decision_rows, "timestamp"),
         (_read_csv_rows(run_dir / "rl_feedback.csv"), "timestamp"),
         (_read_csv_rows(run_dir / "flow_stats.csv"), "timestamp")],
    )
    return results


def test_good_run_passes_every_stage():
    print("\n--- Scenario 1: fully synthetic 'good' run ---")
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        make_good_run(run_dir)
        results = run_all_checks(run_dir)
        all_ok = True
        for stage, r in results.items():
            ok = r["passed"]
            all_ok = all_ok and ok
            print(f"  {stage}: {'PASS' if ok else 'FAIL'} ({r['detail']})")
        print(f"  -> {'PASS' if all_ok else 'FAIL'}: all 6 checks passed on the good fixture")
        return all_ok


def test_broken_variants_each_fail_only_their_own_stage():
    print("\n--- Scenario 2: 6 broken variants, each should fail exactly one stage ---")
    all_ok = True

    # (a) Traffic generation: only a failed run, no "ok" row.
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        make_good_run(run_dir)
        _write_csv(run_dir / "experiment_log.csv",
                   ["run_id", "class", "seed", "src_host", "dst_host", "src_switch",
                    "dst_switch", "start_ts", "end_ts", "window_seconds", "pcap_prefix",
                    "status", "error"],
                   [["video_001", "video", 1000, "h1", "h5", 1, 3, 1010.0, 1015.0,
                     90, "video_001", "failed", "generator error"]])
        results = run_all_checks(run_dir)
        ok = (not results["traffic_generation"]["passed"] and results["classification"]["passed"]
              and results["rl_decision"]["passed"] and results["route_installation"]["passed"]
              and results["feedback_collection"]["passed"])
        print(f"  (a) traffic_generation fails alone on a failed-only run: "
              f"{'PASS' if ok else 'FAIL'}")
        all_ok = all_ok and ok

    # (b) Classification: confidence missing/None for every row.
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        make_good_run(run_dir)
        _write_csv(run_dir / "online_predictions.csv",
                   ["timestamp", "predicted_label", "confidence", "five_tuple"],
                   [[1020.0, "video", "", "10.0.0.1:5000-10.0.0.5:6000-tcp"]])
        results = run_all_checks(run_dir)
        ok = (not results["classification"]["passed"] and results["traffic_generation"]["passed"]
              and results["rl_decision"]["passed"] and results["route_installation"]["passed"]
              and results["feedback_collection"]["passed"])
        print(f"  (b) classification fails alone with no confidence values: "
              f"{'PASS' if ok else 'FAIL'}")
        all_ok = all_ok and ok

    # (c) RL decision: only baseline_bypass, never dqn_live.
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        make_good_run(run_dir)
        _write_csv(run_dir / "rl_decisions.csv",
                   ["timestamp", "src", "dst", "traffic_class", "confidence", "action",
                    "path", "policy", "reward_estimate", "decision_latency_ms", "mode",
                    "source", "rollout_percent", "production_paused"],
                   [[1025.0, 1, 3, "video", 0.91, 0, "[1, 3]", "dqn_live", None, 1.0,
                     "production", "baseline_bypass", 5, False]])
        results = run_all_checks(run_dir)
        ok = (not results["rl_decision"]["passed"] and results["traffic_generation"]["passed"]
              and results["classification"]["passed"] and results["route_installation"]["passed"])
        print(f"  (c) rl_decision fails alone with only baseline_bypass rows: "
              f"{'PASS' if ok else 'FAIL'}")
        all_ok = all_ok and ok

    # (d) Route installation: only the table-miss rule (priority=0) matched traffic,
    #     no real priority=10 per-flow install.
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        make_good_run(run_dir)
        _write_csv(run_dir / "flow_stats.csv",
                   ["timestamp", "dpid", "priority", "match", "packet_count",
                    "byte_count", "duration_sec"],
                   [[1050.0, 1, 0, "match=all (table-miss)", 3, 300, 5.0]])
        results = run_all_checks(run_dir)
        ok = (not results["route_installation"]["passed"] and results["traffic_generation"]["passed"]
              and results["classification"]["passed"] and results["rl_decision"]["passed"])
        print(f"  (d) route_installation fails alone with no priority=10 matched rows: "
              f"{'PASS' if ok else 'FAIL'}")
        all_ok = all_ok and ok

    # (e) Feedback collection: no feedback rows at all.
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        make_good_run(run_dir)
        _write_csv(run_dir / "rl_feedback.csv",
                   ["timestamp", "decision_id", "src", "dst", "traffic_class", "action",
                    "mode", "epsilon", "reward", "baseline_reward", "buffer_size",
                    "production_paused"], [])
        results = run_all_checks(run_dir)
        ok = (not results["feedback_collection"]["passed"] and results["traffic_generation"]["passed"]
              and results["classification"]["passed"] and results["rl_decision"]["passed"]
              and results["route_installation"]["passed"])
        print(f"  (e) feedback_collection fails alone with zero feedback rows: "
              f"{'PASS' if ok else 'FAIL'}")
        all_ok = all_ok and ok

    # (f) Feedback collection: a feedback row timestamped BEFORE any decision
    #     (impossible in a real run -- proves the ordering check actually fires).
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        make_good_run(run_dir)
        _write_csv(run_dir / "rl_feedback.csv",
                   ["timestamp", "decision_id", "src", "dst", "traffic_class", "action",
                    "mode", "epsilon", "reward", "baseline_reward", "buffer_size",
                    "production_paused"],
                   [[1005.0, "abc123", 1, 3, "video", 1, "test", 0.05, 0.42, 0.1, 500, False]])
        results = run_all_checks(run_dir)
        ok = (not results["feedback_collection"]["passed"] and results["traffic_generation"]["passed"]
              and results["classification"]["passed"] and results["rl_decision"]["passed"]
              and results["route_installation"]["passed"])
        print(f"  (f) feedback_collection fails alone when feedback precedes any decision: "
              f"{'PASS' if ok else 'FAIL'}")
        all_ok = all_ok and ok

    print(f"  -> {'PASS' if all_ok else 'FAIL'}: every broken variant failed exactly its own stage")
    return all_ok


def test_window_containment_catches_out_of_window_rows():
    print("\n--- Scenario 3: window_containment catches a stale/out-of-window row ---")
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        make_good_run(run_dir)
        # Append a row far outside [RUN_START, RUN_END] -- simulates a hand-
        # edited or stale run_dir rather than one freshly produced by
        # experiments/e2e_pipeline_test.py's own windowed snapshot_logs().
        with open(run_dir / "online_predictions.csv", "a", newline="") as f:
            csv.writer(f).writerow([500000.0, "video", 0.5, "stale-row"])
        window = (RUN_START, RUN_END)
        result = check_window_containment(
            run_dir, window,
            [(_read_csv_rows(run_dir / "online_predictions.csv"), "timestamp")],
        )
        ok = (not result["passed"]) and result["violations"] == 1
        print(f"  window_containment correctly fails on a stale out-of-window row: "
              f"{'PASS' if ok else 'FAIL'}")
        return ok


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    r1 = test_good_run_passes_every_stage()
    r2 = test_broken_variants_each_fail_only_their_own_stage()
    r3 = test_window_containment_catches_out_of_window_rows()
    all_ok = r1 and r2 and r3
    print(f"\n=== Overall: {'ALL TESTS PASSED' if all_ok else 'FAILURES DETECTED'} ===")
    sys.exit(0 if all_ok else 1)
