#!/usr/bin/env python3
"""
verify_e2e_pipeline.py -- run AFTER experiments/e2e_pipeline_test.py to check,
from the real logs that run produced, whether all five pipeline stages
(Traffic Generation, Classification, RL Decision, Route Installation,
Feedback Collection) actually happened, with plausible values, in the
expected order. This is the "final verification script" for code-review
finding #2 ("no full E2E proof on Mininet/Ryu").

WHAT COUNTS AS EVIDENCE PER STAGE (matches experiments/e2e_pipeline_test.py's
module docstring -- same five pre-existing log files, nothing invented here)
------------------------------------------------------------------------
  1. Traffic Generation  -> experiment_log.csv: >=1 row with status="ok"
                             (a row exists AND actually completed, not just
                             attempted -- see traffic/scheduler.py's
                             run_status/run_error columns).
  2. Classification       -> online_predictions.csv: >=1 row, confidence
                             parses as a real float in [0, 1] (not the
                             None a model without predict_proba would log,
                             and not a suspiciously constant placeholder
                             value across every row).
  3. RL Decision          -> rl_decisions.csv: >=1 row with source=="dqn_live"
                             (proves the live agent actually decided at
                             least one route, not only baseline_bypass /
                             a non-RL fallback), action is a valid
                             non-negative index.
  4. Route Installation   -> flow_stats.csv: >=1 row with priority==10 (the
                             per-flow rule install_path()/_add_flow() uses --
                             see stats_and_forwarding.py, priority 0 is the
                             table-miss rule and priority 5 is the LLDP
                             probe) AND packet_count > 0 (a real switch
                             actually matched and forwarded on it, not just
                             an installed-but-unused rule).
  5. Feedback Collection  -> rl_feedback.csv: >=1 row, and every feedback
                             timestamp falls AFTER the earliest RL Decision
                             timestamp (a decision must exist before its
                             feedback can -- exact per-decision timestamp
                             pairing isn't possible from rl_decisions.csv
                             alone, since that log doesn't carry
                             decision_id; see LIMITATIONS below).

Additionally checks basic temporal containment: every stage's timestamps
should fall inside [run_start_ts, run_end_ts] from run_manifest.json (they
will, by construction, since experiments/e2e_pipeline_test.py's
snapshot_logs() already filtered on this window -- this check instead
guards against a stale/hand-edited run_dir being passed in).

LIMITATIONS (stated plainly, not hidden)
------------------------------------------
  - rl_decisions.csv (rl/agent_server.py's _log_decision) does not log
    decision_id, only rl_feedback.csv does -- so stage 3 and stage 5
    cannot be joined per-flow from these logs alone, only compared as
    whole-stage time windows. Exact per-flow trace-through would need a
    change to agent_server.py's logging, which is out of scope for
    finding #2 (that file is otherwise sound -- see docs/code_review_
    findings.md -- and rule 1 of the fix brief says don't touch sound
    files without a proven, in-scope reason).
  - This script only checks what experiments/e2e_pipeline_test.py's run
    actually produced. It cannot, by itself, prove that run happened on
    real Mininet/OVS hardware -- that guarantee comes from
    e2e_pipeline_test.py actually failing to import `mininet` (or to
    reach a controller) if run somewhere without them. Feeding this
    script hand-crafted CSVs that happen to satisfy the checks below
    would pass verification without a real run ever happening; the
    checks below are evidence, not a cryptographic proof of origin.
    tests/test_e2e_pipeline_verification.py tests exactly this script's
    checking logic against synthetic fixtures for that reason -- it does
    NOT claim to prove a live run took place either.

Usage:
    python3 validation/verify_e2e_pipeline.py --run-dir results/logs/e2e_runs/run_20260801_120000
    python3 validation/verify_e2e_pipeline.py --run-dir <dir> --json-out report.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path


def _read_csv_rows(path: Path):
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def check_traffic_generation(run_dir: Path, window):
    rows = _read_csv_rows(run_dir / "experiment_log.csv")
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    passed = len(ok_rows) >= 1
    return {
        "stage": "traffic_generation",
        "passed": passed,
        "total_rows": len(rows),
        "ok_rows": len(ok_rows),
        "evidence": "results/logs/experiment_log.csv (traffic/scheduler.py::run_experiment)",
        "detail": (f"{len(ok_rows)}/{len(rows)} scheduled flow windows completed "
                   f"with status=ok" if rows else "no rows in this run's window"),
    }


def check_classification(run_dir: Path, window):
    rows = _read_csv_rows(run_dir / "online_predictions.csv")
    confidences = []
    for r in rows:
        try:
            c = float(r.get("confidence", ""))
        except (TypeError, ValueError):
            continue
        if 0.0 <= c <= 1.0:
            confidences.append(c)
    non_placeholder = len(set(round(c, 6) for c in confidences)) > 1 if len(confidences) > 1 else len(confidences) == 1
    passed = len(confidences) >= 1 and non_placeholder
    return {
        "stage": "classification",
        "passed": passed,
        "total_rows": len(rows),
        "valid_confidence_rows": len(confidences),
        "evidence": "results/logs/online_predictions.csv (online_classifier/serving_api.py /predict)",
        "detail": (f"{len(confidences)}/{len(rows)} rows had a real confidence in [0,1]"
                   if rows else "no rows in this run's window"),
    }


def check_rl_decision(run_dir: Path, window):
    rows = _read_csv_rows(run_dir / "rl_decisions.csv")
    live_rows = [r for r in rows if r.get("source") == "dqn_live"]
    valid_actions = []
    for r in live_rows:
        try:
            a = int(r.get("action", ""))
            if a >= 0:
                valid_actions.append(a)
        except (TypeError, ValueError):
            continue
    passed = len(live_rows) >= 1 and len(valid_actions) >= 1
    return {
        "stage": "rl_decision",
        "passed": passed,
        "total_rows": len(rows),
        "dqn_live_rows": len(live_rows),
        "evidence": "results/logs/rl_decisions.csv (rl/agent_server.py /route)",
        "detail": (f"{len(live_rows)}/{len(rows)} decisions had source=dqn_live "
                   f"(the live agent actually decided, not a baseline bypass)"
                   if rows else "no rows in this run's window"),
    }


def check_route_installation(run_dir: Path, window):
    rows = _read_csv_rows(run_dir / "flow_stats.csv")
    installed = []
    for r in rows:
        try:
            priority = int(r.get("priority", ""))
            packet_count = int(r.get("packet_count", ""))
        except (TypeError, ValueError):
            continue
        if priority == 10 and packet_count > 0:
            installed.append(r)
    passed = len(installed) >= 1
    return {
        "stage": "route_installation",
        "passed": passed,
        "total_rows": len(rows),
        "priority10_matched_rows": len(installed),
        "evidence": "results/ryu_stats/flow_stats.csv, priority=10 (ryu_app/stats_and_forwarding.py _add_flow)",
        "detail": (f"{len(installed)}/{len(rows)} polled flow-table rows were real "
                   f"per-flow installs (priority=10) that actually matched traffic "
                   f"(packet_count>0)" if rows else "no rows in this run's window"),
    }


def check_feedback_collection(run_dir: Path, window, decision_rows):
    rows = _read_csv_rows(run_dir / "rl_feedback.csv")
    if not rows:
        return {
            "stage": "feedback_collection", "passed": False, "total_rows": 0,
            "evidence": "results/logs/rl_feedback.csv (rl/agent_server.py _feedback_worker)",
            "detail": "no rows in this run's window",
        }
    feedback_ts = []
    for r in rows:
        try:
            feedback_ts.append(float(r.get("timestamp", "")))
        except (TypeError, ValueError):
            continue
    decision_ts = []
    for r in decision_rows:
        try:
            decision_ts.append(float(r.get("timestamp", "")))
        except (TypeError, ValueError):
            continue
    ordering_ok = True
    detail_extra = ""
    if decision_ts and feedback_ts:
        earliest_decision = min(decision_ts)
        out_of_order = [t for t in feedback_ts if t < earliest_decision]
        ordering_ok = len(out_of_order) == 0
        detail_extra = (f"; {len(out_of_order)}/{len(feedback_ts)} feedback rows arrived "
                         f"BEFORE any decision was logged (should be 0)")
    passed = len(feedback_ts) >= 1 and ordering_ok
    return {
        "stage": "feedback_collection",
        "passed": passed,
        "total_rows": len(rows),
        "valid_timestamp_rows": len(feedback_ts),
        "ordering_ok": ordering_ok,
        "evidence": "results/logs/rl_feedback.csv (rl/agent_server.py _feedback_worker)",
        "detail": f"{len(feedback_ts)}/{len(rows)} feedback rows had a parseable timestamp{detail_extra}",
    }


def check_window_containment(run_dir: Path, window, all_stage_rows):
    """Guard against a stale/hand-edited run_dir: every row's own timestamp
    column should fall inside [run_start_ts, run_end_ts] from the manifest.
    By construction this always holds for a run_dir produced by
    experiments/e2e_pipeline_test.py itself (snapshot_logs() already
    filtered on this window before writing these files)."""
    run_start, run_end = window
    violations = 0
    total = 0
    for rows, ts_key in all_stage_rows:
        for r in rows:
            ts_val = r.get(ts_key)
            if ts_val is None:
                continue
            try:
                ts = float(ts_val)
            except (TypeError, ValueError):
                continue
            total += 1
            if not (run_start <= ts <= run_end):
                violations += 1
    passed = violations == 0
    return {
        "stage": "window_containment", "passed": passed,
        "total_timestamped_rows": total, "violations": violations,
        "detail": (f"{violations}/{total} rows fell outside run_manifest.json's "
                   f"[run_start_ts, run_end_ts] window" if total else "no timestamped rows to check"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True,
                         help="Directory produced by experiments/e2e_pipeline_test.py "
                              "(contains run_manifest.json + the 5 snapshot CSVs).")
    parser.add_argument("--json-out", default=None,
                         help="Optional path to also write the full report as JSON.")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.exists():
        print(f"ERROR: {manifest_path} not found -- is this a directory produced by "
              f"experiments/e2e_pipeline_test.py?")
        sys.exit(2)
    with open(manifest_path) as f:
        manifest = json.load(f)

    window = (manifest["run_start_ts"], manifest["run_end_ts"])
    if not manifest.get("net_ok", False):
        print(f"NOTE: run_manifest.json records net_ok=False (error: {manifest.get('error')}) "
              f"-- the traffic-generation phase itself reported a failure; stage checks below "
              f"will likely fail too, for the same underlying reason.")

    decision_rows = _read_csv_rows(run_dir / "rl_decisions.csv")

    results = [
        check_traffic_generation(run_dir, window),
        check_classification(run_dir, window),
        check_rl_decision(run_dir, window),
        check_route_installation(run_dir, window),
        check_feedback_collection(run_dir, window, decision_rows),
    ]
    results.append(check_window_containment(
        run_dir, window,
        [(_read_csv_rows(run_dir / "experiment_log.csv"), "start_ts"),
         (_read_csv_rows(run_dir / "online_predictions.csv"), "timestamp"),
         (decision_rows, "timestamp"),
         (_read_csv_rows(run_dir / "rl_feedback.csv"), "timestamp"),
         (_read_csv_rows(run_dir / "flow_stats.csv"), "timestamp")],
    ))

    print(f"\n{'=' * 70}\nE2E PIPELINE VERIFICATION -- run_dir={run_dir}\n{'=' * 70}")
    all_passed = True
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        all_passed = all_passed and r["passed"]
        print(f"  [{status}] {r['stage']}: {r['detail']}")

    report = {"run_dir": str(run_dir), "manifest": manifest,
              "stage_results": results, "all_passed": all_passed}
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nFull report written to {args.json_out}")

    print(f"\n{'=' * 70}\nOVERALL: {'ALL STAGES VERIFIED' if all_passed else 'ONE OR MORE STAGES FAILED'}\n{'=' * 70}")
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
