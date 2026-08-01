#!/usr/bin/env python3
"""
evaluate_live.py -- plan step 4/5's "is the model actually better than
Dijkstra on the real network" measurement. Reads
results/logs/rl_feedback.csv (written by rl/agent_server.py's `/feedback`
endpoint for every dqn_live decision, in both train and test mode -- see
online-training-plan.md), where each row already carries both:
    reward           -- what the live agent's chosen path actually scored,
                         against POST-decision (real) measurements
    baseline_reward  -- what candidate 0 (the delay-weighted Dijkstra
                         baseline -- config/rl_config.yaml's
                         paths.ranking_weight="delay_ms" makes candidate 0
                         the same path ryu_app/stats_and_forwarding.py::
                         shortest_path() installs live) would have scored
                         against those SAME measurements
so no live A/B split of real traffic is needed to answer the question --
every logged decision already IS a paired (agent, baseline) comparison
against identical ground truth.

Usage:
    python rl/evaluate_live.py
    python rl/evaluate_live.py --feedback-log results/logs/rl_feedback.csv --mode test
"""
import argparse
import csv
import statistics
from pathlib import Path


def load_rows(feedback_log_path: str, mode_filter: str = None):
    rows = []
    with open(feedback_log_path, newline="") as f:
        for row in csv.DictReader(f):
            if mode_filter and row["mode"] != mode_filter:
                continue
            row["reward"] = float(row["reward"])
            row["baseline_reward"] = float(row["baseline_reward"])
            row["gap"] = row["reward"] - row["baseline_reward"]
            rows.append(row)
    return rows


def summarize(rows: list, label: str):
    if not rows:
        print(f"  {label}: no decisions logged")
        return
    gaps = [r["gap"] for r in rows]
    wins = sum(1 for g in gaps if g > 0)
    losses = sum(1 for g in gaps if g < 0)
    ties = len(gaps) - wins - losses
    print(f"  {label}: n={len(rows)}  "
          f"mean(reward-baseline)={statistics.mean(gaps):+.4f}  "
          f"median={statistics.median(gaps):+.4f}  "
          f"stdev={statistics.pstdev(gaps):.4f}")
    print(f"    agent better={wins} ({100*wins/len(gaps):.1f}%)  "
          f"agent worse={losses} ({100*losses/len(gaps):.1f}%)  ties={ties}")


def summarize_by_class(rows: list):
    by_class = {}
    for r in rows:
        by_class.setdefault(r["traffic_class"], []).append(r)
    print("\nBy traffic class:")
    for tc in sorted(by_class):
        summarize(by_class[tc], f"  {tc:>10s}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--feedback-log", default="results/logs/rl_feedback.csv")
    parser.add_argument("--mode", choices=["train", "test"], default=None,
                         help="Restrict to rows logged while agent_server.py was in this "
                              "mode. Omit to include both -- but for a clean 'is this model "
                              "actually good' verdict, prefer --mode test (greedy, frozen "
                              "weights, no exploration noise in the numbers).")
    args = parser.parse_args()

    if not Path(args.feedback_log).exists():
        print(f"No feedback log at {args.feedback_log} yet -- run agent_server.py "
              f"--policy dqn_live and let it serve some traffic with feedback "
              f"flowing (rl/feedback_loop.py) before evaluating.")
        return

    rows = load_rows(args.feedback_log, args.mode)
    print(f"=== rl/evaluate_live.py: dqn_live vs Dijkstra baseline "
          f"({'mode=' + args.mode if args.mode else 'all modes'}) ===")
    summarize(rows, "overall")
    if rows:
        summarize_by_class(rows)


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
