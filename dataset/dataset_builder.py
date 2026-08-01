#!/usr/bin/env python3
"""
dataset_builder.py -- combine per-class flow-feature CSVs (from
feature_extraction/pcap_feature_extractor.py) into one labeled dataset, embed
the extra network-level features from experiment_log.csv (which src/dst
switch this run flowed through), and produce a stratified train/val/test
split with a summary report.

The optional Ryu-stats join (link-level delay/loss/queue/utilization) is done
at the *run* level (matching Flow_ID's pcap-file prefix to the experiment_log
row's run_id and time window), not per-packet, since the feature extractor
can't see queue occupancy and Ryu's poll interval is coarser than per-flow
timing -- this is documented explicitly rather than silently interpolated.

Usage:
    python3 dataset/dataset_builder.py \
        --features-dir results/features \
        --experiment-log results/logs/experiment_log.csv \
        --ryu-stats-dir results/ryu_stats \
        --out-dir dataset/processed
"""
import argparse
import random
from pathlib import Path

import pandas as pd


def load_all_features(features_dir: str) -> pd.DataFrame:
    frames = []
    for csv_path in sorted(Path(features_dir).glob("*.csv")):
        df = pd.read_csv(csv_path)
        if not df.empty:
            frames.append(df)
    if not frames:
        raise FileNotFoundError(
            f"No feature CSVs found in {features_dir}. Run "
            f"feature_extraction/pcap_feature_extractor.py first."
        )
    return pd.concat(frames, ignore_index=True)


def join_run_metadata(df: pd.DataFrame, experiment_log_path: str) -> pd.DataFrame:
    """Flow_ID is '<class>_<run>__endpoint_<role>__flow####' (the
    '__endpoint_<role>' segment was added when capture_manager.py moved to
    host-endpoint capture, see docs/pipeline_design.md Section 5.1) and
    '<class>_<run>' must match experiment_log.csv's run_id / pcap_prefix
    column. Joins src/dst switch and window timing onto every flow from
    that run.

    FIX (real bug found in review): this used to split on '__flow', which
    left 'http_001__endpoint_dst' as the extracted run_id instead of
    'http_001' -- never matching experiment_log.csv's run_id column at all,
    so this join silently produced all-NaN src_switch/dst_switch columns
    for every single row, with no error or warning. Splitting on
    '__endpoint_' instead correctly extracts everything BEFORE that segment,
    which is exactly '<class>_<run>' regardless of which endpoint role or
    flow index follows it -- see tests/test_dataset_join_keys.py for a
    proof against the exact filename format capture_manager.py produces.
    """
    log_path = Path(experiment_log_path)
    if not log_path.exists():
        print(f"[dataset_builder] experiment_log not found at {log_path}, "
              f"skipping run-metadata join (src_switch/dst_switch columns will be absent).")
        return df
    log = pd.read_csv(log_path)
    df = df.copy()
    df["run_id"] = df["Flow_ID"].str.split("__endpoint_").str[0]

    # BUG FIX (review finding): traffic/scheduler.py now records "status" ==
    # "failed" for runs where the traffic generator raised an exception
    # (previously such runs got a normal-looking experiment_log.csv row and
    # were indistinguishable from successful ones). Drop those runs' flows
    # here rather than silently including them in the labeled dataset --
    # for older experiment_log.csv files with no "status" column, this is a
    # no-op (backward compatible).
    if "status" in log.columns:
        failed_run_ids = set(log.loc[log["status"] != "ok", "run_id"])
        if failed_run_ids:
            before = len(df)
            df = df[~df["run_id"].isin(failed_run_ids)]
            dropped = before - len(df)
            if dropped:
                print(f"[dataset_builder] dropping {dropped} flow(s) from "
                      f"{len(failed_run_ids)} run(s) marked status != 'ok' in "
                      f"{experiment_log_path}: {sorted(failed_run_ids)}")

    merged = df.merge(log[["run_id", "src_switch", "dst_switch", "window_seconds"]],
                       on="run_id", how="left")
    unmatched = merged["src_switch"].isna().sum()
    if unmatched > 0:
        print(f"[dataset_builder] WARNING: {unmatched}/{len(merged)} flows did not "
              f"match any experiment_log.csv run_id -- src_switch/dst_switch will be "
              f"NaN for these rows. Check that Flow_ID naming and experiment_log.csv "
              f"are from the same run.")
    return merged.drop(columns=["run_id"])


def join_ryu_link_stats(df: pd.DataFrame, ryu_stats_dir: str) -> pd.DataFrame:
    """Joins COARSE, switch-wide context columns onto each flow -- NOT a
    precise flow/link/time-matched measurement, and the column names say so
    explicitly (`switch_context_*` prefix) so nobody downstream mistakes
    this for per-flow link telemetry.

    FIX (methodological issue found in review): the previous version of
    this docstring called this a "link utilization... join," which
    overstated precision in two ways: (1) it's a switch-wide average across
    ALL of that switch's ports, not a specific link's utilization, and
    (2) it's averaged across the ENTIRE stats-collection period in
    port_stats.csv, NOT time-windowed to when this specific flow was
    actually active -- so a flow captured at 2pm and one captured at 5pm on
    the same switch get the exact same `switch_context_mean_rx_bytes`
    value regardless of what was actually happening on that switch at
    their respective times. This is a legitimate coarse SIGNAL (general
    switch load context), not a flow-specific or time-matched measurement,
    and is now named and documented as exactly that.

    ALSO FIXED: these columns were NOT excluded from
    ml/train_classifiers.py's automatic numeric-feature detection --
    meaning a coarse, un-time-matched, switch-wide average could have
    silently leaked into classifier training as if it were a meaningful
    per-flow feature (a real information-leakage risk: if data collection
    order happened to correlate "which switch was busy overall" with
    traffic class, the classifier could learn that spurious correlation
    instead of genuine flow characteristics). Now explicitly excluded via
    the `switch_context_` prefix pattern in train_classifiers.py's
    NON_FEATURE_COLS check -- available in the dataset for
    debugging/context, never silently used as a training feature.
    """
    port_stats_path = Path(ryu_stats_dir) / "port_stats.csv"
    if not port_stats_path.exists() or "src_switch" not in df.columns:
        return df
    port_stats = pd.read_csv(port_stats_path)
    if port_stats.empty:
        return df
    agg = port_stats.groupby("dpid").agg(
        switch_context_mean_rx_bytes=("rx_bytes", "mean"),
        switch_context_mean_tx_bytes=("tx_bytes", "mean"),
        switch_context_mean_rx_dropped=("rx_dropped", "mean"),
        switch_context_mean_tx_dropped=("tx_dropped", "mean"),
    ).reset_index()
    agg["dpid"] = agg["dpid"].astype(str)
    df = df.copy()
    df["src_switch_str"] = df["src_switch"].astype(str).str.lstrip("s")
    merged = df.merge(agg, left_on="src_switch_str", right_on="dpid", how="left")
    unmatched = merged["switch_context_mean_rx_bytes"].isna().sum() if "switch_context_mean_rx_bytes" in merged.columns else len(merged)
    if unmatched > 0:
        print(f"[dataset_builder] WARNING: {unmatched}/{len(merged)} flows did not "
              f"match any port_stats.csv dpid after stripping the 's' prefix -- "
              f"verify dpid==switch-number holds for this deployment (see docstring).")
    return merged.drop(columns=["dpid", "src_switch_str"])


def _run_id_of(flow_id: str) -> str:
    """Same run_id extraction as join_run_metadata: everything in Flow_ID
    before '__endpoint_' is '<class>_<run>' (e.g. 'http_001'), identifying
    which single capture/pcap this flow came from. Kept as one function so
    both places that need "which run did this flow come from" agree."""
    return flow_id.split("__endpoint_")[0]


def stratified_split(df: pd.DataFrame, label_col: str = "Label",
                      train_frac=0.7, val_frac=0.15, seed=42):
    """FIX (methodological bug found in review): this used to call
    sklearn.train_test_split() directly on individual FLOW rows, with no
    grouping by which capture run (pcap) each flow came from. Since
    feature_extraction/pcap_feature_extractor.py extracts MANY flow rows
    from a single pcap/run (e.g. http_001__flow0000, __flow0001, ...
    __flow0037), a row-level stratified split routinely scattered flows
    from the SAME run across train/val/test simultaneously -- confirmed
    empirically on dataset/processed/: with the current data (one run per
    class), all 10 runs appeared in all three splits at once. Test flows
    then shared the same capture window, background traffic, and timing
    conditions as training flows from the very same run -- a classic
    data-leakage pattern in traffic-classification research that makes any
    reported test-set accuracy/F1/etc. an unreliable measure of genuine
    generalization to a new experiment run, not just a slightly-optimistic
    estimate.

    Now splits at the RUN level (grouping by _run_id_of, the same run_id
    join_run_metadata uses): an entire run's flows go to exactly one of
    train/val/test, never split across them. Stratification is applied to
    the RUNS, using each run's label (every run belongs to exactly one
    class by construction -- one traffic-generation script per pcap;
    verified, not assumed: a run with more than one distinct label is
    reported below rather than silently resolved).

    KNOWN LIMITATION, surfaced here rather than hidden by falling back to
    the old leaky behavior: a class needs at least 3 distinct runs to give
    every split (train/val/test) real coverage. With fewer than 3 runs for
    a class, there is nothing valid to hold out -- its run(s) stay in
    train only, and this function prints exactly which classes that
    affects so it's visible in the build log and dataset_summary.md,
    instead of quietly producing train/val/test numbers that look
    complete but rest on leaked flows. Once more runs per class are
    captured, those classes automatically gain val/test coverage with no
    further code changes here.
    """
    work = df.copy()
    work["_run_id"] = work["Flow_ID"].map(_run_id_of)

    # Verify the "one label per run" assumption instead of silently trusting
    # it -- a run with mixed labels would mean flows from it could be
    # inconsistently stratified below.
    labels_per_run = work.groupby("_run_id")[label_col].nunique()
    mixed_label_runs = labels_per_run[labels_per_run > 1].index.tolist()
    if mixed_label_runs:
        print(f"[dataset_builder] WARNING: {len(mixed_label_runs)} run(s) contain "
              f"more than one distinct {label_col} value, breaking the "
              f"one-run-one-class assumption this split relies on: "
              f"{mixed_label_runs}. Each such run is stratified by its MAJORITY "
              f"label; investigate why a single run produced mixed labels.")

    run_labels = (work.groupby("_run_id")[label_col]
                  .agg(lambda s: s.value_counts().idxmax()))

    rng = random.Random(seed)
    train_runs, val_runs, test_runs = [], [], []
    insufficient_runs = []
    for label, run_ids in run_labels.groupby(run_labels):
        ids = sorted(run_ids.index.tolist())  # sort first for a seed-independent
        rng.shuffle(ids)                       # base ordering, then shuffle deterministically
        n = len(ids)
        if n < 3:
            # Not enough distinct runs to hold any out without either
            # leaking (splitting one run's flows across sets) or giving
            # this class zero training data -- keep it in train, report it.
            train_runs.extend(ids)
            insufficient_runs.append((label, n))
            continue
        n_train = max(1, min(round(n * train_frac), n - 2))
        n_val = max(1, min(round(n * val_frac), n - n_train - 1))
        train_runs.extend(ids[:n_train])
        val_runs.extend(ids[n_train:n_train + n_val])
        test_runs.extend(ids[n_train + n_val:])

    if insufficient_runs:
        print(f"[dataset_builder] NOTE: {len(insufficient_runs)} class(es) have "
              f"fewer than 3 distinct captured runs, so no val/test split is "
              f"possible for them without leaking flows across sets -- all their "
              f"flows are placed in train only: "
              + ", ".join(f"{lbl} (n_runs={n})" for lbl, n in insufficient_runs) +
              ". Capture more runs for these classes to get held-out coverage.")

    train = work[work["_run_id"].isin(train_runs)].drop(columns=["_run_id"])
    val = work[work["_run_id"].isin(val_runs)].drop(columns=["_run_id"])
    test = work[work["_run_id"].isin(test_runs)].drop(columns=["_run_id"])
    return train, val, test


def write_summary(df, train, val, test, out_path):
    lines = ["# Dataset Summary\n"]
    lines.append(f"Total flows: {len(df)}\n")
    lines.append("## Class balance (full dataset)\n")
    lines.append(df["Label"].value_counts().to_markdown() + "\n")
    lines.append(f"\n## Split sizes\ntrain={len(train)}  val={len(val)}  test={len(test)}\n")
    lines.append("\nSplits are grouped by capture run (see stratified_split's docstring) -- "
                  "no run's flows are split across train/val/test. A class with 0 rows in "
                  "val and/or test below has fewer than 3 distinct captured runs and needs "
                  "more runs captured before it can get held-out coverage.\n")
    lines.append("\n## Split class balance (train)\n")
    lines.append(train["Label"].value_counts().to_markdown() + "\n")
    lines.append("\n## Split class balance (val)\n")
    lines.append((val["Label"].value_counts() if not val.empty
                   else pd.Series(dtype=int, name="Label")).to_markdown() + "\n")
    lines.append("\n## Split class balance (test)\n")
    lines.append((test["Label"].value_counts() if not test.empty
                   else pd.Series(dtype=int, name="Label")).to_markdown() + "\n")
    Path(out_path).write_text("".join(lines))


def build(features_dir, experiment_log, ryu_stats_dir, out_dir):
    df = load_all_features(features_dir)
    df = join_run_metadata(df, experiment_log)
    df = join_ryu_link_stats(df, ryu_stats_dir)

    train, val, test = stratified_split(df)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train.to_csv(out / "train.csv", index=False)
    val.to_csv(out / "val.csv", index=False)
    test.to_csv(out / "test.csv", index=False)
    write_summary(df, train, val, test, out / "dataset_summary.md")

    print(f"Total flows: {len(df)} | train={len(train)} val={len(val)} test={len(test)}")
    print(f"Written to {out}/")
    return train, val, test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features-dir", default="results/features")
    parser.add_argument("--experiment-log", default="results/logs/experiment_log.csv")
    parser.add_argument("--ryu-stats-dir", default="results/ryu_stats")
    parser.add_argument("--out-dir", default="dataset/processed")
    args = parser.parse_args()
    build(args.features_dir, args.experiment_log, args.ryu_stats_dir, args.out_dir)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
