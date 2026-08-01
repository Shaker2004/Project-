#!/usr/bin/env python3
"""
flow_math.py -- the SINGLE implementation of every flow-feature formula used
by both the offline extractor (feature_extraction/pcap_feature_extractor.py)
and the online accumulator (online_classifier/flow_feature_accumulator.py).

This module exists specifically to close the train/serve skew that existed
before: previously, flow_feature_accumulator.py hardcoded 0.0 for Fwd_IAT /
Bwd_IAT / Flow_Idle_Time because it had its own, separate (and incomplete)
logic. Now both call the exact same functions, so any feature computable from
a partial flow is computed identically online and offline. The only remaining
difference between online and offline features is which packets have been
seen so far (partial vs. complete flow) -- an honest, irreducible difference
that is handled separately by training a serving model on early-truncated
flows (see pcap_feature_extractor.py's --first-n-packets and
docs/pipeline_design.md Section "Train/serve skew fix").

FEATURE_ORDER is the canonical column list/order. Both extractors build
their output dict with exactly these keys (a subset for the online path,
since Src_IP/Dst_IP/Flow_ID/Label aren't meaningful mid-flow), and
ml/train_classifiers.py's NON_FEATURE_COLS + numeric-column auto-detection
means column order doesn't have to match exactly -- but keeping the *names*
identical is what actually matters and is enforced here.
"""
import statistics

FLOW_IDLE_THRESHOLD_SEC = 2.0  # gap beyond which we log the interval as idle time

# Columns that exist in the full offline record but are metadata, not model
# input features (mirrors ml/train_classifiers.py's NON_FEATURE_COLS).
METADATA_COLS = {"Flow_ID", "Src_IP", "Dst_IP", "Label", "TCP_Flags",
                  "src_switch", "dst_switch"}

# The feature columns BOTH the offline extractor and the online accumulator
# must be able to produce, in this exact naming. This is the contract.
SHARED_FEATURE_COLS = [
    "Duration", "Fwd_Packets", "Bwd_Packets", "Fwd_Bytes", "Bwd_Bytes",
    "Total_Bytes", "Total_Packets", "Min_Packet_Length", "Max_Packet_Length",
    "Mean_Packet_Length", "Std_Packet_Length", "Packet_Rate", "Byte_Rate",
    "Fwd_IAT_Mean", "Fwd_IAT_Std", "Bwd_IAT_Mean", "Bwd_IAT_Std",
    "Flow_IAT_Mean", "Flow_IAT_Std", "Flow_Idle_Time",
]


def iat_stats(timestamps):
    """Mean/std inter-arrival time for a (possibly unsorted) list of
    timestamps. Used identically for fwd-only, bwd-only, and combined."""
    if len(timestamps) < 2:
        return 0.0, 0.0
    ts = sorted(timestamps)
    diffs = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
    mean = statistics.mean(diffs)
    std = statistics.pstdev(diffs) if len(diffs) > 1 else 0.0
    return mean, std


def idle_time(timestamps, threshold_sec=FLOW_IDLE_THRESHOLD_SEC):
    """Sum of inter-packet gaps exceeding `threshold_sec` -- same definition
    used online (over packets-seen-so-far) and offline (over the whole flow);
    the online value is necessarily a lower bound on the eventual offline
    value, which is expected and fine since it's recomputed from the same
    formula over a growing window, not approximated differently."""
    ts = sorted(timestamps)
    idle = 0.0
    for i in range(len(ts) - 1):
        gap = ts[i + 1] - ts[i]
        if gap > threshold_sec:
            idle += gap
    return idle


def packet_length_stats(lengths):
    if not lengths:
        return 0, 0, 0.0, 0.0
    mn, mx = min(lengths), max(lengths)
    mean = statistics.mean(lengths)
    std = statistics.pstdev(lengths) if len(lengths) > 1 else 0.0
    return mn, mx, mean, std


def compute_shared_features(fwd_ts, bwd_ts, all_ts, fwd_bytes, bwd_bytes,
                             pkt_lengths, first_ts, last_ts) -> dict:
    """The one true implementation. Both extractors call this with whatever
    packets they have observed (all of them offline, first-N online)."""
    duration = max(last_ts - first_ts, 1e-6)
    fwd_pkts, bwd_pkts = len(fwd_ts), len(bwd_ts)
    total_pkts = fwd_pkts + bwd_pkts
    total_bytes = fwd_bytes + bwd_bytes
    min_len, max_len, mean_len, std_len = packet_length_stats(pkt_lengths)
    fwd_iat_mean, fwd_iat_std = iat_stats(fwd_ts)
    bwd_iat_mean, bwd_iat_std = iat_stats(bwd_ts)
    flow_iat_mean, flow_iat_std = iat_stats(all_ts)

    return {
        "Duration": round(duration, 6),
        "Fwd_Packets": fwd_pkts, "Bwd_Packets": bwd_pkts,
        "Fwd_Bytes": fwd_bytes, "Bwd_Bytes": bwd_bytes,
        "Total_Bytes": total_bytes, "Total_Packets": total_pkts,
        "Min_Packet_Length": min_len, "Max_Packet_Length": max_len,
        "Mean_Packet_Length": round(mean_len, 3), "Std_Packet_Length": round(std_len, 3),
        "Packet_Rate": round(total_pkts / duration, 3),
        "Byte_Rate": round(total_bytes / duration, 3),
        "Fwd_IAT_Mean": round(fwd_iat_mean, 6), "Fwd_IAT_Std": round(fwd_iat_std, 6),
        "Bwd_IAT_Mean": round(bwd_iat_mean, 6), "Bwd_IAT_Std": round(bwd_iat_std, 6),
        "Flow_IAT_Mean": round(flow_iat_mean, 6), "Flow_IAT_Std": round(flow_iat_std, 6),
        "Flow_Idle_Time": round(idle_time(all_ts), 6),
    }
