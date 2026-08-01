#!/usr/bin/env python3
"""
generate_synthetic_features.py -- produces fake-but-schema-correct flow
feature CSVs (matching feature_extraction/pcap_feature_extractor.py's
FIELDNAMES exactly) and a matching experiment_log.csv, so the rest of the
pipeline (dataset_builder.py, ml/train_classifiers.py) can be validated end
to end in an environment without Mininet/Ryu/scapy/real traffic.

This is a TEST FIXTURE, not part of the research pipeline itself -- real
runs must come from pcap_feature_extractor.py against actual captures.
Class-dependent value ranges are chosen to be *roughly* plausible (video/bulk
have high byte rate, dns has tiny short flows, voip has small regular
packets) purely so the classifier has real separable signal to find; they are
not derived from any measurement.
"""
import csv
import random
from pathlib import Path

CLASSES = {
    "http":     dict(dur=(0.1, 3),   pkts=(5, 60),    plen=(200, 900),   rate_mult=1),
    "https":    dict(dur=(0.1, 3),   pkts=(5, 60),    plen=(250, 950),   rate_mult=1),
    "video":    dict(dur=(5, 30),    pkts=(500, 5000), plen=(900, 1400), rate_mult=8),
    "voip":     dict(dur=(5, 30),    pkts=(200, 1500), plen=(60, 220),   rate_mult=3),
    "ftp":      dict(dur=(1, 20),    pkts=(300, 8000), plen=(1000, 1460), rate_mult=10),
    "dns":      dict(dur=(0.01, 0.2), pkts=(2, 4),     plen=(40, 120),   rate_mult=1),
    "ssh":      dict(dur=(0.5, 5),   pkts=(10, 150),   plen=(50, 300),   rate_mult=1),
    "bulk_tcp": dict(dur=(3, 15),    pkts=(1000, 9000), plen=(1200, 1460), rate_mult=12),
    "bulk_udp": dict(dur=(3, 15),    pkts=(1000, 9000), plen=(1200, 1460), rate_mult=12),
    "replay":   dict(dur=(1, 10),    pkts=(50, 2000),  plen=(64, 1400),  rate_mult=4),
}

FIELDNAMES = ["Flow_ID", "Src_IP", "Dst_IP", "Src_Port", "Dst_Port", "Protocol",
              "Duration", "Fwd_Packets", "Bwd_Packets", "Fwd_Bytes", "Bwd_Bytes",
              "Total_Bytes", "Total_Packets", "Min_Packet_Length", "Max_Packet_Length",
              "Mean_Packet_Length", "Std_Packet_Length", "Packet_Rate", "Byte_Rate",
              "Fwd_IAT_Mean", "Fwd_IAT_Std", "Bwd_IAT_Mean", "Bwd_IAT_Std",
              "Flow_IAT_Mean", "Flow_IAT_Std", "Flow_Idle_Time", "TCP_Flags", "Label"]


def synth_flow(cls, spec, run_idx, flow_idx, rng, early_n_packets=None):
    dur = rng.uniform(*spec["dur"])
    pkts = rng.randint(*spec["pkts"])
    if early_n_packets is not None:
        # Simulate what pcap_feature_extractor.py --first-n-packets would
        # produce: truncate packet count and scale duration down
        # proportionally (an early flow hasn't run its full course yet).
        original_pkts = pkts
        pkts = min(pkts, early_n_packets)
        dur = dur * (pkts / max(original_pkts, 1))
        dur = max(dur, 0.001)
    plen_lo, plen_hi = spec["plen"]
    mean_plen = rng.uniform(plen_lo, plen_hi)
    std_plen = mean_plen * rng.uniform(0.05, 0.3)
    fwd_pkts = max(1, int(pkts * rng.uniform(0.4, 0.7)))
    bwd_pkts = max(0, pkts - fwd_pkts)
    total_bytes = int(pkts * mean_plen)
    fwd_bytes = int(total_bytes * fwd_pkts / max(pkts, 1))
    bwd_bytes = total_bytes - fwd_bytes
    return {
        "Flow_ID": f"{cls}_{run_idx:03d}__endpoint_dst__flow{flow_idx:04d}",
        "Src_IP": f"10.0.0.{rng.randint(1,24)}", "Dst_IP": f"10.0.0.{rng.randint(1,24)}",
        "Src_Port": rng.randint(1024, 65535), "Dst_Port": rng.randint(1, 65535),
        "Protocol": rng.choice(["TCP", "UDP"]),
        "Duration": round(dur, 6),
        "Fwd_Packets": fwd_pkts, "Bwd_Packets": bwd_pkts,
        "Fwd_Bytes": fwd_bytes, "Bwd_Bytes": bwd_bytes,
        "Total_Bytes": total_bytes, "Total_Packets": pkts,
        "Min_Packet_Length": max(1, int(mean_plen - 2 * std_plen)),
        "Max_Packet_Length": int(mean_plen + 2 * std_plen),
        "Mean_Packet_Length": round(mean_plen, 3), "Std_Packet_Length": round(std_plen, 3),
        "Packet_Rate": round(pkts / dur, 3),
        "Byte_Rate": round(total_bytes / dur, 3),
        "Fwd_IAT_Mean": round(dur / max(fwd_pkts, 1), 6), "Fwd_IAT_Std": round(rng.uniform(0, 0.01), 6),
        "Bwd_IAT_Mean": round(dur / max(bwd_pkts, 1), 6) if bwd_pkts else 0.0,
        "Bwd_IAT_Std": round(rng.uniform(0, 0.01), 6) if bwd_pkts else 0.0,
        "Flow_IAT_Mean": round(dur / max(pkts, 1), 6), "Flow_IAT_Std": round(rng.uniform(0, 0.01), 6),
        "Flow_Idle_Time": round(rng.uniform(0, dur * 0.1), 6),
        "TCP_Flags": "S|A|F" if rng.random() > 0.3 else "",
        "Label": cls,
    }


def main(out_dir="results/features", n_flows_per_class=300, seed=42,
         log_path="results/logs/experiment_log.csv", early_n_packets=None):
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    log_rows = []
    for cls, spec in CLASSES.items():
        rows = [synth_flow(cls, spec, run_idx=1, flow_idx=i, rng=rng,
                            early_n_packets=early_n_packets)
                for i in range(n_flows_per_class)]
        with open(out / f"{cls}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)
        log_rows.append([f"{cls}_001", cls, seed, "h1", "h2", "s1", "s2", 0, 100, 100, f"{cls}_001"])

    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "class", "seed", "src_host", "dst_host", "src_switch",
                     "dst_switch", "start_ts", "end_ts", "window_seconds", "pcap_prefix"])
        w.writerows(log_rows)

    print(f"Synthetic features written to {out}/ ({len(CLASSES)} classes x {n_flows_per_class} "
          f"flows, early_n_packets={early_n_packets})")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="results/features")
    parser.add_argument("--log-path", default="results/logs/experiment_log.csv")
    parser.add_argument("--early-n-packets", type=int, default=None,
                         help="Simulate --first-n-packets truncation for testing the "
                              "early-flow / online-serving dataset path")
    args = parser.parse_args()
    main(out_dir=args.out_dir, log_path=args.log_path, early_n_packets=args.early_n_packets)
