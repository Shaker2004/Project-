#!/usr/bin/env python3
"""
pcap_feature_extractor.py -- custom Python flow-feature extractor (the
"Custom Python extractor" option from the spec's Feature Extraction section).

Groups packets into bidirectional flows by 5-tuple (src_ip, dst_ip, src_port,
dst_port, protocol), the forward direction being whichever endpoint sent the
first packet. All per-flow statistics come from feature_extraction/flow_math.py
-- the same module online_classifier/flow_feature_accumulator.py uses -- so
there is exactly one implementation of every formula (see flow_math.py
docstring for why this matters).

Two fixes vs. the previous version of this file, both requested explicitly:

1. FLOW DE-DUPLICATION. capture/capture_manager.py now captures at the two
   Mininet HOST endpoints of the labeled flow (not every switch interface),
   so each packet is captured exactly once by construction -- see
   capture_manager.py's docstring. This extractor adds a second, defensive
   layer: `select_canonical_files()` only reads files matching the
   `*__endpoint_<host>.pcap` naming convention and explicitly SKIPS any
   `*__core_*` diagnostic captures that might also be present in the same
   directory (e.g. if `capture.also_capture_core_links` was enabled for
   link-level diagnostics) so they can never accidentally double-count a flow.

2. TRAIN/SERVE CONSISTENCY. `--first-n-packets N` truncates every flow to
   only its first N packets before computing features, mirroring exactly
   what online_classifier/flow_feature_accumulator.py sees at serving time
   (min_packets_for_prediction). Running this extractor twice -- once
   without truncation (full-flow, for the research/offline classification
   study) and once with `--first-n-packets` matching the serving threshold
   (for the model that actually gets deployed via serving_api.py) -- means
   the deployed model is trained on the same partial-flow distribution it
   will see live, not on complete-flow statistics it will never have at
   prediction time. See docs/pipeline_design.md, "Train/serve skew fix".

Usage:
    # Full-flow dataset (research / offline classification study):
    python3 feature_extraction/pcap_feature_extractor.py \
        --captures-root captures --out-dir results/features

    # Early-flow dataset matching the online classifier's min_packets=8
    # (used to train the model serving_api.py actually deploys):
    python3 feature_extraction/pcap_feature_extractor.py \
        --captures-root captures --out-dir results/features_early \
        --first-n-packets 8
"""
import argparse
import csv
import sys
from pathlib import Path

try:
    from scapy.all import IP, TCP, UDP
    from scapy.utils import PcapReader
    SCAPY_AVAILABLE = True
except ImportError:
    SCAPY_AVAILABLE = False

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flow_math import compute_shared_features, SHARED_FEATURE_COLS


class FlowRecord:
    __slots__ = ("key", "fwd_dir", "first_ts", "last_ts", "fwd_bytes", "bwd_bytes",
                 "pkt_lengths", "fwd_ts", "bwd_ts", "all_ts", "tcp_flags",
                 "protocol", "src_port", "dst_port", "n_packets_seen")

    def __init__(self, key, fwd_dir, first_pkt_ts, protocol, src_port, dst_port):
        self.key = key
        self.fwd_dir = fwd_dir
        self.first_ts = first_pkt_ts
        self.last_ts = first_pkt_ts
        self.fwd_bytes = 0
        self.bwd_bytes = 0
        self.pkt_lengths = []
        self.fwd_ts = []
        self.bwd_ts = []
        self.all_ts = []
        self.tcp_flags = set()
        self.protocol = protocol
        self.src_port = src_port
        self.dst_port = dst_port
        self.n_packets_seen = 0

    def add_packet(self, direction, ts, length, flags=None, max_packets=None):
        """If max_packets is set, packets beyond that count are ignored --
        this is what implements --first-n-packets truncation, applied at
        accumulation time so Duration/Packet_Rate/etc. are computed over the
        truncated window exactly like the online accumulator would see it,
        not computed over the full flow and then re-derived."""
        if max_packets is not None and self.n_packets_seen >= max_packets:
            return False
        self.n_packets_seen += 1
        self.last_ts = max(self.last_ts, ts)
        self.pkt_lengths.append(length)
        self.all_ts.append(ts)
        if direction == self.fwd_dir:
            self.fwd_bytes += length
            self.fwd_ts.append(ts)
        else:
            self.bwd_bytes += length
            self.bwd_ts.append(ts)
        if flags:
            self.tcp_flags.add(flags)
        return True


def select_canonical_files(pcap_dir: str, canonical_endpoint: str = "dst"):
    """Fix #1 (defense in depth): only ever read the ONE canonical per-run
    endpoint capture (config: capture.canonical_endpoint, default 'dst'),
    never both endpoint files (both see the same flow from different
    vantage points -- reading both would itself be a duplication path) and
    never a diagnostic core-link capture. See module docstring.
    """
    all_pcaps = sorted(Path(pcap_dir).glob("*.pcap"))
    endpoint_files = {p: p.stem.split("__endpoint_")[-1]
                       for p in all_pcaps if "__endpoint_" in p.stem}

    preferred = [p for p, role in endpoint_files.items() if role == canonical_endpoint]
    if preferred:
        skipped = [p for p in all_pcaps if p not in preferred]
        if skipped:
            print(f"[pcap_feature_extractor] using canonical endpoint="
                  f"'{canonical_endpoint}', skipping {len(skipped)} other pcap(s) "
                  f"in {pcap_dir}: {[p.name for p in skipped]}")
        return preferred

    if endpoint_files:
        # Canonical role missing (e.g. capture failed on that host) but the
        # OTHER endpoint's file exists -- fall back to it rather than losing
        # the run entirely. Still exactly one file, still zero duplication.
        fallback = list(endpoint_files.keys())
        print(f"[pcap_feature_extractor] canonical endpoint '{canonical_endpoint}' "
              f"not found in {pcap_dir}, falling back to available endpoint file(s): "
              f"{[p.name for p in fallback]}")
        return fallback[:1]  # still only one -- never both endpoints together

    if all_pcaps:
        # DECISION (per project owner, review finding closed): missing
        # `__endpoint_*` files is now a hard failure, not a silent fallback
        # to ALL pcaps in the directory. Returning every pcap present
        # (including `__core_*` diagnostic captures, see module docstring)
        # reintroduces exactly the multi-hop double-counting bug this
        # module's naming convention exists to prevent, and did so with no
        # visible error to the caller -- process_directory() would happily
        # build dataset rows from duplicated or diagnostic-only captures.
        # A directory with no `__endpoint_*` files means something upstream
        # (capture_manager.py, or a manual/legacy capture) did not produce
        # what the pipeline requires, so this must stop the run rather than
        # silently degrade the dataset.
        raise RuntimeError(
            f"[pcap_feature_extractor] no '__endpoint_*' files found in "
            f"{pcap_dir} ({len(all_pcaps)} other pcap(s) present: "
            f"{[p.name for p in all_pcaps]}). Refusing to fall back to all "
            f"pcaps in this directory -- that risks multi-hop flow "
            f"duplication and mixing in non-endpoint diagnostic captures. "
            f"Re-capture this window with the current capture_manager.py, "
            f"or remove this directory from the dataset build if the "
            f"capture is known-bad."
        )
    return []


def extract_flows_from_pcap(pcap_path: str, max_packets_per_flow=None) -> dict:
    """Returns dict[flow_key] -> FlowRecord for a single pcap file."""
    if not SCAPY_AVAILABLE:
        raise RuntimeError(
            "scapy is not installed. Install with: pip install scapy --break-system-packages "
            "(this extractor must run on the lab machine where pcaps are captured)."
        )
    flows = {}
    with PcapReader(pcap_path) as reader:
        for pkt in reader:
            if IP not in pkt:
                continue
            ip = pkt[IP]
            proto = "TCP" if TCP in pkt else ("UDP" if UDP in pkt else str(ip.proto))
            sport = pkt[TCP].sport if TCP in pkt else (pkt[UDP].sport if UDP in pkt else 0)
            dport = pkt[TCP].dport if TCP in pkt else (pkt[UDP].dport if UDP in pkt else 0)

            fwd_key = (ip.src, ip.dst, sport, dport, proto)
            bwd_key = (ip.dst, ip.src, dport, sport, proto)
            ts = float(pkt.time)
            # snaplen truncates captured bytes (config/traffic_config.yaml sets
            # capture.snaplen: 96 for "headers only"), so len(pkt) only reflects
            # the truncated capture length, not the real on-wire packet size.
            # scapy's PcapReader sets pkt.wirelen from the pcap record's
            # orig_len field, which is the untruncated size -- use that instead,
            # falling back to len(pkt) for the rare case wirelen isn't set.
            length = getattr(pkt, "wirelen", None) or len(pkt)
            flags = str(pkt[TCP].flags) if TCP in pkt else None

            if fwd_key in flows:
                flows[fwd_key].add_packet("fwd", ts, length, flags, max_packets_per_flow)
            elif bwd_key in flows:
                flows[bwd_key].add_packet("bwd", ts, length, flags, max_packets_per_flow)
            else:
                rec = FlowRecord(fwd_key, "fwd", ts, proto, sport, dport)
                rec.add_packet("fwd", ts, length, flags, max_packets_per_flow)
                flows[fwd_key] = rec
    return flows


def flow_to_row(flow_id: str, rec: FlowRecord, label: str) -> dict:
    shared = compute_shared_features(
        fwd_ts=rec.fwd_ts, bwd_ts=rec.bwd_ts, all_ts=rec.all_ts,
        fwd_bytes=rec.fwd_bytes, bwd_bytes=rec.bwd_bytes,
        pkt_lengths=rec.pkt_lengths, first_ts=rec.first_ts, last_ts=rec.last_ts,
    )
    return {
        "Flow_ID": flow_id, "Src_IP": rec.key[0], "Dst_IP": rec.key[1],
        "Src_Port": rec.src_port, "Dst_Port": rec.dst_port, "Protocol": rec.protocol,
        **shared,
        "TCP_Flags": "|".join(sorted(rec.tcp_flags)) if rec.tcp_flags else "",
        "Label": label,
    }


FIELDNAMES = (["Flow_ID", "Src_IP", "Dst_IP", "Src_Port", "Dst_Port", "Protocol"]
              + SHARED_FEATURE_COLS + ["TCP_Flags", "Label"])


def process_directory(pcap_dir: str, label: str, out_csv: str, first_n_packets=None,
                       canonical_endpoint: str = "dst"):
    rows = []
    # BUG FIX (review finding #4): select_canonical_files() returns ONE file
    # per experiment run/repeat, not one file total -- with
    # experiment.repeats > 1 (the normal case) it legitimately returns
    # several pcaps for this label, one per run. A cross-file
    # "seen_flow_keys_this_run" dict used to silently drop any 5-tuple that
    # repeated between two different runs (very possible with fixed ports
    # like DNS=53 or a bounded ephemeral range like iperf3 6000-6900), even
    # though those are real, independent flows captured at different times.
    # Duplicate detection is scoped to WITHIN a single pcap file only, where
    # it's genuinely meaningful; extract_flows_from_pcap() already returns
    # one FlowRecord per unique key for a given file (packets for the same
    # key accumulate into the same record), so no cross-file dedup is
    # applied here at all -- every run's flows are kept.
    for pcap_path in select_canonical_files(pcap_dir, canonical_endpoint):
        flows = extract_flows_from_pcap(str(pcap_path), max_packets_per_flow=first_n_packets)
        for i, (key, rec) in enumerate(flows.items()):
            flow_id = f"{pcap_path.stem}__flow{i:04d}"
            rows.append(flow_to_row(flow_id, rec, label))

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pcap-dir")
    parser.add_argument("--label")
    parser.add_argument("--out")
    parser.add_argument("--captures-root", help="process every subdir as its own label")
    parser.add_argument("--out-dir")
    parser.add_argument("--first-n-packets", type=int, default=None,
                         help="Truncate every flow to its first N packets, matching "
                              "the online classifier's min_packets_for_prediction, "
                              "to produce a train/serve-consistent dataset.")
    parser.add_argument("--canonical-endpoint", default="dst", choices=["src", "dst"],
                         help="Must match config/traffic_config.yaml capture.canonical_endpoint")
    args = parser.parse_args()

    if args.captures_root:
        root = Path(args.captures_root)
        out_dir = Path(args.out_dir or "results/features")
        failures = []
        for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            label = class_dir.name
            out_csv = out_dir / f"{label}.csv"
            # select_canonical_files() now raises RuntimeError instead of
            # silently falling back when a directory has no '__endpoint_*'
            # files. In batch mode (multiple classes) that must not abort
            # extraction for every OTHER, healthy class directory -- catch
            # per-directory, report, and continue; exit non-zero at the end
            # if anything failed so the failure is still visible to callers/CI.
            try:
                n = process_directory(str(class_dir), label, str(out_csv),
                                       args.first_n_packets, args.canonical_endpoint)
                print(f"{label}: {n} flows -> {out_csv}")
            except RuntimeError as e:
                failures.append(label)
                print(f"{label}: FAILED -- {e}")
        if failures:
            raise SystemExit(
                f"[pcap_feature_extractor] {len(failures)} class dir(s) failed "
                f"extraction: {failures}. See errors above."
            )
    else:
        n = process_directory(args.pcap_dir, args.label, args.out,
                               args.first_n_packets, args.canonical_endpoint)
        print(f"{args.label}: {n} flows -> {args.out}")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
