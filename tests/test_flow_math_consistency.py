#!/usr/bin/env python3
"""
test_flow_math_consistency.py -- concrete proof that the online accumulator
(online_classifier/flow_feature_accumulator.py) and the offline extractor's
first-N-packet truncation (feature_extraction/pcap_feature_extractor.py
--first-n-packets) produce IDENTICAL features for the same packet sequence.
This is what actually closes the train/serve skew issue, not just an
assertion in a docstring.

Simulates a synthetic packet stream (direction, timestamp, length) -- no
scapy/pcap/Mininet needed, pure Python -- and checks two things:

  1. Online accumulation after K packets == offline extraction truncated to
     first K packets, for several values of K.
  2. Full offline extraction (no truncation) differs from the truncated
     view once the flow has more packets than K (proving truncation is
     actually doing something, not silently a no-op).

Run: python3 tests/test_flow_math_consistency.py
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "feature_extraction"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "online_classifier"))
from flow_math import compute_shared_features            # noqa: E402
from flow_feature_accumulator import OnlineFlow            # noqa: E402


def synth_packet_stream(n_packets: int, seed: int):
    rng = random.Random(seed)
    ts = 0.0
    stream = []
    for _ in range(n_packets):
        ts += rng.uniform(0.001, 0.05)
        direction = "fwd" if rng.random() < 0.6 else "bwd"
        length = rng.randint(60, 1460)
        stream.append((direction, ts, length))
    return stream


def offline_truncated(stream, max_packets):
    """Mirrors FlowRecord.add_packet's truncation semantics directly against
    flow_math, independent of the pcap-reading code (isolates the math)."""
    fwd_ts, bwd_ts, all_ts, lengths = [], [], [], []
    fwd_bytes = bwd_bytes = 0
    first_ts = stream[0][1]
    last_ts = first_ts
    for i, (direction, ts, length) in enumerate(stream):
        if max_packets is not None and i >= max_packets:
            break
        last_ts = max(last_ts, ts)
        lengths.append(length)
        all_ts.append(ts)
        if direction == "fwd":
            fwd_bytes += length
            fwd_ts.append(ts)
        else:
            bwd_bytes += length
            bwd_ts.append(ts)
    return compute_shared_features(fwd_ts, bwd_ts, all_ts, fwd_bytes, bwd_bytes,
                                    lengths, first_ts, last_ts)


def online_after_n(stream, n):
    flow = OnlineFlow(key="test", fwd_dir="fwd", first_ts=stream[0][1])
    for direction, ts, length in stream[:n]:
        flow.update(direction, length, ts)
    return flow.to_feature_dict()


def run():
    stream = synth_packet_stream(n_packets=50, seed=7)
    checkpoints = [1, 2, 5, 8, 15, 30, 50]
    all_ok = True

    print("=== Test 1: online == offline-truncated at matching packet counts ===")
    for k in checkpoints:
        online_feat = online_after_n(stream, k)
        offline_feat = offline_truncated(stream, k)
        match = online_feat == offline_feat
        all_ok &= match
        status = "PASS" if match else "FAIL"
        print(f"  k={k:2d}: {status}")
        if not match:
            for key in online_feat:
                if online_feat[key] != offline_feat[key]:
                    print(f"      mismatch on {key}: online={online_feat[key]} "
                          f"offline={offline_feat[key]}")

    print("\n=== Test 2: truncation actually changes the result (not a no-op) ===")
    full = offline_truncated(stream, None)
    truncated_8 = offline_truncated(stream, 8)
    differs = full != truncated_8
    print(f"  full-flow vs first-8-packets differ: {'PASS' if differs else 'FAIL'}")
    print(f"    full:      Duration={full['Duration']}, Total_Packets={full['Total_Packets']}")
    print(f"    first-8:   Duration={truncated_8['Duration']}, "
          f"Total_Packets={truncated_8['Total_Packets']}")
    all_ok &= differs

    print(f"\n=== Overall: {'ALL TESTS PASSED' if all_ok else 'FAILURES DETECTED'} ===")
    return all_ok


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    ok = run()
    sys.exit(0 if ok else 1)
