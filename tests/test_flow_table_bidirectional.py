#!/usr/bin/env python3
"""
test_flow_table_bidirectional.py -- proves FlowTable.observe_packet()
correctly merges forward and reverse-direction packets of the same
conversation into ONE flow entry, matching
feature_extraction/pcap_feature_extractor.py's fwd_key/bwd_key logic exactly.
Catches the bug the old observe() had: reverse-direction packets (e.g. a
server's ACK back to a client) would silently start a second, separate
OnlineFlow instead of being merged into the existing one.

Run: python3 tests/test_flow_table_bidirectional.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "online_classifier"))
from flow_feature_accumulator import FlowTable  # noqa: E402


def run():
    table = FlowTable(min_packets_for_prediction=3)

    # Client -> Server (SYN)
    flow1, key1 = table.observe_packet("10.0.0.1", "10.0.0.2", 5000, 80, "TCP", 60)
    # Server -> Client (SYN-ACK) -- fields swapped, this is what a Ryu
    # packet_in handler literally sees for the reverse-direction packet
    flow2, key2 = table.observe_packet("10.0.0.2", "10.0.0.1", 80, 5000, "TCP", 60)
    # Client -> Server (ACK) -- forward direction again
    flow3, key3 = table.observe_packet("10.0.0.1", "10.0.0.2", 5000, 80, "TCP", 60)

    all_ok = True

    same_flow = (flow1 is flow2 is flow3)
    all_ok &= same_flow
    print(f"Test: fwd/bwd/fwd packets merge into ONE OnlineFlow object -> "
          f"{'PASS' if same_flow else 'FAIL'}")

    same_key = (key1 == key2 == key3)
    all_ok &= same_key
    print(f"Test: canonical key stays consistent across direction switches -> "
          f"{'PASS' if same_key else 'FAIL'} (key={key1})")

    correct_counts = (flow1.fwd_pkts if hasattr(flow1, 'fwd_pkts') else len(flow1.fwd_ts)) == 2
    n_fwd = len(flow1.fwd_ts)
    n_bwd = len(flow1.bwd_ts)
    counts_ok = n_fwd == 2 and n_bwd == 1
    all_ok &= counts_ok
    print(f"Test: direction counts correct (2 fwd, 1 bwd) -> "
          f"{'PASS' if counts_ok else 'FAIL'} (fwd={n_fwd}, bwd={n_bwd})")

    only_one_flow_in_table = len(table.flows) == 1
    all_ok &= only_one_flow_in_table
    print(f"Test: table contains exactly 1 flow, not 2 -> "
          f"{'PASS' if only_one_flow_in_table else 'FAIL'} (n={len(table.flows)})")

    # A genuinely different conversation must NOT be merged in
    flow4, key4 = table.observe_packet("10.0.0.3", "10.0.0.4", 6000, 443, "TCP", 100)
    distinct = (flow4 is not flow1) and len(table.flows) == 2
    all_ok &= distinct
    print(f"Test: a genuinely different flow stays separate -> "
          f"{'PASS' if distinct else 'FAIL'}")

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
