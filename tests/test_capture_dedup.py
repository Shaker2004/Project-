#!/usr/bin/env python3
"""
test_capture_dedup.py -- proves select_canonical_files() only ever picks the
endpoint capture(s), never the optional diagnostic core-link captures, so a
multi-hop flow (which under the OLD switch-port-capture design would appear
in N core pcaps for an N-hop path) cannot be double-counted even if
`capture.also_capture_core_links: true` is turned on.

No scapy/pcap parsing needed -- this tests the file-selection logic only,
using empty placeholder files, which is pure Python and runs anywhere.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "feature_extraction"))
from pcap_feature_extractor import select_canonical_files  # noqa: E402


def run():
    all_ok = True
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        # Simulate what a run directory looks like with diagnostics enabled:
        # 2 endpoint captures (both see the SAME flow -- the actual duplication
        # risk if both were read) + 3 core-link diagnostic captures for a flow
        # that crossed 3 inter-switch hops (the OLD duplication trap this
        # whole redesign fixes).
        (d / "http_001__endpoint_src.pcap").touch()
        (d / "http_001__endpoint_dst.pcap").touch()
        (d / "http_001__core_s1-eth3.pcap").touch()
        (d / "http_001__core_s4-eth2.pcap").touch()
        (d / "http_001__core_s7-eth1.pcap").touch()

        selected = select_canonical_files(str(d), canonical_endpoint="dst")
        selected_names = sorted(p.name for p in selected)
        expected = ["http_001__endpoint_dst.pcap"]  # exactly ONE file: the canonical one

        ok = selected_names == expected
        all_ok &= ok
        print(f"Test: exactly one canonical endpoint file selected (not both, not core) "
              f"-> {'PASS' if ok else 'FAIL'}")
        print(f"  selected: {selected_names}")
        if not ok:
            print(f"  expected: {expected}")

        core_leaked = any("__core_" in n for n in selected_names)
        all_ok &= not core_leaked
        print(f"Test: zero core-link diagnostic files leaked into selection -> "
              f"{'PASS' if not core_leaked else 'FAIL'}")

        both_endpoints_leaked = len(selected_names) > 1
        all_ok &= not both_endpoints_leaked
        print(f"Test: both endpoint files NOT read together (would double-count "
              f"the same flow) -> {'PASS' if not both_endpoints_leaked else 'FAIL'}")

    # DECISION UPDATE (project owner): the fallback tested here was removed
    # -- a directory with no `__endpoint_*` files is now a hard failure
    # (RuntimeError) instead of a silent "return all pcaps" fallback, since
    # that fallback could double-count multi-hop flows and mix in
    # diagnostic-only `__core_*` captures. This test now proves the
    # failure happens loudly instead of silently.
    with tempfile.TemporaryDirectory() as tmp2:
        d2 = Path(tmp2)
        (d2 / "http_002__core_s1-eth3.pcap").touch()
        (d2 / "http_002__core_s4-eth2.pcap").touch()
        try:
            select_canonical_files(str(d2))
            ok2 = False
            print("Test: missing endpoint files raises RuntimeError -> "
                  "FAIL (no exception raised)")
        except RuntimeError as e:
            ok2 = "__endpoint_" in str(e)
            print(f"Test: missing endpoint files raises RuntimeError -> "
                  f"{'PASS' if ok2 else 'FAIL'}")
        all_ok &= ok2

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
