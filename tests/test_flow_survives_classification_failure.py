#!/usr/bin/env python3
"""
test_flow_survives_classification_failure.py -- proves the fix for the real
bug found in review: FlowTable used to delete a ready flow's data BEFORE
attempting classification (pop_if_ready), so a failed/timed-out classifier
call permanently lost that flow's data with no retry and no error surfaced.

Simulates the exact call pattern ryu_app/stats_and_forwarding.py's
_maybe_classify() uses: peek_ready_features() (should never remove
anything) -> attempt classification -> mark_classified() only on success.

Run: python3 tests/test_flow_survives_classification_failure.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "online_classifier"))
from flow_feature_accumulator import FlowTable  # noqa: E402


def simulate_classify_attempt(table: FlowTable, five_tuple, should_succeed: bool):
    """Mirrors ryu_app/stats_and_forwarding.py::_maybe_classify()'s logic
    exactly, with a simulated classifier call instead of a real HTTP request."""
    features = table.peek_ready_features(five_tuple)
    if features is None:
        return None
    if should_succeed:
        table.mark_classified(five_tuple)
        return "classified_ok"
    else:
        # simulates the try/except catching a request failure -- note:
        # deliberately does NOT call mark_classified()
        return None


def run():
    all_ok = True
    table = FlowTable(min_packets_for_prediction=2)

    for _ in range(3):
        table.observe_packet("10.0.0.1", "10.0.0.2", 5000, 80, "TCP", 100)

    five_tuple = ("10.0.0.1", "10.0.0.2", 5000, 80, "TCP")

    for i in range(3):
        result = simulate_classify_attempt(table, five_tuple, should_succeed=False)
        still_present = five_tuple in table.flows
        all_ok &= still_present
        print(f"Attempt {i+1} (simulated failure): flow still in table -> "
              f"{'PASS' if still_present else 'FAIL'}")

    still_ready = table.peek_ready_features(five_tuple) is not None
    all_ok &= still_ready
    print(f"Flow still ready for classification after 3 failures -> "
          f"{'PASS' if still_ready else 'FAIL'}")

    result = simulate_classify_attempt(table, five_tuple, should_succeed=True)
    removed_after_success = five_tuple not in table.flows
    all_ok &= removed_after_success
    print(f"Flow removed from table only AFTER successful classification -> "
          f"{'PASS' if removed_after_success else 'FAIL'}")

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
