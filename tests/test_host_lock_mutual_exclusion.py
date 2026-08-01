#!/usr/bin/env python3
"""
test_host_lock_mutual_exclusion.py -- proves traffic/host_lock.py's
HostLockManager actually provides mutual exclusion per Host name: two real
threads racing to acquire the same host name can never hold it at the same
time, and locking one host name never blocks a concurrent acquisition of a
different host name (i.e. it's a per-host lock, not one big global lock that
would serialize all traffic unnecessarily).

This is a pure unit test of host_lock.py -- no Mininet involved, matching
the Fake-Host / no-pytest style already used elsewhere in tests/ (see
test_generator_partial_failure_cleanup.py).

Run: python3 tests/test_host_lock_mutual_exclusion.py
"""
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "traffic"))
from host_lock import HostLockManager  # noqa: E402


def intervals_overlap(a, b):
    """a, b are (start, end) tuples. True if they overlap in time."""
    return a[0] < b[1] and b[0] < a[1]


def test_two_threads_cannot_hold_same_host_simultaneously():
    manager = HostLockManager()
    intervals = []
    intervals_lock = threading.Lock()

    def worker(hold_seconds, start_delay):
        time.sleep(start_delay)
        with manager.acquire(["h1"], timeout=2.0) as ok:
            assert ok, "expected this thread to eventually acquire h1"
            start = time.time()
            time.sleep(hold_seconds)
            end = time.time()
            with intervals_lock:
                intervals.append((start, end))

    # Thread A holds h1 for 0.3s; Thread B tries shortly after, while A is
    # very likely still holding it, so their acquisitions are forced to
    # interleave in time rather than run genuinely concurrently.
    t_a = threading.Thread(target=worker, args=(0.3, 0.0))
    t_b = threading.Thread(target=worker, args=(0.1, 0.05))
    t_a.start()
    t_b.start()
    t_a.join(timeout=5)
    t_b.join(timeout=5)

    assert len(intervals) == 2, f"expected both threads to record an interval, got {intervals}"
    assert not intervals_overlap(intervals[0], intervals[1]), (
        f"the two threads' held-lock intervals overlap: {intervals} -- "
        f"this means both threads held host lock 'h1' at the same time")
    print("  [PASS] two threads never hold the same host name's lock at the same time")


def test_different_hosts_do_not_block_each_other():
    manager = HostLockManager()
    results = {}
    results_lock = threading.Lock()

    def worker(host_name):
        start = time.time()
        with manager.acquire([host_name], timeout=2.0) as ok:
            elapsed_to_acquire = time.time() - start
            time.sleep(0.2)
        with results_lock:
            results[host_name] = (ok, elapsed_to_acquire)

    t1 = threading.Thread(target=worker, args=("h1",))
    t2 = threading.Thread(target=worker, args=("h2",))
    start_both = time.time()
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)
    total_elapsed = time.time() - start_both

    assert results["h1"][0] and results["h2"][0], (
        f"both acquisitions should succeed: {results}")
    # If h2's acquisition had to wait on h1 (i.e. a single global lock),
    # total_elapsed would be close to 0.4s (serialized). Since they're
    # independent host names, both 0.2s sleeps should run concurrently, so
    # total wall time should stay well under 0.4s.
    assert total_elapsed < 0.35, (
        f"acquiring different host names appears to serialize "
        f"(took {total_elapsed:.3f}s) -- lock should be per-host, not global")
    print("  [PASS] locking different host names does not block each other "
          f"(total wall time {total_elapsed:.3f}s for two concurrent 0.2s holds)")


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    test_two_threads_cannot_hold_same_host_simultaneously()
    test_different_hosts_do_not_block_each_other()
    print("\nAll checks PASS.")
