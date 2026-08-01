#!/usr/bin/env python3
"""
test_host_lock_released_on_exception.py -- proves traffic/host_lock.py's
HostLockManager always releases held locks, even when an exception is
raised inside the protected `with manager.acquire(...)` block, and even
when a multi-host acquisition only partially succeeds before failing.

This matters because both scheduler.py and congestion_injector.py call
cmd()/popen() (which can raise) while holding a host lock -- if a lock were
left held after an exception, that Host would be permanently unusable for
the rest of the run (a deadlock-by-orphaned-lock).

No Mininet involved -- pure unit test of host_lock.py, matching the
no-pytest / __main__ style used throughout tests/.

Run: python3 tests/test_host_lock_released_on_exception.py
"""
import sys
import threading
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "traffic"))
from host_lock import HostLockManager  # noqa: E402


def test_lock_released_when_exception_raised_inside_context():
    manager = HostLockManager()

    raised = False
    try:
        with manager.acquire(["h1"], timeout=1.0) as ok:
            assert ok, "expected the first acquisition to succeed"
            raise RuntimeError("simulated failure mid-operation")
    except RuntimeError:
        raised = True

    assert raised, "expected the simulated exception to propagate out of the with-block"

    # If release() didn't run, this immediately-following acquire on the
    # same name would have to wait out the full timeout and fail.
    acquired_again = manager.try_acquire(["h1"], timeout=0.05)
    assert acquired_again, (
        "h1 was not released after an exception inside the acquire() "
        "context -- the lock is orphaned")
    manager.release(["h1"])
    print("  [PASS] lock is released even when an exception is raised inside "
          "the acquire() context manager")


def test_lock_released_when_try_acquire_fails_partially():
    manager = HostLockManager()

    real_get_lock_for = manager._get_lock_for

    def flaky_get_lock_for(host_name):
        lock = real_get_lock_for(host_name)
        if host_name == "h2":
            # Simulate h2's acquisition failing outright (as if it were
            # already held elsewhere) by handing back a lock that's
            # pre-acquired by someone else, so this call's own
            # lock.acquire(timeout=...) call times out and returns False.
            lock.acquire()  # held by "someone else", not released here
        return lock

    with mock.patch.object(manager, "_get_lock_for", side_effect=flaky_get_lock_for):
        ok = manager.try_acquire(["h1", "h2"], timeout=0.2)

    assert not ok, "expected try_acquire to fail overall since h2 could not be locked"

    # h1 must NOT still be held by the failed try_acquire call -- it should
    # have been released as part of the all-or-nothing rollback.
    h1_available = manager.try_acquire(["h1"], timeout=0.05)
    assert h1_available, (
        "h1 remained locked after a partially-failed multi-host acquire -- "
        "it must be rolled back when a later name in the same call fails")
    manager.release(["h1"])
    print("  [PASS] a partially-successful multi-host acquire rolls back "
          "(releases) everything it had already acquired")


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    test_lock_released_when_exception_raised_inside_context()
    test_lock_released_when_try_acquire_fails_partially()
    print("\nAll checks PASS.")
