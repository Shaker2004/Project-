#!/usr/bin/env python3
"""
host_lock.py -- shared Host-Lock coordination between traffic/scheduler.py
and traffic/congestion_injector.py.

Problem this fixes: scheduler.py drives one Mininet Host pair (src/dst) for
the duration of a traffic-generation window, while CongestionInjector's
background threads (background_iperf, queue_buildup) independently pick
Mininet hosts of their own via _hosts_on_switch() and call cmd()/popen() on
them. Nothing previously stopped the injector from picking the *same* Host
object the scheduler is currently driving, so two callers could end up
calling cmd()/popen() on one Host concurrently -- which Mininet's Host/Node
implementation does not guarantee is safe.

This module provides a single process-wide registry of per-host-name locks
(keyed by the Mininet host's string name, e.g. "h1" -- not the Host object
itself, since both callers resolve the same name to their own object via
net.get()/link traversal, so the name is the only value guaranteed to match
across both sides). Both scheduler.py and congestion_injector.py must reach
the registry only through get_host_lock_manager() so they share the exact
same HostLockManager instance instead of two independent ones.

Design constraints this satisfies:
  - acquiring multiple host names is atomic from the caller's point of view
    (all-or-nothing) and always locks names in sorted order to avoid the
    classic lock-ordering deadlock between two multi-host acquisitions.
  - acquisition never blocks indefinitely: try_acquire()/acquire() take a
    bounded timeout and return/yield False on failure instead of waiting
    forever.
  - release() is always safe to call, even if the corresponding acquire
    never succeeded (defensive, since it's driven from `finally` blocks).
  - acquire() is a context manager that guarantees release() runs in
    `finally`, so a lock is never left held if an exception is raised while
    it's held.
"""
import contextlib
import threading


class HostLockManager:
    """Registry of per-host-name locks, safe to share across threads."""

    def __init__(self):
        self._locks = {}
        self._table_lock = threading.Lock()

    def _get_lock_for(self, host_name: str) -> threading.Lock:
        """Lazily create (thread-safely) the lock for a given host name."""
        with self._table_lock:
            lock = self._locks.get(host_name)
            if lock is None:
                lock = threading.Lock()
                self._locks[host_name] = lock
            return lock

    def try_acquire(self, host_names, timeout: float = 0.5) -> bool:
        """Try to acquire every name in host_names as one atomic unit.

        Locks are always attempted in sorted-name order (regardless of the
        order the caller passed them in) so that two concurrent multi-host
        acquisitions can never deadlock by holding locks in opposite order.

        If any single acquisition doesn't complete within `timeout` seconds,
        everything already acquired in this call is released immediately and
        False is returned -- there is no unbounded wait.
        """
        ordered = sorted(set(host_names))
        acquired = []
        try:
            for name in ordered:
                lock = self._get_lock_for(name)
                if lock.acquire(timeout=timeout):
                    acquired.append(name)
                else:
                    return False
            return True
        finally:
            if len(acquired) != len(ordered):
                # Partial (or total) failure -- release whatever this call
                # itself acquired so nothing is left held "orphaned".
                for name in acquired:
                    self._get_lock_for(name).release()

    def release(self, host_names) -> None:
        """Release every name in host_names. Safe/idempotent: never raises,
        even if a name wasn't actually held (e.g. called defensively from a
        `finally` block after a failed or partial acquire)."""
        for name in set(host_names):
            lock = self._locks.get(name)
            if lock is None:
                continue
            try:
                lock.release()
            except RuntimeError:
                # Lock wasn't held by anyone -- ignore, release() must never
                # raise so callers can always call it unconditionally.
                pass

    @contextlib.contextmanager
    def acquire(self, host_names, timeout: float = 0.5):
        """Context manager yielding True/False depending on whether all of
        host_names were successfully locked within `timeout` seconds.

            with manager.acquire([src.name, dst.name], timeout=0.5) as ok:
                if not ok:
                    ...  # caller decides the fallback (skip/continue/etc.)
                else:
                    ...  # protected region -- exclusive use of these hosts

        release() is always called in `finally` here, so the lock(s) are
        freed even if an exception is raised inside the `with` block.
        """
        ok = self.try_acquire(host_names, timeout=timeout)
        try:
            yield ok
        finally:
            if ok:
                self.release(host_names)


_REGISTRY_LOCK = threading.Lock()
_manager = None


def get_host_lock_manager() -> HostLockManager:
    """Singleton accessor. Both scheduler.py and congestion_injector.py must
    call this instead of instantiating HostLockManager() directly -- that is
    what guarantees they coordinate through one shared registry rather than
    two independent ones."""
    global _manager
    with _REGISTRY_LOCK:
        if _manager is None:
            _manager = HostLockManager()
        return _manager
