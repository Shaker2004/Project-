#!/usr/bin/env python3
"""
test_generator_partial_failure_cleanup.py -- proves a real, high-severity
gap found in an independent audit is fixed: traffic/scheduler.py's
run_experiment() used to do `procs = GENERATORS[cls](...)`, taking whatever
list the generator RETURNED. If a generator started one process (e.g. a
server) and then raised an exception before its second popen() call
completed (client failed to start), the function never reached its
`return procs` statement -- the exception unwound past it -- so the
outer `procs` stayed [] and the already-started server process was never
passed to stop_all() in the `finally` block. That process would keep
running as an orphan past the end of its scheduled window.

Fix: every generator in traffic/generators.py now takes a CALLER-OWNED
`procs` list and appends to it immediately after each successful popen(),
instead of building a local list and returning it at the end. This test
proves that pattern actually survives a mid-function exception, using a
real generator (gen_bulk_tcp) and fake Host objects whose second popen()
call raises.

Run: python3 tests/test_generator_partial_failure_cleanup.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "traffic"))
import generators  # noqa: E402


class FakeProc:
    """Stand-in for a Mininet Popen handle -- just needs to be identifiable
    and support terminate()/kill() the way stop_all() calls them."""
    def __init__(self, cmd):
        self.cmd = cmd
        self.terminated = False
        self.killed = False

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True


class AlwaysSucceedsHost:
    """Stands in for the server side (dst) -- its popen() always succeeds,
    simulating the server process starting fine."""
    def __init__(self, name, ip):
        self.name = name
        self._ip = ip

    def IP(self):
        return self._ip

    def popen(self, cmd, shell=False):
        return FakeProc(cmd)


class AlwaysFailsHost:
    """Stands in for the client side (src) -- its popen() always raises,
    simulating the client process failing to start AFTER the server (dst,
    called first in gen_bulk_tcp) has already started successfully. This is
    exactly the partial-failure shape the audit flagged."""
    def __init__(self, name, ip):
        self.name = name
        self._ip = ip

    def IP(self):
        return self._ip

    def popen(self, cmd, shell=False):
        raise RuntimeError("simulated: client process failed to start")


def test_orphan_avoided_on_partial_generator_failure():
    dst = AlwaysSucceedsHost("h2", "10.0.0.2")  # server popen succeeds
    src = AlwaysFailsHost("h1", "10.0.0.1")      # client popen raises

    # gen_bulk_tcp: procs.append(dst.popen(...))  <- succeeds, appended
    #               procs.append(src.popen(...))  <- raises, never appended
    # but dst.popen already ran and returned a real FakeProc that MUST be
    # visible to the caller's procs list even though the function raised.
    outer_procs = []
    params = {"port": 6999, "parallel_streams": 1}
    raised = False
    try:
        generators.gen_bulk_tcp(src, dst, params, duration_sec=5, seed=1,
                                 workdir="/tmp", procs=outer_procs)
    except RuntimeError:
        raised = True

    assert raised, "expected the simulated client popen() failure to propagate"
    assert len(outer_procs) == 1, (
        f"the server process started by dst.popen() before the failure "
        f"must still be visible to the caller's procs list -- got "
        f"{len(outer_procs)} entries, expected 1 (this is exactly the "
        f"orphaned-process gap the audit found)")
    assert "iperf3 -s" in outer_procs[0].cmd

    # Now prove the caller's cleanup path (stop_all) actually reaches it.
    generators.stop_all(outer_procs)
    assert outer_procs[0].terminated, "stop_all() must terminate the orphaned process"
    print("  [PASS] server process started before the failure is captured "
          "in the caller's procs list and reachable by stop_all()")


def test_normal_success_path_unaffected():
    """Sanity check: the caller-owned-list refactor doesn't change behavior
    on the happy path -- both processes still end up in procs."""
    class OkHost:
        def __init__(self, ip):
            self._ip = ip

        def IP(self):
            return self._ip

        def popen(self, cmd, shell=False):
            return FakeProc(cmd)

    src, dst = OkHost("10.0.0.1"), OkHost("10.0.0.2")
    outer_procs = []
    params = {"port": 6999, "parallel_streams": 1}
    generators.gen_bulk_tcp(src, dst, params, duration_sec=5, seed=1,
                             workdir="/tmp", procs=outer_procs)
    assert len(outer_procs) == 2, f"expected 2 processes, got {len(outer_procs)}"
    print("  [PASS] happy-path behavior unchanged: both processes captured")


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    test_orphan_avoided_on_partial_generator_failure()
    test_normal_success_path_unaffected()
    print("\nAll checks PASS.")
