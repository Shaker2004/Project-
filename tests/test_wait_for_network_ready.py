#!/usr/bin/env python3
"""
test_wait_for_network_ready.py -- proves topology/topo.py::wait_for_network_ready()
actually waits for real switch<->controller connectivity (polling
switch.connected()) plus an LLDP settle grace period, instead of the old
fixed `time.sleep(8)` that fired on a clock regardless of whether the
switches had actually connected to Ryu.

Can't run this against a live Mininet network in this sandbox (no
Mininet/root networking here -- see docs/code_review_findings.md for the
same limitation affecting other Mininet-dependent modules). Instead this
stubs the `mininet` package in sys.modules just enough to import the REAL
topology/topo.py module and call the REAL wait_for_network_ready() function,
against fake switch objects that only implement the two things the function
actually relies on: `.name` and `.connected()`. This tests the real function,
not a re-implementation of its logic.

Covers exactly the 3 cases the fix is meant to handle:
  1. All switches connect (after a couple of polls) -> returns normally.
  2. One switch never connects -> raises RuntimeError naming it.
  3. Network is ready from the very first check -> returns immediately,
     without waiting out unnecessary polling time.

Run: python3 tests/test_wait_for_network_ready.py
"""
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _install_mininet_stubs():
    """Install minimal fake `mininet.*` modules so topology/topo.py can be
    imported without the real Mininet package (not installed in this
    sandbox). Only the names topo.py imports at module scope are provided,
    and none of them are exercised by wait_for_network_ready() itself."""
    mininet = types.ModuleType("mininet")
    mininet_net = types.ModuleType("mininet.net")
    mininet_node = types.ModuleType("mininet.node")
    mininet_link = types.ModuleType("mininet.link")
    mininet_cli = types.ModuleType("mininet.cli")
    mininet_log = types.ModuleType("mininet.log")

    mininet_net.Mininet = object
    mininet_node.RemoteController = object
    mininet_node.OVSKernelSwitch = object
    mininet_link.TCLink = object
    mininet_cli.CLI = object

    def _noop_log(*args, **kwargs):
        pass

    mininet_log.info = _noop_log
    mininet_log.setLevel = _noop_log

    sys.modules.setdefault("mininet", mininet)
    sys.modules.setdefault("mininet.net", mininet_net)
    sys.modules.setdefault("mininet.node", mininet_node)
    sys.modules.setdefault("mininet.link", mininet_link)
    sys.modules.setdefault("mininet.cli", mininet_cli)
    sys.modules.setdefault("mininet.log", mininet_log)


_install_mininet_stubs()

sys.path.insert(0, str(ROOT / "topology"))
from topo import wait_for_network_ready  # noqa: E402


class FakeSwitch:
    """Stands in for a real Mininet switch: only .name and .connected()
    are used by wait_for_network_ready()."""

    def __init__(self, name, connect_after_polls=0):
        self.name = name
        self._connect_after_polls = connect_after_polls
        self._polls = 0

    def connected(self):
        self._polls += 1
        return self._polls > self._connect_after_polls


class FakeNet:
    def __init__(self, switches):
        self.switches = switches


def run():
    all_ok = True

    print("=== Test 1: all switches eventually connect -> returns normally ===")
    switches = [FakeSwitch("s1", connect_after_polls=0),
                FakeSwitch("s2", connect_after_polls=2),
                FakeSwitch("s3", connect_after_polls=1)]
    net = FakeNet(switches)
    try:
        wait_for_network_ready(net, timeout_sec=5, poll_interval_sec=0.05,
                                lldp_grace_sec=0.1)
        print("    PASS -- returned without raising once all switches connected")
    except RuntimeError as e:
        print(f"    FAIL -- raised unexpectedly: {e}")
        all_ok = False

    print("\n=== Test 2: one switch never connects -> RuntimeError naming it ===")
    switches = [FakeSwitch("s1", connect_after_polls=0),
                FakeSwitch("s2", connect_after_polls=0),
                FakeSwitch("stuck-switch", connect_after_polls=10_000)]
    net = FakeNet(switches)
    try:
        wait_for_network_ready(net, timeout_sec=0.3, poll_interval_sec=0.05,
                                lldp_grace_sec=0)
        print("    FAIL -- expected RuntimeError, none was raised")
        all_ok = False
    except RuntimeError as e:
        msg = str(e)
        if "stuck-switch" in msg:
            print(f"    PASS -- raised RuntimeError naming the stuck switch: {msg}")
        else:
            print(f"    FAIL -- RuntimeError did not name the stuck switch: {msg}")
            all_ok = False

    print("\n=== Test 3: network already ready -> returns immediately, no wasted wait ===")
    switches = [FakeSwitch("s1", connect_after_polls=0),
                FakeSwitch("s2", connect_after_polls=0)]
    net = FakeNet(switches)
    start = time.time()
    try:
        # lldp_grace_sec=0 isolates the connection-wait behavior we're
        # actually testing here from the (separately intentional) LLDP settle
        # delay, which is exercised in Test 1.
        wait_for_network_ready(net, timeout_sec=5, poll_interval_sec=1.0,
                                lldp_grace_sec=0)
        elapsed = time.time() - start
        if elapsed < 0.2:
            print(f"    PASS -- returned in {elapsed:.3f}s with no unnecessary poll wait")
        else:
            print(f"    FAIL -- took {elapsed:.3f}s despite network being ready immediately")
            all_ok = False
    except RuntimeError as e:
        print(f"    FAIL -- raised unexpectedly: {e}")
        all_ok = False

    print(f"\n{'ALL TESTS PASSED' if all_ok else 'SOME TESTS FAILED'}")
    return all_ok


if __name__ == "__main__":
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    ok = run()
    _sys.exit(0 if ok else 1)
