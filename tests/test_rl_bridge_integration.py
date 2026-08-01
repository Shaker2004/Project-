#!/usr/bin/env python3
"""
test_rl_bridge_integration.py -- validates ryu_app/rl_bridge.py's two code
paths WITHOUT needing a live Ryu/Mininet deployment (unavailable in this
sandbox): a lightweight mock of the StatsAndForwarding app (just enough
surface -- net_graph, shortest_path(), logger -- for RLBridge to use) stands
in for the real Ryu app object.

Two scenarios:
  1. agent_server is reachable -> RLBridge returns the agent's chosen path.
  2. agent_server is unreachable (wrong port) -> RLBridge falls back to
     the mock's shortest_path() (the Dijkstra baseline) within
     decision_timeout_ms, and does not raise.

This does NOT prove live-network behavior (real packet delivery, real OVS
flow installation) -- it proves the DECISION-ROUTING logic (call agent,
install what comes back, degrade gracefully on failure) is correct, which is
what's testable without the real lab. Full live validation is Phase 5+ per
docs/dqn_agent_design.md Section 4.
"""
import subprocess
import sys
import time
from pathlib import Path

import networkx as nx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ryu_app"))
from rl_bridge import RLBridge  # noqa: E402


class MockLogger:
    def info(self, *a, **kw): pass
    def warning(self, *a, **kw): print("  [mock logger WARNING]", a[0] % a[1:] if len(a) > 1 else a[0])


class MockStatsAndForwardingApp:
    """Minimal stand-in for the real Ryu app -- just what RLBridge touches."""
    def __init__(self):
        self.net_graph = nx.Graph()
        self.net_graph.add_edge(1, 4, bandwidth_mbps=50, delay_ms=12, loss_percent=0.3,
                                 jitter_ms=2, estimated_utilization=0.1)
        self.net_graph.add_edge(4, 5, bandwidth_mbps=15, delay_ms=25, loss_percent=1.5,
                                 jitter_ms=5, estimated_utilization=0.9)
        self.logger = MockLogger()

    def shortest_path(self, src, dst):
        # FIX (baseline/live-routing methodology mismatch): the real
        # StatsAndForwarding.shortest_path() weights by delay_ms, not
        # plain hop-count -- kept in sync manually.
        try:
            return nx.shortest_path(self.net_graph, src, dst, weight="delay_ms")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def _build_link_metrics(self):
        """Matches the real StatsAndForwarding._build_link_metrics()
        interface, which RLBridge now delegates to (fixed duplication bug,
        round 3 of review) -- the mock must support the same method or
        RLBridge.decide_route() can't build its request payload."""
        link_metrics = {}
        for u, v, data in self.net_graph.edges(data=True):
            link_metrics[f"{u}-{v}"] = {
                "bandwidth_mbps": data.get("bandwidth_mbps", 100.0),
                "delay_ms": data.get("delay_ms", 1.0),
                "loss_percent": data.get("loss_percent", 0.0),
                "jitter_ms": data.get("jitter_ms", 0.0),
                "utilization": max(data.get(f"util_from_{u}", 0.0),
                                    data.get(f"util_from_{v}", 0.0)),
            }
        return link_metrics


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def test_success_path():
    print("=== Test 1: agent_server reachable -> RLBridge uses its decision ===")
    root = Path(__file__).resolve().parent.parent
    rl_cfg = load_yaml(str(root / "config" / "rl_config.yaml"))

    proc = subprocess.Popen(
        [sys.executable, str(root / "rl" / "agent_server.py"),
         "--policy", "shortest_hop", "--port", "19092"],
        cwd=str(root), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)
    try:
        rl_cfg["ryu_integration"] = dict(rl_cfg["ryu_integration"])
        rl_cfg["ryu_integration"]["agent_server_port"] = 19092
        app = MockStatsAndForwardingApp()
        bridge = RLBridge(rl_cfg, app)

        path = bridge.decide_route(1, 5, "video", 0.9)
        ok = isinstance(path, list) and path[0] == 1 and path[-1] == 5
        print(f"  path returned: {path} -> {'PASS' if ok else 'FAIL'}")
        return ok
    finally:
        proc.terminate()
        proc.wait(timeout=3)


def test_fallback_path():
    print("\n=== Test 2: agent_server unreachable -> RLBridge falls back to Dijkstra ===")
    root = Path(__file__).resolve().parent.parent
    rl_cfg = load_yaml(str(root / "config" / "rl_config.yaml"))
    rl_cfg["ryu_integration"] = dict(rl_cfg["ryu_integration"])
    rl_cfg["ryu_integration"]["agent_server_port"] = 19999  # nothing listening here
    rl_cfg["ryu_integration"]["decision_timeout_ms"] = 300

    app = MockStatsAndForwardingApp()
    bridge = RLBridge(rl_cfg, app)

    t0 = time.time()
    path = bridge.decide_route(1, 5, "video", 0.9)
    elapsed_ms = (time.time() - t0) * 1000

    expected_fallback = app.shortest_path(1, 5)
    ok = path == expected_fallback
    fast_enough = elapsed_ms < 2000  # should fail fast (connection refused), not hang
    print(f"  path returned: {path} (expected Dijkstra fallback: {expected_fallback}) "
          f"-> {'PASS' if ok else 'FAIL'}")
    print(f"  failed over in {elapsed_ms:.0f}ms (no hang) -> {'PASS' if fast_enough else 'FAIL'}")
    return ok and fast_enough


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    r1 = test_success_path()
    r2 = test_fallback_path()
    all_ok = r1 and r2
    print(f"\n=== Overall: {'ALL TESTS PASSED' if all_ok else 'FAILURES DETECTED'} ===")
    sys.exit(0 if all_ok else 1)
