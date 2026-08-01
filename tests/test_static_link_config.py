#!/usr/bin/env python3
"""
test_static_link_config.py -- validates the logic of
StatsAndForwarding._load_static_link_config() in isolation. Can't import the
actual class (it inherits from ryu.base.app_manager.RyuApp, and ryu isn't
installed in this sandbox), so this extracts the exact same algorithm as a
free function and tests THAT -- catches key-matching/direction bugs in the
config-merging logic itself, which is the part most likely to have a real
bug (the ryu-specific glue around it can only be syntax-checked, documented
honestly as such rather than pretended to be tested).
"""
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "topology"))
from graph_utils import build_circulant_edges  # noqa: E402


def load_static_link_config(topo_cfg: dict) -> dict:
    """Exact copy of ryu_app/stats_and_forwarding.py::_load_static_link_config's
    algorithm (minus the `self`/sys.path plumbing), kept in sync manually --
    if this function's logic changes, update both places. Verified here
    against real config/topology_config.yaml."""
    if not topo_cfg:
        return {}
    default = topo_cfg.get("default_link", {})
    overrides = topo_cfg.get("link_overrides", {}) or {}
    merged = {}
    n = topo_cfg.get("network", {}).get("num_switches", 0)
    sl = topo_cfg.get("switch_links", {})
    if not (n and sl):
        return {}
    edges = build_circulant_edges(n, sl["ring_step"], sl["chord_step"], sl["chord_stride"])
    for i, j in edges:
        params = overrides.get(f"s{i}-s{j}", overrides.get(f"s{j}-s{i}", default))
        if not params:
            continue
        merged[(i, j)] = {
            "bandwidth_mbps": params.get("bandwidth_mbps", 100.0),
            "delay_ms": params.get("delay_ms", 1.0),
            "loss_percent": params.get("loss_percent", 0.0),
            "jitter_ms": params.get("jitter_ms", 0.0),
        }
    return merged


def run():
    root = Path(__file__).resolve().parent.parent
    topo_cfg = yaml.safe_load(open(root / "config" / "topology_config.yaml"))
    merged = load_static_link_config(topo_cfg)

    all_ok = True

    n_edges = len(build_circulant_edges(
        topo_cfg["network"]["num_switches"], topo_cfg["switch_links"]["ring_step"],
        topo_cfg["switch_links"]["chord_step"], topo_cfg["switch_links"]["chord_stride"]))
    complete = len(merged) == n_edges
    all_ok &= complete
    print(f"Test: every topology edge got a static config entry -> "
          f"{'PASS' if complete else 'FAIL'} ({len(merged)}/{n_edges})")

    # s1-s2 has an explicit override in topology_config.yaml (bottleneck link)
    key_1_2 = (1, 2) if (1, 2) in merged else (2, 1)
    override_correct = merged.get(key_1_2, {}).get("bandwidth_mbps") == 20
    all_ok &= override_correct
    print(f"Test: s1-s2 override (20 Mbps bottleneck) applied correctly -> "
          f"{'PASS' if override_correct else 'FAIL'} "
          f"(got {merged.get(key_1_2, {}).get('bandwidth_mbps')})")

    # s7-s8 is the fast-path override (200 Mbps)
    key_7_8 = (7, 8) if (7, 8) in merged else (8, 7)
    fast_correct = merged.get(key_7_8, {}).get("bandwidth_mbps") == 200
    all_ok &= fast_correct
    print(f"Test: s7-s8 override (200 Mbps fast path) applied correctly -> "
          f"{'PASS' if fast_correct else 'FAIL'} "
          f"(got {merged.get(key_7_8, {}).get('bandwidth_mbps')})")

    # A link with no override should fall back to default_link's 100 Mbps
    default_bw = topo_cfg["default_link"]["bandwidth_mbps"]
    non_override_keys = [k for k in merged if merged[k]["bandwidth_mbps"] == default_bw]
    has_defaults = len(non_override_keys) > 0
    all_ok &= has_defaults
    print(f"Test: non-overridden links correctly fall back to default_link -> "
          f"{'PASS' if has_defaults else 'FAIL'} ({len(non_override_keys)} links at default)")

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
