#!/usr/bin/env python3
"""
test_bandwidth_spotcheck_default_link_coverage.py -- proves a real, low-to-
medium-severity gap found in an independent audit is fixed:
validation/validate_topology.py's bandwidth_spotcheck() used to sample ONLY
from `link_overrides` (8 of the 18 real inter-switch edges on the 12-switch
circulant topology), so a real bandwidth-shaping bug on any of the other 10
`default_link` edges could never be caught by this check -- it simply never
measured them.

Can't import validate_topology.py directly (it imports `mininet.log` at
module scope, unavailable in this sandbox -- see docs/code_review_findings.md
for the same limitation affecting other Ryu/Mininet-dependent modules). This
test instead imports the REAL, mininet-independent edge-generation function
(topology/graph_utils.build_circulant_edges) and re-derives the exact
selection logic bandwidth_spotcheck() now uses (edges not present in
link_overrides), to prove the selection is correct against the real
topology shape -- not a full end-to-end proof that iperf3 actually runs
against those hosts, which needs a live Mininet network.

Run: python3 tests/test_bandwidth_spotcheck_default_link_coverage.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "topology"))
from graph_utils import build_circulant_edges  # noqa: E402


def select_default_link_samples(cfg, sample_default_links):
    """Exact copy of the selection logic added to bandwidth_spotcheck()."""
    default_link = cfg.get("default_link") or {}
    override_items = cfg.get("link_overrides") or {}
    if not default_link:
        return []
    n = cfg["network"]["num_switches"]
    sl = cfg["switch_links"]
    all_edges = build_circulant_edges(n, sl["ring_step"], sl["chord_step"],
                                       sl["chord_stride"])
    overridden_keys = set()
    for k in override_items:
        a, b = k.split("-")
        overridden_keys.add(tuple(sorted((int(a[1:]), int(b[1:])))))
    non_overridden = [e for e in all_edges if e not in overridden_keys]
    return [(f"s{i}-s{j}", default_link) for (i, j) in non_overridden[:sample_default_links]]


def test_default_link_edges_are_selected_and_exclude_overrides():
    cfg = {
        "network": {"num_switches": 12},
        "switch_links": {"ring_step": 1, "chord_step": 3, "chord_stride": 2},
        "default_link": {"bandwidth_mbps": 100},
        "link_overrides": {
            "s1-s2": {"bandwidth_mbps": 20},
            "s4-s5": {"bandwidth_mbps": 15},
        },
    }
    samples = select_default_link_samples(cfg, sample_default_links=2)
    assert len(samples) == 2, f"expected 2 default-link samples, got {len(samples)}"
    for key, params in samples:
        assert key not in cfg["link_overrides"], (
            f"{key} is in link_overrides -- default-link sampling must not "
            f"re-select an already-overridden edge")
        assert params is cfg["default_link"]
    print(f"  [PASS] {[k for k, _ in samples]} selected as default-link samples, "
          f"correctly excluding s1-s2/s4-s5 overrides")


def test_all_18_edges_of_real_topology_are_reachable_via_override_plus_default():
    """Confirms the real 12-switch topology's edges split cleanly into
    override-covered (8) and default-covered (10 remaining, of which this
    check samples 2 by default) -- i.e. nothing falls through a gap in the
    classification itself."""
    n, sl_cfg = 12, {"ring_step": 1, "chord_step": 3, "chord_stride": 2}
    all_edges = build_circulant_edges(n, sl_cfg["ring_step"], sl_cfg["chord_step"],
                                       sl_cfg["chord_stride"])
    override_keys = {"s1-s2", "s4-s5", "s7-s8", "s10-s11", "s1-s4", "s3-s6",
                      "s5-s8", "s7-s10"}
    overridden_tuples = set()
    for k in override_keys:
        a, b = k.split("-")
        overridden_tuples.add(tuple(sorted((int(a[1:]), int(b[1:])))))
    non_overridden = [e for e in all_edges if e not in overridden_tuples]
    assert len(all_edges) == 18, f"expected 18 total edges, got {len(all_edges)}"
    assert len(overridden_tuples) == 8
    assert len(non_overridden) == 10
    print(f"  [PASS] 18 total edges = 8 override-covered + 10 default-covered "
          f"(previously: 0 of the 10 default-covered edges were ever spot-checked)")


if __name__ == "__main__":
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    test_default_link_edges_are_selected_and_exclude_overrides()
    test_all_18_edges_of_real_topology_are_reachable_via_override_plus_default()
    print("\nAll checks PASS.")
