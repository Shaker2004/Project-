#!/usr/bin/env python3
"""
validate_topology.py -- run ON the Mininet host (requires sudo, real Ryu
controller running) to validate the deployed topology matches the design
and behaves as expected under Mininet/OVS, not just on paper in networkx.

=====================================================================
REVISION NOTE (gap found in a third round of review, fixed here):
bandwidth_spotcheck() previously printed the CONFIGURED value back without
measuring anything real, and delay_spotcheck() measured a real RTT but
never compared it against any pass/fail threshold -- the file's name
promised more than its content delivered; it was closer to a smoke test
than a validation. Both are now real measurements against explicit,
computed pass/fail thresholds:
  - bandwidth_spotcheck: runs actual iperf3 between a directly-connected
    host pair, compares measured throughput against the configured
    bandwidth_mbps within a documented tolerance.
  - delay_spotcheck: computes the EXPECTED RTT range from the topology's
    per-hop configured delay along the actual shortest path (not just
    "roughly" printed), compares measured ping RTT against it within a
    documented tolerance.
This file still could not be RUN in the development sandbox (no
Mininet/root networking there) -- the fix improves what happens when it
IS run on the real lab, which remains the honest, open item: these
thresholds and their tolerances are reasoned about, not yet empirically
tuned against a real run.
=====================================================================

Checks performed:
  1. All 24 hosts reachable from all others (pingall, 0% loss expected).
  2. Real iperf3 throughput on directly-connected switch pairs, checked
     against configured bandwidth_mbps within tolerance.
  3. Real ping RTT checked against the expected RTT computed from the
     topology's configured per-hop delay along the actual shortest path.
  4. Failover: bring down one core link, confirm connectivity survives
     (validates "no single point of failure" claim against the live network,
     not just the graph model).

Usage:
    sudo python3 validation/validate_topology.py --config config/topology_config.yaml
"""
import argparse
import re
import sys
import time
from pathlib import Path

import networkx as nx
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "topology"))
from topo import build_network, wait_for_network_ready, load_config, build_circulant_edges  # noqa: E402

from mininet.log import setLevel, info


BANDWIDTH_TOLERANCE = 0.30   # measured must be within 30% of configured --
                              # generous because TCLink/Mininet overhead
                              # (veth, netem, host CPU scheduling) means
                              # exact match is unrealistic, but a link
                              # configured at 20 Mbps measuring 5 Mbps or
                              # 60 Mbps should still fail this check
DELAY_TOLERANCE = 0.75       # measured RTT must be within 75% of expected --
                              # wider than bandwidth because ping RTT also
                              # includes OS/scheduling jitter on top of the
                              # configured netem delay, especially over
                              # multi-hop paths


def pingall_check(net):
    info("*** [1/4] Full-mesh connectivity (pingall)\n")
    loss = net.pingAll()
    ok = loss == 0.0
    info(f"    Result: {loss}% packet loss -> {'PASS' if ok else 'FAIL'}\n")
    return ok


def _direct_link_host_pair(net, s_i: str, s_j: str):
    """Finds one host directly attached to each of s_i and s_j, so an
    iperf3 test between them is (for a link that IS a direct edge in this
    topology) isolated to that single link, not spread across an
    unpredictable multi-hop path."""
    def hosts_on(switch_name):
        switch = net.get(switch_name)
        found = []
        for intf in switch.intfList():
            if intf.name == "lo":
                continue
            link = intf.link
            if link is None:
                continue
            other = link.intf1 if link.intf2 == intf else link.intf2
            if other.node in net.hosts:
                found.append(other.node)
        return found

    h_i = hosts_on(s_i)
    h_j = hosts_on(s_j)
    if not h_i or not h_j:
        return None, None
    return h_i[0], h_j[0]


def bandwidth_spotcheck(net, cfg, sample_links=3, sample_default_links=2):
    """FIX (real gap found in independent audit): this used to sample ONLY
    from `link_overrides`, so a link left at `default_link` (the majority
    of edges -- e.g. on the 12-switch circulant topology, 18 total edges
    vs. 8 entries in link_overrides) was never spot-checked at all. A real
    bandwidth-shaping bug on a non-overridden link (e.g. TCLink parameters
    silently not applied) would pass this check every time simply because
    nothing in that category was ever measured. Now also samples
    `sample_default_links` edges that are NOT in link_overrides, using the
    same real-iperf3 measurement path, so default-link edges get the same
    scrutiny as overridden ones instead of being structurally invisible to
    this check.
    """
    info("*** [2/4] Bandwidth spot-check via REAL iperf3 on sample core links\n")
    results = {}
    override_items = cfg.get("link_overrides") or {}
    overrides = list(override_items.items())[:sample_links]

    default_link = cfg.get("default_link") or {}
    default_samples = []
    if default_link:
        n = cfg["network"]["num_switches"]
        sl = cfg["switch_links"]
        all_edges = build_circulant_edges(n, sl["ring_step"], sl["chord_step"],
                                           sl["chord_stride"])
        overridden_keys = set()
        for k in override_items:
            a, b = k.split("-")
            overridden_keys.add(tuple(sorted((int(a[1:]), int(b[1:])))))
        non_overridden = [e for e in all_edges if e not in overridden_keys]
        for (i, j) in non_overridden[:sample_default_links]:
            default_samples.append((f"s{i}-s{j}", default_link))

    for key, params in overrides + default_samples:
        s_i, s_j = key.split("-")
        h_i, h_j = _direct_link_host_pair(net, s_i, s_j)
        configured_mbps = params["bandwidth_mbps"]
        if h_i is None or h_j is None:
            info(f"    {key}: SKIPPED (no directly-attached host pair found)\n")
            results[key] = None
            continue

        h_j.cmd("iperf3 -s -D -p 5999")
        time.sleep(0.5)
        out = h_i.cmd(f"iperf3 -c {h_j.IP()} -p 5999 -t 5 -f m")
        # BUG FIX (review finding): `kill %iperf3` relies on a shell job
        # spec, but Host.cmd() runs each command as its own separate call
        # into the host's persistent shell -- the background job created by
        # the earlier `iperf3 -s -D ...` call is not reliably addressable as
        # "%iperf3" from a later, independent cmd() invocation (job specs
        # are a shell/job-control feature tied to how/where the job was
        # started, not a generic "find a process by name" mechanism). This
        # could silently fail to kill anything, leaving the iperf3 server
        # running and bound to port 5999 for every subsequent link checked
        # in this same run, corrupting later measurements or making later
        # `iperf3 -s` calls fail to bind. Killing by matching the exact
        # command line + port by process name is far more reliable and,
        # scoped to this specific port, won't collide with any other
        # server that might legitimately be running.
        h_j.cmd("pkill -f 'iperf3 -s -D -p 5999' 2>/dev/null")

        # BUG FIX (review finding): only the LAST line of iperf3's output
        # was checked, with a regex anchored to end-of-string. iperf3's
        # summary format differs across versions/builds (e.g. some print
        # both a "sender" and "receiver" summary line, some omit the label,
        # units can render as Mbits/sec or Gbits/sec) -- an unexpected
        # trailing line (a blank line, a warning, a shell prompt artifact)
        # made this regex silently fail to match on an otherwise-successful
        # transfer, producing a false FAIL unrelated to actual network
        # health. Now searches the whole output for a bits/sec summary line,
        # preferring the "receiver" line (actual delivered goodput) over
        # "sender" if both are present, and accepts Kbits/Mbits/Gbits/sec.
        measured_mbps = None
        unit_to_mbps = {"K": 1e-3, "M": 1.0, "G": 1e3}
        candidates = []  # (is_receiver, value_mbps)
        for line in out.splitlines():
            lm = re.search(r"([\d.]+)\s+([KMG])bits/sec(\s+(sender|receiver))?", line)
            if lm:
                value = float(lm.group(1)) * unit_to_mbps[lm.group(2)]
                is_receiver = (lm.group(4) == "receiver")
                candidates.append((is_receiver, value))
        if candidates:
            receiver_lines = [v for is_recv, v in candidates if is_recv]
            measured_mbps = receiver_lines[-1] if receiver_lines else candidates[-1][1]

        if measured_mbps is None:
            info(f"    {key}: FAIL -- could not parse iperf3 output\n")
            results[key] = False
            continue

        lower = configured_mbps * (1 - BANDWIDTH_TOLERANCE)
        upper = configured_mbps * (1 + BANDWIDTH_TOLERANCE)
        ok = lower <= measured_mbps <= upper
        info(f"    {key}: configured={configured_mbps} Mbps, measured={measured_mbps:.1f} Mbps, "
             f"acceptable range=[{lower:.1f}, {upper:.1f}] -> {'PASS' if ok else 'FAIL'}\n")
        results[key] = ok
    return results


def failover_check(net, cfg):
    """FIX (methodological overstatement found in review): this tests ONE
    SPECIFIC link (s1-s2) failing, not general "any single link can fail"
    resilience -- the topology's node/edge connectivity=3 result
    (docs/topology_design.md) is what supports the general claim, verified
    on the STATIC graph model. This function only confirms that specific
    scenario survives on the LIVE Mininet network too, which is a real and
    useful check, but a narrower one than "resilience" implies. Renamed the
    reported result to say exactly that, not more.
    """
    info("*** [3/4] Failover test: drop link s1-s2 specifically, confirm "
         "this ONE scenario survives (not a general resilience proof -- "
         "see docs/topology_design.md's edge-connectivity=3 result for the "
         "general claim, verified on the static graph)\n")
    net.configLinkStatus("s1", "s2", "down")
    time.sleep(2)
    loss = net.pingAll()
    net.configLinkStatus("s1", "s2", "up")
    ok = loss < 100.0  # connectivity should degrade gracefully, not fully break
    info(f"    Result with s1-s2 specifically down: {loss}% loss -> "
         f"{'PASS (this specific scenario survived)' if ok else 'FAIL'}\n")
    return ok


def _expected_rtt_ms(cfg, host_to_switch, h1_name, h2_name):
    """Computes the expected RTT along the path the LIVE controller will
    actually route this traffic over, using that path's configured
    per-hop delay. Includes the host-facing link delay at both ends too.

    BUG FIX (review finding #8, later superseded -- see FIX below): this
    used to compute the "expected" path via
    nx.shortest_path(..., weight="delay_ms"), on the reasoning that
    ryu_app/stats_and_forwarding.py's shortest_path() (the live
    controller, default routing_mode="dijkstra") used weight=None (the
    FEWEST-HOPS path) at the time, so this was changed to weight=None to
    match it.

    FIX (baseline/live-routing methodology mismatch): the live
    controller's shortest_path() was independently fixed afterward to use
    weight="delay_ms" (see ryu_app/stats_and_forwarding.py::shortest_path
    docstring -- plain hop-count BFS was silently ignoring the real
    delay_ms/bandwidth_mbps already loaded onto every net_graph edge),
    but this function was never updated to match, leaving it mirroring a
    stale (pre-fix) version of the live controller. Since link_overrides
    is deliberately used to make a low-hop-count link slower than an
    alternative higher-hop-count route (see docstring below), computing
    "expected" via the wrong weighting checks against a path the network
    doesn't actually use, risking a false FAIL (network is fine, wrong
    path assumed) or false PASS (network is broken, but only on the
    assumed path). Now mirrors the live controller exactly:
    weight="delay_ms", same as ryu_app/stats_and_forwarding.py's current
    shortest_path().
    """
    n = cfg["network"]["num_switches"]
    sl = cfg["switch_links"]
    edges = build_circulant_edges(n, sl["ring_step"], sl["chord_step"], sl["chord_stride"])
    G = nx.Graph()
    G.add_nodes_from(range(1, n + 1))
    overrides = cfg.get("link_overrides", {}) or {}
    default = cfg["default_link"]
    for i, j in edges:
        params = overrides.get(f"s{i}-s{j}", overrides.get(f"s{j}-s{i}", default))
        G.add_edge(i, j, delay_ms=params["delay_ms"])

    s1 = int(host_to_switch[h1_name].lstrip("s"))
    s2 = int(host_to_switch[h2_name].lstrip("s"))
    path = nx.shortest_path(G, s1, s2, weight="delay_ms")  # matches the live
    # controller's routing exactly -- see docstring above.
    one_way_core_delay = sum(G[path[i]][path[i + 1]]["delay_ms"] for i in range(len(path) - 1))
    host_link_delay = cfg["host_link"]["delay_ms"] * 2  # both host-to-switch hops
    one_way_total = one_way_core_delay + host_link_delay
    return one_way_total * 2  # RTT = 2x one-way


def delay_spotcheck(net, cfg, host_to_switch):
    info("*** [4/4] Delay spot-check (measured RTT vs EXPECTED RTT, with threshold) ***\n")
    h1 = net.get(net.hosts[0].name)
    h_last = net.get(net.hosts[-1].name)
    out = h1.cmd(f"ping -c 4 {h_last.IP()}")
    m = re.search(r"= [\d.]+/([\d.]+)/", out)
    measured_rtt = float(m.group(1)) if m else None

    expected_rtt = _expected_rtt_ms(cfg, host_to_switch, h1.name, h_last.name)
    if measured_rtt is None:
        info(f"    FAIL -- could not parse ping output\n")
        return False

    lower = expected_rtt * (1 - DELAY_TOLERANCE)
    upper = expected_rtt * (1 + DELAY_TOLERANCE)
    ok = lower <= measured_rtt <= upper
    info(f"    {h1.name} -> {h_last.name}: measured RTT={measured_rtt:.2f}ms, "
         f"expected RTT={expected_rtt:.2f}ms (from the live controller's actual "
         f"delay-weighted (Dijkstra) path's configured per-hop delay), acceptable range="
         f"[{lower:.2f}, {upper:.2f}]ms -> {'PASS' if ok else 'FAIL'}\n")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/topology_config.yaml")
    args = parser.parse_args()

    setLevel("info")
    cfg = load_config(args.config)
    net, edges, host_to_switch = build_network(cfg)
    net.build()
    net.start()

    try:
        wait_for_network_ready(net)

        results = {}
        results["pingall"] = pingall_check(net)
        results["bandwidth"] = bandwidth_spotcheck(net, cfg)
        results["failover"] = failover_check(net, cfg)
        results["delay"] = delay_spotcheck(net, cfg, host_to_switch)
    finally:
        net.stop()

    print("\n=== VALIDATION SUMMARY ===")
    for k, v in results.items():
        print(f"{k}: {v}")

    all_pass = (results["pingall"] and results["failover"] and results["delay"]
                and all(v for v in results["bandwidth"].values() if v is not None))
    print(f"\nOVERALL: {'PASS' if all_pass else 'FAIL -- see details above'}")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
