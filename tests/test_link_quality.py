#!/usr/bin/env python3
"""
test_link_quality.py -- proves the NEW real delay/jitter/loss measurement
(ryu_app/link_quality.py + stats_and_forwarding.py's _update_loss /
_build_link_metrics fallback logic) is correct.

Part 1 imports ryu_app/link_quality.py DIRECTLY -- unlike
test_utilization_tracking.py's manual-copy pattern, this module has zero
ryu dependency by design (see its module docstring), so no copy is needed
here; if link_quality.py's logic changes, this test exercises the real
thing automatically.

Part 2 is a manual copy of _update_loss()'s per-direction delta-tracking
algorithm and _build_link_metrics()'s live-vs-static fallback logic (same
pattern as test_utilization_tracking.py/test_static_link_config.py, since
stats_and_forwarding.py itself requires ryu, unavailable in this sandbox).

Run: python3 tests/test_link_quality.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ryu_app"))
import link_quality as lq

import networkx as nx


def check(name, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}")
    if not condition:
        raise SystemExit(1)


# --------------------------------------------------------------------- #
# Part 1: link_quality.py, imported directly
# --------------------------------------------------------------------- #

def test_probe_payload_roundtrip():
    payload = lq.encode_probe_payload("3-7", 1000.25)
    edge, ts = lq.decode_probe_payload(payload)
    check("probe payload roundtrips edge+timestamp exactly",
          edge == "3-7" and ts == 1000.25)


def test_decode_probe_payload_never_raises_on_garbage():
    edge, ts = lq.decode_probe_payload(b"\xff\xfe not json at all")
    check("decode_probe_payload returns (None, None) on garbage, doesn't raise",
          edge is None and ts is None)
    edge2, ts2 = lq.decode_probe_payload(b"")
    check("decode_probe_payload handles empty bytes", edge2 is None and ts2 is None)


def test_one_way_delay_is_half_rtt():
    # sent at t=100.000, received at t=100.010 -> 10ms RTT -> 5ms one-way
    delay = lq.one_way_delay_ms(100.000, 100.010)
    check("one_way_delay_ms halves the RTT", abs(delay - 5.0) < 1e-9)


def test_one_way_delay_clamped_at_zero():
    # received "before" sent (clock skew/rounding) must never go negative
    delay = lq.one_way_delay_ms(100.010, 100.000)
    check("one_way_delay_ms clamps negative RTT to 0", delay == 0.0)


def test_ema_seeds_on_first_sample():
    ema = lq.update_ema(None, 12.5, alpha=0.3)
    check("update_ema seeds directly on first sample (no bias toward 0)", ema == 12.5)


def test_ema_smooths_subsequent_samples():
    ema = lq.update_ema(10.0, 20.0, alpha=0.5)
    check("update_ema blends prev/new by alpha", abs(ema - 15.0) < 1e-9)


def test_jitter_needs_two_samples():
    check("jitter_from_samples returns 0.0 for a single sample",
          lq.jitter_from_samples([5.0]) == 0.0)
    check("jitter_from_samples returns 0.0 for zero samples",
          lq.jitter_from_samples([]) == 0.0)


def test_jitter_is_population_stdev():
    import statistics
    samples = [1.0, 2.0, 3.0, 4.0, 5.0]
    expected = statistics.pstdev(samples)
    check("jitter_from_samples matches statistics.pstdev",
          abs(lq.jitter_from_samples(samples) - expected) < 1e-9)


def test_loss_percent_normal_case():
    # sender transmitted 1000 packets, neighbor received 950 -> 5% loss
    loss = lq.estimate_loss_percent(tx_delta=1000, rx_delta=950)
    check("estimate_loss_percent computes correct percentage", abs(loss - 5.0) < 1e-9)


def test_loss_percent_none_when_no_traffic():
    check("estimate_loss_percent returns None for tx_delta=0 (not fabricated 0%)",
          lq.estimate_loss_percent(tx_delta=0, rx_delta=0) is None)
    check("estimate_loss_percent returns None when tx_delta missing",
          lq.estimate_loss_percent(tx_delta=None, rx_delta=10) is None)


def test_loss_percent_clamped_at_zero():
    # rx_delta > tx_delta shouldn't happen physically, but counter-poll
    # timing skew between two switches' independent replies could produce
    # it transiently -- must not report negative loss.
    loss = lq.estimate_loss_percent(tx_delta=100, rx_delta=110)
    check("estimate_loss_percent clamps skew-induced negative loss to 0.0",
          loss == 0.0)


# --------------------------------------------------------------------- #
# Part 2: manual copy of stats_and_forwarding.py's _update_loss /
# _build_link_metrics fallback logic (ryu itself unavailable in sandbox --
# same pattern as test_utilization_tracking.py).
# --------------------------------------------------------------------- #

def update_loss(net_graph, prev_packet_samples, latest_tx_delta, latest_rx_delta,
                 dpid, port_no, ts, tx_packets, rx_packets):
    """Exact copy of stats_and_forwarding.py::_update_loss's algorithm,
    parameterized to take its caches explicitly instead of via self."""
    key = (dpid, port_no)
    prev = prev_packet_samples.get(key)
    prev_packet_samples[key] = (ts, tx_packets, rx_packets)
    if prev is None:
        return
    _, prev_tx, prev_rx = prev
    tx_delta = tx_packets - prev_tx
    rx_delta = rx_packets - prev_rx
    if tx_delta < 0 or rx_delta < 0:
        return

    for neighbor in list(net_graph.neighbors(dpid)):
        data = net_graph.get_edge_data(dpid, neighbor)
        if data.get("dpid_port_map", {}).get(dpid) != port_no:
            continue
        latest_tx_delta[(dpid, neighbor)] = tx_delta
        latest_rx_delta[(dpid, neighbor)] = rx_delta
        loss_from_dpid = lq.estimate_loss_percent(
            latest_tx_delta.get((dpid, neighbor)),
            latest_rx_delta.get((neighbor, dpid)))
        if loss_from_dpid is not None:
            net_graph.add_edge(dpid, neighbor, **{f"loss_from_{dpid}": loss_from_dpid})
        break


def build_link_metrics(net_graph, link_delay_ema, link_delay_samples):
    """Exact copy of stats_and_forwarding.py::_build_link_metrics's
    live-vs-static fallback logic (bandwidth/utilization branches omitted --
    unchanged from the pre-existing, already-tested behavior; this test
    focuses on what's NEW: delay/jitter/loss)."""
    out = {}
    for u, v, data in net_graph.edges(data=True):
        edge_key = frozenset((u, v))
        loss_u = data.get(f"loss_from_{u}")
        loss_v = data.get(f"loss_from_{v}")
        live_losses = [x for x in (loss_u, loss_v) if x is not None]
        loss_percent = max(live_losses) if live_losses else data.get("loss_percent", 0.0)

        if edge_key in link_delay_samples:
            delay_ms = link_delay_ema.get(edge_key, data.get("delay_ms", 1.0))
            jitter_ms = lq.jitter_from_samples(link_delay_samples[edge_key])
        else:
            delay_ms = data.get("delay_ms", 1.0)
            jitter_ms = data.get("jitter_ms", 0.0)

        out[f"{u}-{v}"] = {"delay_ms": delay_ms, "jitter_ms": jitter_ms,
                            "loss_percent": loss_percent}
    return out


def test_build_link_metrics_falls_back_to_static_before_any_live_sample():
    g = nx.Graph()
    g.add_edge(1, 2, dpid_port_map={1: 10, 2: 20}, delay_ms=3.5, jitter_ms=0.2,
               loss_percent=1.0)
    metrics = build_link_metrics(g, link_delay_ema={}, link_delay_samples={})
    check("delay_ms falls back to static config before any probe reply",
          metrics["1-2"]["delay_ms"] == 3.5)
    check("jitter_ms falls back to static config before any probe reply",
          metrics["1-2"]["jitter_ms"] == 0.2)
    check("loss_percent falls back to static config before any port-stats sample",
          metrics["1-2"]["loss_percent"] == 1.0)


def test_build_link_metrics_uses_live_delay_once_probed():
    g = nx.Graph()
    g.add_edge(1, 2, dpid_port_map={1: 10, 2: 20}, delay_ms=3.5, jitter_ms=0.2)
    edge_key = frozenset((1, 2))
    ema = {edge_key: 0.8}
    samples = {edge_key: [0.7, 0.8, 0.9]}
    metrics = build_link_metrics(g, link_delay_ema=ema, link_delay_samples=samples)
    check("delay_ms uses the live EMA once a probe reply has been seen",
          metrics["1-2"]["delay_ms"] == 0.8)
    check("jitter_ms uses live stdev once samples exist",
          abs(metrics["1-2"]["jitter_ms"] - lq.jitter_from_samples([0.7, 0.8, 0.9])) < 1e-9)


def test_update_loss_computes_once_both_directions_available():
    g = nx.Graph()
    g.add_edge(1, 2, dpid_port_map={1: 10, 2: 20}, loss_percent=0.0)
    prev, tx_cache, rx_cache = {}, {}, {}

    # Switch 1's port 10 (facing 2): first sample seeds the cache, no delta yet.
    update_loss(g, prev, tx_cache, rx_cache, dpid=1, port_no=10, ts=0.0,
                tx_packets=0, rx_packets=0)
    # Switch 2's port 20 (facing 1): same, first sample.
    update_loss(g, prev, tx_cache, rx_cache, dpid=2, port_no=20, ts=0.0,
                tx_packets=0, rx_packets=0)
    check("no loss_from_ attribute exists before any delta is computable",
          "loss_from_1" not in g.get_edge_data(1, 2) and
          "loss_from_2" not in g.get_edge_data(1, 2))

    # Second poll, 5s later: switch 1 sent 1000 packets out toward 2.
    update_loss(g, prev, tx_cache, rx_cache, dpid=1, port_no=10, ts=5.0,
                tx_packets=1000, rx_packets=0)
    # Switch 2 only actually received 950 of them on its facing port. Because
    # the two switches' poll replies aren't perfectly synchronized (dpid=1's
    # update ran first, above), dpid=1's check above looked for
    # rx_cache[(2,1)] BEFORE dpid=2 had set it this round -- so loss_from_1
    # isn't available yet after this call either; it only sees dpid=2's
    # value from the round it actually gets cached in below.
    update_loss(g, prev, tx_cache, rx_cache, dpid=2, port_no=20, ts=5.0,
                tx_packets=0, rx_packets=950)
    check("loss_from_1 not yet available -- this poll's rx sample from switch 2 "
          "arrived after switch 1's own check already ran this round",
          "loss_from_1" not in g.get_edge_data(1, 2))

    # Third poll, another 5s later: switch 1's fresh delta is now checked
    # against switch 2's rx delta CACHED FROM THE PREVIOUS ROUND (950 from
    # ts=5.0) -- a genuine, documented one-poll-cycle lag (see _update_loss's
    # docstring), not a bug: with continuous polling every poll_interval_sec
    # this simply means the reading is current to within one cycle.
    update_loss(g, prev, tx_cache, rx_cache, dpid=1, port_no=10, ts=10.0,
                tx_packets=2000, rx_packets=0)

    data = g.get_edge_data(1, 2)
    check("loss_from_1 (1->2 direction) becomes available on the next poll "
          "after both sides have a cached delta",
          abs(data.get("loss_from_1", -1) - 5.0) < 1e-9)

    metrics = build_link_metrics(g, link_delay_ema={}, link_delay_samples={})
    check("_build_link_metrics reports the live measured loss, not the static default",
          abs(metrics["1-2"]["loss_percent"] - 5.0) < 1e-9)


def test_update_loss_skips_on_counter_wrap():
    g = nx.Graph()
    g.add_edge(1, 2, dpid_port_map={1: 10, 2: 20})
    prev, tx_cache, rx_cache = {}, {}, {}
    update_loss(g, prev, tx_cache, rx_cache, dpid=1, port_no=10, ts=0.0,
                tx_packets=5000, rx_packets=0)
    # Counter reset (e.g. switch restarted) -- new value smaller than previous.
    update_loss(g, prev, tx_cache, rx_cache, dpid=1, port_no=10, ts=5.0,
                tx_packets=100, rx_packets=0)
    check("counter wrap/reset (negative delta) does not fabricate a loss reading",
          "loss_from_1" not in g.get_edge_data(1, 2))


if __name__ == "__main__":
    test_probe_payload_roundtrip()
    test_decode_probe_payload_never_raises_on_garbage()
    test_one_way_delay_is_half_rtt()
    test_one_way_delay_clamped_at_zero()
    test_ema_seeds_on_first_sample()
    test_ema_smooths_subsequent_samples()
    test_jitter_needs_two_samples()
    test_jitter_is_population_stdev()
    test_loss_percent_normal_case()
    test_loss_percent_none_when_no_traffic()
    test_loss_percent_clamped_at_zero()
    test_build_link_metrics_falls_back_to_static_before_any_live_sample()
    test_build_link_metrics_uses_live_delay_once_probed()
    test_update_loss_computes_once_both_directions_available()
    test_update_loss_skips_on_counter_wrap()
    print("\nAll link_quality tests passed.")
