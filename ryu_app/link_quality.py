#!/usr/bin/env python3
"""
link_quality.py -- pure-Python helpers for REAL delay/jitter/loss
measurement on live inter-switch links, extracted from
stats_and_forwarding.py so they're testable without ryu/eventlet installed
(tests/test_link_quality.py), following the same pure-logic/Ryu-glue split
forwarding_logic.py already established for path/flood computation.

WHY THIS EXISTS: stats_and_forwarding.py's _build_link_metrics() previously
read bandwidth_mbps/delay_ms/loss_percent/jitter_ms ENTIRELY from the static
topology_config.yaml link_overrides -- only `utilization` was ever measured
live (see that method's earlier docstring). This module adds real
measurement for the other three:

  - delay_ms: active round-trip probing. stats_and_forwarding.py's
    _probe_loop periodically sends a small custom-ethertype frame from one
    switch out the port facing its neighbor; the neighbor's controller-side
    flow rule (priority 5, installed in switch_features_handler) sends it
    straight to the controller, which computes elapsed time since the
    embedded send timestamp. One-way delay is estimated as RTT/2 -- a
    documented approximation (assumes a roughly symmetric channel). Also
    note this measures the switch<->controller<->switch round trip
    (OpenFlow control-channel latency at both ends + wire propagation), not
    pure wire propagation delay in isolation -- on a real deployment with a
    remote controller this control-channel component can be non-trivial;
    on Mininet with a local controller it's typically sub-millisecond.
  - jitter_ms: population stdev of the last N one-way delay samples
    (RFC 3550-style "how much does delay vary", not the IP-DV formula --
    simpler and adequate for a routing-decision feature, not a QoS SLA
    report).
  - loss_percent: derived PASSIVELY from OpenFlow port counters already
    being polled for CSV stats (no extra probe traffic) -- comparing one
    switch's tx_packets delta on the port facing a neighbor against that
    neighbor's rx_packets delta on the port facing back, over each side's
    own recent polling window.

bandwidth_mbps is intentionally NOT touched here -- link capacity is a
static property of the emulated link (netem/tc-configured in
topology/topo.py), not something that needs "measuring" the way a
time-varying quantity does; the existing static config value stays
correct.
"""
import json
import statistics

PROBE_ETH_TYPE = 0xFEED
PROBE_SRC_MAC = "00:00:00:00:fe:ed"
PROBE_DST_MAC = "ff:ff:ff:ff:ff:ff"


def encode_probe_payload(edge_key: str, sent_ts: float) -> bytes:
    """`edge_key` is a plain "u-v" string (u,v = switch dpids, u<v by
    convention -- see stats_and_forwarding.py's _send_probe)."""
    return json.dumps({"edge": edge_key, "sent_ts": sent_ts}).encode("utf-8")


def decode_probe_payload(raw: bytes):
    """Returns (edge_key, sent_ts) or (None, None) if this isn't a
    well-formed probe payload -- never raises, so a corrupt or unexpected
    frame on this ethertype is silently ignored rather than crashing
    packet_in_handler."""
    try:
        data = json.loads(raw.decode("utf-8"))
        return data["edge"], float(data["sent_ts"])
    except Exception:
        return None, None


def one_way_delay_ms(sent_ts: float, received_ts: float) -> float:
    """RTT/2 approximation -- see module docstring. Clamped at 0 so clock
    rounding can never produce a negative delay."""
    rtt_ms = max(0.0, (received_ts - sent_ts) * 1000.0)
    return rtt_ms / 2.0


def update_ema(prev_ema, new_sample: float, alpha: float) -> float:
    """First sample seeds the EMA directly (no artificial warm-up bias
    toward 0 or toward the static default)."""
    if prev_ema is None:
        return new_sample
    return alpha * new_sample + (1 - alpha) * prev_ema


def jitter_from_samples(samples) -> float:
    """Population stdev of a rolling window of one-way delay samples.
    Needs >=2 samples to be meaningful; returns 0.0 otherwise (a single
    sample has no variance to report)."""
    if len(samples) < 2:
        return 0.0
    return statistics.pstdev(samples)


def estimate_loss_percent(tx_delta, rx_delta):
    """Compares packets a link's sender actually transmitted against what
    the receiving neighbor actually received, over the same window.

    Returns None (deliberately NOT 0.0) when there isn't enough traffic to
    measure (tx_delta is None, missing, or <=0) -- reporting 0% loss for
    "no traffic observed this window" would be indistinguishable from
    "measured, genuinely zero loss", silently fabricating a number exactly
    like the static-default problem this module exists to fix. Callers
    should fall back to the static config value when this returns None,
    not treat None as 0.

    Clamped at 0 on the way out so counter-poll timing skew between the
    two switches' independent replies can't produce a spurious
    negative-loss reading.
    """
    if tx_delta is None or rx_delta is None or tx_delta <= 0:
        return None
    return max(0.0, (tx_delta - rx_delta) / tx_delta * 100.0)
