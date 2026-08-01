#!/usr/bin/env python3
"""
flow_feature_accumulator.py -- incremental, streaming feature computation
the Ryu app updates on every packet_in and queries once a flow has enough
packets to classify (config: online_classification.min_packets_for_prediction
in traffic_config.yaml -- the single source of truth also used by
feature_extraction/pcap_feature_extractor.py's --first-n-packets to build a
matching training set; see that file's docstring for why).

FIX (train/serve skew): this used to hardcode Fwd_IAT/Bwd_IAT/Flow_Idle_Time
to 0.0 because it had its own separate, incomplete logic. It now tracks
per-direction timestamps (fwd_ts/bwd_ts) exactly like the offline extractor's
FlowRecord and calls the SAME feature_extraction/flow_math.py functions, so
every feature this module can produce is computed identically to how the
offline extractor computes it over an equivalent partial flow. The only
remaining difference between online and offline is which packets have
arrived so far (partial vs. complete) -- an honest, irreducible difference,
handled by training the deployed model on an equally-truncated dataset
(see pcap_feature_extractor.py --first-n-packets) rather than pretended away.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "feature_extraction"))
from flow_math import compute_shared_features  # noqa: E402


class OnlineFlow:
    def __init__(self, key, fwd_dir, first_ts):
        self.key = key
        self.fwd_dir = fwd_dir
        self.first_ts = first_ts
        self.last_ts = first_ts
        self.fwd_bytes = 0
        self.bwd_bytes = 0
        self.pkt_lengths = []
        self.fwd_ts = []
        self.bwd_ts = []
        self.all_ts = []

    def update(self, direction, length, ts=None):
        ts = ts if ts is not None else time.time()
        self.last_ts = max(self.last_ts, ts)
        self.pkt_lengths.append(length)
        self.all_ts.append(ts)
        if direction == self.fwd_dir:
            self.fwd_bytes += length
            self.fwd_ts.append(ts)
        else:
            self.bwd_bytes += length
            self.bwd_ts.append(ts)

    def n_packets(self) -> int:
        return len(self.pkt_lengths)

    def ready(self, min_packets: int) -> bool:
        return self.n_packets() >= min_packets

    def to_feature_dict(self) -> dict:
        """Identical formulas to the offline extractor (feature_extraction/
        flow_math.py:compute_shared_features), evaluated over whatever
        packets have arrived so far -- this is the honest online view, not an
        approximation with different math."""
        return compute_shared_features(
            fwd_ts=self.fwd_ts, bwd_ts=self.bwd_ts, all_ts=self.all_ts,
            fwd_bytes=self.fwd_bytes, bwd_bytes=self.bwd_bytes,
            pkt_lengths=self.pkt_lengths, first_ts=self.first_ts, last_ts=self.last_ts,
        )


class FlowTable:
    def __init__(self, min_packets_for_prediction: int = 8, flow_timeout_sec: float = 30):
        self.flows = {}
        self.min_packets = min_packets_for_prediction
        self.timeout = flow_timeout_sec

    @classmethod
    def from_config(cls, traffic_config: dict):
        oc = traffic_config.get("online_classification", {})
        return cls(min_packets_for_prediction=oc.get("min_packets_for_prediction", 8),
                    flow_timeout_sec=oc.get("flow_timeout_sec", 30))

    def observe(self, five_tuple, direction, length, ts=None):
        """DEPRECATED signature-compatibility shim -- prefer observe_packet()
        below, which does proper bidirectional matching. Kept because
        tests/test_flow_math_consistency.py exercises OnlineFlow directly,
        not this method, so no test depends on the old (buggy) behavior."""
        ts = ts if ts is not None else time.time()
        key = five_tuple
        if key not in self.flows:
            self.flows[key] = OnlineFlow(key, "fwd", ts)
        self.flows[key].update(direction, length, ts)
        return self.flows[key]

    def observe_packet(self, src_ip: str, dst_ip: str, src_port: int, dst_port: int,
                        protocol: str, length: int, ts=None):
        """FIX: the previous observe() required the CALLER to already know
        which 5-tuple key an existing flow is stored under and which
        direction this packet is, which is exactly the information a Ryu
        packet_in handler does NOT have on a packet-by-packet basis --
        every raw packet just has its own (src,dst,sport,dport,proto), and
        reverse-direction traffic has those fields swapped. Without matching
        against the MIRROR key, a bidirectional flow observed one packet at
        a time (as Ryu sees it) would be recorded as two separate flows
        instead of one -- a return ACK's (src,dst) swapped relative to the
        SYN it's replying to would silently start a brand-new OnlineFlow.

        This mirrors feature_extraction/pcap_feature_extractor.py's
        extract_flows_from_pcap() fwd_key/bwd_key matching EXACTLY (same
        formula, so online and offline flow-grouping logic can't drift
        apart the way the feature MATH once did before that fix).

        Returns (OnlineFlow, canonical_five_tuple_key) so the caller (Ryu's
        packet_in handler) can later call pop_if_ready(canonical_key).
        """
        ts = ts if ts is not None else time.time()
        fwd_key = (src_ip, dst_ip, src_port, dst_port, protocol)
        bwd_key = (dst_ip, src_ip, dst_port, src_port, protocol)

        if fwd_key in self.flows:
            self.flows[fwd_key].update("fwd", length, ts)
            return self.flows[fwd_key], fwd_key
        elif bwd_key in self.flows:
            self.flows[bwd_key].update("bwd", length, ts)
            return self.flows[bwd_key], bwd_key
        else:
            flow = OnlineFlow(fwd_key, "fwd", ts)
            flow.update("fwd", length, ts)
            self.flows[fwd_key] = flow
            return flow, fwd_key

    def ready_flows(self):
        return {k: f for k, f in self.flows.items() if f.ready(self.min_packets)}

    def pop_if_ready(self, five_tuple):
        """DEPRECATED (bug found in review, see peek_ready_features +
        mark_classified below): this removed the flow from the table
        BEFORE the caller had actually succeeded at classifying it. If the
        classifier call then failed or timed out, the flow's accumulated
        packet data was already gone -- permanently lost, never retried,
        with no error surfaced anywhere. Kept only for backward
        compatibility with anything still calling it directly; new code
        (ryu_app/stats_and_forwarding.py) uses peek_ready_features() +
        mark_classified() instead, which only removes the flow after a
        classification actually succeeds."""
        return self.peek_ready_features(five_tuple, _also_remove=True)

    def peek_ready_features(self, five_tuple, _also_remove=False):
        """Returns the feature dict if the flow is ready, WITHOUT removing
        it from the table. The caller must explicitly call
        mark_classified(five_tuple) only after a classification attempt
        actually succeeds -- if it fails, the flow simply stays in the
        table and gets re-offered on the next packet (and re-tried again
        then), rather than being silently discarded."""
        flow = self.flows.get(five_tuple)
        if flow is None or not flow.ready(self.min_packets):
            return None
        features = flow.to_feature_dict()
        if _also_remove:
            del self.flows[five_tuple]
        return features

    def mark_classified(self, five_tuple):
        """Call ONLY after a classification attempt has actually succeeded
        -- removes the flow so it isn't re-submitted for prediction on
        every subsequent packet of a long-running flow."""
        if five_tuple in self.flows:
            del self.flows[five_tuple]

    def expire_old(self):
        now = time.time()
        stale = [k for k, f in self.flows.items() if now - f.last_ts > self.timeout]
        for k in stale:
            del self.flows[k]
        return stale
