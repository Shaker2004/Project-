#!/usr/bin/env python3
"""
stats_and_forwarding.py -- Ryu controller app (OpenFlow 1.3).

=====================================================================
REVISION NOTE (post-review fixes): an earlier version of this file had
two significant bugs found during a full-codebase review and fixed here:

1. CRITICAL: packet_in_handler used plain OFPP_FLOOD for unknown
   destinations with no loop prevention, on a topology
   (config/topology_config.yaml) with 7 independent cycles (confirmed via
   networkx: 18 edges, 12 nodes, not a tree). This would cause a broadcast
   storm in real deployment. FIXED by restricting flooding to a spanning
   tree of inter-switch links plus all host-facing ports
   (ryu_app/forwarding_logic.py, tests/test_forwarding_logic.py).

2. shortest_path() existed but packet_in_handler never called it --  no
   actual multi-hop path installation happened anywhere; only a flat,
   per-switch learning-switch behavior existed, and the classifier +
   RLBridge integration described in docs/rl_design.md was built and
   tested in isolation but never wired to the packet handler that would
   actually invoke it. FIXED: new flows between hosts on different
   switches now get a real end-to-end path installed
   (`_compute_path()` dispatches to Dijkstra / ECMP / RL by
   `routing_mode` config), and flows are fed to the online classifier +
   RL bridge once enough packets have arrived.
=====================================================================

Responsibilities:
1. Host-location-aware forwarding: learns which (dpid, port) each MAC is
   attached to, computes a real end-to-end path for inter-switch flows via
   one of three pluggable routing policies (routing_mode: dijkstra | ecmp |
   rl), and installs flow rules on EVERY switch along that path -- not just
   locally. Unknown destinations flood ONLY on a spanning tree + host ports
   (loop-safe).
2. Online traffic classification: accumulates flow features per-flow
   (online_classifier/flow_feature_accumulator.py) and queries
   online_classifier/serving_api.py once enough packets have arrived,
   feeding the result into the RL routing decision (routing_mode=rl).
3. Statistics collection: unchanged from the prior version -- periodic
   port/flow/queue stats to CSV.

Run:
    ryu-manager ryu_app/stats_and_forwarding.py
    (reads config/traffic_config.yaml and config/rl_config.yaml at fixed
    default paths, overridable via SDN_TRAFFIC_CONFIG / SDN_RL_CONFIG env
    vars -- Ryu's own arg parser doesn't cleanly support custom --flags
    alongside ryu-manager's own, so env vars are used instead of argparse.)
"""
try:
    # BUG FIX (review finding): Ryu's cooperative concurrency (hub.spawn(),
    # hub.spawn_after()) relies on eventlet's greenthreads yielding at I/O
    # boundaries. That only happens if the stdlib modules blocking calls go
    # through (socket, time, threading, select, ...) have been monkey-patched
    # by eventlet -- and nothing in this project did that. Without it,
    # requests.post() calls made from a greenthread (ryu_app/rl_bridge.py's
    # decide_route(), rl/feedback_loop.py's _post_feedback()) use the raw,
    # unpatched socket module and block the ENTIRE event loop -- including
    # packet_in_handler for other flows, _monitor_loop, and
    # _flow_expiry_loop -- for up to their timeout. This must run before
    # ANY other import in the process (including stdlib socket/time/
    # threading), which is why it's the very first thing this file does:
    # this module is ryu-manager's entry point, loaded first.
    import eventlet
    eventlet.monkey_patch()
except ImportError:
    # Keeps this module importable in environments without eventlet/ryu
    # installed (e.g. tests/test_forwarding_logic.py's non-Ryu unit tests
    # that only exercise pure-Python helpers from this file).
    pass

import collections
import csv
import hashlib
import os
import sys
import time
from pathlib import Path

import networkx as nx
import yaml

from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import (MAIN_DISPATCHER, CONFIG_DISPATCHER,
                                     DEAD_DISPATCHER, set_ev_cls)
from ryu.ofproto import ofproto_v1_3
from ryu.lib import hub
from ryu.lib.packet import packet, ethernet, ether_types, ipv4, ipv6, tcp, udp
from ryu.topology import event as topo_event
from ryu.topology.api import get_switch, get_link

sys.path.insert(0, os.path.dirname(__file__))
from forwarding_logic import (compute_spanning_tree, is_edge_port,
                               tree_ports_for_switch, path_to_hop_actions)
from link_quality import (PROBE_ETH_TYPE, PROBE_SRC_MAC, PROBE_DST_MAC,
                           encode_probe_payload, decode_probe_payload,
                           one_way_delay_ms, update_ema, jitter_from_samples,
                           estimate_loss_percent)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "online_classifier"))
from flow_feature_accumulator import FlowTable

from rl_bridge import RLBridge

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


TRAFFIC_CONFIG_PATH = os.environ.get("SDN_TRAFFIC_CONFIG", "config/traffic_config.yaml")
RL_CONFIG_PATH = os.environ.get("SDN_RL_CONFIG", "config/rl_config.yaml")
STATS_ROOT_DEFAULT = "results/ryu_stats"
POLL_INTERVAL_DEFAULT = 5
CLASSIFIER_URL_DEFAULT = "http://127.0.0.1:9091/predict"


RL_CONFIG_DEFAULT = {
    "ryu_integration": {
        "agent_server_port": 9092, "decision_endpoint": "/route",
        "decision_timeout_ms": 200, "fallback_policy": "dijkstra",
        "log_decisions_path": "results/logs/rl_decisions.csv",
    }
}


def _load_yaml_safe(path, default):
    try:
        with open(path) as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        return default


class StatsAndForwarding(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
        from banner import print_banner
        print_banner(__file__)

        self.datapaths = {}                # dpid -> datapath object
        self.switch_ports = {}             # dpid -> set of real port numbers (from OFPPortDescStatsReply)
        self.net_graph = nx.Graph()        # live topology mirror, edges carry dpid_port_map
        self.spanning_tree = nx.Graph()    # recomputed on every topology change
        # FIX (audit finding #2, race on net_graph): get_switch()/get_link()
        # cooperatively yield while waiting on Ryu's topology-app reply
        # queue, so two closely-spaced topology events could previously
        # have two _refresh_topology() calls in flight at once, and
        # whichever one HAPPENED to finish last would overwrite net_graph
        # regardless of which snapshot was actually newer. This semaphore
        # serializes the whole clear+rebuild body in _refresh_topology so
        # only one refresh executes at a time; see that method for details.
        self._topo_lock = hub.Semaphore(1)
        self.host_location = {}            # mac -> (dpid, port)
        self._prev_port_sample = {}        # (dpid, port_no) -> (timestamp, tx_bytes), for utilization
        # NEW (real delay/jitter/loss measurement -- see ryu_app/link_quality.py
        # module docstring for the full rationale). delay_ms/loss_percent were
        # previously read entirely from static config; utilization was the only
        # genuinely live-measured field. These caches are keyed by
        # frozenset({u, v}) (undirected edge identity, order-independent) except
        # where noted.
        self.link_delay_ema = {}           # frozenset({u,v}) -> EMA one-way delay_ms
        self.link_delay_samples = {}       # frozenset({u,v}) -> deque of recent one-way delay_ms, for jitter
        self._prev_port_packet_sample = {} # (dpid, port_no) -> (ts, tx_packets, rx_packets), for loss
        self._latest_tx_delta = {}         # (dpid, neighbor) -> most recent tx_packets delta on that port
        self._latest_rx_delta = {}         # (dpid, neighbor) -> most recent rx_packets delta on that port
        # FIX (critical review finding #2): tracks the last path actually
        # installed for each (src_mac, dst_mac), as the list of dpids
        # passed to _install_path. Needed so a reroute or a link failure
        # can issue OFPFC_DELETE on switches that are no longer part of
        # the flow's path instead of relying solely on idle_timeout, which
        # leaves stale/dead flow rules live (and, in the link-failure
        # case, actively black-holing traffic) for up to idle_timeout.
        self.installed_paths = {}          # (src_mac, dst_mac) -> [dpid, ...]
        # BUG FIX (root cause of ZERO /route calls ever reaching agent_server
        # in routing_mode='rl', confirmed on a live Mininet run: net_graph was
        # healthy, "no path" count was 0, but agent_train.log showed nothing
        # beyond /health and /mode for 8+ minutes, and GET /mode confirmed
        # buffer_size=0, train_step_count=0, pending_decisions=0 the whole
        # time). The OLD code installed a PERMANENT flow-mod matching only
        # (eth_src, eth_dst) on the very FIRST packet of any new host pair,
        # in packet_in_handler's inter-switch branch, via _install_path().
        # Every packet after that -- same flow OR any other flow between the
        # same two hosts -- matched that rule in the dataplane and never
        # reached packet_in_handler again. But self.flow_table needs
        # min_packets_for_prediction (8 by config) packets from the SAME
        # controller-visible flow before peek_ready_features() returns
        # non-None, so hub.spawn(self._async_classify_and_reroute, ...) could
        # never fire -- rl_bridge.decide_route() was structurally
        # unreachable, independent of whether net_graph/routing itself
        # worked. This mirrors observe_packet()'s own docstring intent
        # (online_classifier/flow_feature_accumulator.py): it is explicitly
        # designed to be called across MULTIPLE packet_in events for the
        # same flow, which the old immediate-flow-mod behavior made
        # impossible.
        #
        # FIX: in routing_mode=='rl' ONLY (dijkstra/ecmp are synchronous and
        # final already -- see _compute_path()'s docstring -- and are left
        # untouched), a NEW (src_mac, dst_mac) pair no longer gets a
        # persistent flow-mod on its first packet. Every packet for that
        # pair is instead forwarded individually via PacketOut (current fast
        # Dijkstra path, no flow-mod) until EITHER (a) classification
        # finishes and _async_classify_and_reroute() calls _install_path()
        # for real (the normal, desired case), marking the pair "confirmed"
        # there, OR (b) rl_bootstrap_max_packets is hit with no
        # classification result yet (a flow too short to ever reach
        # min_packets_for_prediction, or a classifier/agent outage) -- at
        # which point packet_in_handler itself installs the fast path
        # permanently as a safety net, exactly like the old unconditional
        # behavior, so no flow is ever left unrouted forever.
        # BUG FIX (found live: buffer_size/train_step_count permanently
        # frozen after the first few minutes of every run, regardless of
        # run length -- total_train_decisions plateaus at a small number
        # tied to the count of distinct host pairs, not to traffic volume
        # or duration). This USED to be a plain set() that only ever grew:
        # once a (src_mac, dst_mac) pair got its first successful RL
        # decision (or hit the bootstrap safety net), it was excluded from
        # decide_route() for the rest of the controller process's life --
        # every later packet for that pair, on ANY five-tuple, matched the
        # permanent OpenFlow rule in the dataplane and never reached the
        # controller again. With a handful of active host pairs in the
        # topology, this caps total /route calls at a tiny number reached
        # within the first few minutes, no matter how long the run
        # continues. Now a dict of mac_pair -> confirmed_at timestamp, so
        # _flow_expiry_loop can periodically re-open pairs (see
        # rl_reconfirm_interval_sec below) and let them earn a fresh RL
        # decision on their next qualifying flow, instead of being
        # confirmed for the controller's entire lifetime.
        self.rl_confirmed_pairs = {}           # (src_mac, dst_mac) -> confirmed_at timestamp
        self._rl_bootstrap_counts = {}         # (src_mac, dst_mac) -> packets seen pre-confirmation

        traffic_cfg = _load_yaml_safe(TRAFFIC_CONFIG_PATH, {})
        rl_cfg = _load_yaml_safe(RL_CONFIG_PATH, RL_CONFIG_DEFAULT)
        topo_cfg = _load_yaml_safe(os.environ.get("SDN_TOPO_CONFIG", "config/topology_config.yaml"), {})
        self.rl_cfg = rl_cfg
        # FIX: link bandwidth/delay/loss/jitter are STATIC config known at
        # deploy time (config/topology_config.yaml), not something Ryu's
        # LLDP-based topology discovery reports -- without loading this,
        # RLBridge/_build_link_metrics would silently fall back to uniform
        # defaults (100Mbps/1ms/0%/0ms) for every link regardless of the
        # real heterogeneous config, defeating the entire point of the
        # deliberately heterogeneous link_overrides
        # (docs/topology_design.md Section 3). Keyed by "u-v" switch-number
        # string, matching topology_config.yaml's own convention.
        # ASSUMPTION (documented, not yet verified against a real lab
        # run): switch dpid == switch number (s1->dpid 1, etc), which holds
        # for Mininet's default sequential dpid assignment as long as
        # topology/topo.py's addSwitch() call order isn't changed -- flagged
        # as something to confirm on first real deployment, not something
        # this code can verify from inside the sandbox.
        self.static_link_config = self._load_static_link_config(topo_cfg)

        stats_cfg = traffic_cfg.get("ryu_stats", {})
        self.poll_interval = stats_cfg.get("poll_interval_sec", POLL_INTERVAL_DEFAULT)
        self.collect_types = stats_cfg.get("collect", ["port_stats", "flow_stats", "queue_stats"])
        # NEW: real link-quality probing settings (see link_quality.py).
        self.probe_interval_sec = stats_cfg.get("link_probe_interval_sec", 2.0)
        self.probe_ema_alpha = stats_cfg.get("link_probe_ema_alpha", 0.3)
        self.jitter_window = stats_cfg.get("link_probe_jitter_window", 10)
        self.stats_root = Path(traffic_cfg.get("experiment", {}).get("stats_root", STATS_ROOT_DEFAULT))
        self.stats_root.mkdir(parents=True, exist_ok=True)
        self._init_csv_files()

        # Routing policy: dijkstra (default, safe fallback) | ecmp | rl
        self.routing_mode = os.environ.get("SDN_ROUTING_MODE", "dijkstra")
        self.logger.info("[StatsAndForwarding] routing_mode=%s", self.routing_mode)

        # Online classification (Phase 2 wiring, actually connected now)
        oc_cfg = traffic_cfg.get("online_classification", {})
        self.flow_table = FlowTable.from_config(traffic_cfg) if oc_cfg else FlowTable()
        self.classifier_url = os.environ.get("SDN_CLASSIFIER_URL", CLASSIFIER_URL_DEFAULT)
        self.classifier_timeout_sec = 0.3
        # Safety-net budget for the rl_confirmed_pairs bootstrap (see
        # __init__'s comment on self.rl_confirmed_pairs above). Defaults to
        # min_packets_for_prediction + 8 slack packets -- enough headroom for
        # a flow that's genuinely on track to become classify-ready without
        # burdening the controller indefinitely for one that never will.
        self.rl_bootstrap_max_packets = oc_cfg.get(
            "rl_bootstrap_max_packets", self.flow_table.min_packets + 8)

        # How long a (src_mac, dst_mac) pair stays "confirmed" (excluded from
        # decide_route()) before _flow_expiry_loop re-opens it for a fresh RL
        # decision on its next new flow -- see __init__'s self.rl_confirmed_pairs
        # comment. 0 disables re-opening (old, permanent-forever behavior).
        self.rl_reconfirm_interval_sec = oc_cfg.get("rl_reconfirm_interval_sec", 60)

        # Reuse the already-tested RLBridge (tests/test_rl_bridge_integration.py)
        # instead of a second, divergent HTTP-call implementation -- see
        # _compute_path()'s docstring for why this matters.
        self.rl_bridge = RLBridge(self.rl_cfg, self)

        self.monitor_thread = hub.spawn(self._monitor_loop)
        # NEW: active delay/jitter probing (see _probe_loop docstring).
        self.probe_thread = hub.spawn(self._probe_loop)
        # BUG FIX (review finding #2): FlowTable.expire_old() existed but was
        # never called anywhere, so any flow that never reaches
        # min_packets_for_prediction (a port scan, a failed connection, a
        # stray orphan packet) stayed in self.flow_table.flows forever --
        # an unbounded memory leak on any long-running deployment. Spawn a
        # dedicated periodic loop that reaps them on flow_timeout_sec.
        self.expiry_thread = hub.spawn(self._flow_expiry_loop)
        # BUG FIX (review finding #3): peek_ready_features() deliberately
        # does NOT remove a flow (that's the point -- see _maybe_classify's
        # docstring), but that means nothing stopped packet_in_handler from
        # hub.spawn()-ing a NEW _async_classify_and_reroute for the same
        # five_tuple on every packet that arrives while an earlier spawn for
        # that same flow is still in flight (classifier HTTP call + RL
        # agent HTTP call can take up to classifier_timeout_sec, and several
        # packets can land in that window). Track in-flight keys explicitly
        # so only one classify/reroute attempt per flow is ever outstanding
        # at a time.
        self._inflight_classify = set()

    # ------------------------------------------------------------------ #
    # CSV setup (unchanged)
    # ------------------------------------------------------------------ #
    def _init_csv_files(self):
        self.csv_paths = {
            "port_stats": self.stats_root / "port_stats.csv",
            "flow_stats": self.stats_root / "flow_stats.csv",
            "queue_stats": self.stats_root / "queue_stats.csv",
        }
        headers = {
            "port_stats": ["timestamp", "dpid", "port_no", "rx_packets", "tx_packets",
                            "rx_bytes", "tx_bytes", "rx_dropped", "tx_dropped",
                            "rx_errors", "tx_errors", "duration_sec"],
            "flow_stats": ["timestamp", "dpid", "priority", "match", "packet_count",
                            "byte_count", "duration_sec"],
            "queue_stats": ["timestamp", "dpid", "port_no", "queue_id",
                             "tx_bytes", "tx_packets", "tx_errors"],
        }
        for key, path in self.csv_paths.items():
            if not path.exists():
                with open(path, "w", newline="") as f:
                    csv.writer(f).writerow(headers[key])

    def _append_csv(self, key, row):
        with open(self.csv_paths[key], "a", newline="") as f:
            csv.writer(f).writerow(row)

    # ------------------------------------------------------------------ #
    # Switch connection / topology discovery
    # ------------------------------------------------------------------ #
    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        dp = ev.msg.datapath
        ofp, parser = dp.ofproto, dp.ofproto_parser
        self.datapaths[dp.id] = dp
        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)]
        # FIX (Phase-4 review finding): _add_flow's idle_timeout defaults to
        # 60, and this call previously didn't override it -- so the
        # table-miss rule itself (priority 0, match=all, send-to-controller)
        # expired after 60s of no genuinely-new flow arriving on this
        # switch. Per OpenFlow's default behavior, a packet that matches NO
        # flow entry (because the miss rule itself was deleted) is silently
        # dropped, not sent to the controller -- so after any 60s lull in
        # new flows, the switch would stop being able to learn any new
        # host/flow at all until the controller reconnected. The table-miss
        # rule must be permanent: idle_timeout=0, hard_timeout=0 (both
        # explicit here even though 0 is OFPFlowMod's own default, so this
        # can't silently regress again if _add_flow's default ever changes).
        self._add_flow(dp, 0, match, actions, idle_timeout=0, hard_timeout=0)
        # NEW: link-quality probe packets (see link_quality.py / _probe_loop)
        # must always reach the controller regardless of any host-traffic flow
        # rule that might otherwise match first. Priority 5 sits strictly
        # between the table-miss rule (0) and every real forwarding rule this
        # app installs (10), so it never competes with or shadows real traffic
        # -- normal host traffic never carries this ethertype anyway, this is
        # just defense against priority ordering surprises.
        probe_match = parser.OFPMatch(eth_type=PROBE_ETH_TYPE)
        probe_actions = [parser.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)]
        self._add_flow(dp, 5, probe_match, probe_actions, idle_timeout=0, hard_timeout=0)
        # FIX: OpenFlow 1.3's SwitchFeatures reply, unlike 1.0's, does NOT
        # include the port list -- a separate request is required. Without
        # this, _known_ports() had no reliable way to learn about
        # host-facing ports that haven't sent traffic yet, so flooding
        # toward a genuinely new/silent host would never reach it (a real
        # learning switch must flood to every port, not just previously-seen
        # ones). Caching the real reply here fixes that at the source
        # instead of trying to approximate it.
        dp.send_msg(parser.OFPPortDescStatsRequest(dp, 0))

    @set_ev_cls(ofp_event.EventOFPPortDescStatsReply, MAIN_DISPATCHER)
    def port_desc_stats_reply_handler(self, ev):
        dp = ev.msg.datapath
        ofp = dp.ofproto
        self.switch_ports[dp.id] = {
            p.port_no for p in ev.msg.body if p.port_no <= ofp.OFPP_MAX
        }

    @set_ev_cls(ofp_event.EventOFPStateChange, [MAIN_DISPATCHER, DEAD_DISPATCHER])
    def state_change_handler(self, ev):
        """FIX (critical review finding #1): nothing previously removed a
        switch from self.datapaths when it disconnected, so a stale
        Datapath object stayed there forever. _monitor_loop/_flow_expiry_loop
        run as raw `while True` greenthreads with no try/except, so the
        first dp.send_msg() on that dead object (in _request_stats, or via
        self.datapaths.get() in _install_path) would raise and silently
        kill the greenthread -- stopping ALL stats collection for every
        switch until the controller was restarted. Dropping the entry here
        on DEAD_DISPATCHER closes that hole at the source; the try/except
        added to both loops below is a second, independent line of
        defense in case a dp dies between poll cycles."""
        dp = ev.datapath
        if ev.state == DEAD_DISPATCHER:
            if self.datapaths.pop(dp.id, None) is not None:
                self.logger.info("[StatsAndForwarding] switch %s disconnected, "
                                  "removed from datapaths", dp.id)
            self.switch_ports.pop(dp.id, None)
        elif ev.state == MAIN_DISPATCHER:
            self.datapaths[dp.id] = dp

    @set_ev_cls(topo_event.EventSwitchEnter)
    def switch_enter_handler(self, ev):
        self._refresh_topology()

    @set_ev_cls(topo_event.EventLinkAdd)
    def link_add_handler(self, ev):
        self._refresh_topology()

    @set_ev_cls(topo_event.EventLinkDelete)
    def link_delete_handler(self, ev):
        self._refresh_topology()

    def _load_static_link_config(self, topo_cfg: dict) -> dict:
        if not topo_cfg:
            return {}
        default = topo_cfg.get("default_link", {})
        overrides = topo_cfg.get("link_overrides", {}) or {}
        merged = {}
        n = topo_cfg.get("network", {}).get("num_switches", 0)
        sl = topo_cfg.get("switch_links", {})
        if not (n and sl):
            return {}
        try:
            sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "topology"))
            from graph_utils import build_circulant_edges
            edges = build_circulant_edges(n, sl["ring_step"], sl["chord_step"], sl["chord_stride"])
        except Exception:
            return {}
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

    def _refresh_topology(self):
        """FIX: now stores an explicit, unambiguous `dpid_port_map` on every
        edge (see forwarding_logic.py's module docstring for why the earlier
        'guess which endpoint owns which port' approach was fragile and
        wrong). Ryu's get_link() returns each physical link as two
        directional Link objects (A->B and B->A); both are used here to
        build the map without any ambiguity. Also merges in the static
        bandwidth/delay/loss/jitter config (self.static_link_config) so
        RLBridge's link_metrics are real, not silent defaults -- see
        __init__'s comment on the dpid==switch-number assumption this relies on.

        FIX (audit finding #2, race between concurrent refreshes):
        get_switch()/get_link() hand control back to other greenthreads
        while they wait for Ryu's topology-app reply queue. If two
        topology events land close together (e.g. two links dropping at
        once), a second call could previously start and finish its
        snapshot+rebuild while an earlier call was still suspended
        inside get_link() -- and when that earlier call resumed, it would
        clear()/rebuild net_graph from its OLDER snapshot, silently
        clobbering the newer one with no regard for which was actually
        current. self._topo_lock serializes the whole snapshot+rebuild
        below so only one refresh's clear()/rebuild is ever in flight;
        a refresh that has to wait simply takes its own get_switch()/
        get_link() snapshot once it's unblocked, so it always rebuilds
        from a snapshot taken after the previous refresh finished.

        FIX (audit finding #1, utilization wiped by unrelated events):
        net_graph.clear() previously dropped the `util_from_<dpid>`
        attributes _update_utilization() had stored on EVERY edge, even
        edges completely unrelated to whatever switch/link just
        connected or disconnected. In an 18-link topology, a single
        unrelated event (or ordinary LLDP discovery, not just a real
        failure) zeroed the utilization feature for the entire topology
        for several polling cycles. We now snapshot each edge's
        util_from_* attributes (keyed by its dpid_port_map, since that's
        what makes a rate measurement meaningfully tied to a specific
        physical link) before clearing, and restore them afterward ONLY
        for edges whose dpid_port_map came back byte-for-byte identical.
        If the port mapping changed -- e.g. a port number got reused for
        a different neighbor after a link add/delete -- the old
        utilization number describes a link that no longer exists in
        that configuration and must NOT be carried over; this mirrors
        the reasoning already applied below to _prev_port_sample.
        """
        with self._topo_lock:
            switches = get_switch(self, None)
            links = get_link(self, None)

            prev_util_by_edge = {}
            for u, v, data in self.net_graph.edges(data=True):
                util_attrs = {k: val for k, val in data.items()
                              if k.startswith("util_from_")}
                if util_attrs:
                    prev_util_by_edge[frozenset((u, v))] = (
                        data.get("dpid_port_map", {}), util_attrs)

            self.net_graph.clear()
            for sw in switches:
                self.net_graph.add_node(sw.dp.id)
            for link in links:
                u, v = link.src.dpid, link.dst.dpid
                existing = self.net_graph.get_edge_data(u, v, default={})
                port_map = dict(existing.get("dpid_port_map", {}))
                port_map[u] = link.src.port_no
                port_map[v] = link.dst.port_no

                static_params = self.static_link_config.get((u, v)) or self.static_link_config.get((v, u)) or {}
                self.net_graph.add_edge(u, v, dpid_port_map=port_map, **static_params)

            # Restore previously-measured utilization for edges whose
            # dpid_port_map is unchanged -- see docstring above.
            for u, v, data in self.net_graph.edges(data=True):
                prev = prev_util_by_edge.get(frozenset((u, v)))
                if prev is None:
                    continue
                prev_port_map, util_attrs = prev
                if prev_port_map == data.get("dpid_port_map", {}):
                    self.net_graph.add_edge(u, v, **util_attrs)

            self.spanning_tree = compute_spanning_tree(self.net_graph)
            self.logger.info("Topology refreshed: %d switches, %d links, "
                              "spanning tree: %d edges",
                              self.net_graph.number_of_nodes(),
                              self.net_graph.number_of_edges(),
                              self.spanning_tree.number_of_edges())

            # FIX (critical review finding #2): a link failure previously left
            # every affected switch's flow rule in place, still pointing
            # traffic at the now-dead port, for up to idle_timeout=60 -- real
            # traffic loss with no automatic reroute. Walk every path this app
            # has installed and check whether all of its hop-to-hop edges
            # still exist in the freshly rebuilt net_graph; if not, delete the
            # flow rule on every switch of that broken path and drop it from
            # installed_paths so the next packet for that flow takes a
            # table-miss to the controller and gets a fresh path computed
            # against the current topology, instead of continuing to match the
            # dead rule.
            #
            # Kept inside the topology lock (audit finding #2) along with the
            # _prev_port_sample.clear() below, so a second refresh can't start
            # clearing/rebuilding net_graph out from under this cleanup pass
            # while it's still walking the previous rebuild's result.
            for (src_mac, dst_mac), old_path in list(self.installed_paths.items()):
                broken = any(
                    not self.net_graph.has_edge(old_path[i], old_path[i + 1])
                    for i in range(len(old_path) - 1)
                )
                if broken:
                    for dpid in old_path:
                        dp = self.datapaths.get(dpid)
                        if dp is not None:
                            self._delete_flow(dp, src_mac, dst_mac)
                    del self.installed_paths[(src_mac, dst_mac)]
                    self.logger.info("[StatsAndForwarding] cleared flow rules for "
                                      "%s->%s: path %s broken by topology change",
                                      src_mac, dst_mac, old_path)

            # BUG FIX (review finding): _prev_port_sample caches the last
            # (timestamp, tx_bytes) sample per (dpid, port_no) so
            # _update_utilization() can derive a rate between two polls. That
            # cache used to survive topology changes untouched. After a
            # failover/link event, a switch port number can end up carrying a
            # DIFFERENT physical link than it did before (port numbers are
            # reused across link add/delete, and after a link goes down and a
            # new one comes up the same port_no may now sit on an edge to a
            # different neighbor with different bandwidth/characteristics).
            # Diffing a fresh tx_bytes counter against a stale sample from the
            # old link produces a rate/utilization number for a link that
            # topologically no longer exists in that configuration -- garbage
            # in, garbage into RL state / safety-guard decisions. Clearing the
            # cache on every topology refresh means the first poll after any
            # link event costs one "no rate yet" sample (already handled
            # safely below) instead of one wrong one.
            self._prev_port_sample.clear()
            # NEW: same reasoning as _prev_port_sample.clear() just above --
            # a port number can end up facing a different neighbor after a
            # topology change, so a stale delay/jitter/loss sample tied to
            # the OLD dpid_port_map must not silently carry over onto
            # whatever now sits on that edge. Unlike utilization (which is
            # preserved when dpid_port_map is unchanged, see above), this
            # simply clears unconditionally on every refresh -- probe
            # interval is short (default 2s) so re-measuring costs one
            # cycle, not worth the extra bookkeeping utilization's
            # preservation path needed.
            self._prev_port_packet_sample.clear()
            self._latest_tx_delta.clear()
            self._latest_rx_delta.clear()
            self.link_delay_ema.clear()
            self.link_delay_samples.clear()

    # ------------------------------------------------------------------ #
    # Flow installation primitives
    # ------------------------------------------------------------------ #
    def _add_flow(self, dp, priority, match, actions, buffer_id=None, idle_timeout=60,
                  hard_timeout=0):
        ofp, parser = dp.ofproto, dp.ofproto_parser
        inst = [parser.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)]
        if buffer_id is not None:
            mod = parser.OFPFlowMod(datapath=dp, buffer_id=buffer_id, priority=priority,
                                     match=match, instructions=inst, idle_timeout=idle_timeout,
                                     hard_timeout=hard_timeout)
        else:
            mod = parser.OFPFlowMod(datapath=dp, priority=priority, match=match,
                                     instructions=inst, idle_timeout=idle_timeout,
                                     hard_timeout=hard_timeout)
        dp.send_msg(mod)

    def _delete_flow(self, dp, src_mac: str, dst_mac: str):
        """FIX (critical review finding #2): OFPFC_DELETE for the
        eth_src/eth_dst match this app installs, on a single switch.
        Non-strict delete removes every matching flow regardless of
        priority, so this doesn't need to know the original priority.
        Used to clear stale/dead-end flow rules left behind on switches
        that were on an old path but aren't on the new one (reroute) or
        whose next hop no longer exists (link failure) -- previously the
        only cleanup mechanism was idle_timeout=60, which both permits a
        real black hole for up to 60s after a link failure and leaves
        orphaned rules on switches dropped from a path after an RL
        reroute."""
        parser, ofp = dp.ofproto_parser, dp.ofproto
        match = parser.OFPMatch(eth_src=src_mac, eth_dst=dst_mac)
        mod = parser.OFPFlowMod(datapath=dp, command=ofp.OFPFC_DELETE,
                                 out_port=ofp.OFPP_ANY, out_group=ofp.OFPG_ANY,
                                 match=match)
        try:
            dp.send_msg(mod)
        except Exception:
            self.logger.exception("[StatsAndForwarding] failed to delete stale "
                                   "flow on dpid=%s for %s->%s", dp.id, src_mac, dst_mac)

    def _install_path(self, path: list, src_mac: str, dst_mac: str, final_out_port: int,
                       buffer_id=None):
        """FIX: this is the piece that was completely missing before --
        installs a flow rule on EVERY switch along `path` (not just the
        ingress switch), using forwarding_logic.path_to_hop_actions() for
        every intermediate hop and `final_out_port` (toward the destination
        HOST, from host_location) for the last switch. Returns the computed
        `hops` list so the caller (packet_in_handler) can reuse the first
        hop's out_port for the immediate PacketOut instead of recomputing
        it a second time.

        BUG FIX (review finding #11, latent risk not a live bug today):
        previously no flow-mod installed here ever carried a buffer_id, in
        contrast to the same-switch branch in packet_in_handler, which
        explicitly forwards msg.buffer_id when the switch buffered the
        triggering packet. This isn't live today because
        switch_features_handler's table-miss rule sets OFPCML_NO_BUFFER,
        which guarantees msg.buffer_id is always OFP_NO_BUFFER -- but if
        that upstream setting ever changed (e.g. for a performance tweak),
        the ingress switch of a multi-hop path would silently drop its
        first buffered packet instead of replaying it, while the
        same-switch branch would keep working correctly. Accept an
        optional buffer_id and forward it explicitly to the ingress
        switch's flow-mod (the one at path[0], which is the switch that
        actually received the PacketIn) so both branches behave the same
        regardless of that setting.

        FIX (critical review finding #2): also diffs `path` against the
        previously installed path for this (src_mac, dst_mac), if any, and
        issues OFPFC_DELETE on any switch that was on the old path but is
        not on the new one. Without this, a reroute (RL upgrading to a
        better path, or a fresh Dijkstra path after topology change) left
        the old switches' flow rules in place until idle_timeout=60
        expired, silently duplicating/misrouting traffic in the meantime.
        """
        old_path = self.installed_paths.get((src_mac, dst_mac))
        if old_path and old_path != path:
            stale_dpids = set(old_path) - set(path)
            for dpid in stale_dpids:
                dp = self.datapaths.get(dpid)
                if dp is not None:
                    self._delete_flow(dp, src_mac, dst_mac)

        hops = path_to_hop_actions(self.net_graph, path)
        for dpid, out_port in hops:
            dp = self.datapaths.get(dpid)
            if dp is None:
                continue
            parser, ofp = dp.ofproto_parser, dp.ofproto
            match = parser.OFPMatch(eth_src=src_mac, eth_dst=dst_mac)
            actions = [parser.OFPActionOutput(out_port)]
            hop_buffer_id = (buffer_id if (buffer_id is not None and dpid == path[0]
                                            and buffer_id != ofp.OFP_NO_BUFFER) else None)
            self._add_flow(dp, 10, match, actions, buffer_id=hop_buffer_id)

        last_dpid = path[-1]
        dp = self.datapaths.get(last_dpid)
        if dp is not None:
            parser, ofp = dp.ofproto_parser, dp.ofproto
            match = parser.OFPMatch(eth_src=src_mac, eth_dst=dst_mac)
            actions = [parser.OFPActionOutput(final_out_port)]
            last_buffer_id = (buffer_id if (buffer_id is not None and last_dpid == path[0]
                                             and buffer_id != ofp.OFP_NO_BUFFER) else None)
            self._add_flow(dp, 10, match, actions, buffer_id=last_buffer_id)

        self.installed_paths[(src_mac, dst_mac)] = list(path)
        return hops

    def _flood_restricted(self, dp, in_port: int, msg):
        """FIX: replaces plain OFPP_FLOOD. Only floods out (a) host-facing
        (non-inter-switch) ports and (b) inter-switch ports that are part
        of the spanning tree -- both exclude `in_port` itself. This is
        loop-free by construction (tests/test_forwarding_logic.py Test 2
        proves the restricted graph is a forest on the real topology)."""
        dpid = dp.id
        ofp, parser = dp.ofproto, dp.ofproto_parser
        tree_ports = tree_ports_for_switch(self.spanning_tree, self.net_graph, dpid)

        out_ports = set()
        for port_no in self._known_ports(dp):
            if port_no == in_port:
                continue
            if is_edge_port(self.net_graph, dpid, port_no) or port_no in tree_ports:
                out_ports.add(port_no)

        if not out_ports:
            return
        actions = [parser.OFPActionOutput(p) for p in out_ports]
        data = msg.data if msg.buffer_id == ofp.OFP_NO_BUFFER else None
        out = parser.OFPPacketOut(datapath=dp, buffer_id=msg.buffer_id, in_port=in_port,
                                   actions=actions, data=data)
        dp.send_msg(out)

    def _known_ports(self, dp):
        """Real port list from OFPPortDescStatsReply (requested at switch
        connect, see switch_features_handler), cached in self.switch_ports.
        FIX: previously this only ever approximated ports from discovered
        inter-switch links + already-learned host locations -- meaning a
        host that hadn't sent a packet yet would never be reachable by
        flooding, breaking the basic learning-switch guarantee that flood
        reaches every port. Falls back to the old approximation ONLY in the
        brief window between switch connect and the port-desc reply
        arriving (should be milliseconds in practice), not as a permanent
        substitute."""
        dpid = dp.id
        if dpid in self.switch_ports:
            return self.switch_ports[dpid]

        # Narrow fallback window before OFPPortDescStatsReply arrives.
        ports = set()
        for neighbor in self.net_graph.neighbors(dpid):
            data = self.net_graph.get_edge_data(dpid, neighbor)
            if dpid in data.get("dpid_port_map", {}):
                ports.add(data["dpid_port_map"][dpid])
        for mac, (loc_dpid, loc_port) in self.host_location.items():
            if loc_dpid == dpid:
                ports.add(loc_port)
        return ports

    # ------------------------------------------------------------------ #
    # Routing policy dispatch (dijkstra | ecmp | rl)
    # ------------------------------------------------------------------ #
    def shortest_path(self, src_dpid, dst_dpid):
        """FIX (minor review finding): previously called with weight=None,
        which makes networkx do a plain hop-count BFS and silently ignore
        the delay_ms/bandwidth_mbps already loaded onto every net_graph
        edge (see _refresh_topology / _load_static_link_config) -- so a
        3-hop path over fast links could lose to a 2-hop path over a
        badly-configured slow one, despite this function's callers naming
        the mode "dijkstra". Now weights each edge by delay_ms (networkx
        defaults a missing attribute to 1, matching _build_link_metrics'
        own 1.0ms default), since delay is additive across hops and this
        is now a real weighted shortest path minimizing total path delay.

        bandwidth_mbps is deliberately NOT folded into this weight:
        bandwidth is a per-link bottleneck/capacity value, not an additive
        cost, so summing it across hops the way Dijkstra requires would
        produce a physically meaningless number. Incorporating it
        correctly needs a different algorithm (widest-path / maximin
        bottleneck, or a combined cost function), which is a separate
        design decision, not part of this fix.
        """
        try:
            return nx.shortest_path(self.net_graph, src_dpid, dst_dpid, weight="delay_ms")
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def _ecmp_path(self, src_dpid, dst_dpid, flow_hash_key):
        """FIX (real bug found in review): previously used Python's builtin
        hash(), which is randomized per-process for str/tuple-of-str inputs
        by default (PYTHONHASHSEED) -- meaning the exact same flow could be
        assigned to a DIFFERENT equal-cost path after every controller
        restart, breaking reproducibility even though nothing about the
        flow or topology changed. hashlib.md5 is deterministic across
        processes and Python versions, which is what consistent-hashing
        ECMP actually requires."""
        try:
            paths = list(nx.all_shortest_paths(self.net_graph, src_dpid, dst_dpid))
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None
        if not paths:
            return None
        digest = hashlib.md5(str(flow_hash_key).encode()).hexdigest()
        idx = int(digest, 16) % len(paths)
        return paths[idx]

    def _build_link_metrics(self):
        """FIX (docstring was stale -- utilization tracking IS now
        implemented, see _update_utilization()). Reads BOTH directions'
        utilization (`util_from_<u>` and `util_from_<v>`, stored distinctly
        by _update_utilization to avoid one direction silently overwriting
        the other for asymmetric bidirectional traffic) and reports the
        MAX of the two as a single conservative value -- deliberate choice:
        state_builder.py's state contract expects one utilization number
        per link, and for a routing decision, the more-congested direction
        is the one that matters (a link that's saturated outbound but idle
        inbound is still a link you shouldn't route more traffic onto).
        This is a genuine simplification, not a full bidirectional state
        representation -- flagged honestly rather than presented as
        complete per-direction telemetry.

        UPDATE (closes a gap flagged in this docstring's earlier revision):
        delay_ms/jitter_ms/loss_percent are now read from LIVE measurements
        (see link_quality.py, _probe_loop, _update_loss) when available,
        falling back to the static topology_config.yaml value only until the
        first live sample exists for that edge (e.g. right after a topology
        refresh clears the caches, or before the first probe/poll cycle
        completes). bandwidth_mbps is deliberately NOT changed here -- it
        remains the static config value; see link_quality.py's module
        docstring for why link capacity isn't something to "measure" the
        same way a time-varying quantity is. loss follows the SAME
        per-direction-then-max convention as utilization above, for the
        same reason (the more-lossy direction is the one a routing decision
        should care about) -- see _update_loss()'s docstring.

        NOTE: shortest_path()'s own Dijkstra weighting deliberately still
        reads net_graph's static `delay_ms` attribute directly, unchanged --
        this method only affects the RL-facing link_metrics payload
        (RLBridge / rl/state_builder.py), not the Dijkstra baseline's
        routing behavior, keeping this change scoped to realistic reward
        signals for online RL rather than silently altering Dijkstra too.
        """
        link_metrics = {}
        for u, v, data in self.net_graph.edges(data=True):
            util_u = data.get(f"util_from_{u}", 0.0)
            util_v = data.get(f"util_from_{v}", 0.0)
            edge_key = frozenset((u, v))

            loss_u = data.get(f"loss_from_{u}")
            loss_v = data.get(f"loss_from_{v}")
            live_losses = [x for x in (loss_u, loss_v) if x is not None]
            loss_percent = max(live_losses) if live_losses else data.get("loss_percent", 0.0)

            if edge_key in self.link_delay_samples:
                delay_ms = self.link_delay_ema.get(edge_key, data.get("delay_ms", 1.0))
                jitter_ms = jitter_from_samples(self.link_delay_samples[edge_key])
            else:
                delay_ms = data.get("delay_ms", 1.0)
                jitter_ms = data.get("jitter_ms", 0.0)

            link_metrics[f"{u}-{v}"] = {
                "bandwidth_mbps": data.get("bandwidth_mbps", 100.0),
                "delay_ms": delay_ms,
                "loss_percent": loss_percent,
                "jitter_ms": jitter_ms,
                "utilization": max(util_u, util_v),
            }
        return link_metrics

    def _compute_path(self, src_dpid, dst_dpid, traffic_class=None, confidence=None,
                       flow_hash_key=None):
        """FIX (bottleneck removed, real gap found in review): previously,
        when routing_mode=='rl', this synchronously called
        RLBridge.decide_route() -- a blocking HTTP round-trip -- directly
        inside packet_in_handler's hot path. Under concurrent flow arrivals
        this serialized every new inter-switch flow's installation behind
        however long the RL agent_server took to respond (bounded by
        decision_timeout_ms, but still a real per-flow stall of Ryu's event
        processing -- exactly the architectural bottleneck flagged in
        review, not just a style issue).

        Now, for ALL routing modes, this returns a FAST, purely-local
        decision with no HTTP call: dijkstra/ecmp compute their real
        answer directly (both are cheap graph computations); rl mode
        returns the same fast Dijkstra path as an INTERIM default for
        immediate installation. The actual RL-optimized path is computed
        asynchronously by _async_classify_and_reroute() (spawned via
        hub.spawn(), off the hot path) and installed as an UPGRADE for that
        flow's subsequent packets once the classifier+agent have responded
        -- the packet that triggered the flow is never held up waiting for
        it, only its successors potentially get re-routed onto a better
        path a few packets later.
        """
        if self.routing_mode == "ecmp":
            return self._ecmp_path(src_dpid, dst_dpid, flow_hash_key or (src_dpid, dst_dpid))
        return self.shortest_path(src_dpid, dst_dpid)  # dijkstra AND rl-mode's fast interim default

    def _async_classify_and_reroute(self, five_tuple, src_dpid, dst_mac, src_mac):
        """Runs OFF the synchronous packet_in path (spawned via
        hub.spawn()) -- does the classifier HTTP call and, only if
        routing_mode=='rl', the RL agent HTTP call, then installs an
        upgraded path for this flow's SUBSEQUENT packets. Never blocks
        packet_in_handler; any exception here is caught and logged rather
        than propagating (a background greenlet raising would otherwise be
        silently swallowed by Ryu's hub anyway, but logging it explicitly
        makes failures visible instead of just vanishing).
        """
        try:
            traffic_class, confidence = self._maybe_classify(five_tuple)
            if self.routing_mode != "rl":
                return  # dijkstra/ecmp already made their (synchronous, final)
                         # decision in packet_in_handler; classification here
                         # was only for logging/dataset purposes in that case.
            if dst_mac not in self.host_location:
                return
            dst_dpid, dst_port = self.host_location[dst_mac]
            if dst_dpid == src_dpid:
                return  # same-switch flow, nothing multi-hop to optimize
            path = self.rl_bridge.decide_route(src_dpid, dst_dpid,
                                                traffic_class or "unknown", confidence or 0.0)
            if path:
                self._install_path(path, src_mac, dst_mac, dst_port)
                # BUG FIX (see __init__'s self.rl_confirmed_pairs comment):
                # only now -- once a REAL classification+RL decision has
                # actually produced a permanent flow-mod -- do future
                # packets for this pair skip straight to the fast/confirmed
                # branch in packet_in_handler. Before this point, packets
                # were deliberately kept on the PacketOut-only path so they
                # could keep accumulating into self.flow_table.
                self.rl_confirmed_pairs[(src_mac, dst_mac)] = time.time()
                self.logger.info("[async-reroute] upgraded %s->%s to RL path %s "
                                  "for flow %s", src_dpid, dst_dpid, path, five_tuple)
        except Exception as e:
            self.logger.warning("[async-reroute] failed for flow %s: %s", five_tuple, e)
        finally:
            # BUG FIX (review finding #3): always release the in-flight
            # marker, success or failure, so a later packet for this same
            # flow (e.g. if it wasn't mark_classified()'d because the
            # classifier call failed) is free to trigger a fresh attempt
            # instead of being permanently locked out.
            self._inflight_classify.discard(five_tuple)

    # ------------------------------------------------------------------ #
    # Online classification hook
    # ------------------------------------------------------------------ #
    def _maybe_classify(self, five_tuple):
        """Called after every IP packet is fed into self.flow_table. If the
        flow has reached min_packets, queries the classifier and returns
        (label, confidence); otherwise returns (None, None) -- the caller
        should proceed with routing_mode's default behavior (e.g. Dijkstra)
        until classification is available, rather than blocking new flows
        on it.

        RESOLVED CAVEAT (previously "HONEST CAVEAT" here, describing an
        architectural bottleneck flagged in review): this method's
        `requests.post()` call is still synchronous/blocking WITHIN ITSELF
        -- that hasn't changed. What changed is WHO calls it:
        packet_in_handler no longer calls this directly; it's only invoked
        from `_async_classify_and_reroute()`, which is dispatched via
        `hub.spawn()` off the hot packet-in path entirely. So this method
        blocking for up to `classifier_timeout_sec` no longer stalls Ryu's
        event processing for OTHER packets/flows the way it did before --
        it only delays how quickly THIS flow's re-route (if routing_mode
        is 'rl') gets upgraded from the fast interim Dijkstra path,
        which was already fine to be a little late. This is the
        `hub.spawn()`-based async dispatch the previous version of this
        docstring said would be needed to fix the bottleneck properly --
        now implemented, see `packet_in_handler` and
        `_async_classify_and_reroute`.

        FIX (real bug found in review): this used to call
        `self.flow_table.pop_if_ready()`, which deleted the flow from the
        table BEFORE attempting the classifier HTTP call. If that call
        failed or timed out, the flow's accumulated data was already gone
        -- permanently lost, never re-classified, no error surfaced. Now
        uses peek_ready_features() (doesn't remove anything) and only calls
        mark_classified() to actually remove the flow after the HTTP call
        succeeds. On failure, the flow stays in the table and gets
        re-offered (and retried) on the next packet of that same flow.
        """
        features = self.flow_table.peek_ready_features(five_tuple)
        if features is None:
            return None, None
        if not REQUESTS_AVAILABLE:
            return None, None
        try:
            resp = requests.post(self.classifier_url, json=features,
                                  timeout=self.classifier_timeout_sec)
            resp.raise_for_status()
            data = resp.json()
            self.flow_table.mark_classified(five_tuple)
            return data.get("label"), data.get("confidence")
        except Exception as e:
            self.logger.warning("[classifier] call failed (%s), flow kept in table "
                                 "for retry on next packet", e)
            return None, None

    # ------------------------------------------------------------------ #
    # Packet-in: host learning, flow classification feed, path installation
    # ------------------------------------------------------------------ #
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in_handler(self, ev):
        msg = ev.msg
        dp = msg.datapath
        ofp, parser = dp.ofproto, dp.ofproto_parser
        dpid = dp.id
        in_port = msg.match["in_port"]

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)
        if eth is None or eth.ethertype == ether_types.ETH_TYPE_LLDP:
            return  # malformed frame, or LLDP handled by ryu.topology

        # NEW: link-quality probe packets (see link_quality.py / _probe_loop)
        # arrive here via switch_features_handler's priority-5 flow rule.
        # Handled and returned early -- these carry a synthetic src/dst MAC
        # (PROBE_SRC_MAC/PROBE_DST_MAC), not a real host, so they must never
        # fall through into host-location learning or path installation below.
        if eth.ethertype == PROBE_ETH_TYPE:
            self._handle_probe_reply(msg.data)
            return

        src, dst = eth.src, eth.dst

        # Host location learning: only trust this as a host location if the
        # ingress port ISN'T a known inter-switch port (FIX: previously any
        # port was learned as a MAC's location, which is wrong for packets
        # arriving from a neighboring switch mid-path).
        if is_edge_port(self.net_graph, dpid, in_port):
            self.host_location[src] = (dpid, in_port)

        # Feed the online classifier's flow table if this is an IP packet.
        # FIX (real bottleneck found in review): this used to call
        # self._maybe_classify() SYNCHRONOUSLY here -- a blocking
        # requests.post() to the classifier's serving_api directly inside
        # packet_in_handler's hot path. Under concurrent flow arrivals,
        # every new-flow classification serialized behind however long that
        # HTTP round-trip took (bounded by classifier_timeout_sec=0.3s, but
        # still a real per-flow stall of Ryu's event processing). Now
        # dispatched via hub.spawn() the moment a flow becomes ready --
        # runs in a background greenlet, never blocks this method. The
        # CURRENT packet is still forwarded immediately below using the
        # fast local routing decision (see _compute_path()'s docstring for
        # how routing_mode='rl' avoids blocking here too).
        five_tuple = self._extract_five_tuple(pkt)
        if five_tuple is not None:
            _, canonical_key = self.flow_table.observe_packet(*five_tuple, length=len(msg.data))
            # BUG FIX (review finding #3): only spawn a classify/reroute
            # greenlet for this flow if one isn't already outstanding --
            # peek_ready_features() doesn't remove the flow, so every packet
            # arriving before the in-flight call finishes used to spawn a
            # duplicate (repeated HTTP calls to the classifier, and in
            # routing_mode='rl' repeated rl_bridge.decide_route()/
            # _install_path() for the same flow).
            if (canonical_key not in self._inflight_classify
                    and self.flow_table.peek_ready_features(canonical_key) is not None):
                self._inflight_classify.add(canonical_key)
                hub.spawn(self._async_classify_and_reroute, canonical_key, dpid, dst, src)

        # Destination known -> install a real path (or same-switch local rule)
        if dst in self.host_location:
            dst_dpid, dst_port = self.host_location[dst]
            if dst_dpid == dpid:
                out_port = dst_port
                match = parser.OFPMatch(in_port=in_port, eth_src=src, eth_dst=dst)
                self._add_flow(dp, 10, match, [parser.OFPActionOutput(out_port)],
                                buffer_id=msg.buffer_id if msg.buffer_id != ofp.OFP_NO_BUFFER else None)
                if msg.buffer_id != ofp.OFP_NO_BUFFER:
                    return
            else:
                path = self._compute_path(dpid, dst_dpid, flow_hash_key=five_tuple)
                if not path:
                    self.logger.warning("[routing] no path %s->%s, flooding instead",
                                         dpid, dst_dpid)
                    self._flood_restricted(dp, in_port, msg)
                    return

                mac_pair = (src, dst)
                # BUG FIX (see __init__'s self.rl_confirmed_pairs comment):
                # in routing_mode=='rl', don't install a permanent flow-mod
                # for a host pair we haven't classified/RL-routed yet --
                # doing so on the very first packet was silently starving
                # self.flow_table of every packet after it, so it could
                # never reach min_packets_for_prediction and the RL bridge
                # was never called. dijkstra/ecmp are unaffected (their
                # decision is already final/synchronous -- see
                # _compute_path()'s docstring), so they keep installing
                # immediately exactly as before this fix.
                if self.routing_mode == "rl" and mac_pair not in self.rl_confirmed_pairs:
                    pkt_count = self._rl_bootstrap_counts.get(mac_pair, 0) + 1
                    self._rl_bootstrap_counts[mac_pair] = pkt_count
                    if pkt_count >= self.rl_bootstrap_max_packets:
                        # Safety net: classification never became ready
                        # (flow too short, or classifier/agent unreachable)
                        # -- stop burdening the controller with this pair's
                        # traffic and fall back to the old unconditional
                        # behavior, installing the current fast path
                        # permanently. If a late classification result
                        # still arrives afterward, _async_classify_and_reroute
                        # -> _install_path() correctly upgrades this via its
                        # existing old_path diff/OFPFC_DELETE logic.
                        self.rl_confirmed_pairs[mac_pair] = time.time()
                        self.logger.info(
                            "[bootstrap-safety-net] %s->%s confirmed via fallback path "
                            "%s after %d packets with no classification (previously "
                            "silent)", src, dst, path, pkt_count)
                        hops = self._install_path(path, src, dst, dst_port,
                                                   buffer_id=msg.buffer_id)
                        out_port = hops[0][1] if hops else dst_port
                    else:
                        # No flow-mod yet -- forward just this packet so
                        # traffic keeps flowing, but leave the table-miss
                        # rule in place so the NEXT packet for this pair
                        # comes back here too and keeps accumulating into
                        # self.flow_table until it's classify-ready.
                        hops = path_to_hop_actions(self.net_graph, path)
                        out_port = hops[0][1] if hops else dst_port
                    if msg.buffer_id != ofp.OFP_NO_BUFFER:
                        actions = [parser.OFPActionOutput(out_port)]
                        out = parser.OFPPacketOut(datapath=dp, buffer_id=msg.buffer_id,
                                                   in_port=in_port, actions=actions, data=None)
                        dp.send_msg(out)
                        return
                else:
                    hops = self._install_path(path, src, dst, dst_port, buffer_id=msg.buffer_id)
                    # Reuse the first hop's out_port _install_path already computed
                    # for THIS switch, rather than recomputing it separately --
                    # avoids the two computations silently drifting apart on a
                    # future edit to either code path.
                    out_port = hops[0][1] if hops else dst_port
                    if msg.buffer_id != ofp.OFP_NO_BUFFER:
                        return
        else:
            self._flood_restricted(dp, in_port, msg)
            return

        actions = [parser.OFPActionOutput(out_port)]
        data = msg.data if msg.buffer_id == ofp.OFP_NO_BUFFER else None
        out = parser.OFPPacketOut(datapath=dp, buffer_id=msg.buffer_id, in_port=in_port,
                                   actions=actions, data=data)
        dp.send_msg(out)

    def _extract_five_tuple(self, pkt):
        ip = pkt.get_protocol(ipv4.ipv4) or pkt.get_protocol(ipv6.ipv6)
        if ip is None:
            return None
        src_ip = ip.src if hasattr(ip, "src") else ip.src_ip
        dst_ip = ip.dst if hasattr(ip, "dst") else ip.dst_ip
        t = pkt.get_protocol(tcp.tcp)
        u = pkt.get_protocol(udp.udp)
        if t is not None:
            return (src_ip, dst_ip, t.src_port, t.dst_port, "TCP")
        if u is not None:
            return (src_ip, dst_ip, u.src_port, u.dst_port, "UDP")
        return None

    # ------------------------------------------------------------------ #
    # Periodic statistics polling (unchanged)
    # ------------------------------------------------------------------ #
    def _monitor_loop(self):
        while True:
            # FIX (critical review finding #1): a per-dp try/except so a
            # single stale/dead datapath (e.g. one that disconnected in the
            # gap between poll cycles, before state_change_handler's pop
            # runs) can't raise out of the loop and kill this greenthread
            # for every other switch. state_change_handler is the primary
            # fix; this is defense in depth.
            for dp in list(self.datapaths.values()):
                try:
                    self._request_stats(dp)
                except Exception:
                    self.logger.exception("[StatsAndForwarding] _request_stats "
                                           "failed for dpid=%s, dropping it", dp.id)
                    self.datapaths.pop(dp.id, None)
            hub.sleep(self.poll_interval)

    def _probe_loop(self):
        """NEW: periodically sends a real round-trip probe across every
        known inter-switch edge, in BOTH directions, so delay_ms/jitter_ms
        stop being static config numbers and reflect what's actually
        happening on THIS run's links. See link_quality.py's module
        docstring for the RTT/2 one-way approximation and its limitation
        (measures switch<->controller<->switch, not pure wire propagation).
        Same per-dp defense-in-depth pattern as _monitor_loop: a single
        failed send must not kill this greenthread for every other edge."""
        while True:
            for u, v, data in list(self.net_graph.edges(data=True)):
                port_map = data.get("dpid_port_map", {})
                for src_dpid, dst_dpid in ((u, v), (v, u)):
                    out_port = port_map.get(src_dpid)
                    dp = self.datapaths.get(src_dpid)
                    if out_port is None or dp is None:
                        continue
                    try:
                        self._send_probe(dp, out_port, u, v)
                    except Exception:
                        self.logger.exception("[link_quality] probe send failed "
                                               "dpid=%s out_port=%s", src_dpid, out_port)
            hub.sleep(self.probe_interval_sec)

    def _send_probe(self, dp, out_port, u, v):
        parser, ofp = dp.ofproto_parser, dp.ofproto
        pkt = packet.Packet()
        pkt.add_protocol(ethernet.ethernet(ethertype=PROBE_ETH_TYPE,
                                            src=PROBE_SRC_MAC, dst=PROBE_DST_MAC))
        pkt.serialize()
        edge_str = f"{min(u, v)}-{max(u, v)}"
        payload = encode_probe_payload(edge_str, time.time())
        out = parser.OFPPacketOut(datapath=dp, buffer_id=ofp.OFP_NO_BUFFER,
                                    in_port=ofp.OFPP_CONTROLLER,
                                    actions=[parser.OFPActionOutput(out_port)],
                                    data=pkt.data + payload)
        dp.send_msg(out)

    def _handle_probe_reply(self, raw_frame: bytes):
        """NEW: computes one-way delay from the embedded send timestamp and
        updates the EMA + rolling jitter window for this edge. Never raises
        -- decode_probe_payload() returns (None, None) on anything
        malformed, in which case this is a no-op rather than a crash of
        packet_in_handler. The Ethernet header is a fixed 14 bytes
        (dst[6]+src[6]+ethertype[2]); the probe payload follows immediately
        after, appended verbatim by _send_probe."""
        edge_str, sent_ts = decode_probe_payload(raw_frame[14:])
        if edge_str is None:
            return
        try:
            u, v = (int(x) for x in edge_str.split("-"))
        except ValueError:
            return
        delay = one_way_delay_ms(sent_ts, time.time())
        edge_key = frozenset((u, v))

        self.link_delay_ema[edge_key] = update_ema(
            self.link_delay_ema.get(edge_key), delay, self.probe_ema_alpha)
        samples = self.link_delay_samples.setdefault(
            edge_key, collections.deque(maxlen=self.jitter_window))
        samples.append(delay)

    def _flow_expiry_loop(self):
        """Reap stale entries from self.flow_table so flows that never
        reach min_packets_for_prediction don't accumulate forever. Runs on
        the FlowTable's own timeout, checked every timeout/2 (min 1s) so a
        stale flow is never kept much past its stated timeout."""
        while True:
            interval = max(1.0, self.flow_table.timeout / 2.0)
            hub.sleep(interval)
            # FIX (critical review finding #1): same defense-in-depth as
            # _monitor_loop -- an uncaught exception here would silently
            # end flow-table reaping for the rest of the run.
            try:
                expired = self.flow_table.expire_old()
                if expired:
                    self.logger.debug("[StatsAndForwarding] expired %d stale flow(s)",
                                       len(expired))
            except Exception:
                self.logger.exception("[StatsAndForwarding] flow_table.expire_old() failed")

            # BUG FIX (see __init__'s self.rl_confirmed_pairs comment): without
            # this, a confirmed pair stayed excluded from decide_route() for
            # the controller's entire lifetime, capping total training
            # decisions at the number of distinct host pairs instead of
            # letting learning continue for the run's whole duration. Reusing
            # this already-running loop instead of spawning a second thread.
            if self.routing_mode == "rl" and self.rl_reconfirm_interval_sec > 0:
                try:
                    now = time.time()
                    stale_pairs = [pair for pair, confirmed_at in self.rl_confirmed_pairs.items()
                                   if now - confirmed_at > self.rl_reconfirm_interval_sec]
                    for pair in stale_pairs:
                        del self.rl_confirmed_pairs[pair]
                        self._rl_bootstrap_counts.pop(pair, None)
                    if stale_pairs:
                        self.logger.info(
                            "[rl_reconfirm] re-opened %d host pair(s) for a fresh RL "
                            "decision on their next new flow: %s",
                            len(stale_pairs), stale_pairs)
                except Exception:
                    self.logger.exception("[rl_reconfirm] expiring rl_confirmed_pairs failed")

    def _request_stats(self, dp):
        parser = dp.ofproto_parser
        ofp = dp.ofproto
        if "port_stats" in self.collect_types:
            dp.send_msg(parser.OFPPortStatsRequest(dp, 0, ofp.OFPP_ANY))
        if "flow_stats" in self.collect_types:
            dp.send_msg(parser.OFPFlowStatsRequest(dp))
        if "queue_stats" in self.collect_types:
            dp.send_msg(parser.OFPQueueStatsRequest(dp, 0, ofp.OFPP_ANY, ofp.OFPQ_ALL))

    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def port_stats_reply_handler(self, ev):
        ts = time.time()
        dpid = ev.msg.datapath.id
        for stat in ev.msg.body:
            self._append_csv("port_stats", [
                ts, dpid, stat.port_no, stat.rx_packets, stat.tx_packets,
                stat.rx_bytes, stat.tx_bytes, stat.rx_dropped, stat.tx_dropped,
                stat.rx_errors, stat.tx_errors, stat.duration_sec])
            self._update_utilization(dpid, stat.port_no, ts, stat.tx_bytes)
            # NEW: passive loss estimation, reusing counters already polled
            # for the CSV row above -- no extra probe traffic needed (unlike
            # delay, which does need active probing; packet loss is
            # observable directly from existing tx/rx counters on both
            # ends of a link).
            self._update_loss(dpid, stat.port_no, ts, stat.tx_packets, stat.rx_packets)

    def _update_loss(self, dpid, port_no, ts, tx_packets, rx_packets):
        """NEW: compares THIS switch's own tx_packets delta on the port
        facing a neighbor against that SAME neighbor's rx_packets delta on
        its port facing back, over each side's own recent polling window
        -- see link_quality.estimate_loss_percent()'s docstring for why a
        not-enough-traffic window yields None (skipped) rather than a
        fabricated 0%.

        Approximation, documented: the two switches' OFPPortStatsReply
        messages aren't perfectly synchronized (each arrives whenever ITS
        OWN reply happens to come back), so the two delta windows are close
        but not identical -- acceptable at poll_interval_sec scale (default
        5s), not intended for sub-second precision.

        Stores the result per-direction (`loss_from_<dpid>`) on the
        net_graph edge, mirroring _update_utilization's `util_from_<dpid>`
        convention exactly, for the same reason: two switches polled at
        different times must not have one direction's number silently
        overwrite the other's.

        HONEST TIMING NOTE (see tests/test_link_quality.py's
        test_update_loss_computes_once_both_directions_available): computing
        loss_from_<dpid> here reads the NEIGHBOR's most recently CACHED rx
        delta, not a delta from this same poll round -- since the two
        switches' OFPPortStatsReply events arrive independently, whichever
        one is processed second in a given round can't see a value the other
        hasn't cached yet THIS round. In practice this means a genuine
        reading appears on the round AFTER both sides have each reported at
        least once -- a one poll_interval_sec lag, not a bug, and immaterial
        at the default 5s cadence for a routing-decision feature.
        """
        key = (dpid, port_no)
        prev = self._prev_port_packet_sample.get(key)
        self._prev_port_packet_sample[key] = (ts, tx_packets, rx_packets)
        if prev is None:
            return  # no delta computable from a single sample yet
        _, prev_tx, prev_rx = prev
        tx_delta = tx_packets - prev_tx
        rx_delta = rx_packets - prev_rx
        if tx_delta < 0 or rx_delta < 0:
            return  # counter reset/wrap -- skip, same convention as _update_utilization

        for neighbor in list(self.net_graph.neighbors(dpid)):
            data = self.net_graph.get_edge_data(dpid, neighbor)
            if data.get("dpid_port_map", {}).get(dpid) != port_no:
                continue
            self._latest_tx_delta[(dpid, neighbor)] = tx_delta
            self._latest_rx_delta[(dpid, neighbor)] = rx_delta

            loss_from_dpid = estimate_loss_percent(
                self._latest_tx_delta.get((dpid, neighbor)),
                self._latest_rx_delta.get((neighbor, dpid)))
            if loss_from_dpid is not None:
                self.net_graph.add_edge(dpid, neighbor, **{f"loss_from_{dpid}": loss_from_dpid})
            break

    def _update_utilization(self, dpid, port_no, ts, tx_bytes):
        """FIX (gap found in review, round 1): estimated_utilization on
        net_graph edges was never actually computed anywhere -- RLBridge and
        _build_link_metrics() always read back the 0.0 default, meaning the
        'utilization' feature in rl/state_builder.py's 5-feature-per-path
        state vector was structurally dead in live mode. OpenFlow port
        counters are CUMULATIVE, not instantaneous, so a rate has to be
        derived from two consecutive samples -- this caches the previous
        sample per (dpid, port_no) and computes a real Mbps rate on each
        new poll, then normalizes by the link's configured bandwidth.

        FIX #2 (gap found in review, round 3): the first fix stored a
        SINGLE `estimated_utilization` value on the undirected net_graph
        edge, keyed only by (dpid, neighbor) with no direction -- so
        whichever endpoint's port happened to be polled most recently
        silently OVERWROTE whatever the other direction had just measured.
        For genuinely asymmetric bidirectional traffic (e.g. a video
        download's data flowing one way, ACKs flowing the other, at very
        different rates), this collapsed two different real numbers into
        whichever one was polled last -- not measured, not conservative,
        just whichever arrived last. Now stores both directions distinctly
        (`util_from_<dpid>` for each endpoint's own outbound rate on this
        edge) so both are actually retained; `_build_link_metrics()`
        reports the max of the two as a documented, deliberate worst-case
        choice (not a silent collapse) -- see that method's docstring for
        why max rather than average or a specific direction.
        """
        key = (dpid, port_no)
        prev = self._prev_port_sample.get(key)
        self._prev_port_sample[key] = (ts, tx_bytes)
        if prev is None:
            return  # no rate computable from a single sample yet
        prev_ts, prev_tx_bytes = prev
        dt = ts - prev_ts
        if dt <= 0:
            return
        delta_bytes = tx_bytes - prev_tx_bytes
        if delta_bytes < 0:
            return  # counter reset/wrap -- skip this sample rather than report garbage
        rate_mbps = (delta_bytes * 8) / (dt * 1e6)

        for neighbor in list(self.net_graph.neighbors(dpid)):
            data = self.net_graph.get_edge_data(dpid, neighbor)
            if data.get("dpid_port_map", {}).get(dpid) != port_no:
                continue
            link_bw_mbps = data.get("bandwidth_mbps", 100.0)
            utilization = min(1.0, rate_mbps / max(link_bw_mbps, 1e-6))
            # Store THIS endpoint's own directional measurement under its
            # own key -- does not touch the other endpoint's key, so
            # nx.Graph.add_edge's attribute-dict update (merge, not
            # replace) preserves both directions simultaneously.
            self.net_graph.add_edge(dpid, neighbor, **{f"util_from_{dpid}": utilization})
            break

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def flow_stats_reply_handler(self, ev):
        ts = time.time()
        dpid = ev.msg.datapath.id
        for stat in ev.msg.body:
            self._append_csv("flow_stats", [
                ts, dpid, stat.priority, str(stat.match), stat.packet_count,
                stat.byte_count, stat.duration_sec])

    @set_ev_cls(ofp_event.EventOFPQueueStatsReply, MAIN_DISPATCHER)
    def queue_stats_reply_handler(self, ev):
        ts = time.time()
        dpid = ev.msg.datapath.id
        for stat in ev.msg.body:
            self._append_csv("queue_stats", [
                ts, dpid, stat.port_no, stat.queue_id, stat.tx_bytes,
                stat.tx_packets, stat.tx_errors])
