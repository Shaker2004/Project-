#!/usr/bin/env python3
"""
rl_bridge.py -- glues stats_and_forwarding.py's Ryu app to rl/agent_server.py.
This is a separate module (not merged into stats_and_forwarding.py) so the
controller's core forwarding/stats logic doesn't grow a hard dependency on
the RL stack -- StatsAndForwarding keeps working standalone (Dijkstra-only)
if this module or the agent server is unavailable.

INTEGRATION POINT (how a routing decision enters from Ryu to the agent):

  1. A new flow's first packets accumulate in FlowTable (from
     online_classifier/flow_feature_accumulator.py), same as the classifier
     integration already built.
  2. Once FlowTable says the flow is ready (min_packets reached),
     StatsAndForwarding queries online_classifier/serving_api.py's /predict
     for {label, confidence} -- unchanged from the existing classifier wiring.
  3. THIS module's `RLBridge.decide_route()` is called with that label/
     confidence plus the flow's (src_switch, dst_switch), builds the
     `link_metrics` payload from the SAME port_stats/queue_stats CSVs
     StatsAndForwarding already writes (utilization estimated from
     tx_bytes delta / configured link bandwidth -- see
     `_utilization_from_port_stats`), and POSTs to rl/agent_server.py's
     /route endpoint.
  4. The returned `path` (list of switch numbers) is converted to concrete
     OpenFlow rules via `install_path()`, using the same `_add_flow()`
     primitive StatsAndForwarding already has for its Dijkstra baseline --
     this module does NOT reimplement flow installation, it reuses it.
  5. If the agent server doesn't respond within `decision_timeout_ms`
     (config/rl_config.yaml `ryu_integration`) or returns an error, falls
     back to `StatsAndForwarding.shortest_path()` (the existing Dijkstra
     baseline) -- routing must never stall waiting on the RL agent.

This module intentionally has NO trained-model logic in it at all -- it only
knows how to ask agent_server.py for a decision and install whatever path
comes back. Swapping ShortestHopPolicy for a trained DQNPolicy in
agent_server.py requires zero changes here.
"""
import sys
import time
from pathlib import Path

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

try:
    from ryu.lib import hub as ryu_hub
    RYU_HUB_AVAILABLE = True
except ImportError:
    # Keeps this module importable standalone (tests/test_rl_bridge_integration.py
    # runs it with a mock app, no live ryu process) -- FeedbackScheduler falls
    # back to threading.Timer when ryu_hub isn't available.
    RYU_HUB_AVAILABLE = False

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rl"))
from feedback_loop import FeedbackScheduler  # noqa: E402
from path_precompute import k_candidate_paths  # noqa: E402


class RLBridge:
    def __init__(self, rl_cfg: dict, stats_and_forwarding_app):
        """`stats_and_forwarding_app` is the running StatsAndForwarding Ryu
        app instance -- gives this bridge access to its net_graph (topology),
        datapaths (for flow installation), and shortest_path() fallback,
        without duplicating any of that state."""
        self.cfg = rl_cfg["ryu_integration"]
        # Needed only by the "first_candidate_path" fallback (see _fallback())
        # -- lets it rank/cutoff the same way rl/path_precompute.py does,
        # without depending on agent_server (which is unreachable by
        # definition whenever this fallback path is taken).
        self.paths_cfg = rl_cfg.get("paths", {})
        self.app = stats_and_forwarding_app
        self.base_url = f"http://127.0.0.1:{self.cfg['agent_server_port']}"
        self.timeout_sec = self.cfg["decision_timeout_ms"] / 1000.0

        # Only ever exercised when agent_server.py's active policy is
        # dqn_live (baseline policies don't return a decision_id, and
        # FeedbackScheduler.schedule() no-ops without one) -- see
        # online-training-plan.md and rl/feedback_loop.py.
        online_cfg = rl_cfg.get("online_training", {})
        # BUG FIX: previously passed self.timeout_sec (decision_timeout_ms,
        # e.g. 200ms) here -- a budget sized for the time-critical /route
        # call, not for /feedback, which isn't on that hot path (it fires
        # feedback_delay_sec later, off an independent timer/greenlet). Reusing
        # the tight budget risked silently dropping valid feedback under real
        # load. Uses its own, more forgiving timeout now.
        self.feedback_scheduler = FeedbackScheduler(
            self.base_url, delay_sec=online_cfg.get("feedback_delay_sec", 2.0),
            timeout_sec=online_cfg.get("feedback_post_timeout_sec", 2.0),
            spawn_after_fn=ryu_hub.spawn_after if RYU_HUB_AVAILABLE else None)

    # ------------------------------------------------------------------ #
    def decide_route(self, src_dpid: int, dst_dpid: int, traffic_class: str,
                      confidence: float) -> list:
        """Returns a list of switch dpids (the path to install). Always
        returns SOMETHING usable -- either the agent's choice or the
        Dijkstra fallback -- never raises up to the packet-in handler."""
        if not REQUESTS_AVAILABLE:
            self.app.logger.warning("[rl_bridge] 'requests' not installed, "
                                     "falling back to Dijkstra")
            return self._fallback(src_dpid, dst_dpid)

        link_metrics = self._build_link_metrics()
        payload = {
            "src_switch": src_dpid, "dst_switch": dst_dpid,
            "traffic_class": traffic_class, "classifier_confidence": confidence,
            "link_metrics": link_metrics,
        }
        try:
            t0 = time.time()
            resp = requests.post(f"{self.base_url}{self.cfg['decision_endpoint']}",
                                  json=payload, timeout=self.timeout_sec)
            resp.raise_for_status()
            data = resp.json()
            path = data.get("path")
            # BUG FIX (review finding #3): previously trusted agent_server's
            # path unconditionally -- a stale `all_paths` cache entry, or any
            # bug on the agent side, could return a path that doesn't start/
            # end at the requested switches, or whose hops aren't actually
            # linked in the CURRENT net_graph. path_to_hop_actions() does
            # raise ValueError on a broken edge, but nothing caught a path
            # that is structurally valid in the graph yet answers the wrong
            # (src, dst) -- that would install and silently misroute traffic
            # instead of failing loud. Validate before trusting it.
            if not self._is_valid_path(path, src_dpid, dst_dpid):
                self.app.logger.warning(
                    "[rl_bridge] agent_server returned an invalid path %s for "
                    "%s->%s (endpoint/connectivity mismatch against current "
                    "net_graph) -- falling back to %s",
                    path, src_dpid, dst_dpid, self.cfg["fallback_policy"])
                return self._fallback(src_dpid, dst_dpid)
            self.app.logger.info(
                "[rl_bridge] agent decided path=%s (policy=%s, %.1fms)",
                path, data.get("policy_used"), (time.time() - t0) * 1000)
            # dqn_live (any of its three modes: train/test/production -- see
            # agent_server.py's LiveDQNPolicy): close the feedback loop for
            # this decision -- Step 2 of online-training-plan.md. No-op for
            # every other policy (data has no "decision_id"), and also a
            # no-op for a production decision that got rolled outside
            # traffic_rollout's percentage (no decision_id issued for those
            # either -- see agent_server.py's /route). Only scheduled once the
            # path has passed validation, so feedback never reports on a
            # decision that we ended up not trusting/installing.
            self.feedback_scheduler.schedule(data.get("decision_id"),
                                              self._build_link_metrics)
            return path
        except Exception as e:
            self.app.logger.warning(
                "[rl_bridge] agent_server call failed (%s) -- falling back to %s",
                e, self.cfg["fallback_policy"])
            return self._fallback(src_dpid, dst_dpid)

    def _fallback(self, src_dpid: int, dst_dpid: int):
        """BUG FIX (review findings #1 and #2):

        (1) config/rl_config.yaml documents fallback_policy as one of
        dijkstra | ecmp | first_candidate_path, but this method only ever
        implemented "dijkstra" -- setting the other two silently did
        nothing different (fell straight through to the fabricated-path
        last resort below). All three are now real.

        (2) The old last-resort `return [src_dpid, dst_dpid]` fabricated a
        direct hop between the two switches even when the chosen policy
        (including plain dijkstra) had just confirmed NO real path exists
        between them in net_graph. path_to_hop_actions() would then raise
        ValueError on install (caught upstream in
        _async_classify_and_reroute's try/except, so this never crashed
        the controller), but it silently dropped a real routing failure
        instead of surfacing it -- and for a topology that genuinely
        became partitioned (a link-failure scenario this project
        explicitly tests), inventing a fake direct edge is never correct.
        Returns None now instead, so the caller's existing `if path:`
        check simply skips the reroute for this flow -- no fabricated
        path is ever installed.
        """
        policy = self.cfg["fallback_policy"]
        if policy == "dijkstra":
            path = self.app.shortest_path(src_dpid, dst_dpid)
        elif policy == "ecmp":
            path = self.app._ecmp_path(src_dpid, dst_dpid, (src_dpid, dst_dpid))
        elif policy == "first_candidate_path":
            path = self._first_candidate_path(src_dpid, dst_dpid)
        else:
            self.app.logger.error(
                "[rl_bridge] unknown fallback_policy=%r in rl_config.yaml "
                "(expected dijkstra|ecmp|first_candidate_path) -- using "
                "dijkstra", policy)
            path = self.app.shortest_path(src_dpid, dst_dpid)

        if path:
            return path

        self.app.logger.warning(
            "[rl_bridge] fallback_policy=%s found no real path %s->%s in "
            "the current topology -- not installing a fabricated direct "
            "hop; this flow keeps whatever routing it already has",
            policy, src_dpid, dst_dpid)
        return None

    def _first_candidate_path(self, src_dpid: int, dst_dpid: int):
        """Computes the same rank-0 candidate that rl/path_precompute.py's
        offline cache would hold for this pair, but live from the
        controller's own net_graph -- agent_server (which owns the offline
        cache) is unreachable by definition whenever this fallback runs."""
        cutoff = self.paths_cfg.get("cutoff_hops", 6)
        ranking = self.paths_cfg.get("ranking_weight", "delay_ms")
        paths = k_candidate_paths(self.app.net_graph, src_dpid, dst_dpid,
                                   k=1, cutoff=cutoff, ranking_weight=ranking)
        return paths[0] if paths else None

    def _is_valid_path(self, path, src_dpid: int, dst_dpid: int) -> bool:
        """A path is only trustworthy if it actually answers the request
        (starts/ends at the switches we asked about) and every consecutive
        pair of switches on it is a real edge in the CURRENT net_graph --
        stale caches or agent-side bugs can otherwise pass an unrelated or
        outdated path straight through to installation."""
        if not path or path[0] != src_dpid or path[-1] != dst_dpid:
            return False
        return all(self.app.net_graph.get_edge_data(a, b) is not None
                    for a, b in zip(path, path[1:]))

    # ------------------------------------------------------------------ #
    def _build_link_metrics(self) -> dict:
        """FIX (duplication bug found in review, round 3): this used to be
        a SECOND, independent implementation of the same logic
        StatsAndForwarding._build_link_metrics() has -- when that method
        was fixed to read the new per-direction `util_from_<dpid>` keys
        (see stats_and_forwarding.py's _update_utilization docstring), this
        copy was NOT updated and would have silently gone back to reading
        the old `estimated_utilization` key that nothing writes anymore,
        reintroducing the exact 'utilization always 0.0' bug that was just
        fixed. Delegating to the real implementation instead of maintaining
        a second copy is the actual fix -- this is the same
        one-shared-implementation discipline as flow_math.py and
        state_builder.py, applied here after being caught missing it once.
        """
        return self.app._build_link_metrics()
