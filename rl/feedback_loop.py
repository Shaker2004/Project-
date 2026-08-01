#!/usr/bin/env python3
"""
feedback_loop.py -- Step 2 of online-training-plan.md: closes the
"decision -> real-world effect -> reward" loop for the live/online-trained
DQN served by rl/agent_server.py's `dqn_live` policy.

Deliberately does NOT import ryu -- kept framework-agnostic so it can be
built and unit-tested standalone (see `if __name__ == "__main__"` below),
per the plan's suggested execution order (build + test in isolation before
wiring into ryu_app/rl_bridge.py or running anywhere near Mininet).

Why a delay at all (plan step 0, question 1 & 2): a routing decision's
REAL effect on the path (utilization, delay, loss shifting as the flow's
own traffic lands on it) isn't visible in the SAME link_metrics snapshot
used to make the decision -- that snapshot is from before the decision.
Scoring a decision against its own inputs can't distinguish a good
decision from a bad one. So: wait `delay_sec`
(config/rl_config.yaml `online_training.feedback_delay_sec`), re-measure,
THEN score.
"""
import logging
import threading
import time

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

logger = logging.getLogger("feedback_loop")


class FeedbackScheduler:
    """Schedules a one-shot delayed callback that re-measures link state
    and POSTs the resulting transition to agent_server.py's `/feedback`
    endpoint.

    `spawn_after_fn(delay_sec, fn)`: pluggable delayed-call primitive.
    Pass `ryu.lib.hub.spawn_after` when wiring into
    ryu_app/rl_bridge.py -- that keeps the wait on Ryu's own greenlet
    scheduler instead of spinning up a competing OS thread per decision.
    Leave it None (the default) for standalone use/testing, where it falls
    back to `threading.Timer`.
    """
    def __init__(self, base_url: str, feedback_endpoint: str = "/feedback",
                 delay_sec: float = 2.0, timeout_sec: float = 1.0, spawn_after_fn=None):
        self.base_url = base_url
        self.feedback_endpoint = feedback_endpoint
        self.delay_sec = delay_sec
        self.timeout_sec = timeout_sec
        self.spawn_after_fn = spawn_after_fn

    def schedule(self, decision_id: str, measure_fn):
        """measure_fn: zero-arg callable returning the post-decision
        link_metrics dict when invoked. Called ONLY after delay_sec, from
        whatever thread/greenlet spawn_after_fn schedules on -- must be
        safe to call from there (the same constraint
        StatsAndForwarding._build_link_metrics() already satisfies, since
        it only reads state Ryu's own stats poller maintains, no locking
        needed beyond what that method already does).

        No-ops silently if decision_id is falsy -- baseline policies
        (shortest_hop/dqn/random) never return one, so callers can call
        this unconditionally without an `if decision_id:` guard of their
        own."""
        if not decision_id:
            return

        def _fire():
            try:
                link_metrics = measure_fn()
                self._post_feedback(decision_id, link_metrics)
            except Exception as e:
                logger.warning("[feedback_loop] measurement/post failed for "
                                "decision %s: %s", decision_id, e)

        if self.spawn_after_fn is not None:
            self.spawn_after_fn(self.delay_sec, _fire)
        else:
            timer = threading.Timer(self.delay_sec, _fire)
            timer.daemon = True
            timer.start()

    def _post_feedback(self, decision_id: str, link_metrics: dict):
        if not REQUESTS_AVAILABLE:
            logger.warning("[feedback_loop] 'requests' not installed, "
                            "dropping feedback for decision %s", decision_id)
            return
        resp = requests.post(f"{self.base_url}{self.feedback_endpoint}",
                              json={"decision_id": decision_id, "link_metrics": link_metrics},
                              timeout=self.timeout_sec)
        resp.raise_for_status()
        data = resp.json()
        logger.info("[feedback_loop] decision %s -> reward=%.4f (baseline=%.4f) mode=%s",
                     decision_id, data.get("reward", float("nan")),
                     data.get("baseline_reward", float("nan")), data.get("mode"))


if __name__ == "__main__":
    # Standalone self-test WITHOUT Mininet/Ryu -- plan's suggested step 3
    # ("build feedback_loop.py in isolation, test it with a simple
    # simulator, not directly against Mininet"). Start
    # `rl/agent_server.py --policy dqn_live --mode train` separately first,
    # make one /route call to get a real decision_id, then run this against
    # it to confirm the delayed-post path works end to end.
    import argparse
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:9092")
    parser.add_argument("--decision-id", required=True,
                         help="decision_id returned by a prior POST /route call")
    parser.add_argument("--delay-sec", type=float, default=2.0)
    args = parser.parse_args()

    # Synthetic post-decision metrics -- swap for a real
    # StatsAndForwarding._build_link_metrics() call once wired into
    # ryu_app/rl_bridge.py.
    fake_link_metrics = {"1-4": {"bandwidth_mbps": 50, "delay_ms": 12,
                                  "loss_percent": 0.3, "jitter_ms": 2, "utilization": 0.4}}

    scheduler = FeedbackScheduler(args.base_url, delay_sec=args.delay_sec)
    print(f"[feedback_loop self-test] scheduling feedback for decision "
          f"{args.decision_id} in {args.delay_sec}s...")
    scheduler.schedule(args.decision_id, lambda: fake_link_metrics)
    time.sleep(args.delay_sec + 1.0)
    print("[feedback_loop self-test] done -- check agent_server.py's log output "
          "and results/logs/rl_feedback.csv")
