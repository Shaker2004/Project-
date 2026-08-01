#!/usr/bin/env python3
"""
congestion_injector.py -- makes the network non-stationary during traffic
generation, per `congestion_injection` in topology_config.yaml. Three
mechanisms, each independently toggleable:

  1. background_iperf     -- extra iperf3 flows saturate a share of a link's
                              configured bandwidth for a random window.
  2. temporary_bottleneck -- directly reduces a live link's bandwidth via
                              `tc` (through Mininet's TCIntf) for a window,
                              then restores it.
  3. queue_buildup        -- short UDP burst above link capacity to fill the
                              configured queue and force drops/latency spikes.

This module is intentionally separate from traffic/generators.py: generators
produce *labeled* application traffic (the ML target), congestion_injector
produces *environmental noise* the RL agent must react to. Conflating them
would leak congestion-injector traffic into the traffic-classification
dataset with the wrong label.

=====================================================================
REVISION NOTE (bugs found during full-codebase review, fixed here):

1. `h in self.net[s1]` (used to find a host attached to a given switch) is
   not valid Mininet API -- mininet.node.Node does not implement
   __contains__, so this would raise TypeError the first time either
   background_iperf or queue_buildup actually fired, silently killing that
   injector thread (daemon threads swallow the traceback unless someone is
   watching stderr). FIXED: replaced with the same intf.link traversal
   pattern already proven correct in capture/capture_manager.py's
   _interfaces_to_capture().

2. `-b {share}%` passed a raw percentage number directly as iperf3's -b
   flag, e.g. `-b 65.3%` -- iperf3's -b expects an absolute bandwidth like
   "40M", not a percentage; this argument would be rejected by iperf3 at
   the shell level, meaning background_iperf's congestion injection never
   actually worked. FIXED: look up the target link's real configured
   bandwidth from _link_overrides_ref (already threaded through by
   scheduler.py for _temporary_bottleneck, now reused here too) and convert
   the percentage to an absolute Mbps value before formatting the flag.
=====================================================================
"""
import random
import threading
import time

from host_lock import get_host_lock_manager


class CongestionInjector:
    def __init__(self, net, cfg: dict, seed: int = 0):
        self.net = net
        self.cfg = cfg.get("congestion_injection", {})
        self.enabled = self.cfg.get("enabled", False)
        self._seed = seed
        self._threads = []
        self._stop = threading.Event()
        # HOST-LOCK FIX: coordinates exclusive use of Mininet Host objects
        # with traffic/scheduler.py, which drives its own src/dst hosts
        # through the same shared manager (see traffic/host_lock.py). Both
        # sides reach the same registry via get_host_lock_manager() only.
        self._lock_mgr = get_host_lock_manager()

    def start(self):
        if not self.enabled:
            return
        for mech in self.cfg.get("mechanisms", []):
            # BUG FIX (review finding): each mechanism runs in its own
            # Thread, but they previously all called methods on a single
            # shared rng (random.Random is not thread-safe -- concurrent
            # calls from _background_iperf/_temporary_bottleneck/
            # _queue_buildup's threads could corrupt its internal state, and
            # even without corruption, real-time thread interleaving makes
            # the call order -- and therefore the sequence of values drawn --
            # nondeterministic anyway, defeating the seed). Each mechanism
            # now gets its own independently-seeded RNG derived from the
            # base seed and mechanism type, so it's thread-safe (no shared
            # mutable state) and each mechanism's own draw sequence is
            # reproducible in isolation given the same seed.
            rng = random.Random(f"congestion-{self._seed}-{mech['type']}")
            t = threading.Thread(target=self._run_mechanism, args=(mech, rng), daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self):
        # BUG FIX (review finding): join(timeout=2) previously gave up long
        # before a thread's current time.sleep(duration) call returned --
        # _temporary_bottleneck sleeps up to 120s, _background_iperf/
        # _queue_buildup up to 60+s -- so a thread sleeping when stop() was
        # called kept running as an orphaned daemon after this returned,
        # right as scheduler.py's `finally` block calls net.stop()
        # immediately after. That risked tc/iperf3 operating on a
        # half-or-fully torn-down Mininet network, and could permanently
        # skip _temporary_bottleneck's bandwidth-restore step if teardown
        # happened mid-sleep. Now that all waits go through
        # _interruptible_sleep(), threads wake within ~0.5s of _stop being
        # set regardless of how long the requested duration was, so join()
        # actually catches up.
        self._stop.set()
        for t in self._threads:
            t.join(timeout=10)

    def _interruptible_sleep(self, seconds: float, poll_sec: float = 0.5):
        """Sleeps in short increments, checking self._stop each time, so
        stop() can wake this thread promptly instead of waiting out however
        long the original sleep was. Returns True if woken early by stop()."""
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self._stop.is_set():
                return True
            time.sleep(min(poll_sec, max(0.0, deadline - time.time())))
        return self._stop.is_set()

    def _run_mechanism(self, mech: dict, rng: random.Random):
        mtype = mech["type"]
        if mtype == "background_iperf":
            self._background_iperf(mech, rng)
        elif mtype == "temporary_bottleneck":
            self._temporary_bottleneck(mech, rng)
        elif mtype == "queue_buildup":
            self._queue_buildup(mech, rng)

    # ------------------------------------------------------------------ #
    def _hosts_on_switch(self, switch_name: str, limit: int = 1):
        """FIX: replaces the invalid `h in self.net[switch]` pattern (Node
        has no __contains__). Walks each of the switch's interfaces to its
        link partner and keeps the ones whose far end is a host -- same
        pattern already used and proven in capture/capture_manager.py."""
        switch = self.net.get(switch_name)
        if switch is None:
            return []
        hosts = []
        for intf in switch.intfList():
            if intf.name == "lo":
                continue
            link = intf.link
            if link is None:
                continue
            other = link.intf1 if link.intf2 == intf else link.intf2
            if other.node in self.net.hosts:
                hosts.append(other.node)
                if len(hosts) >= limit:
                    break
        return hosts

    def _link_bandwidth_mbps(self, link_key: str) -> float:
        """FIX: needed to convert bandwidth_share_percent into an absolute
        Mbps value for iperf3's -b flag (see revision note). Falls back to
        the config's default_link bandwidth if the specific link isn't in
        the overrides dict."""
        overrides = self.cfg.get("_link_overrides_ref", {}) or {}
        default_bw = self.cfg.get("_default_link_bw_ref", 100.0)
        s1, s2 = link_key.split("-")
        params = overrides.get(link_key) or overrides.get(f"{s2}-{s1}")
        if params and "bandwidth_mbps" in params:
            return float(params["bandwidth_mbps"])
        return float(default_bw)

    # ------------------------------------------------------------------ #
    def _background_iperf(self, mech: dict, rng: random.Random):
        while not self._stop.is_set():
            lo, hi = mech["interval_sec"]
            if self._interruptible_sleep(rng.uniform(lo, hi)):
                return
            link_key = rng.choice(mech["target_links"])
            s1, s2 = link_key.split("-")
            share_pct = rng.uniform(*mech["bandwidth_share_percent"])
            link_bw_mbps = self._link_bandwidth_mbps(link_key)
            target_bw_mbps = max(0.1, link_bw_mbps * share_pct / 100.0)

            h1 = self._hosts_on_switch(s1)
            h2 = self._hosts_on_switch(s2)
            if not h1 or not h2:
                continue
            # HOST-LOCK FIX: don't touch cmd()/popen() on these hosts while
            # scheduler.py (or another mechanism) is currently using them.
            # If either is busy, skip this cycle entirely rather than wait
            # or substitute another host -- that keeps this mechanism's rng
            # draw sequence untouched (reproducibility is documented as
            # intentional above) and avoids blocking this thread's timing.
            names = [h1[0].name, h2[0].name]
            with self._lock_mgr.acquire(names, timeout=0.5) as locked:
                if not locked:
                    continue
                port = 6000 + rng.randint(0, 900)
                srv = h2[0].popen(f"iperf3 -s -p {port}")
                time.sleep(0.3)
                dur = rng.uniform(*mech.get("duration_sec", [20, 60]))
                cli = h1[0].popen(f"iperf3 -c {h2[0].IP()} -p {port} -t {int(dur)} "
                                   f"-b {target_bw_mbps:.2f}M")
                self._interruptible_sleep(dur + 1)
                for p in (srv, cli):
                    try:
                        p.terminate()
                    except Exception:
                        pass

    # ------------------------------------------------------------------ #
    def _temporary_bottleneck(self, mech: dict, rng: random.Random):
        link_overrides = self.cfg.get("_link_overrides_ref", {})
        while not self._stop.is_set():
            if self._interruptible_sleep(5):
                return
            if rng.random() > mech.get("probability_per_cycle", 0.15):
                continue
            core_links = list((link_overrides or {}).keys()) or ["s1-s2"]
            link_key = rng.choice(core_links)
            s1, s2 = link_key.split("-")
            reduction = rng.uniform(*mech["bandwidth_reduction_percent"])
            try:
                link = self.net.linksBetween(self.net.get(s1), self.net.get(s2))[0]
                orig_bw = link.intf1.params.get("bw", 100)
                new_bw = max(1, orig_bw * (1 - reduction / 100))
                link.intf1.config(bw=new_bw)
                link.intf2.config(bw=new_bw)
                dur = rng.uniform(*mech["duration_sec"])
                # BUG FIX (review finding): restoring the original bandwidth
                # must run even if stop() fires mid-sleep (interruptible now,
                # so it returns promptly instead of sleeping the full up-to
                # -120s duration) -- otherwise a run stopped mid-bottleneck
                # would leave the link permanently reduced for whatever ran
                # next, or skip the restore entirely if net.stop() tore the
                # link down first.
                self._interruptible_sleep(dur)
                link.intf1.config(bw=orig_bw)
                link.intf2.config(bw=orig_bw)
            except Exception:
                continue

    # ------------------------------------------------------------------ #
    def _queue_buildup(self, mech: dict, rng: random.Random):
        while not self._stop.is_set():
            if self._interruptible_sleep(rng.uniform(15, 40)):
                return
            link_key = rng.choice(mech["target_links"])
            s1, s2 = link_key.split("-")
            h1 = self._hosts_on_switch(s1)
            h2 = self._hosts_on_switch(s2)
            if not h1 or not h2:
                continue
            # HOST-LOCK FIX: same coordination as _background_iperf above --
            # skip this cycle if either host is currently in use elsewhere,
            # instead of waiting or substituting a different host.
            names = [h1[0].name, h2[0].name]
            with self._lock_mgr.acquire(names, timeout=0.5) as locked:
                if not locked:
                    continue
                pps = rng.randint(*mech["burst_pps"])
                dur = rng.uniform(*mech["duration_sec"])
                port = 7000 + rng.randint(0, 900)
                srv = h2[0].popen(f"iperf3 -s -p {port}")
                time.sleep(0.3)
                # crude pps->bandwidth approximation assuming ~512B packets
                bw_mbps = pps * 512 * 8 / 1e6
                cli = h1[0].popen(f"iperf3 -c {h2[0].IP()} -p {port} -u -b {bw_mbps}M "
                                   f"-t {int(dur)}")
                self._interruptible_sleep(dur + 1)
                for p in (srv, cli):
                    try:
                        p.terminate()
                    except Exception:
                        pass
