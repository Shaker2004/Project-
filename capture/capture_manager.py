#!/usr/bin/env python3
"""
capture_manager.py -- packet capture for one experiment window.

ROOT FIX for flow duplication (previously: tcpdump on every switch interface
meant a multi-hop flow was captured once per hop it crossed, so
pcap_feature_extractor.py recorded the same flow 2-3x with inflated
packet/byte counts). The fix: capture at the two Mininet HOST endpoints of
the labeled flow instead of switch ports. A packet between host A and host B
crosses A's access link exactly once and B's access link exactly once,
regardless of how many switches it transits in between -- so capturing at
either endpoint's own interface gives the complete bidirectional flow with
mathematically zero duplication, no matter the path length or how many core
links the RL/Dijkstra router sends it through.

Two capture targets per window, both written with the naming convention
pcap_feature_extractor.py's `select_canonical_files()` expects:
    <class>_<run:03d>__endpoint_src.pcap   (captured on the src host's NIC)
    <class>_<run:03d>__endpoint_dst.pcap   (captured on the dst host's NIC)
Only ONE of these (config: capture.canonical_endpoint, default "dst") is used
by the feature extractor as ground truth; the other is kept only as a
redundant diagnostic copy and is explicitly skipped by
select_canonical_files() to prevent accidental double-counting.

Optional: `capture.also_capture_core_links: true` additionally runs tcpdump
on inter-switch links for link-level diagnostics / manual inspection (e.g.
verifying congestion injection is actually hitting the intended link). Files
from this optional mode are named `..._<run>__core_<iface>.pcap` and are
ALWAYS skipped by the feature extractor (see its module docstring) -- they
are not, and must never become, an input to the labeled dataset.
"""
import select
import subprocess
import time
from pathlib import Path


class CaptureManager:
    def __init__(self, net, cfg: dict, output_root: str):
        self.net = net
        self.cfg = cfg["capture"]
        self.output_root = Path(output_root)
        self.canonical_endpoint = self.cfg.get("canonical_endpoint", "dst")
        self._procs = []
        self._host_procs = []  # (Popen-like, is_host_namespace) for host.popen() calls

    # ------------------------------------------------------------------ #
    # Primary path: capture at the flow's own host endpoints (no duplication)
    # ------------------------------------------------------------------ #
    def start_targeted(self, traffic_class: str, run_index: int, src_host, dst_host):
        """src_host / dst_host are Mininet Host objects (the same ones the
        generator functions use). Runs tcpdump inside each host's own network
        namespace via host.popen(), so it only ever sees that host's own
        traffic -- there is no interface-fanout duplication path available
        even in principle."""
        out_dir = self.output_root / traffic_class
        out_dir.mkdir(parents=True, exist_ok=True)
        snaplen = self.cfg.get("snaplen", 96)

        self._host_procs = []
        targets = [("src", src_host), ("dst", dst_host)]
        # BUG FIX (partial capture-start leak): tcpdump is started
        # incrementally below (src, then dst, then optional core-link
        # diagnostics), appending each Popen to self._host_procs/self._procs
        # as soon as it succeeds. If any step after the first raises (the
        # second host.popen() failing, or an exception during the optional
        # diagnostics step), the already-started process(es) must not be
        # left running just because the exception unwinds before the
        # caller's own cleanup logic. Wrapping the whole incremental-start
        # sequence here -- not just in the caller -- means start_targeted()
        # itself guarantees the invariant "either fully started, or nothing
        # left running" no matter which step fails or how the caller is
        # structured.
        try:
            for role, host in targets:
                fname = out_dir / f"{traffic_class}_{run_index:03d}__endpoint_{role}.pcap"
                iface = host.defaultIntf().name
                cmd = f"tcpdump -i {iface} -s {snaplen} -w {fname} -U"
                # stderr piped so wait_ready() can watch for tcpdump's own
                # "listening on <iface>" line, which it prints only once the
                # capture socket is actually open -- see wait_ready() docstring.
                p = host.popen(cmd.split(), stderr=subprocess.PIPE)
                self._host_procs.append(p)

            if self.cfg.get("also_capture_core_links", False):
                self._start_core_link_diagnostics(traffic_class, run_index)
        except Exception:
            # Stop whatever did manage to start (self._host_procs and/or
            # self._procs) before propagating, then re-raise so the caller
            # still sees the failure and can record it -- we only guarantee
            # no orphaned tcpdump, not that the failure is hidden.
            self.stop()
            raise

        canonical_file = out_dir / f"{traffic_class}_{run_index:03d}__endpoint_{self.canonical_endpoint}.pcap"
        return [str(canonical_file)]

    def wait_ready(self, timeout_sec: float = 2.0):
        """BUG FIX (review finding): start_targeted() previously returned as
        soon as host.popen() launched tcpdump, before tcpdump had actually
        opened its capture socket (which can take tens-to-hundreds of ms).
        Callers that started traffic generation immediately after
        start_targeted() (traffic/scheduler.py) could lose the flow's first
        packets -- SYNs included -- especially for short flows, since most
        generators only sleep for server readiness, not capture readiness.

        Blocks (per host process, up to timeout_sec each) until tcpdump
        prints its "listening on <iface>" line to stderr, which it emits
        only after the capture handle is open. Falls back to returning
        after timeout_sec if the line never appears (e.g. non-standard
        tcpdump build), so a stalled capture can't hang the whole run --
        the pre-existing race is still strictly better than that.
        """
        for p in self._host_procs:
            if p.stderr is None:
                continue
            deadline = time.time() + timeout_sec
            while True:
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                ready, _, _ = select.select([p.stderr], [], [], remaining)
                if not ready:
                    break  # timed out waiting for tcpdump to print anything
                line = p.stderr.readline()
                if not line:
                    break  # stderr closed (process exited early)
                if b"listening on" in line:
                    break

    def _start_core_link_diagnostics(self, traffic_class: str, run_index: int):
        """Optional, off by default. Diagnostic-only -- never fed to the
        feature extractor (enforced in pcap_feature_extractor.py)."""
        out_dir = self.output_root / traffic_class
        snaplen = self.cfg.get("snaplen", 96)
        for sw in self.net.switches:
            for intf in sw.intfList():
                if intf.name == "lo":
                    continue
                link = intf.link
                if link is None:
                    continue
                other = link.intf1 if link.intf2 == intf else link.intf2
                if other.node not in self.net.switches:
                    continue  # only core (switch-switch) links for diagnostics
                fname = out_dir / f"{traffic_class}_{run_index:03d}__core_{intf.name}.pcap"
                cmd = ["tcpdump", "-i", intf.name, "-s", str(snaplen), "-w", str(fname), "-U"]
                p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self._procs.append(p)

    def stop(self):
        # FIX (gap found in review): previously only self._procs (the
        # optional core-link diagnostic captures) were wait()'d and
        # force-killed on timeout -- self._host_procs (the PRIMARY
        # host-endpoint captures every single scheduled window actually
        # depends on) only got terminate() called with no follow-up. Over
        # a long automated run (traffic_config.yaml's `repeats` x 10
        # classes = dozens of windows), a tcpdump process that doesn't
        # respond to SIGTERM promptly would linger as an orphan holding the
        # host's interface, risking the NEXT window's capture on that same
        # host silently failing or producing an incomplete/locked file.
        # Now waited and force-killed on timeout, same as the diagnostic path.
        for p in self._host_procs:
            try:
                p.terminate()
            except Exception:
                pass
        for p in self._host_procs:
            try:
                p.wait(timeout=3)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

        for p in self._procs:
            p.terminate()
        for p in self._procs:
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
        self._host_procs = []
        self._procs = []

    # ------------------------------------------------------------------ #
    # Legacy path kept only for the diagnostic all-ports use case, e.g.
    # ad-hoc manual link inspection outside the scheduler. NOT used by
    # traffic/scheduler.py and NOT a source for the labeled dataset.
    # ------------------------------------------------------------------ #
    def start_all_ports_diagnostic(self, traffic_class: str, run_index: int):
        out_dir = self.output_root / traffic_class
        out_dir.mkdir(parents=True, exist_ok=True)
        snaplen = self.cfg.get("snaplen", 96)
        for sw in self.net.switches:
            for intf in sw.intfList():
                if intf.name == "lo":
                    continue
                fname = out_dir / f"{traffic_class}_{run_index:03d}__core_{intf.name}.pcap"
                cmd = ["tcpdump", "-i", intf.name, "-s", str(snaplen), "-w", str(fname), "-U"]
                p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self._procs.append(p)
