#!/usr/bin/env python3
"""
generators.py -- one function per traffic class. Each function takes Mininet
Host objects (from a running net, so it must be imported/run inside the
Mininet context, e.g. from scheduler.py), a params dict from
traffic_config.yaml, and a CALLER-OWNED `procs` list that it appends every
Popen handle to AS SOON AS each one is started (also returned, for
convenience, but the append-as-you-go list is what actually matters).

FIX (real gap found in independent audit): previously each function built
its OWN local `procs` list and only returned it at the very end. If a
generator raised partway through -- e.g. after starting a server process but
before the client popen() call succeeded -- the exception unwound the
function without ever returning that local list, so the caller
(traffic/scheduler.py's run_experiment(), which only had `procs = []` until
the assignment `procs = GENERATORS[cls](...)` completed) never learned about
the already-started process and couldn't pass it to stop_all() in its
`finally` block. That orphaned Mininet host process (e.g. a python
http.server or vsftpd instance) would keep running past the end of that
scheduled window, potentially colliding with a later run on the same host
(port conflicts, unintended background load polluting later captures).
Passing the list in by reference and appending immediately after every
successful popen() means the caller always has visibility into whatever
actually started, even if the function raises moments later -- see
traffic/scheduler.py's run_experiment() and tests/test_generator_partial_failure_cleanup.py.

Design note: these wrap real Linux tools via host.popen()/host.cmd() -- they
do not reimplement traffic generation, they orchestrate the tools required by
the spec (Section "Traffic Classes"). Some tools (vsftpd, sshd, dnsmasq, sipp)
require the corresponding package installed in the Mininet host's rootfs
(Mininet hosts share the base OS by default, so `apt install vsftpd sipp
dnsmasq openssh-server d-itg` on the lab machine before running experiments).
Where a system daemon needs per-host config (vsftpd, sshd), we generate a
minimal per-host config file at runtime rather than assuming a global one,
since Mininet hosts share the filesystem but must bind to host-local
interfaces.

CRITICAL FIX (execution-blocking bug found in review): Mininet's
Node.popen() splits a SINGLE STRING argument with plain Python .split()
(whitespace only, NOT shell-aware) unless shell=True is passed -- it does
NOT go through a real shell by default. Every call below that relies on
bash -c '...' wrapping, embedded quotes (e.g. lftp's -e "...", sshd's -o
'...'), or shell redirects (2>logfile) was previously silently broken:
naive .split() shreds quoted groups into separate malformed argv tokens
and passes redirect operators as literal positional arguments instead of
interpreting them. This would make roughly 8 of the 10 traffic-generator
functions fail to actually generate the intended traffic (the process
would still spawn, just running the wrong command with mangled arguments,
often failing silently). Fixed by adding shell=True to every popen() call
that needs real shell semantics (Mininet's popen() supports this kwarg,
passing the string to an actual shell instead of naive-splitting it);
left as plain strings only for the calls with simple space-separated
arguments and no quoting/redirection needs, where naive split is correct.
"""
import os
import random
import subprocess
import time
from pathlib import Path


def _ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Seeded, reproducible client-loop driver.
#
# FIX (real gap found in independent audit): gen_http/gen_https/gen_dns
# previously drove their randomized request timing/target-choice with plain
# shell `shuf` (no seed support at all) and `awk 'BEGIN{srand(); ...}'`
# (unseeded -- srand() with no argument seeds from the current time/PID,
# re-seeded fresh on EVERY loop iteration since the whole awk BEGIN block
# re-runs each time). The `seed` parameter threaded in from
# traffic/scheduler.py's per-run seed was accepted by these functions but
# never actually reached the randomness that controls request timing or
# path/domain choice -- so two runs with the same seed produced different
# request timing and different pcaps, breaking reproducibility despite the
# logged seed implying otherwise. gen_ssh accepts `seed` too but has no
# stochastic behavior at all (fixed `sleep 3`), so there was nothing to wire
# up there -- noted at that call site instead of silently doing nothing.
#
# Fix: pre-generate the full sequence of (choice, sleep_interval) pairs in
# Python using `random.Random(seed)` -- a real, process-independent,
# cross-run-reproducible PRNG -- sized with margin to outlast the
# experiment window, write it to a plain text file, and have the shell loop
# consume it line-by-line (looping back to the start if it ever runs out,
# purely as a safety margin). The choice/sleep-interval SEQUENCE is now
# fully determined by `seed`, not by wall-clock time inside the Mininet
# host's shell.
# --------------------------------------------------------------------------- #
def _write_seeded_sequence(path: str, seed: int, choices: list, interval_lo: float,
                            interval_hi: float, window_sec: float, margin: float = 3.0):
    rng = random.Random(seed)
    n_events = max(20, int((window_sec * margin) / max(interval_lo, 0.05)) + 5)
    with open(path, "w") as f:
        for _ in range(n_events):
            choice = rng.choice(choices)
            interval = interval_lo + rng.random() * (interval_hi - interval_lo)
            f.write(f"{choice} {interval:.4f}\n")


# --------------------------------------------------------------------------- #
# 1. HTTP
# --------------------------------------------------------------------------- #
def gen_http(src, dst, params, duration_sec, seed, workdir, procs):
    port = params["port"]
    _ensure_dir(f"{workdir}/http_srv")
    for name, size_kb in [("index.html", 5), ("data.json", 40), ("large.jpg", 900)]:
        dst.cmd(f"head -c {size_kb * 1024} /dev/urandom > {workdir}/http_srv/{name}")
    procs.append(dst.popen(f"python3 -m http.server {port} --directory {workdir}/http_srv"))
    time.sleep(0.5)
    lo, hi = params["request_interval_sec"]
    paths = [p.lstrip("/") for p in params["request_paths"]]
    seq_path = f"{workdir}/http_client_seq.txt"
    _write_seeded_sequence(seq_path, seed, paths, lo, hi, duration_sec)
    client_proc = src.popen(
        "bash -c 'while true; do while read -r reqpath slp; do "
        f"curl -s -o /dev/null http://{dst.IP()}:{port}/$reqpath; "
        f"sleep $slp; done < {seq_path}; done'",
        shell=True
    )
    procs.append(client_proc)
    return procs


# --------------------------------------------------------------------------- #
# 2. HTTPS (self-signed TLS on top of the same python http.server pattern)
# --------------------------------------------------------------------------- #
def gen_https(src, dst, params, duration_sec, seed, workdir, procs):
    port = params["port"]
    _ensure_dir(f"{workdir}/https_srv")
    dst.cmd(f"openssl req -x509 -newkey rsa:2048 -keyout {workdir}/https_srv/key.pem "
            f"-out {workdir}/https_srv/cert.pem -days 1 -nodes -subj '/CN=lab' 2>/dev/null")
    dst.cmd(f"head -c 20480 /dev/urandom > {workdir}/https_srv/data.bin")
    server_script = f"""
import http.server, ssl, os
os.chdir("{workdir}/https_srv")
httpd = http.server.HTTPServer(('0.0.0.0', {port}), http.server.SimpleHTTPRequestHandler)
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
ctx.load_cert_chain('cert.pem', 'key.pem')
httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
httpd.serve_forever()
"""
    script_path = f"{workdir}/https_srv/serve.py"
    with open(script_path, "w") as f:
        f.write(server_script)
    procs.append(dst.popen(f"python3 {script_path}"))
    time.sleep(0.5)
    lo, hi = params["request_interval_sec"]
    seq_path = f"{workdir}/https_client_seq.txt"
    _write_seeded_sequence(seq_path, seed, ["data.bin"], lo, hi, duration_sec)
    procs.append(src.popen(
        "bash -c 'while true; do while read -r _target slp; do "
        f"curl -sk -o /dev/null https://{dst.IP()}:{port}/data.bin; "
        f"sleep $slp; done < {seq_path}; done'",
        shell=True))
    return procs


# --------------------------------------------------------------------------- #
# 3. Video streaming (ffmpeg -> RTP/UDP)
# --------------------------------------------------------------------------- #
def gen_video(src, dst, params, duration_sec, seed, workdir, procs):
    port = params["port"]
    bitrate = random.Random(seed).randint(*params["bitrate_kbps"])
    src_file = params["source_file"]
    if not os.path.exists(src_file):
        # FIX (gap found in review): previously this wasn't checked, so a
        # missing source_file would only surface as a cryptic ffmpeg error
        # buried inside {workdir}/ffmpeg_send.log from a background
        # process -- nothing raised to the caller, easy to miss entirely.
        # gen_replay already failed loudly and clearly for the equivalent
        # missing-asset case; this brings gen_video in line with that.
        raise FileNotFoundError(
            f"Video source file not found: {src_file}. See assets/README.md "
            f"for how to generate/obtain one before running the video traffic class."
        )
    sdp_path = f"{workdir}/video_recv.sdp"
    with open(sdp_path, "w") as f:
        f.write(f"v=0\no=- 0 0 IN IP4 {dst.IP()}\ns=lab\nc=IN IP4 {dst.IP()}\n"
                f"t=0 0\nm=video {port} RTP/AVP 96\na=rtpmap:96 H264/90000\n")
    procs.append(dst.popen(
        f"ffmpeg -y -protocol_whitelist file,udp,rtp -i {sdp_path} "
        f"-f null - 2>{workdir}/ffmpeg_recv.log", shell=True))
    time.sleep(0.5)
    procs.append(src.popen(
        f"ffmpeg -re -i {src_file} -an -c:v libx264 -b:v {bitrate}k -f rtp "
        f"rtp://{dst.IP()}:{port} 2>{workdir}/ffmpeg_send.log", shell=True))
    return procs


# --------------------------------------------------------------------------- #
# 4. VoIP (SIPp UAC/UAS)
# --------------------------------------------------------------------------- #
def gen_voip(src, dst, params, duration_sec, seed, workdir, procs):
    sip_port = params["sip_port"]
    rate = params["call_rate_per_sec"]
    procs.append(dst.popen(f"sipp -sn uas -p {sip_port} -bg"))
    time.sleep(0.5)
    calls = max(1, int(duration_sec * rate))
    procs.append(src.popen(
        f"sipp -sn uac {dst.IP()}:{sip_port} -r {rate} -m {calls} "
        f"-l {rate * 2} -trace_err -bg"))
    return procs


# --------------------------------------------------------------------------- #
# 5. FTP (vsftpd server, lftp client)
# --------------------------------------------------------------------------- #
def gen_ftp(src, dst, params, duration_sec, seed, workdir, procs):
    port = params["port"]
    _ensure_dir(f"{workdir}/ftp_root")
    for size_mb in params["file_sizes_mb"]:
        fname = f"{workdir}/ftp_root/file_{size_mb}MB.bin"
        if not os.path.exists(fname):
            dst.cmd(f"head -c {size_mb * 1024 * 1024} /dev/urandom > {fname}")
    conf_path = f"{workdir}/vsftpd_{dst.name}.conf"
    with open(conf_path, "w") as f:
        f.write(f"listen=YES\nlisten_port={port}\nanonymous_enable=YES\n"
                f"anon_root={workdir}/ftp_root\nwrite_enable=NO\n"
                f"pasv_enable=YES\npasv_min_port=30000\npasv_max_port=30100\n")
    procs.append(dst.popen(f"vsftpd {conf_path}"))
    time.sleep(0.5)
    rng = random.Random(seed)
    size = rng.choice(params["file_sizes_mb"])
    procs.append(src.popen(
        f"lftp -p {port} -e \"get file_{size}MB.bin -o /tmp/dl_{seed}.bin; quit\" "
        f"ftp://anonymous:@{dst.IP()}", shell=True))
    return procs


# --------------------------------------------------------------------------- #
# 6. DNS (dnsmasq authoritative test server, dig/nslookup client)
# --------------------------------------------------------------------------- #
def gen_dns(src, dst, params, duration_sec, seed, workdir, procs):
    port = params["port"]
    conf_path = f"{workdir}/dnsmasq_{dst.name}.conf"
    with open(conf_path, "w") as f:
        f.write(f"port={port}\nno-resolv\nno-hosts\n")
        for i, dom in enumerate(params["domains"], start=1):
            f.write(f"address=/{dom}/10.0.0.{i}\n")
    procs.append(dst.popen(f"dnsmasq -C {conf_path} -k --user=root"))
    time.sleep(0.5)
    lo, hi = params["query_interval_sec"]
    seq_path = f"{workdir}/dns_client_seq.txt"
    _write_seeded_sequence(seq_path, seed, params["domains"], lo, hi, duration_sec)
    procs.append(src.popen(
        "bash -c 'while true; do while read -r dom slp; do "
        f"dig @{dst.IP()} -p {port} $dom +short >/dev/null; "
        f"sleep $slp; done < {seq_path}; done'", shell=True))
    return procs


# --------------------------------------------------------------------------- #
# 7. SSH (interactive-style command bursts, not bulk transfer)
# --------------------------------------------------------------------------- #
def gen_ssh(src, dst, params, duration_sec, seed, workdir, procs):
    # NOTE (raised in independent audit): `seed` is accepted for interface
    # consistency with the other generators but is intentionally unused --
    # unlike http/https/dns (fixed as part of the same audit, see
    # _write_seeded_sequence above), this generator has no stochastic
    # request timing or target choice (fixed `sleep 3` between command
    # bursts, single fixed remote command), so there is no randomness here
    # that a seed could or should control. This is a real
    # interface-consistency gap the audit correctly flagged, not a
    # reproducibility bug: reruns of this generator are already
    # deterministic in timing without needing a seed.
    port = params["port"]
    keydir = f"{workdir}/ssh_{dst.name}"
    _ensure_dir(keydir)
    host_key_path = f"{keydir}/ssh_host_rsa_key"
    # FIX (real gap found in review): previously used
    # `ssh-keygen -A -f {keydir}` then referenced
    # `{keydir}/etc/ssh/ssh_host_rsa_key` -- this relies on -A treating -f
    # as a PREFIX to the default /etc/ssh/... path, which is real OpenSSH
    # behavior but version-dependent and easy to get subtly wrong (wrong
    # OpenSSH version, wrong assumed layout -> sshd fails to start with a
    # confusing "Could not load host key" error, or silently uses a
    # different key than the one referenced below). Replaced with
    # generating exactly ONE key type at an EXPLICIT path this code fully
    # controls and references identically in both commands below --
    # removes the whole class of prefix-semantics ambiguity.
    dst.cmd(f"rm -f {host_key_path} {host_key_path}.pub")
    dst.cmd(f"ssh-keygen -t rsa -b 2048 -f {host_key_path} -N '' -q")
    key_check = dst.cmd(f"test -f {host_key_path} && echo EXISTS || echo MISSING").strip()
    if "MISSING" in key_check:
        raise RuntimeError(
            f"ssh-keygen did not produce a host key at {host_key_path} on "
            f"{dst.name} -- is the openssh-client package (which provides "
            f"ssh-keygen) installed on the Mininet host image? sshd would "
            f"otherwise fail to start with a confusing error instead of this "
            f"clear one."
        )
    # BUG FIX (review finding #6): PasswordAuthentication was enabled server
    # side but no actual password was ever set for root, and the client
    # never supplied one (no sshpass, no authorized_keys, and popen() runs
    # the client with no TTY so an interactive password prompt can't even
    # be answered). In practice every "SSH session" was just a TCP
    # handshake immediately followed by a failed-auth disconnect, repeating
    # every 3s forever -- not the sustained interactive-shell traffic the
    # ssh traffic class is supposed to represent, which silently poisons
    # any classifier trained on this as "ssh" traffic with what's actually
    # an auth-failure pattern. Switch to real key-based auth: generate a
    # dedicated client keypair and an AuthorizedKeysFile scoped to this
    # experiment's workdir (Mininet hosts share the real filesystem, so we
    # deliberately do NOT touch the actual /root/.ssh on the lab machine).
    client_key_path = f"{keydir}/ssh_client_key"
    authorized_keys_path = f"{keydir}/authorized_keys"
    src.cmd(f"rm -f {client_key_path} {client_key_path}.pub")
    src.cmd(f"ssh-keygen -t rsa -b 2048 -f {client_key_path} -N '' -q")
    client_key_check = src.cmd(
        f"test -f {client_key_path} && echo EXISTS || echo MISSING").strip()
    if "MISSING" in client_key_check:
        raise RuntimeError(
            f"ssh-keygen did not produce a client key at {client_key_path} "
            f"on {src.name} -- is openssh-client installed?"
        )
    dst.cmd(f"cp {client_key_path}.pub {authorized_keys_path}")
    dst.cmd(f"chmod 600 {authorized_keys_path}")

    procs.append(dst.popen(
        f"/usr/sbin/sshd -D -p {port} -o 'HostKey {host_key_path}' "
        f"-o 'PermitRootLogin yes' -o 'PasswordAuthentication no' "
        f"-o 'PubkeyAuthentication yes' "
        f"-o 'AuthorizedKeysFile {authorized_keys_path}'", shell=True))
    time.sleep(0.5)
    client_proc = src.popen(
        "bash -c 'while true; do "
        f"ssh -i {client_key_path} -o StrictHostKeyChecking=no -o BatchMode=yes "
        f"-p {port} root@{dst.IP()} \"uptime; ls /tmp\" 2>/dev/null; sleep 3; done'",
        shell=True)
    procs.append(client_proc)
    return procs


# --------------------------------------------------------------------------- #
# 8/9. Bulk TCP / Bulk UDP (iperf3)
# --------------------------------------------------------------------------- #
def gen_bulk_tcp(src, dst, params, duration_sec, seed, workdir, procs):
    port = params["port"]
    procs.append(dst.popen(f"iperf3 -s -p {port}"))
    time.sleep(0.5)
    procs.append(src.popen(
        f"iperf3 -c {dst.IP()} -p {port} -t {duration_sec} "
        f"-P {params['parallel_streams']}"))
    return procs


def gen_bulk_udp(src, dst, params, duration_sec, seed, workdir, procs):
    port = params["port"]
    procs.append(dst.popen(f"iperf3 -s -p {port}"))
    time.sleep(0.5)
    procs.append(src.popen(
        f"iperf3 -c {dst.IP()} -p {port} -u -b {params['target_bandwidth_mbps']}M "
        f"-t {duration_sec}"))
    return procs


# --------------------------------------------------------------------------- #
# 10. Replay traffic (tcpreplay of real captured pcaps)
# --------------------------------------------------------------------------- #
def gen_replay(src, dst, params, duration_sec, seed, workdir, procs):
    pcap_dir = Path(params["source_pcap_dir"])
    pcaps = sorted(pcap_dir.glob("*.pcap")) if pcap_dir.exists() else []
    if not pcaps:
        raise FileNotFoundError(
            f"No pcaps found in {pcap_dir}. Populate assets/replay_pcaps/ with "
            f"real-world captures (e.g. a public dataset) before running the "
            f"replay class."
        )
    chosen = random.Random(seed).choice(pcaps)
    procs.append(src.popen(
        f"tcpreplay --intf1={src.defaultIntf().name} "
        f"--multiplier={params['speed_multiplier']} {chosen}"))
    return procs


GENERATORS = {
    "http": gen_http,
    "https": gen_https,
    "video": gen_video,
    "voip": gen_voip,
    "ftp": gen_ftp,
    "dns": gen_dns,
    "ssh": gen_ssh,
    "bulk_tcp": gen_bulk_tcp,
    "bulk_udp": gen_bulk_udp,
    "replay": gen_replay,
}


def stop_all(procs):
    for p in procs:
        try:
            p.terminate()
        except (ProcessLookupError, OSError):
            pass
    for p in procs:
        # FIX (traffic/generators.stop_all cleanup-path bug): not every
        # process handle passed in here is guaranteed to implement wait()
        # -- subprocess.Popen does, but a lighter-weight/fake handle (e.g.
        # in tests, or a future generator using a different process
        # wrapper) may only expose terminate()/kill(). Calling p.wait()
        # unconditionally raised AttributeError on such a handle, which
        # propagated straight out of stop_all() and aborted THIS loop mid-
        # way -- every remaining process in procs after the offending one
        # never got kill()ed or even wait()ed on, leaking whatever they
        # held. wait() is now treated as optional: handles that lack it
        # skip straight to kill() (we can't confirm a graceful terminate()
        # succeeded without wait(), so the safer assumption is to force
        # it), and any error handling a single process's cleanup can raise
        # is caught and logged instead of ever breaking out of this loop.
        wait_fn = getattr(p, "wait", None)
        if wait_fn is None:
            try:
                p.kill()
            except (ProcessLookupError, OSError):
                pass
            except Exception as e:
                print(f"[stop_all] WARNING: process pid={getattr(p, 'pid', '?')} "
                      f"args={getattr(p, 'args', '?')} has no wait() and kill() "
                      f"itself raised {type(e).__name__}: {e} -- cleanup for this "
                      f"process is incomplete, continuing with the rest of procs.")
            continue
        try:
            wait_fn(timeout=0.5)
        except subprocess.TimeoutExpired:
            try:
                p.kill()
            except (ProcessLookupError, OSError):
                pass
            try:
                wait_fn(timeout=2.0)
            except subprocess.TimeoutExpired:
                # SIGTERM+SIGKILL+wait(timeout=2.0) all failed to reap this
                # process. This is NOT resolved here -- there is no
                # userspace action left to take. We only report it, loudly
                # and with enough identity to find it, instead of silently
                # continuing as if cleanup succeeded.
                print(f"[stop_all] WARNING: process pid={getattr(p, 'pid', '?')} "
                      f"args={getattr(p, 'args', '?')} did not exit or could "
                      f"not be reaped after SIGTERM+SIGKILL -- needs manual "
                      f"investigation (e.g. `ps -eo pid,stat,cmd | grep "
                      f"{getattr(p, 'pid', '?')}`)")
        except Exception as e:
            # Any other unexpected error from a handle's wait() (e.g. a
            # fake/partial handle raising something other than
            # TimeoutExpired) must not abort cleanup for the REST of procs
            # either -- log and move on, same principle as the missing-
            # wait() branch above.
            print(f"[stop_all] WARNING: process pid={getattr(p, 'pid', '?')} "
                  f"args={getattr(p, 'args', '?')} wait() raised unexpected "
                  f"{type(e).__name__}: {e} -- attempting kill() and moving on.")
            try:
                p.kill()
            except Exception:
                pass
