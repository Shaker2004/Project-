#!/usr/bin/env python3
"""
scheduler.py -- orchestrates the full traffic-generation experiment.

For each repeat (new seed):
  shuffle class order (seeded) -> for each class:
    1. allocate host pair (host_allocator, same seed)
    2. start packet capture (capture_manager)
    3. start the class's generator (generators.GENERATORS[class])
    4. sleep for window_seconds
    5. stop generator, stop capture
    6. append a row to results/logs/experiment_log.csv:
       run_id, class, seed, src_host, dst_host, start_ts, end_ts, pcap_files

Only one traffic class is active per window (spec requirement), but the
congestion injector runs independently in the background across the whole
experiment so captured traffic reflects realistic, non-stationary conditions.

Run inside Mininet context, on the lab machine:
    sudo python3 traffic/scheduler.py --topo-config config/topology_config.yaml \
                                       --traffic-config config/traffic_config.yaml
"""
import argparse
import csv
import random
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "topology"))
from host_allocator import HostAllocator  # noqa: E402
from generators import GENERATORS, stop_all  # noqa: E402
from congestion_injector import CongestionInjector  # noqa: E402
from host_lock import get_host_lock_manager  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "capture"))
from capture_manager import CaptureManager  # noqa: E402

from topo import build_network, wait_for_network_ready, load_config as load_topo_config  # noqa: E402


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def run_experiment(topo_config_path: str, traffic_config_path: str):
    topo_cfg = load_topo_config(topo_config_path)
    traffic_cfg = load_yaml(traffic_config_path)
    exp_cfg = traffic_cfg["experiment"]

    net, edges, host_to_switch = build_network(topo_cfg)
    net.build()
    net.start()
    wait_for_network_ready(net)

    allocator = HostAllocator(topo_config_path, traffic_config_path)
    # HOST-LOCK FIX: shared with CongestionInjector via the same singleton
    # accessor (see traffic/host_lock.py) so both sides coordinate through
    # one registry instead of two independent ones.
    lock_mgr = get_host_lock_manager()
    capture = CaptureManager(net, traffic_cfg, exp_cfg["output_root"])

    injector_cfg = dict(topo_cfg)
    injector_cfg["congestion_injection"]["_link_overrides_ref"] = topo_cfg.get("link_overrides", {})
    injector_cfg["congestion_injection"]["_default_link_bw_ref"] = topo_cfg.get(
        "default_link", {}).get("bandwidth_mbps", 100.0)
    injector = CongestionInjector(net, injector_cfg, seed=exp_cfg["base_seed"])
    injector.start()

    log_path = Path(exp_cfg["metadata_log"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists()
    log_file = open(log_path, "a", newline="")
    writer = csv.writer(log_file)
    if write_header:
        writer.writerow(["run_id", "class", "seed", "src_host", "dst_host",
                          "src_switch", "dst_switch", "start_ts", "end_ts",
                          "window_seconds", "pcap_prefix", "status", "error"])

    all_classes = traffic_cfg["classes"]
    class_names = [c["name"] for c in all_classes if c.get("enabled", True)]
    skipped = [c["name"] for c in all_classes if not c.get("enabled", True)]
    if skipped:
        print(f"\n{'='*60}\n"
              f"NOTICE: the following traffic classes are DISABLED in "
              f"config/traffic_config.yaml and will NOT be scheduled: "
              f"{', '.join(skipped)}\n"
              f"(most commonly: 'replay' is disabled by default until real "
              f".pcap files are placed in assets/replay_pcaps/ -- see "
              f"assets/README.md. Set enabled: true for that class once "
              f"real captures are supplied.)\n{'='*60}\n")
    if not class_names:
        raise RuntimeError("No traffic classes are enabled in "
                            "config/traffic_config.yaml -- nothing to schedule.")
    class_params = {c["name"]: c for c in traffic_cfg["classes"]}
    run_counters = {c: 0 for c in class_names}

    try:
        for repeat in range(exp_cfg["repeats"]):
            seed = exp_cfg["base_seed"] + repeat
            rng = random.Random(seed)
            order = class_names[:]
            rng.shuffle(order)

            for cls in order:
                run_counters[cls] += 1
                run_idx = run_counters[cls]
                pairs = allocator.allocate_all(seed)
                src_name, dst_name = pairs[cls]
                src, dst = net.get(src_name), net.get(dst_name)

                # BUG FIX (partial capture-start leak): start_targeted()
                # itself now guarantees no orphaned tcpdump on a partial
                # failure (see capture_manager.py), but that call still
                # happens before this window's try/finally below. Catch a
                # failure here too so it's recorded as a failed run --
                # exactly like a generator failure -- instead of propagating
                # out of the loop and aborting the rest of the experiment.
                # capture.stop() is safe to call even if nothing (or
                # nothing further) was left running.
                try:
                    pcap_files = capture.start_targeted(cls, run_idx, src, dst)
                    # BUG FIX (review finding): start_targeted() only launches
                    # tcpdump, it doesn't wait for the capture socket to be
                    # open. Without this, generators that start (near-)
                    # immediately could beat tcpdump's own startup, dropping the
                    # flow's first packets -- worst for short flows.
                    capture.wait_ready()
                except Exception as e:
                    start_ts = end_ts = time.time()
                    capture.stop()
                    print(f"[scheduler] class={cls} run={run_idx} capture start error: {e} "
                          f"-- marking this run as FAILED in {log_path}")
                    writer.writerow([f"{cls}_{run_idx:03d}", cls, seed, src_name, dst_name,
                                      host_to_switch[src_name], host_to_switch[dst_name],
                                      start_ts, end_ts, exp_cfg["window_seconds"],
                                      f"{cls}_{run_idx:03d}", "failed",
                                      f"capture_start_error: {type(e).__name__}: {e}"])
                    log_file.flush()
                    time.sleep(exp_cfg["gap_seconds"])
                    continue
                start_ts = time.time()

                params = class_params[cls]
                workdir = f"/tmp/sdn_traffic_run/{cls}_{run_idx}"
                Path(workdir).mkdir(parents=True, exist_ok=True)
                procs = []
                # BUG FIX (review finding): a generator exception used to be
                # printed and swallowed, then the run fell through to
                # capture.stop() and an experiment_log.csv row identical in
                # shape to a successful run -- nothing downstream (dataset
                # builder, feature extractor) could tell a failed/empty
                # capture window from a real one. Now the outcome is tracked
                # explicitly and written into the log so failed runs can be
                # filtered out of the dataset instead of silently poisoning it.
                run_status = "ok"
                run_error = ""
                # BUG FIX (real gap found in independent audit): `procs` used
                # to be whatever GENERATORS[cls](...) RETURNED -- but if the
                # generator raised partway through (after starting one
                # process, before the call finished), the assignment never
                # completed and `procs` stayed [], so stop_all() below never
                # saw the already-started, now-orphaned process. Declaring
                # `procs` here and passing it BY REFERENCE into the
                # generator (which now appends to it as soon as each Popen
                # succeeds, see traffic/generators.py's module docstring)
                # means this outer `procs` always reflects reality even if
                # the generator raises before returning.
                # HOST-LOCK FIX: hold src/dst for the whole generator call so
                # CongestionInjector's background threads can't cmd()/popen()
                # on the same Host objects while this window's flow is
                # running. The scheduler is the sole (Main-thread) driver of
                # src/dst, so contention here is rare and short-lived
                # (injector setup is ~0.3-1s); if it does happen, we still
                # proceed with the run rather than drop a whole class window
                # over a sub-second timing collision -- the outcome is noted
                # in run_error instead of aborting the run.
                host_names = [src.name, dst.name]
                with lock_mgr.acquire(host_names, timeout=1.0) as locked:
                    if not locked:
                        run_error = "host_lock_contended: proceeding without exclusive host lock"
                        print(f"[scheduler] class={cls} run={run_idx} could not acquire "
                              f"exclusive host lock for {host_names} within timeout -- "
                              f"proceeding anyway")
                    try:
                        GENERATORS[cls](src, dst, params, exp_cfg["window_seconds"],
                                         seed, workdir, procs)
                        time.sleep(exp_cfg["window_seconds"])
                    except Exception as e:
                        run_status = "failed"
                        run_error = f"{type(e).__name__}: {e}"
                        print(f"[scheduler] class={cls} run={run_idx} generator error: {e} "
                              f"-- marking this run as FAILED in {log_path}")
                    finally:
                        stop_all(procs)
                        capture.stop()
                        end_ts = time.time()

                writer.writerow([f"{cls}_{run_idx:03d}", cls, seed, src_name, dst_name,
                                  host_to_switch[src_name], host_to_switch[dst_name],
                                  start_ts, end_ts, exp_cfg["window_seconds"],
                                  f"{cls}_{run_idx:03d}", run_status, run_error])
                log_file.flush()

                time.sleep(exp_cfg["gap_seconds"])
    finally:
        injector.stop()
        log_file.close()
        net.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--topo-config", default="config/topology_config.yaml")
    parser.add_argument("--traffic-config", default="config/traffic_config.yaml")
    args = parser.parse_args()
    run_experiment(args.topo_config, args.traffic_config)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
