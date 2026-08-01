#!/usr/bin/env python3
"""
topo.py -- 12-switch / 24-host resilient mesh topology for the SDN RL platform.

Design (see docs/topology_design.md for full rationale):
  * Inter-switch graph = circulant graph C12(1,3): a ring (step 1) plus
    chords (step 3) applied every other node. Every switch ends up with
    degree 3, the graph is biconnected (no articulation points) and
    3-edge-connected in most of the ring except where noted -- see
    analysis/graph_analysis.py for the exact computed connectivity.
  * 2 hosts per switch -> 24 hosts total.
  * All link parameters (bandwidth/delay/jitter/loss/queue) are loaded from
    config/topology_config.yaml via TCLink, with explicit heterogeneous
    overrides so shortest-hop paths are not always the best-quality paths.

Run standalone against a running Ryu controller:
    sudo python3 topology/topo.py --config config/topology_config.yaml
"""
import argparse
import sys
import time
from pathlib import Path

import yaml

from mininet.net import Mininet
from mininet.node import RemoteController, OVSKernelSwitch
from mininet.link import TCLink
from mininet.cli import CLI
from mininet.log import setLevel, info

sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph_utils import build_circulant_edges  # noqa: E402


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def link_params_for(cfg: dict, s_i: int, s_j: int) -> dict:
    """Resolve link params for switch pair, applying overrides if present
    (checked both orderings since config keys are 'sX-sY' with X<Y by convention).
    """
    default = cfg["default_link"]
    overrides = cfg.get("link_overrides", {}) or {}
    key_a = f"s{s_i}-s{s_j}"
    key_b = f"s{s_j}-s{s_i}"
    params = overrides.get(key_a) or overrides.get(key_b) or default
    return {
        "bw": params["bandwidth_mbps"],
        "delay": f'{params["delay_ms"]}ms',
        "jitter": f'{params["jitter_ms"]}ms',
        "loss": params["loss_percent"],
        "max_queue_size": params["queue_size_packets"],
        "use_htb": True,
    }


def host_link_params(cfg: dict) -> dict:
    h = cfg["host_link"]
    return {
        "bw": h["bandwidth_mbps"],
        "delay": f'{h["delay_ms"]}ms',
        "jitter": f'{h["jitter_ms"]}ms',
        "loss": h["loss_percent"],
        "max_queue_size": h["queue_size_packets"],
        "use_htb": True,
    }


def build_network(cfg: dict, controller_ip: str = None, controller_port: int = None):
    net_cfg = cfg["network"]
    num_switches = net_cfg["num_switches"]
    hosts_per_switch = net_cfg["hosts_per_switch"]
    sl = cfg["switch_links"]

    c_ip = controller_ip or net_cfg["controller"]["ip"]
    c_port = controller_port or net_cfg["controller"]["port"]

    net = Mininet(controller=None, link=TCLink, switch=OVSKernelSwitch,
                   autoSetMacs=True, build=False)

    info(f"*** Adding remote Ryu controller at {c_ip}:{c_port}\n")
    net.addController("c0", controller=RemoteController, ip=c_ip, port=c_port)

    info("*** Adding switches\n")
    switches = {}
    for i in range(1, num_switches + 1):
        switches[i] = net.addSwitch(f"s{i}", protocols=net_cfg["controller"]["protocol"],
                                     failMode="secure")

    info("*** Adding hosts\n")
    hlp = host_link_params(cfg)
    host_num = 1
    host_to_switch = {}
    for i in range(1, num_switches + 1):
        for _ in range(hosts_per_switch):
            h = net.addHost(f"h{host_num}", ip=f"10.0.0.{host_num}/24")
            net.addLink(h, switches[i], **hlp)
            host_to_switch[f"h{host_num}"] = f"s{i}"
            host_num += 1

    info("*** Adding inter-switch links (circulant mesh)\n")
    edges = build_circulant_edges(num_switches, sl["ring_step"], sl["chord_step"],
                                   sl["chord_stride"])
    for (i, j) in edges:
        params = link_params_for(cfg, i, j)
        net.addLink(switches[i], switches[j], **params)
        info(f"    s{i}-s{j}: bw={params['bw']}Mbps delay={params['delay']} "
             f"loss={params['loss']}% queue={params['max_queue_size']}\n")

    return net, edges, host_to_switch


def wait_for_network_ready(net, timeout_sec=30, poll_interval_sec=0.5,
                            lldp_grace_sec=8):
    """Block until the network is actually usable for traffic generation.

    Two conditions are checked, in order:
      1. Every switch in `net.switches` reports connected() == True, i.e.
         it has completed its OpenFlow handshake with the Ryu controller.
         This is polled instead of assumed, since switches connect at
         slightly different times after net.start().
      2. Once all switches are connected, wait `lldp_grace_sec` more
         seconds so Ryu's LLDP-based topology discovery (and any initial
         flow installs it triggers) has time to converge, since the
         controller can be connected to every switch and still not yet
         know the full topology graph.

    Raises:
        RuntimeError: if not all switches connect within timeout_sec,
        naming exactly which switch(es) never connected -- e.g. because
        ryu-manager isn't running or isn't reachable.
    """
    info(f"*** Waiting for {len(net.switches)} switch(es) to connect to the "
         f"controller (timeout={timeout_sec}s)...\n")
    deadline = time.time() + timeout_sec
    pending = list(net.switches)
    while True:
        pending = [sw for sw in pending if not sw.connected()]
        if not pending:
            break
        if time.time() >= deadline:
            names = ", ".join(sw.name for sw in pending)
            raise RuntimeError(
                f"Network not ready after {timeout_sec}s: switch(es) "
                f"[{names}] never connected to the controller -- check "
                f"that ryu-manager is running and reachable."
            )
        time.sleep(poll_interval_sec)

    info(f"*** All switches connected. Waiting {lldp_grace_sec}s for LLDP "
         f"topology discovery to settle...\n")
    if lldp_grace_sec > 0:
        time.sleep(lldp_grace_sec)
    info("*** Network ready.\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/topology_config.yaml")
    parser.add_argument("--controller-ip", default=None)
    parser.add_argument("--controller-port", type=int, default=None)
    parser.add_argument("--no-cli", action="store_true",
                         help="build and pingall then exit, no interactive CLI")
    args = parser.parse_args()

    setLevel("info")
    cfg = load_config(args.config)
    net, edges, host_to_switch = build_network(cfg, args.controller_ip, args.controller_port)

    net.build()
    net.start()

    try:
        info(f"*** Topology up: {len(net.switches)} switches, {len(net.hosts)} hosts, "
             f"{len(edges)} inter-switch links\n")

        wait_for_network_ready(net)

        if args.no_cli:
            info("*** Running pingall for connectivity smoke test\n")
            net.pingAll()
        else:
            CLI(net)
    finally:
        net.stop()


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
