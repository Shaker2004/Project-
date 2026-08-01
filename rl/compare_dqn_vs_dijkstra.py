#!/usr/bin/env python3
"""
compare_dqn_vs_dijkstra.py -- offline, paired A/B comparison between the
trained Double-DQN routing policy and a pure, delay-weighted Dijkstra baseline,
run on the SAME simulated traffic/congestion trajectory so the two policies
are judged on identical conditions (not on two different random networks).

WHY "PAIRED" AND HOW FAIRNESS IS GUARANTEED
--------------------------------------------
rl/path_precompute.py ranks each switch-pair's k candidate paths with
`nx.shortest_simple_paths` under `ranking_weight: delay_ms`
(config/rl_config.yaml -- FIX: baseline/live-routing methodology
mismatch, was "hop_count", which silently diverged from the live
controller's own delay-weighted shortest_path() in
ryu_app/stats_and_forwarding.py), so candidate index 0 is ALWAYS the
real, delay-weighted Dijkstra path -- the same path the live controller
would install. The Dijkstra "policy" below is therefore simply
`action = 0` every step -- no separate shortest-path implementation is
needed, we reuse the exact same candidate list the DQN sees.

Two separate SDNRoutingEnv instances are created (one per policy) instead of
sharing one, then stepped in lockstep with the SAME seed per episode. This
matters because:
  - env.reset(seed=...) reseeds the FLOW-ARRIVAL rng (src/dst/class/
    confidence draws) deterministically -> both envs see the identical
    sequence of flows to route.
  - LinkStateSimulator's congestion injection (rl/link_state_simulator.py:
    _maybe_trigger_bottleneck) draws from its own rng but NEVER reads the
    chosen path -- background bottleneck events are exogenous, independent
    of routing decisions. route_flow() (which DOES depend on the chosen
    path) never touches that rng. So both envs' simulators consume an
    identical draw sequence step-for-step regardless of which path each
    policy picked, keeping "background congestion" perfectly synced across
    the two runs for every episode without any special-case resetting.
The only thing that legitimately differs between the two envs over time is
each link's utilization (from route_flow), which is exactly the effect of
the routing decisions being compared -- that's the point of the experiment,
not a confound.

Usage:
    python3 rl/compare_dqn_vs_dijkstra.py
    python3 rl/compare_dqn_vs_dijkstra.py --episodes 100 --model-prefix results/models_rl/dqn_ep150
    python3 rl/compare_dqn_vs_dijkstra.py --episodes 30 --no-plot
"""
import argparse
import csv
import glob
import re
import statistics
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env import SDNRoutingEnv
from dqn_agent import DoubleDQNAgent


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def latest_checkpoint(checkpoint_dir: str) -> str:
    """Auto-picks the highest-episode-number checkpoint prefix, e.g.
    results/models_rl/dqn_ep150 out of dqn_ep50/dqn_ep100/dqn_ep150."""
    online_files = glob.glob(str(Path(checkpoint_dir) / "dqn_ep*_online.npz"))
    if not online_files:
        raise FileNotFoundError(
            f"No checkpoints found in {checkpoint_dir} -- run rl/train_dqn.py first, "
            f"or pass --model-prefix explicitly."
        )
    def ep_num(fp):
        m = re.search(r"dqn_ep(\d+)_online\.npz$", fp)
        return int(m.group(1)) if m else -1
    best = max(online_files, key=ep_num)
    return best[:-len("_online.npz")]


def run_paired_episode(env_dqn, env_dij, agent, seed, steps_per_episode):
    """Steps both envs in lockstep for one episode; returns a list of
    per-decision record dicts (one pair of rows: dqn + dijkstra, same flow)."""
    obs_dqn, info_dqn = env_dqn.reset(seed=seed)
    obs_dij, info_dij = env_dij.reset(seed=seed)
    rows = []
    for t in range(steps_per_episode):
        a_dqn = agent.select_action(obs_dqn, greedy=True)  # greedy=True: frozen policy, no exploration noise
        a_dij = 0  # candidate 0 == the real, delay-weighted Dijkstra path, see module docstring

        obs_dqn, r_dqn, term_dqn, trunc_dqn, info_dqn = env_dqn.step(a_dqn)
        obs_dij, r_dij, term_dij, trunc_dij, info_dij = env_dij.step(a_dij)

        rows.append({
            "episode": seed, "step": t,
            "src": info_dqn["src"], "dst": info_dqn["dst"],
            "traffic_class": info_dqn["traffic_class"],
            "dqn_reward": r_dqn, "dijkstra_reward": r_dij,
            "gap": r_dqn - r_dij,
            "dqn_hops": len(info_dqn["chosen_path"]) - 1,
            "dijkstra_hops": len(info_dij["chosen_path"]) - 1,
            "dqn_delay_cost": info_dqn["reward_components"]["delay_cost"],
            "dijkstra_delay_cost": info_dij["reward_components"]["delay_cost"],
            "dqn_loss_cost": info_dqn["reward_components"]["loss_cost"],
            "dijkstra_loss_cost": info_dij["reward_components"]["loss_cost"],
            "dqn_congestion_penalty": info_dqn["reward_components"]["congestion_penalty"],
            "dijkstra_congestion_penalty": info_dij["reward_components"]["congestion_penalty"],
        })
        if term_dqn or trunc_dqn:
            break
    return rows


def summarize(rows, key_a="dqn_reward", key_b="dijkstra_reward", label=""):
    gaps = [r[key_a] - r[key_b] for r in rows]
    wins = sum(1 for g in gaps if g > 1e-9)
    losses = sum(1 for g in gaps if g < -1e-9)
    ties = len(gaps) - wins - losses
    print(f"{label}: n={len(rows)}  "
          f"mean_dqn={statistics.mean(r[key_a] for r in rows):+.4f}  "
          f"mean_dijkstra={statistics.mean(r[key_b] for r in rows):+.4f}  "
          f"mean_gap={statistics.mean(gaps):+.4f}  median_gap={statistics.median(gaps):+.4f}")
    print(f"    DQN better={wins} ({100*wins/len(gaps):.1f}%)  "
          f"DQN worse={losses} ({100*losses/len(gaps):.1f}%)  ties={ties}")


def summarize_by_class(rows):
    by_class = {}
    for r in rows:
        by_class.setdefault(r["traffic_class"], []).append(r)
    print("\nPer traffic class:")
    for tc in sorted(by_class):
        summarize(by_class[tc], label=f"  {tc:>10s}")


def maybe_plot(rows, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"(matplotlib not available -- skipping plot; raw CSV still written)")
        return

    episodes = sorted(set(r["episode"] for r in rows))
    dqn_ep_mean, dij_ep_mean = [], []
    for ep in episodes:
        ep_rows = [r for r in rows if r["episode"] == ep]
        dqn_ep_mean.append(statistics.mean(r["dqn_reward"] for r in ep_rows))
        dij_ep_mean.append(statistics.mean(r["dijkstra_reward"] for r in ep_rows))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(episodes, dqn_ep_mean, label="DQN", marker="o", markersize=3)
    axes[0].plot(episodes, dij_ep_mean, label="Dijkstra (delay-weighted)", marker="s", markersize=3)
    axes[0].set_xlabel("Episode seed")
    axes[0].set_ylabel("Mean reward per episode")
    axes[0].set_title("DQN vs Dijkstra -- mean reward per episode")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    gaps = [r["dqn_reward"] - r["dijkstra_reward"] for r in rows]
    axes[1].hist(gaps, bins=40, color="steelblue", edgecolor="black")
    axes[1].axvline(0, color="red", linestyle="--", linewidth=1)
    axes[1].set_xlabel("reward(DQN) - reward(Dijkstra) per decision")
    axes[1].set_ylabel("count")
    axes[1].set_title("Per-decision reward gap distribution")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"\nPlot saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rl-config", default="config/rl_config.yaml")
    parser.add_argument("--topo-config", default="config/topology_config.yaml")
    parser.add_argument("--traffic-config", default="config/traffic_config.yaml")
    parser.add_argument("--model-prefix", default=None,
                         help="e.g. results/models_rl/dqn_ep150 (default: auto-pick highest episode checkpoint)")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seed-base", type=int, default=90000,
                         help="Deliberately far from training seed_base (config episode.seed_base) "
                              "so evaluation never reuses episodes the agent trained on.")
    parser.add_argument("--out-csv", default="results/logs/dqn_vs_dijkstra_comparison.csv")
    parser.add_argument("--out-plot", default="results/graphs/dqn_vs_dijkstra.png")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    rl_cfg = load_yaml(args.rl_config)
    model_prefix = args.model_prefix or latest_checkpoint(rl_cfg["dqn"]["checkpoint_dir"])
    print(f"Evaluating checkpoint: {model_prefix}")

    env_dqn = SDNRoutingEnv(args.topo_config, args.rl_config, args.traffic_config)
    env_dij = SDNRoutingEnv(args.topo_config, args.rl_config, args.traffic_config)
    agent = DoubleDQNAgent.load(model_prefix, rl_cfg["dqn"])

    all_rows = []
    for ep in range(args.episodes):
        seed = args.seed_base + ep
        all_rows.extend(run_paired_episode(env_dqn, env_dij, agent, seed,
                                            rl_cfg["episode"]["steps_per_episode"]))

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Per-decision log written to {args.out_csv} ({len(all_rows)} decisions)\n")

    print(f"=== DQN vs Dijkstra -- {args.episodes} episodes x "
          f"{rl_cfg['episode']['steps_per_episode']} decisions, model={model_prefix} ===")
    summarize(all_rows, label="overall (reward)")
    print()
    summarize(all_rows, key_a="dqn_hops", key_b="dijkstra_hops", label="hop count (lower is better, so a "
                                                                        "positive gap here means DQN took MORE hops)")
    print()
    summarize_by_class(all_rows)

    if not args.no_plot:
        maybe_plot(all_rows, args.out_plot)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
