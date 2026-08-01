#!/usr/bin/env python3
"""
benchmark_generalization.py -- PART OF THE PROBLEM-3 FIX (see
docs/generalization_design.md and docs/code_review_findings.md Round 10):
"Benchmark يقارن جميع السيناريوهات بطريقة عادلة" (the benchmark must compare
ALL scenarios fairly).

Evaluates ONE trained checkpoint (from rl/train_dqn.py or
rl/train_dqn_multi_topology.py) against EVERY topology declared in
config/topology_variants.yaml -- both "train" (topologies the agent has
seen) and "holdout" (topologies it has never seen) -- using the exact same
paired same-seed methodology rl/compare_dqn_vs_dijkstra.py already validated
for single-topology fairness (see that module's docstring for why pairing on
the same seed makes background congestion identical across policies): for
every topology, DQN / Dijkstra / random / oracle are each run on the SAME
sequence of seeds, so no scenario gets an easier or harder draw than any
other for a given topology, and every topology uses the SAME seed_base so
scenarios are comparable to each other too.

Each output row is tagged seen=True (train split) or seen=False (holdout
split) -- the whole generalization question this script exists to answer is
whether the seen/unseen gap is small (agent learned a transferable routing
policy) or large (agent partially memorized the training topology/topologies
instead, which is exactly what docs/topology_design.md's original caveat
warned was possible with only one small, fixed topology).

Does NOT change the DQN algorithm, reward function, or state representation
-- reuses rl/dqn_agent.py, rl/reward.py, rl/env.py completely unmodified,
same as rl/compare_dqn_vs_dijkstra.py and rl/train_dqn.py already do.

Run:
    python3 rl/benchmark_generalization.py --model-prefix results/models_rl_multi_topology/dqn_multi_ep500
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "topology"))
from env import SDNRoutingEnv
from dqn_agent import DoubleDQNAgent
from reward import compute_reward
from topology_variants import load_variants


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def latest_checkpoint(checkpoint_dir: str, prefix: str = "dqn_multi_ep") -> str:
    online_files = glob.glob(str(Path(checkpoint_dir) / f"{prefix}*_online.npz"))
    if not online_files:
        raise FileNotFoundError(
            f"No checkpoints matching '{prefix}*' found in {checkpoint_dir} -- "
            f"run rl/train_dqn_multi_topology.py first, or pass --model-prefix explicitly."
        )
    def ep_num(fp):
        m = re.search(rf"{re.escape(prefix)}(\d+)_online\.npz$", fp)
        return int(m.group(1)) if m else -1
    best = max(online_files, key=ep_num)
    return best[:-len("_online.npz")]


def dijkstra_policy(env, obs):
    return 0  # candidate 0 is always the delay-weighted Dijkstra path, see
              # rl/compare_dqn_vs_dijkstra.py's docstring for why


def random_policy_factory(rng):
    def policy(env, obs):
        return rng.randrange(env.k_paths)
    return policy


def oracle_policy(env, obs):
    flow = env._current_flow
    best_a, best_r = 0, -1e18
    for a in range(len(flow["candidate_paths"])):
        path = flow["candidate_paths"][a]
        result = compute_reward(path, flow["candidate_paths"], env.sim.get_link_metrics(),
                                 flow["traffic_class"], flow["confidence"], env.rl_cfg)
        if result["reward"] > best_r:
            best_r, best_a = result["reward"], a
    return best_a


def run_episode(env, policy_fn, seed, steps_per_episode):
    obs, info = env.reset(seed=seed)
    total_reward, steps = 0.0, 0
    for t in range(steps_per_episode):
        action = policy_fn(env, obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        if terminated or truncated:
            break
    return total_reward / max(steps, 1)


def benchmark_topology(topo_name: str, seen: bool, env: SDNRoutingEnv, agent: DoubleDQNAgent,
                        episodes: int, seed_base: int, steps_per_episode: int, rl_cfg: dict) -> list:
    """Same-seed-per-episode-per-policy on THIS topology -- fair within the
    topology (matches rl/compare_dqn_vs_dijkstra.py's paired design) AND
    fair across topologies, since every topology in this benchmark uses the
    same seed_base/episodes/steps_per_episode."""
    import random as _random
    rng_random_baseline = _random.Random(999)
    random_policy = random_policy_factory(rng_random_baseline)

    policies = {
        "dqn": lambda e, o: agent.select_action(o, greedy=True),
        "dijkstra": dijkstra_policy,
        "random": random_policy,
        "oracle": oracle_policy,
    }
    rows = []
    for ep in range(episodes):
        seed = seed_base + ep
        for policy_name, policy_fn in policies.items():
            rps = run_episode(env, policy_fn, seed, steps_per_episode)
            rows.append({
                "topology": topo_name, "seen_during_training": seen,
                "episode_seed": seed, "policy": policy_name, "reward_per_step": rps,
            })
    return rows


def summarize(rows):
    by_topo_policy = {}
    for r in rows:
        key = (r["topology"], r["seen_during_training"], r["policy"])
        by_topo_policy.setdefault(key, []).append(r["reward_per_step"])

    print(f"\n{'topology':16s} {'seen':6s} {'policy':10s} {'mean_rps':>10s} {'median_rps':>10s}")
    print("-" * 60)
    for (topo, seen, policy), vals in sorted(by_topo_policy.items()):
        print(f"{topo:16s} {str(seen):6s} {policy:10s} {statistics.mean(vals):+10.4f} "
              f"{statistics.median(vals):+10.4f}")

    # The actual generalization question: DQN's mean reward on seen vs.
    # unseen topologies, and the gap relative to the oracle ceiling on each
    # (a small DQN-vs-oracle gap that's SIMILAR on seen and unseen
    # topologies is the signature of a transferable policy; a gap that
    # blows up only on unseen topologies is the signature of memorization).
    print(f"\n{'--- seen vs. unseen summary (DQN vs oracle gap) ---':}")
    seen_gaps, unseen_gaps = [], []
    for topo in sorted(set(r["topology"] for r in rows)):
        topo_rows = [r for r in rows if r["topology"] == topo]
        seen = topo_rows[0]["seen_during_training"]
        dqn_mean = statistics.mean(r["reward_per_step"] for r in topo_rows if r["policy"] == "dqn")
        oracle_mean = statistics.mean(r["reward_per_step"] for r in topo_rows if r["policy"] == "oracle")
        gap = oracle_mean - dqn_mean
        (seen_gaps if seen else unseen_gaps).append(gap)
        print(f"  {topo:16s} seen={str(seen):5s} dqn={dqn_mean:+.4f} oracle={oracle_mean:+.4f} "
              f"oracle_minus_dqn_gap={gap:+.4f}")
    if seen_gaps and unseen_gaps:
        print(f"\n  mean gap on SEEN topologies:   {statistics.mean(seen_gaps):+.4f}")
        print(f"  mean gap on UNSEEN topologies: {statistics.mean(unseen_gaps):+.4f}")
        print(f"  (a much larger unseen gap indicates memorization rather than generalization)")


def maybe_plot(rows, out_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"(matplotlib not available -- skipping plot; raw CSV still written)")
        return

    topos = sorted(set(r["topology"] for r in rows))
    policies = ["random", "dijkstra", "dqn", "oracle"]
    seen_flags = {t: [r["seen_during_training"] for r in rows if r["topology"] == t][0] for t in topos}

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(topos))
    width = 0.2
    for i, policy in enumerate(policies):
        means = []
        for t in topos:
            vals = [r["reward_per_step"] for r in rows if r["topology"] == t and r["policy"] == policy]
            means.append(statistics.mean(vals))
        ax.bar([xi + i * width for xi in x], means, width, label=policy)
    labels = [f"{t}\n({'seen' if seen_flags[t] else 'UNSEEN'})" for t in topos]
    ax.set_xticks([xi + 1.5 * width for xi in x])
    ax.set_xticklabels(labels)
    ax.set_ylabel("mean reward per step")
    ax.set_title("Generalization benchmark: all policies x all topologies (train + holdout)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    print(f"\nPlot saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rl-config", default="config/rl_config.yaml")
    parser.add_argument("--traffic-config", default="config/traffic_config.yaml")
    parser.add_argument("--variants-config", default="config/topology_variants.yaml")
    parser.add_argument("--model-prefix", default=None,
                         help="e.g. results/models_rl_multi_topology/dqn_multi_ep500 "
                              "(default: auto-pick highest-episode multi-topology checkpoint)")
    parser.add_argument("--checkpoint-dir", default="results/models_rl_multi_topology")
    parser.add_argument("--episodes", type=int, default=20,
                         help="episodes PER topology PER policy")
    parser.add_argument("--seed-base", type=int, default=90000,
                         help="Same convention as rl/compare_dqn_vs_dijkstra.py -- "
                              "far from any training seed_base.")
    parser.add_argument("--out-csv", default="results/logs/generalization_benchmark.csv")
    parser.add_argument("--out-plot", default="results/graphs/generalization_benchmark.png")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    rl_cfg = load_yaml(args.rl_config)
    model_prefix = args.model_prefix or latest_checkpoint(args.checkpoint_dir)
    print(f"Evaluating checkpoint: {model_prefix}")

    variants = load_variants(args.variants_config)
    agent = None
    all_rows = []
    for split, seen in (("train", True), ("holdout", False)):
        for v in variants[split]:
            env = SDNRoutingEnv(
                topo_config_path=v.topo_config,
                rl_config_path=args.rl_config,
                traffic_config_path=args.traffic_config,
                cache_path_override=v.cache_path,
                cutoff_hops_override=v.cutoff_hops,
            )
            if agent is None:
                agent = DoubleDQNAgent.load(model_prefix, rl_cfg["dqn"])
            elif env._state_dim != agent.state_dim or env.k_paths != agent.action_dim:
                raise ValueError(f"[benchmark_generalization] topology {v.name}'s "
                                  f"state_dim/k_paths doesn't match the loaded agent -- "
                                  f"cannot evaluate the same checkpoint on it.")
            print(f"  running {v.name} (seen={seen}) ...")
            all_rows.extend(benchmark_topology(
                v.name, seen, env, agent, args.episodes, args.seed_base,
                rl_cfg["episode"]["steps_per_episode"], rl_cfg,
            ))

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\nPer-episode log written to {args.out_csv} ({len(all_rows)} rows)")

    summarize(all_rows)

    if not args.no_plot:
        maybe_plot(all_rows, args.out_plot)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
