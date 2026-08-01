#!/usr/bin/env python3
"""
train_dqn_multi_topology.py -- PART OF THE PROBLEM-3 FIX (generalization
limited by a single, small, fixed topology and a fixed congestion schedule;
see docs/generalization_design.md and docs/code_review_findings.md Round 10).

WHAT THIS SCRIPT ADDS, AND WHAT IT DELIBERATELY DOES NOT TOUCH
----------------------------------------------------------------
This is an ADDITIVE, separate entry point. rl/train_dqn.py (single
topology, config/topology_config.yaml only) is completely unmodified and
still works exactly as before -- run it if that's all you need.

This script trains ONE shared DoubleDQNAgent across every topology listed
under the "train" split of config/topology_variants.yaml (currently
mesh12 + mesh6_small). Each episode, a training topology is sampled and
that topology's own SDNRoutingEnv instance is stepped for one episode; the
SAME agent (same replay buffer, same Q-network) accumulates experience
across all of them. This is possible with NO change to the state/action
contract because the observation dimension depends only on
(num_traffic_classes, k_paths) -- both fixed globally by config/rl_config.yaml
-- never on num_switches (verified: state_dim=29 for every topology from
6 to 20 switches, see docs/generalization_design.md). dqn_agent.py,
q_network.py, prioritized_replay_buffer.py, reward.py, state_builder.py are
all imported and used completely unmodified -- the RL ALGORITHM ITSELF IS
NOT CHANGED, only which environment instance feeds it each episode.

Per-episode congestion diversity (env.reset(seed=...) now genuinely
reseeding LinkStateSimulator, see rl/link_state_simulator.py's reset()
docstring) combines with per-episode topology diversity here, so no two
episodes across an entire training run replay the same topology AND the
same congestion trajectory.

HOLDOUT TOPOLOGIES ARE NEVER TOUCHED BY THIS SCRIPT. Evaluating on them is
exclusively rl/benchmark_generalization.py's job, run only after training
finishes, so a holdout topology is never used to pick when to checkpoint
or how training is going -- that would defeat the point of a holdout set.

Run: python3 rl/train_dqn_multi_topology.py
"""
import argparse
import csv
import random
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "topology"))
from env import SDNRoutingEnv
from dqn_agent import DoubleDQNAgent
from topology_variants import load_variants


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def build_train_envs(variants: dict, rl_config_path: str, traffic_config_path: str) -> dict:
    """One SDNRoutingEnv per train-split topology variant, keyed by name.
    Asserts every env agrees on state_dim/k_paths (the shared-agent
    precondition) instead of silently training an agent whose action space
    doesn't actually match one of the topologies -- fail loudly, same
    principle as topology_variants.py's own integrity checks."""
    envs = {}
    for v in variants["train"]:
        envs[v.name] = SDNRoutingEnv(
            topo_config_path=v.topo_config,
            rl_config_path=rl_config_path,
            traffic_config_path=traffic_config_path,
            cache_path_override=v.cache_path,
            cutoff_hops_override=v.cutoff_hops,
        )
    state_dims = {name: e._state_dim for name, e in envs.items()}
    k_paths = {name: e.k_paths for name, e in envs.items()}
    if len(set(state_dims.values())) != 1:
        raise ValueError(f"[train_dqn_multi_topology] state_dim mismatch across "
                          f"train topologies -- cannot share one agent: {state_dims}")
    if len(set(k_paths.values())) != 1:
        raise ValueError(f"[train_dqn_multi_topology] k_paths mismatch across "
                          f"train topologies -- cannot share one agent: {k_paths}")
    return envs


def evaluate_policy_multi(envs: dict, policy_fn, n_episodes: int, seed_base: int) -> dict:
    """Same metric as rl/train_dqn.py::evaluate_policy (mean reward per
    step), computed separately PER train topology so a regression on one
    topology can't hide behind an average that looks fine overall."""
    out = {}
    for name, env in envs.items():
        total_reward, total_steps = 0.0, 0
        for ep in range(n_episodes):
            obs, info = env.reset(seed=seed_base + ep)
            done = False
            while not done:
                action = policy_fn(env, obs)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                total_steps += 1
                done = terminated or truncated
        out[name] = total_reward / max(total_steps, 1)
    return out


def train(rl_config_path: str, traffic_config_path: str, variants_path: str,
          episodes_override: int = None, checkpoint_dir_override: str = None,
          log_path_override: str = None, quiet: bool = False):
    rl_cfg = load_yaml(rl_config_path)
    dqn_cfg = rl_cfg["dqn"]
    variants = load_variants(variants_path)
    if len(variants["train"]) < 2:
        raise ValueError("[train_dqn_multi_topology] need at least 2 train-split "
                          "topologies for this script to mean anything -- see "
                          f"{variants_path}")

    envs = build_train_envs(variants, rl_config_path, traffic_config_path)
    topo_names = sorted(envs.keys())
    any_env = next(iter(envs.values()))
    agent = DoubleDQNAgent(any_env._state_dim, any_env.k_paths, dqn_cfg, seed=0)

    total_episodes = episodes_override or dqn_cfg["total_training_episodes"]
    eval_every = dqn_cfg["eval_every_episodes"]
    eval_episodes = dqn_cfg["eval_episodes"]
    checkpoint_every = dqn_cfg["checkpoint_every_episodes"]
    # DELIBERATELY DIFFERENT DEFAULTS from rl/train_dqn.py's dqn_cfg-derived
    # paths, so a multi-topology run never silently overwrites a
    # single-topology run's checkpoints/logs (or vice versa).
    checkpoint_dir = Path(checkpoint_dir_override or "results/models_rl_multi_topology")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(log_path_override or "results/logs/dqn_training_log_multi_topology.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Deterministic topology-selection rng, independent from the agent's own
    # seed=0 and from any environment's flow/congestion rng.
    topo_rng = random.Random(7)

    log_file = open(log_path, "w", newline="")
    writer = csv.writer(log_file)
    header = ["episode", "topology", "env_steps", "train_steps", "epsilon", "avg_loss",
              "train_episode_reward_per_step", "wall_clock_sec"]
    for name in topo_names:
        header.append(f"eval_rps__{name}")
    writer.writerow(header)

    t_start = time.time()

    for episode in range(1, total_episodes + 1):
        topo_name = topo_rng.choice(topo_names)
        env = envs[topo_name]
        obs, info = env.reset(seed=1000 + episode)
        done = False
        ep_reward, ep_steps, ep_losses = 0.0, 0, []

        while not done:
            action = agent.select_action(obs, greedy=False)
            next_obs, reward, terminated, truncated, info = env.step(action)
            # Same terminated-vs-truncated handling as rl/train_dqn.py -- see
            # that module's train() for the full rationale, unchanged here.
            agent.remember(obs, action, reward, next_obs, terminated)
            agent.decay_epsilon()

            for _ in range(dqn_cfg["train_every_n_env_steps"]):
                loss = agent.train_step()
                if loss is not None:
                    ep_losses.append(loss)

            obs = next_obs
            ep_reward += reward
            ep_steps += 1
            done = terminated or truncated

        train_rps = ep_reward / max(ep_steps, 1)
        avg_loss = float(np.mean(ep_losses)) if ep_losses else float("nan")

        eval_by_topo = {name: float("nan") for name in topo_names}
        if episode % eval_every == 0 or episode == total_episodes:
            greedy_policy = lambda e, o: agent.select_action(o, greedy=True)
            eval_by_topo = evaluate_policy_multi(envs, greedy_policy, eval_episodes, seed_base=5000)
            if not quiet:
                per_topo_str = "  ".join(f"{n}={v:+.4f}" for n, v in eval_by_topo.items())
                print(f"[ep {episode:4d}] topo={topo_name:12s} eps={agent.epsilon:.3f} "
                      f"loss={avg_loss:.4f} train_rps={train_rps:+.4f} | eval: {per_topo_str}")

        row = [episode, topo_name, agent.env_step_count, agent.train_step_count,
               round(agent.epsilon, 4), avg_loss, train_rps, round(time.time() - t_start, 1)]
        for name in topo_names:
            row.append(eval_by_topo[name])
        writer.writerow(row)
        log_file.flush()

        if episode % checkpoint_every == 0 or episode == total_episodes:
            agent.save(str(checkpoint_dir / f"dqn_multi_ep{episode}"))

    log_file.close()
    return agent, envs


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rl-config", default="config/rl_config.yaml")
    parser.add_argument("--traffic-config", default="config/traffic_config.yaml")
    parser.add_argument("--variants-config", default="config/topology_variants.yaml")
    parser.add_argument("--episodes", type=int, default=None,
                         help="override dqn.total_training_episodes for a quick run")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--log-path", default=None)
    args = parser.parse_args()
    train(args.rl_config, args.traffic_config, args.variants_config,
          args.episodes, args.checkpoint_dir, args.log_path)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
