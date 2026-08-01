#!/usr/bin/env python3
"""
train_dqn.py -- trains the Double DQN agent against rl/env.py's
SDNRoutingEnv (offline_replay mode). Periodically evaluates the agent
greedily (epsilon=0) and logs its performance alongside the Dijkstra-like
(always candidate 0, the real delay-weighted Dijkstra path -- see
config/rl_config.yaml's paths.ranking_weight) and random baselines for a
running comparison --
the same comparison Phase 5 will do more rigorously against the live
testbed, done here first against the training proxy to catch a
non-learning agent early rather than after real testbed time is spent.

Run: python3 rl/train_dqn.py --rl-config config/rl_config.yaml
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from env import SDNRoutingEnv
from dqn_agent import DoubleDQNAgent
from reward import compute_reward


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def evaluate_policy(env: SDNRoutingEnv, policy_fn, n_episodes: int, seed_base: int):
    """policy_fn(env, obs) -> action. Runs `n_episodes` full episodes and
    returns the mean per-step reward, matching the metric already used in
    docs/rl_design.md Section 7's baseline comparison table."""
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
    return total_reward / max(total_steps, 1)


def dijkstra_like_policy(env, obs):
    return 0  # candidate 0 is always the delay-weighted Dijkstra path (rl/path_precompute.py,
              # config/rl_config.yaml's paths.ranking_weight="delay_ms")


def random_policy_factory(rng):
    def policy(env, obs):
        return int(rng.integers(0, env.k_paths))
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


def train(rl_config_path: str, topo_config_path: str, traffic_config_path: str,
          episodes_override: int = None, quiet: bool = False):
    rl_cfg = load_yaml(rl_config_path)
    dqn_cfg = rl_cfg["dqn"]

    env = SDNRoutingEnv(topo_config_path, rl_config_path, traffic_config_path)
    agent = DoubleDQNAgent(env._state_dim, env.k_paths, dqn_cfg, seed=0)

    total_episodes = episodes_override or dqn_cfg["total_training_episodes"]
    eval_every = dqn_cfg["eval_every_episodes"]
    eval_episodes = dqn_cfg["eval_episodes"]
    checkpoint_every = dqn_cfg["checkpoint_every_episodes"]
    checkpoint_dir = Path(dqn_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    log_path = Path(dqn_cfg["log_path"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", newline="")
    writer = csv.writer(log_file)
    writer.writerow(["episode", "env_steps", "train_steps", "epsilon", "avg_loss",
                      "train_episode_reward_per_step", "eval_reward_per_step",
                      "dijkstra_eval_reward_per_step", "random_eval_reward_per_step",
                      "oracle_eval_reward_per_step", "wall_clock_sec"])

    rng_random_baseline = np.random.default_rng(999)
    random_policy = random_policy_factory(rng_random_baseline)

    t_start = time.time()
    history = []

    for episode in range(1, total_episodes + 1):
        obs, info = env.reset(seed=1000 + episode)
        done = False
        ep_reward, ep_steps, ep_losses = 0.0, 0, []

        while not done:
            action = agent.select_action(obs, greedy=False)
            next_obs, reward, terminated, truncated, info = env.step(action)
            # FIX: pass `terminated` alone (always False in this env -- no
            # true terminal state is defined, only an arbitrary training
            # truncation), not `terminated or truncated`. Double DQN's
            # target is `r + gamma*(1-done)*Q_target(s',a*)`; conflating
            # truncation with termination would zero out the bootstrap term
            # at every episode boundary (every 200th step) even though the
            # network's utilization state genuinely continues to have value
            # past an arbitrary training-time cutoff -- it's not a real end
            # of the underlying process. This is the standard
            # truncated-vs-terminated distinction gymnasium's API exists to
            # prevent conflating; found during review, previously merged
            # into a single `done` flag like a pre-gymnasium implementation
            # would, silently reintroducing the bug the API is designed to
            # avoid. Also note `next_obs` at a truncation boundary is a
            # (harmless but not meaningful) repeat observation of the same
            # about-to-be-discarded flow, not a true successor state --
            # acceptable since the next iteration's env.reset() replaces it
            # immediately and its bootstrap contribution is small at
            # gamma=0.95, but flagged here rather than left implicit.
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

        eval_rps = dijkstra_rps = random_rps = oracle_rps = float("nan")
        if episode % eval_every == 0 or episode == total_episodes:
            greedy_policy = lambda e, o: agent.select_action(o, greedy=True)
            eval_rps = evaluate_policy(env, greedy_policy, eval_episodes, seed_base=5000)
            dijkstra_rps = evaluate_policy(env, dijkstra_like_policy, eval_episodes, seed_base=5000)
            random_rps = evaluate_policy(env, random_policy, eval_episodes, seed_base=5000)
            oracle_rps = evaluate_policy(env, oracle_policy, eval_episodes, seed_base=5000)

            if not quiet:
                print(f"[ep {episode:4d}] eps={agent.epsilon:.3f} loss={avg_loss:.4f} "
                      f"train_rps={train_rps:+.4f} | eval: DQN={eval_rps:+.4f} "
                      f"dijkstra={dijkstra_rps:+.4f} random={random_rps:+.4f} "
                      f"oracle={oracle_rps:+.4f}")

        writer.writerow([episode, agent.env_step_count, agent.train_step_count,
                          round(agent.epsilon, 4), avg_loss, train_rps, eval_rps,
                          dijkstra_rps, random_rps, oracle_rps, round(time.time() - t_start, 1)])
        log_file.flush()
        history.append({"episode": episode, "eval_rps": eval_rps, "dijkstra_rps": dijkstra_rps,
                         "random_rps": random_rps, "oracle_rps": oracle_rps})

        if episode % checkpoint_every == 0 or episode == total_episodes:
            agent.save(str(checkpoint_dir / f"dqn_ep{episode}"))

    log_file.close()
    return agent, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl-config", default="config/rl_config.yaml")
    parser.add_argument("--topo-config", default="config/topology_config.yaml")
    parser.add_argument("--traffic-config", default="config/traffic_config.yaml")
    parser.add_argument("--episodes", type=int, default=None,
                         help="override dqn.total_training_episodes for a quick run")
    args = parser.parse_args()
    train(args.rl_config, args.topo_config, args.traffic_config, args.episodes)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
