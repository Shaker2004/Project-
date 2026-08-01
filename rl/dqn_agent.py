#!/usr/bin/env python3
"""
dqn_agent.py -- Double DQN agent (van Hasselt, Guez, Silver 2015, "Deep
Reinforcement Learning with Double Q-learning") with a target network and
Prioritized Experience Replay (Schaul et al. 2015).

STATE/ACTION/REWARD INTERFACE IS FROZEN as of this file's creation, per
explicit instruction: state = 29-dim vector from rl/state_builder.py,
action = Discrete(k_paths=3), reward = rl/reward.py's compute_reward(). This
agent consumes that interface as a black box (state_dim/action_dim are
read from rl_config.yaml, not hardcoded) and does not modify
state_builder.py, reward.py, or env.py's observation/action contract.

Why Double DQN specifically (not vanilla DQN): vanilla DQN's target
`r + gamma * max_a' Q_target(s', a')` uses the SAME network to both select
and evaluate the best next action, which systematically overestimates Q-values
in exactly the situations this environment has a lot of -- congested paths
where multiple candidates have similar-looking but noisy estimated value.
Double DQN decouples selection (online network argmax) from evaluation
(target network's value at that action), which is the standard fix and
is what's implemented in `compute_double_dqn_targets` below.

Target network update: hard update every `target_update_every` steps
(config-driven), simpler and more standard for Double DQN than soft/Polyak
updates, though QNetwork.soft_update_from exists if that's preferred later.
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q_network import QNetwork
from prioritized_replay_buffer import PrioritizedReplayBuffer


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


class DoubleDQNAgent:
    def __init__(self, state_dim: int, action_dim: int, dqn_cfg: dict, seed: int = 0):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.cfg = dqn_cfg
        self.gamma = dqn_cfg["gamma"]
        self.lr = dqn_cfg["learning_rate"]
        self.batch_size = dqn_cfg["batch_size"]
        self.target_update_every = dqn_cfg["target_update_every"]
        self.min_buffer_size = dqn_cfg["min_buffer_size_before_training"]

        self.online_net = QNetwork(state_dim, action_dim, hidden=tuple(dqn_cfg["hidden_layers"]),
                                    seed=seed)
        self.target_net = self.online_net.clone()

        self.buffer = PrioritizedReplayBuffer(
            capacity=dqn_cfg["replay_buffer_capacity"],
            alpha=dqn_cfg["per_alpha"], beta_start=dqn_cfg["per_beta_start"],
            beta_frames=dqn_cfg["per_beta_frames"],
            prioritized_eps=dqn_cfg["per_epsilon"],
            seed=seed,
        )

        self.epsilon = dqn_cfg["epsilon_start"]
        self.epsilon_end = dqn_cfg["epsilon_end"]
        self.epsilon_decay_steps = dqn_cfg["epsilon_decay_steps"]
        self._rng = np.random.default_rng(seed)

        self.train_step_count = 0
        self.env_step_count = 0
        self.loss_history = []
        self.resumed = False

    # ------------------------------------------------------------------ #
    def select_action(self, state, greedy: bool = False) -> int:
        """epsilon-greedy w.r.t. the ONLINE network (standard; the target
        network is only used inside the TD target computation, never for
        acting)."""
        if not greedy and self._rng.random() < self.epsilon:
            return int(self._rng.integers(0, self.action_dim))
        q_values = self.online_net.forward(np.asarray(state, dtype=np.float64))
        return int(np.argmax(q_values[0]))

    def decay_epsilon(self):
        self.env_step_count += 1
        frac = min(1.0, self.env_step_count / self.epsilon_decay_steps)
        self.epsilon = self.cfg["epsilon_start"] + frac * (self.epsilon_end - self.cfg["epsilon_start"])

    def remember(self, state, action, reward, next_state, done):
        self.buffer.add(state, action, reward, next_state, done)

    # ------------------------------------------------------------------ #
    def compute_double_dqn_targets(self, rewards, next_states, dones) -> np.ndarray:
        """The Double DQN target:
            a* = argmax_a' Q_online(s', a')          <- SELECTION by online net
            target = r + gamma * (1-done) * Q_target(s', a*)   <- EVALUATION by target net
        This decoupling is the entire algorithmic difference from vanilla
        DQN (which would use argmax_a' Q_target(s', a') for BOTH selection
        and evaluation, compounding the target network's own overestimation
        bias with itself)."""
        q_online_next = self.online_net.forward(next_states)      # (N, action_dim)
        best_actions = np.argmax(q_online_next, axis=1)            # SELECT via online net

        q_target_next = self.target_net.forward(next_states)       # (N, action_dim)
        n = len(rewards)
        q_target_at_best = q_target_next[np.arange(n), best_actions]  # EVALUATE via target net

        targets = rewards + self.gamma * (1.0 - dones.astype(np.float64)) * q_target_at_best
        return targets

    def train_step(self):
        """One gradient step against a PER-sampled batch. Returns None if
        the buffer doesn't have enough transitions yet (agent should keep
        acting/collecting before training starts, per min_buffer_size)."""
        if len(self.buffer) < max(self.batch_size, self.min_buffer_size):
            return None

        batch = self.buffer.sample(self.batch_size)
        targets = self.compute_double_dqn_targets(batch["rewards"], batch["next_states"],
                                                    batch["dones"])
        loss, td_errors = self.online_net.train_step(
            batch["states"], batch["actions"], targets, batch["is_weights"], lr=self.lr)
        self.buffer.update_priorities(batch["tree_indices"], td_errors)

        self.train_step_count += 1
        if self.train_step_count % self.target_update_every == 0:
            self.target_net.hard_update_from(self.online_net)

        self.loss_history.append(loss)
        return loss

    # ------------------------------------------------------------------ #
    def save(self, path_prefix: str, save_training_state: bool = False):
        """save_training_state=False (default): unchanged behavior, only
        the online/target network weights are written -- this is what
        offline eval scripts and the old checkpoint format expect.

        save_training_state=True: ALSO writes `{path_prefix}_meta.json`
        (epsilon, train_step_count, env_step_count) and
        `{path_prefix}_buffer.npz` (the full PrioritizedReplayBuffer, via
        PrioritizedReplayBuffer.save()) alongside the weights, so a later
        load_full() of this same prefix can resume training from exactly
        this point instead of restarting epsilon-greedy exploration and
        the replay buffer from scratch."""
        self.online_net.save(f"{path_prefix}_online.npz")
        self.target_net.save(f"{path_prefix}_target.npz")
        if save_training_state:
            self.buffer.save(f"{path_prefix}_buffer.npz")
            meta = {
                "epsilon": self.epsilon,
                "train_step_count": self.train_step_count,
                "env_step_count": self.env_step_count,
                # FIX (checkpoint resume was not a real resume): self._rng
                # drives epsilon-greedy exploration in select_action(). Without
                # persisting its state, a "resumed" agent picks a different
                # sequence of exploratory actions than an uninterrupted run
                # would have. bit_generator.state is a plain picklable dict,
                # safe to round-trip through JSON.
                "rng_state": self._rng.bit_generator.state,
            }
            with open(f"{path_prefix}_meta.json", "w") as f:
                json.dump(meta, f)

    @classmethod
    def load(cls, path_prefix: str, dqn_cfg: dict):
        online = QNetwork.load(f"{path_prefix}_online.npz")
        agent = cls.__new__(cls)
        agent.state_dim = online.state_dim
        agent.action_dim = online.action_dim
        agent.cfg = dqn_cfg
        agent.gamma = dqn_cfg["gamma"]
        agent.lr = dqn_cfg["learning_rate"]
        agent.batch_size = dqn_cfg["batch_size"]
        agent.target_update_every = dqn_cfg["target_update_every"]
        agent.min_buffer_size = dqn_cfg["min_buffer_size_before_training"]
        agent.online_net = online
        agent.target_net = QNetwork.load(f"{path_prefix}_target.npz")
        agent.buffer = PrioritizedReplayBuffer(
            capacity=dqn_cfg["replay_buffer_capacity"], alpha=dqn_cfg["per_alpha"],
            beta_start=dqn_cfg["per_beta_start"], beta_frames=dqn_cfg["per_beta_frames"],
            prioritized_eps=dqn_cfg["per_epsilon"], seed=0)
        agent.epsilon = dqn_cfg["epsilon_end"]  # loaded models default to greedy-ish
        agent.epsilon_end = dqn_cfg["epsilon_end"]
        agent.epsilon_decay_steps = dqn_cfg["epsilon_decay_steps"]
        agent._rng = np.random.default_rng(0)
        agent.train_step_count = 0
        agent.env_step_count = dqn_cfg["epsilon_decay_steps"]
        agent.loss_history = []
        agent.resumed = False
        return agent

    @classmethod
    def load_full(cls, path_prefix: str, dqn_cfg: dict):
        """Like load(), but additionally restores training state (epsilon,
        train_step_count, env_step_count, and the full replay buffer incl.
        PER priorities) IF `{path_prefix}_meta.json` / `_buffer.npz` exist
        (i.e. this checkpoint was written with save_training_state=True).

        If those files are missing -- an older checkpoint written before
        this fix, or an offline-only checkpoint from rl/train_dqn.py that
        never called save_training_state=True -- this behaves EXACTLY
        like the plain load() above (weights only, epsilon reset to
        epsilon_end, counters reset) so nothing breaks on old checkpoints.

        Sets agent.resumed = True only when a real training-state resume
        happened, so callers (agent_server.py's warm-start) can tell the
        difference between "picked up mid-training" and "starting fresh
        from a weights-only checkpoint" and adjust first-time defaults
        (e.g. epsilon_live_start, env_step_count reset for the live decay
        schedule) only in the latter case.
        """
        agent = cls.load(path_prefix, dqn_cfg)

        meta_path = Path(f"{path_prefix}_meta.json")
        buffer_path = Path(f"{path_prefix}_buffer.npz")
        if not meta_path.exists() or not buffer_path.exists():
            agent.resumed = False
            return agent

        with open(meta_path) as f:
            meta = json.load(f)

        # Buffer capacity mismatch must fail loudly (raised by
        # PrioritizedReplayBuffer.load_into), not silently corrupt data --
        # let it propagate to the caller uncaught.
        agent.buffer.load_into(str(buffer_path))

        agent.epsilon = meta["epsilon"]
        agent.train_step_count = meta["train_step_count"]
        agent.env_step_count = meta["env_step_count"]
        # rng_state is OPTIONAL: checkpoints written before this fix won't
        # have it, so those still resume fine (everything else restored,
        # exploration RNG just starts fresh) rather than raising a KeyError.
        if "rng_state" in meta:
            agent._rng.bit_generator.state = meta["rng_state"]
        agent.resumed = True
        return agent
