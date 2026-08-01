#!/usr/bin/env python3
"""
prioritized_replay_buffer.py -- Proportional Prioritized Experience Replay
(Schaul, Quan, Antonoglou, Silver 2015, "Prioritized Experience Replay").

Chosen over uniform replay specifically because this environment has
"congested paths and clear reward differences" (the exact justification
given for requiring PER): TD-error-weighted sampling means transitions where
the agent was most surprised -- e.g. a path that looked fine in the state
vector but hit a congestion-injection event, or a rare voip/dns decision
with a very different reward scale than the dominant bulk_tcp/ftp traffic --
get replayed more often instead of being drowned out by the much more
common, easy, low-TD-error transitions a uniform buffer would sample
proportionally to their frequency, not their learning value.

Implementation: a binary sum-tree (array-backed, not pointer-based) storing
priorities, giving O(log capacity) sampling and O(log capacity) priority
updates -- the standard structure for PER, not something invented here, but
implemented from scratch in NumPy/pure Python for the same
runs-in-this-sandbox reason as rl/q_network.py.

alpha: how much prioritization is used (0 = uniform, 1 = full TD-error priority)
beta: importance-sampling weight exponent, annealed from beta_start to 1.0
      over training (corrects the sampling bias PER introduces, per Schaul et al.)
"""
import numpy as np


class SumTree:
    """Array-backed binary sum tree. Leaves (last `capacity` entries) hold
    priorities; internal nodes hold subtree sums. tree[0] = total priority."""
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data_pointer = 0
        self.n_entries = 0

    def add(self, priority: float, data_index: int):
        tree_index = data_pointer_to_tree_index(self.data_pointer, self.capacity)
        self.update(tree_index, priority)
        self.data_pointer = (self.data_pointer + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def update(self, tree_index: int, priority: float):
        change = priority - self.tree[tree_index]
        self.tree[tree_index] = priority
        while tree_index != 0:
            tree_index = (tree_index - 1) // 2
            self.tree[tree_index] += change

    def get_leaf(self, value: float):
        """Given a value in [0, total_priority), walks the tree to find the
        leaf whose cumulative priority range contains it -- this is what
        makes sampling proportional to priority in O(log n)."""
        parent = 0
        while True:
            left = 2 * parent + 1
            right = left + 1
            if left >= len(self.tree):
                leaf = parent
                break
            if value <= self.tree[left]:
                parent = left
            else:
                value -= self.tree[left]
                parent = right
        data_index = leaf - (self.capacity - 1)
        return leaf, self.tree[leaf], data_index

    @property
    def total_priority(self) -> float:
        return self.tree[0]

    @property
    def max_priority(self) -> float:
        leaves = self.tree[self.capacity - 1:]
        nonzero = leaves[leaves > 0]
        return float(nonzero.max()) if len(nonzero) else 1.0


def data_pointer_to_tree_index(data_pointer: int, capacity: int) -> int:
    return data_pointer + capacity - 1


class PrioritizedReplayBuffer:
    def __init__(self, capacity: int, alpha: float = 0.6, beta_start: float = 0.4,
                 beta_frames: int = 100_000, prioritized_eps: float = 1e-6, seed: int = 0):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.prioritized_eps = prioritized_eps
        self.tree = SumTree(capacity)
        # Seeded RNG, consistent with the rest of the project (DoubleDQNAgent._rng,
        # QNetwork init, env.py's random.Random): sampling segment values must be
        # reproducible given the same seed, or batch composition -- and therefore
        # gradients -- will differ between two runs with identical config/seeds.
        self._rng = np.random.default_rng(seed)
        self.states = None      # lazily allocated once state_dim is known
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float64)
        self.next_states = None
        self.dones = np.zeros(capacity, dtype=bool)
        self._state_dim = None
        self.frame = 0

    def _lazy_init(self, state_dim: int):
        if self.states is None:
            self._state_dim = state_dim
            self.states = np.zeros((self.capacity, state_dim), dtype=np.float64)
            self.next_states = np.zeros((self.capacity, state_dim), dtype=np.float64)

    def add(self, state, action, reward, next_state, done):
        self._lazy_init(len(state))
        idx = self.tree.data_pointer
        self.states[idx] = state
        self.actions[idx] = action
        self.rewards[idx] = reward
        self.next_states[idx] = next_state
        self.dones[idx] = done
        # New transitions get max priority seen so far, so they're guaranteed
        # to be sampled at least once (standard PER convention) rather than
        # starting at priority 0 and potentially never being replayed.
        max_p = self.tree.max_priority
        self.tree.add(max_p, idx)

    def __len__(self):
        return self.tree.n_entries

    def beta_by_frame(self) -> float:
        frac = min(1.0, self.frame / self.beta_frames)
        return self.beta_start + frac * (1.0 - self.beta_start)

    def sample(self, batch_size: int):
        assert self.tree.n_entries >= batch_size, \
            f"buffer has {self.tree.n_entries} entries, need >= {batch_size}"
        self.frame += 1
        beta = self.beta_by_frame()

        tree_indices = np.zeros(batch_size, dtype=np.int64)
        data_indices = np.zeros(batch_size, dtype=np.int64)
        priorities = np.zeros(batch_size, dtype=np.float64)

        segment = self.tree.total_priority / batch_size
        for i in range(batch_size):
            lo, hi = segment * i, segment * (i + 1)
            value = self._rng.uniform(lo, hi)
            leaf, priority, data_idx = self.tree.get_leaf(value)
            tree_indices[i] = leaf
            data_indices[i] = data_idx
            priorities[i] = priority

        sampling_probs = priorities / self.tree.total_priority
        is_weights = (self.tree.n_entries * sampling_probs) ** (-beta)
        is_weights /= is_weights.max()  # normalize for stability, per Schaul et al.

        batch = {
            "states": self.states[data_indices],
            "actions": self.actions[data_indices],
            "rewards": self.rewards[data_indices],
            "next_states": self.next_states[data_indices],
            "dones": self.dones[data_indices],
            "tree_indices": tree_indices,
            "is_weights": is_weights,
        }
        return batch

    def update_priorities(self, tree_indices, td_errors):
        priorities = (np.abs(td_errors) + self.prioritized_eps) ** self.alpha
        for tree_idx, priority in zip(tree_indices, priorities):
            self.tree.update(tree_idx, float(priority))

    # ------------------------------------------------------------------ #
    # TRAINING-RESUME SUPPORT: persist/restore the buffer's full contents
    # (transitions + sum-tree priorities + write pointer), not just the
    # network weights. Without this, every process restart threw away all
    # accumulated experience and priority information, forcing the agent
    # to re-fill the buffer with fresh (uniform-priority) transitions
    # before PER's prioritization had any effect again.
    def save(self, path: str):
        """Persists everything needed to reconstruct this buffer exactly:
        the raw transition arrays, the sum-tree's priority array, the
        write/read bookkeeping (data_pointer, n_entries), and the PER
        annealing counter (frame) -- so beta_by_frame() resumes from the
        same point instead of re-annealing from beta_start."""
        # FIX (checkpoint resume was not a real resume): self._rng drives the
        # stratified segment sampling in sample() -- without persisting its
        # state, a "resumed" buffer draws a different sequence of samples
        # than an uninterrupted run would have, even with identical
        # transitions/priorities restored. rng.bit_generator.state is a
        # plain picklable dict; np.savez can't store it directly, so it's
        # JSON-serialized into a string array.
        import json as _json
        rng_state = np.array([_json.dumps(self._rng.bit_generator.state)])
        if self.states is None:
            # Buffer was never written to (state_dim unknown yet) -- save a
            # marker so load_into() can restore an equally-empty buffer
            # without guessing a state_dim.
            np.savez(path, capacity=self.capacity, state_dim=-1, rng_state=rng_state)
            return
        np.savez(
            path,
            capacity=self.capacity,
            state_dim=self._state_dim,
            states=self.states,
            actions=self.actions,
            rewards=self.rewards,
            next_states=self.next_states,
            dones=self.dones,
            frame=self.frame,
            tree_array=self.tree.tree,
            data_pointer=self.tree.data_pointer,
            n_entries=self.tree.n_entries,
            rng_state=rng_state,
        )

    def load_into(self, path: str):
        """Restores a buffer previously written by save() IN PLACE onto
        self (self must already be constructed with the same alpha/
        beta_start/beta_frames/prioritized_eps/seed -- those are
        hyperparameters read fresh from config on every startup, not part
        of the saved state, so a config change takes effect immediately).

        Raises ValueError if the saved buffer's capacity doesn't match
        self.capacity, rather than silently truncating/misaligning the
        sum-tree against transition arrays of the wrong length (which
        would corrupt sampling without any visible error)."""
        data = np.load(path)
        saved_capacity = int(data["capacity"])
        if saved_capacity != self.capacity:
            raise ValueError(
                f"replay buffer capacity mismatch: saved buffer has "
                f"capacity={saved_capacity}, current config has "
                f"capacity={self.capacity} -- resuming would misalign the "
                f"sum-tree against the transition arrays and silently "
                f"corrupt sampling. Fix replay_buffer_capacity in "
                f"config/rl_config.yaml to match the saved checkpoint, or "
                f"start a fresh buffer instead of resuming this one."
            )
        # RNG state is OPTIONAL on load: checkpoints written before this fix
        # won't have it, so those still load fine (buffer contents/priorities
        # restored, sampling RNG just starts fresh, exactly the prior
        # behavior) rather than crashing on a missing key.
        if "rng_state" in data.files:
            import json as _json
            self._rng.bit_generator.state = _json.loads(str(data["rng_state"][0]))

        state_dim = int(data["state_dim"])
        if state_dim == -1:
            # Saved buffer was empty (never lazily-initialized) -- nothing
            # further to restore.
            return
        self._state_dim = state_dim
        self.states = data["states"]
        self.actions = data["actions"]
        self.rewards = data["rewards"]
        self.next_states = data["next_states"]
        self.dones = data["dones"]
        self.frame = int(data["frame"])
        self.tree.tree = data["tree_array"]
        self.tree.data_pointer = int(data["data_pointer"])
        self.tree.n_entries = int(data["n_entries"])
