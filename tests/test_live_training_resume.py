#!/usr/bin/env python3
"""
test_live_training_resume.py -- proves DoubleDQNAgent.save(save_training_state=True)
+ DoubleDQNAgent.load_full() actually let training resume from exactly where it
left off (epsilon, train_step_count, env_step_count, and the full
PrioritizedReplayBuffer incl. PER priorities and the beta-annealing frame
counter), not just that the weight files round-trip.

Three checks:
  1. Full resume: save mid-training state, load it back with load_full(), and
     confirm epsilon/train_step_count/env_step_count/buffer contents/PER
     priorities/sum-tree bookkeeping are all EXACTLY restored -- and that the
     restored agent can sample a training batch immediately without needing
     min_buffer_size_before_training transitions collected again.
  2. Backward compatibility: load_full() on an OLD checkpoint that only has
     weights (no _meta.json/_buffer.npz) must behave exactly like the
     original load() -- no crash, resumed=False, sane defaults.
  3. Capacity mismatch: loading a saved buffer into an agent configured with
     a different replay_buffer_capacity must raise a clear error instead of
     silently misaligning the sum-tree against the transition arrays.

Run: python3 tests/test_live_training_resume.py
"""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rl"))
from dqn_agent import DoubleDQNAgent  # noqa: E402


def make_dqn_cfg(replay_buffer_capacity=50):
    return {
        "hidden_layers": [8, 8],
        "learning_rate": 0.001,
        "gamma": 0.95,
        "batch_size": 4,
        "replay_buffer_capacity": replay_buffer_capacity,
        "min_buffer_size_before_training": 10,
        "target_update_every": 5,
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_decay_steps": 100,
        "per_alpha": 0.6,
        "per_beta_start": 0.4,
        "per_beta_frames": 100,
        "per_epsilon": 1e-6,
    }


def full_resume_check():
    print("=== Test 1: full training-state resume is exact ===")
    tmp = Path(tempfile.mkdtemp())
    try:
        cfg = make_dqn_cfg()
        state_dim, action_dim = 6, 3
        agent = DoubleDQNAgent(state_dim, action_dim, cfg, seed=0)

        rng = np.random.default_rng(42)
        # Drive the agent through enough real steps that epsilon has decayed,
        # train_step_count has advanced, the buffer holds transitions with
        # NON-uniform priorities (via update_priorities), and the PER beta
        # frame counter has moved -- i.e. actual mid-training state, not the
        # freshly-constructed defaults.
        for _ in range(30):
            s = rng.random(state_dim)
            ns = rng.random(state_dim)
            a = int(rng.integers(0, action_dim))
            r = float(rng.normal())
            agent.remember(s, a, r, ns, done=False)
            agent.decay_epsilon()
            agent.train_step()

        assert len(agent.buffer) == 30
        assert agent.train_step_count > 0
        assert agent.env_step_count == 30
        assert agent.epsilon < cfg["epsilon_start"]

        prefix = str(tmp / "live")
        agent.save(prefix, save_training_state=True)

        for suffix in ("_online.npz", "_target.npz", "_meta.json", "_buffer.npz"):
            assert Path(f"{prefix}{suffix}").exists(), f"missing {suffix}"

        restored = DoubleDQNAgent.load_full(prefix, cfg)

        ok = True
        ok &= restored.resumed is True
        ok &= restored.epsilon == agent.epsilon
        ok &= restored.train_step_count == agent.train_step_count
        ok &= restored.env_step_count == agent.env_step_count
        ok &= len(restored.buffer) == len(agent.buffer)
        ok &= restored.buffer.frame == agent.buffer.frame
        ok &= np.array_equal(restored.buffer.states, agent.buffer.states)
        ok &= np.array_equal(restored.buffer.actions, agent.buffer.actions)
        ok &= np.array_equal(restored.buffer.rewards, agent.buffer.rewards)
        ok &= np.array_equal(restored.buffer.next_states, agent.buffer.next_states)
        ok &= np.array_equal(restored.buffer.dones, agent.buffer.dones)
        ok &= np.array_equal(restored.buffer.tree.tree, agent.buffer.tree.tree)
        ok &= restored.buffer.tree.data_pointer == agent.buffer.tree.data_pointer
        ok &= restored.buffer.tree.n_entries == agent.buffer.tree.n_entries

        # Restored agent must be able to train immediately (buffer already
        # above min_buffer_size_before_training) -- this is the entire point
        # of resuming instead of re-collecting transitions from scratch.
        loss = restored.train_step()
        ok &= loss is not None

        print(f"  epsilon match: {restored.epsilon} == {agent.epsilon}")
        print(f"  train_step_count match: {restored.train_step_count} == {agent.train_step_count}")
        print(f"  env_step_count match: {restored.env_step_count} == {agent.env_step_count}")
        print(f"  buffer size/frame/tree/pointer all match, resumed=True, "
              f"immediate train_step() succeeded -> {'PASS' if ok else 'FAIL'}")
        return ok
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def backward_compat_old_checkpoint_check():
    print("\n=== Test 2: load_full() on an old weights-only checkpoint doesn't break ===")
    tmp = Path(tempfile.mkdtemp())
    try:
        cfg = make_dqn_cfg()
        agent = DoubleDQNAgent(6, 3, cfg, seed=0)
        prefix = str(tmp / "old_offline_ckpt")
        agent.save(prefix)  # OLD behavior: save_training_state defaults to False

        assert not Path(f"{prefix}_meta.json").exists()
        assert not Path(f"{prefix}_buffer.npz").exists()

        restored = DoubleDQNAgent.load_full(prefix, cfg)
        ok = (restored.resumed is False
              and restored.train_step_count == 0
              and restored.env_step_count == cfg["epsilon_decay_steps"]
              and restored.epsilon == cfg["epsilon_end"]
              and len(restored.buffer) == 0)
        print(f"  resumed=False, weights-only defaults applied, no crash -> "
              f"{'PASS' if ok else 'FAIL'}")
        return ok
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def capacity_mismatch_check():
    print("\n=== Test 3: replay buffer capacity mismatch raises a clear error ===")
    tmp = Path(tempfile.mkdtemp())
    try:
        cfg_50 = make_dqn_cfg(replay_buffer_capacity=50)
        agent = DoubleDQNAgent(6, 3, cfg_50, seed=0)
        for _ in range(5):
            agent.remember(np.zeros(6), 0, 0.0, np.zeros(6), False)
        prefix = str(tmp / "live")
        agent.save(prefix, save_training_state=True)

        cfg_100 = make_dqn_cfg(replay_buffer_capacity=100)
        raised = False
        msg = ""
        try:
            DoubleDQNAgent.load_full(prefix, cfg_100)
        except ValueError as e:
            raised = True
            msg = str(e)

        ok = raised and "capacity" in msg.lower()
        print(f"  capacity mismatch (50 saved vs 100 configured) raised ValueError: "
              f"{raised} -> {'PASS' if ok else 'FAIL'}")
        if raised:
            print(f"  error message: {msg[:100]}...")
        return ok
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    r1 = full_resume_check()
    r2 = backward_compat_old_checkpoint_check()
    r3 = capacity_mismatch_check()
    all_ok = r1 and r2 and r3
    print(f"\n=== Overall: {'ALL TESTS PASSED' if all_ok else 'FAILURES DETECTED'} ===")
    sys.exit(0 if all_ok else 1)
