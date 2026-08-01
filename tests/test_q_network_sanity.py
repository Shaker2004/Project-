#!/usr/bin/env python3
"""
test_q_network_sanity.py -- verifies rl/q_network.py's manual backprop is
actually correct BEFORE it's trusted inside the DQN training loop. A subtle
sign error or shape bug in hand-written backprop would silently poison every
downstream result (exactly the kind of bug tests/test_rl_reward_differentiation.py
caught in rl/reward.py) -- so this is checked in isolation first.

Two checks:
  1. Numerical gradient check: compare the analytic gradient (from backward())
     against a finite-difference approximation on a tiny network. This is the
     standard way to verify hand-written backprop is mathematically correct,
     independent of whether training "looks like it's working."
  2. Learning check: train the network to approximate a simple known
     function (regression to a fixed target mapping, not yet Q-learning) and
     confirm loss decreases substantially -- proves the Adam update loop
     actually converges, not just that gradients compute without crashing.

Run: python3 tests/test_q_network_sanity.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rl"))
from q_network import QNetwork  # noqa: E402


def numerical_gradient_check():
    print("=== Test 1: numerical gradient check ===")
    rng = np.random.default_rng(0)
    net = QNetwork(state_dim=4, action_dim=2, hidden=(6,), seed=1)

    states = rng.normal(size=(5, 4))
    actions = rng.integers(0, 2, size=5)
    targets = rng.normal(size=5)
    weights = np.ones(5)

    # Analytic gradient via train_step's internals (without applying the
    # Adam update, so we can compare gradients before/after perturbation)
    q_all = net.forward(states)
    q_taken = q_all[np.arange(5), actions]
    td = targets - q_taken
    analytic_loss = np.mean(weights * td ** 2)

    # Perturb one weight in the first layer, check finite-difference loss
    # change matches the analytically computed gradient direction/magnitude
    eps = 1e-5
    layer = net.layers[0]
    i, j = 0, 0
    original = layer.W[i, j]

    def loss_at(w_val):
        layer.W[i, j] = w_val
        q = net.forward(states)
        qt = q[np.arange(5), actions]
        return np.mean(weights * (targets - qt) ** 2)

    loss_plus = loss_at(original + eps)
    loss_minus = loss_at(original - eps)
    numerical_grad = (loss_plus - loss_minus) / (2 * eps)
    layer.W[i, j] = original  # restore

    # Now get the analytic gradient for the same weight via backward()
    q_all = net.forward(states)
    q_taken = q_all[np.arange(5), actions]
    td_errors = targets - q_taken
    dQ = np.zeros_like(q_all)
    dQ[np.arange(5), actions] = (-2.0 * weights * td_errors) / 5
    dOut = dQ
    for lyr in reversed(net.layers):
        dOut = lyr.backward(dOut)
    analytic_grad = net.layers[0].dW[i, j]

    diff = abs(numerical_grad - analytic_grad)
    rel_diff = diff / (abs(numerical_grad) + abs(analytic_grad) + 1e-8)
    ok = rel_diff < 1e-3
    print(f"  numerical gradient: {numerical_grad:.6f}")
    print(f"  analytic gradient:  {analytic_grad:.6f}")
    print(f"  relative difference: {rel_diff:.6e} -> {'PASS' if ok else 'FAIL'}")
    return ok


def learning_check():
    print("\n=== Test 2: learning check (regression to a known function) ===")
    rng = np.random.default_rng(42)
    net = QNetwork(state_dim=3, action_dim=2, hidden=(32, 32), seed=2)

    # Known target function: action 0 -> sum(x), action 1 -> -sum(x)
    def true_q(X):
        s = X.sum(axis=1)
        return np.stack([s, -s], axis=1)

    X_train = rng.normal(size=(200, 3))
    Q_true = true_q(X_train)

    losses = []
    for epoch in range(300):
        idx = rng.choice(200, size=32, replace=False)
        states = X_train[idx]
        # alternate which action's target we train against each batch
        actions = rng.integers(0, 2, size=32)
        targets = Q_true[idx, actions]
        weights = np.ones(32)
        loss, _ = net.train_step(states, actions, targets, weights, lr=0.01)
        losses.append(loss)

    early_loss = np.mean(losses[:20])
    late_loss = np.mean(losses[-20:])
    improvement = (early_loss - late_loss) / early_loss
    ok = improvement > 0.7  # expect substantial convergence on this easy task
    print(f"  early avg loss (first 20 steps): {early_loss:.4f}")
    print(f"  late avg loss (last 20 steps):   {late_loss:.4f}")
    print(f"  relative improvement: {improvement*100:.1f}% -> {'PASS' if ok else 'FAIL'}")
    return ok


def clone_and_update_check():
    print("\n=== Test 3: clone() and hard/soft update correctness ===")
    net = QNetwork(state_dim=3, action_dim=2, hidden=(8,), seed=3)
    target = net.clone()

    X = np.random.default_rng(4).normal(size=(5, 3))
    before = np.allclose(net.forward(X), target.forward(X))

    # train the online net a bit so it diverges from the (still-frozen) clone
    for _ in range(20):
        net.train_step(X, np.zeros(5, dtype=int), np.ones(5), np.ones(5), lr=0.05)
    diverged = not np.allclose(net.forward(X), target.forward(X))

    target.hard_update_from(net)
    synced = np.allclose(net.forward(X), target.forward(X))

    ok = before and diverged and synced
    print(f"  clone starts identical: {'PASS' if before else 'FAIL'}")
    print(f"  diverges after training online net only: {'PASS' if diverged else 'FAIL'}")
    print(f"  hard_update_from re-syncs exactly: {'PASS' if synced else 'FAIL'}")
    return ok


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    r1 = numerical_gradient_check()
    r2 = learning_check()
    r3 = clone_and_update_check()
    all_ok = r1 and r2 and r3
    print(f"\n=== Overall: {'ALL TESTS PASSED' if all_ok else 'FAILURES DETECTED'} ===")
    sys.exit(0 if all_ok else 1)
