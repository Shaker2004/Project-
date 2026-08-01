#!/usr/bin/env python3
"""
q_network.py -- Q-network implemented from scratch in NumPy (manual forward
pass, manual backprop, manual Adam optimizer). No PyTorch/GPU available in
this sandbox, so rather than write torch code that can only be syntax-checked
here, this is a real, runnable implementation whose learning behavior can be
(and is, see tests/test_q_network_sanity.py and rl/train_dqn.py's actual
training run) verified for real in this environment.

Architecture: state_dim -> 128 -> 128 -> action_dim, ReLU hidden activations,
linear output (raw Q-values, no output activation -- standard for DQN).

INTERFACE (frozen alongside state/action/reward per the instruction not to
change any of this once rl/dqn_agent.py starts consuming it):
    net = QNetwork(state_dim, action_dim)
    q_values = net.forward(states)                  # (N, state_dim) -> (N, action_dim)
    loss, td_errors = net.train_step(states, actions, targets, weights, lr)
    net2 = net.clone()                               # deep copy, for target network
    net.soft_update_from(other, tau)                 # Polyak averaging target update
    net.hard_update_from(other)                      # full copy target update
    net.save(path) / QNetwork.load(path)
"""
import numpy as np


def _he_init(fan_in, fan_out, rng):
    """He initialization -- standard for ReLU networks, avoids vanishing/
    exploding activations at the start of training more reliably than plain
    random-normal init would for a from-scratch implementation."""
    std = np.sqrt(2.0 / fan_in)
    return rng.normal(0, std, size=(fan_in, fan_out)).astype(np.float64)


class DenseLayer:
    def __init__(self, in_dim, out_dim, rng, activation="relu"):
        self.W = _he_init(in_dim, out_dim, rng)
        self.b = np.zeros(out_dim, dtype=np.float64)
        self.activation = activation
        # Adam moment estimates
        self.mW = np.zeros_like(self.W); self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b); self.vb = np.zeros_like(self.b)
        self._x_cache = None
        self._z_cache = None

    def forward(self, X):
        self._x_cache = X
        z = X @ self.W + self.b
        self._z_cache = z
        if self.activation == "relu":
            return np.maximum(0, z)
        return z  # linear (output layer)

    def backward(self, dOut):
        """dOut: gradient of loss w.r.t. this layer's OUTPUT (post-activation).
        Returns gradient w.r.t. this layer's INPUT, and stores dW/db."""
        if self.activation == "relu":
            dZ = dOut * (self._z_cache > 0)
        else:
            dZ = dOut
        self.dW = self._x_cache.T @ dZ
        self.db = dZ.sum(axis=0)
        dX = dZ @ self.W.T
        return dX

    def adam_step(self, lr, t, beta1=0.9, beta2=0.999, eps=1e-8):
        for param, grad, m_name, v_name in [("W", self.dW, "mW", "vW"),
                                             ("b", self.db, "mb", "vb")]:
            m = getattr(self, m_name)
            v = getattr(self, v_name)
            m[:] = beta1 * m + (1 - beta1) * grad
            v[:] = beta2 * v + (1 - beta2) * (grad ** 2)
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            update = lr * m_hat / (np.sqrt(v_hat) + eps)
            setattr(self, param, getattr(self, param) - update)

    def clone(self):
        new = DenseLayer.__new__(DenseLayer)
        new.W = self.W.copy(); new.b = self.b.copy()
        new.activation = self.activation
        new.mW = self.mW.copy(); new.vW = self.vW.copy()
        new.mb = self.mb.copy(); new.vb = self.vb.copy()
        new._x_cache = None; new._z_cache = None
        return new


class QNetwork:
    def __init__(self, state_dim: int, action_dim: int, hidden=(128, 128), seed=0):
        rng = np.random.default_rng(seed)
        dims = [state_dim] + list(hidden) + [action_dim]
        self.layers = []
        for i in range(len(dims) - 1):
            activation = "relu" if i < len(dims) - 2 else "linear"
            self.layers.append(DenseLayer(dims[i], dims[i + 1], rng, activation))
        self.state_dim = state_dim
        self.action_dim = action_dim
        self._adam_t = 0

    def forward(self, states) -> np.ndarray:
        X = np.asarray(states, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        for layer in self.layers:
            X = layer.forward(X)
        return X

    def train_step(self, states, actions, targets, weights, lr=1e-3):
        """states: (N, state_dim); actions: (N,) int; targets: (N,) float
        (the Double-DQN TD target, computed by dqn_agent.py); weights: (N,)
        PER importance-sampling weights. Returns (mean_weighted_loss, td_errors).
        Loss = mean(w_i * (target_i - Q(s_i,a_i))^2) -- see module docstring
        for why plain weighted MSE was chosen over Huber for this from-scratch
        implementation (simpler manual gradient, still standard practice).
        """
        N = len(states)
        q_all = self.forward(states)                       # (N, action_dim)
        actions = np.asarray(actions, dtype=np.int64)
        q_taken = q_all[np.arange(N), actions]              # (N,)
        targets = np.asarray(targets, dtype=np.float64)
        weights = np.asarray(weights, dtype=np.float64)

        td_errors = targets - q_taken                        # (N,) for PER priorities
        loss = np.mean(weights * td_errors ** 2)

        # dLoss/dQ(s,a) = -2 * w_i * td_error_i / N, zero for non-taken actions
        dQ = np.zeros_like(q_all)
        dQ[np.arange(N), actions] = (-2.0 * weights * td_errors) / N

        dOut = dQ
        for layer in reversed(self.layers):
            dOut = layer.backward(dOut)

        self._adam_t += 1
        for layer in self.layers:
            layer.adam_step(lr, self._adam_t)

        return float(loss), td_errors

    # ------------------------------------------------------------------ #
    def clone(self) -> "QNetwork":
        new = QNetwork.__new__(QNetwork)
        new.layers = [l.clone() for l in self.layers]
        new.state_dim = self.state_dim
        new.action_dim = self.action_dim
        new._adam_t = self._adam_t
        return new

    def hard_update_from(self, other: "QNetwork"):
        for lyr, other_lyr in zip(self.layers, other.layers):
            lyr.W = other_lyr.W.copy()
            lyr.b = other_lyr.b.copy()

    def soft_update_from(self, other: "QNetwork", tau: float):
        """Polyak averaging: target = tau*online + (1-tau)*target."""
        for lyr, other_lyr in zip(self.layers, other.layers):
            lyr.W = tau * other_lyr.W + (1 - tau) * lyr.W
            lyr.b = tau * other_lyr.b + (1 - tau) * lyr.b

    def save(self, path: str):
        """FIX (checkpoint resume was not a real resume): previously only
        W/b were persisted, so a reloaded network's Adam moment estimates
        (mW/vW/mb/vb) and step counter (_adam_t) silently reset to zero.
        Weights/buffer/counters round-tripped exactly, but the very next
        train_step() after a "resume" produced different updates than an
        uninterrupted run would have -- same loss, diverging weights. Now
        persists mW/vW/mb/vb per layer plus _adam_t so a resumed network's
        next optimizer step is bit-identical to the uninterrupted case."""
        flat = {}
        for i, layer in enumerate(self.layers):
            flat[f"W{i}"] = layer.W
            flat[f"b{i}"] = layer.b
            flat[f"mW{i}"] = layer.mW
            flat[f"vW{i}"] = layer.vW
            flat[f"mb{i}"] = layer.mb
            flat[f"vb{i}"] = layer.vb
        np.savez(path, state_dim=self.state_dim, action_dim=self.action_dim,
                  n_layers=len(self.layers), adam_t=self._adam_t, **flat)

    @classmethod
    def load(cls, path: str) -> "QNetwork":
        data = np.load(path)
        state_dim, action_dim = int(data["state_dim"]), int(data["action_dim"])
        n_layers = int(data["n_layers"])
        hidden = []
        dims = []
        for i in range(n_layers):
            dims.append(data[f"W{i}"].shape)
        hidden = [d[1] for d in dims[:-1]]
        net = cls(state_dim, action_dim, hidden=tuple(hidden))
        # Adam state (mW/vW/mb/vb/adam_t) is OPTIONAL on load, so checkpoints
        # written before this fix (weights-only) still load fine -- they just
        # resume with a cold optimizer, same as before, rather than crashing.
        has_adam_state = "mW0" in data.files
        for i, layer in enumerate(net.layers):
            layer.W = data[f"W{i}"]
            layer.b = data[f"b{i}"]
            if has_adam_state:
                layer.mW = data[f"mW{i}"]
                layer.vW = data[f"vW{i}"]
                layer.mb = data[f"mb{i}"]
                layer.vb = data[f"vb{i}"]
        net._adam_t = int(data["adam_t"]) if "adam_t" in data.files else 0
        return net
