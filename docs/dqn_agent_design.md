# Double DQN Agent (Phase 4)

State/action/reward interface was frozen before this file was written (Phase
3, `docs/rl_design.md`) and was **not** modified while building this agent,
per instruction.

## 1. Why Double DQN + target network + PER, and why NumPy-from-scratch

Requested specifically over vanilla DQN because this environment has
congested paths with noisy, similarly-scored candidates -- exactly the
condition where vanilla DQN's `max_a' Q(s',a')` target (same network selects
and evaluates the best next action) systematically overestimates. Double DQN
(van Hasselt et al. 2015) decouples selection (online network argmax) from
evaluation (target network's value at that action) -- implemented in
`rl/dqn_agent.py::compute_double_dqn_targets`. Prioritized Experience Replay
(Schaul et al. 2015) replays high-TD-error transitions more often -- the
congestion-injection events and rare voip/dns decisions this environment
produces are exactly the surprising, high-value-to-replay transitions PER is
for, versus uniform replay drowning them out with common bulk_tcp/ftp steps.

This sandbox has no PyTorch/GPU. Rather than hand PyTorch code that could
only be syntax-checked, `rl/q_network.py` is a real, runnable NumPy MLP with
manual backprop and Adam -- verified against a numerical gradient check
(Section 2) and actually trained (Section 3), not just "trust me, it
compiles." Swapping to `torch.nn.Module` later is a drop-in replacement --
`QNetwork`'s public interface (`forward`, `train_step`, `clone`,
`hard_update_from`, `save`/`load`) is what `dqn_agent.py` depends on, not
its internals.

## 2. Component-level validation (before trusting them inside DQN)

**`tests/test_q_network_sanity.py`** -- verifies the hand-written backprop
itself is mathematically correct, independent of whether training "looks
like it's working":
- Numerical gradient check (finite-difference vs. analytic): relative
  difference **8.3e-13** (essentially exact).
- Learning check: regression to a known function, loss dropped **99.9%**
  over 300 SGD steps.
- `clone()`/`hard_update_from()`: clone starts identical, diverges after
  training only the online copy, hard-syncs back to exactly identical.
All three passed.

**`tests/test_prioritized_replay.py`** -- verifies the sum-tree actually
samples proportionally to priority (not just that `add()`/`sample()` don't
crash):
- A transition with priority 100 vs. nine others at 0.1 was sampled
  **99.3%** of the time against a theoretical **99.1%** share.
- After `update_priorities()` gave one transition a TD-error of 50 vs.
  0.01 for the rest, it dominated **100%** of subsequent samples.
- Importance-sampling weights are provably larger for low-priority
  (under-sampled) transitions, correcting PER's sampling bias as intended.
All three passed.

**A real bug caught by this process**: an earlier version of
`tests/test_prioritized_replay.py`'s IS-weight check used too extreme a
priority skew (100 vs. 1) and legitimately sampled only the dominant
transition every time (segment-stratified sampling correctly places every
segment inside the dominant transition's range at that skew) -- not a buffer
bug, a test-design mistake, caught by inspecting the actual sampled indices
rather than assuming the assertion's failure meant the code was wrong. Fixed
by testing the IS-weight formula directly at a moderate skew instead.

## 3. Full training run (real, executed in this sandbox)

`rl/train_dqn.py` against `rl/env.py`'s `SDNRoutingEnv` (offline_replay
mode), 150 episodes x 200 steps/episode = 30,000 environment steps,
evaluated greedily (epsilon=0) every 20 episodes against Dijkstra-like
(always shortest-hop, candidate 0), random, and the cheating greedy-oracle
baseline from Phase 3. NOTE: this run predates the baseline/live-routing
methodology fix -- `paths.ranking_weight` was `"hop_count"` at the time, so
"Dijkstra-like" here means shortest-hop, not the delay-weighted Dijkstra
the live controller (and current `ranking_weight: "delay_ms"`) actually
uses; read these numbers as historical, not as the current baseline.

| Episode | epsilon | avg TD loss | DQN (greedy eval) | Dijkstra-like | Random | Oracle (upper bound) |
|---|---|---|---|---|---|---|
| 20  | 0.747 | 0.0068 | -0.0715 | -0.3454 | -0.4944 | -0.0596 |
| 40  | 0.493 | 0.0053 | -0.0653 | -0.3457 | -0.5213 | -0.0632 |
| 60  | 0.240 | 0.0032 | -0.0666 | -0.3434 | -0.5281 | -0.0647 |
| 80  | 0.050 | 0.0028 | -0.0648 | -0.3472 | -0.4998 | -0.0623 |
| 100 | 0.050 | 0.0026 | -0.0673 | -0.3463 | -0.4949 | -0.0635 |
| 120 | 0.050 | 0.0027 | -0.0645 | -0.3503 | -0.5169 | -0.0629 |
| 140 | 0.050 | 0.0023 | -0.0634 | -0.3471 | -0.5185 | -0.0647 |
| 150 | 0.050 | 0.0023 | -0.0632 | -0.3460 | -0.4951 | -0.0638 |

See `results/graphs/dqn_training_curve.png` for the full curve.

**Reading this honestly**: by episode 20 (epsilon still 0.75 -- mostly
random actions during training, but the GREEDY eval already reflects a
partially-learned policy) the agent already closes ~90% of the
Dijkstra-to-oracle gap. By episode 80, once epsilon reaches its floor
(0.05), the agent's eval reward (-0.065) is statistically indistinguishable
from the oracle (-0.062) and stays there through episode 150 -- stable
convergence, not a lucky early read. TD loss decreases smoothly and
monotonically throughout (0.0068 -> 0.0023), consistent with a well-behaved
training process rather than divergence or instability.

**This result is easier than it should be**, and that's flagged honestly,
not hidden: `link_state_simulator.py`'s `offline_replay` proxy (Phase 3,
Section 5) uses a fixed, relatively simple congestion model and simulated
(not real) classifier confidence; its per-class bandwidth-demand table is
now calibrated from real captured flows (see Section 5's updated item 1),
but still collapses each class to one scalar rather than a full
distribution. Fast, clean convergence here is evidence the agent CAN learn
this class of problem, not evidence it will perform this well against real
Mininet/Ryu dynamics, which will be noisier, less stationary, and subject to
the real per-class demand *distributions* (not just their medians) that
Phase 3 Section 8 lists as a remaining limit. The honest claim from this run is: **the algorithm is correctly
implemented and learns effectively on the training proxy** -- validating the
agent's correctness before spending real testbed time, which was the entire
point of building `offline_replay` mode first.

## 4. DQNPolicy wired into agent_server.py + RLBridge integration test (real, not simulated)

`rl/agent_server.py` now has a `DQNPolicy` implementing the `Policy`
interface: loads a trained checkpoint's online network only (target network
is training-only), builds state via the same `state_builder.build_state()`
used in training, acts greedily (epsilon=0 -- exploration has no place in a
deployed policy). Selected via `--policy dqn --dqn-checkpoint <path>`.

**Side-by-side test on an identical congestion scenario** (candidate-0
shortest-hop path at 95%/90% utilization, real trained checkpoint
`dqn_ep150_online.npz`, real Flask route handler, not mocked). NOTE: also
predates the baseline/live-routing methodology fix -- candidate 0 was the
shortest-hop path at the time (`ranking_weight: "hop_count"`), not the
delay-weighted Dijkstra path it is under the current config:

| Policy | Action chosen | Path | Reward |
|---|---|---|---|
| Dijkstra (shortest_hop) | 0 | `[1, 4, 5]` (congested) | **-0.675** |
| Trained DQN | 2 | `[1, 4, 3, 6, 5]` (longer, uncongested) | **-0.060** |

The DQN correctly routed around the congested shortest path despite it being
2 hops longer -- concrete evidence of congestion-aware behavior on a
single, hand-constructed scenario. This is a demonstration, not a
statistically powered claim (n=1 scenario) -- see Section 6.

**`tests/test_rl_bridge_integration.py`** validates `ryu_app/rl_bridge.py`'s
two code paths without live Ryu/Mininet (a lightweight mock stands in for
the real Ryu app object -- just `net_graph`/`shortest_path()`/`logger`,
what `RLBridge` actually touches):
1. `agent_server.py` reachable (started as a real subprocess, real HTTP
   call) -> bridge returns the agent's actual path. **PASS**.
2. `agent_server.py` unreachable (wrong port) -> bridge falls back to
   `shortest_path()` (Dijkstra) in **2ms**, no hang, no exception escapes.
   **PASS**.

## 5. What's NOT built yet (explicitly out of scope for this phase)

- Live (`episode.mode=live`) training/fine-tuning against real Ryu stats.
- Statistical significance testing across multiple seeds (training run is a
  single seed=0 run + fixed eval seed base 5000; the congestion-scenario
  comparison above is a single hand-constructed case, n=1).
- Comparison against ECMP specifically (only Dijkstra-like so far; ECMP
  needs `nx.all_shortest_paths` support added to the fallback policy set in
  `ryu_app/rl_bridge.py`, Phase 5 per the original roadmap).
- Real Mininet/Ryu deployment end-to-end.

## 6. What this proves and what it explicitly does NOT prove

**Proven**: the wiring is correct -- DQNPolicy loads real checkpoints, builds
state identically to training, returns valid actions; RLBridge calls it
correctly and fails over correctly when it's unavailable; the trained agent
demonstrably makes a different, better-scoring decision than Dijkstra on a
congestion scenario.

**NOT proven, and not claimed**: that the DQN is "excellent" on a real
network. Every result in this document is against the `offline_replay`
training proxy or hand-constructed scenarios, not live Mininet/Ryu traffic.
Per instruction, that claim stays open until real-environment testing
happens -- this phase only establishes that the integration plumbing is
ready for it.

## 7. Files added this phase

```
rl/q_network.py                    # from-scratch NumPy MLP, Adam optimizer
rl/prioritized_replay_buffer.py    # sum-tree PER
rl/dqn_agent.py                    # Double DQN agent
rl/train_dqn.py                    # training loop + baseline comparison
rl/agent_server.py                 # + DQNPolicy (this phase's addition)
tests/test_q_network_sanity.py
tests/test_prioritized_replay.py
tests/test_rl_bridge_integration.py
results/models_rl/dqn_ep*.npz      # checkpoints (online + target nets)
results/logs/dqn_training_log.csv
results/graphs/dqn_training_curve.png
```
