# Generalization Design: Multi-Topology Training and Holdout Benchmarking

Companion doc to `docs/topology_design.md` (which first flagged this risk,
lines ~130-152) and `docs/code_review_findings.md` Round 10 (which fixes
it). Read that Round 10 entry for the full narrative; this doc is the
reference for the design itself.

## 1. The problem

`docs/topology_design.md` already warned, when the original topology was
designed: 12 switches is small enough that an agent could partially
*memorize* per-pair optimal routes instead of learning a generalizable
routing policy, and the congestion-injection schedule
(`config/topology_config.yaml`'s `congestion_injection` block) was scripted
enough to make that memorization easier. There was no second topology and
no holdout set anywhere in the project to actually measure whether this was
happening.

## 2. The four topologies

All four are the same circulant-graph construction
(`topology/graph_utils.py::build_circulant_edges`, unmodified) with
`ring_step=1`, `chord_step=3`, `chord_stride=2` — only `num_switches`
differs. Verified in-sandbox for all four (connected, biconnected, uniform
degree 3):

| name              | switches | edges | diameter | split    | topo_config                                    |
|-------------------|---------:|------:|---------:|----------|-------------------------------------------------|
| mesh6_small       |        6 |     9 |        2 | train    | `config/topology_config_small.yaml`             |
| mesh12            |       12 |    18 |        4 | train    | `config/topology_config.yaml` (original, unchanged) |
| mesh16_holdout    |       16 |    24 |        5 | holdout  | `config/topology_config_holdout_medium.yaml`    |
| mesh20_holdout    |       20 |    30 |        6 | holdout  | `config/topology_config_holdout_large.yaml`     |

Split assignment (`config/topology_variants.yaml`) is deliberately
interleaved by size, not "small ones train, big ones test" — mesh16 sits
*between* the two training sizes (6, 12), so the holdout set tests both
interpolation (16) and extrapolation (20), not only extrapolation.

Each topology has its own `link_overrides` (bottleneck / fast-path / medium
links chosen from that topology's real edge list) and its own
`congestion_injection` schedule with different probabilities, target links,
and bandwidth-reduction ranges — the four topologies present four
qualitatively different congestion regimes, not one schedule rescaled by
network size.

## 3. Why one shared DQN agent can train across differently-sized topologies

The observation vector's dimension depends only on
`(num_traffic_classes, k_paths)` — both global constants from
`config/rl_config.yaml`, never on `num_switches`. Verified empirically:
`state_dim=29` for every one of the four topologies above, from 6 to 20
switches. `k_paths` (the action space size) is likewise fixed globally at
3. This means a single `DoubleDQNAgent` (`rl/dqn_agent.py`, unmodified) can
be stepped against any of the four topologies' `SDNRoutingEnv` instances
without any architecture change — the RL algorithm itself does not need to
know how big the network is.

## 4. `cutoff_hops` must scale with topology diameter

`rl/path_precompute.py` searches simple paths up to `cutoff_hops` hops to
build each switch pair's k=3 candidate list. The original global default
(6, from `config/rl_config.yaml`, tuned for the 12-switch topology's
diameter of 4) is not enough margin for the 20-switch holdout topology
(diameter 6): verified empirically that 20 of 380 directed switch pairs
fall short of k=3 candidates at cutoff=6. Each topology in
`topology_variants.yaml` therefore records its own `cutoff_hops`
(diameter + 2, the same margin convention `topology_config.yaml`'s original
comment already used), applied via `path_precompute.py --cutoff-hops` and
`SDNRoutingEnv(cutoff_hops_override=...)`. This does not change the action
space (still k=3 everywhere) — only how hard the precompute step searches
before giving up.

## 5. The congestion-determinism bug found while implementing this

Found while wiring up per-episode congestion diversity across topologies:
`LinkStateSimulator.rng` was seeded once at construction (hardcoded default
`seed=0`) and `reset()` never touched it. Every episode, in every training
run, in every comparison, across the whole codebase, replayed the
byte-identical congestion-injection draw sequence regardless of episode
seed. Fixed by having `LinkStateSimulator.reset(seed=...)` reseed `self.rng`
when a seed is given, and `SDNRoutingEnv.reset(seed=...)` pass its seed
through. Full before/after evidence is in
`docs/code_review_findings.md` Round 10, finding #5.

## 6. Training and benchmarking

- `rl/train_dqn.py` — **unchanged**, single topology
  (`config/topology_config.yaml`), exactly as before.
- `rl/train_dqn_multi_topology.py` — **new**, trains one shared agent across
  the `train` split only (mesh12 + mesh6_small), sampling a topology per
  episode. Holdout topologies are never touched by this script.
- `rl/benchmark_generalization.py` — **new**, evaluates one trained
  checkpoint against *all four* topologies (train and holdout), using the
  same paired same-seed methodology `rl/compare_dqn_vs_dijkstra.py` already
  validated for fairness. Reports each topology's DQN/Dijkstra/random/
  oracle reward, tagged `seen=True|False`, and an "oracle minus DQN" gap
  comparison between the seen and unseen groups — a large gap increase on
  unseen topologies is the generalization-failure signal; a small,
  comparable gap on both is the signature of a transferable policy.

## 7. What a 60-episode smoke run showed (not a publication result)

A 60-episode run of `train_dqn_multi_topology.py` (far below
`rl_config.yaml`'s intended 500) followed by `benchmark_generalization.py`
showed DQN beating both Dijkstra and random on every topology including
both never-trained-on holdout ones, with a modest seen/unseen oracle-gap
difference (+0.0042 vs +0.0100). This is only evidence that the *machinery*
works end-to-end, not a generalization claim for the paper — a full
500+ episode run (and possibly hyperparameter retuning for the
multi-topology setting) is needed before drawing conclusions, per
`docs/code_review_findings.md` Round 10's "what this fix explicitly does
not claim" section.

## 8. Real Mininet counterpart (live network, not the simulator)

Everything in sections 1-8 runs on `rl/env.py`'s pure-Python mathematical
simulator (`LinkStateSimulator`) -- **no Mininet, no Ryu, no real packets**.
That's a real, disclosed limitation: it proves the training/benchmarking
*machinery* works end-to-end, not that the resulting policy transfers to
real network behavior.

**`experiments/generalization_benchmark_mininet.py`** (new) is the live
counterpart: it loops `experiments/compare_rl_dijkstra_hops_mininet.py`'s
already-reviewed real Mininet A/B (real `ryu-manager`, real OVS, real
`iperf3`/`ping`) across every topology in `config/topology_variants.yaml`
against one frozen checkpoint, tags each result `seen_during_training`
True/False, and reports the same seen-vs-unseen roll-up as
`rl/benchmark_generalization.py` but on real throughput/RTT/loss/hop-count
instead of simulated reward.

**A real bug found while wiring this up**: `rl/agent_server.py` (the live
Flask service `ryu_app`/`rl_bridge.py` actually calls for routing
decisions) always read its precomputed-paths cache from
`rl_config.yaml`'s `paths.cache_path` regardless of what `--topo-config`
it was launched with. Launching it against any topology other than the
default 12-switch one would load the WRONG topology's path cache --
correctly caught as a fingerprint mismatch (fails loudly, per this
project's established "FIX (silent drift)" pattern already in `env.py`/
`agent_server.py`), but it meant agent_server.py could not actually SERVE
any topology other than the default one at all. Fixed the same way as
`rl/env.py`'s equivalent fix (Section 4): `load_state()` and `main()`
gained optional `cache_path_override`/`--paths-cache` and
`cutoff_hops_override`/`--cutoff-hops` (default `None` = old behavior,
every existing single-topology invocation of `rl/agent_server.py` is
unaffected). `experiments/compare_rl_dijkstra_hops_mininet.py::run_mode()`
was extended the same additive way so both the single-topology script and
the new multi-topology one can pass these through to the `agent_server.py`
subprocess they launch.

**Disclosed limitation of this addition specifically**: this project's own
sandbox has networking disabled and cannot run Mininet/OVS/Ryu at all, so
`experiments/generalization_benchmark_mininet.py` was syntax-checked
(`py_compile`) and its pre-Mininet logic (topology loading, host-pair
generation, cache-path resolution) was exercised end-to-end against the
real `config/topology_variants.yaml` in this sandbox -- confirmed correct
host counts (12/24/32/40 hosts for 6/12/16/20 switches) and valid pairs for
every topology -- but the script was **not** run against a real Mininet
instance. Same disclosed limitation `experiments/mininet_ab_test.py`'s own
docstring already states for itself; run it on your own Mininet lab
machine and read the first run's output carefully, same as any new lab
script.

## 9. Adding more topologies later

Add a new `config/topology_config_*.yaml` (any `num_switches`, following
the pattern in section 2), precompute its paths
(`python3 rl/path_precompute.py --topo-config <file> --out-path <cache> --cutoff-hops <diameter+2>`),
and add an entry to `config/topology_variants.yaml` under `train` or
`holdout`. `tests/test_topology_variants.py` will catch a mistaken overlap,
cache-path collision, or missing file at test time rather than silently at
training time.
