# DQN Environment Design (Phase 3) -- Environment First, Agent Second

**Note (correction added during review — this document's opening claim was
stale)**: this originally said "no agent code exists yet," written when that
was true, before Phase 4 built it. The agent now exists, is trained, and is
wired into serving (`rl/dqn_agent.py`, `rl/train_dqn.py`, `docs/dqn_agent_design.md`).
This document is kept as-is below because it accurately describes the
environment design work done BEFORE the agent, in the order it was actually
built (environment first, agent second, exactly as instructed at the time)
-- read it as a historical/design record of that phase, not as a claim
about the current state of `rl/`. For current status, see
`docs/dqn_agent_design.md` and `docs/code_review_findings.md`.

This document covers the environment: state, action, reward, episode
boundaries, and the Ryu-to-agent decision path -- built before a single
line of agent code, per the explicit instruction at the time.

## 1. Classification-pipeline check (the three points, nothing else touched)

1. **Same schema training/serving** -- unchanged, still holds (Phase 2 fix).
2. **Same feature contract offline/online** -- unchanged, still holds (Phase 2 fix).
3. **Classifier output stable and DQN-understandable** -- **found a real break,
   fixed it**: `ml/train_classifiers.py`'s `LabelEncoder` derived its
   class->index mapping from whatever classes were present in a given
   training CSV. A retrain missing one class (e.g. no `replay` flows that
   cycle) would silently shift every other class's index -- exactly what the
   state vector's traffic-class one-hot slot (Section 3 below) cannot
   tolerate, since it's built once and must stay stable across classifier
   retrains. Fixed via `canonical_class_list()` reading the fixed class order
   from `traffic_config.yaml` instead of the data. Proven by retraining with
   `replay`'s CSV deleted entirely and confirming `label_classes.json` still
   came out as the full, correctly-ordered 10-class list (see
   `docs/pipeline_design.md` Section 5.4 for the run output). Nothing else in
   the classification pipeline was touched.

## 2. Design credits (inspiration, not copied code)

- **Path-level metric aggregation and normalized weighted-cost reward**:
  adapted from Casas-Velasco et al., "DRSIR: A Deep Reinforcement Learning
  Approach for Routing in SDN" (IEEE TNSM 2021), via a student ns-3
  implementation found in the project knowledge (`context.md`) that
  documents DRSIR's formulas precisely: bottleneck bandwidth (min over
  path links), summed delay, combined loss probability, per-decision
  min-max normalization across candidate paths, and separating the network
  input (a categorical index) from reward-only signals. We generalized this
  from DRSIR's fixed 2-SD-pair/3-path toy setup to all 132 directed switch
  pairs on our 12-switch topology, added jitter and utilization terms, and
  replaced DRSIR's fixed β-weights with **per-traffic-class** weights (the
  spec's actual requirement -- DRSIR has no traffic classification input at
  all).
- **k-candidate-paths-precomputed-once, action = index into that list**:
  same pattern, same credit.
- **Separate REST process for model serving, Ryu never blocks on inference**:
  same pattern already used for `online_classifier/serving_api.py`
  (Phase 2), applied again here for consistency, not from an external repo.
- **Sign convention**: DRSIR's agent *minimizes* a cost (argmin). We instead
  define `reward = -cost` and use standard DQN argmax conventions throughout
  this codebase -- a deliberate deviation, flagged so nobody re-derives the
  sign by accident later (see `rl/reward.py` docstring).
- MininetGym's (`readme.md` in project knowledge) instant-state-snapshot
  pattern and fixed-size-observation-under-variable-topology approach
  informed `rl/state_builder.py`'s design, though our topology size is
  static (12 switches, not variable host counts), so we didn't need
  MininetGym's `PerHostScanWrapper` machinery directly.

## 3. State (`rl/state_builder.py`, contract in `config/rl_config.yaml`)

29-dimensional vector for `k_paths=3`, `num_classes=10`:

```
[ traffic_class_onehot (10) ,        <- from the classifier, canonical order
  classifier_confidence (1) ,
  per_path block x 3 paths (15):
      bottleneck_bandwidth_norm, delay_norm, loss_norm, jitter_norm, utilization_norm ,
  hop_count_norm x 3 paths (3) ]
```

Per-path metrics aggregate link-level data (bandwidth = bottleneck/min,
delay = sum, loss = combined probability, jitter = sum, utilization = max/
worst-link) then **normalize across the candidate paths for that specific
decision**, not against a fixed global scale -- necessary because link
capacities vary ~20x across the topology's `link_overrides`
(`docs/topology_design.md` Section 3), so a global min/max would make the
20 Mbps bottleneck links and 200 Mbps fast links incomparable in the same
vector.

`state_builder.py` is imported by BOTH `rl/env.py` (offline training) and
`rl/agent_server.py` (live) -- one implementation, not two, applying the
same lesson the classifier's train/serve skew fix taught (Phase 2).

## 4. Action

Discrete, `k_paths=3` (config: `paths.k_paths`), fixed size regardless of
which of the 132 switch pairs is being routed -- action = index into that
pair's precomputed candidate list (`rl/precomputed_paths.json`), generated
once by `rl/path_precompute.py` via `nx.shortest_simple_paths`, ranked by
`config/rl_config.yaml`'s `paths.ranking_weight` (`"delay_ms"` -- FIX:
baseline/live-routing methodology mismatch; was `"hop_count"`, which
silently diverged from the live controller's own delay-weighted
`shortest_path()` in `ryu_app/stats_and_forwarding.py`). **Validated on the
real topology**: all 132 directed switch pairs got exactly k=3 candidates
within a 6-hop cutoff (topology diameter 4 + 2 margin) -- run in this
sandbox, output: *"all 132 switch pairs got exactly k=3 candidate paths"*.
Candidate 0 is always the delay-weighted shortest path, which means it
doubles as the live Dijkstra baseline for later comparison (Phase 5) with
zero extra code.

## 5. Episode boundaries and the offline/live split

Two modes (config: `episode.mode`):

- **`offline_replay`** (current, for training): `rl/env.py`'s `SDNRoutingEnv`
  samples a random switch pair + traffic class + simulated classifier
  confidence each step, computes reward against `rl/link_state_simulator.py`'s
  proxy network state, applies the flow's estimated demand, advances link
  dynamics (utilization decay + stochastic congestion injection replayed
  from `topology_config.yaml`), and ends the episode after
  `episode.steps_per_episode=200` decisions. This is a TRAINING construct
  only -- real deployment doesn't have episodes, it routes continuously.
- **`live`**: **partially wired since this was written** — live INFERENCE
  exists end-to-end (`rl/agent_server.py`'s `DQNPolicy` loads a trained
  checkpoint and serves real routing decisions, tested in
  `docs/dqn_agent_design.md` Section 4). What's still NOT wired is
  continual/online TRAINING against live traffic — the agent currently only
  learns via `offline_replay` against the training proxy below; live
  deployment uses a frozen, already-trained policy, not one that keeps
  learning from real network outcomes.

**Two acknowledged simplifications in `offline_replay`**, both flagged rather
than hidden:
1. `link_state_simulator.py`'s per-class bandwidth demand (`CLASS_DEMAND_MBPS`)
   was a placeholder guess. **Fixed**: now calibrated as the median measured
   Byte_Rate (converted to Mbps) of the real per-class flows captured in
   `results/features/*.csv` (n=300/class, real Mininet/Ryu captures via
   `traffic/generators.py` + `feature_extraction/pcap_feature_extractor.py`
   -- see the constant's docstring in `link_state_simulator.py` for the exact
   method and its remaining limits: one scalar per class, collapsing
   intra-class variance, and representative of this testbed's traffic mix
   rather than production traffic or real TCP congestion response).
2. Classifier confidence during offline training defaults to a triangular
   distribution (`_sample_simulated_confidence`), not real classifier
   outputs. **Fixed (replay path implemented)**: `episode.confidence_source:
   "replayed"` (config/rl_config.yaml) now resamples real per-class
   confidences from `results/logs/online_predictions.csv` via
   `rl/env.py`'s `_load_replayed_confidence` /
   `_sample_replayed_confidence`, with a documented, tagged fallback to the
   pooled cross-class distribution for classes without enough real samples
   (`replayed_confidence.min_samples_per_class`) -- see `rl/env.py`'s module
   docstring and `tests/test_confidence_replay.py`. **Still gated on real
   data volume, not silently bypassed**: `online_predictions.csv` currently
   holds only 3 synthetic-test rows, far below
   `replayed_confidence.min_total_samples`, so `rl/env.py` still raises
   immediately if `"replayed"` is selected today -- the default remains
   `"simulated"` until the log is populated from real captures (run
   `online_classifier/serving_api.py` against real/replayed traffic first).

## 6. Ryu -> agent decision flow (`ryu_app/rl_bridge.py`)

```
new flow's first packets  -->  FlowTable (existing, Phase 2)
       |
       v (min_packets reached)
online_classifier/serving_api.py /predict  -->  {label, confidence}  (existing, Phase 2)
       |
       v
RLBridge.decide_route(src_dpid, dst_dpid, label, confidence)
       |
       v  builds link_metrics from StatsAndForwarding's live topology graph
POST rl/agent_server.py /route  -->  {action, path}
       |
       v  (timeout/error -> fallback to StatsAndForwarding.shortest_path())
install_path()  -->  OpenFlow rules via the SAME _add_flow() StatsAndForwarding
                      already uses for its Dijkstra baseline
```

`agent_server.py` originally shipped with only a placeholder `ShortestHopPolicy`
(always picks candidate 0 -- i.e. plain Dijkstra, wired end-to-end and
testable before any DQN existed). **Correction (stale claim fixed during
review)**: `DQNPolicy` is no longer future work -- it exists
(`rl/agent_server.py`), loads a trained checkpoint, and is selected via
`--policy dqn --dqn-checkpoint <path>`. The `Policy` interface point stands
as designed: no other file in this chain needed to change when `DQNPolicy`
was actually added, which is exactly what the interface was for.

`_build_link_metrics()`'s utilization estimate is currently a stub (returns
0.0 / relies on state_builder's "no live metrics" warning path) since OpenFlow
port stats are cumulative counters, not instantaneous rates --
`StatsAndForwarding` needs to track a previous-sample delta to compute real
utilization. **Flagged as the first live-integration gap to close**, not
silently approximated.

## 7. Validated results (run in this sandbox, not simulated)

**Path precomputation** on the real 12-switch topology:
`all 132 switch pairs got exactly k=3 candidate paths within cutoff=6 hops`.

**Environment sanity check** -- state dimension matches spec (29), random
policy produces varying rewards across classes with real per-path signal.

**Policy comparison** (300 steps, same seed, `offline_replay` mode). NOTE:
this run predates the baseline/live-routing methodology fix (candidate 0
was ranked by hop count at the time, not the current delay-weighted
`ranking_weight`) -- treat these numbers as historical, not as the current
baseline:

| Policy | avg reward/step |
|---|---|
| Dijkstra-like (always shortest-hop, candidate 0) | -0.3535 |
| Random | -0.5138 |
| Greedy oracle (cheats: computes true reward per action, picks best) | **-0.0603** |

The oracle-vs-Dijkstra gap (-0.06 vs -0.35) is the headroom a trained DQN
should close -- confirms the environment has real, non-trivial structure to
learn, not just noise. Random being worse than Dijkstra (rather than better,
as in an earlier buggy run of this test) is the expected, sane ordering.

**Class-dependent routing differentiation** (`tests/test_rl_reward_differentiation.py`,
3 synthetic candidate paths with a clear bandwidth/delay/loss tradeoff):

| Class | Preferred path |
|---|---|
| video, voip, dns, http, https, ssh, replay | Path A (2-hop, low-delay/jitter, thin bandwidth) |
| ftp, bulk_tcp, bulk_udp | Path B (3-hop, high-bandwidth, higher delay) |

**All 4 assertions passed**: voip prefers low-delay path, ftp/bulk_tcp prefer
high-bandwidth path, dns prefers shortest-hop path, and different classes
provably disagree on the best path (not a coincidence where weights don't
matter). This is the concrete, testable form of the spec's "routing must
depend on traffic class" requirement.

### 7.1 A real bug this testing caught

`rl/reward.py`'s cost calculation initially only inverted the bandwidth
normalization (`bw_cost = 1 - bw_norm`) but used delay/loss/jitter/hop
normalized values directly as costs -- since
`state_builder._minmax_normalize_across_candidates()` returns a uniform
"goodness" score (1=best) regardless of metric direction by design, EVERY
cost term needed the same `1 - goodness` inversion, not just bandwidth's.
The bug made the objectively-best path (Path A: lowest delay, loss, jitter,
AND fewest hops) score as the WORST option for every traffic class --
caught immediately because `test_rl_reward_differentiation.py` asserts
specific, sane preferences rather than just "the code runs without
crashing." Fixed in `rl/reward.py`; re-ran both the differentiation test and
the policy-comparison table above afterward to confirm the fix didn't break
anything else (all passed).

## 8. What's proven vs. what still needs the real lab

**Proven in this sandbox** (pure Python/networkx/Flask, no Mininet/Ryu
needed): path precomputation on the real topology, state vector construction
and dimension, reward computation and its class-dependent differentiation,
the full offline training environment's step/reset loop, the
`agent_server.py` REST contract via Flask's test client, and (since this
section was last accurate) the trained Double DQN agent itself — see
`docs/dqn_agent_design.md`.

**Needs the real lab before live deployment is numerically meaningful**
(updated — item 3 below used to be open, it's fixed now; see
`docs/code_review_findings.md` for the full, current list):
1. ~~Replace `CLASS_DEMAND_MBPS` placeholder with measured per-class
   bandwidth from real captures.~~ **Fixed** -- now calibrated from median
   Byte_Rate across the 300 real captured flows per class in
   `results/features/*.csv` (see `link_state_simulator.py`'s docstring).
   Still a single scalar per class, not a full distribution, and specific to
   this testbed's traffic mix -- see that docstring's caveats.
2. ~~Replace simulated classifier confidence with real
   `online_predictions.csv` resampling.~~ **Fixed** -- `rl/env.py` now
   supports `episode.confidence_source: "replayed"`, resampling real
   per-class confidences with a tagged pooled fallback for under-sampled
   classes (see Section 5 above and `tests/test_confidence_replay.py`).
   Still requires `online_predictions.csv` to actually be populated with
   enough real rows before it can be turned on -- the log currently holds
   only 3 synthetic-test rows, so training still runs under `"simulated"`
   (the default) until real captures accumulate.
3. ~~Implement the real utilization-from-port-stats-delta calculation in
   `ryu_app/rl_bridge.py::_build_link_metrics()`.~~ **Fixed** —
   `ryu_app/stats_and_forwarding.py::_update_utilization()` now computes a
   real per-direction Mbps rate from consecutive port-counter samples;
   `RLBridge` delegates to the same implementation rather than maintaining
   its own copy (see `docs/code_review_findings.md` Round 3 for the fix and
   a duplication bug caught while making it).
4. A real Mininet/Ryu lab run to validate any of this against actual
   network dynamics, still the single biggest open item overall.
   **Partially addressed**: `experiments/e2e_pipeline_test.py` and
   `validation/verify_e2e_pipeline.py` now exist to drive and then check
   all five pipeline stages (Traffic Generation, Classification, RL
   Decision, Route Installation, Feedback Collection) together on a real
   Mininet/Ryu stack in one run, from logs the project already produces
   (see the first script's module docstring for the exact evidence
   source per stage). Neither script can be *executed* in this sandbox
   (no Mininet/OVS/Ryu/root here) -- both are syntax-checked
   (`py_compile`), and the verification script's checking logic is
   covered by `tests/test_e2e_pipeline_verification.py` against synthetic
   fixtures. A real run on lab hardware, producing a real `run_manifest.json`
   + snapshot logs for `verify_e2e_pipeline.py` to check, is what still has
   to happen to close this item -- these scripts are the missing tool for
   doing that, not a substitute for actually doing it. While building this,
   a real, unrelated bug was found and fixed: `config/topology_config.yaml`'s
   `controller.port` was `6633` while every script that launches
   `ryu-manager` hardcodes `6653` -- `experiments/train_dqn_mininet.py`
   would have silently built a Mininet topology whose switches could never
   reach their controller (see `config/topology_config.yaml`'s comment on
   `controller.port` for the full trace). `experiments/mininet_ab_test.py` and
   `compare_rl_dijkstra_hops_mininet.py` were unaffected (they already
   override the port explicitly).

## 9. Files added this phase

```
config/rl_config.yaml
rl/path_precompute.py
rl/state_builder.py
rl/reward.py
rl/link_state_simulator.py
rl/env.py
rl/agent_server.py
rl/precomputed_paths.json          # generated artifact, 132 switch-pair entries
ryu_app/rl_bridge.py
tests/test_rl_reward_differentiation.py
```
