# Topology Design: 12-Switch Resilient Mesh

## 1. The graph: circulant C12(1,3)

12 switches on a ring (`s_i -- s_{i+1}`), plus 6 chord links (`s_i -- s_{i+3}`
for every odd `i`). This is a **circulant graph**, generated programmatically
in `topology/graph_utils.py` from two integers (`ring_step=1`, `chord_step=3`)
so it scales to any switch count by editing `config/topology_config.yaml`
alone — no code changes.

2 hosts per switch x 12 switches = **24 hosts**, 18 inter-switch links.

## 2. Measured graph properties (computed by `analysis/graph_analysis.py`, not estimated)

```
Nodes: 12   Edges: 18
Degree sequence: every switch = 3   (uniform, as required)
Node connectivity: 3     Edge connectivity: 3
Articulation points: NONE      Bridges: NONE
Diameter: 4      Radius: 4      Average shortest path length: 2.182 hops
Avg edge-disjoint paths per switch pair: 3.00 (minimum across all 66 pairs: 3)
Avg simple paths per pair (<=6 hops, capped at 20): 12.09
Avg GENUINE shortest paths per pair (nx.all_shortest_paths): 2.27
Pairs with only one genuine shortest path (no ECMP choice): 30 / 66
Betweenness centrality: uniform (0.118 for every switch) -> no structural hot switch
```

**Correction (found during a full-codebase review, previously wrong in
this document)**: the "pairs with only one shortest path" figure was
originally computed and reported as `0/66`, but the code producing it
(`analysis/graph_analysis.py`) was actually counting `all_simple_paths`
capped at 20 and cutoff diameter+2 -- a materially different, much larger
quantity than genuine shortest-path multiplicity, mislabeled as if it were
the latter. Recomputing with `nx.all_shortest_paths` (exact hop-count ties
only) gives the real number: **30 of 66 pairs (45%) have only ONE genuine
shortest path**, not zero. See `docs/code_review_findings.md` for the fix.

This changes the honest framing in Section 3 below: the claim "no pair has
a unique shortest path" was **false as originally stated** and has been
corrected. The topology's redundancy claim still holds through
edge-disjoint paths (verified: minimum 3 per pair, unaffected by this
correction) and simple-path counts (12.09 avg within a 6-hop margin), but
NOT through hop-count-tied ECMP alone for 45% of pairs -- for those pairs,
an ECMP baseline (Phase 5) will behave identically to plain Dijkstra unless
it also considers non-tied, slightly-longer alternative paths, which is
exactly the kind of choice a learned policy (not bound to shortest-hop-count
ties) can still make that ECMP cannot.

Diagram: `results/graphs/topology_diagram.png` (solid = ring links, dashed red
= redundancy chords).

## 3. Why this beats the original 5-switch topology for RL routing research

The 5-switch version had at most a handful of switch pairs with more than one
reasonable path, and any node connectivity above 1 was accidental rather than
designed. Concretely, for intelligent routing research you need, for most
source-destination pairs: (a) more than one shortest path, (b) more than one
path within a small hop-count margin of the shortest, and (c) enough edges
that removing/congesting one doesn't remove the choice entirely.

This topology guarantees, by construction:
- **Every pair has >=3 edge-disjoint paths** (Menger's theorem, verified
  above) — an RL agent always has multiple real options, not a rubber-stamp
  choice.
- **55% of pairs have >=2 genuine shortest paths** (corrected from an
  earlier, wrong "100% of pairs" claim -- see the correction note above),
  and 100% of pairs have multiple paths within a small hop-count margin (the
  simple-path count, avg 12.09 within 6 hops) even when the shortest path
  is unique -- so a learned policy still has real alternatives to choose
  among for every pair, just not always at EXACTLY tied hop count.
- **No articulation points or bridges** — congestion or link injection (see
  `congestion_injection` in the config) never accidentally partitions the
  network, so the agent explores under realistic "degraded but alive"
  conditions rather than binary up/down.
- **Heterogeneous link parameters** (`link_overrides` in the config):
  `s1-s2` and `s4-s5` are deliberately slow/lossy bottlenecks, `s7-s8` and
  `s10-s11` are deliberately fast. This breaks the symmetry that a plain
  circulant graph would otherwise have — hop count alone no longer predicts
  the best path, which is what actually forces a routing agent to learn
  something beyond Dijkstra.

## 4. Scalability

Everything topology-shaped is generated from `config/topology_config.yaml`:
`network.num_switches`, `network.hosts_per_switch`, and the two integers
`switch_links.ring_step` / `switch_links.chord_step`. Increasing
`num_switches` to e.g. 20 and re-running `analysis/graph_analysis.py`
regenerates the diagram and metrics with no code edits. `link_overrides` and
`congestion_injection.mechanisms` are lists, so bottlenecks/fast-paths scale
independently of switch count.

## 5. Validation results and how to read them

`validation/validate_topology.py` runs four checks against a *live* Mininet
deployment (not just the networkx model):
1. **pingall** — all 24 hosts must reach each other with 0% loss under
   default conditions.
2. **Bandwidth spot-check** — confirms OVS/TCLink actually enforces the
   configured `bandwidth_mbps` per link (via iperf3; the script notes the
   isolated-path caveat — to measure one physical link's bandwidth cleanly
   you must pick a host pair whose only path traverses it, or read
   `ovs-ofctl` port counters directly, since with 3 edge-disjoint paths per
   pair, end-to-end iperf load-balances by default kernel routing).
3. **Failover** — bring `s1-s2` down mid-run and confirm the graph doesn't
   partition (should still fully connect, just at higher latency); this is
   the live-network confirmation of the "no bridges" result from the static
   analysis.
4. **Delay spot-check** — ping RTT between the two most distant hosts should
   roughly track `diameter x per-hop delay x 2`.

These have not been executed in this environment (no Mininet/OVS/root
networking available in this sandbox) — run them on your Ubuntu 22.04 lab
machine with `sudo python3 validation/validate_topology.py` after starting
the Ryu controller. The static graph analysis (Section 2) *has* been run and
those numbers are real.

## 6. Critical evaluation: is this enough for Q-Learning vs. Double DQN vs. PPO vs. shortest-path?

**Yes, for a first paper-scale comparison, with caveats:**

- The state space (per-link bandwidth/delay/loss/queue matrices, following
  the DRL-M4MR design pattern — global bandwidth/delay/loss matrices as
  agent state) is large enough (18 links x ~5 features) to be non-trivial
  for tabular Q-learning, which is exactly what should make Double DQN and
  PPO look better in the comparison — that contrast is the paper's point.
- 3 edge-disjoint paths per pair with heterogeneous costs gives a genuine
  action space (3+ candidate paths) rather than a degenerate binary choice.

**Remaining weaknesses to address before the RL implementation, not after:**
1. **12 switches is still small enough that an agent could partially
   memorize per-pair optimal routes** rather than generalize a policy. If
   the paper's claim is about *generalization*, consider training on a
   family of topologies (vary `num_switches` via the config) and testing
   transfer, not just this one instance.
2. **The congestion injection schedule is currently fixed/scripted**
   (Section `congestion_injection` in the config). For PPO/Double DQN to
   show a real advantage over traditional Q-learning, the non-stationarity
   should eventually be *adversarial or at least less predictable* than a
   fixed random schedule — otherwise a well-tuned traditional Q-table can
   also converge.
3. ~~**Reward shaping is not yet defined precisely.**~~ **Resolved** — this
   was written before `rl/` existed. `rl/reward.py` and
   `config/rl_config.yaml`'s per-traffic-class weight table now define a
   precise, class-dependent formula (adapted from DRSIR, see
   `docs/rl_design.md` Section 2 for credits), and
   `tests/test_rl_reward_differentiation.py` proves it actually produces
   different preferred paths for different traffic classes on identical
   network conditions, not just weights that look reasonable on paper.

Recommendation: proceed to Phase 2 (Ryu controller + stats collection) and
Phase 3 (traffic generation) using this topology as-is; revisit switch count
only if Phase 5 (RL) results show memorization rather than generalization.

## 7. Directory layout so far

```
sdn-rl-platform/
├── config/topology_config.yaml       # single source of truth
├── topology/
│   ├── graph_utils.py                # pure graph generation, no mininet import
│   └── topo.py                       # Mininet topology built from config
├── analysis/graph_analysis.py        # networkx validation, run anywhere
├── validation/validate_topology.py   # live Mininet validation (run with sudo)
├── results/
│   ├── graphs/topology_diagram.png
│   └── logs/topology_analysis_report.txt
└── docs/topology_design.md           # this file
```
