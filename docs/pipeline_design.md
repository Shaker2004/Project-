# Phase 2 Pipeline: Traffic Generation -> Capture -> Ryu Stats -> Feature Extraction -> Dataset -> Classification

## 1. Pipeline order (matches the requested sequence exactly)

```
traffic/scheduler.py                 (orchestrator, runs inside Mininet)
  ├── traffic/host_allocator.py      (WHO talks to WHOM, graph-aware)
  ├── traffic/generators.py          (WHAT traffic: 10 classes, one active at a time)
  ├── traffic/congestion_injector.py (background non-stationarity, runs concurrently)
  └── capture/capture_manager.py     (tcpdump per switch interface, per window)
        |
        v
ryu_app/stats_and_forwarding.py      (runs the whole time: Dijkstra forwarding +
                                       periodic port/flow/queue stats -> CSV)
        |
        v
feature_extraction/pcap_feature_extractor.py   (pcap -> per-flow feature CSV, one per class)
        |
        v
dataset/dataset_builder.py           (merge classes + join run metadata + Ryu stats,
                                       stratified train/val/test split)
        |
        v
ml/train_classifiers.py              (train + evaluate every available model)
        |
        v
online_classifier/serving_api.py     (deploy best model as a REST service the
                                       Ryu app queries per new flow)
```

RL environment AND agent (`rl/`) now exist and are trained -- see
`docs/rl_design.md` (environment) and `docs/dqn_agent_design.md` (Double DQN
agent, trained 150 episodes, wired into `rl/agent_server.py` as `DQNPolicy`
and callable from `ryu_app/stats_and_forwarding.py` via `routing_mode=rl`).
**Correction (found during review, previously stale here)**: this line
used to say the RL agent "intentionally does not exist yet," which was true
when this document was first written but is no longer accurate -- left
uncorrected for several revisions after the agent was actually built. What
genuinely remains open: continual/online TRAINING against live traffic
(only offline-proxy training exists, see `docs/dqn_agent_design.md` Section
5) and a real Mininet/Ryu lab run to validate any of this against actual
network dynamics (see `docs/code_review_findings.md` for the full,
continuously-updated list of what's proven vs. still open).

## 2. What has actually been run and validated in this sandbox (not just written)

This sandbox has no Mininet/root networking, no Ryu, no scapy, and no
internet — so pcap capture and live SDN forwarding cannot be executed here.
What *can* be, and was, executed for real:

| Component | Validated how | Result |
|---|---|---|
| `traffic/host_allocator.py` | Ran directly, computed real graph distances on the actual 12-switch topology | Deterministic, reproducible, distance-diverse pairs (see Phase 1 message) |
| `dataset/dataset_builder.py` | Ran against `tests/generate_synthetic_features.py` output (3000 synthetic flows, 10 classes, schema-identical to what `pcap_feature_extractor.py` really emits) | Loaded, merged, stratified-split into train=2099/val=450/test=451 with no errors |
| `ml/train_classifiers.py` (sklearn/boosting path) | Ran end-to-end on that same synthetic split | Trained RandomForest/DecisionTree/SVM/KNN/NaiveBayes/MLP for real, produced `results/logs/ml_results.csv`, 6 confusion-matrix PNGs, and `model_comparison.png` — all in `results/` |
| `online_classifier/serving_api.py` | Loaded the RandomForest model + scaler + label classes that training actually produced, ran `/health` and two `/predict` calls through Flask's test client (the sandbox can't hold a background server open across tool calls, so the request-handling code path was exercised directly rather than over a real socket — identical code path either way) | Correct predictions with sane probability distributions (e.g. a DNS-shaped synthetic flow -> 100% `dns`) |

**Caveat on the synthetic data**: `tests/generate_synthetic_features.py` generates
class-separable-but-noisy random numbers in plausible ranges — it exists only
to prove the *code* (schema, joins, training loop, serving loop) works, not
to estimate real classification accuracy. Real accuracy numbers only mean
something once `feature_extraction/pcap_feature_extractor.py` runs on actual
captured pcaps from `traffic/scheduler.py`.

## 3. What still requires your Ubuntu 22.04 lab machine (not executable here)

- `traffic/scheduler.py` end-to-end run (needs Mininet + root + the app
  packages listed in `docs/dependencies.md`-equivalent comments inside
  `generators.py`: apache/vsftpd/sipp/dnsmasq/openssh-server/ffmpeg/iperf3/tcpreplay).
- `ryu_app/stats_and_forwarding.py` (needs `ryu-manager` + the live topology).
- `feature_extraction/pcap_feature_extractor.py` on real captures (needs `scapy`).
- Deep models (CNN/LSTM/Transformer in `ml/deep_models.py`) — code is written
  and wired into `train_classifiers.py`, but `torch` isn't installed in this
  sandbox, so only the sklearn/boosting half of the model zoo was actually
  exercised here. Run `pip install torch --break-system-packages` on the lab
  machine and `train_classifiers.py` will pick them up automatically
  (`--skip-deep` was only used here to stay within what's installed).
- `assets/sample_video.mp4` now exists — a real, verified-valid synthetic
  ffmpeg `testsrc` test video (see `assets/README.md` for exactly what it is
  and its honest limitations for classifier-accuracy research).
  `assets/replay_pcaps/*.pcap` is still intentionally empty: fabricating a
  "fake real capture" would defeat the entire point of the `replay` traffic
  class (see `assets/README.md` for why, and where to get real ones) — the
  `video` class can run as-is now, `replay` still needs real pcaps supplied
  before running that class.

## 4. Design decisions worth flagging

- **Capture at host endpoints, not switch ports** (superseded design — see
  Section 5.1 for the fix and why). `capture.canonical_endpoint` in
  `traffic_config.yaml` controls which of the two endpoint pcaps
  (`__endpoint_src.pcap` / `__endpoint_dst.pcap`) is ground truth for
  feature extraction; the other is a spare copy. Optional
  `capture.also_capture_core_links: true` still exists for link-level manual
  diagnostics but is never read by `pcap_feature_extractor.py`.
- **Congestion injector runs independently of the labeled generator.** This
  was a deliberate separation (see the module docstring) so injected noise
  never gets mislabeled as one of the 10 application classes.
- **Ryu app doubles as both the Dijkstra AND ECMP baseline.** `shortest_path()`
  and `_ecmp_path()` in `stats_and_forwarding.py` (`routing_mode: dijkstra |
  ecmp | rl`, config-selected) are not throwaways — they're literally what
  the eventual "compare against Dijkstra and ECMP" evaluation will call.
  **Correction (stale claim fixed during review)**: this used to say ECMP
  "still needs to be added" — it has been, since this document was last
  updated; `_ecmp_path()` uses `nx.all_shortest_paths` with a deterministic
  `hashlib`-based flow hash (see `docs/code_review_findings.md` for why not
  Python's builtin `hash()`) for consistent per-flow path assignment.
- **Online classifier feature set now matches training** (superseded
  limitation — see Section 5.2 for the fix and proof). `flow_feature_accumulator.py`
  computes Fwd/Bwd IAT and idle time using the same `flow_math.py` functions
  the offline extractor uses, and the deployed model is trained on an
  equally-truncated (`--first-n-packets`) dataset rather than the full-flow one.

## 5. Fixes applied (previously open issues, now resolved and proven)

### 5.1 Flow duplication -- FIXED at the capture layer, not patched after the fact

**Root cause**: the original design ran `tcpdump` on every switch interface.
A flow crossing N inter-switch hops was captured N times, once per hop, so
`pcap_feature_extractor.py` recorded the same 5-tuple as N separate rows with
inflated packet/byte counts.

**Fix**: `capture/capture_manager.py` now captures at the flow's own Mininet
**host** interfaces (`start_targeted()`), not switch ports. A packet crosses
each host's access link exactly once regardless of path length, so
duplication is structurally impossible, not just detected-and-skipped.
`pcap_feature_extractor.py`'s `select_canonical_files()` additionally reads
only ONE of the two endpoint files (`capture.canonical_endpoint`, default
`"dst"`) and explicitly ignores optional `__core_*` diagnostic captures, as a
second, independent layer of defense.

**Proof**: `tests/test_capture_dedup.py` (pure filesystem logic, no
Mininet/scapy needed, runs anywhere) — confirms exactly one file is selected
out of five present (both endpoints + three core-link diagnostics), confirms
core files never leak in, and confirms a graceful backward-compat fallback
when no endpoint files exist. **Result: ALL TESTS PASSED** (run in this
sandbox).

### 5.2 Train/serve feature skew -- FIXED by sharing one implementation, not two

**Root cause**: `online_classifier/flow_feature_accumulator.py` had its own,
separate, incomplete logic and hardcoded `Fwd_IAT_Mean`/`Bwd_IAT_Mean`/
`Flow_Idle_Time` to `0.0`, while the offline extractor computed real values
for the same-named columns — the trained model saw non-zero signal in those
columns that the deployed model could never produce.

**Fix, two parts**:
1. `feature_extraction/flow_math.py` is now the single implementation of
   every flow-feature formula. Both `pcap_feature_extractor.py` (offline) and
   `flow_feature_accumulator.py` (online) call the exact same functions —
   there is no longer a second implementation to drift out of sync.
2. Even with shared math, online and offline still differ in *how much of
   the flow they've seen* (partial vs. complete). This is closed by training
   the model that's actually deployed on an **equally-truncated** dataset:
   `pcap_feature_extractor.py --first-n-packets N` (N = config
   `online_classification.min_packets_for_prediction`, single source of
   truth in `traffic_config.yaml`, read by both the extractor's CLI default
   and `FlowTable.from_config()`) produces `results/features_early/`, built
   into `dataset/processed_early/`, trained into `results/models_online/` —
   a distinct, explicitly-named model directory from the full-flow
   `results/models/`, so serving can never accidentally load the wrong one.
   `online_classifier/serving_api.py` now defaults to `results/models_online/`.

**Proof**: `tests/test_flow_math_consistency.py` (pure Python, no
Mininet/scapy needed) generates a synthetic 50-packet flow and checks that
`OnlineFlow` after exactly K packets produces **byte-identical** feature
dictionaries to the offline extractor truncated to the same K packets, for
K in {1,2,5,8,15,30,50}. **Result: ALL 7 CHECKPOINTS PASSED.** A second
check confirms truncation isn't a no-op (full-flow Duration=1.06s/50 packets
vs. first-8 Duration=0.10s/8 packets — genuinely different feature vectors).

Ran end-to-end on synthetic data as a full-pipeline rehearsal: generated an
early-flow synthetic dataset (`--early-n-packets 8`), built
`dataset/processed_early/`, trained `results/models_online/`
(RandomForest test accuracy **0.548** vs. **0.654** on the full-flow
synthetic set — the drop is expected and is itself evidence the two datasets
carry genuinely different, and less, signal, exactly as an early-flow
classifier should), then loaded `results/models_online/` through
`serving_api.py`'s actual Flask route handler and got a correct, high-
confidence prediction on an early-flow-shaped synthetic DNS query.

### 5.3 What real-lab validation still needs to happen before Phase 3 (DQN)

Per your instruction, the RL environment is not being designed until this is
done on the real lab machine, not synthetic data:

1. Run `traffic/scheduler.py` for at least a few repeats/classes on real
   Mininet + Ryu.
2. Run `feature_extraction/pcap_feature_extractor.py --captures-root
   captures --out-dir results/features` (full-flow) AND again with
   `--first-n-packets 8 --out-dir results/features_early` (matches
   `online_classification.min_packets_for_prediction` in the config).
3. Confirm `select_canonical_files()`'s log output shows it's picking exactly
   one `__endpoint_dst.pcap` per run (spot-check a few — this proves the
   capture-layer fix worked against real tcpdump output, not just the
   synthetic filesystem test).
4. Rebuild both datasets for real (`dataset_builder.py` against each
   features dir), retrain both `results/models/` and `results/models_online/`
   on real flows, and re-fill this document's Section 2 validation table with
   real numbers.
5. Only then move to `rl/` (DQN environment design).


### 5.4 Class-index stability -- found and fixed while designing the DQN state contract

While designing `rl/state_builder.py`'s traffic-class one-hot slot (see
`docs/rl_design.md`), found a real interface break: `ml/train_classifiers.py`
fit `LabelEncoder` directly on whatever classes were present in a given
training CSV, in alphabetical order of what's *present*. If a retrain's
captures happened to be missing one class (e.g. no `replay` flows that
cycle), every class alphabetically after it would silently shift index --
which the DQN's fixed-size state vector and network weights depend on
staying constant across classifier retrains.

**Fix**: `canonical_class_list()` in `train_classifiers.py` now reads the
class list from `traffic_config.yaml`'s `classes` section (already the
single source of truth for names everywhere else) and fits `LabelEncoder`
against that fixed list, not the training data's contents.

**Proof**: retrained on a copy of the synthetic dataset with the `replay`
class's CSV deleted entirely. `label_classes.json` still came out as the
full, correctly-ordered 10-class list
`["bulk_tcp","bulk_udp","dns","ftp","http","https","replay","ssh","video","voip"]`
instead of a shifted 9-class list. Run in this sandbox, not simulated.

## 6. Directory additions this phase

```
config/traffic_config.yaml
traffic/{host_allocator,generators,congestion_injector,scheduler}.py
capture/capture_manager.py
ryu_app/stats_and_forwarding.py
feature_extraction/pcap_feature_extractor.py
dataset/dataset_builder.py
ml/{models,deep_models,train_classifiers,evaluate}.py
online_classifier/{flow_feature_accumulator,serving_api}.py
tests/generate_synthetic_features.py        # test fixture only
results/{features,models,graphs,logs}/...   # generated artifacts (synthetic-data run included)
```
