#!/usr/bin/env python3
"""
test_confidence_replay.py -- proves episode.confidence_source="replayed"
(rl/env.py's _load_replayed_confidence / _sample_replayed_confidence, config:
config/rl_config.yaml's episode.replayed_confidence) actually resamples REAL
classifier confidences from a captured online_predictions.csv-shaped log
instead of the synthetic triangular distribution, without breaking the
default confidence_source="simulated" path.

Five checks:
  1. Backward compatibility: confidence_source="simulated" (the unchanged
     default) still works exactly as before -- every flow tagged
     confidence_source="simulated".
  2. Fail-loud on missing data: confidence_source="replayed" pointed at a log
     with fewer than replayed_confidence.min_total_samples real rows raises
     NotImplementedError instead of silently training on too small a sample
     or silently falling back to "simulated".
  3. Real per-class replay: once a class has >= min_samples_per_class real
     rows, every flow of that class draws ONLY from that class's real logged
     confidence values (never a value outside the real min/max seen), tagged
     confidence_source="replayed".
  4. Fallback provenance: a class with fewer than min_samples_per_class real
     rows (including zero) falls back to the pooled cross-class distribution
     and is tagged confidence_source="replayed_global_fallback" -- never
     silently mislabeled as a real per-class "replayed" measurement.
  5. fallback_when_class_missing="error" raises at construction time instead
     of falling back, when a class is under-sampled.

Run: python3 tests/test_confidence_replay.py
"""
import csv
import os
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rl"))
from env import SDNRoutingEnv  # noqa: E402

RL_CONFIG = str(ROOT / "config" / "rl_config.yaml")


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def write_tmp_rl_config(overrides_fn, tmp_path):
    cfg = load_yaml(RL_CONFIG)
    overrides_fn(cfg)
    with open(tmp_path, "w") as f:
        yaml.safe_dump(cfg, f)
    return tmp_path


def write_predictions_log(path, rows):
    """rows: list of (predicted_label, confidence) tuples."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "predicted_label", "confidence", "five_tuple"])
        for i, (label, conf) in enumerate(rows):
            w.writerow([1_700_000_000 + i, label, conf, ""])


def run():
    all_ok = True
    tmp_dir = ROOT / "tests" / "_tmp_confidence_replay"
    tmp_dir.mkdir(exist_ok=True)

    # ---------------------------------------------------------------- #
    # Check 1: simulated (default) path unaffected.
    # ---------------------------------------------------------------- #
    env = SDNRoutingEnv(rl_config_path=RL_CONFIG)
    obs, info = env.reset(seed=1)
    check1 = info["confidence_source"] == "simulated"
    for _ in range(20):
        obs, r, term, trunc, info = env.step(0)
        check1 &= info["confidence_source"] == "simulated"
        check1 &= 0.0 <= info["confidence"] <= 1.0
    all_ok &= check1
    print(f"Test: confidence_source='simulated' still works unchanged -> {'PASS' if check1 else 'FAIL'}")

    # ---------------------------------------------------------------- #
    # Check 2: replayed + insufficient data -> fail loud, not silent.
    # ---------------------------------------------------------------- #
    sparse_log = tmp_dir / "sparse_predictions.csv"
    write_predictions_log(sparse_log, [("dns", 0.9)] * 3)  # far below min_total_samples
    rl_cfg_sparse = tmp_dir / "rl_config_sparse.yaml"

    def _sparse_overrides(cfg):
        cfg["episode"]["confidence_source"] = "replayed"
        cfg["episode"]["replayed_confidence"]["log_path"] = str(sparse_log)

    write_tmp_rl_config(_sparse_overrides, rl_cfg_sparse)
    check2 = False
    try:
        SDNRoutingEnv(rl_config_path=str(rl_cfg_sparse))
    except NotImplementedError:
        check2 = True
    all_ok &= check2
    print(f"Test: 'replayed' with too few real rows raises NotImplementedError (fail loud) -> "
          f"{'PASS' if check2 else 'FAIL'}")

    # ---------------------------------------------------------------- #
    # Check 3 + 4: real per-class replay + global-pool fallback provenance.
    # ---------------------------------------------------------------- #
    rng = random.Random(7)
    rich_log = tmp_dir / "rich_predictions.csv"
    dns_values = [round(rng.uniform(0.80, 0.99), 3) for _ in range(40)]   # >= min_samples_per_class
    voip_values = [round(rng.uniform(0.55, 0.65), 3) for _ in range(5)]   # < min_samples_per_class
    http_values = [round(rng.uniform(0.30, 0.70), 3) for _ in range(60)]  # pads min_total_samples
    rows = ([("dns", v) for v in dns_values] +
            [("voip", v) for v in voip_values] +
            [("http", v) for v in http_values])
    write_predictions_log(rich_log, rows)

    rl_cfg_rich = tmp_dir / "rl_config_rich.yaml"

    def _rich_overrides(cfg):
        cfg["episode"]["confidence_source"] = "replayed"
        cfg["episode"]["replayed_confidence"]["log_path"] = str(rich_log)

    write_tmp_rl_config(_rich_overrides, rl_cfg_rich)
    env = SDNRoutingEnv(rl_config_path=str(rl_cfg_rich))
    env.reset(seed=123)

    dns_min, dns_max = min(dns_values), max(dns_values)
    check3, check4, saw_dns, saw_voip = True, True, False, False
    for _ in range(500):
        obs, r, term, trunc, info = env.step(0)
        if info["traffic_class"] == "dns":
            saw_dns = True
            check3 &= info["confidence_source"] == "replayed"
            check3 &= dns_min <= info["confidence"] <= dns_max  # only real dns values, never synthetic
        if info["traffic_class"] == "voip":
            saw_voip = True
            check4 &= info["confidence_source"] == "replayed_global_fallback"
        if info["traffic_class"] == "ssh":  # zero real rows for ssh -> must also fall back
            check4 &= info["confidence_source"] == "replayed_global_fallback"
    check3 &= saw_dns
    check4 &= saw_voip
    all_ok &= check3
    all_ok &= check4
    print(f"Test: class with enough real rows (dns) replays only real per-class values -> "
          f"{'PASS' if check3 else 'FAIL'}")
    print(f"Test: under-sampled/zero-sample classes fall back to pooled real data, tagged "
          f"'replayed_global_fallback' -> {'PASS' if check4 else 'FAIL'}")

    # ---------------------------------------------------------------- #
    # Check 5: fallback_when_class_missing="error" raises instead of falling back.
    # ---------------------------------------------------------------- #
    rl_cfg_strict = tmp_dir / "rl_config_strict.yaml"

    def _strict_overrides(cfg):
        cfg["episode"]["confidence_source"] = "replayed"
        cfg["episode"]["replayed_confidence"]["log_path"] = str(rich_log)
        cfg["episode"]["replayed_confidence"]["fallback_when_class_missing"] = "error"

    write_tmp_rl_config(_strict_overrides, rl_cfg_strict)
    check5 = False
    try:
        SDNRoutingEnv(rl_config_path=str(rl_cfg_strict))
    except RuntimeError:
        check5 = True
    all_ok &= check5
    print(f"Test: fallback_when_class_missing='error' raises instead of silently falling back -> "
          f"{'PASS' if check5 else 'FAIL'}")

    # cleanup
    for p in tmp_dir.glob("*"):
        os.remove(p)
    tmp_dir.rmdir()

    print(f"\n=== Overall: {'ALL TESTS PASSED' if all_ok else 'FAILURES DETECTED'} ===")
    return all_ok


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "common"))
    from banner import print_banner
    print_banner(__file__)

    ok = run()
    sys.exit(0 if ok else 1)
