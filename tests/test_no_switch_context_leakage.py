#!/usr/bin/env python3
"""
test_no_switch_context_leakage.py -- proves the real information-leakage
risk found in review is fixed: dataset_builder.py's join_ryu_link_stats()
adds coarse, switch-wide, NOT-time-matched-to-the-flow columns
(switch_context_*) that must never be silently picked up as ML training
features by ml/train_classifiers.py's automatic numeric-column detection.

Run: python3 tests/test_no_switch_context_leakage.py
"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))
from train_classifiers import load_split  # noqa: E402


def run():
    all_ok = True

    df = pd.DataFrame({
        "Flow_ID": ["http_001__endpoint_dst__flow0000"],
        "Duration": [1.5], "Total_Packets": [20], "Total_Bytes": [3000],
        "Label": ["http"],
        "src_switch": ["s3"], "dst_switch": ["s8"],
        "switch_context_mean_rx_bytes": [999999.0],
        "switch_context_mean_tx_bytes": [888888.0],
        "switch_context_mean_rx_dropped": [5.0],
        "switch_context_mean_tx_dropped": [3.0],
    })

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "train.csv"
        df.to_csv(csv_path, index=False)
        X, y, feature_cols, encoder, scaler = load_split(csv_path, fit=True,
                                                            class_list=["http", "video"])

    leaked = [c for c in feature_cols if c.startswith("switch_context_")]
    no_leakage = len(leaked) == 0
    all_ok &= no_leakage
    print(f"Test: no switch_context_* columns in feature_cols -> "
          f"{'PASS' if no_leakage else 'FAIL'} (leaked: {leaked})")

    real_features_kept = all(c in feature_cols for c in
                              ["Duration", "Total_Packets", "Total_Bytes"])
    all_ok &= real_features_kept
    print(f"Test: genuine flow features are still included -> "
          f"{'PASS' if real_features_kept else 'FAIL'} (feature_cols: {feature_cols})")

    print(f"\n=== Overall: {'ALL TESTS PASSED' if all_ok else 'FAILURES DETECTED'} ===")
    return all_ok


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    ok = run()
    sys.exit(0 if ok else 1)
