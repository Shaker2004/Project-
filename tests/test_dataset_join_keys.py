#!/usr/bin/env python3
"""
test_dataset_join_keys.py -- proves the two dataset-pipeline join-key bugs
found in review are actually fixed:

  1. Flow_ID's run_id extraction (join_run_metadata) must correctly recover
     '<class>_<run>' from the REAL filename format
     capture/capture_manager.py produces: '<class>_<run>__endpoint_<role>',
     which feature_extraction/pcap_feature_extractor.py turns into
     Flow_ID='<class>_<run>__endpoint_<role>__flow####'.
  2. join_ryu_link_stats must correctly match experiment_log.csv's
     Mininet-switch-name src_switch ('s3') against port_stats.csv's raw
     OpenFlow dpid integer (3).

Uses tiny synthetic CSVs shaped exactly like the real pipeline's outputs --
no Mininet/Ryu needed, this is pure pandas logic.

Run: python3 tests/test_dataset_join_keys.py
"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dataset"))
from dataset_builder import join_run_metadata, join_ryu_link_stats  # noqa: E402


def test_run_metadata_join():
    print("=== Test 1: join_run_metadata matches real Flow_ID / run_id formats ===")
    df = pd.DataFrame({
        "Flow_ID": ["http_001__endpoint_dst__flow0000", "http_001__endpoint_dst__flow0001",
                     "video_002__endpoint_dst__flow0000"],
        "Label": ["http", "http", "video"],
    })
    with tempfile.TemporaryDirectory() as tmp:
        log_path = Path(tmp) / "experiment_log.csv"
        pd.DataFrame({
            "run_id": ["http_001", "video_002"],
            "class": ["http", "video"],
            "src_switch": ["s3", "s7"],
            "dst_switch": ["s8", "s2"],
            "window_seconds": [90, 90],
        }).to_csv(log_path, index=False)

        merged = join_run_metadata(df, str(log_path))

    all_matched = merged["src_switch"].notna().all()
    correct_values = (merged.loc[merged["Flow_ID"].str.startswith("http_001"), "src_switch"] == "s3").all()
    ok = all_matched and correct_values
    print(f"  all rows matched (no NaN src_switch): {'PASS' if all_matched else 'FAIL'}")
    print(f"  http_001 rows correctly got src_switch='s3': {'PASS' if correct_values else 'FAIL'}")
    print(merged[["Flow_ID", "src_switch", "dst_switch"]].to_string(index=False))
    return ok


def test_ryu_link_stats_join():
    print("\n=== Test 2: join_ryu_link_stats matches 's3' against dpid=3 ===")
    df = pd.DataFrame({
        "Flow_ID": ["http_001__endpoint_dst__flow0000"],
        "src_switch": ["s3"], "dst_switch": ["s8"],
    })
    with tempfile.TemporaryDirectory() as tmp:
        stats_dir = Path(tmp)
        pd.DataFrame({
            "dpid": [3, 3, 8, 8],
            "rx_bytes": [1000, 1200, 500, 600],
            "tx_bytes": [900, 1100, 400, 500],
            "rx_dropped": [0, 0, 0, 0],
            "tx_dropped": [0, 0, 0, 0],
        }).to_csv(stats_dir / "port_stats.csv", index=False)

        merged = join_ryu_link_stats(df, str(stats_dir))

    matched = merged["switch_context_mean_rx_bytes"].notna().all()
    correct_value = merged["switch_context_mean_rx_bytes"].iloc[0] == 1100.0
    ok = matched and correct_value
    print(f"  matched (no NaN switch_context_mean_rx_bytes): {'PASS' if matched else 'FAIL'}")
    print(f"  correct aggregated value for dpid=3 (mean of 1000,1200=1100): "
          f"{'PASS' if correct_value else 'FAIL'} (got {merged['switch_context_mean_rx_bytes'].iloc[0]})")
    return ok


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    r1 = test_run_metadata_join()
    r2 = test_ryu_link_stats_join()
    all_ok = r1 and r2
    print(f"\n=== Overall: {'ALL TESTS PASSED' if all_ok else 'FAILURES DETECTED'} ===")
    sys.exit(0 if all_ok else 1)
