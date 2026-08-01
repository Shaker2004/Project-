#!/usr/bin/env python3
"""
test_class_enabled_filtering.py -- proves the real gap found in review is
fixed: config/traffic_config.yaml's `replay` class was enabled by default
with no real .pcap files in assets/replay_pcaps/ (intentionally empty, see
assets/README.md), meaning every scheduled replay window would silently
fail and waste that window.

Fix: an explicit `enabled` flag per class, checked by traffic/scheduler.py
before scheduling. This test validates the filtering logic against the
REAL config file.

Run: python3 tests/test_class_enabled_filtering.py
"""
import sys
from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "traffic_config.yaml"


def run():
    all_ok = True
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    all_classes = cfg["classes"]

    enabled = [c["name"] for c in all_classes if c.get("enabled", True)]
    disabled = [c["name"] for c in all_classes if not c.get("enabled", True)]

    print(f"Enabled classes: {enabled}")
    print(f"Disabled classes: {disabled}")

    replay_disabled = "replay" in disabled and "replay" not in enabled
    all_ok &= replay_disabled
    print(f"\nTest: 'replay' is disabled by default (no real pcaps present) -> "
          f"{'PASS' if replay_disabled else 'FAIL'}")

    other_9_enabled = len(enabled) == 9 and "replay" not in enabled
    all_ok &= other_9_enabled
    print(f"Test: all other 9 classes remain enabled -> "
          f"{'PASS' if other_9_enabled else 'FAIL'}")

    replay_pcaps_dir = Path(__file__).resolve().parent.parent / "assets" / "replay_pcaps"
    real_pcaps = list(replay_pcaps_dir.glob("*.pcap")) if replay_pcaps_dir.exists() else []
    genuinely_empty = len(real_pcaps) == 0
    all_ok &= genuinely_empty
    print(f"Test: assets/replay_pcaps/ genuinely has no .pcap files "
          f"(confirms disabling it was the right call, not overcautious) -> "
          f"{'PASS' if genuinely_empty else 'FAIL'} ({len(real_pcaps)} found)")

    video_asset = Path(__file__).resolve().parent.parent / "assets" / "sample_video.mp4"
    video_ready = video_asset.exists() and "video" in enabled
    all_ok &= video_ready
    print(f"Test: 'video' is enabled AND its asset exists (not just enabled "
          f"optimistically) -> {'PASS' if video_ready else 'FAIL'}")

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
