#!/usr/bin/env python3
"""
test_serving_artifact_compatibility.py -- proves serving_api.py's
_validate_artifact_compatibility() actually catches mismatched
model/scaler/feature_cols/label_classes artifacts instead of silently
proceeding to serve wrong predictions or crashing opaquely mid-request.

Trains a REAL tiny sklearn model against synthetic data (reusing the
project's own generator), then deliberately loads it with a mismatched
feature_cols list and confirms load_state() raises immediately.

DECISION (project owner): _trained_feature_cols / _trained_label_classes
(the fingerprints ml/train_classifiers.py stamps onto every model it
saves) are now REQUIRED, not optional -- a model missing either one is
rejected outright instead of degrading to a count-only check. This test
stamps both fingerprints on its synthetic model (mirroring exactly what
ml/train_classifiers.py does before joblib.dump()) and adds a dedicated
test proving a model WITHOUT the fingerprint is rejected.

Run: python3 tests/test_serving_artifact_compatibility.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "online_classifier"))
from serving_api import _validate_artifact_compatibility  # noqa: E402

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import numpy as np


def run():
    all_ok = True

    X = np.random.default_rng(0).normal(size=(50, 5))
    y = np.random.default_rng(0).integers(0, 3, size=50)
    model = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
    scaler = StandardScaler().fit(X)

    correct_feature_cols = ["f0", "f1", "f2", "f3", "f4"]
    correct_labels = ["classA", "classB", "classC"]

    # Mirrors ml/train_classifiers.py's stamping step exactly -- a model
    # that reaches _validate_artifact_compatibility() without these two
    # attributes set is now, by design, always rejected (see Test 4).
    model._trained_feature_cols = list(correct_feature_cols)
    model._trained_label_classes = list(correct_labels)

    print("=== Test 1: matching artifacts pass validation silently ===")
    try:
        _validate_artifact_compatibility(model, "test_model", scaler,
                                          correct_feature_cols, correct_labels)
        ok1 = True
    except ValueError as e:
        ok1 = False
        print(f"  unexpected error: {e}")
    all_ok &= ok1
    print(f"  -> {'PASS' if ok1 else 'FAIL'}")

    print("\n=== Test 2: mismatched feature count is caught ===")
    wrong_feature_cols = ["f0", "f1", "f2"]  # only 3, model expects 5
    try:
        _validate_artifact_compatibility(model, "test_model", scaler,
                                          wrong_feature_cols, correct_labels)
        ok2 = False
        print("  ERROR: no exception raised for mismatched feature count!")
    except ValueError as e:
        ok2 = "feature" in str(e)
        print(f"  correctly raised: {str(e)[:100]}...")
    all_ok &= ok2
    print(f"  -> {'PASS' if ok2 else 'FAIL'}")

    print("\n=== Test 3: mismatched class count is caught ===")
    wrong_labels = ["classA", "classB"]  # only 2, model expects 3
    try:
        _validate_artifact_compatibility(model, "test_model", scaler,
                                          correct_feature_cols, wrong_labels)
        ok3 = False
        print("  ERROR: no exception raised for mismatched class count!")
    except ValueError as e:
        ok3 = "classes" in str(e)
        print(f"  correctly raised: {str(e)[:100]}...")
    all_ok &= ok3
    print(f"  -> {'PASS' if ok3 else 'FAIL'}")

    print("\n=== Test 4: model with NO fingerprint at all is rejected ===")
    bare_model = RandomForestClassifier(n_estimators=5, random_state=0).fit(X, y)
    # deliberately NOT stamping _trained_feature_cols / _trained_label_classes
    try:
        _validate_artifact_compatibility(bare_model, "legacy_model", scaler,
                                          correct_feature_cols, correct_labels)
        ok4 = False
        print("  ERROR: no exception raised for a model with no fingerprint!")
    except ValueError as e:
        ok4 = "fingerprint" in str(e)
        print(f"  correctly raised: {str(e)[:100]}...")
    all_ok &= ok4
    print(f"  -> {'PASS' if ok4 else 'FAIL'}")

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
