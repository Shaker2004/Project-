#!/usr/bin/env python3
"""
serving_api.py -- small Flask REST service wrapping the best trained model
from ml/train_classifiers.py. The Ryu app (or anything else) POSTs a flow's
online feature dict (from flow_feature_accumulator.py) to /predict and gets
back {"label": ..., "confidence": ..., "probabilities": {...}}.

This is deliberately a separate process from ryu_app/stats_and_forwarding.py:
Ryu's event loop must not block on model inference, and keeping model-serving
out-of-process means the model can be retrained/reloaded without restarting
the controller (POST /reload).

Run (after training on the EARLY-FLOW dataset -- see
docs/pipeline_design.md "Train/serve skew fix" -- not the full-flow one):
    python3 ml/train_classifiers.py --dataset-dir dataset/processed_early \
        --out-models-dir results/models_online --out-log results/logs/ml_results_online.csv

    python3 online_classifier/serving_api.py --model-dir results/models_online \
        --ml-results results/logs/ml_results_online.csv --port 9091

Ryu-side usage (inside stats_and_forwarding.py or a sibling module):
    import requests
    resp = requests.post("http://127.0.0.1:9091/predict", json=feature_dict, timeout=0.5)
    predicted_class = resp.json()["label"]
"""
import argparse
import csv
import json
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify

app = Flask(__name__)
STATE = {}
# BUG FIX (review finding): the Flask dev server is run with threaded=True
# (see main()) so /predict requests can be served concurrently with each
# other and with a /reload call. load_state() replaces several STATE keys
# (model, feature_cols, encoder_classes, scaler) one at a time with plain
# dict assignments, not atomically -- a /predict request running on another
# thread in the middle of a /reload could read e.g. the NEW model but the
# OLD feature_cols/scaler, an internally-inconsistent combination that was
# never validated together and was never intended to be used together.
# STATE_LOCK serializes all reads (/predict) and writes (/reload) of STATE
# so a request always sees either the fully-old or fully-new state, never a
# torn mix of the two.
STATE_LOCK = threading.Lock()


def pick_best_model(ml_results_csv: str, model_dir: str) -> str:
    """FIX (real bug found in review): this used to pick purely by highest
    f1_macro in ml_results_csv, without checking whether that model's
    .joblib actually exists in model_dir. In the shipped results/models(_online)/
    artifacts, RandomForest.joblib was intentionally removed (it was
    19-26MB, see RandomForest_REMOVED.txt) but RandomForest still scores
    highest in both ml_results.csv and ml_results_online.csv -- so this
    used to pick "RandomForest" and then crash with FileNotFoundError the
    moment load_state() tried to joblib.load() it, before the server could
    even start. Now only considers candidates whose .joblib file is
    actually present on disk, so it degrades to the best AVAILABLE model
    instead of crashing on the best-on-paper one."""
    df = pd.read_csv(ml_results_csv)
    df = df[df["model"].isin(["RandomForest", "DecisionTree", "SVM", "KNN",
                               "NaiveBayes", "MLP", "XGBoost", "LightGBM"])]  # sklearn-loadable only
    df = df[df["model"].apply(lambda name: (Path(model_dir) / f"{name}.joblib").exists())]
    if df.empty:
        raise FileNotFoundError(
            f"No usable .joblib model files found in {model_dir} matching any "
            f"row of {ml_results_csv}. Re-run ml/train_classifiers.py to "
            f"regenerate model artifacts, or pass --model-name explicitly."
        )
    best = df.sort_values("f1_macro", ascending=False).iloc[0]
    return best["model"]


def load_state(model_dir: str, ml_results_csv: str, feature_cols_path: str,
                encoder_path: str, scaler_path: str, model_name: str = None):
    model_name = model_name or pick_best_model(ml_results_csv, model_dir)
    model = joblib.load(Path(model_dir) / f"{model_name}.joblib")
    feature_cols = json.loads(Path(feature_cols_path).read_text())
    encoder_classes = json.loads(Path(encoder_path).read_text())
    scaler = joblib.load(scaler_path)

    _validate_artifact_compatibility(model, model_name, scaler, feature_cols, encoder_classes)

    # BUG FIX (review finding): build the replacement state as a separate
    # dict and swap it into STATE under STATE_LOCK in one shot, instead of
    # mutating the shared STATE dict key-by-key with no lock. This is what
    # actually closes the race described at STATE_LOCK's definition --
    # without the lock+single-swap, a concurrent /predict could still
    # observe a half-updated STATE even if each individual dict assignment
    # is itself atomic in CPython, since the four keys were updated as four
    # separate steps a reader could interleave with.
    new_state = {
        "model_name": model_name,
        "model": model,
        "feature_cols": feature_cols,
        "encoder_classes": encoder_classes,
        "scaler": scaler,
    }
    with STATE_LOCK:
        STATE.clear()
        STATE.update(new_state)
    print(f"[serving_api] loaded model={model_name}, "
          f"{len(feature_cols)} features, {len(encoder_classes)} classes")


def _validate_artifact_compatibility(model, model_name, scaler, feature_cols, encoder_classes):
    """FIX (real gap found in review): previously these four artifacts
    (model, scaler, feature_cols.json, label_classes.json) were loaded and
    used with NO check that they actually came from the same training run
    -- e.g. if a model was retrained with a different feature set but an
    old feature_cols.json was left in place, predict() would silently feed
    the wrong number/order of features into the model (or crash with an
    opaque sklearn shape-mismatch error deep in a request, not at startup
    where it's actually debuggable). Fails loudly and immediately instead.

    DECISION (project owner): the model's `_trained_feature_cols` /
    `_trained_label_classes` fingerprints (stamped by ml/train_classifiers.py
    on every model it saves) are REQUIRED. A model missing either one is
    rejected -- there is no more silent "count-only" degraded-check
    fallback for legacy artifacts.
    """
    errors = []

    n_features_expected = len(feature_cols)
    model_n_features = getattr(model, "n_features_in_", None)
    if model_n_features is not None and model_n_features != n_features_expected:
        errors.append(f"model '{model_name}' expects {model_n_features} features "
                       f"but feature_cols.json has {n_features_expected}")

    scaler_n_features = getattr(scaler, "n_features_in_", None)
    if scaler_n_features is not None and scaler_n_features != n_features_expected:
        errors.append(f"scaler expects {scaler_n_features} features but "
                       f"feature_cols.json has {n_features_expected}")

    # FIX (false-positive rejection when a class is legitimately absent from
    # training data): model.classes_ reflects only the labels sklearn
    # actually saw in y_train, which is validly SHORTER than the full
    # canonical list in label_classes.json (encoder_classes) whenever a rare
    # class had zero rows in that particular train.csv -- this is not an
    # artifact mismatch, it's expected behavior that ml/train_classifiers.py
    # now warns about at training time. Compare model.classes_ against the
    # model's OWN _trained_present_classes fingerprint (what it actually
    # learned) instead of the aspirational full canonical list. Models saved
    # before this fix won't have _trained_present_classes -- fall back to the
    # old full-list comparison for those so nothing regresses.
    model_classes = getattr(model, "classes_", None)
    trained_present_classes = getattr(model, "_trained_present_classes", None)
    if model_classes is not None:
        expected_len = (len(trained_present_classes) if trained_present_classes is not None
                         else len(encoder_classes))
        if len(model_classes) != expected_len:
            errors.append(f"model '{model_name}' has {len(model_classes)} classes but "
                           f"expected {expected_len} "
                           f"({'from _trained_present_classes fingerprint' if trained_present_classes is not None else 'from label_classes.json'})")

    # DECISION (per project owner, review finding closed): the
    # _trained_feature_cols / _trained_label_classes fingerprints
    # ml/train_classifiers.py stamps onto every model it saves are now
    # REQUIRED, not optional. Previously, a model missing this fingerprint
    # (e.g. an older artifact saved before this stamping existed, or one
    # produced by some other script entirely) degraded silently to a
    # count-only check -- which passes for two feature lists of the same
    # length even if their order or contents differ, letting an
    # incompatible model/feature_cols.json pair load and serve wrong
    # predictions with no error. Any model lacking either fingerprint is
    # now rejected outright at startup/reload; re-run
    # ml/train_classifiers.py to regenerate a conformant artifact.
    trained_feature_cols = getattr(model, "_trained_feature_cols", None)
    if trained_feature_cols is None:
        errors.append(
            f"model '{model_name}' has no '_trained_feature_cols' fingerprint "
            f"-- this is required (models must be produced by the current "
            f"ml/train_classifiers.py, which stamps this automatically). "
            f"Re-train the model instead of loading a legacy artifact.")
    elif trained_feature_cols != list(feature_cols):
        errors.append(
            f"model '{model_name}' was trained on feature_cols "
            f"{trained_feature_cols} but the loaded feature_cols.json is "
            f"{list(feature_cols)} -- order or contents differ even "
            f"though the count may match")

    trained_label_classes = getattr(model, "_trained_label_classes", None)
    if trained_label_classes is None:
        errors.append(
            f"model '{model_name}' has no '_trained_label_classes' "
            f"fingerprint -- this is required (models must be produced by "
            f"the current ml/train_classifiers.py, which stamps this "
            f"automatically). Re-train the model instead of loading a "
            f"legacy artifact.")
    elif trained_label_classes != list(encoder_classes):
        errors.append(
            f"model '{model_name}' was trained on label classes "
            f"{trained_label_classes} but the loaded label_classes.json is "
            f"{list(encoder_classes)}")

    if errors:
        raise ValueError(
            "Incompatible serving artifacts detected (model/scaler/feature_cols/"
            "label_classes were not all produced by the same training run):\n  "
            + "\n  ".join(errors) +
            "\nRe-run ml/train_classifiers.py to regenerate all four artifacts "
            "together, or point --model-name at a model actually trained with "
            "this feature_cols.json/label_classes.json pair."
        )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True)

    # BUG FIX (review finding): missing feature columns used to be silently
    # zero-filled and the request would still return a normal-looking,
    # confident prediction. That hides real schema drift between
    # flow_feature_accumulator.py and feature_cols.json -- e.g. a renamed or
    # dropped feature -- behind what looks like a healthy classifier, and a
    # zero is not a neutral/no-op value for most of these features (it can
    # look like "brand new flow, zero bytes seen" to the model, actively
    # steering the prediction rather than just being absent). This is now a
    # hard client error so the mismatch gets fixed at the source instead of
    # silently corrupting predictions.
    with STATE_LOCK:
        feature_cols = STATE["feature_cols"]
        scaler = STATE["scaler"]
        model = STATE["model"]
        encoder_classes = STATE["encoder_classes"]
        model_name = STATE["model_name"]

    missing_cols = [col for col in feature_cols if col not in payload]
    if missing_cols:
        return jsonify({
            "error": "missing_features",
            "message": (f"/predict payload is missing {len(missing_cols)} "
                        f"feature column(s) required by the loaded model "
                        f"('{model_name}'). Refusing to zero-fill, since "
                        f"that would silently mask a schema mismatch between "
                        f"the feature extractor and the model."),
            "missing_features": missing_cols,
        }), 400

    row = [payload[col] for col in feature_cols]
    X = scaler.transform(np.array([row], dtype=np.float32))
    pred_idx = int(model.predict(X)[0])
    label = encoder_classes[pred_idx]
    proba = {}
    confidence = None
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)[0]
        proba = {encoder_classes[i]: float(p[i]) for i in range(len(p))}
        confidence = float(p[pred_idx])

    _log_prediction(payload, label, confidence)
    return jsonify({"label": label, "confidence": confidence, "probabilities": proba,
                     "model_used": model_name})


def _log_prediction(payload, label, confidence):
    log_path = Path("results/logs/online_predictions.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["timestamp", "predicted_label", "confidence", "five_tuple"])
        w.writerow([time.time(), label, confidence, payload.get("five_tuple", "")])


@app.route("/reload", methods=["POST"])
def reload_model():
    body = request.get_json(force=True) if request.data else {}
    load_state(body.get("model_dir", "results/models_online"),
                body.get("ml_results", "results/logs/ml_results_online.csv"),
                body.get("feature_cols_path", "results/models_online/feature_cols.json"),
                body.get("encoder_path", "results/models_online/label_classes.json"),
                body.get("scaler_path", "results/models_online/scaler.joblib"),
                body.get("model_name"))
    return jsonify({"status": "reloaded", "model": STATE["model_name"]})


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": STATE.get("model_name")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="results/models_online",
                         help="Must be a directory produced by training on the EARLY-FLOW "
                              "dataset (see module docstring) -- results/models/ (full-flow) "
                              "is a different, incompatible feature distribution.")
    parser.add_argument("--ml-results", default="results/logs/ml_results_online.csv")
    parser.add_argument("--feature-cols-path", default="results/models_online/feature_cols.json")
    parser.add_argument("--encoder-path", default="results/models_online/label_classes.json")
    parser.add_argument("--scaler-path", default="results/models_online/scaler.joblib")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--port", type=int, default=9091)
    args = parser.parse_args()

    load_state(args.model_dir, args.ml_results, args.feature_cols_path,
               args.encoder_path, args.scaler_path, args.model_name)
    # Without threaded=True, Werkzeug's dev server handles one request at a
    # time. Multiple flows becoming classify-ready simultaneously (each
    # dispatched concurrently via hub.spawn() in _async_classify_and_reroute)
    # would queue behind each other here -- see rl/agent_server.py's identical
    # fix for the same reason.
    app.run(host="0.0.0.0", port=args.port, threaded=True)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
