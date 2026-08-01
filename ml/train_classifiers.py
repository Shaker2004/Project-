#!/usr/bin/env python3
"""
train_classifiers.py -- loads dataset/processed/{train,val,test}.csv, trains
every available model from models.py (sklearn always, boosting/deep if
installed), evaluates each on the held-out test set, and writes:

  results/models/<name>.joblib (or .pt for torch models)
  results/graphs/<name>_confusion.png
  results/graphs/model_comparison.png
  results/logs/ml_results.csv   (accuracy, precision, recall, f1, roc_auc,
                                  train_time_sec, inference_time_sec per model)

Usage:
    python3 ml/train_classifiers.py --dataset-dir dataset/processed
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import LabelEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import sklearn_registry, boosting_registry, deep_model_specs
from evaluate import compute_metrics, plot_confusion_matrix, plot_model_comparison


NON_FEATURE_COLS = {"Flow_ID", "Src_IP", "Dst_IP", "Label", "TCP_Flags",
                     "src_switch", "dst_switch"}


def canonical_class_list(traffic_config_path: str = "config/traffic_config.yaml") -> list:
    """FIX (interface stability): previously LabelEncoder().fit(y_raw) derived
    the class->index mapping from whichever classes happened to be present in
    a given training CSV, in alphabetical order of what's PRESENT. If a future
    retrain's captures were missing one class (e.g. no 'replay' flows that
    cycle), every other class's index would silently shift too -- breaking
    any downstream consumer that depends on a stable index, most importantly
    the DQN state vector's traffic-class one-hot slot (rl/state_builder.py),
    which is built once and must not drift between classifier retrains.
    Fix: the canonical class list and order come from
    config/traffic_config.yaml's `classes` section (already the single
    source of truth for class names everywhere else in this pipeline), not
    from the training data. If a class is genuinely absent from a training
    batch, LabelEncoder still fits correctly against the FULL canonical list
    (sklearn allows fitting classes with zero samples of some labels is NOT
    supported directly, so instead we always sort against this fixed list --
    see load_split below).
    """
    with open(traffic_config_path) as f:
        cfg = yaml.safe_load(f)
    return sorted(c["name"] for c in cfg["classes"])  # sorted() = deterministic,
    # matches LabelEncoder's own alphabetical convention so existing saved
    # models/artifacts trained before this fix (with all 10 classes present)
    # are unaffected -- this only changes behavior when a class is missing.


def _split_row_count(path: Path) -> int:
    """Number of DATA rows in a split CSV (header excluded). Returns 0 for a
    missing file or a header-only file, so "missing" and "present but empty"
    are treated the same by the validity check below -- both mean there is
    no held-out data to evaluate against."""
    if not path.exists():
        return 0
    with open(path) as f:
        return max(sum(1 for _ in f) - 1, 0)


def _resolve_dataset_dir(requested_dir: Path, dir_explicit: bool) -> Path:
    """FIX (confirmed methodological gap): dataset/processed/{val,test}.csv
    can exist as header-only files (0 data rows) -- dataset_summary.md's own
    "Split sizes: train=3000 val=0 test=0" documents this for the current
    default dataset. Previously train_classifiers.py only checked
    `val.csv.exists()` (True even for a header-only file) and always loaded
    test.csv unconditionally, so an empty held-out split was silently
    accepted and fed into compute_metrics(). That is not a smaller
    evaluation, it is NO evaluation: metrics computed over 0 samples are
    either undefined or come back as some default that still gets written
    to results/logs/ml_results.csv looking like a real number -- a
    methodologically invalid, misleading result presented as if it were a
    genuine held-out test score.

    This checks test.csv/val.csv for actual data rows before any training
    happens, and:
      - if --dataset-dir was given explicitly by the caller and it's
        invalid, refuses to run (no silent substitution of a directory the
        caller didn't ask for);
      - if the default dataset dir is invalid, falls back to the sibling
        `processed_early` directory ONLY if it has real (non-empty) val AND
        test splits, and says so explicitly rather than switching silently;
      - otherwise refuses to run at all.
    """
    test_rows = _split_row_count(requested_dir / "test.csv")
    val_path = requested_dir / "val.csv"
    val_present_but_empty = val_path.exists() and _split_row_count(val_path) == 0

    if test_rows > 0 and not val_present_but_empty:
        return requested_dir

    problems = []
    if test_rows == 0:
        problems.append("test.csv is missing or has 0 data rows")
    if val_present_but_empty:
        problems.append("val.csv exists but has 0 data rows")
    problem_str = "; ".join(problems)

    if dir_explicit:
        raise RuntimeError(
            f"[train_classifiers] INVALID DATASET DIR '{requested_dir}': {problem_str}. "
            f"Evaluating against an empty held-out split is not a valid test/val "
            f"measurement -- it would silently produce a misleading or undefined "
            f"metric instead of a real generalization estimate, i.e. exactly the "
            f"methodologically-invalid-evaluation / leakage-by-omission this check "
            f"exists to prevent. --dataset-dir was given explicitly, so no automatic "
            f"fallback is applied. Point --dataset-dir at a directory with real "
            f"train/val/test splits (e.g. dataset/processed_early), or regenerate "
            f"'{requested_dir}' with dataset_builder.py so enough distinct capture "
            f"runs exist per class to hold out a genuine val/test split."
        )

    fallback_dir = requested_dir.parent / "processed_early"
    fb_test_rows = _split_row_count(fallback_dir / "test.csv")
    fb_val_rows = _split_row_count(fallback_dir / "val.csv")
    if fallback_dir.exists() and fb_test_rows > 0 and fb_val_rows > 0:
        print(f"[train_classifiers] WARNING: default dataset dir '{requested_dir}' -- "
              f"{problem_str}. Falling back to '{fallback_dir}', which has real "
              f"train/val/test splits (val={fb_val_rows} rows, test={fb_test_rows} "
              f"rows). An empty held-out split would silently produce a meaningless "
              f"or misleading metric instead of a genuine evaluation.")
        return fallback_dir

    raise RuntimeError(
        f"[train_classifiers] INVALID DATASET DIR '{requested_dir}': {problem_str}, and "
        f"no usable fallback was found ('{fallback_dir}' also lacks non-empty val/test "
        f"splits). Refusing to train/evaluate: computing metrics against an empty "
        f"held-out set is not a valid evaluation and would silently produce a "
        f"misleading result. Regenerate a dataset with genuine held-out val/test "
        f"splits (capture more distinct runs per class -- see dataset_summary.md) "
        f"before running this script."
    )


def load_split(path: Path, encoder: LabelEncoder = None, scaler: StandardScaler = None,
                feature_cols=None, fit=False, class_list=None):
    df = pd.read_csv(path)
    if feature_cols is None:
        # FIX (information-leakage risk found in review): dataset_builder.py's
        # join_ryu_link_stats() adds switch_context_* columns -- coarse,
        # switch-wide averages NOT time-matched to when each flow was
        # actually active (see that function's docstring). Without this
        # exclusion, these would be silently auto-detected as numeric
        # features and could teach the classifier a spurious correlation
        # between "which switch happened to be busy overall" and traffic
        # class, rather than genuine flow characteristics.
        feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS
                         and not c.startswith("switch_context_")
                         and pd.api.types.is_numeric_dtype(df[c])]
    X = df[feature_cols].fillna(0).values.astype(np.float32)
    y_raw = df["Label"].values

    if fit:
        encoder = LabelEncoder()
        encoder.classes_ = np.array(class_list or sorted(pd.unique(y_raw)))
        missing = set(pd.unique(y_raw)) - set(encoder.classes_)
        if missing:
            raise ValueError(f"Training data contains classes not in the canonical "
                              f"list from traffic_config.yaml: {missing}. Update the "
                              f"config or investigate why an unexpected label appeared.")
        scaler = StandardScaler().fit(X)
    y = encoder.transform(y_raw)
    X = scaler.transform(X)
    return X, y, feature_cols, encoder, scaler


def train_sklearn_models(models: dict, X_train, y_train, X_test, y_test, class_names,
                          out_models_dir, out_graphs_dir, feature_cols=None,
                          X_val=None, y_val=None):
    results = {}
    for name, model in models.items():
        print(f"[train] {name} ...")
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        t0 = time.time()
        y_pred = model.predict(X_test)
        infer_time = (time.time() - t0) / max(len(X_test), 1)

        y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None
        metrics = compute_metrics(y_test, y_pred, y_proba, class_names)
        metrics["train_time_sec"] = train_time
        metrics["inference_time_sec_per_sample"] = infer_time

        # BUG FIX (review finding #9): dataset/processed/val.csv was
        # produced by dataset_builder.py's stratified split but never
        # loaded or used anywhere -- no model selection, no hyperparameter
        # comparison, nothing based on it. The risk isn't just an unused
        # file: without val actually filling that role, any future manual
        # tuning pass would end up using test.csv as an ad hoc validation
        # set (the only split actually available for iterating against),
        # which erodes the held-out test metric's validity over time. Score
        # every model on val too and log it (suffix _val) so val genuinely
        # has a role -- see main()'s best-model selection below, which
        # picks by val performance, not test.
        if X_val is not None:
            y_pred_val = model.predict(X_val)
            y_proba_val = model.predict_proba(X_val) if hasattr(model, "predict_proba") else None
            val_metrics = compute_metrics(y_val, y_pred_val, y_proba_val, class_names)
            for k, v in val_metrics.items():
                metrics[f"{k}_val"] = v

        results[name] = metrics

        # BUG FIX (review finding #5): serving_api.py's compatibility check
        # previously compared only feature/class COUNTS between the loaded
        # model and feature_cols.json/label_classes.json, since the model
        # was fit on a plain numpy array (X = df[feature_cols].values) with
        # no column names attached, so there was nothing to compare against
        # for content/order. Stamp the exact training-time feature order and
        # class list onto the model object itself before saving, so serving
        # can detect a swapped-but-same-length column, not just a changed
        # column count.
        model._trained_feature_cols = list(feature_cols) if feature_cols else None
        model._trained_label_classes = list(class_names)

        # BUG FIX (undeployable artifact if a class is absent from train.csv):
        # class_names is the FULL canonical list from traffic_config.yaml
        # (this is deliberate -- it's what keeps the DQN state vector's
        # one-hot class index stable across retrains, see
        # canonical_class_list()'s docstring). But sklearn's model.classes_
        # is set from whatever labels actually appeared in y_train, so if a
        # canonical class had zero rows in train.csv, model.classes_ ends up
        # SHORTER than class_names. Previously this went undetected here --
        # the model trained "successfully" and was saved -- and only
        # surfaced later as a hard rejection in serving_api.py's
        # _validate_artifact_compatibility, disconnected in time from this
        # run. Surface it here immediately instead, and stamp a SEPARATE
        # fingerprint of what the model actually learned so serving can
        # validate against reality rather than the aspirational full list.
        model_classes = getattr(model, "classes_", None)
        if model_classes is not None:
            present = [class_names[i] for i in model_classes] if all(
                isinstance(c, (int, np.integer)) for c in model_classes) else list(model_classes)
            model._trained_present_classes = list(present)
            missing = set(class_names) - set(present)
            if missing:
                print(f"    WARNING: {name} never saw class(es) {sorted(missing)} "
                      f"in train.csv -- model.classes_ has {len(present)}/"
                      f"{len(class_names)} canonical classes. It will still be "
                      f"saved (indices for other classes remain stable), but "
                      f"cannot predict the missing class(es). Investigate why "
                      f"the training split/capture is missing this data.")

        joblib.dump(model, Path(out_models_dir) / f"{name}.joblib")
        plot_confusion_matrix(y_test, y_pred, class_names,
                               Path(out_graphs_dir) / f"{name}_confusion.png")
        print(f"    acc={metrics['accuracy']:.4f} f1={metrics['f1_macro']:.4f} "
              f"train_time={train_time:.2f}s")
    return results


def train_deep_models(X_train, y_train, X_test, y_test, class_names,
                       out_models_dir, out_graphs_dir, epochs=15, batch_size=64,
                       X_val=None, y_val=None, early_stop_patience=3):
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        print("[train] torch not installed -- skipping CNN/LSTM/Transformer "
              "(pip install torch --break-system-packages on the lab machine)")
        return {}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    input_dim = X_train.shape[1]
    num_classes = len(class_names)

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train, dtype=torch.long))
    test_ds = TensorDataset(torch.tensor(X_test), torch.tensor(y_test, dtype=torch.long))
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_dl = DataLoader(test_ds, batch_size=batch_size)
    val_dl = None
    if X_val is not None:
        val_ds = TensorDataset(torch.tensor(X_val), torch.tensor(y_val, dtype=torch.long))
        val_dl = DataLoader(val_ds, batch_size=batch_size)

    results = {}
    specs = deep_model_specs()  # single source of truth (ml/models.py), not a
                                  # second, independently-maintained copy of
                                  # the same CNN/LSTM/Transformer class list
    for name, cls in specs.items():
        print(f"[train] {name} (torch, device={device}) ...")
        model = cls(input_dim, num_classes).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        loss_fn = nn.CrossEntropyLoss()

        # BUG FIX (review finding #9): epochs used to run to a fixed count
        # with no reference to val.csv at all (see train_sklearn_models'
        # docstring note above for why an unused val split is a real gap,
        # not just cosmetic). Track val loss each epoch and keep the
        # best-val-loss weights; stop early if val loss hasn't improved for
        # early_stop_patience epochs, restoring the best checkpoint before
        # final test evaluation below.
        best_val_loss = float("inf")
        best_state = None
        epochs_since_improve = 0

        t0 = time.time()
        for epoch in range(epochs):
            model.train()
            for xb, yb in train_dl:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()

            if val_dl is not None:
                model.eval()
                val_loss_total, val_n = 0.0, 0
                with torch.no_grad():
                    for xb, yb in val_dl:
                        xb, yb = xb.to(device), yb.to(device)
                        loss = loss_fn(model(xb), yb)
                        val_loss_total += loss.item() * len(xb)
                        val_n += len(xb)
                val_loss = val_loss_total / max(val_n, 1)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}
                    epochs_since_improve = 0
                else:
                    epochs_since_improve += 1
                    if epochs_since_improve >= early_stop_patience:
                        print(f"    early stopping at epoch {epoch + 1} "
                              f"(val_loss={val_loss:.4f}, best={best_val_loss:.4f})")
                        break
        if best_state is not None:
            model.load_state_dict(best_state)
        train_time = time.time() - t0

        model.eval()
        all_preds, all_proba, all_true = [], [], []
        t0 = time.time()
        with torch.no_grad():
            for xb, yb in test_dl:
                xb = xb.to(device)
                logits = model(xb)
                proba = torch.softmax(logits, dim=1).cpu().numpy()
                all_proba.append(proba)
                all_preds.append(proba.argmax(axis=1))
                all_true.append(yb.numpy())
        infer_time = (time.time() - t0) / max(len(X_test), 1)

        y_pred = np.concatenate(all_preds)
        y_proba = np.concatenate(all_proba)
        y_true = np.concatenate(all_true)

        metrics = compute_metrics(y_true, y_pred, y_proba, class_names)
        metrics["train_time_sec"] = train_time
        metrics["inference_time_sec_per_sample"] = infer_time

        if val_dl is not None:
            model.eval()
            val_preds, val_proba, val_true = [], [], []
            with torch.no_grad():
                for xb, yb in val_dl:
                    xb = xb.to(device)
                    logits = model(xb)
                    proba = torch.softmax(logits, dim=1).cpu().numpy()
                    val_proba.append(proba)
                    val_preds.append(proba.argmax(axis=1))
                    val_true.append(yb.numpy())
            val_metrics = compute_metrics(np.concatenate(val_true), np.concatenate(val_preds),
                                           np.concatenate(val_proba), class_names)
            for k, v in val_metrics.items():
                metrics[f"{k}_val"] = v
            metrics["best_val_loss"] = best_val_loss

        results[name] = metrics

        torch.save(model.state_dict(), Path(out_models_dir) / f"{name}.pt")
        plot_confusion_matrix(y_true, y_pred, class_names,
                               Path(out_graphs_dir) / f"{name}_confusion.png")
        print(f"    acc={metrics['accuracy']:.4f} f1={metrics['f1_macro']:.4f} "
              f"train_time={train_time:.2f}s")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", default="dataset/processed")
    parser.add_argument("--out-models-dir", default="results/models")
    parser.add_argument("--out-graphs-dir", default="results/graphs")
    parser.add_argument("--out-log", default="results/logs/ml_results.csv")
    parser.add_argument("--skip-deep", action="store_true")
    args = parser.parse_args()

    ds_dir_explicit = args.dataset_dir != parser.get_default("dataset_dir")
    ds_dir = _resolve_dataset_dir(Path(args.dataset_dir), ds_dir_explicit)
    Path(args.out_models_dir).mkdir(parents=True, exist_ok=True)
    Path(args.out_graphs_dir).mkdir(parents=True, exist_ok=True)
    Path(args.out_log).parent.mkdir(parents=True, exist_ok=True)

    class_list = canonical_class_list()
    X_train, y_train, feature_cols, encoder, scaler = load_split(
        ds_dir / "train.csv", fit=True, class_list=class_list)
    X_test, y_test, _, _, _ = load_split(ds_dir / "test.csv", encoder, scaler, feature_cols)
    X_val, y_val = None, None
    if (ds_dir / "val.csv").exists():
        X_val, y_val, _, _, _ = load_split(ds_dir / "val.csv", encoder, scaler, feature_cols)

    # Explicit guard, kept even though _resolve_dataset_dir already checked the
    # files on disk: this catches the same failure mode (metrics computed on an
    # empty held-out split) if load_split's own filtering/parsing ever drops all
    # rows for a reason the file-level row count didn't -- fail loudly rather
    # than silently proceeding to compute_metrics() on a 0-length array.
    if X_test.shape[0] == 0:
        raise RuntimeError(
            f"[train_classifiers] REFUSING TO EVALUATE: '{ds_dir / 'test.csv'}' resolved "
            f"to 0 usable rows after loading. Computing test metrics on an empty array "
            f"is not a valid evaluation and would silently produce a misleading result."
        )
    if X_val is not None and X_val.shape[0] == 0:
        raise RuntimeError(
            f"[train_classifiers] REFUSING TO EVALUATE: '{ds_dir / 'val.csv'}' resolved "
            f"to 0 usable rows after loading. Computing val metrics on an empty array "
            f"is not a valid evaluation and would silently produce a misleading result."
        )

    class_names = list(encoder.classes_)
    print(f"Loaded train={X_train.shape}, "
          f"val={X_val.shape if X_val is not None else None}, test={X_test.shape}, "
          f"classes={class_names}")

    models_dir = Path(args.out_models_dir)
    joblib.dump(scaler, models_dir / "scaler.joblib")
    (models_dir / "feature_cols.json").write_text(json.dumps(feature_cols))
    (models_dir / "label_classes.json").write_text(json.dumps(class_names))

    all_results = {}
    sk_models = sklearn_registry()
    sk_models.update(boosting_registry())
    all_results.update(train_sklearn_models(sk_models, X_train, y_train, X_test, y_test,
                                             class_names, args.out_models_dir,
                                             args.out_graphs_dir, feature_cols=feature_cols,
                                             X_val=X_val, y_val=y_val))
    if not args.skip_deep:
        all_results.update(train_deep_models(X_train, y_train, X_test, y_test, class_names,
                                              args.out_models_dir, args.out_graphs_dir,
                                              X_val=X_val, y_val=y_val))

    plot_model_comparison(all_results, Path(args.out_graphs_dir) / "model_comparison.png")

    rows = []
    for name, m in all_results.items():
        rows.append({"model": name, **m})
    pd.DataFrame(rows).to_csv(args.out_log, index=False)
    print(f"\nSaved results to {args.out_log}")

    # BUG FIX (review finding #9): report a val-based "best model"
    # recommendation now that val.csv is actually scored -- selection by
    # val performance (not test) is the whole point of holding val out
    # separately from the final, only-look-at-it-once test metric.
    if X_val is not None:
        scored = {n: m["f1_macro_val"] for n, m in all_results.items()
                  if m.get("f1_macro_val") is not None}
        if scored:
            best_name = max(scored, key=scored.get)
            print(f"Best model by val f1_macro: {best_name} "
                  f"(val f1_macro={scored[best_name]:.4f}, "
                  f"test f1_macro={all_results[best_name]['f1_macro']:.4f})")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
    from banner import print_banner
    print_banner(__file__)

    main()
