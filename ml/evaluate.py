#!/usr/bin/env python3
"""
evaluate.py -- shared evaluation for every model in train_classifiers.py, so
all models (classical, boosting, deep) are scored identically and comparably.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                              confusion_matrix, roc_auc_score, ConfusionMatrixDisplay)
from sklearn.preprocessing import label_binarize


def compute_metrics(y_true, y_pred, y_proba, class_names) -> dict:
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)

    roc_auc = None
    if y_proba is not None:
        try:
            y_true_bin = label_binarize(y_true, classes=list(range(len(class_names))))
            if y_true_bin.shape[1] == 1:  # binary edge case
                roc_auc = roc_auc_score(y_true, y_proba[:, 1])
            else:
                roc_auc = roc_auc_score(y_true_bin, y_proba, average="macro",
                                         multi_class="ovr")
        except Exception:
            roc_auc = None

    return {"accuracy": acc, "precision_macro": precision, "recall_macro": recall,
            "f1_macro": f1, "roc_auc_macro": roc_auc}


def plot_confusion_matrix(y_true, y_pred, class_names, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    plt.title(Path(out_path).stem.replace("_confusion", "") + " -- Confusion Matrix")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_model_comparison(results: dict, out_path):
    """results: {model_name: {"accuracy":..., "f1_macro":..., "train_time":...}}"""
    names = list(results.keys())
    accs = [results[n]["accuracy"] for n in names]
    f1s = [results[n]["f1_macro"] for n in names]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.1), 5))
    ax.bar(x - width / 2, accs, width, label="Accuracy")
    ax.bar(x + width / 2, f1s, width, label="Macro F1")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=40, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.set_title("Model comparison -- accuracy vs macro F1")
    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()
