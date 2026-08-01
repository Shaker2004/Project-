#!/usr/bin/env python3
"""
models.py -- model registry for traffic classification. Classical models
(sklearn) are always available; XGBoost/LightGBM/PyTorch are optional and the
registry silently (with a printed notice) skips what isn't installed rather
than crashing the whole training run -- so `train_classifiers.py` degrades
gracefully on a machine that only has scikit-learn.
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier


def sklearn_registry(random_state=42) -> dict:
    return {
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=random_state,
                                                n_jobs=-1),
        "DecisionTree": DecisionTreeClassifier(random_state=random_state),
        "SVM": SVC(kernel="rbf", probability=True, random_state=random_state),
        "KNN": KNeighborsClassifier(n_neighbors=7),
        "NaiveBayes": GaussianNB(),
        "MLP": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300,
                              random_state=random_state),
    }


def boosting_registry(random_state=42) -> dict:
    reg = {}
    try:
        from xgboost import XGBClassifier
        reg["XGBoost"] = XGBClassifier(n_estimators=300, max_depth=8, eval_metric="mlogloss",
                                        random_state=random_state, n_jobs=-1)
    except ImportError:
        print("[models] xgboost not installed -- skipping. "
              "Install with: pip install xgboost --break-system-packages")
    try:
        from lightgbm import LGBMClassifier
        reg["LightGBM"] = LGBMClassifier(n_estimators=300, random_state=random_state,
                                          n_jobs=-1, verbose=-1)
    except ImportError:
        print("[models] lightgbm not installed -- skipping. "
              "Install with: pip install lightgbm --break-system-packages")
    return reg


def deep_model_specs() -> dict:
    """Returns constructor callables (not instances) for the PyTorch models,
    since they need input_dim/num_classes known at dataset-load time. Empty
    dict if torch isn't installed."""
    try:
        import torch  # noqa: F401
    except ImportError:
        print("[models] torch not installed -- skipping CNN/LSTM/Transformer. "
              "Install with: pip install torch --break-system-packages")
        return {}
    from deep_models import CNN1DClassifier, LSTMClassifier, TransformerClassifier
    return {
        "CNN": CNN1DClassifier,
        "LSTM": LSTMClassifier,
        "Transformer": TransformerClassifier,
    }


def full_registry(random_state=42) -> dict:
    reg = {}
    reg.update(sklearn_registry(random_state))
    reg.update(boosting_registry(random_state))
    return reg  # deep models handled separately in train_classifiers.py (need torch training loop)
