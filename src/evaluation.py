"""
Common evaluation protocol of the team: same folds, same four metrics.
Primary metric: macro F1.
"""
import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, make_scorer, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate

from src.data import RANDOM_STATE

METRICS = ["macro_f1", "balanced_accuracy", "roc_auc", "average_precision"]

SCORING = {
    "macro_f1": make_scorer(f1_score, average="macro", zero_division=0),
    "balanced_accuracy": "balanced_accuracy",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}


def make_cv():
    """Five grouped, stratified folds with the shared seed."""
    return StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def evaluate_cv(model, X, y, groups, n_jobs=None):
    """Mean and sd of every metric over the folds, training score and fit time."""
    res = cross_validate(model, X, y, groups=groups, cv=make_cv(), scoring=SCORING,
                         return_train_score=True, n_jobs=n_jobs)
    out = {}
    for m in METRICS:
        out[f"{m}_mean"] = res[f"test_{m}"].mean()
        out[f"{m}_std"] = res[f"test_{m}"].std()
    out["macro_f1_train"] = res["train_macro_f1"].mean()
    out["gap"] = out["macro_f1_train"] - out["macro_f1_mean"]
    out["fit_time_s"] = res["fit_time"].mean()
    out["fold_macro_f1"] = np.round(res["test_macro_f1"], 4).tolist()
    return out


def evaluate_test(y_true, proba, pred):
    """The same four metrics on the held-out test set."""
    return {
        "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "average_precision": average_precision_score(y_true, proba),
    }
