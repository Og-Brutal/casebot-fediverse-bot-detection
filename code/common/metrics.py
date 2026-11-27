"""Shared evaluation utilities: identical metrics for every approach."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_score,
    recall_score, roc_auc_score, average_precision_score, log_loss,
    confusion_matrix, matthews_corrcoef, cohen_kappa_score,
)


def ece_score(y_true, proba, n_bins: int = 15) -> float:
    """Expected calibration error (top-label, equal-width bins)."""
    proba = np.asarray(proba)
    if proba.ndim == 1:
        proba = np.c_[1 - proba, proba]
    conf = proba.max(1)
    pred = proba.argmax(1)
    correct = (pred == np.asarray(y_true)).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def brier(y_true, proba) -> float:
    proba = np.asarray(proba)
    if proba.ndim == 1:
        proba = np.c_[1 - proba, proba]
    onehot = np.eye(proba.shape[1])[np.asarray(y_true)]
    return float(((proba - onehot) ** 2).sum(1).mean())


def evaluate(y_true, proba, labels=None) -> dict:
    """All metrics from class-probability output (binary: (n,) or (n,2))."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    if proba.ndim == 1:
        proba = np.c_[1 - proba, proba]
    pred = proba.argmax(1)
    k = proba.shape[1]
    out = {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "f1_weighted": f1_score(y_true, pred, average="weighted"),
        "f1_macro": f1_score(y_true, pred, average="macro"),
        "precision_weighted": precision_score(y_true, pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_true, pred),
        "kappa": cohen_kappa_score(y_true, pred),
        "log_loss": log_loss(y_true, np.clip(proba, 1e-7, 1), labels=list(range(k))),
        "brier": brier(y_true, proba),
        "ece": ece_score(y_true, proba),
    }
    if k == 2:
        out["roc_auc"] = roc_auc_score(y_true, proba[:, 1])
        out["pr_auc"] = average_precision_score(y_true, proba[:, 1])
        out["f1_bot"] = f1_score(y_true, pred, pos_label=1)
    else:
        out["roc_auc"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
    return out


def mcnemar(y, pred_a, pred_b) -> tuple[int, int, float]:
    """Exact McNemar test on paired predictions. Returns (b, c, p)."""
    a_ok = pred_a == y
    b_ok = pred_b == y
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return b, c, float(p)


def corrected_resampled_ttest(diffs, n_train: int, n_test: int) -> tuple[float, float]:
    """Nadeau & Bengio (2003) corrected repeated-CV t-test on per-fold differences."""
    d = np.asarray(diffs, dtype=float)
    k = d.size
    var = d.var(ddof=1)
    if var == 0:
        return float("inf") if d.mean() else 0.0, 0.0 if d.mean() else 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


def bootstrap_ci(y, pred, metric=accuracy_score, n: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        vals.append(metric(y[idx], pred[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
