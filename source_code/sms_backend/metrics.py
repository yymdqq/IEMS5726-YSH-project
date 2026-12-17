"""Shared threshold semantics and evaluation, used for training and inference."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def classify(scores, threshold: float) -> np.ndarray:
    # Strict > makes threshold 1.0 a valid 'block nothing' policy.
    return (np.asarray(scores, dtype=float) > threshold).astype(int)


def measure(labels, scores, threshold: float) -> dict:
    y = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(y) != len(scores) or not len(y):
        raise ValueError("Labels and scores must have the same nonzero length.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Scores must be finite and between 0 and 1.")
    predicted = classify(scores, threshold)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold), "samples": len(y),
        "accuracy": float(accuracy_score(y, predicted)),
        "spam_precision": float(precision_score(y, predicted, zero_division=0)),
        "spam_recall": float(recall_score(y, predicted, zero_division=0)),
        "spam_f1": float(f1_score(y, predicted, zero_division=0)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "ham_false_positive_rate": float(fp / (tn + fp)),
        "spam_false_negative_rate": float(fn / (tp + fn)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def threshold_curve(labels, scores) -> pd.DataFrame:
    """All distinct operating points on the threshold-selection partition only."""
    y = np.asarray(labels, dtype=int)
    values = np.asarray(scores, dtype=float)
    # Sorting allows exact tied-score handling without an O(n^2) sweep.
    order = np.argsort(values, kind="stable")
    values, y = values[order], y[order]
    thresholds = np.unique(np.r_[0., values, .5, 1.])
    positions = np.searchsorted(values, thresholds, side="right")
    pos_prefix = np.r_[0, np.cumsum(y == 1)]
    neg_prefix = np.r_[0, np.cumsum(y == 0)]
    n_spam, n_ham = int((y == 1).sum()), int((y == 0).sum())
    if not n_spam or not n_ham:
        raise ValueError("Threshold selection requires both ham and spam.")
    tp = n_spam - pos_prefix[positions]
    fp = n_ham - neg_prefix[positions]
    precision = np.divide(tp, tp + fp, out=np.zeros(len(tp), float), where=(tp + fp) != 0)
    return pd.DataFrame({
        "threshold": thresholds, "spam_recall": tp / n_spam,
        "spam_precision": precision, "ham_false_positive_rate": fp / n_ham,
        "fp": fp, "tp": tp, "fn": n_spam - tp, "tn": n_ham - fp,
    })


def select_threshold(labels, scores, target_fpr: float) -> tuple[float, pd.DataFrame, dict]:
    if not 0 <= target_fpr <= 1:
        raise ValueError("target_fpr must be in [0, 1].")
    curve = threshold_curve(labels, scores)
    n_ham = int((np.asarray(labels) == 0).sum())
    max_fp = int(np.floor(target_fpr * n_ham + 1e-12))
    eligible = curve.loc[curve["fp"] <= max_fp]
    # First maximize spam recall, then prefer fewer false positives and a higher threshold.
    best = eligible.sort_values(["tp", "fp", "threshold"],
                                ascending=[False, True, False]).iloc[0]
    threshold = float(best["threshold"])
    details = {
        "selected_on": "calibration", "target_empirical_ham_fpr": target_fpr,
        "calibration_ham_count": n_ham, "max_allowed_calibration_fp": max_fp,
        "selection_rule": "Maximize spam recall subject to empirical ham FPR constraint; ties prefer fewer FP then higher threshold.",
        "score_semantics": "Uncalibrated model score; spam iff score > threshold.",
        "limitation": "The FPR constraint is empirical on calibration data, not a guarantee on test or future messages.",
        "calibration_controlled_metrics": measure(labels, scores, threshold),
        "calibration_default_metrics": measure(labels, scores, .5),
    }
    return threshold, curve, details
