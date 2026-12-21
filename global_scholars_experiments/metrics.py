"""Consistent four-class, binary, calibration, and cluster uncertainty metrics."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, roc_auc_score)

from . import CLASSES


def validate_probabilities(prob, n=None):
    p = np.asarray(prob, dtype=float)
    if p.ndim != 2 or p.shape[1] != 4 or (n is not None and len(p) != n):
        raise ValueError("Expected one four-class probability row per sample")
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-3):
        raise ValueError("Invalid class probabilities")
    return p


def summary(y, prob, groups=None, bootstrap=200, seed=42):
    y = np.asarray(y, dtype=int)
    p = validate_probabilities(prob, len(y))
    pred = p.argmax(1)
    binary = (y != 0).astype(int)
    score = 1 - p[:, 0]
    bpred = (score >= .5).astype(int)
    report = classification_report(y, pred, labels=list(range(4)), target_names=list(CLASSES),
                                   zero_division=0, output_dict=True)
    bins = np.minimum((p.max(1) * 10).astype(int), 9)
    ece = sum(np.mean(bins == b) * abs(np.mean(pred[bins == b] == y[bins == b]) -
              np.mean(p.max(1)[bins == b])) for b in range(10) if np.any(bins == b))
    result = {"n": len(y), "four_class_accuracy": accuracy_score(y, pred),
              "four_class_macro_f1": f1_score(y, pred, labels=list(range(4)), average="macro", zero_division=0),
              "binary_accuracy": accuracy_score(binary, bpred),
              "binary_f1": f1_score(binary, bpred, zero_division=0),
              "binary_auroc": roc_auc_score(binary, score) if len(set(binary)) == 2 else None,
              "per_class": {name: report[name] for name in CLASSES},
              "confusion_matrix": confusion_matrix(y, pred, labels=list(range(4))).tolist(),
              "brier_multiclass": float(np.mean(np.sum((p - np.eye(4)[y]) ** 2, axis=1))),
              "ece_10_bins": float(ece)}
    if groups is not None and bootstrap:
        groups = np.asarray(groups).astype(str)
        unique, inverse = np.unique(groups, return_inverse=True)
        members = [np.flatnonzero(inverse == i) for i in range(len(unique))]
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(bootstrap):
            indices = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
            b = binary[indices]
            draws.append((accuracy_score(y[indices], pred[indices]),
                          f1_score(y[indices], pred[indices], labels=list(range(4)), average="macro", zero_division=0),
                          accuracy_score(b, bpred[indices]), f1_score(b, bpred[indices], zero_division=0),
                          roc_auc_score(b, score[indices]) if len(set(b)) == 2 else np.nan))
        array = np.array(draws)
        result["cluster_bootstrap_95_ci"] = {
            name: np.nanquantile(array[:, i], [.025, .975]).tolist()
            for i, name in enumerate(("four_class_accuracy", "four_class_macro_f1",
                                      "binary_accuracy", "binary_f1", "binary_auroc"))} | {
            "cluster_count": len(unique), "replicates": bootstrap}
    return result


def by_generator(frame, prob):
    result = {}
    for model, indices in frame.groupby("model_id").indices.items():
        part = frame.iloc[indices]
        result[str(model)] = summary(part.label, prob[indices], bootstrap=0)
    return result


def control_rates(frame, prob):
    p = validate_probabilities(prob, len(frame))
    if "prompt_language" in frame:
        groups = frame.groupby("prompt_language").indices
    else:
        groups = {"AuthenticAmerican": np.arange(len(frame))}
    result = {}
    for name, ix in groups.items():
        part = frame.iloc[ix]
        flagged = (1 - p[ix, 0] >= .5).astype(float)
        cluster = part["account_id"] if "account_id" in part else part["task_family_id"] if "task_family_id" in part else pd.Series(np.arange(len(part)))
        cluster = np.asarray(cluster).astype(str)
        members = [np.flatnonzero(cluster == key) for key in np.unique(cluster)]
        rng = np.random.default_rng(42)
        draws = [np.mean(np.concatenate([flagged[members[j]] for j in rng.integers(len(members), size=len(members))]))
                 for _ in range(200)]
        result[str(name)] = {"n": len(ix), "non_original_flag_rate": float(flagged.mean()),
                             "mean_non_original_probability": float((1 - p[ix, 0]).mean()),
                             "cluster_bootstrap_95_ci": np.quantile(draws, [.025, .975]).tolist(),
                             "cluster_count": len(members)}
    return result
