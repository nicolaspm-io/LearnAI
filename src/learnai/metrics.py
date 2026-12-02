"""Evaluation metrics for prerequisite prediction (F1, PR-AUC, Direction Accuracy, Strata)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix


def compute_classification_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    y_score: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute Precision, Recall, F1 (positive class), confusion matrix, and PR-AUC."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)

    tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = (
        float(2 * precision * recall / (precision + recall))
        if (precision + recall) > 0
        else 0.0
    )
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    pr_auc: float | None = None
    if y_score is not None and len(np.unique(yt)) > 1:
        pr_auc = float(average_precision_score(yt, np.asarray(y_score, dtype=float)))

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "pr_auc": pr_auc,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def compute_fpr_by_kind(
    rows: list[dict[str, Any]],
    y_pred: list[int] | np.ndarray,
) -> dict[str, float]:
    """Compute false-positive rate stratified by negative kind (reversed, wiki_linked, random)."""
    yp = np.asarray(y_pred, dtype=int)
    buckets: dict[str, list[int]] = {}
    for r, pred in zip(rows, yp):
        if int(r["label"]) == 0:
            kind = str(r.get("kind", "random"))
            buckets.setdefault(kind, []).append(int(pred))
    return {
        f"fpr_{kind}": (float(np.mean(vals)) if vals else float("nan"))
        for kind, vals in sorted(buckets.items())
    }


def compute_hub_stratified_metrics(
    rows: list[dict[str, Any]],
    y_pred: list[int] | np.ndarray,
    hub_concept_ids: set[int],
    y_score: list[float] | np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    """Split evaluation into pairs where src_id is a top-hub root vs non-hub source."""
    yp = np.asarray(y_pred, dtype=int)
    ys = np.asarray(y_score, dtype=float) if y_score is not None else None

    hub_mask = np.array([int(r["src_id"]) in hub_concept_ids for r in rows], dtype=bool)
    yt = np.array([int(r["label"]) for r in rows], dtype=int)

    out: dict[str, dict[str, Any]] = {}
    for name, mask in (("hub_source", hub_mask), ("non_hub_source", ~hub_mask)):
        if int(np.sum(mask)) == 0:
            out[name] = {"count": 0, "pos": 0, "f1": float("nan"), "pr_auc": None}
            continue
        sub_scores = ys[mask] if ys is not None else None
        m = compute_classification_metrics(yt[mask], yp[mask], sub_scores)
        m["count"] = int(np.sum(mask))
        m["pos"] = int(np.sum(yt[mask] == 1))
        out[name] = m
    return out


def compute_direction_accuracy(
    rows: list[dict[str, Any]],
    scores_by_pair: dict[tuple[int, int], float],
) -> float:
    """Compute fraction of clean positive pairs (A, B) where score(A->B) > score(B->A).

    Ties count as 0.5. Pairs marked `is_bidirectional_noise` are excluded.
    Returns NaN if no eligible positive pairs exist.
    """
    correct = 0.0
    total = 0
    for r in rows:
        if r.get("label") != 1 or r.get("is_bidirectional_noise", False):
            continue
        a, b = int(r["src_id"]), int(r["dst_id"])
        if (a, b) not in scores_by_pair or (b, a) not in scores_by_pair:
            continue
        s_ab = float(scores_by_pair[(a, b)])
        s_ba = float(scores_by_pair[(b, a)])
        total += 1
        if s_ab > s_ba:
            correct += 1.0
        elif s_ab == s_ba:
            correct += 0.5
    return float(correct / total) if total > 0 else float("nan")


def tune_threshold_f1(
    y_true: list[int] | np.ndarray,
    y_score: list[float] | np.ndarray,
    grid_size: int = 200,
) -> tuple[float, float]:
    """Find the threshold on dev scores maximizing positive-class F1."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    low, high = float(np.min(ys)), float(np.max(ys))
    if low == high:
        return low, compute_classification_metrics(yt, (ys >= low).astype(int))["f1"]

    best_tau = low
    best_f1 = -1.0
    for tau in np.linspace(low, high, grid_size):
        preds = (ys >= tau).astype(int)
        f1 = compute_classification_metrics(yt, preds)["f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)
    return best_tau, best_f1
