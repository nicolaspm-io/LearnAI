"""Clustered bootstrap CIs, paired F1/McNemar tests, and reweighted Bayes prevalence adjustment."""

from __future__ import annotations

from typing import Any

import numpy as np
from statsmodels.stats.contingency_tables import mcnemar

from learnai.metrics import compute_classification_metrics, compute_direction_accuracy


def _build_clusters(rows: list[dict[str, Any]], cluster_by: str) -> list[list[int]]:
    """Group row indices into clusters for non-independent bootstrap resampling."""
    if cluster_by == "none":
        return [[i] for i in range(len(rows))]
    groups: dict[Any, list[int]] = {}
    for i, r in enumerate(rows):
        if cluster_by == "unordered_pair":
            key: Any = tuple(sorted((int(r["src_id"]), int(r["dst_id"]))))
        elif cluster_by == "src_id":
            key = int(r["src_id"])
        else:
            raise ValueError(f"Unsupported cluster_by={cluster_by!r}")
        groups.setdefault(key, []).append(i)
    return list(groups.values())


def bootstrap_ci(
    rows: list[dict[str, Any]],
    preds: list[int] | np.ndarray,
    scores: list[float] | np.ndarray,
    n_resamples: int = 1000,
    seed: int = 439,
    cluster_by: str = "unordered_pair",
) -> dict[str, tuple[float, float]]:
    """Compute 95% clustered bootstrap CIs for F1 and Direction Accuracy.

    Resamples clusters (default: unordered concept pairs {A, B}) so a positive (A, B)
    and its reversed negative (B, A) are never split across resamples. The default
    does NOT group repeated hub sources; pass cluster_by="src_id" for that.
    """
    rng = np.random.default_rng(seed)
    y_true = np.array([int(r["label"]) for r in rows], dtype=int)
    y_pred = np.asarray(preds, dtype=int)
    scores_map = {
        (int(r["src_id"]), int(r["dst_id"])): float(s) for r, s in zip(rows, scores)
    }

    clusters = _build_clusters(rows, cluster_by=cluster_by)
    n_clusters = len(clusters)

    f1_samples: list[float] = []
    dir_samples: list[float] = []

    for _ in range(n_resamples):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        idx = [i for c_idx in chosen for i in clusters[int(c_idx)]]
        yt_b = y_true[idx]
        yp_b = y_pred[idx]
        f1_samples.append(compute_classification_metrics(yt_b, yp_b)["f1"])
        rows_b = [rows[i] for i in idx]
        d_acc = compute_direction_accuracy(rows_b, scores_map)
        if not np.isnan(d_acc):
            dir_samples.append(d_acc)

    dir_ci = (
        (float(np.percentile(dir_samples, 2.5)), float(np.percentile(dir_samples, 97.5)))
        if dir_samples
        else (float("nan"), float("nan"))
    )
    return {
        "f1_ci": (
            float(np.percentile(f1_samples, 2.5)),
            float(np.percentile(f1_samples, 97.5)),
        ),
        "dir_ci": dir_ci,
    }


def paired_bootstrap_f1_diff(
    rows: list[dict[str, Any]],
    pred_a: list[int] | np.ndarray,
    pred_b: list[int] | np.ndarray,
    n_resamples: int = 2000,
    seed: int = 439,
    cluster_by: str = "unordered_pair",
) -> dict[str, Any]:
    """Paired clustered bootstrap test for F1(A) - F1(B) with 95% CI and two-sided p-value."""
    rng = np.random.default_rng(seed)
    yt = np.array([int(r["label"]) for r in rows], dtype=int)
    pa = np.asarray(pred_a, dtype=int)
    pb = np.asarray(pred_b, dtype=int)

    obs_diff = (
        compute_classification_metrics(yt, pa)["f1"]
        - compute_classification_metrics(yt, pb)["f1"]
    )
    clusters = _build_clusters(rows, cluster_by=cluster_by)
    n_clusters = len(clusters)

    diffs = np.empty(n_resamples, dtype=float)
    for b_idx in range(n_resamples):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        idx = [i for c_idx in chosen for i in clusters[int(c_idx)]]
        f1_a = compute_classification_metrics(yt[idx], pa[idx])["f1"]
        f1_b = compute_classification_metrics(yt[idx], pb[idx])["f1"]
        diffs[b_idx] = f1_a - f1_b

    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "obs_f1_diff": float(obs_diff),
        "ci_95": (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))),
        "p_value": p_two_sided,
        "cluster_by": cluster_by,
    }


def paired_mcnemar(
    y_true: list[int] | np.ndarray,
    pred_a: list[int] | np.ndarray,
    pred_b: list[int] | np.ndarray,
) -> dict[str, Any]:
    """Run paired McNemar's test comparing accuracy of method A vs method B."""
    yt = np.asarray(y_true, dtype=int)
    pa = np.asarray(pred_a, dtype=int)
    pb = np.asarray(pred_b, dtype=int)

    correct_a = pa == yt
    correct_b = pb == yt

    n11 = int(np.sum(correct_a & correct_b))
    n10 = int(np.sum(correct_a & ~correct_b))  # A right, B wrong
    n01 = int(np.sum(~correct_a & correct_b))  # A wrong, B right
    n00 = int(np.sum(~correct_a & ~correct_b))

    table = [[n11, n10], [n01, n00]]
    use_exact = (n10 + n01) < 25
    res = mcnemar(table, exact=use_exact, correction=not use_exact)

    return {
        "n11_both_right": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00_both_wrong": n00,
        "exact": use_exact,
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
    }


def bayes_natural_prevalence_precision(
    recall: float,
    fpr: float,
    natural_prevalence: float = 0.0215,
) -> float:
    """Adjust balanced-test precision to real-world natural prevalence via Bayes' rule."""
    num = recall * natural_prevalence
    den = num + fpr * (1.0 - natural_prevalence)
    return float(num / den) if den > 0 else 0.0


def bayes_reweighted_precision(
    recall: float,
    fpr_by_kind: dict[str, float],
    natural_neg_weights: dict[str, float],
    natural_prevalence: float = 0.0219,
) -> tuple[float, float]:
    """Reweight per-stratum FPRs by natural negative proportions before applying Bayes' rule.

    Prevents overstating FPR when reversed or wiki-linked negatives are oversampled in test.
    Returns (natural_fpr, implied_precision).
    """
    weighted_sum = 0.0
    weight_total = 0.0
    for kind, w in natural_neg_weights.items():
        key = f"fpr_{kind}" if not kind.startswith("fpr_") else kind
        val = fpr_by_kind.get(key, fpr_by_kind.get(kind))
        if val is not None and not np.isnan(val):
            weighted_sum += float(w) * float(val)
            weight_total += float(w)
    natural_fpr = weighted_sum / weight_total if weight_total > 0 else 0.0
    implied_prec = bayes_natural_prevalence_precision(
        recall=recall, fpr=natural_fpr, natural_prevalence=natural_prevalence
    )
    return float(natural_fpr), float(implied_prec)
