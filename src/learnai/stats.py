"""Statistical significance, bootstrap confidence intervals, and Bayes prevalence adjustment."""

from __future__ import annotations

from typing import Any

import numpy as np
from statsmodels.stats.contingency_tables import mcnemar

from learnai.metrics import compute_classification_metrics, compute_direction_accuracy


def bootstrap_ci(
    rows: list[dict[str, Any]],
    preds: list[int] | np.ndarray,
    scores: list[float] | np.ndarray,
    n_resamples: int = 1000,
    seed: int = 439,
) -> dict[str, tuple[float, float]]:
    """Compute 95% non-parametric bootstrap CIs for F1 and Direction Accuracy."""
    rng = np.random.default_rng(seed)
    n = len(rows)
    y_true = np.array([int(r["label"]) for r in rows], dtype=int)
    y_pred = np.asarray(preds, dtype=int)
    scores_map = {
        (int(r["src_id"]), int(r["dst_id"])): float(s) for r, s in zip(rows, scores)
    }

    f1_samples: list[float] = []
    dir_samples: list[float] = []

    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt_b = y_true[idx]
        yp_b = y_pred[idx]
        f1_samples.append(compute_classification_metrics(yt_b, yp_b)["f1"])
        rows_b = [rows[i] for i in idx]
        dir_samples.append(compute_direction_accuracy(rows_b, scores_map))

    return {
        "f1_ci": (
            float(np.percentile(f1_samples, 2.5)),
            float(np.percentile(f1_samples, 97.5)),
        ),
        "dir_ci": (
            float(np.percentile(dir_samples, 2.5)),
            float(np.percentile(dir_samples, 97.5)),
        ),
    }


def paired_mcnemar(
    y_true: list[int] | np.ndarray,
    pred_a: list[int] | np.ndarray,
    pred_b: list[int] | np.ndarray,
) -> dict[str, Any]:
    """Run paired McNemar's test comparing correctness of method A vs method B."""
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
