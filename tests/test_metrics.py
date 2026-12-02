"""Hand-worked unit tests for metrics.py and stats.py."""

from __future__ import annotations

import numpy as np
import pytest

from learnai.metrics import compute_classification_metrics, compute_direction_accuracy
from learnai.stats import bayes_natural_prevalence_precision, paired_mcnemar


def test_classification_metrics_hand_worked() -> None:
    """Verify TP/FP/FN/TN, Precision, Recall, and F1 on a 4-example hand calculation."""
    y_true = [1, 1, 0, 0]
    y_pred = [1, 0, 1, 0]  # TP=1, FN=1, FP=1, TN=1 -> P=0.5, R=0.5, F1=0.5
    m = compute_classification_metrics(y_true, y_pred)
    assert m["tp"] == 1
    assert m["fp"] == 1
    assert m["fn"] == 1
    assert m["tn"] == 1
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["f1"] == pytest.approx(0.5)


def test_direction_accuracy_symmetry_and_ties() -> None:
    """Symmetric scores must yield 0.50; asymmetric right/wrong yields exact fraction."""
    rows = [
        {"src_id": 1, "dst_id": 2, "label": 1, "is_bidirectional_noise": False},
        {"src_id": 2, "dst_id": 1, "label": 0, "is_bidirectional_noise": False},
        {"src_id": 3, "dst_id": 4, "label": 1, "is_bidirectional_noise": False},
        {"src_id": 4, "dst_id": 3, "label": 0, "is_bidirectional_noise": False},
    ]
    sym_scores = {(1, 2): 0.8, (2, 1): 0.8, (3, 4): 0.4, (4, 3): 0.4}
    assert compute_direction_accuracy(rows, sym_scores) == pytest.approx(0.5)

    asym_scores = {(1, 2): 0.9, (2, 1): 0.2, (3, 4): 0.1, (4, 3): 0.7}
    assert compute_direction_accuracy(rows, asym_scores) == pytest.approx(0.5)

    perfect_scores = {(1, 2): 0.9, (2, 1): 0.2, (3, 4): 0.7, (4, 3): 0.1}
    assert compute_direction_accuracy(rows, perfect_scores) == pytest.approx(1.0)


def test_bayes_natural_prevalence_precision() -> None:
    """Verify Bayes' rule adjustment from recall, FPR, and natural prevalence."""
    # Suppose recall=0.80, fpr=0.10, pi=0.02 -> (0.8*0.02)/(0.8*0.02 + 0.1*0.98) = 0.016/0.114
    p = bayes_natural_prevalence_precision(recall=0.80, fpr=0.10, natural_prevalence=0.02)
    assert p == pytest.approx(0.016 / 0.114, rel=1e-6)


def test_mcnemar_identical_predictions() -> None:
    """Identical predictions should yield p_value = 1.0."""
    yt = np.array([1, 0, 1, 0, 1, 0])
    pa = np.array([1, 0, 0, 0, 1, 1])
    res = paired_mcnemar(yt, pa, pa)
    assert res["n10_a_only"] == 0
    assert res["n01_b_only"] == 0
    assert res["p_value"] == pytest.approx(1.0)
