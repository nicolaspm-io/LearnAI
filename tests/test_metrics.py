"""Hand-worked unit tests for metrics.py and stats.py."""

from __future__ import annotations

import math

import numpy as np
import pytest

from learnai.metrics import (
    compute_classification_metrics,
    compute_direction_accuracy,
    compute_fpr_by_kind,
    compute_hub_stratified_metrics,
    tune_threshold_f1,
)
from learnai.stats import (
    bayes_natural_prevalence_precision,
    bayes_reweighted_precision,
    bootstrap_ci,
    paired_bootstrap_f1_diff,
    paired_mcnemar,
)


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


def test_direction_accuracy_symmetry_ties_and_empty() -> None:
    """Symmetric scores yield 0.50; empty input yields NaN."""
    rows = [
        {"src_id": 1, "dst_id": 2, "label": 1, "is_bidirectional_noise": False},
        {"src_id": 2, "dst_id": 1, "label": 0, "is_bidirectional_noise": False},
        {"src_id": 3, "dst_id": 4, "label": 1, "is_bidirectional_noise": False},
        {"src_id": 4, "dst_id": 3, "label": 0, "is_bidirectional_noise": False},
    ]
    sym_scores = {(1, 2): 0.8, (2, 1): 0.8, (3, 4): 0.4, (4, 3): 0.4}
    assert compute_direction_accuracy(rows, sym_scores) == pytest.approx(0.5)

    perfect_scores = {(1, 2): 0.9, (2, 1): 0.2, (3, 4): 0.7, (4, 3): 0.1}
    assert compute_direction_accuracy(rows, perfect_scores) == pytest.approx(1.0)

    assert math.isnan(compute_direction_accuracy([], {}))


def test_tune_threshold_f1_and_strata() -> None:
    """Verify threshold tuning, FPR by kind, and hub stratification."""
    rows = [
        {"src_id": 1, "dst_id": 2, "label": 1, "kind": "pos"},
        {"src_id": 2, "dst_id": 1, "label": 0, "kind": "reversed"},
        {"src_id": 3, "dst_id": 4, "label": 0, "kind": "wiki_linked"},
        {"src_id": 5, "dst_id": 6, "label": 0, "kind": "random"},
    ]
    scores = np.array([0.9, 0.2, 0.7, 0.1])
    tau, f1 = tune_threshold_f1([1, 0, 0, 0], scores)
    assert f1 == pytest.approx(1.0)
    assert 0.7 < tau <= 0.9

    preds = np.array([1, 0, 1, 0])
    fprs = compute_fpr_by_kind(rows, preds)
    assert fprs["fpr_reversed"] == pytest.approx(0.0)
    assert fprs["fpr_wiki_linked"] == pytest.approx(1.0)
    assert fprs["fpr_random"] == pytest.approx(0.0)

    hub_m = compute_hub_stratified_metrics(rows, preds, hub_concept_ids={1})
    assert hub_m["hub_source"]["f1"] == pytest.approx(1.0)
    assert hub_m["non_hub_source"]["count"] == 3


def test_bayes_and_reweighted_precision() -> None:
    """Verify standard and negative-stratum reweighted Bayes precision."""
    p = bayes_natural_prevalence_precision(recall=0.80, fpr=0.10, natural_prevalence=0.02)
    assert p == pytest.approx(0.016 / 0.114, rel=1e-6)

    nat_fpr, nat_p = bayes_reweighted_precision(
        recall=0.70,
        fpr_by_kind={"fpr_reversed": 0.70, "fpr_wiki_linked": 0.20, "fpr_random": 0.10},
        natural_neg_weights={"reversed": 0.02, "wiki_linked": 0.08, "random": 0.90},
        natural_prevalence=0.02,
    )
    expected_fpr = 0.02 * 0.70 + 0.08 * 0.20 + 0.90 * 0.10
    assert nat_fpr == pytest.approx(expected_fpr, rel=1e-6)
    assert nat_p == pytest.approx(
        bayes_natural_prevalence_precision(0.70, expected_fpr, 0.02), rel=1e-6
    )


def test_clustered_bootstrap_and_mcnemar() -> None:
    """Verify clustered bootstrap CI and paired F1 bootstrap diff."""
    rows = [
        {"src_id": 1, "dst_id": 2, "label": 1, "is_bidirectional_noise": False},
        {"src_id": 2, "dst_id": 1, "label": 0, "is_bidirectional_noise": False},
        {"src_id": 3, "dst_id": 4, "label": 1, "is_bidirectional_noise": False},
        {"src_id": 4, "dst_id": 3, "label": 0, "is_bidirectional_noise": False},
        {"src_id": 5, "dst_id": 6, "label": 0, "is_bidirectional_noise": False},
        {"src_id": 7, "dst_id": 8, "label": 0, "is_bidirectional_noise": False},
    ]
    preds = np.array([1, 0, 1, 0, 0, 0])
    scores = np.array([0.9, 0.1, 0.8, 0.2, 0.1, 0.1])
    cis = bootstrap_ci(rows, preds, scores, n_resamples=200, cluster_by="unordered_pair")
    assert 0.0 <= cis["f1_ci"][0] <= cis["f1_ci"][1] <= 1.0

    diff = paired_bootstrap_f1_diff(rows, preds, preds, n_resamples=200)
    assert diff["obs_f1_diff"] == pytest.approx(0.0)
    assert diff["p_value"] == pytest.approx(1.0)

    yt = np.array([1, 0, 1, 0, 1, 0])
    pa = np.array([1, 0, 0, 0, 1, 1])
    res = paired_mcnemar(yt, pa, pa)
    assert res["n10_a_only"] == 0
    assert res["n01_b_only"] == 0
    assert res["p_value"] == pytest.approx(1.0)
