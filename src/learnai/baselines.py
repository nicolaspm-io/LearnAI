"""Non-LLM baselines: B0 (Symmetric Cosine) and B1 (L2 Logistic Regression)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from learnai.metrics import compute_classification_metrics, tune_threshold_f1


def cosine_scores_for_rows(
    rows: list[dict[str, Any]],
    concept_id_to_vec: dict[int, np.ndarray],
) -> np.ndarray:
    """Compute symmetric cosine similarity cos(e_A, e_B) for each pair."""
    scores = np.empty(len(rows), dtype=np.float32)
    for i, r in enumerate(rows):
        va = concept_id_to_vec[int(r["src_id"])]
        vb = concept_id_to_vec[int(r["dst_id"])]
        scores[i] = float(np.dot(va, vb))
    return scores


def pair_feature_matrix(
    rows: list[dict[str, Any]],
    concept_id_to_vec: dict[int, np.ndarray],
) -> np.ndarray:
    """Build asymmetric 4*d feature matrix [e_A, e_B, e_A - e_B, e_A * e_B]."""
    sample_vec = next(iter(concept_id_to_vec.values()))
    d = sample_vec.shape[0]
    x = np.empty((len(rows), 4 * d), dtype=np.float32)
    for i, r in enumerate(rows):
        ea = concept_id_to_vec[int(r["src_id"])]
        eb = concept_id_to_vec[int(r["dst_id"])]
        x[i, 0:d] = ea
        x[i, d : 2 * d] = eb
        x[i, 2 * d : 3 * d] = ea - eb
        x[i, 3 * d : 4 * d] = ea * eb
    return x


def fit_and_tune_b1(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    concept_id_to_vec: dict[int, np.ndarray],
    c_grid: tuple[float, ...] = (0.01, 0.05, 0.1, 0.5, 1.0, 5.0),
) -> tuple[LogisticRegression, float, float, dict[str, Any]]:
    """Train L2 Logistic Regression on train and tune (C, threshold) on dev F1."""
    x_train = pair_feature_matrix(train_rows, concept_id_to_vec)
    y_train = np.array([int(r["label"]) for r in train_rows], dtype=int)

    x_dev = pair_feature_matrix(dev_rows, concept_id_to_vec)
    y_dev = np.array([int(r["label"]) for r in dev_rows], dtype=int)

    best_model: LogisticRegression | None = None
    best_c = 1.0
    best_tau = 0.5
    best_dev_f1 = -1.0

    for c_val in c_grid:
        clf = LogisticRegression(
            C=c_val,
            class_weight="balanced",
            max_iter=1000,
            random_state=439,
        )
        clf.fit(x_train, y_train)
        dev_probs = clf.predict_proba(x_dev)[:, 1]
        tau, f1 = tune_threshold_f1(y_dev, dev_probs)
        if f1 > best_dev_f1:
            best_dev_f1 = f1
            best_c = c_val
            best_tau = tau
            best_model = clf

    assert best_model is not None
    dev_probs = best_model.predict_proba(x_dev)[:, 1]
    dev_preds = (dev_probs >= best_tau).astype(int)
    dev_metrics = compute_classification_metrics(y_dev, dev_preds, dev_probs)
    return best_model, best_c, best_tau, dev_metrics
