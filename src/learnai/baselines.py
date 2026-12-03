"""Non-LLM baselines: Degree Prior, One-Hot Concept ID, B0 (Cosine), and B1 (L2 LogReg)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from learnai.metrics import compute_classification_metrics, tune_threshold_f1


class DegreePriorBaseline:
    """Identity/frequency baseline using only train positive out-degree(A) + in-degree(B)."""

    def __init__(self) -> None:
        self.out_rate: dict[int, float] = {}
        self.in_rate: dict[int, float] = {}
        self.default_out: float = 0.0
        self.default_in: float = 0.0

    def fit(self, train_rows: list[dict[str, Any]]) -> "DegreePriorBaseline":
        out_pos: dict[int, int] = {}
        out_tot: dict[int, int] = {}
        in_pos: dict[int, int] = {}
        in_tot: dict[int, int] = {}

        for r in train_rows:
            a, b, y = int(r["src_id"]), int(r["dst_id"]), int(r["label"])
            out_tot[a] = out_tot.get(a, 0) + 1
            in_tot[b] = in_tot.get(b, 0) + 1
            if y == 1:
                out_pos[a] = out_pos.get(a, 0) + 1
                in_pos[b] = in_pos.get(b, 0) + 1

        self.out_rate = {k: out_pos.get(k, 0) / v for k, v in out_tot.items()}
        self.in_rate = {k: in_pos.get(k, 0) / v for k, v in in_tot.items()}
        self.default_out = float(np.mean(list(self.out_rate.values()))) if self.out_rate else 0.0
        self.default_in = float(np.mean(list(self.in_rate.values()))) if self.in_rate else 0.0
        return self

    def score_rows(self, rows: list[dict[str, Any]]) -> np.ndarray:
        scores = np.empty(len(rows), dtype=np.float32)
        for i, r in enumerate(rows):
            a, b = int(r["src_id"]), int(r["dst_id"])
            scores[i] = self.out_rate.get(a, self.default_out) + self.in_rate.get(
                b, self.default_in
            )
        return scores


def fit_and_tune_degree_prior(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
) -> tuple[DegreePriorBaseline, float, dict[str, Any]]:
    """Fit train degree prior and tune scalar threshold on dev F1."""
    model = DegreePriorBaseline().fit(train_rows)
    dev_scores = model.score_rows(dev_rows)
    y_dev = np.array([int(r["label"]) for r in dev_rows], dtype=int)
    tau, _ = tune_threshold_f1(y_dev, dev_scores)
    dev_preds = (dev_scores >= tau).astype(int)
    dev_metrics = compute_classification_metrics(y_dev, dev_preds, dev_scores)
    return model, tau, dev_metrics


def onehot_id_feature_matrix(
    rows: list[dict[str, Any]],
    concept_id_to_idx: dict[int, int],
) -> sparse.csr_matrix:
    """Build sparse one-hot [id(A), id(B)] matrix with zero semantic information."""
    n_concepts = len(concept_id_to_idx)
    row_idx: list[int] = []
    col_idx: list[int] = []
    for i, r in enumerate(rows):
        a, b = int(r["src_id"]), int(r["dst_id"])
        if a in concept_id_to_idx:
            row_idx.append(i)
            col_idx.append(concept_id_to_idx[a])
        if b in concept_id_to_idx:
            row_idx.append(i)
            col_idx.append(n_concepts + concept_id_to_idx[b])
    data = np.ones(len(row_idx), dtype=np.float32)
    return sparse.csr_matrix((data, (row_idx, col_idx)), shape=(len(rows), 2 * n_concepts))


def fit_and_tune_onehot_id(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    c_grid: tuple[float, ...] = (0.05, 0.1, 0.5, 1.0, 5.0, 10.0),
) -> tuple[LogisticRegression, dict[int, int], float, float, dict[str, Any]]:
    """Train L2 Logistic Regression on one-hot [id(A), id(B)] and tune (C, threshold) on dev."""
    seen_ids = sorted(
        {int(r["src_id"]) for r in train_rows} | {int(r["dst_id"]) for r in train_rows}
    )
    id_to_idx = {cid: idx for idx, cid in enumerate(seen_ids)}

    x_train = onehot_id_feature_matrix(train_rows, id_to_idx)
    y_train = np.array([int(r["label"]) for r in train_rows], dtype=int)
    x_dev = onehot_id_feature_matrix(dev_rows, id_to_idx)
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
    return best_model, id_to_idx, best_c, best_tau, dev_metrics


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


class LowRankBilinearHead:
    """Trained low-rank asymmetric bilinear projection (B1-Bilinear).

    Scores s(A -> B) = (U e_A)^T (V e_B) + u^T e_A + v^T e_B + b,
    where U, V in R^{r x d} embed A into a 'prerequisite role' space and
    B into a 'target role' space, enabling genuine asymmetric interaction
    that linear [e_A, e_B, e_A - e_B, e_A * e_B] lacks.
    """

    def __init__(
        self,
        in_dim: int,
        rank: int = 16,
        seed: int = 439,
    ) -> None:
        import torch

        torch.manual_seed(seed)
        self.in_dim = in_dim
        self.rank = rank
        self.u_proj = torch.nn.Linear(in_dim, rank, bias=False)
        self.v_proj = torch.nn.Linear(in_dim, rank, bias=False)
        self.lin_a = torch.nn.Linear(in_dim, 1, bias=False)
        self.lin_b = torch.nn.Linear(in_dim, 1, bias=False)
        self.bias = torch.nn.Parameter(torch.zeros(1))

    def parameters(self) -> list[Any]:
        return [
            *self.u_proj.parameters(),
            *self.v_proj.parameters(),
            *self.lin_a.parameters(),
            *self.lin_b.parameters(),
            self.bias,
        ]

    def forward_logits(self, ea: Any, eb: Any) -> Any:
        import torch

        za = self.u_proj(ea)
        zb = self.v_proj(eb)
        bilinear = torch.sum(za * zb, dim=-1, keepdim=True) / np.sqrt(float(self.rank))
        return (bilinear + self.lin_a(ea) + self.lin_b(eb) + self.bias).squeeze(-1)

    def predict_proba(
        self,
        rows: list[dict[str, Any]],
        concept_id_to_vec: dict[int, np.ndarray],
    ) -> np.ndarray:
        import torch

        ea = torch.tensor(
            np.vstack([concept_id_to_vec[int(r["src_id"])] for r in rows]),
            dtype=torch.float32,
        )
        eb = torch.tensor(
            np.vstack([concept_id_to_vec[int(r["dst_id"])] for r in rows]),
            dtype=torch.float32,
        )
        with torch.no_grad():
            probs = torch.sigmoid(self.forward_logits(ea, eb)).cpu().numpy()
        return np.asarray(probs, dtype=np.float32)


def fit_and_tune_b1_bilinear(
    train_rows: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    concept_id_to_vec: dict[int, np.ndarray],
    rank: int = 16,
    weight_decay_grid: tuple[float, ...] = (1e-3, 1e-2, 5e-2),
    epochs: int = 60,
    lr: float = 2e-2,
) -> tuple[LowRankBilinearHead, float, float, dict[str, Any]]:
    """Train B1-Bilinear on train pairs and tune (weight_decay, threshold) on dev F1."""
    import torch

    sample_vec = next(iter(concept_id_to_vec.values()))
    in_dim = int(sample_vec.shape[0])

    ea_tr = torch.tensor(
        np.vstack([concept_id_to_vec[int(r["src_id"])] for r in train_rows]),
        dtype=torch.float32,
    )
    eb_tr = torch.tensor(
        np.vstack([concept_id_to_vec[int(r["dst_id"])] for r in train_rows]),
        dtype=torch.float32,
    )
    y_tr = torch.tensor([float(r["label"]) for r in train_rows], dtype=torch.float32)
    n_pos = max(1.0, float(y_tr.sum().item()))
    n_neg = max(1.0, float(len(y_tr) - n_pos))
    # Moderate class weighting (sqrt ratio prevents over-predicting positives on imbalanced train)
    pos_weight = torch.tensor([np.sqrt(n_neg / n_pos)], dtype=torch.float32)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    y_dev = np.array([int(r["label"]) for r in dev_rows], dtype=int)
    best_model: LowRankBilinearHead | None = None
    best_wd = weight_decay_grid[0]
    best_tau = 0.5
    best_f1 = -1.0

    for wd in weight_decay_grid:
        model = LowRankBilinearHead(in_dim=in_dim, rank=rank, seed=439)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        for _ in range(epochs):
            opt.zero_grad()
            logits = model.forward_logits(ea_tr, eb_tr)
            loss = criterion(logits, y_tr)
            loss.backward()
            opt.step()

        dev_probs = model.predict_proba(dev_rows, concept_id_to_vec)
        tau, f1 = tune_threshold_f1(y_dev, dev_probs)
        if f1 > best_f1:
            best_f1 = f1
            best_wd = wd
            best_tau = tau
            best_model = model

    assert best_model is not None
    dev_probs = best_model.predict_proba(dev_rows, concept_id_to_vec)
    dev_preds = (dev_probs >= best_tau).astype(int)
    dev_metrics = compute_classification_metrics(y_dev, dev_preds, dev_probs)
    return best_model, best_wd, best_tau, dev_metrics
