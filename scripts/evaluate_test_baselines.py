"""Evaluate all 6 non-LLM baselines on locked test splits and merge summary.csv.

Strict protocol:
- NO hyperparameter or threshold tuning occurs on any test split.
- Thresholds, C, weight_decay, and PPR alpha are loaded directly from dev_b0_b1.json
  and dev_b2_and_v3_retrieval.json.
- Writes per-pair baseline predictions to results/predictions/<method>_<split>.jsonl,
  metrics to results/test_baselines.json, and (when eval_test.json is present) merges
  all 9 methods across dev & test splits into results/summary.csv and
  results/significance_tests.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from learnai.baselines import (  # noqa: E402
    DegreePriorBaseline,
    LowRankBilinearHead,
    cosine_scores_for_rows,
    onehot_id_feature_matrix,
    pair_feature_matrix,
)
from learnai.config import (  # noqa: E402
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RESULTS_DIR,
    SPLITS_DIR,
    ExperimentConfig,
)
from learnai.data import load_topics  # noqa: E402
from learnai.embeddings import load_or_build_embeddings  # noqa: E402
from learnai.kg import ConceptHyperlinkGraph, load_wiki_docs  # noqa: E402
from learnai.metrics import (  # noqa: E402
    compute_classification_metrics,
    compute_direction_accuracy,
    compute_fpr_by_kind,
    compute_hub_stratified_metrics,
)
from learnai.stats import (  # noqa: E402
    bayes_reweighted_precision,
    bootstrap_ci,
    paired_bootstrap_f1_diff,
    paired_mcnemar,
)

METHOD_ORDER = (
    "DegreePrior",
    "OneHotID",
    "B0",
    "B1",
    "B1_Bilinear",
    "B2_norm",
    "V1",
    "V2",
    "V3",
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")


def _fmt(val: float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "  N/A"
    return f"{val:.3f}"


def _fit_frozen_b1_bilinear(
    train_rows: list[dict[str, Any]],
    vec_map: dict[int, np.ndarray],
    weight_decay: float,
    rank: int = 16,
    epochs: int = 60,
    lr: float = 2e-2,
) -> LowRankBilinearHead:
    """Fit LowRankBilinearHead on train with exact frozen dev weight_decay and seed=439."""
    in_dim = int(next(iter(vec_map.values())).shape[0])
    ea_tr = torch.tensor(
        np.vstack([vec_map[int(r["src_id"])] for r in train_rows]),
        dtype=torch.float32,
    )
    eb_tr = torch.tensor(
        np.vstack([vec_map[int(r["dst_id"])] for r in train_rows]),
        dtype=torch.float32,
    )
    y_tr = torch.tensor([float(r["label"]) for r in train_rows], dtype=torch.float32)
    n_pos = max(1.0, float(y_tr.sum().item()))
    n_neg = max(1.0, float(len(y_tr) - n_pos))
    pos_weight = torch.tensor([np.sqrt(n_neg / n_pos)], dtype=torch.float32)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = LowRankBilinearHead(in_dim=in_dim, rank=rank, seed=439)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(epochs):
        opt.zero_grad()
        logits = model.forward_logits(ea_tr, eb_tr)
        loss = criterion(logits, y_tr)
        loss.backward()
        opt.step()
    return model


def _score_and_save_baseline(
    method_name: str,
    split_name: str,
    rows: list[dict[str, Any]],
    scores: np.ndarray,
    threshold: float,
    hub_ids: set[int],
    nat_neg_weights: dict[str, float],
    nat_prev: float,
) -> dict[str, Any]:
    y_true = np.array([int(r["label"]) for r in rows], dtype=int)
    preds = (scores >= threshold).astype(int)
    base = compute_classification_metrics(y_true, preds, scores)
    scores_map = {(int(r["src_id"]), int(r["dst_id"])): float(s) for r, s in zip(rows, scores)}
    fpr_by_kind = compute_fpr_by_kind(rows, preds)
    nat_fpr, nat_prec = bayes_reweighted_precision(
        recall=base["recall"],
        fpr_by_kind=fpr_by_kind,
        natural_neg_weights=nat_neg_weights,
        natural_prevalence=nat_prev,
    )
    cis = bootstrap_ci(rows, preds, scores, n_resamples=1000, cluster_by="unordered_pair")

    pred_rows = [
        {
            "pair_id": r["pair_id"],
            "src_id": int(r["src_id"]),
            "dst_id": int(r["dst_id"]),
            "src_name": r["src_name"],
            "dst_name": r["dst_name"],
            "label": int(r["label"]),
            "kind": r["kind"],
            "pred": int(preds[i]),
            "score": float(scores[i]),
        }
        for i, r in enumerate(rows)
    ]
    _write_jsonl(RESULTS_DIR / "predictions" / f"{method_name}_{split_name}.jsonl", pred_rows)

    m = dict(base)
    m["method"] = method_name
    m["split"] = split_name
    m["threshold"] = float(threshold)
    m["direction_acc"] = compute_direction_accuracy(rows, scores_map)
    m["fpr_by_kind"] = fpr_by_kind
    m["natural_fpr_reweighted"] = nat_fpr
    m["natural_precision_reweighted"] = nat_prec
    m["hub_stratified"] = compute_hub_stratified_metrics(rows, preds, hub_ids, scores)
    m["f1_ci_95"] = list(cis["f1_ci"])
    m["dir_ci_95"] = list(cis["dir_ci"])
    m["cost_gbp"] = 0.0
    return m


def run_test_baselines(cfg: ExperimentConfig) -> dict[str, Any]:
    """Fit baselines on train using frozen dev params and evaluate on all 3 test splits."""
    topics = load_topics(RAW_DATA_DIR / "lecturebank" / "208topics.csv")
    concepts = {tid: d["topic_name"] for tid, d in topics.items()}
    wiki_docs = load_wiki_docs([RAW_DATA_DIR / "wiki", RAW_DATA_DIR / "wiki_neuro"])
    for tid, doc in wiki_docs.items():
        if tid not in concepts:
            concepts[tid] = str(doc["topic_name"])

    manifest = json.loads((SPLITS_DIR / "manifest.json").read_text(encoding="utf-8"))
    hub_ids = set(int(x) for x in manifest.get("top10_train_hub_ids", []))
    nat_neg_weights = manifest.get("natural_negative_weights", {})
    nat_prev = float(manifest.get("natural_prevalence", 0.0219))

    dev_b01 = json.loads((RESULTS_DIR / "dev_b0_b1.json").read_text(encoding="utf-8"))["dev"]
    dev_b2 = json.loads(
        (RESULTS_DIR / "dev_b2_and_v3_retrieval.json").read_text(encoding="utf-8")
    )["dev_b2"]

    train_rows = _load_jsonl(SPLITS_DIR / "train.jsonl")
    chunks = _load_jsonl(PROCESSED_DATA_DIR / "chunks.jsonl")
    defs_path = PROCESSED_DATA_DIR / "concept_defs.json"
    concept_defs = (
        {int(k): v for k, v in json.loads(defs_path.read_text(encoding="utf-8")).items()}
        if defs_path.exists()
        else None
    )
    emb = load_or_build_embeddings(
        concepts=concepts,
        chunks=chunks,
        processed_dir=PROCESSED_DATA_DIR,
        model_name=cfg.embedding_model,
        concept_defs=concept_defs,
    )
    vec_map = emb["concept_id_to_def_vec"]

    # 1. Fit models on train using exact frozen dev hyperparameters
    deg_model = DegreePriorBaseline().fit(train_rows)
    deg_tau = float(dev_b01["DegreePrior"]["threshold"])

    seen_ids = sorted(
        {int(r["src_id"]) for r in train_rows} | {int(r["dst_id"]) for r in train_rows}
    )
    oh_id_to_idx = {cid: idx for idx, cid in enumerate(seen_ids)}
    oh_c = float(dev_b01["OneHotID"]["best_c"])
    oh_tau = float(dev_b01["OneHotID"]["threshold"])
    y_train = np.array([int(r["label"]) for r in train_rows], dtype=int)
    oh_model = LogisticRegression(
        C=oh_c, class_weight="balanced", max_iter=1000, random_state=439
    ).fit(onehot_id_feature_matrix(train_rows, oh_id_to_idx), y_train)

    b0_tau = float(dev_b01["B0"]["threshold"])

    b1_c = float(dev_b01["B1"]["best_c"])
    b1_tau = float(dev_b01["B1"]["threshold"])
    b1_model = LogisticRegression(
        C=b1_c, class_weight="balanced", max_iter=1000, random_state=439
    ).fit(pair_feature_matrix(train_rows, vec_map), y_train)

    bi_wd = float(dev_b01["B1_Bilinear"]["best_weight_decay"])
    bi_tau = float(dev_b01["B1_Bilinear"]["threshold"])
    bi_model = _fit_frozen_b1_bilinear(train_rows, vec_map, weight_decay=bi_wd)

    b2_alpha = float(dev_b2["B2_norm"]["best_alpha"])
    b2_tau = float(dev_b2["B2_norm"]["threshold"])
    link_graph = ConceptHyperlinkGraph.from_wiki_docs(concepts, wiki_docs)

    test_splits = [
        ("test_seen", _load_jsonl(SPLITS_DIR / "test_seen.jsonl")),
        ("test_unseen_concepts", _load_jsonl(SPLITS_DIR / "test_unseen_concepts.jsonl")),
        ("test_probe_unseen", _load_jsonl(SPLITS_DIR / "test_probe_unseen.jsonl")),
    ]

    all_out: dict[str, dict[str, Any]] = {}
    for split_name, rows in test_splits:
        print(f"\n=== Non-LLM Baselines on {split_name} (n={len(rows)}) ===")
        split_res: dict[str, Any] = {}

        method_scores = [
            ("DegreePrior", deg_model.score_rows(rows), deg_tau),
            (
                "OneHotID",
                oh_model.predict_proba(onehot_id_feature_matrix(rows, oh_id_to_idx))[:, 1],
                oh_tau,
            ),
            ("B0", cosine_scores_for_rows(rows, vec_map), b0_tau),
            ("B1", b1_model.predict_proba(pair_feature_matrix(rows, vec_map))[:, 1], b1_tau),
            ("B1_Bilinear", bi_model.predict_proba(rows, vec_map), bi_tau),
            (
                "B2_norm",
                link_graph.score_rows(rows, alpha=b2_alpha, normalize_global_pr=True),
                b2_tau,
            ),
        ]

        for m_name, sc, tau in method_scores:
            m = _score_and_save_baseline(
                m_name,
                split_name,
                rows,
                np.asarray(sc, dtype=float),
                tau,
                hub_ids,
                nat_neg_weights,
                nat_prev,
            )
            split_res[m_name] = m
            hub_f1 = m["hub_stratified"]["hub_source"]["f1"]
            nonhub_f1 = m["hub_stratified"]["non_hub_source"]["f1"]
            print(
                f"  {m_name:<12} | F1={m['f1']:.3f} "
                f"[{m['f1_ci_95'][0]:.3f},{m['f1_ci_95'][1]:.3f}] "
                f"| PR-AUC={_fmt(m['pr_auc'])} | Dir={_fmt(m['direction_acc'])} "
                f"| HubF1={_fmt(hub_f1)} NonHubF1={_fmt(nonhub_f1)} "
                f"| NatPrec={m['natural_precision_reweighted']:.3f}"
            )
        all_out[split_name] = split_res

    out_path = RESULTS_DIR / "test_baselines.json"
    out_path.write_text(json.dumps(all_out, indent=2) + "\n", encoding="utf-8")
    print(f"\n[OK] Saved {out_path.relative_to(PROJECT_ROOT)}")
    return all_out


def merge_summary_and_significance() -> None:
    """Merge dev + test metrics across all 9 methods into summary.csv and significance JSON."""
    eval_test_path = RESULTS_DIR / "eval_test.json"
    test_base_path = RESULTS_DIR / "test_baselines.json"
    if not eval_test_path.exists() or not test_base_path.exists():
        print("[INFO] Skipping final summary.csv merge until eval_test.json is ready.")
        return

    dev_b01 = json.loads((RESULTS_DIR / "dev_b0_b1.json").read_text(encoding="utf-8"))["dev"]
    dev_b2 = json.loads(
        (RESULTS_DIR / "dev_b2_and_v3_retrieval.json").read_text(encoding="utf-8")
    )["dev_b2"]
    eval_dev = json.loads((RESULTS_DIR / "eval_dev.json").read_text(encoding="utf-8"))["summary"]
    test_base = json.loads(test_base_path.read_text(encoding="utf-8"))
    eval_test = json.loads(eval_test_path.read_text(encoding="utf-8"))["summary"]

    by_split_method: dict[tuple[str, str], dict[str, Any]] = {}
    for m_name, m in dev_b01.items():
        by_split_method[("dev", m_name)] = m
    by_split_method[("dev", "B2_norm")] = dev_b2["B2_norm"]
    for m in eval_dev:
        by_split_method[("dev", str(m["method"]))] = m
    for split_name, methods_dict in test_base.items():
        for m_name, m in methods_dict.items():
            by_split_method[(split_name, m_name)] = m
    for m in eval_test:
        by_split_method[(str(m["split"]), str(m["method"]))] = m

    fields = [
        "split",
        "method",
        "precision",
        "recall",
        "f1",
        "f1_ci_low",
        "f1_ci_high",
        "pr_auc",
        "direction_acc",
        "dir_ci_low",
        "dir_ci_high",
        "hub_f1",
        "non_hub_f1",
        "fpr_reversed",
        "fpr_wiki_linked",
        "fpr_random",
        "natural_precision_reweighted",
        "cost_gbp",
    ]

    csv_rows: list[dict[str, Any]] = []
    for split_name in ("dev", "test_seen", "test_unseen_concepts", "test_probe_unseen"):
        for method_name in METHOD_ORDER:
            m = by_split_method.get((split_name, method_name))
            if m is None:
                continue
            f1_ci = m.get("f1_ci_95", [float("nan"), float("nan")])
            dir_ci = m.get("dir_ci_95", [float("nan"), float("nan")])
            fprs = m.get("fpr_by_kind", {})
            hub_s = m.get("hub_stratified", {})
            csv_rows.append(
                {
                    "split": split_name,
                    "method": method_name,
                    "precision": round(float(m["precision"]), 4),
                    "recall": round(float(m["recall"]), 4),
                    "f1": round(float(m["f1"]), 4),
                    "f1_ci_low": round(float(f1_ci[0]), 4),
                    "f1_ci_high": round(float(f1_ci[1]), 4),
                    "pr_auc": (
                        round(float(m["pr_auc"]), 4) if m.get("pr_auc") is not None else ""
                    ),
                    "direction_acc": (
                        round(float(m["direction_acc"]), 4)
                        if m.get("direction_acc") is not None
                        and not math.isnan(float(m["direction_acc"]))
                        else ""
                    ),
                    "dir_ci_low": (
                        round(float(dir_ci[0]), 4) if not math.isnan(float(dir_ci[0])) else ""
                    ),
                    "dir_ci_high": (
                        round(float(dir_ci[1]), 4) if not math.isnan(float(dir_ci[1])) else ""
                    ),
                    "hub_f1": (
                        round(float(hub_s["hub_source"]["f1"]), 4)
                        if "hub_source" in hub_s
                        and not math.isnan(float(hub_s["hub_source"]["f1"]))
                        else ""
                    ),
                    "non_hub_f1": (
                        round(float(hub_s["non_hub_source"]["f1"]), 4)
                        if "non_hub_source" in hub_s
                        and not math.isnan(float(hub_s["non_hub_source"]["f1"]))
                        else ""
                    ),
                    "fpr_reversed": (
                        round(float(fprs["fpr_reversed"]), 4)
                        if "fpr_reversed" in fprs and not math.isnan(float(fprs["fpr_reversed"]))
                        else ""
                    ),
                    "fpr_wiki_linked": (
                        round(float(fprs["fpr_wiki_linked"]), 4)
                        if "fpr_wiki_linked" in fprs
                        and not math.isnan(float(fprs["fpr_wiki_linked"]))
                        else ""
                    ),
                    "fpr_random": (
                        round(float(fprs["fpr_random"]), 4)
                        if "fpr_random" in fprs and not math.isnan(float(fprs["fpr_random"]))
                        else ""
                    ),
                    "natural_precision_reweighted": round(
                        float(m.get("natural_precision_reweighted", 0.0)), 4
                    ),
                    "cost_gbp": round(float(m.get("cost_gbp", 0.0)), 4),
                }
            )

    summary_csv = RESULTS_DIR / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"[OK] Wrote {len(csv_rows)} rows -> {summary_csv.relative_to(PROJECT_ROOT)}")

    # Compute comprehensive paired tests on test_seen and test_unseen_concepts
    sig_out: dict[str, Any] = {}
    pairs_to_compare = [
        ("V3", "V2"),
        ("V2", "V1"),
        ("V3", "V1"),
        ("V2", "OneHotID"),
        ("V2", "B1"),
        ("V2", "B1_Bilinear"),
        ("V2", "B2_norm"),
        ("V3", "OneHotID"),
        ("V3", "B1_Bilinear"),
        ("B1_Bilinear", "B1"),
        ("B1_Bilinear", "OneHotID"),
    ]
    for split_name in ("test_seen", "test_unseen_concepts"):
        rows = _load_jsonl(SPLITS_DIR / f"{split_name}.jsonl")
        yt = [int(r["label"]) for r in rows]
        preds_cache: dict[str, list[int]] = {}
        for m_name in METHOD_ORDER:
            p_file = RESULTS_DIR / "predictions" / f"{m_name}_{split_name}.jsonl"
            if p_file.exists():
                p_rows = _load_jsonl(p_file)
                by_pid = {r["pair_id"]: int(r["pred"]) for r in p_rows}
                preds_cache[m_name] = [by_pid[r["pair_id"]] for r in rows]

        split_sig: dict[str, Any] = {}
        for ma, mb in pairs_to_compare:
            if ma in preds_cache and mb in preds_cache:
                split_sig[f"{ma}_vs_{mb}"] = {
                    "mcnemar": paired_mcnemar(yt, preds_cache[ma], preds_cache[mb]),
                    "f1_clustered_bootstrap": paired_bootstrap_f1_diff(
                        rows, preds_cache[ma], preds_cache[mb]
                    ),
                }
        sig_out[split_name] = split_sig

    sig_path = RESULTS_DIR / "significance_tests.json"
    sig_path.write_text(json.dumps(sig_out, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote paired significance tests -> {sig_path.relative_to(PROJECT_ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--merge-only", action="store_true")
    args = parser.parse_args()

    cfg = ExperimentConfig()
    if not args.merge_only:
        run_test_baselines(cfg)
    merge_summary_and_significance()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
