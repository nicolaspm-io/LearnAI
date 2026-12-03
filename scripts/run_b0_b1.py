"""Stage 2 runner: evaluate DegreePrior, OneHotID, B0 (Cosine), and B1 (L2 LogReg) on dev."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from learnai.baselines import (  # noqa: E402
    cosine_scores_for_rows,
    fit_and_tune_b1,
    fit_and_tune_b1_bilinear,
    fit_and_tune_degree_prior,
    fit_and_tune_onehot_id,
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
from learnai.embeddings import cache_path_for_model, load_or_build_embeddings  # noqa: E402
from learnai.metrics import (  # noqa: E402
    compute_classification_metrics,
    compute_direction_accuracy,
    compute_fpr_by_kind,
    compute_hub_stratified_metrics,
    tune_threshold_f1,
)
from learnai.stats import bayes_reweighted_precision, bootstrap_ci  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _fmt_opt(val: float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "  N/A"
    return f"{val:.3f}"


def load_all_concepts() -> dict[int, str]:
    """Return mapping of all 219 concept IDs (208 NLP + 11 Neuro) -> display name."""
    topics = load_topics(RAW_DATA_DIR / "lecturebank" / "208topics.csv")
    concepts = {tid: d["topic_name"] for tid, d in topics.items()}
    neuro_dir = RAW_DATA_DIR / "wiki_neuro"
    if neuro_dir.exists():
        for p in neuro_dir.glob("*.json"):
            if not p.stem.isdigit():
                continue
            doc = json.loads(p.read_text(encoding="utf-8"))
            concepts[int(doc["topic_id"])] = doc["topic_name"]
    return concepts


def _enrich_metrics(
    base_metrics: dict[str, Any],
    rows: list[dict[str, Any]],
    preds: np.ndarray,
    scores: np.ndarray,
    hub_ids: set[int],
    nat_neg_weights: dict[str, float],
    nat_prev: float,
) -> dict[str, Any]:
    scores_map = {(int(r["src_id"]), int(r["dst_id"])): float(s) for r, s in zip(rows, scores)}
    fpr_by_kind = compute_fpr_by_kind(rows, preds)
    nat_fpr, nat_prec = bayes_reweighted_precision(
        recall=base_metrics["recall"],
        fpr_by_kind=fpr_by_kind,
        natural_neg_weights=nat_neg_weights,
        natural_prevalence=nat_prev,
    )
    cis = bootstrap_ci(rows, preds, scores, n_resamples=1000, cluster_by="unordered_pair")
    out = dict(base_metrics)
    out["direction_acc"] = compute_direction_accuracy(rows, scores_map)
    out["fpr_by_kind"] = fpr_by_kind
    out["natural_fpr_reweighted"] = nat_fpr
    out["natural_precision_reweighted"] = nat_prec
    out["hub_stratified"] = compute_hub_stratified_metrics(rows, preds, hub_ids, scores)
    out["f1_ci_95"] = list(cis["f1_ci"])
    out["dir_ci_95"] = list(cis["dir_ci"])
    return out


def main() -> int:
    """Run structural baselines (DegreePrior, OneHotID) and optionally B0/B1 on dev."""
    cfg = ExperimentConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=cfg.embedding_model)
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Run only DegreePrior and OneHotID without loading/computing embeddings.",
    )
    parser.add_argument(
        "--require-cached-embeddings",
        action="store_true",
        help="Run B0/B1 only if the .npz embedding cache already exists on disk.",
    )
    args = parser.parse_args()

    concepts = load_all_concepts()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (PROCESSED_DATA_DIR / "concepts.json").write_text(
        json.dumps({str(k): v for k, v in sorted(concepts.items())}, indent=2) + "\n",
        encoding="utf-8",
    )

    manifest = json.loads((SPLITS_DIR / "manifest.json").read_text(encoding="utf-8"))
    hub_ids = set(int(x) for x in manifest.get("top10_train_hub_ids", []))
    nat_neg_weights = manifest.get("natural_negative_weights", {})
    nat_prev = float(manifest.get("natural_prevalence", 0.0219))

    train_rows = _load_jsonl(SPLITS_DIR / "train.jsonl")
    dev_rows = _load_jsonl(SPLITS_DIR / "dev.jsonl")
    y_dev = np.array([int(r["label"]) for r in dev_rows], dtype=int)

    results_dev: dict[str, Any] = {}

    # --- Structural Baseline 1: Degree Prior (no semantics) ---
    deg_model, deg_tau, deg_base = fit_and_tune_degree_prior(train_rows, dev_rows)
    deg_scores = deg_model.score_rows(dev_rows)
    deg_preds = (deg_scores >= deg_tau).astype(int)
    deg_m = _enrich_metrics(
        deg_base, dev_rows, deg_preds, deg_scores, hub_ids, nat_neg_weights, nat_prev
    )
    deg_m["threshold"] = deg_tau
    results_dev["DegreePrior"] = deg_m

    # --- Structural Baseline 2: One-Hot Concept ID LogReg (no semantics) ---
    oh_model, oh_map, oh_c, oh_tau, oh_base = fit_and_tune_onehot_id(train_rows, dev_rows)
    oh_scores = oh_model.predict_proba(onehot_id_feature_matrix(dev_rows, oh_map))[:, 1]
    oh_preds = (oh_scores >= oh_tau).astype(int)
    oh_m = _enrich_metrics(
        oh_base, dev_rows, oh_preds, oh_scores, hub_ids, nat_neg_weights, nat_prev
    )
    oh_m["best_c"] = oh_c
    oh_m["threshold"] = oh_tau
    results_dev["OneHotID"] = oh_m

    # --- Embedding Baselines: B0 (Cosine) & B1 (L2 LogReg) ---
    cache_exists = cache_path_for_model(PROCESSED_DATA_DIR, args.model).exists()
    run_emb = (not args.skip_embeddings) and (cache_exists or not args.require_cached_embeddings)
    if run_emb:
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
            model_name=args.model,
            concept_defs=concept_defs,
        )
        # Prefer definition-enriched vectors (Upgrade C) when available
        vec_map = emb["concept_id_to_def_vec"]

        dev_cos = cosine_scores_for_rows(dev_rows, vec_map)
        b0_tau, _ = tune_threshold_f1(y_dev, dev_cos)
        b0_preds = (dev_cos >= b0_tau).astype(int)
        b0_base = compute_classification_metrics(y_dev, b0_preds, dev_cos)
        b0_m = _enrich_metrics(
            b0_base, dev_rows, b0_preds, dev_cos, hub_ids, nat_neg_weights, nat_prev
        )
        b0_m["threshold"] = b0_tau
        results_dev["B0"] = b0_m

        b1_model, best_c, b1_tau, b1_base = fit_and_tune_b1(train_rows, dev_rows, vec_map)
        b1_scores = b1_model.predict_proba(pair_feature_matrix(dev_rows, vec_map))[:, 1]
        b1_preds = (b1_scores >= b1_tau).astype(int)
        b1_m = _enrich_metrics(
            b1_base, dev_rows, b1_preds, b1_scores, hub_ids, nat_neg_weights, nat_prev
        )
        b1_m["best_c"] = best_c
        b1_m["threshold"] = b1_tau
        results_dev["B1"] = b1_m

        # --- Upgrade A: Low-Rank Asymmetric Bilinear Projection ---
        bi_model, best_wd, bi_tau, bi_base = fit_and_tune_b1_bilinear(
            train_rows, dev_rows, vec_map
        )
        bi_scores = bi_model.predict_proba(dev_rows, vec_map)
        bi_preds = (bi_scores >= bi_tau).astype(int)
        bi_m = _enrich_metrics(
            bi_base, dev_rows, bi_preds, bi_scores, hub_ids, nat_neg_weights, nat_prev
        )
        bi_m["best_weight_decay"] = best_wd
        bi_m["threshold"] = bi_tau
        results_dev["B1_Bilinear"] = bi_m
    else:
        print(
            f"[INFO] Skipping B0/B1 embedding baselines (cache_exists={cache_exists}, "
            f"model={args.model}). Run scripts/colab_embed_bge_large.py or omit --skip-embeddings."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"embedding_model": args.model, "dev": results_dev}
    (RESULTS_DIR / "dev_b0_b1.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )

    print(f"\n=== Stage 2 Dev Results ({args.model}) ===")
    for name, m in results_dev.items():
        hub_f1 = m["hub_stratified"]["hub_source"]["f1"]
        nonhub_f1 = m["hub_stratified"]["non_hub_source"]["f1"]
        fpr_w = m["fpr_by_kind"].get("fpr_wiki_linked")
        fpr_r = m["fpr_by_kind"].get("fpr_random")
        print(
            f"  {name:<12} | F1={m['f1']:.3f} [{m['f1_ci_95'][0]:.3f},{m['f1_ci_95'][1]:.3f}] "
            f"| PR-AUC={_fmt_opt(m['pr_auc'])} | Dir={_fmt_opt(m['direction_acc'])} "
            f"| HubF1={_fmt_opt(hub_f1)} NonHubF1={_fmt_opt(nonhub_f1)} "
            f"| FPR(wiki)={_fmt_opt(fpr_w)} FPR(rand)={_fmt_opt(fpr_r)} "
            f"| NatPrec={m['natural_precision_reweighted']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
