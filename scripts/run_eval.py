"""Unified LLM + RAG evaluation runner (V1, V2, V3) for pilot, dev, and locked test splits.

Usage examples:
  # 50-pair dev pilot (verify prompt, JSON schema, and projected spend < £10):
  python scripts/run_eval.py --mode pilot --provider openai --model gpt-4o-mini

  # Full dev run (400 pairs) for V1, V2, V3:
  python scripts/run_eval.py --mode dev --provider openai --model gpt-4o-mini --v3-alpha 0.15

  # Single LOCKED test run (test_seen + test_unseen_concepts + qualitative neuro probe):
  python scripts/run_eval.py --mode test --provider openai --model gpt-4o-mini --v3-alpha 0.15
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from learnai.config import (  # noqa: E402
    CACHE_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RESULTS_DIR,
    SPLITS_DIR,
    ExperimentConfig,
)
from learnai.data import load_topics  # noqa: E402
from learnai.embeddings import encode_queries, load_or_build_embeddings  # noqa: E402
from learnai.kg import ConceptPassageKG, load_wiki_docs  # noqa: E402
from learnai.llm import CachedLLMJudge, make_provider_backend  # noqa: E402
from learnai.metrics import (  # noqa: E402
    compute_classification_metrics,
    compute_direction_accuracy,
    compute_fpr_by_kind,
    compute_hub_stratified_metrics,
)
from learnai.retrieval import evaluate_pair_retrieval, flat_retrieve_pair_v2  # noqa: E402
from learnai.stats import (  # noqa: E402
    bayes_reweighted_precision,
    bootstrap_ci,
    paired_bootstrap_f1_diff,
    paired_mcnemar,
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


def _build_v2_and_joint_scores(
    rows: list[dict[str, Any]],
    concepts: dict[int, str],
    chunks: list[dict[str, Any]],
    chunk_vecs: np.ndarray,
    emb_model_name: str,
    top_k: int,
) -> tuple[dict[tuple[int, int], list[dict[str, Any]]], dict[tuple[int, int], np.ndarray]]:
    """Precompute V2 flat-RAG chunks and joint dense passage scores for HippoRAG 2."""
    unique_cids = sorted({int(r["src_id"]) for r in rows} | {int(r["dst_id"]) for r in rows})
    unique_pairs = sorted({(int(r["src_id"]), int(r["dst_id"])) for r in rows})

    concept_queries = [concepts[cid] for cid in unique_cids]
    joint_queries = [
        f"How does {concepts[b]} depend on or require understanding {concepts[a]}?"
        for a, b in unique_pairs
    ]

    c_qvecs = encode_queries(concept_queries, model_name=emb_model_name)
    j_qvecs = encode_queries(joint_queries, model_name=emb_model_name)

    cid_to_qvec = {cid: c_qvecs[i] for i, cid in enumerate(unique_cids)}
    pair_to_jvec = {pair: j_qvecs[i] for i, pair in enumerate(unique_pairs)}

    contexts: dict[tuple[int, int], list[dict[str, Any]]] = {}
    dense_scores: dict[tuple[int, int], np.ndarray] = {}
    for a, b in unique_pairs:
        j_vec = pair_to_jvec[(a, b)]
        dense_scores[(a, b)] = chunk_vecs @ j_vec
        contexts[(a, b)] = flat_retrieve_pair_v2(
            a,
            b,
            cid_to_qvec[a],
            cid_to_qvec[b],
            j_vec,
            chunks,
            chunk_vecs,
            top_k=top_k,
        )
    return contexts, dense_scores


def _build_v3_contexts(
    rows: list[dict[str, Any]],
    kg: ConceptPassageKG,
    top_k: int,
    alpha: float,
    dense_scores: dict[tuple[int, int], np.ndarray] | None = None,
    beta: float = 0.5,
) -> dict[tuple[int, int], list[dict[str, Any]]]:
    """Precompute V3 HippoRAG 2 hybrid PPR chunks (concept + dense passage seeding)."""
    contexts: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for r in rows:
        a, b = int(r["src_id"]), int(r["dst_id"])
        if (a, b) not in contexts:
            contexts[(a, b)] = kg.retrieve_passages(
                [a, b],
                top_k=top_k,
                alpha=alpha,
                length_normalize=True,
                max_per_article=2,
                dense_passage_scores=(dense_scores.get((a, b)) if dense_scores else None),
                beta=beta,
            )
    return contexts


def _evaluate_method_on_split(
    method_name: str,
    split_name: str,
    rows: list[dict[str, Any]],
    judge: CachedLLMJudge,
    contexts: dict[tuple[int, int], list[dict[str, Any]]] | None,
    hub_ids: set[int],
    nat_neg_weights: dict[str, float],
    nat_prev: float,
    max_workers: int = 6,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run judge on all rows of a split (concurrently), save JSONL, and return full metrics."""
    def _run_one(r: dict[str, Any]) -> dict[str, Any]:
        a, b = int(r["src_id"]), int(r["dst_id"])
        ch = contexts[(a, b)] if contexts is not None else None
        return judge.judge_pair(r["src_name"], r["dst_name"], chunks=ch)

    if max_workers > 1 and len(rows) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            outputs = list(pool.map(_run_one, rows))
    else:
        outputs = [_run_one(r) for r in rows]

    pred_rows: list[dict[str, Any]] = []
    y_true = np.array([int(r["label"]) for r in rows], dtype=int)
    y_pred = np.empty(len(rows), dtype=int)
    y_score = np.empty(len(rows), dtype=float)
    latencies: list[float] = []
    total_cost = 0.0

    for i, (r, out) in enumerate(zip(rows, outputs)):
        a, b = int(r["src_id"]), int(r["dst_id"])
        y_pred[i] = int(bool(out["is_prerequisite"]))
        y_score[i] = float(out["p_yes"])
        latencies.append(float(out.get("latency_ms", 0.0)))
        total_cost += float(out.get("cost_gbp", 0.0))
        pred_rows.append(
            {
                "pair_id": r["pair_id"],
                "src_id": a,
                "dst_id": b,
                "src_name": r["src_name"],
                "dst_name": r["dst_name"],
                "label": int(r["label"]),
                "kind": r["kind"],
                "pred": int(y_pred[i]),
                "p_yes": float(y_score[i]),
                "confidence": float(out["confidence"]),
                "rationale": out["rationale"],
                "cited_chunk_ids": out["cited_chunk_ids"],
                "chunk_ids": out["chunk_ids"],
            }
        )

    pred_path = RESULTS_DIR / "predictions" / f"{method_name}_{split_name}.jsonl"
    _write_jsonl(pred_path, pred_rows)

    base = compute_classification_metrics(y_true, y_pred, y_score)
    scores_map = {(int(r["src_id"]), int(r["dst_id"])): float(s) for r, s in zip(rows, y_score)}
    fpr_by_kind = compute_fpr_by_kind(rows, y_pred)
    nat_fpr, nat_prec = bayes_reweighted_precision(
        recall=base["recall"],
        fpr_by_kind=fpr_by_kind,
        natural_neg_weights=nat_neg_weights,
        natural_prevalence=nat_prev,
    )
    cis = bootstrap_ci(rows, y_pred, y_score, n_resamples=1000, cluster_by="unordered_pair")

    m = dict(base)
    m["method"] = method_name
    m["split"] = split_name
    m["direction_acc"] = compute_direction_accuracy(rows, scores_map)
    m["fpr_by_kind"] = fpr_by_kind
    m["natural_fpr_reweighted"] = nat_fpr
    m["natural_precision_reweighted"] = nat_prec
    m["hub_stratified"] = compute_hub_stratified_metrics(rows, y_pred, hub_ids, y_score)
    m["f1_ci_95"] = list(cis["f1_ci"])
    m["dir_ci_95"] = list(cis["dir_ci"])
    m["latency_p50_ms"] = float(np.percentile(latencies, 50)) if latencies else 0.0
    m["latency_p95_ms"] = float(np.percentile(latencies, 95)) if latencies else 0.0
    m["cost_gbp"] = round(total_cost, 6)
    return m, pred_rows


def _export_error_sample(
    v3_preds: list[dict[str, Any]],
    v2_preds: list[dict[str, Any]],
    v1_preds: list[dict[str, Any]],
    out_csv: Path,
    n_sample: int = 60,
    seed: int = 439,
) -> None:
    """Export up to 60 V3 errors side-by-side with V2 and V1 for manual error coding."""
    v2_by_id = {r["pair_id"]: r for r in v2_preds}
    v1_by_id = {r["pair_id"]: r for r in v1_preds}
    errors = [r for r in v3_preds if int(r["pred"]) != int(r["label"])]
    rng = random.Random(seed)
    rng.shuffle(errors)
    sample = errors[: min(n_sample, len(errors))]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "pair_id",
        "src_name",
        "dst_name",
        "label",
        "kind",
        "v1_pred",
        "v2_pred",
        "v3_pred",
        "v3_p_yes",
        "v3_rationale",
        "v2_rationale",
        "error_category",
        "notes",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in sample:
            pid = r["pair_id"]
            writer.writerow(
                {
                    "pair_id": pid,
                    "src_name": r["src_name"],
                    "dst_name": r["dst_name"],
                    "label": r["label"],
                    "kind": r["kind"],
                    "v1_pred": v1_by_id.get(pid, {}).get("pred", ""),
                    "v2_pred": v2_by_id.get(pid, {}).get("pred", ""),
                    "v3_pred": r["pred"],
                    "v3_p_yes": f"{r['p_yes']:.3f}",
                    "v3_rationale": r["rationale"],
                    "v2_rationale": v2_by_id.get(pid, {}).get("rationale", ""),
                    "error_category": "",
                    "notes": "",
                }
            )


def main() -> int:
    """CLI entrypoint for pilot, dev, and locked test LLM+RAG evaluations."""
    load_dotenv(PROJECT_ROOT / ".env")
    cfg = ExperimentConfig()

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "dev", "test"), required=True)
    parser.add_argument("--provider", choices=("openai", "gemini", "anthropic"), required=True)
    parser.add_argument("--model", required=True, help="Exact LLM model ID (e.g. gpt-4o-mini)")
    parser.add_argument("--emb-model", default=cfg.embedding_model)
    parser.add_argument("--top-k", type=int, default=cfg.top_k_chunks)
    parser.add_argument("--v3-alpha", type=float, default=cfg.ppr_alpha)
    parser.add_argument("--v3-beta", type=float, default=0.5)
    parser.add_argument("--max-budget-gbp", type=float, default=cfg.max_api_budget_gbp)
    args = parser.parse_args()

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
        model_name=args.emb_model,
        concept_defs=concept_defs,
    )
    kg = ConceptPassageKG.build(
        concepts=concepts,
        chunks=chunks,
        wiki_docs=wiki_docs,
        concept_vecs=emb["concept_id_to_def_vec"],
        synonym_threshold=cfg.synonym_threshold,
    )

    backend = make_provider_backend(args.provider, args.model)
    judge = CachedLLMJudge(
        model_id=args.model,
        backend=backend,
        cache_dir=CACHE_DIR / "llm",
        max_budget_gbp=args.max_budget_gbp,
    )

    if args.mode == "pilot":
        dev_rows = _load_jsonl(SPLITS_DIR / "dev.jsonl")[:50]
        splits_to_run = [("dev_pilot_50", dev_rows)]
    elif args.mode == "dev":
        splits_to_run = [("dev", _load_jsonl(SPLITS_DIR / "dev.jsonl"))]
    else:
        splits_to_run = [
            ("test_seen", _load_jsonl(SPLITS_DIR / "test_seen.jsonl")),
            ("test_unseen_concepts", _load_jsonl(SPLITS_DIR / "test_unseen_concepts.jsonl")),
            ("test_probe_unseen", _load_jsonl(SPLITS_DIR / "test_probe_unseen.jsonl")),
        ]

    summary_rows: list[dict[str, Any]] = []
    comparisons: dict[str, Any] = {}

    for split_name, rows in splits_to_run:
        print(f"\n=== Running V1 / V2 / V3 on {split_name} (n={len(rows)}) ===")
        v2_ctx, dense_scores = _build_v2_and_joint_scores(
            rows, concepts, chunks, emb["chunk_vecs"], args.emb_model, top_k=args.top_k
        )
        v3_ctx = _build_v3_contexts(
            rows,
            kg,
            top_k=args.top_k,
            alpha=args.v3_alpha,
            dense_scores=dense_scores,
            beta=args.v3_beta,
        )

        v2_ret = evaluate_pair_retrieval(rows, v2_ctx, kg, hub_ids)
        v3_ret = evaluate_pair_retrieval(rows, v3_ctx, kg, hub_ids)
        print(
            f"  [Retrieval] V2 Bridge={v2_ret['bridge_hit_rate']:.3f} "
            f"HubDrift={v2_ret['hub_drift_rate']:.3f} | "
            f"V3 Bridge={v3_ret['bridge_hit_rate']:.3f} HubDrift={v3_ret['hub_drift_rate']:.3f}"
        )

        m_v1, p_v1 = _evaluate_method_on_split(
            "V1", split_name, rows, judge, None, hub_ids, nat_neg_weights, nat_prev
        )
        m_v2, p_v2 = _evaluate_method_on_split(
            "V2", split_name, rows, judge, v2_ctx, hub_ids, nat_neg_weights, nat_prev
        )
        m_v3, p_v3 = _evaluate_method_on_split(
            "V3", split_name, rows, judge, v3_ctx, hub_ids, nat_neg_weights, nat_prev
        )

        for m in (m_v1, m_v2, m_v3):
            summary_rows.append(m)
            hub_f1 = m["hub_stratified"]["hub_source"]["f1"]
            nonhub_f1 = m["hub_stratified"]["non_hub_source"]["f1"]
            print(
                f"  {m['method']:<4} | F1={m['f1']:.3f} "
                f"[{m['f1_ci_95'][0]:.3f},{m['f1_ci_95'][1]:.3f}] "
                f"| PR-AUC={_fmt(m['pr_auc'])} | Dir={_fmt(m['direction_acc'])} "
                f"| HubF1={_fmt(hub_f1)} NonHubF1={_fmt(nonhub_f1)} "
                f"| NatPrec={m['natural_precision_reweighted']:.3f} | £{m['cost_gbp']:.4f}"
            )

        yt = [int(r["label"]) for r in rows]
        pa_v1 = [int(r["pred"]) for r in p_v1]
        pa_v2 = [int(r["pred"]) for r in p_v2]
        pa_v3 = [int(r["pred"]) for r in p_v3]
        comparisons[split_name] = {
            "retrieval": {"V2": v2_ret, "V3": v3_ret},
            "V3_vs_V2_mcnemar": paired_mcnemar(yt, pa_v3, pa_v2),
            "V3_vs_V2_f1_boot": paired_bootstrap_f1_diff(rows, pa_v3, pa_v2),
            "V2_vs_V1_mcnemar": paired_mcnemar(yt, pa_v2, pa_v1),
            "V2_vs_V1_f1_boot": paired_bootstrap_f1_diff(rows, pa_v2, pa_v1),
        }

        if split_name == "test_seen":
            sample_csv = RESULTS_DIR / "error_sample_60.csv"
            if sample_csv.exists():
                print(f"[SKIP] {sample_csv.name} exists (hand-coded audit); not overwritten.")
            else:
                _export_error_sample(p_v3, p_v2, p_v1, sample_csv)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS_DIR / f"eval_{args.mode}.json"
    out_json.write_text(
        json.dumps(
            {
                "mode": args.mode,
                "provider": args.provider,
                "model": args.model,
                "emb_model": args.emb_model,
                "top_k": args.top_k,
                "v3_alpha": args.v3_alpha,
                "v3_beta": args.v3_beta,
                "total_api_calls": judge.api_calls,
                "cache_hits": judge.cache_hits,
                "total_cost_gbp": round(judge.total_cost_gbp, 6),
                "summary": summary_rows,
                "comparisons": comparisons,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    if args.mode == "test":
        log_entry = (
            f"{datetime.now(timezone.utc).isoformat()} | mode=test | provider={args.provider} "
            f"| model={args.model} | emb={args.emb_model} | k={args.top_k} "
            f"| alpha={args.v3_alpha} | beta={args.v3_beta} | api_calls={judge.api_calls} "
            f"| cost_gbp={judge.total_cost_gbp:.4f}\n"
        )
        with (RESULTS_DIR / "test_runs.log").open("a", encoding="utf-8") as f:
            f.write(log_entry)

    print(
        f"\n[DONE] Saved {out_json.relative_to(PROJECT_ROOT)} | "
        f"API calls={judge.api_calls} | cache hits={judge.cache_hits} "
        f"| total cost=£{judge.total_cost_gbp:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
