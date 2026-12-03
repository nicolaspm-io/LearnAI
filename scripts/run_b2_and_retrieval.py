"""Run B2 (Pure Directed PPR) on dev and standalone V3 Concept-Passage retrieval diagnostics."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from learnai.config import (  # noqa: E402
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RESULTS_DIR,
    SPLITS_DIR,
    ExperimentConfig,
)
from learnai.data import load_topics  # noqa: E402
from learnai.kg import (  # noqa: E402
    ConceptHyperlinkGraph,
    ConceptPassageKG,
    load_wiki_docs,
    tune_b2_on_dev,
)
from learnai.metrics import (  # noqa: E402
    compute_direction_accuracy,
    compute_fpr_by_kind,
    compute_hub_stratified_metrics,
)
from learnai.retrieval import evaluate_pair_retrieval  # noqa: E402
from learnai.stats import bayes_reweighted_precision, bootstrap_ci  # noqa: E402


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _fmt(val: float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "  N/A"
    return f"{val:.3f}"


def main() -> int:
    """Evaluate B2 (normalized vs raw) and V3 PPR retrieval diagnostics on dev."""
    cfg = ExperimentConfig()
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

    dev_rows = _load_jsonl(SPLITS_DIR / "dev.jsonl")
    chunks = _load_jsonl(PROCESSED_DATA_DIR / "chunks.jsonl")

    # --- 1. B2: Pure Directed Hyperlink PPR (Global-PR Normalized vs Raw) ---
    link_graph = ConceptHyperlinkGraph.from_wiki_docs(concepts, wiki_docs)
    b2_results: dict[str, Any] = {}

    for label, norm_flag in (("B2_norm", True), ("B2_raw", False)):
        best_alpha, best_tau, base_m, scores = tune_b2_on_dev(
            link_graph,
            dev_rows,
            alpha_grid=cfg.ppr_alpha_grid,
            normalize_global_pr=norm_flag,
        )
        preds = (scores >= best_tau).astype(int)
        scores_map = {
            (int(r["src_id"]), int(r["dst_id"])): float(s) for r, s in zip(dev_rows, scores)
        }
        fpr_by_kind = compute_fpr_by_kind(dev_rows, preds)
        nat_fpr, nat_prec = bayes_reweighted_precision(
            recall=base_m["recall"],
            fpr_by_kind=fpr_by_kind,
            natural_neg_weights=nat_neg_weights,
            natural_prevalence=nat_prev,
        )
        cis = bootstrap_ci(dev_rows, preds, scores, n_resamples=1000, cluster_by="unordered_pair")
        m = dict(base_m)
        m["best_alpha"] = best_alpha
        m["threshold"] = best_tau
        m["direction_acc"] = compute_direction_accuracy(dev_rows, scores_map)
        m["fpr_by_kind"] = fpr_by_kind
        m["natural_fpr_reweighted"] = nat_fpr
        m["natural_precision_reweighted"] = nat_prec
        m["hub_stratified"] = compute_hub_stratified_metrics(dev_rows, preds, hub_ids, scores)
        m["f1_ci_95"] = list(cis["f1_ci"])
        m["dir_ci_95"] = list(cis["dir_ci"])
        b2_results[label] = m

    print("\n=== B2 Pure Directed PPR Dev Results (Zero LLM, Zero Embeddings) ===")
    for name, m in b2_results.items():
        hub_f1 = m["hub_stratified"]["hub_source"]["f1"]
        nonhub_f1 = m["hub_stratified"]["non_hub_source"]["f1"]
        print(
            f"  {name:<8} (a={m['best_alpha']:.2f}) | F1={m['f1']:.3f} "
            f"[{m['f1_ci_95'][0]:.3f},{m['f1_ci_95'][1]:.3f}] "
            f"| PR-AUC={_fmt(m['pr_auc'])} | Dir={_fmt(m['direction_acc'])} "
            f"| HubF1={_fmt(hub_f1)} NonHubF1={_fmt(nonhub_f1)} "
            f"| NatPrec={m['natural_precision_reweighted']:.3f}"
        )

    # --- 2. V3 Concept-Passage KG Standalone Retrieval Diagnostics ---
    kg = ConceptPassageKG.build(concepts, chunks, wiki_docs, concept_vecs=None)
    n_mention_edges = sum(len(m) for m in kg.chunk_mentions)
    print(
        f"\n[KG] Built undirected Concept-Passage KG: "
        f"{kg.n_concepts} concepts, {kg.n_chunks} passages, "
        f"{n_mention_edges:,} chunk->concept mentions"
    )

    retrieval_diag: dict[str, Any] = {}
    for alpha in cfg.ppr_alpha_grid:
        for len_norm in (True, False):
            tag = f"V3_a{alpha:.2f}_{'lennorm' if len_norm else 'raw'}"
            retrieved: dict[tuple[int, int], list[dict[str, Any]]] = {}
            for r in dev_rows:
                a, b = int(r["src_id"]), int(r["dst_id"])
                if (a, b) not in retrieved:
                    retrieved[(a, b)] = kg.retrieve_passages(
                        [a, b],
                        top_k=cfg.top_k_chunks,
                        alpha=alpha,
                        length_normalize=len_norm,
                        max_per_article=2,
                    )
            diag = evaluate_pair_retrieval(dev_rows, retrieved, kg, hub_ids)
            retrieval_diag[tag] = diag
            print(
                f"  {tag:<20} | BridgeHit={diag['bridge_hit_rate']:.3f} "
                f"| BothCovered={diag['both_concepts_covered_rate']:.3f} "
                f"| HubDrift={diag['hub_drift_rate']:.3f} "
                f"| MeanArtChunks={diag['mean_retrieved_article_chunks']:.1f}"
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "dev_b2": b2_results,
        "dev_v3_retrieval": retrieval_diag,
        "kg_stats": {
            "n_concepts": kg.n_concepts,
            "n_chunks": kg.n_chunks,
            "n_mention_edges": n_mention_edges,
        },
    }
    (RESULTS_DIR / "dev_b2_and_v3_retrieval.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    print("\n[OK] Saved results/dev_b2_and_v3_retrieval.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
