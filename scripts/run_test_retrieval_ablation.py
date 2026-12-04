"""Reproduce results/test_retrieval_ablation.json (zero-LLM retrieval ablation, locked test).

Compares, at k in {4, 8}:
  - V2_Flat            : flat_retrieve_pair_v2 (1 A-query + 1 B-query + joint-query slots)
  - V3_HippoRAG2_b0.5  : hybrid PPR, s = 0.5 * s_concept + 0.5 * s_dense (the end-to-end V3 config)
  - V3_PureGraph_b1.0  : concept-seeded PPR only (POST-HOC exploratory; never run through the LLM)

Metrics (positives only, except hub_drift):
  bridge_hit      : share of positive pairs whose top-k holds a bridge chunk (is_bridge_chunk)
  non_hub_bridge  : bridge_hit restricted to positives whose source is NOT a top-10 train hub
  implicit_bridge : bridge_hit on positives with NO direct Wikipedia link in either direction
  hub_drift       : share of all retrieved chunks owned by a top-10 hub that is neither A nor B
Note: "bridge" is defined via the KG's own alias-mention edges, so it structurally favours graph
retrieval; report it as a graph-defined diagnostic, not a neutral relevance judgement.

Usage: python scripts/run_test_retrieval_ablation.py   (needs data/raw + data/processed; no API key)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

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
from learnai.embeddings import encode_queries, load_or_build_embeddings  # noqa: E402
from learnai.kg import ConceptPassageKG, load_wiki_docs  # noqa: E402
from learnai.retrieval import (  # noqa: E402
    evaluate_pair_retrieval,
    flat_retrieve_pair_v2,
    is_bridge_chunk,
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _direct_links(wiki_docs: dict[int, dict[str, Any]]) -> dict[int, set[int]]:
    title_to_cids: dict[str, list[int]] = {}
    for cid, doc in wiki_docs.items():
        if doc.get("resolved_title"):
            title_to_cids.setdefault(str(doc["resolved_title"]), []).append(cid)
    return {
        cid: {x for t in doc.get("internal_links", []) for x in title_to_cids.get(str(t), [])}
        for cid, doc in wiki_docs.items()
    }


def _rate(hits: list[bool]) -> float:
    return round(float(np.mean(hits)), 3) if hits else float("nan")


def _diagnostics(
    rows: list[dict[str, Any]],
    ctx: dict[tuple[int, int], list[dict[str, Any]]],
    kg: ConceptPassageKG,
    hub_ids: set[int],
    links: dict[int, set[int]],
) -> dict[str, Any]:
    mentions = {str(ch["chunk_id"]): kg.chunk_mentions[i] for i, ch in enumerate(kg.chunks)}
    all_hits: list[bool] = []
    nonhub_hits: list[bool] = []
    implicit_hits: list[bool] = []
    for r in rows:
        if int(r["label"]) != 1:
            continue
        a, b = int(r["src_id"]), int(r["dst_id"])
        hit = any(is_bridge_chunk(ch, a, b, mentions) for ch in ctx.get((a, b), []))
        all_hits.append(hit)
        if a not in hub_ids:
            nonhub_hits.append(hit)
        if b not in links.get(a, set()) and a not in links.get(b, set()):
            implicit_hits.append(hit)
    return {
        "bridge_hit": _rate(all_hits),
        "non_hub_bridge": _rate(nonhub_hits),
        "implicit_bridge": _rate(implicit_hits),
        "hub_drift": round(evaluate_pair_retrieval(rows, ctx, kg, hub_ids)["hub_drift_rate"], 3),
        "counts": {
            "bridge_hit": f"{sum(all_hits)}/{len(all_hits)}",
            "non_hub_bridge": f"{sum(nonhub_hits)}/{len(nonhub_hits)}",
            "implicit_bridge": f"{sum(implicit_hits)}/{len(implicit_hits)}",
        },
    }


def main() -> int:
    cfg = ExperimentConfig()
    topics = load_topics(RAW_DATA_DIR / "lecturebank" / "208topics.csv")
    concepts = {tid: d["topic_name"] for tid, d in topics.items()}
    wiki_docs = load_wiki_docs([RAW_DATA_DIR / "wiki", RAW_DATA_DIR / "wiki_neuro"])
    for tid, doc in wiki_docs.items():
        concepts.setdefault(tid, str(doc["topic_name"]))

    manifest = json.loads((SPLITS_DIR / "manifest.json").read_text(encoding="utf-8"))
    hub_ids = {int(x) for x in manifest.get("top10_train_hub_ids", [])}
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
    chunk_vecs = emb["chunk_vecs"]
    # Identical KG configuration to scripts/run_eval.py (synonym edges from definition vectors)
    kg = ConceptPassageKG.build(
        concepts=concepts,
        chunks=chunks,
        wiki_docs=wiki_docs,
        concept_vecs=emb["concept_id_to_def_vec"],
        synonym_threshold=cfg.synonym_threshold,
    )
    links = _direct_links(wiki_docs)

    out: dict[str, Any] = {}
    for split in ("test_seen", "test_unseen_concepts"):
        rows = _load_jsonl(SPLITS_DIR / f"{split}.jsonl")
        cids = sorted({int(r["src_id"]) for r in rows} | {int(r["dst_id"]) for r in rows})
        pairs = sorted({(int(r["src_id"]), int(r["dst_id"])) for r in rows})
        c_q = encode_queries([concepts[c] for c in cids], model_name=cfg.embedding_model)
        j_q = encode_queries(
            [
                f"How does {concepts[b]} depend on or require understanding {concepts[a]}?"
                for a, b in pairs
            ],
            model_name=cfg.embedding_model,
        )
        cvec = {c: c_q[i] for i, c in enumerate(cids)}
        jvec = {p: j_q[i] for i, p in enumerate(pairs)}

        out[split] = {}
        for k in (4, 8):
            v2: dict[tuple[int, int], list[dict[str, Any]]] = {}
            v3_05: dict[tuple[int, int], list[dict[str, Any]]] = {}
            v3_10: dict[tuple[int, int], list[dict[str, Any]]] = {}
            for a, b in pairs:
                dense = chunk_vecs @ jvec[(a, b)]
                v2[(a, b)] = flat_retrieve_pair_v2(
                    a, b, cvec[a], cvec[b], jvec[(a, b)], chunks, chunk_vecs, top_k=k
                )
                for beta, store in ((0.5, v3_05), (1.0, v3_10)):
                    store[(a, b)] = kg.retrieve_passages(
                        [a, b],
                        top_k=k,
                        alpha=cfg.ppr_alpha,
                        length_normalize=True,
                        max_per_article=2,
                        dense_passage_scores=dense,
                        beta=beta,
                    )
            out[split][f"k{k}"] = {
                "V2_Flat": _diagnostics(rows, v2, kg, hub_ids, links),
                "V3_HippoRAG2_b0.5": _diagnostics(rows, v3_05, kg, hub_ids, links),
                "V3_PureGraph_b1.0": _diagnostics(rows, v3_10, kg, hub_ids, links),
            }
            for name, d in out[split][f"k{k}"].items():
                print(f"{split:<21} k={k} {name:<18} {d['counts']} hub_drift={d['hub_drift']}")

    out_path = RESULTS_DIR / "test_retrieval_ablation.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {out_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
