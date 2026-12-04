"""Flat Vector RAG (V2) vs. HippoRAG PPR (V3) retrieval and graph-defined diagnostics.

V2 includes a joint relational query ("Does B require understanding A?") with BGE's
query instruction prefix so it is a strong comparator rather than a definitions-only strawman.
Retrieval diagnostics measure bridge-passage hit rate and hub-drift rate. A bridge is
defined by the KG's own chunk-mention links, the same links the V3 walk travels, so
the bridge metric favours V3 by construction; report it with that caveat.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from learnai.kg import ConceptPassageKG


def flat_retrieve_top_k(
    query_vec: np.ndarray,
    chunks: list[dict[str, Any]],
    chunk_vecs: np.ndarray,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Exact cosine nearest-neighbour search over L2-normalized chunk embeddings."""
    sims = chunk_vecs @ query_vec
    k = min(top_k, len(chunks))
    top_idx = np.argpartition(-sims, k - 1)[:k]
    top_idx = top_idx[np.argsort(-sims[top_idx])]
    out: list[dict[str, Any]] = []
    for idx in top_idx:
        rec = dict(chunks[int(idx)])
        rec["cosine_score"] = float(sims[int(idx)])
        out.append(rec)
    return out


def flat_retrieve_pair_v2(
    src_id: int,
    dst_id: int,
    query_vec_a: np.ndarray,
    query_vec_b: np.ndarray,
    query_vec_joint: np.ndarray,
    chunks: list[dict[str, Any]],
    chunk_vecs: np.ndarray,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Retrieve k deduplicated chunks for (A, B) using A, B, and a joint relational query.

    Budget allocation for k=4: top-1 for A, top-1 for B, top-2 for the joint query
    (backfilled by highest joint similarity if deduplication frees slots).
    """
    sim_a = chunk_vecs @ query_vec_a
    sim_b = chunk_vecs @ query_vec_b
    sim_j = chunk_vecs @ query_vec_joint

    order_a = np.argsort(-sim_a)
    order_b = np.argsort(-sim_b)
    order_j = np.argsort(-sim_j)

    chosen_idx: list[int] = []
    seen: set[int] = set()

    def _take(order: np.ndarray, n: int) -> None:
        taken = 0
        for idx in order:
            i = int(idx)
            if i not in seen:
                seen.add(i)
                chosen_idx.append(i)
                taken += 1
                if taken >= n or len(chosen_idx) >= top_k:
                    break

    per_concept = max(1, top_k // 4)
    _take(order_a, per_concept)
    _take(order_b, per_concept)
    _take(order_j, top_k - len(chosen_idx))

    out: list[dict[str, Any]] = []
    for i in chosen_idx[:top_k]:
        rec = dict(chunks[i])
        rec["cosine_score"] = float(max(sim_a[i], sim_b[i], sim_j[i]))
        out.append(rec)
    return out


def is_bridge_chunk(
    chunk: dict[str, Any],
    src_id: int,
    dst_id: int,
    chunk_mentions_by_id: dict[str, set[int]],
) -> bool:
    """Return True if a chunk links A and B: owner=B mentions A, owner=A mentions B, or both."""
    cid = str(chunk["chunk_id"])
    owner = int(chunk["topic_id"])
    mentioned = chunk_mentions_by_id.get(cid, set())
    if owner == dst_id and src_id in mentioned:
        return True
    if owner == src_id and dst_id in mentioned:
        return True
    if src_id in mentioned and dst_id in mentioned:
        return True
    return False


def evaluate_pair_retrieval(
    rows: list[dict[str, Any]],
    retrieved_by_pair: dict[tuple[int, int], list[dict[str, Any]]],
    kg: ConceptPassageKG,
    hub_concept_ids: set[int],
) -> dict[str, Any]:
    """Compute graph-defined pairwise retrieval diagnostics on positive pairs.

    Metrics:
      - bridge_hit_rate: share of positive pairs whose top-k contains >= 1 bridge chunk.
      - both_concepts_covered_rate: share of positive pairs with chunks from both A and B.
      - hub_drift_rate: share of all retrieved chunks belonging to a top-10 hub concept
        that is NEITHER A nor B.
      - mean_article_length_chunks: average article length (in chunks) of retrieved passages
        (diagnoses short-article bias).
    """
    chunk_mentions_by_id = {
        str(ch["chunk_id"]): kg.chunk_mentions[i] for i, ch in enumerate(kg.chunks)
    }

    pos_rows = [r for r in rows if int(r["label"]) == 1]
    bridge_hits = 0
    both_covered = 0
    total_chunks = 0
    hub_drift_chunks = 0
    article_lengths: list[int] = []

    for r in pos_rows:
        a, b = int(r["src_id"]), int(r["dst_id"])
        chunks_k = retrieved_by_pair.get((a, b), [])
        if any(is_bridge_chunk(ch, a, b, chunk_mentions_by_id) for ch in chunks_k):
            bridge_hits += 1
        owners = {int(ch["topic_id"]) for ch in chunks_k}
        if a in owners and b in owners:
            both_covered += 1

    for r in rows:
        a, b = int(r["src_id"]), int(r["dst_id"])
        chunks_k = retrieved_by_pair.get((a, b), [])
        for ch in chunks_k:
            owner = int(ch["topic_id"])
            total_chunks += 1
            if owner in hub_concept_ids and owner not in (a, b):
                hub_drift_chunks += 1
            article_lengths.append(kg.chunks_per_concept.get(owner, 1))

    n_pos = len(pos_rows)
    return {
        "n_pos_evaluated": n_pos,
        "bridge_hit_rate": float(bridge_hits / n_pos) if n_pos > 0 else float("nan"),
        "both_concepts_covered_rate": float(both_covered / n_pos) if n_pos > 0 else float("nan"),
        "hub_drift_rate": float(hub_drift_chunks / total_chunks) if total_chunks > 0 else 0.0,
        "mean_retrieved_article_chunks": (
            float(np.mean(article_lengths)) if article_lengths else 0.0
        ),
    }
