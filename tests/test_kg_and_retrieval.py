"""Unit tests for ConceptHyperlinkGraph (B2), ConceptPassageKG (V3), and V2/V3 retrieval."""

from __future__ import annotations

import numpy as np
import pytest

from learnai.kg import ConceptHyperlinkGraph, ConceptPassageKG, power_iteration_ppr
from learnai.retrieval import evaluate_pair_retrieval, flat_retrieve_pair_v2, is_bridge_chunk


def test_power_iteration_ppr_converges_and_sums_to_one() -> None:
    """Stationary distribution must sum to 1 and concentrate on reachable nodes."""
    from scipy import sparse

    # 3-node chain: 0 -> 1 -> 2 -> 0
    adj = sparse.csr_matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float64)
    p_T = adj.T.tocsr()
    pi = power_iteration_ppr(p_T, np.array([1.0, 0.0, 0.0]), alpha=0.5)
    assert float(np.sum(pi)) == pytest.approx(1.0, abs=1e-6)
    assert pi[0] > pi[1] > pi[2]


def test_b2_hyperlink_graph_antisymmetry_and_global_pr_norm() -> None:
    """B2 must be antisymmetric: score(A -> B) == -score(B -> A)."""
    concepts = {1: "Probability", 2: "Bayes theorem", 3: "Naive Bayes"}
    wiki_docs = {
        1: {"topic_id": 1, "resolved_title": "Probability", "internal_links": []},
        2: {"topic_id": 2, "resolved_title": "Bayes theorem", "internal_links": ["Probability"]},
        3: {
            "topic_id": 3,
            "resolved_title": "Naive Bayes",
            "internal_links": ["Bayes theorem", "Probability"],
        },
    }
    g = ConceptHyperlinkGraph.from_wiki_docs(concepts, wiki_docs)
    for norm_flag in (True, False):
        s_ab = g.b2_score(1, 3, alpha=0.15, normalize_global_pr=norm_flag)
        s_ba = g.b2_score(3, 1, alpha=0.15, normalize_global_pr=norm_flag)
        assert s_ab > 0.0
        assert s_ab == pytest.approx(-s_ba, abs=1e-10)


def test_v3_undirected_mentions_surface_bridge_passage() -> None:
    """Undirected mention edges must allow walks seeded at {A, B} to rank a bridge passage #1."""
    concepts = {1: "Chain rule", 2: "Backpropagation", 3: "Unrelated topic"}
    wiki_docs = {
        1: {"topic_id": 1, "resolved_title": "Chain rule", "internal_links": []},
        2: {"topic_id": 2, "resolved_title": "Backpropagation", "internal_links": ["Chain rule"]},
        3: {"topic_id": 3, "resolved_title": "Unrelated topic", "internal_links": []},
    }
    chunks = [
        {
            "chunk_id": "chunk_1_0",
            "topic_id": 1,
            "topic_name": "Chain rule",
            "resolved_title": "Chain rule",
            "text": "The chain rule computes derivatives of composite functions.",
        },
        {
            "chunk_id": "chunk_2_0",
            "topic_id": 2,
            "topic_name": "Backpropagation",
            "resolved_title": "Backpropagation",
            "text": "Backpropagation applies the Chain rule to compute neural network gradients.",
        },
        {
            "chunk_id": "chunk_2_1",
            "topic_id": 2,
            "topic_name": "Backpropagation",
            "resolved_title": "Backpropagation",
            "text": "History of gradient descent implementations in software libraries.",
        },
        {
            "chunk_id": "chunk_3_0",
            "topic_id": 3,
            "topic_name": "Unrelated topic",
            "resolved_title": "Unrelated topic",
            "text": "Completely unrelated text about something else.",
        },
    ]
    kg = ConceptPassageKG.build(concepts, chunks, wiki_docs, concept_vecs=None)
    top = kg.retrieve_passages([1, 2], top_k=2, alpha=0.15, length_normalize=True)
    top_ids = [c["chunk_id"] for c in top]
    assert "chunk_2_0" in top_ids
    assert top_ids[0] == "chunk_2_0"

    mentions_map = {ch["chunk_id"]: kg.chunk_mentions[i] for i, ch in enumerate(kg.chunks)}
    assert is_bridge_chunk(chunks[1], 1, 2, mentions_map) is True
    assert is_bridge_chunk(chunks[2], 1, 2, mentions_map) is False

    rows = [{"src_id": 1, "dst_id": 2, "label": 1}]
    diag = evaluate_pair_retrieval(rows, {(1, 2): top}, kg, hub_concept_ids={3})
    assert diag["bridge_hit_rate"] == pytest.approx(1.0)
    assert diag["hub_drift_rate"] == pytest.approx(0.0)


def test_flat_retrieve_pair_v2_deduplicates_and_respects_budget() -> None:
    """V2 flat retrieval must return exactly k deduplicated chunks combining A, B, and joint."""
    chunks = [{"chunk_id": f"c{i}", "topic_id": i, "text": f"t{i}"} for i in range(6)]
    vecs = np.eye(6, dtype=np.float32)
    q_a = vecs[0]
    q_b = vecs[1]
    q_j = (vecs[2] + vecs[3]) / np.sqrt(2.0)
    res = flat_retrieve_pair_v2(0, 1, q_a, q_b, q_j, chunks, vecs, top_k=4)
    ids = [r["chunk_id"] for r in res]
    assert len(ids) == 4
    assert len(set(ids)) == 4
    assert "c0" in ids and "c1" in ids
    assert "c2" in ids and "c3" in ids
