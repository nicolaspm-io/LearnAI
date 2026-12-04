"""Dual-node Concept-Passage Knowledge Graph, Personalized PageRank, and B2 baseline.

Design fixes from methodological audit:
1. Mention edges between passages and concepts are UNDIRECTED (p <-> c) so PPR walks
   seeded at {A, B} can reach bridge passages in B's article that mention A (and vice versa).
2. Passage ranking applies article-length / degree normalization so 1-chunk stub articles
   do not dominate over long foundational articles.
3. B2 (pure graph PPR asymmetry) supports global-PageRank normalization
   score(A -> B) = pi_B(A)/PR(A) - pi_A(B)/PR(B) so it is not merely a global in-degree prior.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from learnai.metrics import compute_classification_metrics, tune_threshold_f1


def build_concept_alias_patterns(
    concepts: dict[int, str],
    wiki_docs: dict[int, dict[str, Any]],
) -> dict[int, re.Pattern[str]]:
    """Compile case-insensitive word-boundary regexes for each concept and its wiki title."""
    patterns: dict[int, re.Pattern[str]] = {}
    for cid, name in concepts.items():
        aliases = {name.strip()}
        doc = wiki_docs.get(cid)
        if doc:
            rt = str(doc.get("resolved_title", "")).strip()
            if rt:
                aliases.add(rt)
                # Strip parenthetical disambiguator, e.g. "Attention (machine learning)"
                base = re.sub(r"\s*\([^)]*\)\s*$", "", rt).strip()
                if len(base) >= 4:
                    aliases.add(base)
        # Filter ultra-short ambiguous aliases (<3 chars) unless it's the only name
        clean_aliases = sorted(
            (a for a in aliases if len(a) >= 3),
            key=len,
            reverse=True,
        ) or [name.strip()]
        escaped = "|".join(re.escape(a) for a in clean_aliases)
        patterns[cid] = re.compile(rf"(?i)(?<!\w)(?:{escaped})(?!\w)")
    return patterns


def load_wiki_docs(wiki_dirs: list[Path]) -> dict[int, dict[str, Any]]:
    """Load Wikipedia JSON records keyed by integer topic_id from one or more directories."""
    docs: dict[int, dict[str, Any]] = {}
    for d in wiki_dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.json")):
            if not p.stem.isdigit():
                continue
            doc = json.loads(p.read_text(encoding="utf-8"))
            docs[int(doc["topic_id"])] = doc
    return docs


def power_iteration_ppr(
    transition_T: sparse.csr_matrix,
    personalization: np.ndarray,
    alpha: float = 0.15,
    tol: float = 1e-8,
    max_iter: int = 100,
) -> np.ndarray:
    """Solve pi = (1 - alpha) * P^T * pi + alpha * s via sparse power iteration.

    Args:
        transition_T: Column-stochastic transpose P^T of row-stochastic transition matrix P.
        personalization: L1-normalized teleportation vector s (shape: [N]).
        alpha: Restart probability in (0, 1).
    """
    s = np.asarray(personalization, dtype=np.float64)
    s_sum = float(np.sum(s))
    if s_sum <= 0.0:
        raise ValueError("Personalization vector must have positive L1 norm.")
    s = s / s_sum

    # Handle dangling nodes (columns of P^T with sum 0) by teleporting residual mass back to s
    col_sums = np.asarray(transition_T.sum(axis=0)).ravel()
    dangling = col_sums == 0.0

    pi = s.copy()
    for _ in range(max_iter):
        dangling_mass = float(np.sum(pi[dangling])) if np.any(dangling) else 0.0
        pi_next = (1.0 - alpha) * (transition_T @ pi + dangling_mass * s) + alpha * s
        if float(np.linalg.norm(pi_next - pi, ord=1)) < tol:
            return pi_next
        pi = pi_next
    return pi


def _row_normalize_to_transpose(adj: sparse.csr_matrix) -> sparse.csr_matrix:
    """Convert weighted adjacency A to P^T where P = D^{-1} A."""
    row_sums = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.zeros_like(row_sums, dtype=np.float64)
    nz = row_sums > 0
    inv_deg[nz] = 1.0 / row_sums[nz]
    p_mat = sparse.diags(inv_deg) @ adj
    return p_mat.T.tocsr()


class ConceptHyperlinkGraph:
    """Directed concept-only Wikipedia hyperlink graph for B2 (Pure Directed PPR)."""

    def __init__(
        self,
        concept_ids: list[int],
        adj_directed: sparse.csr_matrix,
    ) -> None:
        self.concept_ids = list(concept_ids)
        self.cid_to_idx = {cid: i for i, cid in enumerate(self.concept_ids)}
        self.n_concepts = len(self.concept_ids)
        self.adj = adj_directed.tocsr()
        self.transition_T = _row_normalize_to_transpose(self.adj)
        self._ppr_cache: dict[tuple[int, float], np.ndarray] = {}
        self._global_pr_cache: dict[float, np.ndarray] = {}

    @classmethod
    def from_wiki_docs(
        cls,
        concepts: dict[int, str],
        wiki_docs: dict[int, dict[str, Any]],
        concept_vecs: dict[int, np.ndarray] | None = None,
        synonym_threshold: float | None = None,
        synonym_weight: float = 0.25,
    ) -> "ConceptHyperlinkGraph":
        """Build directed concept graph where edge (B -> A) means B's Wikipedia page links to A."""
        cids = sorted(concepts.keys())
        cid_to_idx = {cid: i for i, cid in enumerate(cids)}
        n = len(cids)

        title_to_cids: dict[str, list[int]] = {}
        for cid in cids:
            doc = wiki_docs.get(cid)
            if doc and doc.get("resolved_title"):
                title_to_cids.setdefault(str(doc["resolved_title"]), []).append(cid)

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []

        for src_cid in cids:
            doc = wiki_docs.get(src_cid)
            if not doc:
                continue
            src_i = cid_to_idx[src_cid]
            seen_dst: set[int] = set()
            for link_title in doc.get("internal_links", []):
                for dst_cid in title_to_cids.get(str(link_title), []):
                    if dst_cid != src_cid and dst_cid not in seen_dst:
                        seen_dst.add(dst_cid)
                        rows.append(src_i)
                        cols.append(cid_to_idx[dst_cid])
                        vals.append(1.0)

        # Optional undirected synonymy shortcut edges
        if concept_vecs is not None and synonym_threshold is not None:
            present_cids = [cid for cid in cids if cid in concept_vecs]
            if present_cids:
                mat = np.vstack([concept_vecs[cid] for cid in present_cids])
                sim = mat @ mat.T
                np.fill_diagonal(sim, -1.0)
                ii, jj = np.where(sim >= synonym_threshold)
                for a_pos, b_pos in zip(ii.tolist(), jj.tolist()):
                    rows.append(cid_to_idx[present_cids[a_pos]])
                    cols.append(cid_to_idx[present_cids[b_pos]])
                    vals.append(float(synonym_weight))

        adj = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
        return cls(cids, adj)

    def global_pagerank(self, alpha: float = 0.15) -> np.ndarray:
        """Compute global uniform-teleport PageRank PR(c) for hub normalization."""
        if alpha not in self._global_pr_cache:
            uniform = np.full(self.n_concepts, 1.0 / self.n_concepts, dtype=np.float64)
            self._global_pr_cache[alpha] = power_iteration_ppr(
                self.transition_T, uniform, alpha=alpha
            )
        return self._global_pr_cache[alpha]

    def ppr_from_concept(self, concept_id: int, alpha: float = 0.15) -> np.ndarray:
        """Compute PPR distribution seeded at a single concept node."""
        key = (concept_id, alpha)
        if key not in self._ppr_cache:
            s = np.zeros(self.n_concepts, dtype=np.float64)
            s[self.cid_to_idx[concept_id]] = 1.0
            self._ppr_cache[key] = power_iteration_ppr(self.transition_T, s, alpha=alpha)
        return self._ppr_cache[key]

    def b2_score(
        self,
        src_id: int,
        dst_id: int,
        alpha: float = 0.15,
        normalize_global_pr: bool = True,
    ) -> float:
        """Compute directional PPR asymmetry score for (A=src_id -> B=dst_id).

        If normalize_global_pr=True (recommended):
            score(A -> B) = pi_B(A) / PR(A) - pi_A(B) / PR(B)
        Else:
            score(A -> B) = pi_B(A) - pi_A(B)
        """
        if src_id not in self.cid_to_idx or dst_id not in self.cid_to_idx:
            return 0.0
        idx_a = self.cid_to_idx[src_id]
        idx_b = self.cid_to_idx[dst_id]
        pi_b = self.ppr_from_concept(dst_id, alpha=alpha)
        pi_a = self.ppr_from_concept(src_id, alpha=alpha)
        if normalize_global_pr:
            pr = self.global_pagerank(alpha=alpha)
            eps = 1e-12
            return float(pi_b[idx_a] / (pr[idx_a] + eps) - pi_a[idx_b] / (pr[idx_b] + eps))
        return float(pi_b[idx_a] - pi_a[idx_b])

    def score_rows(
        self,
        rows: list[dict[str, Any]],
        alpha: float = 0.15,
        normalize_global_pr: bool = True,
    ) -> np.ndarray:
        """Score a list of pair rows with B2."""
        return np.array(
            [
                self.b2_score(
                    int(r["src_id"]),
                    int(r["dst_id"]),
                    alpha=alpha,
                    normalize_global_pr=normalize_global_pr,
                )
                for r in rows
            ],
            dtype=np.float64,
        )


def tune_b2_on_dev(
    graph: ConceptHyperlinkGraph,
    dev_rows: list[dict[str, Any]],
    alpha_grid: tuple[float, ...] = (0.15, 0.50),
    normalize_global_pr: bool = True,
) -> tuple[float, float, dict[str, Any], np.ndarray]:
    """Tune B2 restart rate alpha and decision threshold on dev F1."""
    y_dev = np.array([int(r["label"]) for r in dev_rows], dtype=int)
    best_alpha = alpha_grid[0]
    best_tau = 0.0
    best_f1 = -1.0
    best_scores = np.zeros(len(dev_rows), dtype=np.float64)

    for alpha in alpha_grid:
        scores = graph.score_rows(dev_rows, alpha=alpha, normalize_global_pr=normalize_global_pr)
        tau, f1 = tune_threshold_f1(y_dev, scores)
        if f1 > best_f1:
            best_f1 = f1
            best_alpha = alpha
            best_tau = tau
            best_scores = scores

    preds = (best_scores >= best_tau).astype(int)
    metrics = compute_classification_metrics(y_dev, preds, best_scores)
    return best_alpha, best_tau, metrics, best_scores


class ConceptPassageKG:
    """Dual-node HippoRAG Concept-Passage graph G = (V_C U V_P, E).

    Nodes:
        0 .. n_concepts - 1             : Concept nodes V_C
        n_concepts .. n_concepts+n_p-1  : Passage (chunk) nodes V_P

    Edges (all undirected for bidirectional bridge reachability):
        1. Membership (c <-> p): chunk belongs to concept's Wikipedia article.
        2. Mention (p <-> c): chunk text explicitly mentions concept c (alias match).
        3. Optional Synonymy (c_i <-> c_j): concept cosine similarity >= tau_syn.
    """

    def __init__(
        self,
        concept_ids: list[int],
        chunks: list[dict[str, Any]],
        adj: sparse.csr_matrix,
        chunk_mentions: list[set[int]],
    ) -> None:
        self.concept_ids = list(concept_ids)
        self.cid_to_idx = {cid: i for i, cid in enumerate(self.concept_ids)}
        self.chunks = chunks
        self.n_concepts = len(self.concept_ids)
        self.n_chunks = len(chunks)
        self.n_nodes = self.n_concepts + self.n_chunks
        self.adj = adj.tocsr()
        self.transition_T = _row_normalize_to_transpose(self.adj)
        self.chunk_mentions = chunk_mentions

        # Count chunks per concept for article-length normalization
        self.chunks_per_concept: dict[int, int] = {}
        for ch in chunks:
            tid = int(ch["topic_id"])
            self.chunks_per_concept[tid] = self.chunks_per_concept.get(tid, 0) + 1
        self.passage_length_norm = np.array(
            [np.sqrt(max(1, self.chunks_per_concept[int(ch["topic_id"])])) for ch in chunks],
            dtype=np.float64,
        )

    @classmethod
    def build(
        cls,
        concepts: dict[int, str],
        chunks: list[dict[str, Any]],
        wiki_docs: dict[int, dict[str, Any]],
        concept_vecs: dict[int, np.ndarray] | None = None,
        synonym_threshold: float | None = 0.80,
        membership_weight: float = 1.0,
        mention_weight: float = 1.0,
        synonym_weight: float = 0.5,
    ) -> "ConceptPassageKG":
        """Build undirected Concept-Passage graph with alias-matched chunk mentions."""
        cids = sorted(concepts.keys())
        cid_to_idx = {cid: i for i, cid in enumerate(cids)}
        n_c = len(cids)
        n_p = len(chunks)
        n_tot = n_c + n_p

        patterns = build_concept_alias_patterns(concepts, wiki_docs)
        # Pre-compute which concepts each article links to (for fast candidate filtering)
        title_to_cids: dict[str, list[int]] = {}
        for cid in cids:
            doc = wiki_docs.get(cid)
            if doc and doc.get("resolved_title"):
                title_to_cids.setdefault(str(doc["resolved_title"]), []).append(cid)

        article_linked_cids: dict[int, set[int]] = {}
        for cid in cids:
            doc = wiki_docs.get(cid)
            linked: set[int] = set()
            if doc:
                for lnk in doc.get("internal_links", []):
                    for dst in title_to_cids.get(str(lnk), []):
                        if dst != cid:
                            linked.add(dst)
            article_linked_cids[cid] = linked

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        chunk_mentions: list[set[int]] = []

        for p_idx, ch in enumerate(chunks):
            p_node = n_c + p_idx
            owner_cid = int(ch["topic_id"])
            text = str(ch["text"])

            # 1. Undirected membership edge (owner_cid <-> p_node)
            if owner_cid in cid_to_idx:
                c_node = cid_to_idx[owner_cid]
                rows.extend([c_node, p_node])
                cols.extend([p_node, c_node])
                vals.extend([membership_weight, membership_weight])

            # 2. Undirected mention edges (p_node <-> mentioned_cid)
            # Match against concepts linked by this article (fast & high-precision) plus
            # exact matches across all concepts if the article has few/no links.
            mentioned: set[int] = set()
            candidates = article_linked_cids.get(owner_cid, set()) or set(cids)
            for cand_cid in candidates:
                if cand_cid == owner_cid or cand_cid not in cid_to_idx:
                    continue
                if patterns[cand_cid].search(text):
                    mentioned.add(cand_cid)
                    m_node = cid_to_idx[cand_cid]
                    rows.extend([p_node, m_node])
                    cols.extend([m_node, p_node])
                    vals.extend([mention_weight, mention_weight])
            chunk_mentions.append(mentioned)

        # 3. Optional undirected synonymy edges between concepts
        if concept_vecs is not None and synonym_threshold is not None:
            present = [cid for cid in cids if cid in concept_vecs]
            if present:
                mat = np.vstack([concept_vecs[cid] for cid in present])
                sim = mat @ mat.T
                np.fill_diagonal(sim, -1.0)
                ii, jj = np.where(sim >= synonym_threshold)
                for a_pos, b_pos in zip(ii.tolist(), jj.tolist()):
                    rows.append(cid_to_idx[present[a_pos]])
                    cols.append(cid_to_idx[present[b_pos]])
                    vals.append(float(synonym_weight))

        adj = sparse.csr_matrix((vals, (rows, cols)), shape=(n_tot, n_tot), dtype=np.float64)
        return cls(cids, chunks, adj, chunk_mentions)

    def retrieve_passages(
        self,
        seed_concept_ids: list[int],
        top_k: int = 4,
        alpha: float = 0.15,
        length_normalize: bool = True,
        max_per_article: int | None = 2,
        dense_passage_scores: np.ndarray | None = None,
        beta: float = 0.5,
    ) -> list[dict[str, Any]]:
        """Run HippoRAG 2 hybrid PPR seeded on concepts + optional dense passages.

        Teleportation vector:
            s = beta * s_concept + (1 - beta) * s_dense  (when dense_passage_scores is given)
        Note: alpha=1.0, beta=0.0 reduces to a dense lookup on the joint query only
        (top max(8, 2k) passages, then sqrt-length normalisation and the per-article
        cap). That is close to, but not the same as, Flat Vector RAG (V2), which also
        issues separate A and B queries.
        """
        valid_seeds = [cid for cid in seed_concept_ids if cid in self.cid_to_idx]
        if not valid_seeds and dense_passage_scores is None:
            return []

        s_concept = np.zeros(self.n_nodes, dtype=np.float64)
        for cid in valid_seeds:
            s_concept[self.cid_to_idx[cid]] += 1.0 / len(valid_seeds)

        if dense_passage_scores is not None and len(dense_passage_scores) == self.n_chunks:
            s_dense = np.zeros(self.n_nodes, dtype=np.float64)
            # Keep positive top-2*k dense passage affinities to avoid noisy long-tail seeding
            pos_dense = np.maximum(0.0, np.asarray(dense_passage_scores, dtype=np.float64))
            top_m = min(max(8, 2 * top_k), self.n_chunks)
            top_idx = np.argpartition(-pos_dense, top_m - 1)[:top_m]
            dense_weights = pos_dense[top_idx]
            w_sum = float(np.sum(dense_weights))
            if w_sum > 0.0:
                s_dense[self.n_concepts + top_idx] = dense_weights / w_sum
                s = beta * s_concept + (1.0 - beta) * s_dense
            else:
                s = s_concept
        else:
            s = s_concept

        pi = power_iteration_ppr(self.transition_T, s, alpha=alpha)
        p_scores = pi[self.n_concepts :].copy()
        if length_normalize:
            p_scores = p_scores * self.passage_length_norm

        order = np.argsort(-p_scores)
        results: list[dict[str, Any]] = []
        per_article: dict[int, int] = {}
        for p_idx in order:
            idx = int(p_idx)
            ch = self.chunks[idx]
            owner = int(ch["topic_id"])
            if max_per_article is not None and per_article.get(owner, 0) >= max_per_article:
                continue
            per_article[owner] = per_article.get(owner, 0) + 1
            rec = dict(ch)
            rec["ppr_score"] = float(p_scores[idx])
            rec["raw_ppr"] = float(pi[self.n_concepts + idx])
            rec["mentioned_cids"] = sorted(self.chunk_mentions[idx])
            results.append(rec)
            if len(results) == top_k:
                break
        return results
