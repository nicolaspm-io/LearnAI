"""Interactive Dark / Glass-Box Streamlit Semantic Tree Demo for LearnAI.

Run from LearnAI/:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import html
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from learnai.config import (  # noqa: E402
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    RESULTS_DIR,
    SPLITS_DIR,
)
from learnai.data import build_chunks_from_wiki_dir, load_topics  # noqa: E402
from learnai.kg import (  # noqa: E402
    ConceptHyperlinkGraph,
    ConceptPassageKG,
    build_concept_alias_patterns,
    load_wiki_docs,
    power_iteration_ppr,
)

FEATURED_TARGETS = [
    "Backpropagation",
    "Attention Models",
    "Artificial neural network",
    "Memory consolidation",
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def load_prediction_records(
    predictions_dir: Path,
) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[tuple[int, int], dict[str, Any]]]:
    """Load cached V3 and V2 prediction JSONLs if available."""
    v3_preds: dict[tuple[int, int], dict[str, Any]] = {}
    v2_preds: dict[tuple[int, int], dict[str, Any]] = {}
    if not predictions_dir.exists():
        return v3_preds, v2_preds

    for path in sorted(predictions_dir.glob("*.jsonl")):
        name = path.name
        if "_pilot_" in name:
            continue  # pilot rows duplicate dev rows; keep only full dev/test runs
        if name.startswith("V3_"):
            target = v3_preds
        elif name.startswith("V2_"):
            target = v2_preds
        else:
            continue
        for row in _load_jsonl(path):
            key = (int(row["src_id"]), int(row["dst_id"]))
            target[key] = row
    return v3_preds, v2_preds


def load_gold_positive_edges(splits_dir: Path) -> dict[tuple[int, int], dict[str, Any]]:
    """Load gold positive prerequisite edges from dev and neuro probe splits as fallback."""
    gold: dict[tuple[int, int], dict[str, Any]] = {}
    split_files = (
        "test_probe_unseen.jsonl",
        "dev.jsonl",
        "test_seen.jsonl",
        "test_unseen_concepts.jsonl",
    )
    for fname in split_files:
        for row in _load_jsonl(splits_dir / fname):
            if int(row.get("label", 0)) == 1:
                key = (int(row["src_id"]), int(row["dst_id"]))
                gold[key] = {
                    "src_id": key[0],
                    "dst_id": key[1],
                    "src_name": row.get("src_name", str(key[0])),
                    "dst_name": row.get("dst_name", str(key[1])),
                    "source": fname,
                }
    return gold


def build_candidate_graph(
    concepts: dict[int, str],
    hgraph: ConceptHyperlinkGraph,
    v3_preds: dict[tuple[int, int], dict[str, Any]],
    gold_edges: dict[tuple[int, int], dict[str, Any]],
    alpha: float = 0.15,
    include_rejected_gold: bool = False,
) -> nx.DiGraph:
    """Build candidate prerequisite DiGraph from V3 predictions (+ clearly labelled gold edges).

    Gold-positive pairs that V3 explicitly rejected are hidden by default. With
    include_rejected_gold=True they are added with V3's own p_yes as confidence and
    rejected=True so the renderer draws them dashed. The B2 display-weight fallback is used
    only for gold pairs that have no V3 prediction at all.
    """
    g = nx.DiGraph()
    for cid, name in concepts.items():
        g.add_node(cid, name=name)

    if v3_preds:
        for (u, v), rec in v3_preds.items():
            if u not in concepts or v not in concepts or u == v:
                continue
            if int(rec.get("pred", 0)) == 1:
                conf = float(rec.get("p_yes", rec.get("confidence", 0.75)))
                g.add_edge(
                    u,
                    v,
                    confidence=conf,
                    source="V3 LLM+HippoRAG",
                    rationale=str(rec.get("rationale", "")),
                    b2_score=hgraph.b2_score(u, v, alpha=alpha, normalize_global_pr=True),
                )

    # Gold edges: V3-rejected ones only on request; B2 display-weight fallback otherwise
    for (u, v), rec in gold_edges.items():
        if u not in concepts or v not in concepts or u == v:
            continue
        v3_rec = v3_preds.get((u, v))
        if v3_rec is not None:
            if include_rejected_gold and not g.has_edge(u, v):
                g.add_edge(
                    u,
                    v,
                    confidence=float(v3_rec.get("p_yes", 0.0)),
                    source=f"Gold label, V3 rejected ({rec['source']})",
                    rationale=str(v3_rec.get("rationale", "")),
                    b2_score=hgraph.b2_score(u, v, alpha=alpha, normalize_global_pr=True),
                    rejected=True,
                )
            continue
        if not g.has_edge(u, v):
            b2 = hgraph.b2_score(u, v, alpha=alpha, normalize_global_pr=True)
            # Map B2 asymmetry score smoothly into (0.55, 0.96) for visualization
            conf = float(0.55 + 0.41 / (1.0 + np.exp(-b2)))
            g.add_edge(
                u,
                v,
                confidence=conf,
                source=f"Gold label + B2 display weight ({rec['source']})",
                rationale=(
                    "Fallback edge from gold split + B2 normalized PPR asymmetry "
                    f"(score={b2:.3f}). Run run_eval.py to populate LLM rationales."
                ),
                b2_score=b2,
            )

    return g


def extract_ancestor_subgraph(
    full_graph: nx.DiGraph,
    target_id: int,
    max_depth: int = 4,
    max_nodes: int = 24,
) -> nx.DiGraph:
    """Extract a readable ancestor prerequisite subgraph rooted towards target_id."""
    if target_id not in full_graph:
        return nx.DiGraph()

    rev = full_graph.reverse(copy=False)
    visited: dict[int, int] = {target_id: 0}
    frontier = [target_id]
    for depth in range(1, max_depth + 1):
        next_frontier: list[int] = []
        for node in frontier:
            preds = sorted(
                rev.successors(node),
                key=lambda p: full_graph[p][node].get("confidence", 0.5),
                reverse=True,
            )
            for p in preds:
                if p not in visited:
                    visited[p] = depth
                    next_frontier.append(p)
                    if len(visited) >= max_nodes:
                        break
            if len(visited) >= max_nodes:
                break
        frontier = next_frontier
        if not frontier or len(visited) >= max_nodes:
            break

    sub = full_graph.subgraph(list(visited.keys())).copy()
    return sub


def break_cycles_greedy(graph: nx.DiGraph) -> tuple[nx.DiGraph, list[dict[str, Any]]]:
    """Break directed cycles by iteratively removing the lowest-confidence edge in each cycle."""
    dag = graph.copy()
    cycle_log: list[dict[str, Any]] = []

    while True:
        try:
            cycle_edges = nx.find_cycle(dag, orientation="original")
        except nx.NetworkXNoCycle:
            break

        # cycle_edges items are (u, v, direction)
        weakest = min(
            cycle_edges,
            key=lambda e: float(dag[e[0]][e[1]].get("confidence", 0.0)),
        )
        u, v = weakest[0], weakest[1]
        conf = float(dag[u][v].get("confidence", 0.0))
        u_name = dag.nodes[u].get("name", str(u))
        v_name = dag.nodes[v].get("name", str(v))
        cycle_str = " -> ".join(dag.nodes[e[0]].get("name", str(e[0])) for e in cycle_edges)
        cycle_log.append(
            {
                "src_id": u,
                "dst_id": v,
                "src_name": u_name,
                "dst_name": v_name,
                "confidence": conf,
                "cycle": f"{cycle_str} -> {dag.nodes[cycle_edges[0][0]].get('name', '')}",
            }
        )
        dag.remove_edge(u, v)

    return dag, cycle_log


def compute_topological_layers(dag: nx.DiGraph) -> dict[int, int]:
    """Assign each node a topological layer (0 = First-Principles Root, higher = closer to leaf)."""
    if dag.number_of_nodes() == 0:
        return {}
    layers: dict[int, int] = {}
    for layer_idx, gen in enumerate(nx.topological_generations(dag)):
        for node in gen:
            layers[int(node)] = layer_idx
    return layers


def compute_ready_frontier(dag: nx.DiGraph, mastered_ids: set[int]) -> set[int]:
    """Return unmastered nodes whose in-tree prerequisites are all in mastered_ids."""
    frontier: set[int] = set()
    for node in dag.nodes:
        nid = int(node)
        if nid in mastered_ids:
            continue
        prereqs = {int(p) for p in dag.predecessors(nid)}
        if prereqs.issubset(mastered_ids):
            frontier.add(nid)
    return frontier


def highlight_mentions_html(
    text: str,
    concepts: dict[int, str],
    patterns: dict[int, re.Pattern[str]],
    focus_cids: list[int],
) -> str:
    """Escape passage text and highlight concept mentions with inline HTML spans."""
    escaped = html.escape(text)
    for cid in focus_cids:
        pat = patterns.get(cid)
        if not pat:
            continue
        escaped = pat.sub(
            lambda m: (
                f'<mark style="background:rgba(56,189,248,0.22);color:#7dd3fc;'
                f'padding:0 3px;border-radius:3px;font-weight:600;">{m.group(0)}</mark>'
            ),
            escaped,
        )
    return escaped


def render_tree_svg(
    dag: nx.DiGraph,
    layers: dict[int, int],
    target_id: int,
    mastered_ids: set[int],
    frontier_ids: set[int],
    ppr_scores: dict[int, float],
    selected_edge: tuple[int, int] | None = None,
) -> str:
    """Render a self-contained dark glass-box SVG diagram of the layered semantic tree."""
    if dag.number_of_nodes() == 0:
        return (
            '<div style="padding:24px;color:#94a3b8;background:#0f172a;border-radius:12px;">'
            "No prerequisite edges found for this concept yet.</div>"
        )

    max_layer = max(layers.values(), default=0)
    by_layer: dict[int, list[int]] = {i: [] for i in range(max_layer + 1)}
    for nid, lyr in layers.items():
        by_layer[lyr].append(nid)
    for lyr in by_layer:
        by_layer[lyr].sort(key=lambda n: (0 if n == target_id else 1, dag.nodes[n].get("name", "")))

    max_per_layer = max((len(v) for v in by_layer.values()), default=1)
    width = max(780, 175 * max_per_layer + 80)
    layer_h = 115
    height = max(320, (max_layer + 1) * layer_h + 70)

    pos: dict[int, tuple[float, float]] = {}
    for lyr, nodes in by_layer.items():
        y = 55 + lyr * layer_h
        n_nodes = len(nodes)
        span = width - 120
        for idx, nid in enumerate(nodes):
            x = 60 + (span * (idx + 0.5) / max(1, n_nodes))
            pos[nid] = (x, y)

    max_ppr = max(ppr_scores.values(), default=1e-9) or 1e-9

    svg_parts: list[str] = [
        '<div style="background:radial-gradient(circle at top,#162238,#090f1d);'
        'border:1px solid rgba(148,163,184,0.2);border-radius:14px;padding:12px;overflow-x:auto;">',
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{min(height, 560)}" '
        'xmlns="http://www.w3.org/2000/svg" style="font-family:Inter,system-ui,sans-serif;">',
        "<defs>"
        '<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/></marker>'
        '<marker id="arrow-hi" viewBox="0 0 10 10" refX="9" refY="5" '
        'markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
        '<path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/></marker>'
        "</defs>",
    ]

    # Layer guide labels
    for lyr in range(max_layer + 1):
        y = 55 + lyr * layer_h
        lbl = "Layer 0 (Roots)" if lyr == 0 else f"Layer {lyr}"
        svg_parts.append(
            f'<text x="12" y="{y + 4}" fill="#475569" font-size="10" font-weight="600">{lbl}</text>'
        )

    # Edges
    for u, v, data in dag.edges(data=True):
        x1, y1 = pos[int(u)]
        x2, y2 = pos[int(v)]
        conf = float(data.get("confidence", 0.6))
        is_sel = selected_edge == (int(u), int(v))
        rejected = bool(data.get("rejected", False))
        if is_sel:
            stroke = "#38bdf8"
        elif rejected:
            stroke = "rgba(245,158,11,0.75)"
        else:
            stroke = "rgba(148,163,184,0.48)"
        sw = 3.0 if is_sel else max(1.2, 2.6 * conf)
        dash = ' stroke-dasharray="6,4"' if rejected else ""
        tag = " | gold label, V3 rejected" if rejected else ""
        marker = "url(#arrow-hi)" if is_sel else "url(#arrow)"
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        ctrl_y = mid_y - 12
        svg_parts.append(
            f'<path d="M {x1:.1f} {y1 + 20:.1f} Q {mid_x:.1f} {ctrl_y:.1f} {x2:.1f} {y2 - 22:.1f}" '
            f'fill="none" stroke="{stroke}" stroke-width="{sw:.2f}"{dash} marker-end="{marker}">'
            f"<title>{html.escape(dag.nodes[u].get('name', str(u)))} -> "
            f"{html.escape(dag.nodes[v].get('name', str(v)))} (conf={conf:.2f}{tag})</title></path>"
        )

    # Nodes
    for nid, (x, y) in pos.items():
        name = str(dag.nodes[nid].get("name", nid))
        short_name = name if len(name) <= 20 else name[:18] + ".."
        ppr = float(ppr_scores.get(nid, 0.0))
        norm_ppr = ppr / max_ppr

        if nid in mastered_ids:
            fill = "#1e293b"
            border = "#475569"
            text_col = "#64748b"
            badge = "MASTERED"
        elif nid in frontier_ids:
            fill = "rgba(16,185,129,0.18)"
            border = "#10b981"
            text_col = "#ecfdf5"
            badge = "READY NEXT"
        elif nid == target_id:
            fill = "rgba(56,189,248,0.22)"
            border = "#38bdf8"
            text_col = "#f0f9ff"
            badge = "TARGET"
        else:
            fill = "rgba(30,41,59,0.9)"
            border = f"rgba(129,140,248,{0.35 + 0.6 * norm_ppr:.2f})"
            text_col = "#e2e8f0"
            badge = f"pi={ppr:.3f}"

        box_w = 148
        box_h = 40
        svg_parts.append(
            f'<g><rect x="{x - box_w / 2:.1f}" y="{y - box_h / 2:.1f}" '
            f'width="{box_w}" height="{box_h}" rx="9" fill="{fill}" '
            f'stroke="{border}" stroke-width="1.8">'
            f"<title>{html.escape(name)} | Layer {layers[nid]} | PPR={ppr:.4f} | {badge}</title>"
            f"</rect>"
            f'<text x="{x:.1f}" y="{y - 2:.1f}" text-anchor="middle" '
            f'fill="{text_col}" font-size="11.5" font-weight="600">{html.escape(short_name)}</text>'
            f'<text x="{x:.1f}" y="{y + 13:.1f}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="9.5">{badge} | L{layers[nid]}</text></g>'
        )

    svg_parts.append("</svg></div>")
    return "".join(svg_parts)


def _fallback_v2_chunks(
    src_id: int,
    dst_id: int,
    chunks: list[dict[str, Any]],
    concepts: dict[int, str],
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Lightweight keyword-overlap V2 approximation when BGE query encoder isn't loaded."""
    terms = set(re.findall(r"[a-z0-9]+", f"{concepts[src_id]} {concepts[dst_id]}".lower()))
    scored: list[tuple[float, dict[str, Any]]] = []
    for ch in chunks:
        owner = int(ch["topic_id"])
        words = set(re.findall(r"[a-z0-9]+", str(ch["text"]).lower()))
        overlap = len(terms & words) / max(1, len(terms))
        bonus = 0.25 if owner in (src_id, dst_id) else 0.0
        scored.append((overlap + bonus, ch))
    scored.sort(key=lambda t: t[0], reverse=True)
    out: list[dict[str, Any]] = []
    for sc, ch in scored[:top_k]:
        rec = dict(ch)
        rec["lexical_score"] = float(sc / 1.25)  # overlap in [0,1] + 0.25 owner bonus -> [0,1]
        out.append(rec)
    return out


@st.cache_resource(show_spinner="Building Concept-Passage Knowledge Graph...")
def _load_kg_and_data() -> dict[str, Any]:
    topics = load_topics(RAW_DATA_DIR / "lecturebank" / "208topics.csv")
    concepts: dict[int, str] = {tid: d["topic_name"] for tid, d in topics.items()}
    wiki_docs = load_wiki_docs([RAW_DATA_DIR / "wiki", RAW_DATA_DIR / "wiki_neuro"])
    for tid, doc in wiki_docs.items():
        if tid not in concepts:
            concepts[tid] = str(doc["topic_name"])

    chunks_path = PROCESSED_DATA_DIR / "chunks.jsonl"
    if chunks_path.exists():
        chunks = _load_jsonl(chunks_path)
    else:
        chunks = build_chunks_from_wiki_dir(RAW_DATA_DIR / "wiki") + build_chunks_from_wiki_dir(
            RAW_DATA_DIR / "wiki_neuro"
        )

    kg = ConceptPassageKG.build(
        concepts=concepts,
        chunks=chunks,
        wiki_docs=wiki_docs,
        concept_vecs=None,
        synonym_threshold=None,
    )
    hgraph = ConceptHyperlinkGraph.from_wiki_docs(concepts=concepts, wiki_docs=wiki_docs)
    patterns = build_concept_alias_patterns(concepts, wiki_docs)
    v3_preds, v2_preds = load_prediction_records(RESULTS_DIR / "predictions")
    gold_edges = load_gold_positive_edges(SPLITS_DIR)

    return {
        "concepts": concepts,
        "wiki_docs": wiki_docs,
        "chunks": chunks,
        "kg": kg,
        "hgraph": hgraph,
        "patterns": patterns,
        "v3_preds": v3_preds,
        "v2_preds": v2_preds,
        "gold_edges": gold_edges,
        "chunk_by_id": {str(c["chunk_id"]): c for c in chunks},
        "mentions_by_id": {
            str(ch["chunk_id"]): sorted(kg.chunk_mentions[i]) for i, ch in enumerate(kg.chunks)
        },
    }


def _apply_dark_theme() -> None:
    st.markdown(
        """
        <style>
        .stApp { background-color: #090f1d; color: #e2e8f0; }
        .glass-card {
            background: rgba(15, 23, 42, 0.78);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 12px;
            padding: 14px 16px;
            margin-bottom: 12px;
        }
        .badge-cyan {
            display: inline-block; padding: 2px 8px; border-radius: 999px;
            background: rgba(56,189,248,0.16); color: #7dd3fc; font-size: 12px;
        }
        .badge-green {
            display: inline-block; padding: 2px 8px; border-radius: 999px;
            background: rgba(16,185,129,0.18); color: #6ee7b7; font-size: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="LearnAI — Glass-Box Semantic Tree & HippoRAG PPR",
        layout="wide",
    )
    _apply_dark_theme()

    if not (RAW_DATA_DIR / "lecturebank" / "208topics.csv").exists():
        st.error(
            "Raw data not found: LectureBank and Wikipedia text are not redistributed with this "
            "repository. Run once from the repo root: python scripts/fetch_lecturebank.py && "
            "python scripts/fetch_wikipedia.py && python scripts/fetch_neuro_probe.py"
        )
        st.stop()

    state = _load_kg_and_data()
    concepts: dict[int, str] = state["concepts"]
    kg: ConceptPassageKG = state["kg"]
    hgraph: ConceptHyperlinkGraph = state["hgraph"]
    patterns = state["patterns"]
    v3_preds = state["v3_preds"]
    v2_preds = state["v2_preds"]
    gold_edges = state["gold_edges"]

    st.title("LearnAI: Glass-Box Semantic Tree & HippoRAG PPR")
    edge_mode = (
        "Locked V3 predictions (gold edges V3 rejected: optional toggle)"
        if v3_preds
        else "Gold split edges with B2 display weights (no cached LLM predictions)"
    )
    st.caption(
        f"Dual-node KG: {kg.n_concepts} concepts, {kg.n_chunks} passages | Edge source: {edge_mode}"
    )

    name_to_id = {name: cid for cid, name in concepts.items()}
    featured_avail = [n for n in FEATURED_TARGETS if n in name_to_id]
    all_names = sorted(name_to_id.keys())

    with st.sidebar:
        st.header("Controls")
        quick = st.radio(
            "Featured Targets",
            options=featured_avail + ["Custom..."],
            index=0,
        )
        if quick != "Custom...":
            target_name = quick
        else:
            default_idx = (
                all_names.index("Backpropagation") if "Backpropagation" in all_names else 0
            )
            target_name = st.selectbox("Target Concept", all_names, index=default_idx)
        target_id = name_to_id[target_name]

        alpha = st.slider(
            "PPR Restart Rate (alpha)",
            min_value=0.05,
            max_value=0.85,
            value=0.15,
            step=0.05,
            help=(
                "High alpha = local definitions; 0.15 = multi-hop bridges; "
                "0.05 = global hub drift."
            ),
        )
        max_depth = st.slider("Tree Ancestor Depth", min_value=1, max_value=5, value=3)
        show_rejected = st.checkbox(
            "Show gold-label edges V3 rejected (dashed amber)",
            value=True,
            help="LectureBank labels these as prerequisites but the V3 judge said no; "
            "edge confidence = V3 p_yes.",
        )

    full_graph = build_candidate_graph(
        concepts, hgraph, v3_preds, gold_edges, alpha=alpha, include_rejected_gold=show_rejected
    )
    sub_graph = extract_ancestor_subgraph(full_graph, target_id, max_depth=max_depth, max_nodes=24)
    dag, cycle_log = break_cycles_greedy(sub_graph)
    layers = compute_topological_layers(dag)

    # Live PPR seeded on target + direct prerequisites
    seed_ids = [target_id] + [int(p) for p in dag.predecessors(target_id)]
    s_vec = np.zeros(kg.n_nodes, dtype=np.float64)
    valid_seeds = [cid for cid in seed_ids if cid in kg.cid_to_idx]
    for cid in valid_seeds:
        s_vec[kg.cid_to_idx[cid]] += 1.0 / max(1, len(valid_seeds))

    t0 = time.perf_counter()
    pi = power_iteration_ppr(kg.transition_T, s_vec, alpha=alpha)
    ppr_ms = (time.perf_counter() - t0) * 1000.0
    ppr_scores = {
        int(nid): float(pi[kg.cid_to_idx[int(nid)]])
        for nid in dag.nodes
        if int(nid) in kg.cid_to_idx
    }

    # Ready-to-Learn Frontier
    tree_names = sorted(str(dag.nodes[n].get("name", n)) for n in dag.nodes if int(n) != target_id)
    root_names = [
        str(dag.nodes[n].get("name", n))
        for n, lyr in layers.items()
        if lyr == 0 and int(n) != target_id
    ]
    with st.sidebar:
        st.subheader("Ready-to-Learn Frontier")
        prefill_roots = st.checkbox("Mark Layer 0 roots as known", value=True)
        default_known = root_names if prefill_roots else []
        known_names = st.multiselect(
            "Concepts I Already Know",
            options=tree_names,
            default=default_known,
        )
    mastered_ids = {name_to_id[n] for n in known_names if n in name_to_id}
    frontier_ids = compute_ready_frontier(dag, mastered_ids)

    col_tree, col_ppr = st.columns([2.2, 1.0])
    with col_tree:
        st.subheader(f"Layered Semantic Tree -> {target_name}")
        edge_list = [(int(u), int(v)) for u, v in dag.edges()]
        selected_edge: tuple[int, int] | None = None
        if edge_list:
            edge_labels = [
                f"{concepts[u]} -> {concepts[v]} (conf={dag[u][v].get('confidence', 0.0):.2f})"
                for u, v in edge_list
            ]
            chosen_idx = st.selectbox(
                "Select Edge to Inspect (V2 vs V3)",
                options=range(len(edge_list)),
                format_func=lambda i: edge_labels[i],
            )
            selected_edge = edge_list[chosen_idx]

        svg_html = render_tree_svg(
            dag,
            layers,
            target_id=target_id,
            mastered_ids=mastered_ids,
            frontier_ids=frontier_ids,
            ppr_scores=ppr_scores,
            selected_edge=selected_edge,
        )
        components.html(svg_html, height=480, scrolling=True)
        st.caption(
            "Solid arrows: V3 predicted prerequisite (width grows with p_yes). Dashed amber: "
            "LectureBank gold label that V3 rejected (toggle in sidebar)."
        )

        frontier_names = sorted(concepts[f] for f in frontier_ids if f in concepts)
        if frontier_names:
            badges = " ".join(
                f'<span class="badge-green">{html.escape(n)}</span>' for n in frontier_names
            )
            st.markdown(f"**Ready-to-Learn Next:** {badges}", unsafe_allow_html=True)

        if cycle_log:
            with st.expander(f"Cycle-Break Log ({len(cycle_log)} edge(s) removed)", expanded=True):
                for entry in cycle_log:
                    st.write(
                        f"- Removed `{entry['src_name']} -> {entry['dst_name']}` "
                        f"(confidence={entry['confidence']:.3f}) from cycle: `{entry['cycle']}`"
                    )
        else:
            st.caption("Cycle-Break Log: 0 cycles detected (clean DAG).")

    with col_ppr:
        st.subheader(f"Live Diffusion (alpha={alpha:.2f})")
        st.metric("PPR Solve Time (CPU)", f"{ppr_ms:.2f} ms")
        top_activated = sorted(
            (
                (concepts[cid], float(pi[kg.cid_to_idx[cid]]))
                for cid in concepts
                if cid in kg.cid_to_idx
            ),
            key=lambda x: x[1],
            reverse=True,
        )[:8]
        st.markdown("**Top Activated Concepts**")
        for cname, score in top_activated:
            st.progress(min(1.0, score * 4.0), text=f"{cname}: {score:.4f}")

        st.markdown("**Top-4 Seeded Passages**")
        top4_p = kg.retrieve_passages(valid_seeds, top_k=4, alpha=alpha, length_normalize=True)
        for p in top4_p:
            snippet = highlight_mentions_html(
                str(p["text"])[:260] + "...", concepts, patterns, valid_seeds
            )
            badge = f'<span class="badge-cyan">{html.escape(p["topic_name"])}</span>'
            st.markdown(
                f'<div class="glass-card">{badge} '
                f'<small>ppr={p["ppr_score"]:.4f}</small><br/><small>{snippet}</small></div>',
                unsafe_allow_html=True,
            )

    # Glass-Box V2 vs V3 Edge Inspector
    st.divider()
    st.subheader("Glass-Box Edge Inspector: V2 (Flat RAG) vs. V3 (HippoRAG PPR)")
    if selected_edge is None:
        st.info("Select a target concept with at least one prerequisite edge to inspect V2 vs V3.")
        return

    u, v = selected_edge
    edge_data = dag[u][v]
    v3_rec = v3_preds.get((u, v))
    v2_rec = v2_preds.get((u, v))

    m1, m2, m3 = st.columns(3)
    m1.metric("Edge", f"{concepts[u]} -> {concepts[v]}")
    conf_val = edge_data.get("confidence", 0.0)
    b2_val = edge_data.get("b2_score", 0.0)
    m2.metric("Confidence / B2 Score", f"{conf_val:.3f} / {b2_val:.3f}")
    m3.metric("Edge Source", str(edge_data.get("source", "Fallback")))

    if v3_rec or v2_rec:
        r_v2, r_v3 = st.columns(2)
        with r_v2:
            st.markdown(f"**V2 Prediction:** `{v2_rec.get('pred') if v2_rec else 'N/A'}`")
            v2_rat = (
                v2_rec.get("rationale", "No V2 rationale cached.")
                if v2_rec
                else "No V2 prediction cached."
            )
            st.write(v2_rat)
        with r_v3:
            st.markdown(f"**V3 Prediction:** `{v3_rec.get('pred') if v3_rec else 'N/A'}`")
            v3_rat = (
                v3_rec.get("rationale", "No V3 rationale cached.")
                if v3_rec
                else "No V3 prediction cached."
            )
            st.write(v3_rat)
    else:
        st.info(edge_data.get("rationale", "Using B2 + Gold fallback."))

    chunk_by_id: dict[str, dict[str, Any]] = state["chunk_by_id"]
    mentions_by_id: dict[str, list[int]] = state["mentions_by_id"]

    def _cached_chunks(rec: dict[str, Any] | None) -> list[dict[str, Any]]:
        if not rec:
            return []
        return [chunk_by_id[c] for c in rec.get("chunk_ids", []) if c in chunk_by_id]

    v2_chunks = _cached_chunks(v2_rec)
    v3_chunks = _cached_chunks(v3_rec)
    v2_label = "Exact passages the V2 judge saw (locked run)"
    v3_label = "Exact passages the V3 judge saw (locked run, alpha=0.15, beta=0.5)"
    if not v2_chunks:
        v2_chunks = _fallback_v2_chunks(u, v, state["chunks"], concepts, top_k=4)
        v2_label = "Lexical-overlap fallback (NOT the evaluated dense V2 retriever)"
    if not v3_chunks:
        v3_chunks = kg.retrieve_passages([u, v], top_k=4, alpha=alpha, length_normalize=True)
        v3_label = f"Live concept-seeded PPR (alpha={alpha:.2f}; no dense seeding)"

    col_v2, col_v3 = st.columns(2)
    with col_v2:
        st.markdown("#### V2 Flat RAG")
        st.caption(v2_label)
        for ch in v2_chunks:
            body = highlight_mentions_html(
                str(ch["text"])[:420] + "...", concepts, patterns, [u, v]
            )
            score = f" | lexical={ch['lexical_score']:.2f}" if "lexical_score" in ch else ""
            st.markdown(
                f'<div class="glass-card"><b>{html.escape(str(ch["topic_name"]))}</b> '
                f'<small>({html.escape(str(ch["chunk_id"]))}{score})</small>'
                f"<p style='font-size:13px;margin-top:6px;'>{body}</p></div>",
                unsafe_allow_html=True,
            )

    with col_v3:
        st.markdown("#### V3 HippoRAG 2")
        st.caption(v3_label)
        for ch in v3_chunks:
            body = highlight_mentions_html(
                str(ch["text"])[:420] + "...", concepts, patterns, [u, v]
            )
            mentioned = ch.get("mentioned_cids", mentions_by_id.get(str(ch["chunk_id"]), []))
            mentioned_names = [concepts[m] for m in mentioned if m in concepts]
            mentions_str = ", ".join(mentioned_names[:5]) if mentioned_names else "None"
            ppr = f" | ppr={ch['ppr_score']:.4f}" if "ppr_score" in ch else ""
            st.markdown(
                f'<div class="glass-card"><b>{html.escape(str(ch["topic_name"]))}</b> '
                f'<small>({html.escape(str(ch["chunk_id"]))}{ppr})</small><br/>'
                f'<small style="color:#7dd3fc;">Mentions: {html.escape(mentions_str)}</small>'
                f"<p style='font-size:13px;margin-top:6px;'>{body}</p></div>",
                unsafe_allow_html=True,
            )

if __name__ == "__main__":
    main()
