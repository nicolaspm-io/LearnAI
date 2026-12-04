> **Historical planning document (superseded).** Numbers and plans below predate the locked test run and the 4 Dec 2026 audits. For current results see `README.md` and `results/`.

# LearnAI — True Parallel Two-Agent Execution & GitHub Plan

**Target Deadlines:**
- **Submission 1 (Fri, 4 Dec 2026, 20:00):** One `.zip` containing commented Python code, README + reproducibility instructions, **2,000-word Technical Report** (solo allowance; excl. refs, equations, tables, appendices), **500-word Individual Technical Note**, and `results/` appendix.
- **Submission 2 (Sun, 6 Dec 2026, 20:00):** **15-minute Presentation Slides** (+ 10 min Q&A) + **Live Demonstration** of the interactive Brain/Hippocampus & Aristotle First-Principles Tree app.

---

## 1. Zero-Blocking Parallel Architecture (Both Agents Start Together, Never Wait!)

Instead of waiting on each other between waves, **Agent A** and **Agent B** run **100% simultaneously from Minute 0 to Final Merge**, decoupled by a frozen **JSON/CSV Data Contract** (Section 3):

```mermaid
flowchart LR
    START(("Minute 0<br/>Both Branches Created"))

    subgraph A["AGENT A · feat/agent-a-experiments (Non-Stop)"]
        A1["1. Fetch LectureBank + Wiki<br/>Freeze Seen + 20 Unseen + Probe Splits"]
        A2["2. Embeddings + B0 + B1<br/>HippoRAG KG + PPR + B2<br/>Retrieval Eval + Google Scaling CSV<br/>Export demo_graph_payload.json"]
        A3["3. LLM Judge V1/V2/V3 + Cache<br/>Prompt-Injection Security Test<br/>50-Pair Pilot -> Dev -> LOCKED TEST RUN<br/>Export predictions/*.jsonl + 60 Errors"]
        A1 --> A2 --> A3
    end

    subgraph B["AGENT B · feat/agent-b-demo-report (Non-Stop in Parallel!)"]
        B1["1. Update Spec/Guide (Aristotle + Enterprise)<br/>Build metrics.py, stats.py, graph.py<br/>Build evaluate_predictions.py + Mock Fixtures"]
        B2["2. Build Full 2-Tab Streamlit App<br/>(Tab 1: Brain/Hippocampus alpha Explorer<br/>Tab 2: Aristotle Tree on MA439 Notes)<br/>Build make_figures.py (All 5 Plots on Fixtures)"]
        B3["3. Build Report Scaffold + Word Counter<br/>Draft Sections 2, 3, 4, 5, 8 + 500w Note Draft<br/>Build 15-Min Slide Deck Template"]
        B1 --> B2 --> B3
    end

    MERGE(("SINGLE INTEGRATION MERGE<br/>Merge Both PRs -> main"))
    FINAL["Run evaluate_predictions.py + make_figures.py<br/>Hand-code 60 Errors + 10-Card Audit<br/>Fill Sections 1, 6, 7, 9 (<=2,000w) -> PDF + .zip"]

    START --> A1
    START --> B1
    A3 --> MERGE
    B3 --> MERGE
    MERGE --> FINAL
```

**Why there is ZERO waiting:**
- **Agent A never waits for Agent B:** Agent A uses a tiny self-contained dev-F1 helper to pick thresholds/$\alpha$ and outputs raw prediction JSONLs (`results/predictions/*.jsonl`). Official metrics, 95% CIs, and McNemar tests are computed automatically at merge time by Agent B's `scripts/evaluate_predictions.py`.
- **Agent B never waits for Agent A:** Agent B creates a tiny `tests/fixtures/mock_contract_data.py` matching Section 3's exact JSON/CSV schemas, builds and visually tests the **entire** two-tab Streamlit app, all 5 plots, `metrics.py`, `stats.py`, `graph.py`, and 70% of the report prose while Agent A is still downloading Wikipedia and running LLM calls!

---

## 2. GitHub Two-Branch Setup (`git worktree`)

Run once from inside `LearnAI/` so each agent has its own isolated directory and GitHub branch (zero collisions):

```bash
# 1) Push planning docs to main first
git add docs/PHILOSOPHICAL_FOUNDATIONS.md docs/TWO_AGENT_EXECUTION_PLAN.md
git commit -m "docs: add philosophical foundations and parallel two-agent plan"
git push origin main

# 2) Agent A works in LearnAI/ on feat/agent-a-experiments
git checkout -b feat/agent-a-experiments
git push -u origin feat/agent-a-experiments

# 3) Agent B works simultaneously in LearnAI-agent-b/ on feat/agent-b-demo-report
git worktree add ../LearnAI-agent-b -b feat/agent-b-demo-report
cd ../LearnAI-agent-b
git push -u origin feat/agent-b-demo-report
```

**GitHub Hygiene Rules (Both Agents):**
1. **Strict File Ownership:** Never edit a file belonging to the other agent (table below).
2. **Push After Every Milestone:** Run `ruff check src tests && pytest` (matches `.github/workflows/ci.yml`), commit cleanly, and `git push` to your branch so GitHub continuously tracks both tracks in parallel.
3. **Never Commit Secrets or Raw/Copyrighted Data:** `.env`, `data/raw/`, `data/private/`, `data/processed/`, `.cache/` stay strictly gitignored.
4. **Single Clean Merge:** Open PR #1 (`feat/agent-a-experiments` → `main`) and PR #2 (`feat/agent-b-demo-report` → `main`) on GitHub—zero merge conflicts because their file sets are 100% disjoint!

---

## 3. Strict File Ownership Matrix (100% Disjoint)

| Agent A (`feat/agent-a-experiments`) | Agent B (`feat/agent-b-demo-report`) |
|---|---|
| `scripts/fetch_lecturebank.py` | `src/learnai/metrics.py` |
| `scripts/fetch_wikipedia.py` | `src/learnai/stats.py` |
| `scripts/make_splits.py` | `src/learnai/graph.py` |
| `scripts/run_baselines.py` | `src/learnai/plotting.py` |
| `scripts/benchmark_scaling.py` | `scripts/evaluate_predictions.py` |
| `scripts/run_llm_eval.py` | `scripts/make_figures.py` |
| `src/learnai/data.py` | `scripts/count_report_words.py` |
| `src/learnai/embeddings.py` | `scripts/build_demo_cache.py` |
| `src/learnai/baselines.py` (`B0`, `B1`) | `app/streamlit_app.py` |
| `src/learnai/kg.py` (KG + PPR + `B2`) | `report/sections/01_*.md` … `09_*.md` |
| `src/learnai/retrieval.py` | `report/LearnAI_Report.tex` & `report/individual_note_500w.md` |
| `src/learnai/llm.py` (`V1`, `V2`, `V3` + cache) | `slides/` |
| `data/splits/*.jsonl`, `data/splits/manifest.json` | `tests/fixtures/mock_contract_data.py` |
| `results/predictions/*.jsonl`, `results/retrieval_metrics.json` | `tests/test_metrics.py`, `tests/test_stats.py`, `tests/test_graph.py` |
| `results/scaling_benchmark.csv`, `results/demo_graph_payload.json` | `results/figures/*.png`, `results/summary.csv`, `results/significance.json` |
| `results/error_sample_60.csv`, `results/test_runs.log` | `README.md`, `PROJECT_SPEC.md`, `GUIDE.md` |
| `tests/test_splits.py`, `tests/test_ppr.py`, `tests/test_security.py` | `notes/02_metrics.md`, `notes/07_errors_risks.md`, `notes/08_demo.md` |
| `notes/01_data.md`, `notes/03_b1.md`, `notes/04_hipporag.md`, `notes/05_llm_dev.md`, `notes/06_results.md` | — |

---

## 4. Frozen Shared Data Contracts (What Connects Track A → Track B at Merge)

### Contract 1 — Split JSONL (`data/splits/{train,dev,test_seen,test_unseen_concepts,test_probe_unseen}.jsonl`)
```json
{
  "pair_id": "LB_000142",
  "src_id": 105,
  "dst_id": 42,
  "src_name": "Probability Theory",
  "dst_name": "Hidden Markov Model",
  "label": 1,
  "kind": "pos",
  "unseen_concepts": 0
}
```

### Contract 2 — Predictions JSONL (`results/predictions/<method>_<split>.jsonl`)
Methods: `B0`, `B1`, `B2`, `V1`, `V2`, `V3` · Splits: `dev`, `test_seen`, `test_unseen_concepts`, `test_probe_unseen`.
```json
{
  "pair_id": "LB_000142",
  "src_name": "Probability Theory",
  "dst_name": "Hidden Markov Model",
  "label": 1,
  "kind": "pos",
  "pred": 1,
  "score": 0.85,
  "rationale": "Probability distributions underpin HMM transition and emission probabilities [chunk_105_0, chunk_42_1].",
  "cited_chunk_ids": ["chunk_105_0", "chunk_42_1"],
  "retrieved_chunk_ids": ["chunk_105_0", "chunk_42_1", "chunk_42_2", "chunk_12_0"],
  "tokens_in": 910,
  "tokens_out": 74,
  "cost_gbp": 0.00018,
  "latency_ms": 620.4
}
```

### Contract 3 — Standalone Retrieval JSON (`results/retrieval_metrics.json`)
```json
{
  "flat": {"recall_at_1": 0.72, "recall_at_3": 0.86, "recall_at_5": 0.91, "mrr": 0.80, "bridge_hit_rate": 0.34, "hub_drift_rate": 0.08},
  "ppr_by_alpha": {
    "0.15": {"recall_at_1": 0.68, "recall_at_3": 0.84, "recall_at_5": 0.90, "mrr": 0.77, "bridge_hit_rate": 0.62, "hub_drift_rate": 0.24},
    "0.30": {"recall_at_1": 0.74, "recall_at_3": 0.88, "recall_at_5": 0.93, "mrr": 0.81, "bridge_hit_rate": 0.55, "hub_drift_rate": 0.12},
    "0.50": {"recall_at_1": 0.75, "recall_at_3": 0.87, "recall_at_5": 0.92, "mrr": 0.81, "bridge_hit_rate": 0.44, "hub_drift_rate": 0.09}
  }
}
```

### Contract 4 — Google-Scale PPR Benchmark CSV (`results/scaling_benchmark.csv`)
Columns: `num_nodes,num_edges,alpha,iterations,ppr_latency_ms,memory_mb`

### Contract 5 — Tab 1 Brain/Hippocampus Demo Payload (`results/demo_graph_payload.json`)
```json
{
  "nodes": [{"id": 105, "name": "Probability Theory", "in_degree": 34, "out_degree": 4, "layer_est": 0, "x": 0.12, "y": -0.05}],
  "edges": [{"src": 42, "dst": 105, "weight": 1.0, "type": "hyperlink"}],
  "sample_pairs": [
    {
      "src_id": 105, "dst_id": 42, "label": 1, "tag": "True Prerequisite",
      "flat_top_nodes": [105, 42],
      "ppr_scores_by_alpha": {"0.15": {"105": 0.19, "42": 0.17}, "0.30": {}, "0.50": {}}
    }
  ]
}
```

### Contract 6 — 60-Error Audit CSV (`results/error_sample_60.csv`)
Columns: `pair_id,src_name,dst_name,label,kind,unseen_concepts,v1_pred,v2_pred,v3_pred,v2_rationale,v3_rationale,v3_chunks,error_category,notes`

---

## 5. Parallel Task Lists (Start Both Tracks Right Now)

### Track A — Agent A (`feat/agent-a-experiments`)
1. `A1` **Data & Dual Splits:** Build `fetch_lecturebank.py` (NLP + Biology probe), `fetch_wikipedia.py` (text + internal hyperlinks), `data.py`, `make_splits.py` (`seed=439`, 20 strictly held-out unseen concepts), and `tests/test_splits.py`. Push commit #1.
2. `A2` **Embeddings, Baselines & HippoRAG KG:** Build `embeddings.py` (`bge-small`), `baselines.py` (`B0`, `B1`), `kg.py` (Concept–Passage graph + PPR + `B2`), `tests/test_ppr.py`, `retrieval.py` (Flat vs. PPR diagnostics across $\alpha \in \{0.15, 0.30, 0.50\}$), `run_baselines.py`, and `benchmark_scaling.py` ($2\text{k} \to 1\text{M}$ nodes). Export `results/scaling_benchmark.csv`, `results/retrieval_metrics.json`, `results/demo_graph_payload.json`, and `B0/B1/B2` predictions. Push commit #2.
3. `A3` **LLM Judge & Security Test:** Build `llm.py` (`V1`, `V2`, `V3`, Pydantic schema, prompt-injection delimiters, disk cache, £10 hard spend cap) + `tests/test_security.py`. Run 50-pair dev pilot → confirm projected cost < £10 → tune on `dev`. Push commit #3.
4. `A4` **Locked Test Run:** Freeze config, run `run_llm_eval.py --split test` **once** across `test_seen`, `test_unseen_concepts`, and `test_probe_unseen`. Write `results/predictions/*.jsonl`, `results/error_sample_60.csv`, and `results/test_runs.log`. Push commit #4 & open PR #1.

### Track B — Agent B (`feat/agent-b-demo-report`) — *Simultaneous!*
1. `B1` **Spec, Metrics, Stats & Graph Core:** Update `PROJECT_SPEC.md` & `GUIDE.md` (Aristotle *archai*, enterprise non-parametric AI, 2,000w/15m solo format). Build & unit-test `metrics.py`, `stats.py` (bootstrap CIs, McNemar, Bayes 2.2% adjustment), `graph.py` (PyMuPDF chunker, cycle breaker, topological layers), `scripts/evaluate_predictions.py`, and `tests/fixtures/mock_contract_data.py`. Push commit #1.
2. `B2` **Two-Tab Interactive Demo & All 5 Figures (Tested on Fixtures First):**
   - Build `app/streamlit_app.py`: **Tab 1** glowing core-to-cortex **"Hippocampus" Brain-Activation Explorer** (Flat spotlight vs. HippoRAG PPR live $\alpha$ slider); **Tab 2** **Aristotle's First-Principles Tree** on MA439 notes (+ open-license fallback) with broken-cycle log and clickable page-cited First-Principles Cards.
   - Build `plotting.py` + `scripts/make_figures.py` for all 5 figures (`fig1_scaling_latency`, `fig2_retrieval_alpha`, `fig3_method_ladder`, `fig4_seen_vs_unseen`, `fig5_error_shift`). Push commit #2.
3. `B3` **Report-As-We-Go & Slide Skeleton:** Create `report/sections/01_*.md`…`09_*.md`, `report/LearnAI_Report.tex`, `scripts/count_report_words.py`, draft accessible prose for **Sections 2, 3, 4, 5 (incl. Google/enterprise scaling theory), Section 8**, **500-word individual note draft**, and the **15-min slide template**. Push commit #3 & open PR #2.

### Single Final Integration (Once Both PRs Merge to `main`, Friday Morning → 19:30)
1. Merge PR #1 and PR #2 to `main` (zero conflicts) and verify green GitHub Actions CI.
2. Run `python scripts/evaluate_predictions.py` → generates official `results/summary.csv` & `results/significance.json`.
3. Run `python scripts/make_figures.py` → swaps mock plots for all 5 real publication figures.
4. Complete the 60-error taxonomy labels in `results/error_sample_60.csv` + 10-card demo audit.
5. Fill Sections 1, 6, 7, 9 → run `scripts/count_report_words.py` ($\le 2,000$ words) → compile `LearnAI_Report.pdf` + 500-word note → clean-clone `pytest` check → create final `.zip` before **Fri 20:00**.
6. **Sat–Sun (until 20:00):** Drop final figures into the 15-min slide deck, record 90-second backup demo video, rehearse Q&A.

---

## 6. Copy-Paste Prompts to Launch Both Agents Simultaneously Right Now

### Agent A Prompt (Open in `LearnAI/` on branch `feat/agent-a-experiments`)
> Read `docs/TWO_AGENT_EXECUTION_PLAN.md` and `docs/PHILOSOPHICAL_FOUNDATIONS.md`. You are **Agent A** on branch `feat/agent-a-experiments`. You run **completely in parallel** with Agent B—do NOT wait for Agent B. Strictly respect the File Ownership Matrix and Frozen Data Contracts (Contracts 1–6) in `docs/TWO_AGENT_EXECUTION_PLAN.md`. Never commit `.env`, `data/raw/`, `data/private/`, `data/processed/`, or `.cache/`. Execute Track A (`A1` → `A2` → `A3` → `A4`), running `ruff check src tests && pytest` before every push to GitHub, and stop before spending API money past the 50-pair pilot to confirm projected spend < £10.

### Agent B Prompt (Open in `LearnAI-agent-b/` on branch `feat/agent-b-demo-report`)
> Read `docs/TWO_AGENT_EXECUTION_PLAN.md` and `docs/PHILOSOPHICAL_FOUNDATIONS.md`. You are **Agent B** on branch `feat/agent-b-demo-report`. You run **completely in parallel** with Agent A—do NOT wait for Agent A. Start by creating `tests/fixtures/mock_contract_data.py` matching Contracts 1–6 so you can build and verify `metrics.py`, `stats.py`, `graph.py`, `evaluate_predictions.py`, `make_figures.py`, and the full two-tab `app/streamlit_app.py` immediately. Keep all report prose accessible to non-specialists ("Intuition -> Example -> Equation"), anchored on Aristotle's first principles (*archai*) and enterprise non-parametric AI, within the 2,000-word prose budget. Strictly respect the File Ownership Matrix, run `ruff check src tests && pytest` before every push to GitHub, and execute Track B (`B1` → `B2` → `B3`).
