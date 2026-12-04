> **Historical planning document (superseded).** Numbers and plans below predate the locked test run and the 4 Dec 2026 audits. For current results see `README.md` and `results/`.

# LearnAI — Master Recap, Vision & 2-Day Execution Plan

**Course:** MA439 — A Mathematical Approach to Generative AI (LSE, Autumn 2026)  
**Author:** Nicolás Padilla Maier (Solo Capstone · Approved Solo Allowance: **2,000-word Report** & **15-minute Presentation**)  
**Deadlines:**
- **Friday, 4 Dec 2026, 20:00:** Single `.zip` with commented Python code, README + reproducibility instructions, **2,000-word Technical Report** (excl. refs, equations, tables, appendices), **500-word Individual Technical Note**, and `results/` appendix.
- **Sunday, 6 Dec 2026, 20:00:** **15-minute Presentation Slides** (+ up to 10 min Q&A) + **Live Demonstration**.

---

## 1. Complete Recap of Everything Decided & Built So Far

### A. Intellectual, Philosophical & Enterprise Framing
*(Full archive in `docs/PHILOSOPHICAL_FOUNDATIONS.md`)*
1. **Aristotle's First Principles (*archai*, *Posterior Analytics*):** True understanding is *demonstrative*—you only grasp concept $B$ when you can trace its dependency chain back to the foundational *archai* ($A$) it rests on.
2. **Historical Lesson (Aristotle → Leibniz's *scientia universalis* → Hilbert & Gödel):** Total axiomatization of all human knowledge always fails (emergent complexity, tacit context, Gödelian limits), **but partial, domain-scoped unification is extraordinarily powerful.**
3. **Hyper-Specialization & "Dissociated Certainty" (Borgmann, Pasquale, Carr, Illich, Ihde):** Modern software and AI chatbots/Flat RAG hand out polished surface answers ("leaves") while hiding the foundations ("roots"), reinforcing a world where everything outside one's narrow silo looks like "magic." LearnAI is designed as a **convivial glass-box tool**—exposing confidence scores, broken cycles, and exact source pages so the learner interrogates the structure instead of trusting an opaque oracle.
4. **Enterprise Non-Parametric AI Angle:** Both **Flat Vector RAG (`V2`)** and **HippoRAG (`V3`)** keep the LLM's parametric weights completely frozen—preserving enterprise benefits (zero retraining, live updates, citations). LearnAI is a controlled testbed asking: **does graph-structured non-parametric memory (`V3`) outperform flat non-parametric memory (`V2`) on directed dependencies—or do hub drift and scaling limits offset its advantage?**
5. **Two-Axis Long-Term Vision:**
   - **Vertically:** Trace concepts down to deeper roots (*archai* like `Probability`, `Cell`, `Neuron`).
   - **Horizontally:** Connect separate subjects (**Mathematics/AI $\leftrightarrow$ Neuroscience**) in one shared graph framework to centralize mental models and save mental time.

### B. Christoph & Konstantin's 3 Comments — Explicitly Addressed
1. **Google-Scale PageRank & Computational Limits:**
   - Contrast Google's **offline Global PageRank** ($O(1)$ lookup) vs. HippoRAG's **query-time PPR** ($O(|E| T)$ per query).
   - Compare 3 concrete regimes: **1 Domain (3.5k chunks)** $\to$ **8 Full LSE Modules (~50k chunks)** $\to$ **Enterprise / Google Scale (10M–1B+ pages)**.
   - Run a **£0 empirical scaling benchmark** (`scripts/benchmark_scaling.py`, `2k → 1M` nodes) plotting where naive PPR crosses a 100 ms SLA, motivating **Forward Push** ($O(1/(\alpha\epsilon))$), **two-stage ANN + local subgraph PPR**, and enterprise **ACL & dynamic-update limits**.
2. **Generalization to Entirely Unseen Concepts:**
   - **Tier 1 (`test_unseen_concepts`, 240 pairs):** **20 LectureBank concepts** strictly banned from `train` and `dev` (exposes whether supervised `B1` memorized concept priors).
   - **Tier 2 (`test_probe_unseen`, 24 pairs):** Completely outside 2018 NLP — **11 Neuroscience & Learning concepts** (`Cell → Neuron → Action potential / Synapse → Synaptic plasticity → Long-term potentiation / Hebbian theory → Memory consolidation / Hippocampus / Episodic memory`) + direct cross-domain bridge **`Hebbian theory → Artificial neural network`**.
   - Transparently discuss **LLM pretraining contamination** while highlighting *connected structural awareness*.
3. **Accessibility for Non-Specialists (Not Dense):**
   - Strict **"Plain-English Intuition → Concrete Example → Equation"** flow in every section.
   - Offload dense specs into **Tables & 5 clean Figures** (excluded from the 2,000-word limit), monitored live by `scripts/count_report_words.py`.

### C. Current Progress on Disk (Already Completed & Passing Tests ✅)
- **Stage 0 & Stage 1 (100% Complete):**
  - Downloaded **LectureBank NLP** (`208` topics, `42,750` ordered pairs: `921` positives = `2.15%`, `41,829` negatives, `12` bidirectional noisy pairs, orphan ID `210` cleaned).
  - Downloaded **207 / 208 Wikipedia articles** (`635,890` words, `4,990` inter-concept hyperlinks; only `[55] Supertagging` missing; 24 `NULL` URLs recovered via search fallback; audited in `notes/topic_inventory.md`).
  - **Key Initial Empirical Finding (`notes/01_data.md`):** Only **`194 / 921` (`21.1%`)** of true prerequisites have a direct Wikipedia hyperlink, while **`4,796 / 4,990` (`96.1%`)** of hyperlinks are *not* prerequisites—proving why raw hyperlinks alone fail and motivating `B2` (multi-hop PPR) vs. `V3` (HippoRAG PPR + LLM).
  - Downloaded **11 Neuroscience & Learning Wikipedia articles** (`data/raw/wiki_neuro/`).
  - Chunked all articles into **3,537 overlapping chunks** (`3,241` NLP + `296` Neuroscience).
  - Froze 5 zero-leakage splits (`seed=439`, hashed in `data/splits/manifest.json`): `train` (`32,161`), `dev` (`400`), `test_seen` (`960`), `test_unseen_concepts` (`240`), `test_probe_unseen` (`24`).
- **Stage 2 Code (Written & Unit-Tested ✅ — Ready to Run Embeddings):**
  - `src/learnai/metrics.py`, `src/learnai/stats.py`, `src/learnai/embeddings.py`, `src/learnai/baselines.py`, `scripts/run_b0_b1.py`, `scripts/colab_embed_bge_large.py`, `tests/test_splits.py`, `tests/test_metrics.py`.
  - **8/8 unit tests pass + `ruff` clean.**
- **Embedding Decision:** Use **`BAAI/bge-large-en-v1.5`** (`335M` params, `1024`-dim, ~14.5 MB cache, ~20s on **Colab T4**) as our strong frozen embedder (`4,096` features for `B1`, strong `V2` Flat RAG, avoiding 7B overfitting on `438` train positives).

---

## 2. Time-Viability Assessment (2 Days + Weekend)

**Verdict: HIGHLY VIABLE (with built-in buffer)** given:
1. **Stage 1 is already finished** and **Stage 2 code is already written & verified**.
2. **Compute & budget are ample:** Colab T4 embeds `bge-large` in ~20s (<0.02 units); total LLM API cost across `dev` + `test_seen` + `test_unseen_concepts` + `test_probe_unseen` (~1,624 pairs × 3 modes) on `gpt-4o-mini` / `gemini-2.5-flash` / `claude-haiku` is roughly **£1–£3** (well under £10 cap, disk-cached).
3. **Two Parallel Agentic AIs on GitHub (`git worktree`):** Agent A runs the ML/Graph/LLM experiment pipeline non-stop while Agent B simultaneously builds the Brain + Neuroscience + Aristotle Tree Streamlit demo, 5 figures, 2,000-word report, and 500-word note with **zero file conflicts** (`docs/TWO_AGENT_EXECUTION_PLAN.md`).

### Strict Priority Guardrails (So Nothing Slips Past Friday 20:00)
- **Tier A — Non-Negotiable Core (Must be locked by Thu night):**
  `bge-large` embeddings → `B0`, `B1`, HippoRAG KG + PPR + `B2` → standalone retrieval metrics + Google-scale CSV → 50-pair pilot → dev tuning → **ONE locked test run** (`test_seen`, `test_unseen_concepts`, `test_probe_unseen`) → McNemar + 95% CIs + Bayes adjustment → `tests/test_security.py`.
- **Tier B — Friday Core (Must be finished by Fri 19:00):**
  60-error audit → 5 final figures → **2,000-word accessible PDF report** + **500-word Individual Technical Note** → working two-tab Streamlit app (Tab 1 Brain/Hippocampus + Cross-Subject Math/AI ↔ Neuroscience Bridge; Tab 2 Aristotle Tree on MA439 notes + 10-card audit) → clean-clone `pytest` + `.zip` submitted before **Fri 20:00**.
- **Tier C — Weekend Polish (Sat–Sun until Sun 20:00):**
  Visual polish on the Streamlit Brain Demo, 13-slide 15-minute presentation deck, 3–4 Q&A backup slides, 90-second recorded demo backup, and full timed rehearsal.
- **Emergency Fallback Rule:** If Thursday runs late, keep Tab 2's First-Principles Cards minimal (tree + edge confidences + citations still work!) and polish Demo visuals on Saturday—**never compromise the locked test run, unseen concepts, scaling analysis, 60-error audit, or report quality.**

---

## 3. Concrete Hour-by-Hour Schedule (Thu 3 Dec → Sun 6 Dec)

### Thursday Morning (4 hrs) — Both Agents Launch in Parallel!
- **Nicolas (15 min at start):**
  1. Run the 5-line `git worktree` setup (`feat/agent-a-experiments` in `LearnAI/`, `feat/agent-b-demo-report` in `LearnAI-agent-b/`).
  2. Put LLM API key in `LearnAI/.env` (with £10 cap).
  3. Run `scripts/colab_embed_bge_large.py` on **Colab T4** (~20s) and drop `embeddings_baai_bge_large_en_v1.5.npz` into `LearnAI/data/processed/`.
- **Agent A (Parallel):**
  - Run `scripts/run_b0_b1.py --model BAAI/bge-large-en-v1.5` → log `B0` & `B1` dev scores.
  - Build `src/learnai/kg.py` (Concept–Passage KG including NLP + 11 Neuroscience nodes + cross-domain links, power-iteration PPR, `B2` Directed PPR) + `tests/test_ppr.py`.
  - Build `src/learnai/retrieval.py` (Flat vs. PPR standalone `Recall@1/3/5`, `MRR`, bridge hit rate, hub drift across $\alpha \in \{0.15, 0.30, 0.50\}$).
  - Build & run `scripts/benchmark_scaling.py` (`2k → 1M` nodes → `results/scaling_benchmark.csv`) and export `results/demo_graph_payload.json` (including **NLP + Neuroscience cross-subject bridge data**!).
- **Agent B (Parallel — Zero Waiting via Mock Fixtures!):**
  - Update `PROJECT_SPEC.md`, `GUIDE.md`, `README.md` (Aristotle *archai*, enterprise non-parametric AI, 2,000w/15m).
  - Build `src/learnai/graph.py` (PyMuPDF chunker, cycle breaker + log, topological layering) + `tests/test_graph.py`.
  - Build `scripts/evaluate_predictions.py` (computes official `results/summary.csv`, 95% CIs, McNemar, Bayes 2.15% precision).
  - Build `report/sections/` + `report/LearnAI_Report.tex` + `scripts/count_report_words.py`, and draft **Sections 2 (200w), 3 (150w), 4 (250w)** in accessible plain English.

### Thursday Afternoon / Evening (4 hrs) — Locked LLM Experiments + Full Visual Demo
- **Agent A (Parallel):**
  - Build `src/learnai/llm.py` (`V1`, `V2`, `V3`, strict Pydantic JSON, prompt-injection tags, `.cache/` disk cache, £10 guard) + `tests/test_security.py`.
  - Run **50-pair dev pilot** → **Nicolas Check-In (5 min):** inspect outputs & confirm projected spend < £10.
  - Run full `dev` (400 pairs), freeze $k$ & $\alpha$, then execute **ONE LOCKED TEST RUN** across `test_seen` (960), `test_unseen_concepts` (240), and `test_probe_unseen` (24 Neuroscience pairs).
  - Save `results/predictions/*.jsonl`, `results/test_runs.log`, and `results/error_sample_60.csv`. Push & open PR #1!
- **Agent B (Parallel):**
  - Build **`app/streamlit_app.py`** (tested on fixtures, ready for instant real-data swap):
    - **Tab 1 — "Hippocampus" Brain-Activation Explorer:** Dark-mode glowing network comparing **Flat RAG spotlight** vs. **HippoRAG PPR** with live **$\alpha$ focus dial**, PLUS a **"Cross-Subject Bridge: Math/AI $\leftrightarrow$ Neuroscience"** toggle demonstrating how two disciplines share foundations (`Hebbian theory → Artificial neural network`, `Hippocampus ↔ HippoRAG`)!
    - **Tab 2 — Aristotle's First-Principles Tree (MA439 Notes):** Pre-cached MA439 PDF notes (+ open-license fallback), Layer 0 *archai* roots $\to$ target leaf, cycle-break log, and clickable page-cited First-Principles Cards.
  - Build `src/learnai/plotting.py` + `scripts/make_figures.py` (all 5 figures).
  - Draft **Section 5 (Method & Google/Enterprise Scaling, 450w)** and **Section 8 (Risks & Convivial Glass-Box Governance, 175w)**. Push & open PR #2!

### Friday Morning → 19:30 (6 hrs) — Merge, Error Audit, Report & `.zip` Submission
- **09:00–09:30:** Merge PR #1 + PR #2 into `main` (zero conflicts, green GitHub Actions CI!). Run `python scripts/evaluate_predictions.py` + `python scripts/make_figures.py` to populate all official tables & 5 real PNG figures.
- **09:30–11:30:** Nicolas + Agent A categorize the **60 test errors** (`results/error_sample_60.csv`) and pick 3 vivid examples; Agent B completes the **10-card MA439 faithfulness audit** and verifies the live Streamlit app against real data.
- **11:30–15:30:** Agent B finishes **Sections 1 (150w), 6 (350w), 7 (200w), 9 (75w)** + **500-word Individual Technical Note** (recommended focus: *Why F1 + Bayes' Rule + McNemar at 2.15% prevalence, and how unseen-concept holdouts expose supervised memorization*).
- **15:30–17:30:** Run `scripts/count_report_words.py` ($\le 2{,}000$ words!), full **non-specialist readability pass** ("Intuition → Example → Equation"), compile `LearnAI_Report.pdf`.
- **17:30–19:30:** Clean-clone reproducibility check (`pytest`, `ruff`, verify `README.md`, zero `.env` or raw/copyrighted PDFs inside zip), build single submission `.zip`, push final tag to GitHub, **submit before 20:00!**

### Saturday & Sunday (until Sun 20:00) — 15-Minute Presentation & Live Demo
- Build **13 clean visual slides** directly from `fig1`–`fig5` + Architecture & Scaling tables + 3–4 **Q&A backup slides** (PPR convergence, Forward Push $O(1/(\alpha\epsilon))$, Bayes' rule, error examples).
- Polish the **2-minute live Streamlit walkthrough** (including the **"wow" Math/AI $\leftrightarrow$ Neuroscience cross-subject bridge** + live $\alpha$ slider!) and record a 90-second backup video.
- Run 2 timed 15-minute rehearsals + mock Q&A, submit slides before **Sunday 20:00**!

---

## 4. Final Report (2,000w) & Presentation (15m) Blueprints Side-by-Side

| 2,000-Word Technical Report (Excl. Refs, Eqns, Tables, Figs) | 15-Minute Presentation (13 Slides + 2-Min Live Demo) |
|---|---|
| **1. Executive Summary** (150w) | **0:00–2:00 (2 slides):** Hook (*Dissociated Certainty* & *Related $\neq$ Prerequisite*) + Enterprise Non-Parametric AI + Aristotle's *archai* |
| **2. Problem & Motivation** (200w): Aristotle *archai*, black boxes, enterprise RAG | **2:00–5:00 (3 slides):** 4-Layer Stack + Intuitive Math (Cosine symmetry `B0` $\to$ HippoRAG Graph + PPR "curious reader" & $\alpha$ dial) |
| **3. Related Work** (150w): RAG, Palantir/GraphRAG, HippoRAG 2, LectureBank | **5:00–7:30 (1 slide + 2-min Live Demo):** Unseen-concept protocol $\to$ **LIVE DEMO** (Tab 1 Brain/Hippocampus + **Math/AI $\leftrightarrow$ Neuroscience Bridge** + Tab 2 MA439 Tree) |
| **4. Data & Evaluation Protocol** (250w + Table 1): LectureBank, 21.1%/96.1% hyperlink insight, Seen + 20 Unseen + Neuroscience probe | **7:30–10:30 (3 slides):** Standalone retrieval (`fig2`) $\to$ 6-method ladder + McNemar/CIs (`fig3`) $\to$ **Seen vs. Unseen + Neuroscience generalization** (`fig4`) |
| **5. Method & Google/Enterprise Scaling** (450w + Table 2 + `fig1`–`fig2`): `B0`–`V3`, PPR, Global vs. Query-time PPR, Forward Push, 8-module & Google scaling, ACLs | **10:30–12:30 (2 slides):** **Scaling to 8 Modules & Google Scale** (`fig1` latency curve, Global PageRank vs. PPR, Forward Push, enterprise ACLs) |
| **6. Empirical Results** (350w + Tables 3–4 + `fig3`–`fig4`): Retrieval, 6-method ladder, Seen vs. Unseen & Neuroscience | **12:30–14:15 (2 slides):** 60-Error Taxonomy (`fig5`, tunnel vision vs. hub drift) + Security (prompt injection), 10-card audit & Convivial Glass-Box ethics |
| **7. Error Analysis** (200w + Table 5 + `fig5`): 60 errors (`V2` vs. `V3` shift) | **14:15–15:00 (1 slide):** Practical Enterprise Decision Rule + Two-Axis Vision (Deeper Roots & Cross-Subject Unification) $\to$ **Q&A** |
| **8. Risks & Governance** (175w): Hallucination, prompt injection, ACLs, epistemic homogenization | **Q&A Backups (3–4 slides):** PPR eigenvalues, Forward Push complexity, Bayes' 2.15% precision math, error case studies |
| **9. Conclusion** (75w): Enterprise Flat vs. GraphRAG rule + Two-Axis Vision | — |
