# LearnAI: Semantic Trees & HippoRAG Personalized PageRank for Prerequisite Prediction

**Project specification for MA439 (A Mathematical Approach to Generative AI), LSE, Autumn 2026**
Author: Nicolás Padilla Maier (solo, pending instructor approval) · GitHub: `nicolaspm-io/LearnAI` · Version: 3.0 (HippoRAG + Semantic Tree)

> **Working principle:** This repository is built **part by part**. Every concept is understood on a small worked example before it is coded, and nothing enters the codebase or report that cannot be explained cleanly in the 10-minute presentation Q&A.

---

## 1. Empirical Question & Motivation

**Philosophical & Applied Motivation:**
René Descartes (*Principles of Philosophy*, 1644) compared knowledge to a tree—roots (foundational principles), trunk (core laws), and branches (applied fields). Elon Musk popularized the same idea for technical learning as a **semantic tree**: consolidate the trunk and big branches before trying to hang the leaves. Learners starting a technical subject rarely know which concepts are true foundations and which depend on prior ideas.

**Primary Empirical Question:**
> **Can a large language model reliably judge directed prerequisite relations ("must a learner understand concept $A$ before concept $B$?") to construct a first-principles semantic tree—and does graph-based HippoRAG retrieval (Personalized PageRank over a Concept–Passage Knowledge Graph) significantly outperform standard flat vector RAG under an identical LLM and context budget?**

**Sub-questions:**
1. *Why flat similarity is not enough:* How well do symmetric embeddings (`B0`), supervised asymmetric features (`B1`), and a pure Markov-chain directed Personalized PageRank score (`B2`, zero LLM calls) perform on prerequisite prediction and directionality?
2. *Does grounding help, and does graph structure help more?* Holding the LLM, prompt, JSON schema, and retrieved chunk budget $k$ fixed, how do Zero-Shot (`V1`), Flat Vector RAG (`V2`), and HippoRAG Personalized PageRank (`V3`) compare on both **retrieval** and **end-to-end prediction**?

---

## 2. Goals (Priority Order)

1. **MA439 Mark (50% of the course):** Satisfy all 8 compulsory brief components—problem formulation, mathematical justification, credible baselines, frozen test set, separate retrieval & generation metrics, controlled one-component ablation, 60-error audit, and risk analysis.
2. **Deep Understanding:** Every equation and module is clear enough to defend live in Q&A and reinforces January written exam topics (embeddings, cosine similarity, logistic regression, cross-entropy, Markov chains/PPR, RAG).
3. **Clean Portfolio Artifact:** Reproducible, tested, lightweight Python repository on GitHub (`LearnAI`), without bloated frameworks.

---

## 3. Problem Formulation (Brief Component 1)

- **Users:** Self-directed students starting a technical subject; secondary users: instructors auditing syllabus prerequisite ordering.
- **Task:** Given an ordered pair of concepts $(A, B)$, predict $y \in \{0, 1\}$ indicating whether understanding $A$ is a prerequisite for understanding $B$; then assemble predicted edges into a layered directed acyclic graph (DAG) from roots (Layer 0) to target leaf.
- **Decision context:** A false positive forces unnecessary detour study; a false negative drops a learner into an advanced topic without its foundations.
- **Scope:** English technical concepts; NLP/AI prerequisite evaluation on LectureBank; live demonstration on MA439 lecture notes (closed-world foundations within the notes, with optional labeling of external assumed roots).
- **Out of scope:** Measuring human learning gains (requires a longitudinal user study and ethics approval).
- **Pre-registered success criteria (fixed on dev before touching test):**
  1. `V3` (HippoRAG PPR) vs. `V2` (Flat RAG) evaluated via McNemar's test ($p < 0.05$) and 95% bootstrap CIs (**main controlled comparison**).
  2. `V2` / `V3` vs. `V1` (Zero-Shot LLM) to isolate the value of retrieval grounding.
  3. Best LLM+RAG variant beats all non-LLM baselines (`B0`, `B1`, `B2`) on test F1.
  4. Direction accuracy reported for every method (`B0` = 0.50 by mathematical construction).
  5. Retrieval evaluated separately: target `Recall@5 >= 0.85` on the Wikipedia chunk pool.
  6. Total LLM API spend strictly under **£10** (all responses cached on disk).
  7. Honest reporting: a null or modest difference between `V3` and `V2` is reported transparently and diagnosed via error analysis.

---

## 4. Data & Frozen Splits (Brief Component 4)

### 4.1 LectureBank NLP (Ground-Truth Labels)
- Source: `https://github.com/Yale-LILY/LectureBank` (`LB-Paper/208topics.csv` and `prerequisite_annotation.csv`).
- Fetched lawfully via `scripts/fetch_lecturebank.py` into `data/raw/` (**gitignored**, never committed).
- ~208 NLP/AI concepts (each mapped to a Wikipedia URL) and ~42,750 labeled pairs (~921 positives, ~2.2% natural prevalence).
- Data hygiene checks logged in `notes/01_data.md`:
  - Identify bidirectional positive annotations ($A \to B$ and $B \to A$ both labeled 1; ~24 pairs) — report count and exclude from direction accuracy.
  - Document pair-level vs. concept-level split limitation (concepts recur across train/test, which mainly benefits `B1`).
  - Document LLM pretraining contamination risk (LectureBank has been public since 2018).

### 4.2 Frozen Splits (`seed = 439`, committed as ID lists + SHA-256 manifest)
- **Test (LOCKED until all design/tuning is finished):** 1,200 pairs = **300 positives** + **300 reversed test positives** ($B \to A$, directly testing directionality) + **600 random true negatives**.
- **Dev:** 400 pairs = 100 positives + 100 reversed dev positives + 200 random true negatives. Used exclusively for threshold, prompt, $k$, and PPR damping $\alpha$ tuning.
- **Train:** All remaining pairs. Used *only* to fit `B1` (logistic regression).
- **Strict leakage rule:** No unordered pair $\{A, B\}$ may appear in more than one split (verified by automated unit tests).
- **Prevalence calibration note:** The 1:3 test balance differs from the ~2.2% natural prevalence; the report computes implied precision at natural prevalence via Bayes' rule.

### 4.3 Wikipedia Retrieval Corpus & Graph Source
- One Wikipedia article per concept from `208topics.csv`, fetched via MediaWiki API (`scripts/fetch_wikipedia.py`) into `data/raw/wiki/` (CC BY-SA; attributed; gitignored).
- We store **both** chunked text (~300 tokens with overlap → ~2,000 chunks in one shared pool) **and** internal Wikipedia hyperlinks between the 208 concept pages.

### 4.4 MA439 Lecture Notes (Demo Only)
- Stored locally in `data/private/` (**gitignored**, never committed due to copyright).
- A small public-license sample corpus is also supported via fetch script so the Streamlit demo runs from a clean clone.

---

## 5. Mathematical & Architectural Design (Brief Components 2, 3, 6)

### 5.1 Dual-Node Concept–Passage Knowledge Graph (HippoRAG 2 Architecture)
Let $G = (V, E)$ be a heterogeneous graph with $V = V_C \cup V_P$, where $V_C$ are the 208 Concept nodes and $V_P$ are the ~2,000 Passage (chunk) nodes. Edges capture three structural relations:
1. **Membership edges** ($V_C \leftrightarrow V_P$): each concept connects to chunks from its own Wikipedia article.
2. **Directed hyperlink/mention edges** ($p \in V_P \to c \in V_C$): if chunk $p$ (inside article $Y$) links to or mentions concept $c$, add a directed edge $p \to c$. This encodes *conceptual dependency*: advanced articles cite foundational concepts far more often than the reverse.
3. **Synonymy edges** ($c_i \leftrightarrow c_j$): connect concept pairs whose normalized embedding cosine similarity exceeds $\tau_{\text{syn}}$ (tuned on dev), matching HippoRAG's associative shortcut links.

### 5.2 Personalized PageRank (Markov Chain Diffusion)
Given weighted adjacency matrix $A \in \mathbb{R}^{|V| \times |V|}$ and out-degree matrix $D_{ii} = \sum_j A_{ij}$, define the row-stochastic transition matrix $P = D^{-1}A$ (dangling nodes teleport back to $\mathbf{s}$). For a query-dependent personalization vector $\mathbf{s} \in \mathbb{R}^{|V|}$ ($\|\mathbf{s}\|_1 = 1$) and restart probability $\alpha \in (0, 1)$, the stationary distribution $\pi$ solves:
$$\pi = (1 - \alpha) P^T \pi + \alpha \mathbf{s} \quad \Longleftrightarrow \quad \pi = \alpha \left(I - (1 - \alpha) P^T\right)^{-1} \mathbf{s}$$
Computed via power iteration $\pi^{(t+1)} = (1 - \alpha) P^T \pi^{(t)} + \alpha \mathbf{s}$ until $\|\pi^{(t+1)} - \pi^{(t)}\|_1 < 10^{-8}$.
- **Why $\alpha$ matters:** Smaller $\alpha$ encourages deeper multi-hop traversal along prerequisite chains; larger $\alpha$ stays close to the seed nodes. We ablate $\alpha \in \{0.15, 0.30, 0.50\}$ on dev.

### 5.3 Progressive Method Comparison

| ID | Method | What It Tests | Key Mathematical Idea |
|---|---|---|---|
| **B0** | Cosine similarity of `bge-small` embeddings, threshold $\tau$ tuned on dev | Simplest baseline; symmetric so direction accuracy $= 0.50$ by construction | Inner products, vector norms, symmetry barrier |
| **B1** | L2 Logistic Regression on $[\mathbf{e}_A, \mathbf{e}_B, \mathbf{e}_A - \mathbf{e}_B, \mathbf{e}_A \odot \mathbf{e}_B]$ fit on `train` | Supervised ML baseline that *can* learn direction via $\mathbf{e}_A - \mathbf{e}_B$ | Cross-entropy loss, L2 regularization, log-odds |
| **B2** | **Pure Directed PPR Asymmetry:** $\text{score}(A \to B) = \pi_B(A) - \pi_A(B)$ (threshold on dev, **zero LLM calls**) | Pure graph/Markov-chain structural signal without any LLM | Markov chains, stationary distributions, directed diffusion |
| **V1** | Zero-shot LLM with concept names $(A, B)$ only | Parametric knowledge of the LLM | Structured JSON decoding, next-token probability |
| **V2** | `V1` + top-$k$ chunks from **Flat Vector RAG** ($k/2$ nearest to $A$, $k/2$ nearest to $B$) | Does flat textual grounding improve prerequisite judgment? | Exact nearest-neighbour search (flat cosine index) |
| **V3** | **`V1` + top-$k$ chunks from HippoRAG PPR** (seeded on $\{A, B\}$ over $G$, **identical $k$, prompt & LLM as `V2`**) | **Main controlled ablation:** does graph-diffusion retrieval beat flat vector retrieval? | Dual-node KG + Personalized PageRank multi-hop bridge retrieval |

**LLM Structured Output Schema (Pydantic-validated, cached to disk):**
```json
{
  "is_prerequisite": true,
  "confidence": 0.85,
  "rationale": "Short grounded explanation citing retrieved chunk IDs.",
  "cited_chunk_ids": ["chunk_12", "chunk_47"]
}
```

---

## 6. Evaluation Protocol & Statistics (Brief Component 5)

### 6.1 Retrieval Evaluation (Scored Independently)
- **Single-concept retrieval (`Flat` vs. `PPR`):** `Recall@1`, `Recall@3`, `Recall@5`, and `MRR` (gold = chunks from the concept's own Wikipedia article).
- **Pairwise bridge retrieval (`Flat` vs. `PPR` on dev/test positives):** Share of positive pairs $(A, B)$ where the retrieved top-$k$ chunks contain at least one **cross-mention / bridge passage** linking $A$ and $B$ (quantifying *why* HippoRAG feeds richer relational evidence to the LLM).
- *Optional zero-cost check:* Compare `bge-small` against BM25 (lexical) or `bge-base` if `Recall@5 < 0.85`.

### 6.2 End-to-End Evaluation & Statistical Tests
- **Classification:** Precision, Recall, F1 on the positive ("yes") class; full confusion matrix; PR-AUC where continuous scores exist.
- **Direction Accuracy:** Across non-ambiguous test positives $(A, B)$, share of pairs where $\text{score}(A \to B) > \text{score}(B \to A)$ (ties count as 0.5).
- **Operational:** Input/output tokens, API cost (£) per pair and total, wall-clock latency (p50, p95).
- **Uncertainty & Significance:**
  - **95% Bootstrap CIs** (1,000 resamples over test pairs) for F1 and Direction Accuracy.
  - **McNemar's exact/continuity-corrected test** on paired binary predictions for `V3` vs. `V2` (primary), `V2` vs. `V1`, and best LLM vs. `B1`/`B2`. Report effect sizes alongside $p$-values.

---

## 7. Error Analysis & Risk Analysis (Brief Components 7 & 8)

### 7.1 Error Analysis (60 Hand-Coded Test Errors)
Sample 60 errors from `V3` (and inspect the same pairs under `V2` and `V1`), labeling each into one of 6 categories:
1. **Related, not prerequisite** (sibling or co-occurring concepts without dependency)
2. **Direction reversed** (predicted $B \to A$ instead of $A \to B$)
3. **Too-distant / transitive prerequisite** (valid multi-hop ancestor, not labeled direct)
4. **Annotation / label noise** (gold label appears erroneous; document rationale)
5. **Concept ambiguity** (polysemous concept name)
6. **Retrieval miss** (`V2`/`V3`: irrelevant or missing bridge context)

### 7.2 Risk Analysis
- **Reliability:** Wrong prerequisite edges mislead learners $\to$ display edge confidence, PPR provenance, and cycle-breaking log; present tree as a study aid, not authoritative syllabus.
- **Hallucination:** Force grounded rationales + page citations; hand-audit 10 generated demo cards against source pages and report faithfulness rate.
- **Privacy:** Local storage of notes, explicit disclosure of chunks transmitted to the LLM API; document local-LLM alternative (Ollama).
- **Copyright:** Never commit MA439 PDFs, LectureBank CSVs, or Wikipedia text; ship fetch scripts + split IDs only.
- **Security (Prompt Injection):** Treat retrieved PDF/wiki text strictly as untrusted data inside delimited XML tags + strict Pydantic JSON schema; include **1 concrete automated prompt-injection test case** (`tests/test_security.py`).
- **Bias & Misuse:** English-only, Western CS/Maths curriculum framing; risk of students treating study cards as shortcuts or instructors automating syllabi without review.
- **Governance & Operations:** Hard API spending cap (£10), deterministic disk cache, exact model ID + git commit hash + seed logged per run in `results/test_runs.log`.

---

## 8. Live Demo: Descartes/Musk Semantic Tree App

Streamlit app (`app/streamlit_app.py`) demonstrating the winning pipeline on MA439 lecture notes (and an optional open-license sample):
1. Ingest PDF with PyMuPDF (`fitz`) preserving page numbers; chunk into passages.
2. Extract domain concepts per section as JSON; deduplicate near-synonyms via cosine similarity.
3. Build a local Concept–Passage graph from the notes and score candidate edges with the winning judge (`V3` / `V2`, pre-cached for instant live demo).
4. Construct a `networkx.DiGraph`; break any cycles by removing the lowest-confidence edge (logged visibly).
5. **Semantic Tree Visualization:** Given any target leaf concept, compute topological layers from **Layer 0 (Roots / First Principles in the notes)** $\to$ **Trunk** $\to$ **Target Leaf**, with edge confidence, Flat-vs-PPR evidence toggle, and clickable **First-Principles Cards** (*What it is at its simplest*, *Why it exists*, *What it's built from*, with exact page citations).

---

## 9. Repository Layout & Tech Stack

```text
LearnAI/
├── README.md
├── PROJECT_SPEC.md              # Single source of truth (this file)
├── GUIDE.md                     # Part-by-part learning & build instructions
├── pyproject.toml               # Dependencies, pytest & ruff config
├── .env.example                 # API keys & spend cap template
├── .gitignore                   # Blocks secrets, raw data, private PDFs
├── docs/
│   └── PRELIMINARY_PROPOSAL.md  # Ready-to-submit Week 8 checkpoint
├── data/
│   ├── raw/                     # gitignored (LectureBank + Wikipedia)
│   ├── private/                 # gitignored (MA439 PDFs)
│   ├── processed/               # gitignored (embeddings, graph matrices)
│   └── splits/                  # committed (ID lists + manifest.json)
├── scripts/                     # CLI entrypoints for each stage
├── src/learnai/                 # Clean, small, framework-free modules
├── app/                         # Streamlit Semantic Tree demo
├── notes/                       # Daily learning notes -> report sections
├── results/                     # metrics.json, summary.csv, predictions.jsonl
└── tests/                       # Unit tests (splits, metrics, PPR, security)
```

---

## 10. Seven-Day Execution Schedule

| Day | Stage | Focus | Done When |
|---|---|---|---|
| **Day 1 (Thu 26 Nov)** | 0 & 1 · Setup & Data | Submit preliminary proposal; fetch LectureBank & Wikipedia; freeze splits (`seed=439`) | Split leakage tests pass; `notes/01_data.md` written |
| **Day 2 (Fri 27 Nov)** | 2 & 3 · Metrics, `B0`, `B1` | Hand-verified F1 & Direction metrics; `bge-small` embeddings; Cosine (`B0`) + L2 LogReg (`B1`) | Unit tests pass; `B0` & `B1` dev scores logged |
| **Day 3 (Sat 28 Nov)** | 4 · HippoRAG KG & PPR (`B2`) | Build Dual-Node KG + power-iteration PPR; tune $\alpha$; score Flat vs. PPR retrieval alone | Retrieval table + `B2` dev score logged |
| **Day 4 (Sun 29 Nov)** | 5 · LLM Judges (`V1`, `V2`, `V3`) | Cached Pydantic LLM client; 50-pair cost pilot; dev evaluation of `V1` vs. `V2` vs. `V3` | Dev comparison table + cost verified (<£10) |
| **Day 5 (Mon 30 Nov)** | 6 · Locked Test Run & Stats | Freeze all configs; run locked test set **once**; bootstrap CIs + McNemar tests | `results/summary.csv` & `test_runs.log` complete |
| **Day 6 (Tue 1 Dec)** | 7 & 8 · Error Analysis & Demo | Hand-code 60 errors (`V2` vs. `V3`); build Streamlit Semantic Tree demo on MA439 notes | Error table + working cached demo |
| **Day 7 (Wed 2 Dec)** | 9 · Risks, Polish & Buffer | Prompt-injection test, 10-card audit, clean-clone reproducibility check | CI green; repo reproducible end-to-end |
| **Thu 3 – Sun 6 Dec** | Report & Presentation | Assemble 3,000-word report, 500-word individual note, 20-min slides & rehearsal | All 5 deliverables ready for Week 11 |
