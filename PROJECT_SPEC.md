> **Historical planning document (superseded).** Numbers and plans below predate the locked test run and the 4 Dec 2026 audits. For current results see `README.md` and `results/`.

# LearnAI: First-Principles Semantic Trees & HippoRAG Personalized PageRank for Prerequisite Prediction

**Project specification for MA439 (A Mathematical Approach to Generative AI), LSE, Autumn 2026**  
Author: Nicolás Padilla Maier · GitHub: `nicolaspm-io/LearnAI` · Version: 3.1 (Cognitive Cartography + HippoRAG Scientific Tension)

> **Working principle:** This repository is built **part by part**. Every concept is understood on a small worked example before it is coded, and nothing enters the codebase or report that cannot be explained cleanly in the 10-minute presentation Q&A.

---

## 1. Story, Philosophy & Empirical Question

### 1.1 The Problem: The Orientation Tax
When learners enter a complex technical field, the hardest barrier is rarely finding raw text—it is **structural orientation**: figuring out *what* each idea actually depends on, *which* concepts are roots versus surface leaves, and *how* distant topics connect. René Descartes (*Principles of Philosophy*, 1644), Elon Musk (*semantic tree*), Charlie Munger (*latticework of mental models*), and Richard Feynman (*structural vs. nominal understanding*) all converge on one principle: deep understanding requires building upward from foundational roots rather than memorizing disconnected leaves.

Most current AI study tools act as answer vending machines powered by flat vector search—accelerating isolated answers while leaving the learner's mental map fragmented. **LearnAI's ambition** is to apply graph-structured memory (**HippoRAG / Knowledge Graphs**) as a **cognitive cartographer**: automatically curating the root-to-leaf architecture of a subject so learners remove the orientation bottleneck, learn more efficiently, and spot deeper cross-concept connections.

### 1.2 Why the Empirical Question Is Genuinely Non-Obvious
Curating a first-principles semantic tree depends on trusting every directed prerequisite link ($A \to B$). Comparing **Flat Vector RAG (`V2`)** against **HippoRAG Personalized PageRank (`V3`)** is *not* a foregone conclusion—each architecture faces a distinct mathematical failure mode:
- **Flat Vector RAG (`V2`) $\to$ *Symmetric Tunnel Vision*:** Cosine similarity is symmetric ($\cos(\mathbf{e}_A, \mathbf{e}_B) = \cos(\mathbf{e}_B, \mathbf{e}_A)$) and fetches isolated definitions of $A$ and $B$, missing relational passages explaining how $B$ builds on $A$.
- **HippoRAG PPR (`V3`) $\to$ *Hub Drift, Sibling Confusion, & Transitive Over-Expansion*:** Random walks over a knowledge graph can drift toward high-degree hubs (*Mathematics*, *Algorithm*, *Probability*), amplify co-occurring **sibling** concepts that are related but not prerequisites, or diffuse multiple hops away—blurring distant transitive ancestors into *direct* prerequisites and lowering precision.

**Primary Empirical Question:**
> **To build trustworthy first-principles semantic trees that help humans learn complex domains from the ground up, can an LLM accurately separate true directed prerequisites ($A \to B$) from mere topical similarity—and does graph-based HippoRAG retrieval (Personalized PageRank over a Concept–Passage Graph) improve prerequisite judgment over standard Flat Vector RAG under an identical LLM and context budget, or do hub drift and multi-hop over-expansion offset its structural advantage?**

**Sub-questions:**
1. *Structural baselines:* How well do symmetric embeddings (`B0`), supervised asymmetric pair features (`B1`), and a pure Markov-chain directed Personalized PageRank score (`B2`, zero LLM calls) perform on F1 and directionality?
2. *The hop-depth trade-off:* How does tuning the Markov restart rate $\alpha$ govern the balance between flat tunnel vision and multi-hop hub/transitive drift—both on standalone retrieval and on end-to-end LLM judgment?

---

## 2. Goals (Priority Order)

1. **MA439 Mark (50% of the course):** Satisfy all 8 compulsory brief components—problem formulation, mathematical justification, credible baselines, frozen test set, separate retrieval & generation metrics, controlled one-component ablation, 60-error audit, and risk analysis.
2. **Deep Understanding:** Every equation and module is clear enough to defend live in Q&A and reinforces January written exam topics (embeddings, cosine similarity, logistic regression, cross-entropy, Markov chains/PPR, RAG).
3. **Clean Portfolio Artifact:** Reproducible, tested, framework-free Python repository on GitHub (`LearnAI`).

---

## 3. Problem Formulation (Brief Component 1)

- **Users:** Self-directed students starting a technical subject; secondary users: instructors auditing syllabus prerequisite ordering.
- **Task:** Given an ordered pair of concepts $(A, B)$, predict $y \in \{0, 1\}$ indicating whether understanding $A$ is a direct prerequisite for understanding $B$; then assemble predicted edges into a layered directed acyclic graph (DAG) from roots (Layer 0) to target leaf.
- **Decision context:** A false positive forces unnecessary detour study; a false negative drops a learner into an advanced topic without its foundations, corrupting their mental model.
- **Scope:** English technical concepts; NLP/AI prerequisite evaluation on LectureBank; live demonstration on MA439 lecture notes (closed-world foundations within the notes, with transparent labeling of external assumed roots).
- **Out of scope:** Measuring human learning gains (requires a longitudinal user study and ethics approval).
- **Pre-registered success criteria (fixed on dev before touching test):**
  1. `V3` (HippoRAG PPR) vs. `V2` (Flat RAG) evaluated via paired McNemar's test ($p < 0.05$) and 95% bootstrap CIs (**main controlled comparison**), alongside dev ablation of $\alpha \in \{0.15, 0.30, 0.50\}$.
  2. `V2` / `V3` vs. `V1` (Zero-Shot LLM) to isolate the effect of retrieval grounding.
  3. Best LLM+RAG variant compared against all non-LLM baselines (`B0`, `B1`, `B2`) on test F1 and Direction Accuracy (`B0` = 0.50 by construction).
  4. Retrieval evaluated independently: target `Recall@5 >= 0.85`, plus bridge-passage hit rate and hub-noise diagnostics.
  5. Total LLM API spend strictly under **£10** (all responses cached on disk).
  6. Honest reporting: any win, tie, or precision-recall trade-off between `V3` and `V2` is reported transparently and diagnosed via error analysis.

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

### 5.2 Personalized PageRank (Markov Chain Diffusion & Hop-Depth Control)
Given weighted adjacency matrix $A \in \mathbb{R}^{|V| \times |V|}$ and out-degree matrix $D_{ii} = \sum_j A_{ij}$, define the row-stochastic transition matrix $P = D^{-1}A$ (dangling nodes teleport back to $\mathbf{s}$). For a query-dependent personalization vector $\mathbf{s} \in \mathbb{R}^{|V|}$ ($\|\mathbf{s}\|_1 = 1$) and restart probability $\alpha \in (0, 1)$, the stationary distribution $\pi$ solves:
$$\pi = (1 - \alpha) P^T \pi + \alpha \mathbf{s} \quad \Longleftrightarrow \quad \pi = \alpha \left(I - (1 - \alpha) P^T\right)^{-1} \mathbf{s}$$
Computed via power iteration $\pi^{(t+1)} = (1 - \alpha) P^T \pi^{(t)} + \alpha \mathbf{s}$ until $\|\pi^{(t+1)} - \pi^{(t)}\|_1 < 10^{-8}$.
- **Mathematical role of $\alpha$:** Since expected walk length before restart is $(1 - \alpha)/\alpha$, tuning $\alpha \in \{0.15, 0.30, 0.50\}$ directly controls the trade-off between **local precision** (high $\alpha$, close to Flat RAG) and **multi-hop reach** (low $\alpha$, risking hub drift and transitive over-expansion).

### 5.3 What Is Trained vs. Pre-Trained vs. Tuned (Flat RAG vs. HippoRAG)

**No neural network training, no LLM fine-tuning, and no GPU are used anywhere in LearnAI.** Everything runs on a standard laptop CPU plus a compact cached LLM API:

- **Trained (only 1 model — `B1`):** `scikit-learn` L2-regularized Logistic Regression fit on `train` pair features $[\mathbf{e}_A, \mathbf{e}_B, \mathbf{e}_A - \mathbf{e}_B, \mathbf{e}_A \odot \mathbf{e}_B] \in \mathbb{R}^{1536}$ (~0.5 seconds on CPU).
- **Pre-trained & Frozen:**
  - **Embeddings:** `BAAI/bge-small-en-v1.5` (33M params, 384-dim, local CPU) embeds the 208 concept names and ~2,000 Wikipedia chunks once (~30s) into a cached `numpy` matrix $E \in \mathbb{R}^{N \times 384}$. *(Fallback: `BAAI/bge-base-en-v1.5` if dev `Recall@5 < 0.85`.)*
  - **LLM Judge (`V1`, `V2`, `V3`):** One compact instruction-tuned LLM (e.g., `gpt-4o-mini`, `claude-haiku`, or `gemini-flash`) with disk response caching (<£10 total).
- **Flat Vector RAG (`V2`) — No Training:**
  - *Index:* L2-normalized chunk embedding matrix $E \in \mathbb{R}^{N \times 384}$ (exact cosine nearest-neighbour search).
  - *Query:* Retrieve top-$k/2$ chunks nearest to $A$ and top-$k/2$ nearest to $B$ (deduplicated to $k$ total), passed to the frozen LLM judge.
  - *Tuned on `dev`:* $k \in \{4, 6\}$ and prompt format.
- **HippoRAG PPR (`V3`) — No Training (£0 Indexing Cost):**
  - *Index:* Sparse `scipy.sparse` Concept–Passage graph $G = (V_C \cup V_P, E)$ over the exact same ~2,000 chunks + Wikipedia internal hyperlinks + synonymy edges, normalized to $P = D^{-1}A$ (~5s on CPU).
  - *Query:* Seed personalization vector $\mathbf{s}$ on $\{A, B\}$, solve $\pi = (1 - \alpha)P^T\pi + \alpha\mathbf{s}$ via ~30–50 sparse power iterations (~20 ms on CPU), take the top-$k$ highest-scoring passage nodes $p \in V_P$ (**identical $k$-chunk budget as `V2`**), and pass them to the **identical frozen LLM judge**.
  - *Tuned on `dev`:* Restart rate $\alpha \in \{0.15, 0.30, 0.50\}$, synonymy cutoff $\tau_{\text{syn}} \in \{0.75, 0.80, 0.85\}$, and mention-vs-membership edge weights.

### 5.4 Progressive Method Comparison

| ID | Method | What It Tests | Key Mathematical Idea |
|---|---|---|---|
| **B0** | Cosine similarity of `bge-small` embeddings, threshold $\tau$ tuned on dev | Simplest baseline; symmetric so direction accuracy $= 0.50$ by construction | Inner products, vector norms, symmetry barrier |
| **B1** | L2 Logistic Regression on $[\mathbf{e}_A, \mathbf{e}_B, \mathbf{e}_A - \mathbf{e}_B, \mathbf{e}_A \odot \mathbf{e}_B]$ fit on `train` | Supervised ML baseline that *can* learn direction via $\mathbf{e}_A - \mathbf{e}_B$ | Cross-entropy loss, L2 regularization, log-odds |
| **B2** | **Pure Directed PPR Asymmetry:** $\text{score}(A \to B) = \pi_B(A) - \pi_A(B)$ (threshold on dev, **zero LLM calls**) | Pure graph/Markov-chain structural signal without any LLM | Markov chains, stationary distributions, directed diffusion |
| **V1** | Zero-shot LLM with concept names $(A, B)$ only | Parametric knowledge of the LLM | Structured JSON decoding, next-token probability |
| **V2** | `V1` + top-$k$ chunks from **Flat Vector RAG** ($k/2$ nearest to $A$, $k/2$ nearest to $B$) | Does flat textual grounding beat zero-shot? | Exact nearest-neighbour search (flat cosine index) |
| **V3** | **`V1` + top-$k$ chunks from HippoRAG PPR** (seeded on $\{A, B\}$ over $G$, **identical $k$, prompt & LLM as `V2`**) | **Main controlled ablation:** does graph-diffusion retrieval beat flat vector retrieval, or do hub/transitive errors hurt? | Dual-node KG + Personalized PageRank multi-hop retrieval |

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
- **Pairwise bridge vs. hub diagnostics (`Flat` vs. `PPR`):**
  - *Bridge-passage hit rate:* share of positive pairs $(A, B)$ where top-$k$ chunks contain at least one cross-mention/bridge passage linking $A$ and $B$.
  - *Hub-drift rate:* share of retrieved chunks pulled from unrelated high-degree hub concepts (directly measuring HippoRAG's failure mode).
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
Sample 60 errors from `V3` (and inspect the exact same pairs under `V2` and `V1`), labeling each into one of 6 categories that directly test our scientific hypotheses:
1. **Sibling / related, not prerequisite** (co-occurring concepts without foundational dependence)
2. **Direction reversed** (predicted $B \to A$ instead of $A \to B$)
3. **Transitive / too-distant prerequisite** (valid multi-hop ancestor, not labeled direct — directly testing PPR over-expansion!)
4. **Annotation / label noise** (gold label appears erroneous; document rationale)
5. **Concept ambiguity** (polysemous concept name)
6. **Retrieval miss / hub drift** (`V2`: missed bridge; `V3`: drifted into generic high-degree hub)

### 7.2 Risk Analysis (Including Epistemic Risk)
- **Epistemic Risk — Cognitive Homogenization ("Thinking Like the Machine"):** Pre-curating a subject's semantic tree removes the orientation tax, but struggling to connect ideas independently is also how humans develop original mental models and unconventional insights. Over-reliance on an AI-curated hierarchy risks flattening human thought into the machine's (and Wikipedia's / mainstream textbook's) single ontology. **Mitigation:** Design LearnAI as an **inspectable glass-box scaffold**—surfacing edge confidence, alternative graph paths, cycle-breaking decisions, and source passages so the learner challenges and adapts the tree rather than inheriting it passively.
- **Reliability:** Wrong prerequisite edges mislead learners $\to$ display edge confidence, PPR provenance, and cycle-breaking log; present tree as a draft study aid, not an authoritative syllabus.
- **Hallucination:** Force grounded rationales + page citations; hand-audit 10 generated demo cards against source pages and report faithfulness rate.
- **Privacy:** Local storage of notes, explicit disclosure of chunks transmitted to the LLM API; document local-LLM alternative (Ollama).
- **Copyright:** Never commit MA439 PDFs, LectureBank CSVs, or Wikipedia text; ship fetch scripts + split IDs only.
- **Security (Prompt Injection):** Treat retrieved PDF/wiki text strictly as untrusted data inside delimited tags + strict Pydantic JSON schema; include **1 concrete automated prompt-injection test case** (`tests/test_security.py`).
- **Bias & Misuse:** English-only, Western CS/Maths curriculum framing; risk of students treating study cards as shortcuts or instructors automating syllabi without review.
- **Governance & Operations:** Hard API spending cap (£10), deterministic disk cache, exact model ID + git commit hash + seed logged per run in `results/test_runs.log`.

---

## 8. Live Demo: Glass-Box Descartes/Musk Semantic Tree App

Streamlit app (`app/streamlit_app.py`) demonstrating the winning pipeline on MA439 lecture notes (and an optional open-license sample):
1. Ingest PDF with PyMuPDF (`fitz`) preserving page numbers; chunk into passages.
2. Extract domain concepts per section as JSON; deduplicate near-synonyms via cosine similarity.
3. Build a local Concept–Passage graph from the notes and score candidate edges with the winning judge (`V3` / `V2`, pre-cached for instant live demo).
4. Construct a `networkx.DiGraph`; break any cycles by removing the lowest-confidence edge (logged visibly).
5. **Glass-Box Semantic Tree Visualization:** Given any target leaf concept, compute topological layers from **Layer 0 (Roots / Course Foundations in the notes)** $\to$ **Trunk** $\to$ **Target Leaf**, with edge confidence, Flat-vs-HippoRAG evidence toggle, cycle-break log, and clickable **First-Principles Cards** (*What it is at its simplest*, *Why it exists*, *What it's built from*, with exact page citations).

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
│   └── PRELIMINARY_PROPOSAL.md  # Ready-to-submit preliminary checkpoint
├── data/
│   ├── raw/                     # gitignored (LectureBank + Wikipedia)
│   ├── private/                 # gitignored (MA439 PDFs)
│   ├── processed/               # gitignored (embeddings, graph matrices)
│   └── splits/                  # committed (ID lists + manifest.json)
├── scripts/                     # CLI entrypoints for each stage
├── src/learnai/                 # Clean, small, framework-free modules
├── app/                         # Streamlit Semantic Tree demo
├── notes/                       # Stage learning notes -> report sections
├── results/                     # metrics.json, summary.csv, predictions.jsonl
└── tests/                       # Unit tests (splits, metrics, PPR, security)
```
