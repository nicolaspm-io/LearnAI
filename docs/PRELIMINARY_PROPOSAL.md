# Preliminary Project Proposal & Checkpoint — LearnAI

**Course:** MA439 — A Mathematical Approach to Generative AI (LSE, Department of Mathematics, Autumn 2026)  
**Author:** Nicolás Padilla Maier *(solo project, pending instructor approval)*  
**Repository:** `github.com/nicolaspm-io/LearnAI` *(private during development; reproducible upon submission)*  
**Status:** Preliminary Checkpoint Submission (Problem formulation, mathematical design, baselines, frozen test protocol, and risk plan finalized; staged implementation beginning immediately).

---

## 1. Problem Statement & Motivation

Learners approaching a technical discipline—such as generative AI, probability, or machine learning—rarely know *what to learn first*. René Descartes (*Principles of Philosophy*, 1644) described human knowledge as a tree whose roots support the trunk and branches; Elon Musk popularized the same principle for technical mastery as a **semantic tree**: consolidate foundational principles before attaching surface details.

Standard Retrieval-Augmented Generation (RAG) systems cannot naturally build such learning maps. Flat vector retrieval relies on cosine similarity, which is mathematically **symmetric** ($\cos(\mathbf{e}_A, \mathbf{e}_B) = \cos(\mathbf{e}_B, \mathbf{e}_A)$) and retrieves topically similar chunks in isolation, missing multi-hop dependency chains between foundational and advanced concepts.

**Primary Users & Decision Context:**
- **Primary users:** Self-directed university students navigating dense technical notes.
- **Secondary users:** Course instructors auditing whether lecture ordering respects concept prerequisites.
- **Decision impact:** A false positive forces unnecessary remedial study; a false negative drops a student into advanced material without its foundations.

---

## 2. Genuine Empirical Question & Hypotheses

> **Empirical Question:** *Can a large language model accurately judge directed prerequisite relations ("must a learner understand concept $A$ before concept $B$?") to construct a first-principles semantic tree—and does graph-based **HippoRAG** retrieval (Personalized PageRank over a Concept–Passage Knowledge Graph) outperform standard **Flat Vector RAG** when the LLM, prompt, and context budget are held strictly constant?*

**Pre-registered Success Criteria (fixed before touching the locked test set):**
1. **Main controlled ablation:** HippoRAG PPR (`V3`) vs. Flat Vector RAG (`V2`) evaluated by paired **McNemar's test** ($p < 0.05$) and 95% bootstrap confidence intervals on F1 and Direction Accuracy.
2. **Grounding check:** RAG-grounded LLM (`V2`/`V3`) beats zero-shot LLM (`V1`) and all non-LLM baselines (`B0`, `B1`, `B2`) on test F1.
3. **Separate retrieval quality:** Retrieval `Recall@5 >= 0.85` on the Wikipedia chunk pool, plus higher bridge-passage recall for PPR over flat cosine search.
4. **Operational budget:** Total API spend under £10 via response caching and a compact model; full reproducibility on a laptop CPU.

---

## 3. Proposed System & Mathematical Justification

We construct a lightweight **Dual-Node Concept–Passage Knowledge Graph** $G = (V_C \cup V_P, E)$ inspired by **HippoRAG / HippoRAG 2** (Gutiérrez et al., 2024, 2025):
- **Nodes:** Concept nodes $V_C$ and text-chunk nodes $V_P$.
- **Edges:** (i) Concept $\leftrightarrow$ own-article chunks; (ii) **directed** chunk $\to$ concept hyperlink/mention edges (capturing asymmetric conceptual dependence); and (iii) concept $\leftrightarrow$ concept synonymy edges above cosine threshold $\tau_{\text{syn}}$.

**Graph Retrieval via Personalized PageRank (Markov Chain Diffusion):**
Let $P = D^{-1}A$ be the row-stochastic transition matrix of $G$ and $\mathbf{s}$ a query-seeded personalization vector ($\|\mathbf{s}\|_1 = 1$). Personalized PageRank computes the stationary distribution $\pi$ of a random walk with restart probability $\alpha \in (0, 1)$:
$$\pi = (1 - \alpha) P^T \pi + \alpha \mathbf{s} \implies \pi = \alpha \left(I - (1 - \alpha) P^T\right)^{-1} \mathbf{s}$$
Solved via power iteration in `scipy.sparse`/`numpy`, PPR diffuses probability mass across multi-hop mention paths to retrieve **bridge passages** showing *how* concept $B$ builds on concept $A$.

**Six-Method Controlled Ladder:**

| ID | Method | Role in Experiment |
|---|---|---|
| **B0** | Embedding cosine similarity (`BAAI/bge-small-en-v1.5`), threshold tuned on dev | Simple baseline; mathematically proves why symmetry caps direction accuracy at 0.50 |
| **B1** | L2-regularized Logistic Regression on $[\mathbf{e}_A, \mathbf{e}_B, \mathbf{e}_A - \mathbf{e}_B, \mathbf{e}_A \odot \mathbf{e}_B]$ | Classical statistical learning baseline (asymmetric feature $\mathbf{e}_A - \mathbf{e}_B$) |
| **B2** | **Pure Directed PPR Asymmetry:** $\pi_B(A) - \pi_A(B)$ *(zero LLM calls)* | Isolates how much prerequisite direction lives purely in Markov-chain graph topology |
| **V1** | Zero-shot LLM with concept names $(A, B)$ only (strict JSON output) | Parametric LLM baseline without retrieval |
| **V2** | `V1` + top-$k$ chunks from **Flat Vector RAG** | Standard dense RAG comparator |
| **V3** | **`V1` + top-$k$ chunks from HippoRAG PPR** *(identical LLM, prompt & $k$ as `V2`)* | **Main controlled ablation** isolating graph-diffusion retrieval vs. flat vector retrieval |

**End-to-End Application Demo (Streamlit):**
Using the winning judge on my MA439 lecture notes (local, gitignored), a Streamlit app extracts concepts, predicts prerequisite edges, breaks cycles via a minimum-confidence heuristic (logged transparently), and renders a **Descartes/Musk layered Semantic Tree** (Layer 0 = first-principles roots in the notes $\to$ Trunk $\to$ Target Leaf) with clickable, page-cited First-Principles Cards and source provenance.

---

## 4. Data & Frozen Evaluation Protocol

- **Labeled Dataset:** **LectureBank NLP** (Li et al., AAAI 2019; `Yale-LILY/LectureBank`), containing 208 NLP/AI concepts and ~42,750 human-labeled prerequisite pairs (~2.2% positives). Fetched lawfully by script; raw files never committed.
- **Retrieval & Graph Corpus:** The 208 linked **Wikipedia articles** (CC BY-SA), fetched via the Wikipedia API (text chunks + internal hyperlinks between the 208 concepts).
- **Frozen Splits (`seed = 439`):**
  - **Locked Test Set (1,200 pairs):** 300 positives + **300 reversed positives** ($B \to A$, directly testing direction) + 600 random negatives. Untouched until all hyperparameters and prompts are frozen.
  - **Dev Set (400 pairs):** Same 1:1:2 structure for tuning $\tau$, $\alpha$, $k$, and prompt format.
  - **Train Set:** Remaining pairs, used *only* to fit `B1`.
  - **Leakage control:** No unordered pair $\{A, B\}$ appears across splits (enforced by automated unit tests). Known limitations documented: ~24 bidirectional noisy annotations, pair-level concept overlap, 25% vs. 2.2% prevalence adjustment, and potential LLM pretraining contamination.

---

## 5. Evaluation Metrics & Error Analysis Plan

- **Retrieval Metrics (scored independently of LLM):** `Recall@1/3/5`, `MRR`, and **bridge-passage hit rate** (Flat vs. PPR).
- **Generation / End-to-End Metrics:** Precision, Recall, F1 (positive class), **Direction Accuracy**, PR-AUC, 95% bootstrap CIs (1,000 resamples), paired **McNemar's test**, plus operational metrics (tokens, £/pair, p50/p95 latency).
- **Error Analysis:** Manual categorization of **60 test errors** into 6 failure modes (*related-not-prerequisite, direction reversed, transitive/too-distant, label noise, concept ambiguity, retrieval miss*), comparing how the error mix shifts between `V2` and `V3`.

---

## 6. Risk Analysis & Responsible AI Plan

- **Reliability & Hallucination:** Expose edge confidence, PPR path provenance, and cycle-breaking logs; manually audit 10 generated demo cards against exact source pages.
- **Privacy & Copyright:** Keep lecture notes local and gitignored; disclose exactly what text chunks are sent to external LLM APIs (and document a local Ollama alternative); ship lawful fetch scripts rather than redistributing LectureBank, Wikipedia, or course PDFs.
- **Security (Prompt Injection):** Wrap retrieved text strictly as data with Pydantic schema validation, plus an automated prompt-injection test case simulating malicious instructions inside an uploaded PDF.
- **Bias, Misuse & Governance:** Acknowledge English/Western curriculum framing; warn against treating automated prerequisite maps as infallible syllabi; enforce hard £10 API cap, deterministic disk cache, and full run provenance logging.

---

## 7. Staged 7-Day Build Plan (Current Status)

| Stage | Deliverable | Status |
|---|---|---|
| **Stage 0** | Spec, Preliminary Checkpoint Proposal, private GitHub repo (`LearnAI`), CI | **Done** |
| **Stage 1** | Fetch LectureBank + Wikipedia, freeze leakage-tested splits (`seed=439`) | Next (Day 1) |
| **Stages 2–3** | Unit-tested metrics + `B0` (Cosine) & `B1` (L2 Logistic Regression) on dev | Day 2 |
| **Stage 4** | Dual-Node KG + HippoRAG PPR solver (`B2`) + standalone retrieval evaluation | Day 3 |
| **Stage 5** | Cached LLM judge (`V1`, `V2`, `V3`), 50-pair cost pilot & dev comparison | Day 4 |
| **Stage 6** | Single locked test run across all 6 methods + bootstrap CIs & McNemar | Day 5 |
| **Stages 7–8** | 60-error audit + Streamlit Semantic Tree demo on MA439 notes | Day 6 |
| **Stage 9** | Prompt-injection test, card audit, clean-clone verification & report assembly | Day 7 + Week 10 |
