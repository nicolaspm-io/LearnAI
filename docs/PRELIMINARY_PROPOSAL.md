> **Historical planning document (superseded).** Numbers and plans below predate the locked test run and the 4 Dec 2026 audits. For current results see `README.md` and `results/`.

# Preliminary Project Proposal & Checkpoint — LearnAI

**Course:** MA439 — A Mathematical Approach to Generative AI (LSE, Department of Mathematics, Autumn 2026)  
**Author:** Nicolás Padilla Maier  
**Repository:** `github.com/nicolaspm-io/LearnAI`  
**Status:** Preliminary Checkpoint Submission (Problem formulation, philosophical framing, empirical tension, mathematical design, baselines, frozen evaluation protocol, and risk framework finalized; staged implementation starting next).

---

## 1. Problem Statement, Philosophy & Ambition

When learners enter a demanding technical domain—such as generative AI, probability, or quantitative finance—the deepest hidden barrier is rarely access to information. It is **the orientation tax**: figuring out *what* each concept actually depends on, *which* ideas are genuine foundations ("roots") versus surface details ("leaves"), and *how* ideas across chapters connect.

This challenge sits at the heart of a long intellectual tradition:
- **René Descartes** (*Principles of Philosophy*, 1644) pictured knowledge as a living tree—foundational roots supporting a unified trunk from which specialized branches grow.
- **Elon Musk** popularized this as a **semantic tree**: secure the trunk and major branches before attempting to hang the leaves, or there is nothing for details to anchor to.
- **Charlie Munger** (*latticework of mental models*) and **Richard Feynman** (*structural vs. nominal understanding*) warned that memorizing isolated terminology without underlying dependency structure produces fragile knowledge that fails to transfer.

Most contemporary GenAI study tools intensify this problem rather than solving it. Acting as answer vending machines powered by flat vector search, they return polished, isolated explanations—handing learners "leaves" faster while leaving their underlying conceptual map fragmented.

**The Ambition of LearnAI:** Rather than answering isolated questions, LearnAI explores using modern graph-structured memory architectures (**HippoRAG / Knowledge Graphs**) as a **cognitive cartographer**—automatically curating a technical field from the ground up into a layered, inspectable semantic tree. By removing the friction of structural orientation and surfacing cross-concept bridges, the goal is to make learning dramatically more efficient and help humans develop deeper, more connected intelligence: spotting structural links across ideas that typically take years of unguided study to discover.

**Primary Users & Decision Context:**
- **Primary users:** Self-directed university students mastering dense technical subjects from first principles.
- **Secondary users:** Course instructors auditing whether a syllabus respects conceptual dependencies.
- **Decision stakes:** A curated semantic tree is only as valuable as its directed links. A false prerequisite wastes study time on unnecessary detours; a missing or reversed prerequisite drops a learner into advanced material without its foundations, corrupting their mental model.

---

## 2. Genuine Empirical Question & Scientific Tension

Automating a first-principles semantic tree depends on one foundational judgment: *"Must a learner understand concept $A$ before concept $B$?"* At first glance, graph-based retrieval (**HippoRAG**) might appear obviously superior to standard **Flat Vector RAG** for this task. **In reality, the outcome is genuinely uncertain because each method suffers from an opposite structural failure mode:**

- **Flat Vector RAG's failure mode — *Symmetric Tunnel Vision*:** Cosine similarity is mathematically symmetric ($\cos(\mathbf{e}_A, \mathbf{e}_B) = \cos(\mathbf{e}_B, \mathbf{e}_A)$) and retrieves isolated definitions of $A$ and $B$ independently, often missing the relational bridge showing *how* $B$ builds on $A$.
- **HippoRAG's failure modes — *Hub Drift, Sibling Confusion, and Transitive Over-Expansion*:** Random walks over a knowledge graph (Personalized PageRank) can get pulled toward high-degree generic hubs (*Mathematics*, *Algorithm*, *Probability*), amplify co-occurring **sibling** topics (*Precision* vs. *Recall*) that are merely related rather than dependent, or diffuse too many hops away—blurring distant transitive ancestors into *direct* prerequisites and hurting precision.

> **Primary Empirical Question:** *To build trustworthy first-principles semantic trees that help humans learn complex domains from the ground up, can an LLM accurately separate true directed prerequisites ($A \to B$) from mere topical similarity—and does graph-based HippoRAG retrieval (Personalized PageRank over a Concept–Passage Graph) improve prerequisite judgment over standard Flat Vector RAG under an identical LLM and context budget, or do hub drift and multi-hop over-expansion offset its structural advantage?*

**Pre-registered Success Criteria (fixed on dev before touching the locked test set):**
1. **Main controlled ablation (`V3` vs. `V2`):** Compare HippoRAG PPR against Flat Vector RAG with paired **McNemar's test** ($p < 0.05$) and 95% bootstrap confidence intervals on F1 and Direction Accuracy, plus an ablation over the Markov restart rate $\alpha$ (which directly governs hop depth).
2. **Grounding & baseline checks:** Evaluate whether retrieval grounding (`V2`/`V3`) outperforms zero-shot LLM judgment (`V1`) and all non-LLM baselines (`B0`, `B1`, `B2`).
3. **Separate retrieval quality:** Evaluate retrieval independently (`Recall@5 >= 0.85`, `MRR`, bridge-passage hit rate, and hub-noise diagnostics).
4. **Operational discipline & honesty:** Keep total API spend under £10 via disk caching; report null, mixed, or trade-off results (e.g., higher recall vs. lower precision) transparently and diagnose them mathematically.

---

## 3. Mathematical & Architectural Design

### 3.1 Dual-Node Concept–Passage Knowledge Graph (HippoRAG 2 Style)
We build a lightweight heterogeneous graph $G = (V_C \cup V_P, E)$ connecting Concept nodes $V_C$ and text-passage nodes $V_P$ through three edge types:
1. **Membership edges** ($V_C \leftrightarrow V_P$): linking each concept to chunks from its own article/section.
2. **Directed mention/hyperlink edges** ($p \in V_P \to c \in V_C$): linking a passage inside topic $Y$ to concept $c$ whenever $Y$'s text cites or references $c$ (capturing directional dependence: advanced topics reference foundational roots far more often than the reverse).
3. **Synonymy edges** ($c_i \leftrightarrow c_j$): connecting concept pairs whose embedding cosine similarity exceeds $\tau_{\text{syn}}$.

### 3.2 Personalized PageRank (Markov Chain Diffusion)
Let $P = D^{-1}A$ be the row-stochastic transition matrix of $G$ and $\mathbf{s}$ a query-seeded personalization vector ($\|\mathbf{s}\|_1 = 1$). Personalized PageRank computes the stationary distribution $\pi$ of a random walk with restart probability $\alpha \in (0, 1)$:
$$\pi = (1 - \alpha) P^T \pi + \alpha \mathbf{s} \quad \Longleftrightarrow \quad \pi = \alpha \left(I - (1 - \alpha) P^T\right)^{-1} \mathbf{s}$$
Solved via power iteration in `scipy.sparse`/`numpy`, $\alpha$ provides an explicit mathematical knob over the **tunnel-vision vs. over-expansion trade-off**: high $\alpha$ stays tight around direct definitions; low $\alpha$ diffuses deeper along multi-hop concept chains.

### 3.3 What Is Trained vs. Pre-Trained vs. Tuned (Flat RAG vs. HippoRAG Breakdown)

A key design principle of LearnAI is **modest, reproducible compute on a standard laptop CPU—no neural network training, no LLM fine-tuning, and no GPU required.** Every model and hyperparameter role is explicit:

| Component | Training / Compute | Exact Model, Data Structure & Tuned Parameters |
|---|---|---|
| **Embeddings (`B0`, `B1`, `V2`, `V3`)** | **Frozen (pre-trained, local CPU)** | `BAAI/bge-small-en-v1.5` (33M params, 384-dim) encodes all 208 concept names and ~2,000 Wikipedia chunks once (~30s on CPU) into a cached `numpy` matrix $E \in \mathbb{R}^{N \times 384}$. Fallback: `bge-base-en-v1.5` if dev `Recall@5 < 0.85`. |
| **LLM Judge (`V1`, `V2`, `V3`)** | **Frozen (API, disk-cached)** | One compact instruction-tuned LLM (e.g., `gpt-4o-mini`, `claude-haiku`, or `gemini-flash`) with an identical prompt and strict Pydantic JSON schema across `V1`/`V2`/`V3`. Every response is cached to disk (<£10 total budget). |
| **Baseline `B0` (Cosine)** | **No training** (1 scalar tuned on `dev`) | Computes $\cos(\mathbf{e}_A, \mathbf{e}_B)$ from frozen embeddings; tunes decision threshold $\tau$ on `dev`. |
| **Baseline `B1` (L2 LogReg)** | **Trained on `train` (~0.5s CPU)** | **The only trained model in the project:** `scikit-learn` L2-regularized Logistic Regression fit on $[\mathbf{e}_A, \mathbf{e}_B, \mathbf{e}_A - \mathbf{e}_B, \mathbf{e}_A \odot \mathbf{e}_B] \in \mathbb{R}^{1536}$; tunes regularization $C$ and threshold on `dev`. |
| **Baseline `B2` (Directed PPR)** | **No training** (zero LLM calls) | Runs sparse PPR seeded at $B$ vs. seeded at $A$ to compute $\pi_B(A) - \pi_A(B)$; tunes $\alpha$ and threshold on `dev`. |
| **Flat Vector RAG (`V2`)** | **No training** (exact matrix index) | **Offline:** L2-normalized chunk matrix $E \in \mathbb{R}^{N \times 384}$ (~2,000 chunks, ~300 tokens each). **Online:** retrieves top-$k/2$ cosine-nearest chunks for $A$ and top-$k/2$ for $B$ ($k$ total, deduplicated) and passes them to the frozen LLM judge. **Tuned on `dev`:** chunk budget $k \in \{4, 6\}$ and prompt wording. |
| **HippoRAG PPR (`V3`)** | **No training** (sparse graph + linear algebra, £0 indexing cost) | **Offline:** builds sparse `scipy.sparse` Concept–Passage graph $G = (V_C \cup V_P, E)$ from the same ~2,000 chunks + Wikipedia hyperlinks + synonymy edges, normalized to $P = D^{-1}A$ (~5s CPU). **Online:** seeds $\mathbf{s}$ on $\{A, B\}$, runs ~30–50 power iterations of $\pi = (1-\alpha)P^T\pi + \alpha\mathbf{s}$ (~20 ms CPU), ranks passage nodes $p \in V_P$ by $\pi_p$, and feeds the **exact same $k$-chunk budget** to the **exact same frozen LLM judge** as `V2`. **Tuned on `dev`:** restart rate $\alpha \in \{0.15, 0.30, 0.50\}$, synonymy cutoff $\tau_{\text{syn}} \in \{0.75, 0.80, 0.85\}$, and edge weights. |

### 3.4 Six-Method Controlled Evaluation Ladder

| ID | Method | Role in the Scientific Story |
|---|---|---|
| **B0** | Embedding cosine similarity (`BAAI/bge-small-en-v1.5`), threshold tuned on dev | Simple baseline; proves mathematically why symmetry caps direction accuracy at 0.50 |
| **B1** | L2 Logistic Regression on $[\mathbf{e}_A, \mathbf{e}_B, \mathbf{e}_A - \mathbf{e}_B, \mathbf{e}_A \odot \mathbf{e}_B]$ fit on `train` | Statistical learning baseline using the asymmetric difference $\mathbf{e}_A - \mathbf{e}_B$ |
| **B2** | **Pure Directed PPR Asymmetry:** $\pi_B(A) - \pi_A(B)$ *(zero LLM calls)* | Isolates how much directional prerequisite structure lives purely in Markov-chain topology |
| **V1** | Zero-shot LLM judging $(A, B)$ from names alone (strict JSON schema) | Measures what the LLM already knows parametrically |
| **V2** | `V1` + top-$k$ chunks from **Flat Vector RAG** | Standard dense RAG comparator |
| **V3** | **`V1` + top-$k$ chunks from HippoRAG PPR** *(identical LLM, prompt & $k$ as `V2`)* | **Main controlled ablation** testing whether graph-diffusion memory beats flat retrieval |

### 3.5 End-to-End Application Demo: Glass-Box Semantic Tree (Streamlit)
Applying the winning judge to MA439 lecture notes (kept local and gitignored) plus an optional open-license sample, a Streamlit app extracts concepts, predicts prerequisite links, breaks cycles transparently via a minimum-confidence heuristic, and arranges any target concept into **Descartes/Musk topological layers**:
- **Layer 0 (Roots / Course Foundations):** Concepts requiring nothing else in the notes (with clear scope labeling for external assumed prerequisites).
- **Intermediate Layers (Trunk & Branches):** Ordered building blocks leading to the target leaf.
- **Interactive Glass-Box Inspection:** Every arrow displays confidence, Flat-vs-HippoRAG evidence comparison, and exact source chunks; clicking any node opens a concise, page-cited **First-Principles Card** (*what it is at its simplest*, *why it exists*, *what it's built from*).

---

## 4. Data & Frozen Evaluation Protocol

- **Labeled Dataset:** **LectureBank NLP** (Li et al., AAAI 2019; `Yale-LILY/LectureBank`), providing 208 NLP/AI concepts and ~42,750 human-labeled prerequisite pairs (~2.2% natural positives). Fetched lawfully by script; raw files never committed.
- **Retrieval & Graph Corpus:** The 208 linked **Wikipedia articles** (CC BY-SA), fetched via the Wikipedia API (both chunked text and internal hyperlinks between the 208 concepts).
- **Frozen Splits (`seed = 439`):**
  - **Locked Test Set (1,200 pairs):** 300 positives + **300 reversed positives** ($B \to A$, directly testing directionality) + 600 random negatives. Strictly untouched until all prompts, thresholds, $k$, and $\alpha$ are frozen.
  - **Dev Set (400 pairs):** Same 1:1:2 structure for tuning and $\alpha$ ablation.
  - **Train Set:** Remaining pairs, used *exclusively* to fit `B1`.
  - **Leakage & limitations:** Zero unordered-pair $\{A, B\}$ overlap across splits (enforced by unit tests); explicit documentation of ~24 noisy bidirectional annotations, pair-level concept overlap, prevalence calibration (25% test vs. 2.2% natural via Bayes' rule), and potential LLM pretraining contamination.

---

## 5. Metrics & Error Analysis Plan

- **Retrieval Metrics (scored independently of the LLM):** `Recall@1/3/5`, `MRR`, **bridge-passage hit rate** (whether retrieved chunks link $A$ and $B$), and **hub/sibling noise rate** comparing Flat Cosine vs. HippoRAG PPR.
- **End-to-End Metrics:** Precision, Recall, F1 (positive class), **Direction Accuracy**, PR-AUC, 95% bootstrap CIs (1,000 resamples), paired **McNemar's test**, plus operational metrics (tokens, £/pair, p50/p95 latency).
- **Error Analysis:** Hand-code **60 test errors** into 6 categories (*sibling/related-not-prerequisite, direction reversed, transitive/too-distant, label noise, concept ambiguity, retrieval miss/hub drift*) and directly contrast how the failure profile shifts from `V2` (Flat RAG) to `V3` (HippoRAG PPR).

---

## 6. Risk Analysis & Responsible AI (Including Epistemic Risk)

- **Epistemic Risk — Cognitive Homogenization ("Thinking Like the Machine"):** The deepest philosophical trade-off of automated curriculum curation is that struggling to map concepts yourself is partly how humans build *original* mental models and unconventional cross-disciplinary insights. Delegating map-making to an AI accelerates efficiency, but risks locking learners into the machine's (and Wikipedia's / Western textbook's) single canonical ontology—so human thinking quietly converges toward how the machine structures knowledge. **Mitigation:** LearnAI is built as a **glass-box scaffold, not an oracle**: every edge exposes confidence, alternative paths, broken cycles, and raw source passages so learners actively interrogate, challenge, and reshape the map rather than accepting it passively.
- **Reliability & Hallucination:** Enforce grounded rationales with source chunk IDs and page citations; manually audit 10 generated demo cards against source pages and report faithfulness rate.
- **Privacy & Copyright:** Lecture notes stay local and gitignored; clearly disclose what text chunks are sent to external APIs (and document a local-model alternative); ship lawful fetch scripts rather than redistributing LectureBank, Wikipedia, or copyrighted PDFs.
- **Security (Prompt Injection):** Isolate retrieved text strictly as untrusted data with Pydantic JSON schema validation, verified by an automated prompt-injection test simulating malicious instructions embedded in an uploaded PDF.
- **Bias, Misuse & Governance:** Acknowledge English/Western curriculum bias; warn against uncritical instructor automation or student shortcutting; enforce a hard £10 API budget cap, deterministic disk cache, and full run provenance logging.
