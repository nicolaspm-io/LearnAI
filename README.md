# LearnAI — First-Principles Semantic Trees

**Using Brain-Inspired Graph Memory ([HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG)) to Map Knowledge from the Ground Up—Without the Chatbot Loop**

*Capstone study by Nicolás Padilla Maier · MA439: A Mathematical Approach to Generative AI · London School of Economics (Autumn 2026)*

---

## Why This Exists: Stepping Out of the Prompt Loop

Studying dense technical subjects today—especially as a student with exams approaching—often comes with a quiet, persistent **orientation anxiety**. Information is everywhere, yet everything feels fragmented and unstructured: *What actually depends on what? Which ideas are foundational roots, and which are surface details? Where do I actually start?*

Ironically, modern AI chatbots often make that anxiety worse. When we feel stuck, we prompt—and get back an instant, polished explanation. When that explanation uses three more unfamiliar terms, we prompt again. Very quickly, studying turns into **spinning in loops at the surface level**: accumulating isolated answers ("leaves") without ever building the underlying structure ("trunk and roots"). Philosophers of technology have warned about versions of this trap for decades—from Nicholas Carr's *cognitive atrophy* and Albert Borgmann's *device paradigm* to what might be called **dissociated certainty**: feeling fluent because an interface handed us a clean paragraph, while our own mental model underneath remains fragile.

**LearnAI grew out of slowing down and putting together three things I genuinely care about in one small, honest study:**

1. **Learning from First Principles (Without Pretending Everything Is an Axiom):** From Aristotle's *archai* (*Posterior Analytics*) and Descartes' *Tree of Philosophy* to Elon Musk's *semantic tree* and Richard Feynman's *structural understanding*, durable learning works upward from foundations. At the same time, history from Leibniz to Gödel teaches humility: total axiomatization of all knowledge fails, **but partial, domain-scoped maps are extraordinarily useful.**
2. **How the Brain Organizes Concepts:** Human memory does not store knowledge as disconnected text chunks. Neurobiologically, the **hippocampus** acts as a relational index binding distributed neocortical representations across contexts—allowing us to bridge ideas that never appeared in the same sentence. That biological mechanism directly inspired **[HippoRAG / HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG)**, and motivated including a cross-domain **Neuroscience $\leftrightarrow$ AI** concept bridge inside this project.
3. **Convivial AI Over Mental Atrophy:** Borrowing Ivan Illich's idea of *convivial tools*, AI in education shouldn't be an oracle that thinks *for* you. It should be an inspectable **glass-box scaffold**—surfacing prerequisites, confidence, raw source passages, and broken cycles so *you* build, question, and own the map.

*(For the deeper philosophical essay behind this project, see [`docs/PHILOSOPHICAL_FOUNDATIONS.md`](docs/PHILOSOPHICAL_FOUNDATIONS.md).)*

---

## Inspiration: From Biological Memory to HippoRAG 2

Standard Retrieval-Augmented Generation (**Flat Vector RAG**) shreds documents into isolated passages and retrieves whichever chunks look closest in embedding space—mirroring fragmented, surface-level lookup.

Inspired by **[HippoRAG 2 (OSU-NLP-Group/HippoRAG)](https://github.com/OSU-NLP-Group/HippoRAG)**, LearnAI models a technical domain as a **Dual-Node Concept–Passage Knowledge Graph**, using **Personalized PageRank (PPR)** random walks to diffuse attention across explicit conceptual links and surface the *bridge passages* that explain how an advanced idea ($B$) rests on a foundational one ($A$).

![HippoRAG Biological vs Graph Indexing](docs/assets/hipporag_architecture.jpg)
*Figure 1: Offline hippocampal indexing and online associative retrieval in [HippoRAG / HippoRAG 2](https://github.com/OSU-NLP-Group/HippoRAG) versus standard flat RAG.*

### Two-Axis Concept Mapping: Deeper Roots & Cross-Subject Bridges

Rather than locking knowledge inside narrow course silos, a graph index lets us map concepts along two axes:
- **Vertically (Roots $\to$ Leaves):** Tracing specialized topics (*Seq2seq*, *Backpropagation*, *Variational Autoencoders*) down to core foundations (*Probability*, *Linear Algebra*, *Chain Rule*, *Information Theory*).
- **Horizontally (Across Disciplines):** Connecting separate fields that share structural roots—such as tracing biological learning (*Cell $\to$ Neuron $\to$ Synapse $\to$ Synaptic Plasticity $\to$ Hebbian Theory*) directly into machine learning (*Artificial Neural Networks*).

```mermaid
flowchart LR
    subgraph NEURO["Neuroscience & Biological Memory"]
        N1["Cell"] --> N2["Neuron"]
        N2 --> N3["Synapse"]
        N3 --> N4["Synaptic Plasticity"]
        N4 --> N5["Hebbian Theory"]
        N4 --> N6["Long-Term Potentiation"]
        N6 --> N7["Memory Consolidation"]
    end

    subgraph MATH_AI["Mathematics & Machine Learning"]
        M1["Linear Algebra"] --> M3["Artificial Neural Network"]
        M2["Probability"] --> M4["Cross Entropy"]
        M3 --> M5["Backpropagation"]
        M4 --> M6["Seq2seq & Attention"]
        M5 --> M6
    end

    N5 ==>|"Cross-Domain Bridge"| M3
```

---

## System Architecture: How LearnAI Works

LearnAI takes a domain of concepts and reference articles (208 NLP/AI topics from LectureBank + 11 Neuroscience topics, grounded in 3,381 boilerplate-cleaned Wikipedia passages), builds both a **dense vector index** (`BAAI/bge-large-en-v1.5`) and an **undirected Concept–Passage Knowledge Graph**, and evaluates how well different architectures recover true prerequisite dependencies ($A \to B$, *"must a learner understand $A$ before $B$?"*).

```mermaid
flowchart LR
    subgraph DATA["1. Domain Corpus & Clean Splits"]
        WIKI["Wikipedia Articles\n(208 AI/NLP + 11 Neuro\n3,381 clean passages)"]
        SPLITS["Leakage-Free Splits\nSeen, Held-Out Unseen Concepts,\n& Wiki-Linked Hard Negatives"]
    end

    subgraph MEMORY["2. Dual Non-Parametric Memory"]
        VEC["Dense Embedding Space\n(bge-large 1024-d\nNames, Definitions & Chunks)"]
        KG["Concept-Passage Graph\n(Undirected Membership,\nMention & Synonym Links)"]
    end

    subgraph JUDGE["3. Controlled Retrieval & Judgment"]
        V2["Flat Vector RAG\n(Isolated + Joint Search)"]
        V3["HippoRAG 2 Diffusion\n(Hybrid Concept + Dense PPR)"]
        LLM["Glass-Box LLM Judge\n(Grounded JSON + Citations\n+ Confidence Score)"]
    end

    subgraph APP["4. Convivial Study Map"]
        TREE["Layered Semantic Tree\nLayer 0 Foundations -> Target\n+ Ready-to-Learn Frontier"]
    end

    WIKI --> VEC & KG
    SPLITS --> V2 & V3
    VEC --> V2 & V3
    KG --> V3
    V2 & V3 --> LLM --> TREE
```

---

## Flat Vector Search vs. HippoRAG 2 Graph Diffusion

To make the comparison fair, both **Flat RAG (`V2`)** and **HippoRAG 2 (`V3`)** use the exact same embeddings, the exact same 4-passage context budget, and the exact same LLM judge. Only *how they recall evidence* changes:

```mermaid
flowchart TD
    Q["Candidate Prerequisite Pair: must I learn A before B?"] --> FLAT & HIPPO

    subgraph FLAT["Flat Vector RAG (Surface Lookup)"]
        F1["Embed queries for A, B,\nand 'How does B depend on A?'"] --> F2["Nearest-neighbour cosine lookup\nin flat chunk table"] --> F3["Top-4 chunks\n(Often isolated definitions of A and B)"]
    end

    subgraph HIPPO["HippoRAG 2 (Associative Graph Walk)"]
        H1["Seed walk on Concept Nodes {A, B}\n+ Top Dense Passages"] --> H2["Personalized PageRank walk\nacross Concept <-> Passage links"] --> H3["Length-normalized Top-4 chunks\n(Surfaces passages bridging A and B)"]
    end

    F3 & H3 --> OUT["Same Glass-Box Judge -> Edge Confidence + Cited Passages"]
```

Mathematically, **HippoRAG 2** seeds Personalized PageRank with a hybrid teleportation vector combining structural concept nodes and dense passage affinities:

$$\mathbf{s} = \beta \, \mathbf{s}_{\text{concept}}(A, B) + (1 - \beta) \, \mathbf{s}_{\text{dense}}(A, B), \qquad \pi = (1 - \alpha) P^T \pi + \alpha \mathbf{s}$$

Notice how clean this unification is: setting $\alpha = 1, \beta = 0$ turns off the graph walk completely and **recovers Flat Vector RAG as an exact special case**—while lowering $\alpha$ lets the walk travel across multi-hop conceptual bridges.

---

## What the Study Found (In Plain English)

Rather than chasing an inflated leaderboard number, we audited the benchmark itself first—and uncovered four clear lessons about how AI models judge prerequisites:

1. **Benchmarks can reward "memorizing famous roots" over real understanding:** In standard prerequisite datasets, a handful of broad hubs (*Probability*, *Linear Algebra*, *Relational Databases*) account for ~70% of positive links. A baseline that knows *zero* meaning—only concept IDs—scores well on seen concepts simply by guessing *"if A is famous, say yes,"* **before collapsing completely (7.5% F1) on non-hub, unseen concepts.**
2. **Graph diffusion genuinely finds far more conceptual bridges than flat vector search:** Evaluated purely as a retriever (with zero LLM involvement), **HippoRAG graph diffusion surfaces 1.5× to 3.4× more relational and implicit multi-hop bridge passages** than Flat Vector RAG, while article-length normalization keeps hub drift under 2%.
3. **Where HippoRAG 2 shines end-to-end is on *unseen, non-hub* concepts:** When judging familiar hub topics, a frontier LLM already knows enough from pretraining that Flat RAG and HippoRAG tie. **When hub shortcuts disappear on held-out unseen concepts, HippoRAG 2 emerges #1 across all nine tested methods**, pairing high real-world precision with grounded citations.
4. **Learning a tiny asymmetric role-projection beats linear classifiers on embeddings:** Standard linear classifiers on $[e_A, e_B, e_A - e_B]$ mathematically collapse into a 1D global popularity rank. Training a lightweight **low-rank asymmetric bilinear projection** ($(U e_A)^T (V e_B)$, mapping $A$ into a *foundation role* and $B$ into a *target role*) significantly outperforms ID memorization on unseen concepts in two seconds on a laptop CPU.

| Standalone Retrieval: Finding Relational Bridges | Hub Shortcuts vs. Unseen Generalization |
|---|---|
| ![Standalone Retrieval Ablation](results/figures/fig3_retrieval_diagnostics.png) | ![Seen vs Unseen Generalization](results/figures/fig2_baseline_comparison.png) |

*(Full locked evaluation metrics, confidence intervals, paired significance tests, PPR scaling benchmarks up to 200k nodes, and the 60-error manual audit live in [`results/`](results/).)*

---

## Glass-Box Semantic Tree Explorer (`app/streamlit_app.py`)

To turn these ideas into a calm, practical study tool rather than another chat box, [`app/streamlit_app.py`](app/streamlit_app.py) builds an interactive **First-Principles Semantic Tree**:

- **Root-to-Leaf Layered Map:** Pick any target concept (e.g., *Backpropagation*, *Attention Models*, or *Memory Consolidation*) and see its prerequisite path arranged from **Layer 0 Foundations** upward—with any broken graph cycles logged transparently.
- **Live $\alpha$ Focus Dial:** Slide the Markov restart rate $\alpha \in [0.05, 0.85]$ in real time (~1 ms on CPU) to watch attention shift from tight local definitions to multi-hop bridges.
- **Side-by-Side Glass-Box Inspector:** Click any prerequisite arrow to read the exact Wikipedia passages retrieved by Flat RAG vs. HippoRAG 2, with bridge mentions highlighted.
- **"What Am I Ready to Learn Next?" Frontier:** Check off the foundations you already understand, and the tree grays out mastered roots while lighting up the exact next concepts unlocked for you.

---

## Quickstart & Repository Guide

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,openai]"
cp .env.example .env   # optional: only needed if running new live LLM evaluations

# Run the 23 unit tests & linter
pytest
ruff check src scripts tests

# Regenerate figures & open the interactive Semantic Tree app
python scripts/make_figures.py
streamlit run app/streamlit_app.py
```

### Project Layout
- [`docs/PHILOSOPHICAL_FOUNDATIONS.md`](docs/PHILOSOPHICAL_FOUNDATIONS.md) — Essay on first principles, *dissociated certainty*, cognitive atrophy, and convivial AI.
- [`src/learnai/`](src/learnai/) — Clean, framework-free Python modules (`data.py`, `embeddings.py`, `baselines.py`, `kg.py`, `retrieval.py`, `llm.py`, `metrics.py`, `stats.py`).
- [`app/streamlit_app.py`](app/streamlit_app.py) — Interactive Glass-Box Semantic Tree & study-frontier explorer.
- [`data/splits/`](data/splits/) — Deterministic, leakage-free splits + SHA-256 `manifest.json` *(raw datasets & `.env` stay gitignored)*.
- [`results/`](results/) — Locked evaluation outputs, 60-error audit (`error_sample_60.csv`), scaling curve, and figures.
- [`tests/`](tests/) — 23 automated tests covering zero split leakage, manifest hashes, PageRank math, baselines, and prompt-injection isolation.
