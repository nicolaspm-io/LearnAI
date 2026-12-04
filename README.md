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

*This map is illustrative, not a model output. `Hebbian theory -> Artificial neural network` is one of the hand-labelled probe positives; in the locked run all three `gpt-4.1` variants rejected it (p_yes = 0.20 each), and only `B1_Bilinear` and `B2_norm` accepted it.*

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

At the extreme $\alpha = 1, \beta = 0$ the graph walk switches off and `V3` reduces to a **dense lookup on the joint relational query**: a close cousin of Flat RAG, not an exact copy, because `V2` also spends two of its four slots on separate *A* and *B* queries, while `V3` always applies $\sqrt{L}$ article-length normalisation and a two-passages-per-article cap. Lowering $\alpha$ lets the walk travel across multi-hop conceptual bridges. The locked run uses $\alpha = 0.15$, $\beta = 0.5$, $k = 4$: $\alpha$ was chosen on dev (0.15 and 0.50 tied), and $\beta$ was fixed in advance, not tuned.

---

## What the Study Found (In Plain English)

Rather than chasing an inflated leaderboard number, we audited the benchmark itself first—and uncovered four clear lessons about how AI models judge prerequisites:

1. **Benchmarks can reward "memorizing famous roots" over real understanding:** A handful of broad hubs (*Probability*, *Linear Algebra*, *Relational Databases*, ...) dominate the labels: the top-10 training hubs are the source of 67% of training positives and 64% of `test_seen` positives. A baseline that knows *zero* meaning—only concept IDs—scores well on seen concepts simply by guessing *"if A is famous, say yes"* (0.80 F1 on seen concepts), drops to 0.53 on held-out unseen concepts, and **collapses to 0.075 F1 on unseen pairs whose source is not a hub.** The zero-semantics `DegreePrior` still has the best *overall* unseen F1 (0.695), because 44% of unseen positives still start at a hub.
2. **Graph diffusion finds more graph-defined bridge passages, but covers both endpoints less often:** Evaluated purely as a retriever (zero LLM calls, `results/test_retrieval_ablation.json`), the locked `V3` setting ($\beta = 0.5$) retrieves a bridge passage for **40/133** unseen positives vs. **32/133** for `V2`, and an *implicit* bridge (no direct Wikipedia link between the pair) for 5/75 vs. 2/75; on `test_seen` it ties `V2` (23/240 each). A pure-graph variant ($\beta = 1.0$, measured post hoc and never run through the LLM) reaches 51/133. Two caveats: a *bridge* is defined by the knowledge graph's own mention links, the same links the walk travels, so the metric favours `V3` by construction; and `V3`'s four passages cover *both* endpoint concepts far less often than `V2`'s (32% vs. 80% of seen positives). Hub drift stays at or below 2.6% for every method at $k = 4$.
3. **End to end, HippoRAG 2 and Flat RAG tie, and the LLM judges are precise but conservative:** On `test_seen` the three `gpt-4.1` variants score 0.48–0.52 F1 (precision 0.91–0.92, recall 0.32–0.36), about 0.28 below the identity baselines, largely because they reject the broad hub labels those baselines memorise (the error audit codes 40 of 60 sampled `V3` errors as over-broad hub labels). On held-out unseen concepts `V3` and `V2` are tied overall (0.611 vs. 0.600 F1, McNemar $p = 1.0$). In an exploratory, post-hoc subgroup of unseen pairs whose source is not a hub, `V3` has the highest F1 of the nine methods (0.661 vs. 0.598 for `V2`; paired-bootstrap 95% CI for the difference [+0.015, +0.119], but McNemar $p = 0.18$ on only 9 discordant pairs), so it is a lead worth testing, not an established result.
4. **A tiny asymmetric role-projection beats ID memorisation:** For a linear classifier on $[e_A, e_B, e_A - e_B, e_A \odot e_B]$ the direction score is $f(A,B) - f(B,A) = (w_1 - w_2 + 2w_3)^T (e_A - e_B) = r(A) - r(B)$: one global rank per concept, so it can only order concepts along a single axis. A lightweight **low-rank bilinear head** ($(U e_A)^T (V e_B)/\sqrt{r}$ plus linear terms, $r = 16$; $A$ is projected into a *foundation role*, $B$ into a *target role*) adds the antisymmetric term $e_A^T (U^T V - V^T U)\, e_B/\sqrt{r}$. Trained in two seconds on a laptop CPU, it beats `OneHotID` on unseen concepts (0.690 vs. 0.530 F1; +0.16, 95% CI [+0.07, +0.24] when resampling the 20 held-out concepts), but its gain over the linear `B1` (+0.024) is not statistically significant.

| Standalone Retrieval: Finding Relational Bridges | Hub Shortcuts vs. Unseen Generalization |
|---|---|
| ![Standalone Retrieval Ablation](results/figures/fig3_retrieval_diagnostics.png) | ![Seen vs Unseen Generalization](results/figures/fig2_baseline_comparison.png) |

*(Full locked evaluation metrics, confidence intervals, paired significance tests, PPR scaling benchmarks up to 200k nodes, and the 60-error manual audit live in [`results/`](results/).)*

---

## Glass-Box Semantic Tree Explorer (`app/streamlit_app.py`)

To turn these ideas into a calm, practical study tool rather than another chat box, [`app/streamlit_app.py`](app/streamlit_app.py) builds an interactive **First-Principles Semantic Tree**:

- **Root-to-Leaf Layered Map:** Pick any target concept (e.g., *Backpropagation*, *Attention Models*, or *Memory Consolidation*) and see its prerequisite path arranged from **Layer 0 Foundations** upward—with any broken graph cycles logged transparently.
- **Live $\alpha$ Focus Dial:** Slide the Markov restart rate $\alpha \in [0.05, 0.85]$ in real time (~1 ms on CPU) to watch attention shift from tight local definitions to multi-hop bridges.
- **Side-by-Side Glass-Box Inspector:** Click any prerequisite arrow to read the exact Wikipedia passages the Flat RAG (`V2`) and HippoRAG 2 (`V3`) judges saw in the locked run, with concept mentions highlighted (pairs outside the evaluated splits fall back to a clearly labelled live retrieval).
- **Honest edges:** Gold-labelled prerequisites that `V3` rejected are drawn as dashed amber edges (sidebar toggle), so the map never shows a rejected edge as a model prediction.
- **"What Am I Ready to Learn Next?" Frontier:** Check off the foundations you already understand, and the tree grays out mastered roots while lighting up the exact next concepts unlocked for you.

---

## Quickstart & Repository Guide

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,openai]"
cp .env.example .env   # optional: only needed if running new live LLM evaluations

# Run the 24 unit tests & linter
pytest
ruff check src scripts tests app

# Recompute post-hoc statistics & figures from committed results (no API calls, no raw data)
python scripts/supplementary_stats.py
python scripts/summarize_error_audit.py
python scripts/make_figures.py

# Open the interactive Semantic Tree app (needs the raw data: see "Reproducing from Scratch")
streamlit run app/streamlit_app.py
```

### Project Layout
- [`docs/PHILOSOPHICAL_FOUNDATIONS.md`](docs/PHILOSOPHICAL_FOUNDATIONS.md) — Essay on first principles, *dissociated certainty*, cognitive atrophy, and convivial AI.
- [`src/learnai/`](src/learnai/) — Clean, framework-free Python modules (`data.py`, `embeddings.py`, `baselines.py`, `kg.py`, `retrieval.py`, `llm.py`, `metrics.py`, `stats.py`).
- [`app/streamlit_app.py`](app/streamlit_app.py) — Interactive Glass-Box Semantic Tree & study-frontier explorer.
- [`data/splits/`](data/splits/) — Deterministic, leakage-free splits + SHA-256 `manifest.json` *(raw datasets & `.env` stay gitignored)*.
- [`results/`](results/) — Locked evaluation outputs, 60-error audit (`error_sample_60.csv`), scaling curve, and figures.
- [`tests/`](tests/) — 24 automated tests covering zero split leakage, manifest hashes, PageRank math, baselines, and prompt-injection isolation.

### Reproducing from Scratch

Raw data, processed corpora and caches are gitignored, so a fresh clone needs the steps below, in order. Steps marked **paid** call the OpenAI API (needs `.env`) and **overwrite the locked files in `results/`**; the LLM disk cache is not shipped, so re-running them makes fresh calls whose judgments can differ. To re-check the published numbers, skip the paid steps.

```bash
python scripts/fetch_lecturebank.py      # LectureBank CSVs + SHA-256 check -> data/raw/
python scripts/fetch_wikipedia.py        # 208 NLP articles (MediaWiki API) -> data/raw/wiki/
python scripts/fetch_neuro_probe.py      # 11 neuroscience articles -> data/raw/wiki_neuro/
python scripts/build_concept_defs.py     # concepts.json + lead definitions -> data/processed/
python scripts/make_splits.py            # chunks.jsonl; rewrites data/splits/
git diff --stat data/splits              # must print nothing (frozen, hash-checked splits)
python scripts/run_b0_b1.py              # dev: DegreePrior, OneHotID, B0, B1, B1_Bilinear (encodes embeddings on first run)
python scripts/run_b2_and_retrieval.py   # dev: B2_norm + alpha selection
python scripts/run_eval.py --mode dev --provider openai --model gpt-4.1 --v3-alpha 0.15    # paid, about GBP 2.4
python scripts/run_eval.py --mode test --provider openai --model gpt-4.1 --v3-alpha 0.15 --max-budget-gbp 12    # paid, about GBP 10.3 (the locked run)
python scripts/evaluate_test_baselines.py      # baselines on test + summary.csv and significance_tests.json
python scripts/run_test_retrieval_ablation.py  # retrieval-only ablation (no LLM)
python scripts/summarize_error_audit.py        # after hand-coding results/error_sample_60.csv
python scripts/supplementary_stats.py          # post-hoc robustness statistics
python scripts/benchmark_scaling.py            # PPR latency, 2k -> 200k nodes
python scripts/make_figures.py
```

`run_eval.py --mode test` never overwrites an existing hand-coded `results/error_sample_60.csv`. On CPU the first embedding pass with `BAAI/bge-large-en-v1.5` takes several minutes; `scripts/colab_embed_bge_large.py` does it on a GPU instead.
