> **Historical planning document (superseded).** Numbers and plans below predate the locked test run and the 4 Dec 2026 audits. For current results see `README.md` and `results/`.

# Stage 1 — Data Acquisition, Corpus Audit & Initial Empirical Insights

**Status:** Complete & unit-tested (`tests/test_splits.py` passing, `seed=439`). Raw datasets in `data/raw/` (gitignored); frozen splits & SHA-256 manifest committed in `data/splits/`.

## 1. Datasets Obtained
1. **LectureBank NLP (`Yale-LILY/LectureBank`):**
   - `208topics.csv`: **208 concepts** (IDs `2`–`209`) across NLP, ML, Deep Learning, and AI.
   - `prerequisite_annotation.csv`: **42,750 ordered pairs** $(A, B)$:
     - **921 positives (`1`, 2.15%)** — *"understand $A$ before $B$"*.
     - **41,829 negatives (`0`, 97.85%)**.
     - **12 bidirectional noisy pairs** (`24` positive rows where both $A \to B = 1$ and $B \to A = 1$, e.g. `BLEU <-> ROUGE`, `Latent Dirichlet allocation <-> Topic modeling`). Excluded from Direction Accuracy and documented as annotation noise.
     - **Orphan topic ID cleaned:** `prerequisite_annotation.csv` referenced an orphan ID `210` absent from `208topics.csv`; filtered cleanly before splitting.
   - **Notable annotation bias:** `relational databases` is labeled as a prerequisite for `106` topics (alongside genuine *archai* roots `Probability` = 105, `linear algebra` = 98, `Matrix multiplication` = 72, `Bayes theorem` = 59).
2. **Wikipedia Retrieval & Graph Corpus (`MediaWiki API`, CC BY-SA):**
   - **207 / 208 NLP articles** retrieved (**635,890 words** total, median `2,547` words/article; full audit in `notes/topic_inventory.md`).
   - **Excluded / missing:** `1` topic (`[55] Supertagging` — no standalone English Wikipedia article; 0 words).
   - **Search fallback for `NULL` URLs:** `24` LectureBank topics had `NULL` for `Wiki_Page_URL` (including core roots `Probability`, `linear algebra`, `graph theory`, `Attention Models`). Resolving these via MediaWiki search recovered 23/24 articles, with 2 minor disambiguation/title quirks noted (`[25] DQN` → 46-word disambiguation page; `[206] data structures and algorithms` → 269-word book article).
3. **Cross-Domain Neuroscience & Learning Probe (`data/raw/wiki_neuro/`):**
   - **11 Neuroscience Wikipedia articles** (`Cell (biology)`, `Neuron`, `Action potential`, `Synapse`, `Synaptic plasticity`, `Long-term potentiation`, `Hebbian theory`, `Hippocampus`, `Memory consolidation`, `Working memory`, `Episodic memory`) — spanning biological roots to learning & memory, plus the cross-domain bridge `Hebbian theory -> Artificial neural network`.

## 2. Chunking & Frozen Splits (`seed = 439`, Zero Leakage Verified)
- **Shared chunk pool (`data/processed/chunks.jsonl`, gitignored):** **3,537 overlapping chunks** (~240 words / ~300 tokens each: `3,241` NLP + `296` Neuroscience).
- **Frozen splits (`data/splits/`):**
  - `train.jsonl`: **32,161 pairs** (`438` pos, `31,723` neg) — strictly among the 188 seen concepts, zero pair overlap with dev/test.
  - `dev.jsonl`: **400 pairs** (`100` pos, `100` rev, `200` rand).
  - `test_seen.jsonl` *(LOCKED)*: **960 pairs** (`240` pos, `240` rev, `480` rand).
  - `test_unseen_concepts.jsonl` *(LOCKED)*: **240 pairs** (`60` pos, `60` rev, `120` rand) across **20 held-out LectureBank concepts** completely absent from `train`/`dev`.
  - `test_probe_unseen.jsonl` *(LOCKED)*: **24 pairs** (`10` pos, `10` rev, `4` sibling/unrelated) covering Neuroscience + the `Hebbian theory -> Artificial neural network` cross-domain bridge.

## 2. Key Empirical Discussion Point: Why Wikipedia Hyperlinks Alone Cannot Solve Prerequisites
Inspecting the **4,990 direct Wikipedia hyperlinks** connecting our 208 concepts reveals why neither pure graph links (`B2`) nor naive link-counting suffices:
- **Low Recall:** Only **194 / 921 (21.1%)** of true LectureBank prerequisites ($A \to B$) have a direct hyperlink from $B$'s Wikipedia article to $A$. Nearly 4 out of 5 dependencies are implicit in prose or sit multiple hops away.
- **High Noise:** **4,796 / 4,990 (96.1%)** of Wikipedia hyperlinks between these concepts are **not** prerequisites (siblings like `BLEU <-> ROUGE`, "See also" links, or downstream applications).

**Design takeaway:** This directly motivates our controlled comparison:
- **`B2` (Pure Directed PPR)** tests how much signal multi-hop Markov diffusion extracts from the link graph *alone* (zero LLM calls).
- **`V3` (HippoRAG PPR + LLM)** uses PPR over the Concept–Passage graph **as a smart retriever** to surface the top-$k$ most relevant passages, letting the **LLM judge** read the actual sentences to separate true prerequisites from noisy sibling links.
