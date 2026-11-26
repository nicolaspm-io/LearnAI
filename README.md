# LearnAI

**First-Principles Semantic Trees with HippoRAG (Personalized PageRank) vs. Flat RAG**

Capstone project for **MA439: A Mathematical Approach to Generative AI** (London School of Economics, Department of Mathematics, Autumn 2026).

## Motivation & Ambition

When mastering a complex technical field, the biggest hidden cost is **the orientation tax**—figuring out what each concept rests on, which ideas are foundational roots versus surface leaves, and how concepts connect. Inspired by René Descartes' *Tree of Philosophy*, Elon Musk's *Semantic Tree*, Charlie Munger's *latticework of mental models*, and Richard Feynman's *structural understanding*, **LearnAI** explores using graph-structured memory (**HippoRAG**) as a transparent **cognitive cartographer**: automatically curating a subject from the ground up so learners build deeper, better-connected understanding faster—while confronting the epistemic risk of *cognitive homogenization* ("thinking like the machine").

## The Empirical Question (and Why It Isn't Obvious)

> **To build trustworthy first-principles semantic trees, can an LLM accurately separate true directed prerequisites ($A \to B$) from mere topical similarity—and does graph-based HippoRAG retrieval (Personalized PageRank over a Concept–Passage Graph) outperform Flat Vector RAG under an identical LLM and context budget, or do graph hub bias and multi-hop over-expansion offset its structural advantage?**

- **Flat Vector RAG (`V2`)** risks *symmetric tunnel vision* (retrieving isolated definitions of $A$ and $B$ while missing how $B$ depends on $A$).
- **HippoRAG PPR (`V3`)** risks *hub drift, sibling confusion, and transitive over-expansion* (random walks pulling generic hubs or multi-hop ancestors into direct prerequisite judgments).
- The Markov restart parameter $\alpha$ directly governs that trade-off.

## Method Ladder

| ID | Method | Core Idea |
|---|---|---|
| `B0` | Cosine Similarity (`bge-small`) | Symmetric baseline (direction accuracy = 0.50 by construction) |
| `B1` | L2 Logistic Regression | Classical ML baseline with asymmetric pair features $[\mathbf{e}_A, \mathbf{e}_B, \mathbf{e}_A - \mathbf{e}_B, \mathbf{e}_A \odot \mathbf{e}_B]$ |
| `B2` | Directed PPR Asymmetry | Pure Markov-chain graph score $\pi_B(A) - \pi_A(B)$ (zero LLM calls) |
| `V1` | Zero-Shot LLM | LLM judging $(A, B)$ from concept names alone |
| `V2` | Flat Vector RAG + LLM | LLM + top-$k$ chunks from flat cosine retrieval |
| `V3` | **HippoRAG PPR + LLM** | **Controlled ablation vs. `V2`:** identical LLM, prompt & $k$, swapping retrieval to Personalized PageRank over a Dual-Node Concept–Passage KG |

## Key Documents

- [PROJECT_SPEC.md](PROJECT_SPEC.md) — Full philosophical, mathematical, experimental, and risk specification.
- [GUIDE.md](GUIDE.md) — Step-by-step, part-by-part learning and build instructions.
- [docs/PRELIMINARY_PROPOSAL.md](docs/PRELIMINARY_PROPOSAL.md) — Preliminary project checkpoint submission.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # add your LLM API key (never committed)

# Verify setup
pytest
ruff check src tests
```

## Results Summary *(populated after the locked test run in Stage 6)*

| Method | Precision | Recall | F1 (95% CI) | Direction Acc | Cost (£) |
|---|---:|---:|---:|---:|---:|
| `B0` Cosine | — | — | — | 0.500 | 0.00 |
| `B1` L2 LogReg | — | — | — | — | 0.00 |
| `B2` Directed PPR | — | — | — | — | 0.00 |
| `V1` Zero-Shot LLM | — | — | — | — | — |
| `V2` Flat RAG + LLM | — | — | — | — | — |
| `V3` HippoRAG PPR + LLM | — | — | — | — | — |

## Data & Licensing

Raw datasets (`LectureBank`, Wikipedia articles) and private MA439 lecture PDFs are **not** committed to this repository. Everything required to reproduce the evaluation is fetched lawfully via scripts in `scripts/` alongside frozen split IDs in `data/splits/`.
