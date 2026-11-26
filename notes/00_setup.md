# Stage 0 — Setup, Framing & Preliminary Proposal

- **Goal:** Establish the philosophical motivation, non-obvious empirical tension, mathematical design, frozen split plan, and reproducible repository structure before writing data/modeling code.
- **Core Thesis:** Removing the "orientation tax" in technical learning requires curating first-principles semantic trees (Descartes/Musk/Munger/Feynman) rather than returning flat isolated answers. Yet automated tree-building fails unless directed prerequisite links ($A \to B$) are trustworthy—and carries the epistemic risk of *cognitive homogenization* ("thinking like the machine"), motivating a transparent glass-box design.
- **Empirical Question:** Can an LLM accurately separate true directed prerequisites ($A \to B$) from mere topical similarity—and does HippoRAG Personalized PageRank retrieval outperform Flat Vector RAG under an identical LLM and context budget, or do graph hub drift and multi-hop over-expansion offset its structural advantage?
- **Key Decision:** Kept engineering framework-free (`numpy`, `scipy`, `scikit-learn`, `networkx`, `streamlit`) so every equation and pipeline step can be explained clearly in the Q&A.
- **Next Step:** Part 1 — Fetch LectureBank NLP + 208 Wikipedia articles (text + internal hyperlinks) and freeze leakage-tested splits (`seed=439`).
