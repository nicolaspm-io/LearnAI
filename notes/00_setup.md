# Stage 0 — Setup & Preliminary Proposal

- **Date:** 2026-11-26
- **Goal:** Establish the empirical question, mathematical design, frozen split plan, and reproducible repository structure before writing data/modeling code.
- **Empirical Question:** Can an LLM accurately judge directed prerequisite relations ($A \to B$) to construct a first-principles semantic tree, and does HippoRAG Personalized PageRank retrieval outperform flat vector RAG under an identical LLM and context budget?
- **Key Decision:** Kept engineering framework-free (`numpy`, `scipy`, `scikit-learn`, `networkx`, `streamlit`) so every equation and pipeline step can be explained clearly in the Week 11 Q&A.
- **Next Step:** Part 1 — Fetch LectureBank NLP + 208 Wikipedia articles and freeze leakage-tested splits (`seed=439`).
