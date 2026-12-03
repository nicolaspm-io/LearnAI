---
title: "LearnAI: Does Graph Memory Help an LLM Tell Prerequisites from Mere Relatedness?"
course: "MA439 — A Mathematical Approach to Generative AI (LSE, Autumn 2026)"
format: "Solo technical report · ≤ 2,000 prose words (excl. references, equations, tables, appendices)"
word_count_tool: "python scripts/count_report_words.py --by-section"
---

<!--
STYLE CONTRACT (every section): Plain-English Intuition -> Concrete Example -> Equation.
Equations, tables, code, HTML comments and the References section are excluded from the word count.
Phase 4 fills: Executive Summary, [RESULTS_PLACEHOLDER], [ERROR_ANALYSIS_PLACEHOLDER], Conclusion.
Prose budget: static sections (1-4, 7) ~1,200 words, leaving ~800 for
Summary ~110 | 5 Results ~380 | 6 Errors ~220 | 8 Conclusion ~70.
-->

# LearnAI: Does Graph Memory Help an LLM Tell Prerequisites from Relatedness?

## Executive Summary

<!-- Phase 4: 3-4 sentences: headline V3-vs-V2 test result, best method, one decision rule. -->
[RESULTS_PLACEHOLDER]

## 1. Problem: The Orientation Tax

*Intuition.* Entering a technical field, the hard part is rarely finding text; it is orientation: knowing which ideas are roots and which are leaves built on them. Chatbots answer the leaf question and hide the roots. LearnAI asks whether a language model, given retrieved evidence, can recover these directed dependencies reliably enough to draw a trustworthy "first-principles tree".

*Example.* *Differential calculus* must come before *Backpropagation*. *BLEU* and *ROUGE* are just as related, yet neither depends on the other. Similarity alone cannot separate the two cases.

*Equation.* For an ordered pair we predict a directed binary label:

$$
y(A \to B) = \mathbb{1}[\,A \text{ must be understood before } B\,], \qquad y(A \to B) = 1 \;\Rightarrow\; y(B \to A) = 0 .
$$

## 2. Related Work

*Intuition.* Prior work uses two kinds of evidence: what concepts *refer to* (link structure) and what a model *knows* (text and parameters). We test whether fusing them through graph-structured retrieval beats flat retrieval.

*Example.* **LectureBank** [1] provides 208 NLP/AI concepts with expert prerequisite labels; it is our benchmark. **RefD** [2] is the classic link heuristic: if pages around *B* keep referring to *A*, but not vice versa, *A* is likely a prerequisite. **RAG** [3] conditions a frozen LLM on retrieved passages, gaining citations and live updates without retraining. **HippoRAG** [4] and **HippoRAG 2** [5] replace flat nearest-neighbour search with Personalized PageRank (PPR) over a concept–passage graph and improve multi-hop question answering. Whether multi-hop retrieval helps *directed* relations, where hops may blur direct prerequisites into distant ancestors, is untested.

*Equation.* RefD, with $r(c,A)=1$ if concept $c$'s page refers to $A$ and $w(c,B)$ the relatedness of $c$ to $B$:

$$
\mathrm{RefD}(A,B) = \frac{\sum_{c} w(c,B)\, r(c,A)}{\sum_{c} w(c,B)} - \frac{\sum_{c} w(c,A)\, r(c,B)}{\sum_{c} w(c,A)} .
$$

## 3. Data and Leakage-Free 1:1:1:1 Splits

*Intuition.* A fair test needs hard negatives that *look* like prerequisites, and must never let a model train on a test pair. Because real prerequisites are rare, balanced test scores must be translated back to reality.

*Example.* After removing orphan-ID and self-referential rows, 4 label conflicts and 402 duplicates, LectureBank yields 41,509 ordered pairs, of which 909 are positive: a natural prevalence of 2.19%. Hyperlinks are a poor shortcut: only 21.1% of true prerequisites are directly hyperlinked, while 96.1% of inter-concept hyperlinks are not prerequisites. Each evaluation split is therefore balanced 1:1:1:1 across positives, *reversed* pairs (testing direction), *Wikipedia-linked* non-prerequisites (testing relatedness) and random negatives (Table 1). Twenty concepts, such as *Word2Vec* and *Regularization*, never appear in training or tuning; an 11-concept neuroscience probe is used only qualitatively. Retrieval uses 3,381 Wikipedia chunks of roughly 240 words.

**Table 1.** Frozen splits (`seed = 439`; hashes in `data/splits/manifest.json`; no unordered pair shared across splits, enforced by `tests/test_splits.py`).

| Split | Role | Total | Positive | Reversed | Wiki-linked | Random | Other |
|---|---|---:|---:|---:|---:|---:|---:|
| `train` | fit `B1`, identity baselines | 31,809 | 428 | 405 | 3,673 | 27,303 | 0 |
| `dev` | tune thresholds, $k$, $\alpha$, prompt | 400 | 100 | 100 | 100 | 100 | 0 |
| `test_seen` | **locked** main test | 960 | 240 | 240 | 240 | 240 | 0 |
| `test_unseen_concepts` | **locked**, 20 held-out concepts | 532 | 133 | 133 | 133 | 133 | 0 |
| `test_probe_unseen` | qualitative neuroscience probe | 24 | 10 | 10 | 0 | 0 | 4 |

*Equation.* Precision is corrected with Bayes' rule, re-weighting each negative stratum's false-positive rate by its natural share ($w_{\text{rev}} = 0.021$, $w_{\text{wiki}} = 0.145$, $w_{\text{rand}} = 0.834$) at prevalence $\rho = 0.0219$:

$$
\mathrm{FPR}_{\text{nat}} = \sum_{s} w_s\, \mathrm{FPR}_s, \qquad
\mathrm{Precision}_{\text{nat}} = \frac{\mathrm{TPR}\,\rho}{\mathrm{TPR}\,\rho + \mathrm{FPR}_{\text{nat}}\,(1-\rho)} .
$$

## 4. Methods and Scaling

### 4.1 A Nine-Method Ladder

*Intuition.* Each rung adds one ingredient, so any gain is attributable to it (Table 2). The decisive comparison is the top: `V3` versus `V2`, identical in LLM, prompt and four-passage budget, differing only in the retriever.

*Example.* Two identity baselines act as a stress test: *relational databases* is labelled a prerequisite of 106 topics, so memorising "who is a hub" scores well without understanding anything. Held-out concepts expose this.

**Table 2.** Method ladder. Embeddings: frozen `bge-large-en-v1.5` (1,024-d). One frozen LLM judge with schema-validated JSON, disk cache and £10 cap.

| # | ID | Ingredient added | Trained? | LLM? | Score |
|---:|---|---|:---:|:---:|---|
| 1 | `DegreePrior` | concept identity (hub frequency) | counts | – | $\hat p_{\text{out}}(A) + \hat p_{\text{in}}(B)$ |
| 2 | `OneHotID` | concept identity (learned) | LogReg | – | $\sigma(\mathbf{w}^\top[\mathrm{onehot}(A), \mathrm{onehot}(B)])$ |
| 3 | `B0` | meaning (symmetric) | – | – | $\cos(\mathbf{e}_A, \mathbf{e}_B)$ |
| 4 | `B1` | direction (additive features) | LogReg, L2 | – | $\sigma(\mathbf{w}^\top[\mathbf{e}_A, \mathbf{e}_B, \mathbf{e}_A-\mathbf{e}_B, \mathbf{e}_A\odot\mathbf{e}_B])$ |
| 5 | `B1-Bilinear` | direction (asymmetric interaction) | AdamW, BCE | – | Eq. (1) |
| 6 | `B2` | graph structure only | – | – | Eq. (3) |
| 7 | `V1` | LLM parametric knowledge | – | ✓ | judge$(A, B)$ |
| 8 | `V2` | + flat dense retrieval, $k=4$ | – | ✓ | judge$(A, B, \text{top-}k\ \text{cosine})$ |
| 9 | `V3` | + HippoRAG 2 PPR retrieval, $k=4$ | – | ✓ | judge$(A, B, \text{top-}k\ \text{PPR})$ |

### 4.2 B1-Bilinear: Learning Direction

*Intuition.* Cosine is symmetric, so `B0` scores both directions identically (direction accuracy 50% by construction). `B1` can only learn direction additively, through $\mathbf{e}_A-\mathbf{e}_B$, since $\mathbf{e}_A\odot\mathbf{e}_B$ is symmetric. `B1-Bilinear` uses two different lenses: one maps *A* into a "what it enables" space, the other maps *B* into a "what it needs" space, so swapping the pair changes the score.

*Example.* At rank 16 the head has about 35 thousand parameters, versus a million for a full bilinear matrix: appropriate for 428 training positives.

*Equation.*

$$
s(A \to B) = \frac{(U\mathbf{e}_A)^\top (V\mathbf{e}_B)}{\sqrt{r}} + \mathbf{u}^\top\mathbf{e}_A + \mathbf{v}^\top\mathbf{e}_B + b,
\qquad U, V \in \mathbb{R}^{r \times d},\; r = 16 \tag{1}
$$

$$
s(A \to B) - s(B \to A) = \tfrac{1}{\sqrt{r}}\,\mathbf{e}_A^\top \big(U^\top V - V^\top U\big)\, \mathbf{e}_B + (\mathbf{u}-\mathbf{v})^\top(\mathbf{e}_A - \mathbf{e}_B) \tag{2}
$$

The first term vanishes if $U = V$: the antisymmetric part of $U^\top V$ is the interactive sense of direction `B1` lacks.

### 4.3 Graph Memory: PPR and the HippoRAG 2 Unification

*Intuition.* Picture a reader who starts on the pages of *A* and *B*, follows random links, and with probability $\alpha$ jumps back to the start. The most-visited passages are retrieved. Small $\alpha$ means long wanders: multi-hop reach, but drift into generic hubs like *Probability*.

*Example.* Our graph joins 219 concept nodes and 3,381 passage nodes through membership and 2,594 mention edges. Seeding *Differential calculus* and *Backpropagation* can surface the backpropagation passage invoking the chain rule: a "bridge" that flat search, fetching each concept's own definition, may miss. At $\alpha = 0.15$ the walker takes about 5.7 hops before restarting; at $\alpha = 0.5$, one.

*Equation.* With $P = D^{-1}A$ and seed distribution $\mathbf{s}$, solved by sparse power iteration:

$$
\pi = (1-\alpha)\,P^\top \pi + \alpha\,\mathbf{s} \;\;\Longleftrightarrow\;\; \pi = \alpha\big(I-(1-\alpha)P^\top\big)^{-1}\mathbf{s},
\qquad \mathbb{E}[\text{hops}] = \tfrac{1-\alpha}{\alpha}.
$$

`B2`, a random-walk form of RefD, compares walks in each direction, normalised by global PageRank so it is not merely a hub prior:

$$
\mathrm{score}_{\texttt{B2}}(A \to B) = \frac{\pi_B(A)}{\mathrm{PR}(A)} - \frac{\pi_A(B)}{\mathrm{PR}(B)} . \tag{3}
$$

HippoRAG 2 seeds the walk with both query concepts and densely similar passages, making flat and graph RAG two ends of one family:

$$
\mathbf{s} = \beta\,\mathbf{s}_{\text{concept}} + (1-\beta)\,\mathbf{s}_{\text{dense}},
\qquad \alpha = 1,\ \beta = 0 \;\Longrightarrow\; \pi = \mathbf{s}_{\text{dense}} . \tag{4}
$$

At $\alpha = 1$ the walker never leaves seeds that are pure cosine neighbours, so ranking collapses to flat retrieval (modulo `V3`'s article-length normalisation and per-article cap). `V3` uses $\alpha = 0.15$, $\beta = 0.5$, chosen on `dev`: the `V3`–`V2` comparison is an ablation of how far the walker may wander.

### 4.4 Does Query-Time PPR Scale?

*Intuition.* Google computes one global PageRank offline and looks it up. HippoRAG cannot: each query has its own seeds, so PPR is solved at query time and every iteration touches every edge.

*Example.* On a laptop CPU, latency grew almost linearly from 0.43 ms at 2,000 nodes to 62.88 ms at 200,000 nodes (Table 3). Our 3,600-node graph is effectively free, but extrapolation crosses a 100 ms budget near 320,000 nodes, far below enterprise scale. **Forward Push** [6] spreads probability only where residual mass is large, so its cost depends on accuracy, not graph size; combined with dense candidate selection and per-user access-control filtering, it is the realistic production design.

**Table 3.** Measured PPR latency (`results/scaling_benchmark.csv`; random graphs, average degree 10, $\alpha = 0.15$).

| Nodes | Edges | Median (ms) | p95 (ms) |
|---:|---:|---:|---:|
| 2,000 | 19,957 | 0.43 | 0.46 |
| 10,000 | 99,951 | 2.09 | 2.48 |
| 50,000 | 499,946 | 12.27 | 12.36 |
| 100,000 | 999,956 | 29.82 | 33.73 |
| 200,000 | 1,999,945 | 62.88 | 66.62 |

*Equation.* Power iteration costs $O(|E|\,T)$ with $T \approx \log\epsilon / \log(1-\alpha)$. Forward Push starts from $\mathbf{p} = \mathbf{0}$, $\mathbf{r} = \mathbf{s}$ and pushes any node with $r_u > \epsilon\, d_u$:

$$
p_u \mathrel{+}= \alpha\, r_u, \qquad r_v \mathrel{+}= \frac{(1-\alpha)\, r_u}{d_u}\;\; \forall v \in \mathcal{N}(u), \qquad r_u \leftarrow 0,
\qquad \text{total cost } O\!\left(\tfrac{1}{\alpha\,\epsilon}\right).
$$

## 5. Results

<!-- Phase 4: retrieval diagnostics (bridge-hit, hub-drift by alpha); Table 4 ladder on test_seen and
test_unseen_concepts with clustered 95% CIs and natural-prevalence precision; McNemar V3 vs V2; cost. -->
[RESULTS_PLACEHOLDER]

## 6. Error Analysis

<!-- Phase 4: 60 hand-coded V3 errors x 6 categories (sibling, reversed, transitive, label noise,
ambiguity, retrieval miss/hub drift); V2-vs-V3 shift; 2-3 vivid examples. -->
[ERROR_ANALYSIS_PLACEHOLDER]

## 7. Risks and Governance

*Intuition.* A prerequisite map is advice about how to think, so its failures are quiet: a confident wrong edge silently mis-orders study. Each risk is paired with a control in the code.

*Example.*

- **Hallucination.** The judge must return schema-validated JSON citing retrieved chunk identifiers; the demo shows the cited passage beside each edge.
- **Prompt injection.** Retrieved text may contain instructions. Passages sit inside `<untrusted_context>` delimiters with closing tags neutralised, and `tests/test_security.py` checks an adversarial passage cannot change the verdict.
- **Privacy.** Passages are sent to an external API; private notes stay local, transmissions are disclosed, and a local-model option is documented.
- **Copyright.** No LectureBank files, Wikipedia text or course PDFs are committed; only fetch scripts, split identifiers and hashes.
- **Epistemic homogenisation.** If everyone studies one machine-drawn tree, learners inherit a single, largely Wikipedia-shaped ontology and lose the productive struggle of building their own. LearnAI is therefore a glass box: confidences, alternative paths, broken cycles and sources are visible, making the tree a draft to challenge, not a syllabus to obey.

*Equation.* Spend and reproducibility are hard-bounded: $\sum_i c_i \le £10$, every response is cached, and model, commit and seed are logged per run.

## 8. Conclusion

<!-- Phase 4: 60-80 words: decision rule for when graph memory is worth it; two-axis vision. -->
[RESULTS_PLACEHOLDER]

## References

[1] Li, I., Fabbri, A. R., Tung, R. R., & Radev, D. R. (2019). What should I learn first: Introducing LectureBank for NLP education and prerequisite chain learning. *Proceedings of AAAI 2019*, 6674–6681.

[2] Liang, C., Wu, Z., Huang, W., & Giles, C. L. (2015). Measuring prerequisite relations among concepts. *Proceedings of EMNLP 2015*, 1668–1674.

[3] Lewis, P., Perez, E., Piktus, A., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems 33*.

[4] Gutiérrez, B. J., Shu, Y., Gu, Y., Yasunaga, M., & Su, Y. (2024). HippoRAG: Neurobiologically inspired long-term memory for large language models. *Advances in Neural Information Processing Systems 37*.

[5] Gutiérrez, B. J., Shu, Y., Qi, W., Zhou, S., & Su, Y. (2025). From RAG to memory: Non-parametric continual learning for large language models. *Proceedings of ICML 2025*.

[6] Andersen, R., Chung, F., & Lang, K. (2006). Local graph partitioning using PageRank vectors. *Proceedings of IEEE FOCS 2006*, 475–486.

[7] Page, L., Brin, S., Motwani, R., & Winograd, T. (1999). The PageRank citation ranking: Bringing order to the web. Stanford InfoLab Technical Report.

[8] Xiao, S., Liu, Z., Zhang, P., & Muennighoff, N. (2023). C-Pack: Packaged resources to advance general Chinese embedding. *arXiv:2309.07597*.

[9] McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157.

[10] Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
