---
title: "Individual Technical Note — Measuring a Rare Edge Honestly: F1 at 2.19% Prevalence, Clustered Bootstrap and McNemar's Test"
course: "MA439 — A Mathematical Approach to Generative AI (LSE, Autumn 2026)"
limit: "≤ 500 words (check: python scripts/count_report_words.py report/Individual_Note.md --limit 500)"
---

<!-- DRAFT. Worked examples use illustrative numbers (TPR 0.80, FPR 0.05; b = 18, c = 9) except where
marked "dev". Phase 4: optionally swap in the locked-test V3-vs-V2 discordant counts. -->

# Measuring a Rare Edge Honestly

Only 909 of 41,509 LectureBank pairs (2.19%) are true prerequisites. This note explains the three evaluation choices that keep LearnAI's comparisons honest under that rarity.

## 1. Why F1, and why balanced F1 still flatters

*Intuition.* A model answering "no" to everything is 97.8% accurate and useless. F1 ignores true negatives, so it rewards only finding real edges without crying wolf.

*Example.* A classifier with recall 0.80 and false-positive rate 0.05 achieves precision 0.84 and F1 0.82 on our 1:1:1:1 test, where positives are 25% of pairs. At the natural 2.19%, the same classifier's precision falls to 0.26 and F1 to 0.40: three of every four suggested edges are wrong. We therefore rank methods by test F1 (fixed prevalence, comparable across methods) but report Bayes-corrected precision for deployment. On `dev`, a false-positive gap under two points (0.020 vs 0.007) halved `V3`'s implied precision relative to `V2` (0.26 vs 0.54).

*Equation.*

$$
F_1 = \frac{2\,TP}{2\,TP + FP + FN}, \qquad
\mathrm{Prec}(\rho) = \frac{\mathrm{TPR}\,\rho}{\mathrm{TPR}\,\rho + \mathrm{FPR}\,(1-\rho)} .
$$

## 2. Clustered bootstrap: test rows are not independent

*Intuition.* A bootstrap estimates uncertainty by re-sampling the test set many times. That is valid only if rows are independent, and ours are not: a positive *A → B* and its reversed negative *B → A* describe the same concept pair, and hubs such as *Probability* recur. Re-sampling rows independently overstates the evidence and gives intervals that are too narrow.

*Example.* `test_seen` has 960 rows but only 720 distinct unordered pairs. We re-sample those 720 clusters with replacement, keeping both directions of a pair together, 1,000 times, and take the 2.5th and 97.5th percentiles of F1. Clustering by source concept (180 clusters) serves as a stricter sensitivity check.

*Equation.* With clusters $C_1,\dots,C_m$ and resample $S_b$ of $m$ cluster indices:

$$
F_1^{*(b)} = F_1\Big(\textstyle\bigcup_{j \in S_b} C_j\Big), \qquad
\mathrm{CI}_{95\%} = \big[\,q_{0.025}(F_1^{*}),\; q_{0.975}(F_1^{*})\,\big].
$$

## 3. McNemar's test: compare on the same pairs

*Intuition.* `V2` and `V3` judge identical pairs, so most pairs tell us nothing about their difference: both are right, or both wrong. Only *discordant* pairs carry evidence. If the methods were equally good, each discordant pair would be a fair coin flip.

*Example.* Suppose `V3` alone is right on 18 pairs and `V2` alone on 9. That looks like a clear win, yet the test gives $p \approx 0.12$: not significant. With fewer than 25 discordant pairs we use the exact binomial version.

*Equation.* With $b$ pairs only `V3` gets right and $c$ only `V2` gets right, under $H_0$, $b \sim \mathrm{Bin}(b+c, \tfrac12)$, and

$$
\chi^2 = \frac{(|b-c|-1)^2}{b+c} \sim \chi^2_1 .
$$

McNemar tests accuracy, not F1, and assumes independent pairs, so we pair it with a clustered paired bootstrap of $\Delta F_1 = F_1(\texttt{V3}) - F_1(\texttt{V2})$. A difference counts as real only when both agree.

## Takeaway

Under rarity, a method must be judged on the pairs where it differs, with uncertainty that respects how pairs are linked, and with its precision translated to the world it will be used in. All three rules were fixed on `dev` before the single locked test run.
