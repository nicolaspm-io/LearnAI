"""Generate all 5 publication-ready 300-dpi PNG figures from locked LearnAI results.

Figures generated into results/figures/:
1. fig1_scaling_benchmark.png    — Sparse PPR CPU latency (2k -> 200k nodes) vs 100ms SLA
2. fig2_baseline_comparison.png  — Locked test_seen vs test_unseen_concepts (Overall vs Non-Hub F1)
3. fig3_retrieval_diagnostics.png — Pure retrieval (V2 Flat vs V3 HippoRAG 2 vs V3 Pure Graph)
4. fig4_negative_strata_fpr.png  — FPR by negative stratum + Reweighted Natural Precision (2.19%)
5. fig5_error_taxonomy.png       — 60-Error Audit taxonomy breakdown
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def make_fig1_scaling() -> bool:
    """Plot sparse PPR CPU latency from 2k to 200k nodes."""
    path = RESULTS_DIR / "scaling_benchmark.csv"
    if not path.exists():
        return False
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    nodes = [int(r["n_nodes"]) / 1000.0 for r in rows]
    med = [float(r["median_ms"]) for r in rows]
    p95 = [float(r["p95_ms"]) for r in rows]

    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.plot(nodes, med, marker="o", linewidth=2.2, color="#2563eb", label="Median latency (CPU)")
    ax.plot(
        nodes, p95, marker="s", linestyle="--", linewidth=1.6, color="#60a5fa", label="p95 latency"
    )
    ax.axhline(100.0, color="#dc2626", linestyle=":", linewidth=1.6, label="100 ms interactive SLA")
    for x, y in zip(nodes, med):
        ax.annotate(
            f"{y:.1f} ms",
            (x, y),
            textcoords="offset points",
            xytext=(0, -11),
            ha="center",
            va="top",
            fontsize=8,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(nodes)
    ax.set_xticklabels([f"{n:g}k" for n in nodes])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xlabel("Graph Size (nodes, avg degree = 10; log scale)")
    ax.set_ylabel("Query-Time PPR Latency (ms, log scale)")
    ax.set_title("Sparse Power-Iteration PPR Latency Scaling (CPU, alpha = 0.15)")
    ax.set_ylim(0.15, 250.0)
    ax.grid(axis="y", which="major", alpha=0.25)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_scaling_benchmark.png", dpi=300)
    plt.close(fig)
    return True


def make_fig2_seen_vs_unseen() -> bool:
    """Plot locked test_seen vs test_unseen_concepts Overall F1 and Non-Hub F1."""
    path = RESULTS_DIR / "summary.csv"
    if not path.exists():
        return False
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    by_sm = {(r["split"], r["method"]): r for r in rows}

    methods = [
        ("DegreePrior", "Degree\nPrior"),
        ("OneHotID", "OneHot\nID"),
        ("B0", "B0\nCosine"),
        ("B1", "B1\nLogReg"),
        ("B1_Bilinear", "B1\nBilinear"),
        ("B2_norm", "B2\nPPR"),
        ("V1", "V1\nZeroShot"),
        ("V2", "V2\nFlatRAG"),
        ("V3", "V3\nHippoRAG2"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    x = np.arange(len(methods))
    w = 0.36

    for ax, split, title in (
        (axes[0], "test_seen", "Locked test_seen (n = 960)"),
        (axes[1], "test_unseen_concepts", "Locked test_unseen_concepts (n = 532, 133 unseen pos)"),
    ):
        overall = [float(by_sm[(split, m)]["f1"]) for m, _ in methods]
        nonhub = [float(by_sm[(split, m)]["non_hub_f1"]) for m, _ in methods]

        ax.bar(x - w / 2, overall, width=w, color="#94a3b8", label="Overall F1 (Hub-dominated)")
        b2 = ax.bar(x + w / 2, nonhub, width=w, color="#2563eb", label="Non-Hub-Source F1")

        # Highlight V3 Non-Hub on unseen
        if split == "test_unseen_concepts":
            b2[-1].set_color("#059669")
            b2[1].set_color("#dc2626")  # OneHotID collapse

        for bar in b2:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
            )

        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in methods], fontsize=8)
        ax.set_title(title)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("F1 Score (Positive Class)")
    axes[1].legend(frameon=False, loc="upper right")
    fig.suptitle(
        "Hub Shortcuts vs. True Semantic Generalization (All 9 Methods)", fontweight="bold"
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_baseline_comparison.png", dpi=300)
    plt.close(fig)
    return True


def make_fig3_retrieval_ablation() -> bool:
    """Plot pure-retrieval V2 vs V3 HippoRAG 2 (beta=0.5) vs V3 Pure Graph (beta=1.0)."""
    path = RESULTS_DIR / "test_retrieval_ablation.json"
    if not path.exists():
        return False
    data = json.loads(path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True)
    metrics = [
        ("bridge_hit", "Bridge Hit\nRate"),
        ("non_hub_bridge", "Non-Hub\nBridge Hit"),
        ("implicit_bridge", "Implicit Multi-Hop\n(No Wiki Link)"),
    ]
    retrievers = [
        ("V2_Flat", "V2 Flat RAG (multi-query dense)", "#94a3b8"),
        ("V3_HippoRAG2_b0.5", "V3 HippoRAG 2 (beta=0.5, evaluated end-to-end)", "#2563eb"),
        ("V3_PureGraph_b1.0", "V3 pure graph (beta=1.0, post-hoc, no LLM run)", "#059669"),
    ]
    x = np.arange(len(metrics))
    w = 0.25

    for ax, split, title in (
        (axes[0], "test_seen", "test_seen (k = 4, Zero LLM Calls)"),
        (axes[1], "test_unseen_concepts", "test_unseen_concepts (k = 4, Zero LLM Calls)"),
    ):
        k4 = data[split]["k4"]
        for i, (rkey, rlabel, color) in enumerate(retrievers):
            vals = [float(k4[rkey][mkey]) for mkey, _ in metrics]
            bars = ax.bar(x + (i - 1) * w, vals, width=w, color=color, label=rlabel)
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.012,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metrics])
        ax.set_title(title)
        ax.set_ylim(0, 0.62)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Graph-defined bridge hit rate @ k = 4")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(
        "Standalone Retrieval Ablation: Flat RAG vs. HippoRAG Graph Diffusion", fontweight="bold"
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG_DIR / "fig3_retrieval_diagnostics.png", dpi=300)
    plt.close(fig)
    return True


def make_fig4_fpr_and_nat_prec() -> bool:
    """Plot Negative-Stratum FPR and Reweighted Natural Precision at 2.19% prevalence."""
    path = RESULTS_DIR / "summary.csv"
    if not path.exists():
        return False
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    by_sm = {(r["split"], r["method"]): r for r in rows}

    methods = ["DegreePrior", "OneHotID", "B1", "B1_Bilinear", "B2_norm", "V1", "V2", "V3"]
    labels = ["Degree", "OneHot", "B1", "B1-Bi", "B2", "V1", "V2", "V3"]
    x = np.arange(len(methods))
    w = 0.25

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))

    # Left: FPR by negative stratum on test_seen
    fpr_rev = [float(by_sm[("test_seen", m)]["fpr_reversed"]) for m in methods]
    fpr_wiki = [float(by_sm[("test_seen", m)]["fpr_wiki_linked"]) for m in methods]
    fpr_rand = [float(by_sm[("test_seen", m)]["fpr_random"]) for m in methods]
    axes[0].bar(x - w, fpr_rev, width=w, color="#f59e0b", label="Reversed (B->A)")
    axes[0].bar(x, fpr_wiki, width=w, color="#dc2626", label="Wiki-Linked Non-Prereq")
    axes[0].bar(x + w, fpr_rand, width=w, color="#64748b", label="Random")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("False Positive Rate (Lower is Better)")
    axes[0].set_title("test_seen FPR by Negative Stratum")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, loc="upper left")

    # Right: Reweighted Natural Precision at 2.19% prevalence (seen vs unseen)
    np_seen = [float(by_sm[("test_seen", m)]["natural_precision_reweighted"]) for m in methods]
    np_unseen = [
        float(by_sm[("test_unseen_concepts", m)]["natural_precision_reweighted"]) for m in methods
    ]
    w2 = 0.35
    axes[1].bar(x - w2 / 2, np_seen, width=w2, color="#2563eb", label="test_seen")
    axes[1].bar(x + w2 / 2, np_unseen, width=w2, color="#059669", label="test_unseen")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Implied Precision at 2.19% Natural Prevalence")
    axes[1].set_title("Reweighted Bayes Precision (Real-World Prevalence)")
    axes[1].set_ylim(0, 0.80)
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_negative_strata_fpr.png", dpi=300)
    plt.close(fig)
    return True


def make_fig5_error_taxonomy() -> bool:
    """Plot the 60-error manual audit breakdown."""
    path = RESULTS_DIR / "error_audit_summary.json"
    if not path.exists():
        return False
    data = json.loads(path.read_text(encoding="utf-8"))
    counts = data["counts"]

    items = [
        ("Label Noise / Over-Broad Hub", counts["label_noise_overbroad_hub"], "#dc2626"),
        ("Strict Threshold / Indirect Prereq", counts["strict_threshold_indirect"], "#f59e0b"),
        ("V3 Retrieval Miss (V2 Correct)", counts["retrieval_miss_or_hub_drift"], "#2563eb"),
        ("Sibling / Related Non-Prereq FP", counts["sibling_or_related_not_prereq"], "#7c3aed"),
        ("Direction Reversed", counts["direction_reversed"], "#64748b"),
        ("Concept Ambiguity", counts["concept_ambiguity"], "#94a3b8"),
    ]
    labels = [i[0] for i in items][::-1]
    vals = [i[1] for i in items][::-1]
    colors = [i[2] for i in items][::-1]

    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    bars = ax.barh(labels, vals, color=colors)
    for bar, v in zip(bars, vals):
        pct = 100.0 * v / data["total_audited"]
        ax.text(
            bar.get_width() + 0.7,
            bar.get_y() + bar.get_height() / 2,
            f"{v} ({pct:.1f}%)",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_xlabel("Number of Audited V3 Errors (n = 60)")
    ax.set_title("60-Error Manual Audit Taxonomy on Locked test_seen")
    ax.set_xlim(0, max(vals) + 10)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_error_taxonomy.png", dpi=300)
    plt.close(fig)
    return True


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    builders = [
        ("fig1_scaling_benchmark.png", make_fig1_scaling),
        ("fig2_baseline_comparison.png", make_fig2_seen_vs_unseen),
        ("fig3_retrieval_diagnostics.png", make_fig3_retrieval_ablation),
        ("fig4_negative_strata_fpr.png", make_fig4_fpr_and_nat_prec),
        ("fig5_error_taxonomy.png", make_fig5_error_taxonomy),
    ]
    created = 0
    for name, fn in builders:
        ok = fn()
        status = "OK" if ok else "SKIPPED"
        print(f"  [{status}] {name}")
        if ok:
            created += 1
    print(f"\nGenerated {created}/5 figures in {FIG_DIR.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
