"""Generate publication-quality 300-dpi figures from LearnAI experiment outputs.

Reads dynamically from:
  - results/scaling_benchmark.csv
  - results/dev_b0_b1.json
  - results/dev_b2_and_v3_retrieval.json
  - results/eval_dev.json (optional, if present)
  - results/eval_test.json (optional, if present)

Gracefully skips any figure whose required input file is not yet available.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Clean, accessible palette
PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#D97706",
    "coral": "#DC2626",
    "indigo": "#4F46E5",
    "slate": "#64748B",
    "emerald": "#059669",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def make_fig1_scaling(out_dir: Path) -> Path | None:
    """Plot HippoRAG PPR runtime scaling (median & p95 ms vs node count)."""
    csv_path = RESULTS_DIR / "scaling_benchmark.csv"
    if not csv_path.exists():
        print(f"[SKIP] fig1_scaling_benchmark.png (missing {csv_path.name})")
        return None

    nodes, edges, med_ms, p95_ms = [], [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            nodes.append(int(row["n_nodes"]))
            edges.append(int(row["n_edges"]))
            med_ms.append(float(row["median_ms"]))
            p95_ms.append(float(row["p95_ms"]))

    if not nodes:
        print(f"[SKIP] fig1_scaling_benchmark.png (empty {csv_path.name})")
        return None

    fig, ax = plt.subplots(figsize=(6.8, 4.2), constrained_layout=True)
    x = np.array(nodes) / 1000.0

    ax.plot(
        x,
        med_ms,
        marker="o",
        linewidth=2.2,
        color=PALETTE["teal"],
        label="Median latency (ms)",
    )
    ax.plot(
        x,
        p95_ms,
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color=PALETTE["navy"],
        label="p95 latency (ms)",
    )
    ax.fill_between(x, med_ms, p95_ms, color=PALETTE["teal"], alpha=0.12)

    for xi, ym, yp, ne in zip(x, med_ms, p95_ms, edges):
        ax.annotate(
            f"{yp:.1f} ms\n({ne / 1e6:.2f}M edges)" if ne >= 1e6 else f"{yp:.1f} ms",
            xy=(xi, yp),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
            color=PALETTE["navy"],
        )

    ax.axhline(100.0, color=PALETTE["coral"], linestyle=":", linewidth=1.2, label="100 ms budget")
    ax.set_xlabel("Graph Size (Thousands of Nodes, |V|)")
    ax.set_ylabel("Power-Iteration PPR Runtime (ms)")
    ax.set_title("HippoRAG PPR Scaling Benchmark (alpha = 0.15, ~10 edges/node)")
    ax.set_ylim(0, max(max(p95_ms) * 1.25, 110.0))
    ax.legend(loc="upper left", frameon=True)

    out_path = out_dir / "fig1_scaling_benchmark.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _extract_f1_record(name: str, metrics: dict[str, Any]) -> dict[str, Any]:
    hub = metrics.get("hub_stratified", {})
    return {
        "name": name,
        "overall": float(metrics.get("f1", 0.0)),
        "hub": float(hub.get("hub_source", {}).get("f1", 0.0)),
        "non_hub": float(hub.get("non_hub_source", {}).get("f1", 0.0)),
    }


def make_fig2_baseline_comparison(out_dir: Path) -> Path | None:
    """Plot Overall F1 vs Hub-Source F1 vs Non-Hub-Source F1 across available methods."""
    b0_b1 = _load_json(RESULTS_DIR / "dev_b0_b1.json")
    b2_v3 = _load_json(RESULTS_DIR / "dev_b2_and_v3_retrieval.json")
    eval_dev = _load_json(RESULTS_DIR / "eval_dev.json")
    eval_test = _load_json(RESULTS_DIR / "eval_test.json")

    if b0_b1 is None and b2_v3 is None and eval_dev is None and eval_test is None:
        print("[SKIP] fig2_baseline_comparison.png (no baseline/eval JSONs found)")
        return None

    records: list[dict[str, Any]] = []
    if b0_b1 and "dev" in b0_b1:
        for method in ("DegreePrior", "OneHotID"):
            if method in b0_b1["dev"]:
                records.append(_extract_f1_record(f"{method}\n(dev)", b0_b1["dev"][method]))

    if b2_v3 and "dev_b2" in b2_v3:
        for method in ("B2_norm", "B2_raw"):
            if method in b2_v3["dev_b2"]:
                records.append(_extract_f1_record(f"{method}\n(dev)", b2_v3["dev_b2"][method]))

    if eval_dev and "summary" in eval_dev:
        for row in eval_dev["summary"]:
            if row.get("split") == "dev":
                records.append(_extract_f1_record(f"{row['method']}\n(dev)", row))

    if eval_test and "summary" in eval_test:
        for row in eval_test["summary"]:
            if row.get("split") == "test_seen":
                records.append(_extract_f1_record(f"{row['method']}\n(test_seen)", row))

    if not records:
        print("[SKIP] fig2_baseline_comparison.png (no comparable records found)")
        return None

    labels = [r["name"] for r in records]
    overall = [r["overall"] for r in records]
    hub_f1 = [r["hub"] for r in records]
    nonhub_f1 = [r["non_hub"] for r in records]

    x = np.arange(len(labels))
    width = 0.26

    fig_w = max(7.2, 1.35 * len(labels))
    fig, ax = plt.subplots(figsize=(fig_w, 4.6), constrained_layout=True)

    b1 = ax.bar(x - width, overall, width, label="Overall F1", color=PALETTE["navy"])
    b2 = ax.bar(x, hub_f1, width, label="Hub-Source F1", color=PALETTE["teal"])
    b3 = ax.bar(x + width, nonhub_f1, width, label="Non-Hub-Source F1", color=PALETTE["amber"])

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1.12)
    ax.set_title("Overall vs. Hub-Stratified F1 Across Baselines & RAG Systems")
    ax.legend(loc="upper right", ncol=3, frameon=True)

    out_path = out_dir / "fig2_baseline_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig3_retrieval_diagnostics(out_dir: Path) -> Path | None:
    """Plot V2 vs V3 retrieval diagnostics (if eval JSON exists) and/or V3 ablation."""
    b2_v3 = _load_json(RESULTS_DIR / "dev_b2_and_v3_retrieval.json")
    eval_test = _load_json(RESULTS_DIR / "eval_test.json")
    eval_dev = _load_json(RESULTS_DIR / "eval_dev.json")

    v2_v3_rows: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    for tag, data in (("dev", eval_dev), ("test_seen", eval_test), ("test_unseen", eval_test)):
        if not data or "comparisons" not in data:
            continue
        split_key = "test_unseen_concepts" if tag == "test_unseen" else tag
        comp = data["comparisons"].get(split_key, {})
        ret = comp.get("retrieval", {})
        if "V2" in ret and "V3" in ret:
            v2_v3_rows.append((tag, ret["V2"], ret["V3"]))

    ablation = b2_v3.get("dev_v3_retrieval", {}) if b2_v3 else {}

    if not v2_v3_rows and not ablation:
        print("[SKIP] fig3_retrieval_diagnostics.png (no retrieval diagnostics found)")
        return None

    if v2_v3_rows and ablation:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
        _plot_v2_vs_v3_panel(ax1, v2_v3_rows)
        _plot_v3_ablation_panel(ax2, ablation)
    elif v2_v3_rows:
        fig, ax1 = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
        _plot_v2_vs_v3_panel(ax1, v2_v3_rows)
    else:
        fig, ax2 = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
        _plot_v3_ablation_panel(ax2, ablation)

    out_path = out_dir / "fig3_retrieval_diagnostics.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _plot_v2_vs_v3_panel(
    ax: plt.Axes,
    rows: list[tuple[str, dict[str, Any], dict[str, Any]]],
) -> None:
    labels = [tag for tag, _, _ in rows]
    x = np.arange(len(labels))
    w = 0.19

    v2_bridge = [float(v2.get("bridge_hit_rate", 0.0)) for _, v2, _ in rows]
    v3_bridge = [float(v3.get("bridge_hit_rate", 0.0)) for _, _, v3 in rows]
    v2_drift = [float(v2.get("hub_drift_rate", 0.0)) for _, v2, _ in rows]
    v3_drift = [float(v3.get("hub_drift_rate", 0.0)) for _, _, v3 in rows]

    bars = [
        ax.bar(x - 1.5 * w, v2_bridge, w, label="V2 Bridge Hit", color=PALETTE["slate"]),
        ax.bar(x - 0.5 * w, v3_bridge, w, label="V3 Bridge Hit", color=PALETTE["teal"]),
        ax.bar(x + 0.5 * w, v2_drift, w, label="V2 Hub Drift", color=PALETTE["amber"]),
        ax.bar(x + 1.5 * w, v3_drift, w, label="V3 Hub Drift", color=PALETTE["coral"]),
    ]
    for grp in bars:
        for bar in grp:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, max(v2_bridge + v3_bridge + v2_drift + v3_drift + [0.1]) * 1.25)
    ax.set_title("V2 Flat RAG vs. V3 HippoRAG Retrieval")
    ax.legend(loc="upper right", ncol=2, frameon=True)


def _plot_v3_ablation_panel(ax: plt.Axes, ablation: dict[str, Any]) -> None:
    keys = list(ablation.keys())
    pretty = [
        k.replace("V3_", "").replace("_", "\n").replace("lennorm", "len-norm") for k in keys
    ]
    x = np.arange(len(keys))
    w = 0.25

    bridge = [float(ablation[k].get("bridge_hit_rate", 0.0)) for k in keys]
    covered = [float(ablation[k].get("both_concepts_covered_rate", 0.0)) for k in keys]
    drift = [float(ablation[k].get("hub_drift_rate", 0.0)) for k in keys]

    b1 = ax.bar(x - w, bridge, w, label="Bridge Hit Rate", color=PALETTE["teal"])
    b2 = ax.bar(x, covered, w, label="Both Concepts Covered", color=PALETTE["indigo"])
    b3 = ax.bar(x + w, drift, w, label="Hub Drift Rate", color=PALETTE["coral"])

    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(pretty)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, max(bridge + covered + drift + [0.05]) * 1.28)
    ax.set_title("V3 HippoRAG Dev Retrieval Ablation (alpha & Length-Norm)")
    ax.legend(loc="upper right", frameon=True)


def make_fig4_negative_strata_fpr(out_dir: Path) -> Path | None:
    """Plot False Positive Rate across reversed, wiki_linked, and random negatives."""
    b0_b1 = _load_json(RESULTS_DIR / "dev_b0_b1.json")
    b2_v3 = _load_json(RESULTS_DIR / "dev_b2_and_v3_retrieval.json")
    eval_dev = _load_json(RESULTS_DIR / "eval_dev.json")
    eval_test = _load_json(RESULTS_DIR / "eval_test.json")

    entries: list[tuple[str, dict[str, float]]] = []
    if b0_b1 and "dev" in b0_b1:
        for m in ("DegreePrior", "OneHotID"):
            if m in b0_b1["dev"] and "fpr_by_kind" in b0_b1["dev"][m]:
                entries.append((f"{m}\n(dev)", b0_b1["dev"][m]["fpr_by_kind"]))

    if b2_v3 and "dev_b2" in b2_v3:
        for m in ("B2_norm", "B2_raw"):
            if m in b2_v3["dev_b2"] and "fpr_by_kind" in b2_v3["dev_b2"][m]:
                entries.append((f"{m}\n(dev)", b2_v3["dev_b2"][m]["fpr_by_kind"]))

    if eval_dev and "summary" in eval_dev:
        for row in eval_dev["summary"]:
            if row.get("split") == "dev" and "fpr_by_kind" in row:
                entries.append((f"{row['method']}\n(dev)", row["fpr_by_kind"]))

    if eval_test and "summary" in eval_test:
        for row in eval_test["summary"]:
            if row.get("split") == "test_seen" and "fpr_by_kind" in row:
                entries.append((f"{row['method']}\n(test_seen)", row["fpr_by_kind"]))

    if not entries:
        print("[SKIP] fig4_negative_strata_fpr.png (no fpr_by_kind data found)")
        return None

    labels = [name for name, _ in entries]
    fpr_rev = [float(d.get("fpr_reversed", 0.0)) for _, d in entries]
    fpr_wiki = [float(d.get("fpr_wiki_linked", 0.0)) for _, d in entries]
    fpr_rand = [float(d.get("fpr_random", 0.0)) for _, d in entries]

    x = np.arange(len(labels))
    w = 0.26

    fig_w = max(7.2, 1.35 * len(labels))
    fig, ax = plt.subplots(figsize=(fig_w, 4.5), constrained_layout=True)

    b1 = ax.bar(x - w, fpr_rev, w, label="Reversed (B -> A)", color=PALETTE["coral"])
    b2 = ax.bar(x, fpr_wiki, w, label="Wiki-Linked", color=PALETTE["amber"])
    b3 = ax.bar(x + w, fpr_rand, w, label="Random", color=PALETTE["slate"])

    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("False Positive Rate (FPR)")
    ax.set_ylim(0, min(1.08, max(fpr_rev + fpr_wiki + fpr_rand + [0.1]) * 1.22))
    ax.set_title("False Positive Rate by Negative Stratum (Lower is Better)")
    ax.legend(loc="upper left", ncol=3, frameon=True)

    out_path = out_dir / "fig4_negative_strata_fpr.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> int:
    _configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    builders = [
        make_fig1_scaling,
        make_fig2_baseline_comparison,
        make_fig3_retrieval_diagnostics,
        make_fig4_negative_strata_fpr,
    ]
    created: list[Path] = []
    for fn in builders:
        out = fn(FIGURES_DIR)
        if out is not None:
            created.append(out)
            print(f"[CREATED] {out.relative_to(PROJECT_ROOT)}")

    print(f"\nGenerated {len(created)} figure(s) in {FIGURES_DIR.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
