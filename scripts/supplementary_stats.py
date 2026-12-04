"""Supplementary robustness statistics for the report (reads committed predictions; zero LLM calls).

Writes results/supplementary_stats.json WITHOUT touching any locked artifact. Contents:
  1. nonhub_paired_tests      : paired clustered-bootstrap F1 diff + McNemar on the non-hub-source
                                stratum (POST-HOC subgroup analysis; label it exploratory).
  2. concept_clustered_unseen : bootstrap resampling the 20 held-out unseen CONCEPTS (the true unit
                                of generalization) instead of unordered pairs.
  3. natural_precision_detail : per-stratum FP counts, Wilson 95% CI on the random-stratum FPR,
                                and NatPrec sensitivity to ONE extra random-stratum false positive.
  4. holm_adjusted            : Holm step-down adjustment of all bootstrap p-values in
                                results/significance_tests.json (per split family).
  5. trivial_all_positive_f1  : F1 of "always predict prerequisite" per split (= 2*pi/(1+pi)).

Bootstrap p-values use the (count + 1) / (B + 1) convention so they are never reported as 0.
Usage: python scripts/supplementary_stats.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from learnai.config import RESULTS_DIR, SPLITS_DIR  # noqa: E402
from learnai.metrics import compute_classification_metrics, compute_fpr_by_kind  # noqa: E402
from learnai.stats import (  # noqa: E402
    bayes_reweighted_precision,
    paired_bootstrap_f1_diff,
    paired_mcnemar,
)

PRED_DIR = RESULTS_DIR / "predictions"
B = 4000
SEED = 439


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _preds(method: str, split: str, rows: list[dict[str, Any]]) -> np.ndarray:
    pred_rows = _load_jsonl(PRED_DIR / f"{method}_{split}.jsonl")
    by_id = {r["pair_id"]: int(r["pred"]) for r in pred_rows}
    return np.array([by_id[r["pair_id"]] for r in rows], dtype=int)


def _f1(y: np.ndarray, p: np.ndarray) -> float:
    return float(compute_classification_metrics(y, p)["f1"])


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    phat = k / n
    den = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / den
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def _holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running = 0.0
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        adjusted[name] = round(running, 6)
    return adjusted


def nonhub_paired_tests(hub_ids: set[int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    comparisons = [
        ("V3", "V2"),
        ("V3", "V1"),
        ("V2", "V1"),
        ("V3", "B1_Bilinear"),
        ("V3", "DegreePrior"),
        ("V3", "OneHotID"),
        ("V2", "B1_Bilinear"),
        ("V2", "DegreePrior"),
    ]
    for split in ("test_seen", "test_unseen_concepts"):
        all_rows = _load_jsonl(SPLITS_DIR / f"{split}.jsonl")
        keep = [i for i, r in enumerate(all_rows) if int(r["src_id"]) not in hub_ids]
        rows = [all_rows[i] for i in keep]
        y = np.array([int(r["label"]) for r in rows], dtype=int)
        res: dict[str, Any] = {"n_rows": len(rows), "n_pos": int(y.sum())}
        for a, b in comparisons:
            pa = _preds(a, split, all_rows)[keep]
            pb = _preds(b, split, all_rows)[keep]
            boot = paired_bootstrap_f1_diff(rows, pa, pb, n_resamples=B, seed=SEED)
            mc = paired_mcnemar(y, pa, pb)
            res[f"{a}_vs_{b}"] = {
                "f1_a": round(_f1(y, pa), 4),
                "f1_b": round(_f1(y, pb), 4),
                "f1_diff": round(boot["obs_f1_diff"], 4),
                "ci_95": [round(x, 4) for x in boot["ci_95"]],
                "boot_p": round(max(boot["p_value"], 2.0 / (B + 1)), 4),
                "mcnemar_p": round(mc["p_value"], 4),
                "discordant_a_only_b_only": [mc["n10_a_only"], mc["n01_b_only"]],
            }
        out[split] = res
    return out


def concept_clustered_unseen(unseen: set[int]) -> dict[str, Any]:
    split = "test_unseen_concepts"
    rows = _load_jsonl(SPLITS_DIR / f"{split}.jsonl")
    y = np.array([int(r["label"]) for r in rows], dtype=int)
    clusters: dict[int, list[int]] = {}
    for i, r in enumerate(rows):
        key = min(c for c in (int(r["src_id"]), int(r["dst_id"])) if c in unseen)
        clusters.setdefault(key, []).append(i)
    groups = [np.array(v) for v in clusters.values()]
    rng = np.random.default_rng(SEED)
    draws = [
        np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        for _ in range(B)
    ]
    methods = ["DegreePrior", "OneHotID", "B1", "B1_Bilinear", "V1", "V2", "V3"]
    preds = {m: _preds(m, split, rows) for m in methods}
    out: dict[str, Any] = {"n_concept_clusters": len(groups), "per_method_f1": {}, "paired": {}}
    for m in methods:
        f = [_f1(y[idx], preds[m][idx]) for idx in draws]
        out["per_method_f1"][m] = {
            "f1": round(_f1(y, preds[m]), 4),
            "ci_95": [
                round(float(np.percentile(f, 2.5)), 4),
                round(float(np.percentile(f, 97.5)), 4),
            ],
        }
    for a, b in [
        ("B1_Bilinear", "OneHotID"),
        ("B1_Bilinear", "B1"),
        ("V3", "V2"),
        ("V3", "OneHotID"),
        ("V3", "B1_Bilinear"),
        ("V2", "OneHotID"),
    ]:
        d = np.array([_f1(y[idx], preds[a][idx]) - _f1(y[idx], preds[b][idx]) for idx in draws])
        tail = min(int((d <= 0).sum()), int((d >= 0).sum()))
        out["paired"][f"{a}_vs_{b}"] = {
            "f1_diff": round(_f1(y, preds[a]) - _f1(y, preds[b]), 4),
            "ci_95": [
                round(float(np.percentile(d, 2.5)), 4),
                round(float(np.percentile(d, 97.5)), 4),
            ],
            "p_two_sided": round(min(1.0, 2.0 * (tail + 1) / (B + 1)), 4),
        }
    return out


def natural_precision_detail(weights: dict[str, float], prev: float) -> dict[str, Any]:
    out: dict[str, Any] = {}
    methods = ["DegreePrior", "OneHotID", "B1", "B1_Bilinear", "B2_norm", "V1", "V2", "V3"]
    for split in ("test_seen", "test_unseen_concepts"):
        rows = _load_jsonl(SPLITS_DIR / f"{split}.jsonl")
        y = np.array([int(r["label"]) for r in rows], dtype=int)
        n_by_kind: dict[str, int] = {}
        for r in rows:
            if int(r["label"]) == 0:
                n_by_kind[r["kind"]] = n_by_kind.get(r["kind"], 0) + 1
        res: dict[str, Any] = {}
        for m in methods:
            p = _preds(m, split, rows)
            recall = float(compute_classification_metrics(y, p)["recall"])
            fpr = compute_fpr_by_kind(rows, p)
            fp_counts = {
                k: int(round(fpr.get(f"fpr_{k}", 0.0) * n)) for k, n in n_by_kind.items()
            }
            _, nat = bayes_reweighted_precision(recall, fpr, weights, prev)
            bumped = dict(fpr)
            bumped["fpr_random"] = fpr.get("fpr_random", 0.0) + 1.0 / n_by_kind["random"]
            _, nat_plus1 = bayes_reweighted_precision(recall, bumped, weights, prev)
            hi = dict(fpr)
            hi["fpr_random"] = _wilson(fp_counts["random"], n_by_kind["random"])[1]
            _, nat_pess = bayes_reweighted_precision(recall, hi, weights, prev)
            res[m] = {
                "natural_precision": round(nat, 4),
                "fp_counts": {k: f"{fp_counts[k]}/{n_by_kind[k]}" for k in n_by_kind},
                "fpr_random_wilson_95": [
                    round(x, 4) for x in _wilson(fp_counts["random"], n_by_kind["random"])
                ],
                "natural_precision_plus_one_random_fp": round(nat_plus1, 4),
                "natural_precision_at_wilson_upper_fpr_random": round(nat_pess, 4),
            }
        out[split] = res
    return out


def holm_adjusted() -> dict[str, Any]:
    sig = json.loads((RESULTS_DIR / "significance_tests.json").read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    for split, comps in sig.items():
        boot = {
            k: max(v["f1_clustered_bootstrap"]["p_value"], 2.0 / 2001) for k, v in comps.items()
        }
        mcn = {k: v["mcnemar"]["p_value"] for k, v in comps.items()}
        out[split] = {"bootstrap_holm": _holm(boot), "mcnemar_holm": _holm(mcn)}
    return out


def main() -> int:
    manifest = json.loads((SPLITS_DIR / "manifest.json").read_text(encoding="utf-8"))
    hub_ids = {int(x) for x in manifest["top10_train_hub_ids"]}
    unseen = {int(x) for x in manifest["unseen_concept_ids"]}
    weights = manifest["natural_negative_weights"]
    prev = float(manifest["natural_prevalence"])

    trivial: dict[str, float] = {}
    for split in ("dev", "test_seen", "test_unseen_concepts", "test_probe_unseen"):
        rows = _load_jsonl(SPLITS_DIR / f"{split}.jsonl")
        pi = sum(int(r["label"]) for r in rows) / len(rows)
        trivial[split] = round(2 * pi / (1 + pi), 4)

    out = {
        "note": "Post-hoc robustness analyses; locked artifacts are unchanged.",
        "bootstrap_resamples": B,
        "trivial_all_positive_f1": trivial,
        "nonhub_paired_tests": nonhub_paired_tests(hub_ids),
        "concept_clustered_unseen": concept_clustered_unseen(unseen),
        "natural_precision_detail": natural_precision_detail(weights, prev),
        "holm_adjusted": holm_adjusted(),
    }
    out_path = RESULTS_DIR / "supplementary_stats.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {out_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
