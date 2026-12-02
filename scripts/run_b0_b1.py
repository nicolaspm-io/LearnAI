"""Stage 2 runner: build/load local embeddings and evaluate B0 (Cosine) & B1 (L2 LogReg) on dev."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from learnai.baselines import cosine_scores_for_rows, fit_and_tune_b1, pair_feature_matrix
from learnai.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, RESULTS_DIR, SPLITS_DIR
from learnai.data import load_topics
from learnai.embeddings import load_or_build_embeddings
from learnai.metrics import (
    compute_classification_metrics,
    compute_direction_accuracy,
    tune_threshold_f1,
)


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_all_concepts() -> dict[int, str]:
    """Return mapping of all 219 concept IDs (208 NLP + 11 Neuro) -> display name."""
    topics = load_topics(RAW_DATA_DIR / "lecturebank" / "208topics.csv")
    concepts = {tid: d["topic_name"] for tid, d in topics.items()}
    neuro_dir = RAW_DATA_DIR / "wiki_neuro"
    if neuro_dir.exists():
        for p in neuro_dir.glob("*.json"):
            doc = json.loads(p.read_text(encoding="utf-8"))
            concepts[int(doc["topic_id"])] = doc["topic_name"]
    return concepts


def main() -> int:
    """Run B0 and B1 on dev and save dev baseline summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    args = parser.parse_args()

    concepts = load_all_concepts()
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (PROCESSED_DATA_DIR / "concepts.json").write_text(
        json.dumps({str(k): v for k, v in sorted(concepts.items())}, indent=2),
        encoding="utf-8",
    )

    chunks = _load_jsonl(PROCESSED_DATA_DIR / "chunks.jsonl")
    train_rows = _load_jsonl(SPLITS_DIR / "train.jsonl")
    dev_rows = _load_jsonl(SPLITS_DIR / "dev.jsonl")

    emb = load_or_build_embeddings(
        concepts=concepts,
        chunks=chunks,
        processed_dir=PROCESSED_DATA_DIR,
        model_name=args.model,
    )
    vec_map = emb["concept_id_to_vec"]

    # --- B0: Symmetric Cosine Similarity ---
    dev_cos = cosine_scores_for_rows(dev_rows, vec_map)
    y_dev = np.array([int(r["label"]) for r in dev_rows], dtype=int)
    b0_tau, _ = tune_threshold_f1(y_dev, dev_cos)
    b0_preds = (dev_cos >= b0_tau).astype(int)
    b0_m = compute_classification_metrics(y_dev, b0_preds, dev_cos)
    b0_scores_map = {
        (int(r["src_id"]), int(r["dst_id"])): float(s) for r, s in zip(dev_rows, dev_cos)
    }
    b0_m["direction_acc"] = compute_direction_accuracy(dev_rows, b0_scores_map)
    b0_m["threshold"] = b0_tau

    # --- B1: L2 Logistic Regression ---
    b1_model, best_c, b1_tau, b1_m = fit_and_tune_b1(train_rows, dev_rows, vec_map)
    dev_probs = b1_model.predict_proba(pair_feature_matrix(dev_rows, vec_map))[:, 1]
    b1_scores_map = {
        (int(r["src_id"]), int(r["dst_id"])): float(s) for r, s in zip(dev_rows, dev_probs)
    }
    b1_m["direction_acc"] = compute_direction_accuracy(dev_rows, b1_scores_map)
    b1_m["best_c"] = best_c
    b1_m["threshold"] = b1_tau

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = {"embedding_model": args.model, "dev": {"B0": b0_m, "B1": b1_m}}
    (RESULTS_DIR / "dev_b0_b1.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n=== Stage 2 Dev Results ({args.model}) ===")
    for name, m in (("B0 Cosine", b0_m), ("B1 L2-LogReg", b1_m)):
        print(
            f"  {name:<14} | P={m['precision']:.3f}  R={m['recall']:.3f}  "
            f"F1={m['f1']:.3f}  PR-AUC={m['pr_auc']:.3f}  DirAcc={m['direction_acc']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
