"""Rebuild results/error_audit_summary.json from the hand-coded results/error_sample_60.csv.

The 60 rows were sampled by scripts/run_eval.py (seed=439) from all V3 test_seen errors and their
`error_category` / `notes` columns were coded manually. Category `retrieval_miss_or_hub_drift` was
assigned to exactly the rows where V2 was correct and V3 was wrong (operational definition).
Usage: python scripts/summarize_error_audit.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
CATEGORIES = (
    "label_noise_overbroad_hub",
    "strict_threshold_indirect",
    "retrieval_miss_or_hub_drift",
    "sibling_or_related_not_prereq",
    "direction_reversed",
    "concept_ambiguity",
)


def main() -> int:
    with (RESULTS_DIR / "error_sample_60.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    uncoded = [r["pair_id"] for r in rows if not r["error_category"].strip()]
    if uncoded:
        raise SystemExit(f"[ERROR] {len(uncoded)} rows lack error_category; refusing to summarize.")
    unknown = {r["error_category"] for r in rows} - set(CATEGORIES)
    if unknown:
        raise SystemExit(f"[ERROR] Unknown categories: {sorted(unknown)}")
    counts = {c: sum(1 for r in rows if r["error_category"] == c) for c in CATEGORIES}
    out = {
        "total_audited": len(rows),
        "counts": counts,
        "v2_right_v3_wrong_count": sum(
            1 for r in rows if r["v2_pred"] == r["label"] and r["v3_pred"] != r["label"]
        ),
        "relational_databases_noise_count": sum(
            1
            for r in rows
            if r["src_name"].strip().lower() == "relational databases"
            and r["error_category"] == "label_noise_overbroad_hub"
        ),
    }
    (RESULTS_DIR / "error_audit_summary.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[OK] Wrote results/error_audit_summary.json: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
