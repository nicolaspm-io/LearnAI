"""Bundle split labels, dev LLM judgments and dev metrics into app/web/data.json.

The web/desktop demo (app/web/index.html) needs no Python, raw data or network at runtime.
Run: python scripts/build_web_demo.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
PREDS = ROOT / "results" / "predictions"
OUT = ROOT / "app" / "web" / "data.json"
SPLIT_NAMES = ["train", "dev", "test_seen", "test_unseen_concepts", "test_probe_unseen"]
METRIC_KEYS = ["precision", "recall", "f1", "fpr", "direction_acc", "natural_precision_reweighted"]


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> int:
    manifest = json.loads((SPLITS / "manifest.json").read_text(encoding="utf-8"))
    unseen = set(manifest["unseen_concept_ids"])
    names: dict[int, str] = {}
    edges = []
    for split in SPLIT_NAMES:
        for r in _jsonl(SPLITS / f"{split}.jsonl"):
            names[int(r["src_id"])] = r["src_name"]
            names[int(r["dst_id"])] = r["dst_name"]
            if int(r["label"]) == 1:
                edges.append([int(r["src_id"]), int(r["dst_id"]), split])

    judgments: dict[str, dict] = {}
    for method in ["V1", "V2", "V3"]:
        for r in _jsonl(PREDS / f"{method}_dev.jsonl"):
            key = f"{r['src_id']}>{r['dst_id']}"
            rec = judgments.setdefault(key, {"kind": r["kind"], "label": int(r["label"]), "m": {}})
            rec["m"][method] = {
                "pred": int(r["pred"]),
                "p": round(float(r.get("p_yes", 0.0)), 3),
                "why": r.get("rationale", ""),
                "cited": r.get("cited_chunk_ids", []),
                "chunks": r.get("chunk_ids", []),
            }

    dev_metrics = {}
    b01 = json.loads((ROOT / "results" / "dev_b0_b1.json").read_text())["dev"]
    b2 = json.loads((ROOT / "results" / "dev_b2_and_v3_retrieval.json").read_text())["dev_b2"]
    llm = json.loads((ROOT / "results" / "eval_dev.json").read_text())
    for k, v in {**b01, "B2": b2["B2_norm"]}.items():
        dev_metrics[k] = {m: v.get(m) for m in METRIC_KEYS}
    for row in llm["summary"]:
        if row.get("split") == "dev":
            dev_metrics[row["method"]] = {m: row.get(m) for m in METRIC_KEYS}

    data = {
        "concepts": {str(k): v for k, v in sorted(names.items())},
        "unseen": sorted(unseen),
        "edges": edges,
        "judgments": judgments,
        "dev_metrics": dev_metrics,
        "llm": {"model": llm.get("model"), "k": llm.get("top_k"), "alpha": llm.get("v3_alpha")},
    }
    OUT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(
        f"Wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB): {len(names)} concepts, "
        f"{len(edges)} gold edges, {len(judgments)} dev pairs judged"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
