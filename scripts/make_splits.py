"""Freeze deterministic splits (seed=439) and build the chunked Wikipedia corpus.

Outputs:
- data/processed/chunks.jsonl            (gitignored; NLP + Neuroscience chunks)
- data/splits/train.jsonl                (committed)
- data/splits/dev.jsonl                  (committed)
- data/splits/test_seen.jsonl            (committed, LOCKED)
- data/splits/test_unseen_concepts.jsonl (committed, LOCKED — 20 unseen concepts)
- data/splits/test_probe_unseen.jsonl    (committed, LOCKED — Neuroscience probe)
- data/splits/manifest.json              (committed; counts, unseen list, SHA-256)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

# Ensure src/ is importable when run directly
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from learnai.config import PROCESSED_DATA_DIR, RANDOM_SEED, RAW_DATA_DIR, SPLITS_DIR
from learnai.data import (
    build_chunks_from_wiki_dir,
    build_neuro_probe_split,
    build_splits,
    load_pairs,
    load_topics,
    write_jsonl,
)


def main() -> int:
    """Create chunks and freeze all deterministic splits with SHA-256 manifest."""
    topics_csv = RAW_DATA_DIR / "lecturebank" / "208topics.csv"
    pairs_csv = RAW_DATA_DIR / "lecturebank" / "prerequisite_annotation.csv"
    wiki_dir = RAW_DATA_DIR / "wiki"
    neuro_dir = RAW_DATA_DIR / "wiki_neuro"

    topics = load_topics(topics_csv)
    pairs_df = load_pairs(pairs_csv)

    # 1. Build shared chunk pool (NLP + optional Neuroscience probe)
    nlp_chunks = build_chunks_from_wiki_dir(wiki_dir, chunk_words=240, overlap_words=40)
    neuro_chunks = (
        build_chunks_from_wiki_dir(neuro_dir, chunk_words=240, overlap_words=40)
        if neuro_dir.exists()
        else []
    )
    all_chunks = nlp_chunks + neuro_chunks
    chunks_path = PROCESSED_DATA_DIR / "chunks.jsonl"
    write_jsonl(chunks_path, all_chunks)
    print(
        f"[OK] Chunked {len(nlp_chunks):,} NLP chunks + {len(neuro_chunks):,} Neuroscience chunks "
        f"= {len(all_chunks):,} total -> {chunks_path.relative_to(PROJECT_ROOT)}"
    )

    # 2. Build leakage-free LectureBank splits + Neuroscience probe
    splits, unseen_concepts, bidir_pairs = build_splits(
        pairs_df,
        topics,
        seed=RANDOM_SEED,
        n_unseen_concepts=20,
        dev_pos_count=100,
        test_seen_pos_count=240,
    )
    splits["test_probe_unseen"] = build_neuro_probe_split(topics)

    # 3. Write frozen JSONLs and record manifest
    manifest: dict[str, object] = {
        "seed": RANDOM_SEED,
        "total_topics": len(topics),
        "total_raw_pairs": len(pairs_df),
        "bidirectional_noisy_pairs_count": len(bidir_pairs),
        "unseen_concept_ids": unseen_concepts,
        "unseen_concept_names": [topics[tid]["topic_name"] for tid in unseen_concepts],
        "chunk_counts": {"nlp": len(nlp_chunks), "neuro": len(neuro_chunks)},
        "splits": {},
    }

    split_meta: dict[str, object] = {}
    for name, rows in splits.items():
        out_path = SPLITS_DIR / f"{name}.jsonl"
        sha = write_jsonl(out_path, rows)
        pos_cnt = sum(1 for r in rows if r["label"] == 1)
        rev_cnt = sum(1 for r in rows if r["kind"] == "reversed")
        rand_cnt = sum(1 for r in rows if r["kind"] == "random")
        split_meta[name] = {
            "total": len(rows),
            "pos": pos_cnt,
            "reversed": rev_cnt,
            "random": rand_cnt,
            "sha256": sha,
        }
        print(
            f"[OK] {name:<22} | total={len(rows):>5} "
            f"(pos={pos_cnt:>3}, rev={rev_cnt:>3}, rand={rand_cnt:>5})"
        )

    manifest["splits"] = split_meta
    manifest_path = SPLITS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[DONE] Frozen manifest written to {manifest_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
