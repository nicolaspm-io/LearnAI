"""Freeze deterministic 1:1:1:1 splits (seed=439) and build the chunked Wikipedia corpus.

Outputs:
- data/processed/chunks.jsonl            (gitignored; boilerplate-stripped NLP + Neuro chunks)
- data/splits/train.jsonl                (committed; deduplicated, conflict-free)
- data/splits/dev.jsonl                  (committed; 1:1:1:1 pos:rev:wiki_linked:random)
- data/splits/test_seen.jsonl            (committed, LOCKED; 1:1:1:1)
- data/splits/test_unseen_concepts.jsonl (committed, LOCKED; ALL clean unseen positives, 1:1:1:1)
- data/splits/test_probe_unseen.jsonl    (committed; qualitative cross-domain demo probe)
- data/splits/manifest.json              (committed; counts, checksums, unseen list, SHA-256)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from learnai.config import PROCESSED_DATA_DIR, RANDOM_SEED, RAW_DATA_DIR, SPLITS_DIR  # noqa: E402
from learnai.data import (  # noqa: E402
    build_chunks_from_wiki_dir,
    build_neuro_probe_split,
    build_splits,
    extract_wiki_linked_unordered,
    load_pairs,
    load_topics,
    write_jsonl,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    """Create boilerplate-stripped chunks and freeze all deterministic splits with manifest."""
    topics_csv = RAW_DATA_DIR / "lecturebank" / "208topics.csv"
    pairs_csv = RAW_DATA_DIR / "lecturebank" / "prerequisite_annotation.csv"
    wiki_dir = RAW_DATA_DIR / "wiki"
    neuro_dir = RAW_DATA_DIR / "wiki_neuro"

    topics = load_topics(topics_csv)
    pairs_df = load_pairs(pairs_csv)
    raw_checksums = {
        "208topics.csv": _sha256_file(topics_csv),
        "prerequisite_annotation.csv": _sha256_file(pairs_csv),
    }

    # 1. Build shared chunk pool (boilerplate stripped)
    nlp_chunks = build_chunks_from_wiki_dir(
        wiki_dir, chunk_words=240, overlap_words=40, strip_boilerplate=True
    )
    neuro_chunks = (
        build_chunks_from_wiki_dir(
            neuro_dir, chunk_words=240, overlap_words=40, strip_boilerplate=True
        )
        if neuro_dir.exists()
        else []
    )
    all_chunks = nlp_chunks + neuro_chunks
    chunks_path = PROCESSED_DATA_DIR / "chunks.jsonl"
    chunks_sha = write_jsonl(chunks_path, all_chunks)
    print(
        f"[OK] Chunked {len(nlp_chunks):,} NLP + {len(neuro_chunks):,} Neuro "
        f"= {len(all_chunks):,} total -> {chunks_path.relative_to(PROJECT_ROOT)}"
    )

    # 2. Extract Wikipedia-linked concept pairs (model-agnostic hard negatives)
    wiki_linked_unordered = extract_wiki_linked_unordered(wiki_dir, set(topics.keys()))
    print(f"[OK] Extracted {len(wiki_linked_unordered):,} unordered Wikipedia-linked concept pairs")

    # 3. Build leakage-free 1:1:1:1 LectureBank splits + qualitative Neuroscience probe
    splits, unseen_concepts, bidir_pairs, diagnostics = build_splits(
        pairs_df,
        topics,
        wiki_linked_unordered=wiki_linked_unordered,
        seed=RANDOM_SEED,
        n_unseen_concepts=20,
        dev_pos_count=100,
        test_seen_pos_count=240,
        cap_unseen_pos=None,
    )
    splits["test_probe_unseen"] = build_neuro_probe_split(topics)

    # 4. Write frozen JSONLs and record manifest
    manifest: dict[str, object] = {
        "schema_version": 2,
        "seed": RANDOM_SEED,
        "raw_csv_sha256": raw_checksums,
        "total_topics": len(topics),
        "total_raw_pairs": len(pairs_df),
        "bidirectional_noisy_pairs_count": len(bidir_pairs),
        "wiki_linked_unordered_pairs_count": len(wiki_linked_unordered),
        "unseen_concept_ids": unseen_concepts,
        "unseen_concept_names": [topics[tid]["topic_name"] for tid in unseen_concepts],
        "chunk_counts": {"nlp": len(nlp_chunks), "neuro": len(neuro_chunks)},
        "chunks_sha256": chunks_sha,
        **diagnostics,
        "splits": {},
    }

    split_meta: dict[str, object] = {}
    for name, rows in splits.items():
        out_path = SPLITS_DIR / f"{name}.jsonl"
        sha = write_jsonl(out_path, rows)
        pos_cnt = sum(1 for r in rows if r["label"] == 1)
        rev_cnt = sum(1 for r in rows if r["kind"] == "reversed")
        wiki_cnt = sum(1 for r in rows if r["kind"] == "wiki_linked")
        rand_cnt = sum(1 for r in rows if r["kind"] == "random")
        other_neg_cnt = sum(
            1
            for r in rows
            if r["label"] == 0 and r["kind"] not in {"reversed", "wiki_linked", "random"}
        )
        role = "qualitative_demo_probe" if name == "test_probe_unseen" else "benchmark_split"
        split_meta[name] = {
            "role": role,
            "total": len(rows),
            "pos": pos_cnt,
            "reversed": rev_cnt,
            "wiki_linked": wiki_cnt,
            "random": rand_cnt,
            "other_neg": other_neg_cnt,
            "sha256": sha,
        }
        print(
            f"[OK] {name:<22} | total={len(rows):>5} "
            f"(pos={pos_cnt:>3}, rev={rev_cnt:>3}, wiki={wiki_cnt:>4}, rand={rand_cnt:>5})"
        )

    manifest["splits"] = split_meta
    manifest_path = SPLITS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] Frozen manifest v2 written to {manifest_path.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
