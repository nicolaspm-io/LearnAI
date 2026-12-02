"""Unit tests verifying zero leakage, 1:1:1:1 balance, and SHA-256 reproducibility of splits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from learnai.config import RANDOM_SEED, RAW_DATA_DIR
from learnai.data import (
    build_neuro_probe_split,
    build_splits,
    extract_wiki_linked_unordered,
    load_pairs,
    load_topics,
)

SPLITS_DIR = Path(__file__).resolve().parents[1] / "data" / "splits"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _sha256_rows(rows: list[dict]) -> str:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.mark.skipif(
    not (SPLITS_DIR / "manifest.json").exists(),
    reason="Frozen splits not generated yet",
)
def test_zero_unordered_pair_leakage() -> None:
    """No unordered concept pair {A, B} may appear in more than one LectureBank split."""
    split_names = ["train", "dev", "test_seen", "test_unseen_concepts"]
    seen_pairs: dict[frozenset[int], str] = {}

    for name in split_names:
        rows = _load_jsonl(SPLITS_DIR / f"{name}.jsonl")
        assert len(rows) > 0, f"Split {name} is empty"
        local_unordered = {frozenset((r["src_id"], r["dst_id"])) for r in rows}
        for pair in local_unordered:
            assert pair not in seen_pairs, (
                f"Leakage detected: pair {set(pair)} in both {seen_pairs[pair]} and {name}"
            )
            seen_pairs[pair] = name


@pytest.mark.skipif(
    not (SPLITS_DIR / "manifest.json").exists(),
    reason="Frozen splits not generated yet",
)
def test_no_duplicate_ordered_pairs_in_any_split() -> None:
    """Every split (including train) must have zero duplicate ordered (src_id, dst_id) pairs."""
    for name in ("train", "dev", "test_seen", "test_unseen_concepts", "test_probe_unseen"):
        rows = _load_jsonl(SPLITS_DIR / f"{name}.jsonl")
        ordered = [(int(r["src_id"]), int(r["dst_id"])) for r in rows]
        assert len(ordered) == len(set(ordered)), f"Duplicate ordered pairs found in {name}"


@pytest.mark.skipif(
    not (SPLITS_DIR / "manifest.json").exists(),
    reason="Frozen splits not generated yet",
)
def test_unseen_concepts_absent_from_train_and_dev() -> None:
    """The 20 held-out unseen concepts must appear ZERO times in train or dev."""
    manifest = json.loads((SPLITS_DIR / "manifest.json").read_text(encoding="utf-8"))
    unseen_ids = set(manifest["unseen_concept_ids"])
    assert len(unseen_ids) == 20

    for name in ("train", "dev"):
        rows = _load_jsonl(SPLITS_DIR / f"{name}.jsonl")
        for r in rows:
            assert r["src_id"] not in unseen_ids, f"Unseen concept {r['src_id']} leaked into {name}"
            assert r["dst_id"] not in unseen_ids, f"Unseen concept {r['dst_id']} leaked into {name}"

    unseen_rows = _load_jsonl(SPLITS_DIR / "test_unseen_concepts.jsonl")
    assert len(unseen_rows) > 0
    for r in unseen_rows:
        assert r["src_id"] in unseen_ids or r["dst_id"] in unseen_ids


@pytest.mark.skipif(
    not (SPLITS_DIR / "manifest.json").exists(),
    reason="Frozen splits not generated yet",
)
def test_eval_split_1_1_1_1_balance() -> None:
    """Dev, test_seen, and test_unseen_concepts maintain exact 1:1:1:1 balance."""
    for name in ("dev", "test_seen", "test_unseen_concepts"):
        rows = _load_jsonl(SPLITS_DIR / f"{name}.jsonl")
        n_pos = sum(1 for r in rows if r["kind"] == "pos" and r["label"] == 1)
        n_rev = sum(1 for r in rows if r["kind"] == "reversed" and r["label"] == 0)
        n_wiki = sum(1 for r in rows if r["kind"] == "wiki_linked" and r["label"] == 0)
        n_rand = sum(1 for r in rows if r["kind"] == "random" and r["label"] == 0)
        assert n_pos > 0
        assert n_pos == n_rev, f"{name}: pos ({n_pos}) != rev ({n_rev})"
        assert n_pos == n_wiki, f"{name}: pos ({n_pos}) != wiki_linked ({n_wiki})"
        assert n_pos == n_rand, f"{name}: pos ({n_pos}) != random ({n_rand})"


@pytest.mark.skipif(
    not (SPLITS_DIR / "manifest.json").exists(),
    reason="Frozen splits not generated yet",
)
def test_manifest_sha256_matches_files_on_disk() -> None:
    """Committed JSONL files must match the SHA-256 hashes recorded in manifest.json."""
    manifest = json.loads((SPLITS_DIR / "manifest.json").read_text(encoding="utf-8"))
    for name, meta in manifest["splits"].items():
        path = SPLITS_DIR / f"{name}.jsonl"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == meta["sha256"], f"SHA-256 mismatch for {name}.jsonl"


@pytest.mark.skipif(
    not (RAW_DATA_DIR / "lecturebank" / "prerequisite_annotation.csv").exists()
    or not (RAW_DATA_DIR / "wiki").exists(),
    reason="Raw LectureBank/Wikipedia data not present (skipped in CI)",
)
def test_build_splits_reproduces_manifest_deterministically() -> None:
    """Regenerating splits from raw CSVs + wiki links must match manifest.json hashes."""
    manifest = json.loads((SPLITS_DIR / "manifest.json").read_text(encoding="utf-8"))
    topics = load_topics(RAW_DATA_DIR / "lecturebank" / "208topics.csv")
    pairs_df = load_pairs(RAW_DATA_DIR / "lecturebank" / "prerequisite_annotation.csv")
    wiki_linked = extract_wiki_linked_unordered(RAW_DATA_DIR / "wiki", set(topics.keys()))

    splits, _, _, _ = build_splits(
        pairs_df,
        topics,
        wiki_linked_unordered=wiki_linked,
        seed=RANDOM_SEED,
        n_unseen_concepts=20,
        dev_pos_count=100,
        test_seen_pos_count=240,
        cap_unseen_pos=None,
    )
    splits["test_probe_unseen"] = build_neuro_probe_split(topics)

    for name, rows in splits.items():
        assert _sha256_rows(rows) == manifest["splits"][name]["sha256"]
