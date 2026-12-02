"""Unit tests verifying zero data leakage across frozen LectureBank splits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

SPLITS_DIR = Path(__file__).resolve().parents[1] / "data" / "splits"


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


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
def test_eval_split_balance() -> None:
    """Dev, test_seen, and test_unseen_concepts must maintain exact 1:1:2 balance."""
    for name in ("dev", "test_seen", "test_unseen_concepts"):
        rows = _load_jsonl(SPLITS_DIR / f"{name}.jsonl")
        n_pos = sum(1 for r in rows if r["kind"] == "pos" and r["label"] == 1)
        n_rev = sum(1 for r in rows if r["kind"] == "reversed" and r["label"] == 0)
        n_rand = sum(1 for r in rows if r["kind"] == "random" and r["label"] == 0)
        assert n_pos > 0
        assert n_pos == n_rev, f"{name}: pos ({n_pos}) != rev ({n_rev})"
        assert n_rand == 2 * n_pos, f"{name}: rand ({n_rand}) != 2 * pos ({2 * n_pos})"
