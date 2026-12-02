"""Data loading, Wikipedia chunking, and leakage-free split construction for LearnAI."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import pandas as pd


def load_topics(topics_csv: Path) -> dict[int, dict[str, Any]]:
    """Parse headerless LectureBank 208topics.csv, handling unquoted commas."""
    topics: dict[int, dict[str, Any]] = {}
    for raw_line in topics_csv.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        first_comma = line.find(",")
        topic_id = int(line[:first_comma].strip())
        rest = line[first_comma + 1 :]
        if rest.endswith(",NULL,NULL"):
            rest = rest[:-5]
        last_comma = rest.rfind(",")
        topic_name = rest[:last_comma].strip()
        wiki_url = rest[last_comma + 1 :].strip()
        topics[topic_id] = {
            "topic_id": topic_id,
            "topic_name": topic_name,
            "wiki_url": wiki_url,
        }
    return topics


def load_pairs(pairs_csv: Path) -> pd.DataFrame:
    """Load headerless LectureBank prerequisite_annotation.csv."""
    df = pd.read_csv(pairs_csv, header=None, names=["src_id", "dst_id", "label"])
    df["src_id"] = df["src_id"].astype(int)
    df["dst_id"] = df["dst_id"].astype(int)
    df["label"] = df["label"].astype(int)
    return df


def find_bidirectional_positives(df: pd.DataFrame) -> set[frozenset[int]]:
    """Return unordered pairs {a, b} where both (a, b) and (b, a) have label == 1."""
    pos = set(zip(df.loc[df["label"] == 1, "src_id"], df.loc[df["label"] == 1, "dst_id"]))
    return {frozenset((a, b)) for (a, b) in pos if (b, a) in pos and a < b}


def chunk_text(text: str, chunk_words: int = 240, overlap_words: int = 40) -> list[str]:
    """Split text into overlapping word chunks (~300 tokens with ~50-token overlap)."""
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_words:
        return [" ".join(words)]
    step = max(1, chunk_words - overlap_words)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        end = start + chunk_words
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
    return chunks


def build_chunks_from_wiki_dir(
    wiki_dir: Path,
    chunk_words: int = 240,
    overlap_words: int = 40,
) -> list[dict[str, Any]]:
    """Chunk all downloaded Wikipedia JSONs into one shared passage pool."""
    records: list[dict[str, Any]] = []
    json_files = sorted(
        (p for p in wiki_dir.glob("*.json") if p.name != "manifest.json"),
        key=lambda p: int(p.stem),
    )
    for path in json_files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        tid = int(doc["topic_id"])
        text = doc.get("text", "").strip()
        if not text:
            continue
        pieces = chunk_text(text, chunk_words=chunk_words, overlap_words=overlap_words)
        for idx, piece in enumerate(pieces):
            records.append(
                {
                    "chunk_id": f"chunk_{tid}_{idx}",
                    "topic_id": tid,
                    "topic_name": doc["topic_name"],
                    "resolved_title": doc.get("resolved_title", ""),
                    "chunk_index": idx,
                    "text": piece,
                }
            )
    return records


def build_splits(
    pairs_df: pd.DataFrame,
    topics: dict[int, dict[str, Any]],
    seed: int = 439,
    n_unseen_concepts: int = 20,
    dev_pos_count: int = 100,
    test_seen_pos_count: int = 240,
) -> tuple[dict[str, list[dict[str, Any]]], list[int], list[list[int]]]:
    """Construct leakage-free train, dev, test_seen, and test_unseen_concepts splits.

    Guarantees:
    1. No unordered pair {src, dst} appears in more than one split.
    2. The `n_unseen_concepts` held-out concepts appear ZERO times in train or dev.
    3. Dev, test_seen, and test_unseen_concepts each follow a 1:1:2 balance
       (positives : reversed-positives : random negatives).
    """
    rng = random.Random(seed)
    bidir_sets = find_bidirectional_positives(pairs_df)

    # Filter out self-pairs and any orphan topic IDs not present in 208topics.csv (e.g., ID 210)
    valid_ids = set(topics.keys())
    df = pairs_df[
        (pairs_df["src_id"] != pairs_df["dst_id"])
        & (pairs_df["src_id"].isin(valid_ids))
        & (pairs_df["dst_id"].isin(valid_ids))
    ].copy()

    # Map every directed pair to its label
    label_lookup: dict[tuple[int, int], int] = {
        (int(r.src_id), int(r.dst_id)): int(r.label) for r in df.itertuples(index=False)
    }

    # Choose n_unseen_concepts deterministically from concepts that participate in >= 2 positives
    pos_df = df[df["label"] == 1]
    pos_degree: dict[int, int] = {}
    for r in pos_df.itertuples(index=False):
        pos_degree[int(r.src_id)] = pos_degree.get(int(r.src_id), 0) + 1
        pos_degree[int(r.dst_id)] = pos_degree.get(int(r.dst_id), 0) + 1

    # Exclude the top-5 mega-roots (>50 outgoing) from unseen holdout so train keeps core roots
    out_pos_count = pos_df["src_id"].value_counts().to_dict()
    eligible_for_unseen = sorted(
        tid for tid, deg in pos_degree.items() if deg >= 2 and out_pos_count.get(tid, 0) <= 30
    )
    rng.shuffle(eligible_for_unseen)
    unseen_concepts = sorted(eligible_for_unseen[:n_unseen_concepts])
    unseen_set = set(unseen_concepts)

    def make_row(
        pair_num: int,
        src: int,
        dst: int,
        label: int,
        kind: str,
        prefix: str = "LB",
    ) -> dict[str, Any]:
        n_unseen = int(src in unseen_set) + int(dst in unseen_set)
        return {
            "pair_id": f"{prefix}_{pair_num:06d}",
            "src_id": src,
            "dst_id": dst,
            "src_name": topics[src]["topic_name"],
            "dst_name": topics[dst]["topic_name"],
            "label": label,
            "kind": kind,
            "unseen_concepts": n_unseen,
            "is_bidirectional_noise": frozenset((src, dst)) in bidir_sets,
        }

    # Partition clean (non-bidirectional) positive edges into unseen vs seen
    unseen_pos: list[tuple[int, int]] = []
    seen_pos: list[tuple[int, int]] = []
    for r in pos_df.itertuples(index=False):
        a, b = int(r.src_id), int(r.dst_id)
        if frozenset((a, b)) in bidir_sets:
            continue
        if a in unseen_set or b in unseen_set:
            unseen_pos.append((a, b))
        else:
            seen_pos.append((a, b))

    rng.shuffle(unseen_pos)
    rng.shuffle(seen_pos)

    # 1. Unseen-concept test positives (cap at 60 to keep API budget tight)
    unseen_pos_selected = unseen_pos[: min(60, len(unseen_pos))]

    # 2. Seen dev & test positives
    dev_pos_selected = seen_pos[:dev_pos_count]
    test_seen_pos_selected = seen_pos[dev_pos_count : dev_pos_count + test_seen_pos_count]

    used_unordered: set[frozenset[int]] = set()
    for group in (unseen_pos_selected, dev_pos_selected, test_seen_pos_selected):
        for a, b in group:
            used_unordered.add(frozenset((a, b)))

    # Helper to sample random true negatives (both directions label == 0)
    all_neg_seen: list[tuple[int, int]] = []
    all_neg_unseen: list[tuple[int, int]] = []
    for (a, b), lbl in label_lookup.items():
        if lbl != 0 or label_lookup.get((b, a), 0) != 0:
            continue
        if frozenset((a, b)) in used_unordered:
            continue
        if a in unseen_set or b in unseen_set:
            all_neg_unseen.append((a, b))
        else:
            all_neg_seen.append((a, b))

    rng.shuffle(all_neg_seen)
    rng.shuffle(all_neg_unseen)

    def sample_unique_negatives(
        pool: list[tuple[int, int]], count: int
    ) -> list[tuple[int, int]]:
        chosen: list[tuple[int, int]] = []
        for a, b in pool:
            key = frozenset((a, b))
            if key in used_unordered:
                continue
            used_unordered.add(key)
            chosen.append((a, b))
            if len(chosen) == count:
                break
        return chosen

    unseen_rand_neg = sample_unique_negatives(all_neg_unseen, 2 * len(unseen_pos_selected))
    dev_rand_neg = sample_unique_negatives(all_neg_seen, 2 * len(dev_pos_selected))
    test_seen_rand_neg = sample_unique_negatives(all_neg_seen, 2 * len(test_seen_pos_selected))

    # Assemble split lists
    counter = 1

    def assemble(
        positives: list[tuple[int, int]], rand_negs: list[tuple[int, int]]
    ) -> list[dict[str, Any]]:
        nonlocal counter
        out: list[dict[str, Any]] = []
        for a, b in positives:
            out.append(make_row(counter, a, b, 1, "pos"))
            counter += 1
            out.append(make_row(counter, b, a, 0, "reversed"))
            counter += 1
        for a, b in rand_negs:
            out.append(make_row(counter, a, b, 0, "random"))
            counter += 1
        rng.shuffle(out)
        return out

    dev_rows = assemble(dev_pos_selected, dev_rand_neg)
    test_seen_rows = assemble(test_seen_pos_selected, test_seen_rand_neg)
    test_unseen_rows = assemble(unseen_pos_selected, unseen_rand_neg)

    # Train gets all remaining pairs strictly among SEEN concepts with zero unordered overlap
    train_rows: list[dict[str, Any]] = []
    for r in df.itertuples(index=False):
        a, b, lbl = int(r.src_id), int(r.dst_id), int(r.label)
        if a in unseen_set or b in unseen_set:
            continue
        if frozenset((a, b)) in used_unordered:
            continue
        kind = "pos" if lbl == 1 else "random"
        train_rows.append(make_row(counter, a, b, lbl, kind))
        counter += 1

    splits = {
        "train": train_rows,
        "dev": dev_rows,
        "test_seen": test_seen_rows,
        "test_unseen_concepts": test_unseen_rows,
    }
    bidir_list = sorted(sorted(list(s)) for s in bidir_sets)
    return splits, unseen_concepts, bidir_list


def build_neuro_probe_split(topics: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    """Build the 24-pair cross-domain Neuroscience & Neuro->AI Bridge unseen probe."""
    neuro_names = {
        1001: "Cell (biology)",
        1002: "Neuron",
        1003: "Action potential",
        1004: "Synapse",
        1005: "Synaptic plasticity",
        1006: "Long-term potentiation",
        1007: "Hebbian theory",
        1008: "Hippocampus",
        1009: "Memory consolidation",
        1010: "Working memory",
        1011: "Episodic memory",
    }
    # Find Artificial neural network ID in LectureBank for cross-domain bridge
    ann_id = next(
        (
            tid
            for tid, d in topics.items()
            if d["topic_name"].lower() == "artificial neural network"
        ),
        None,
    )
    if ann_id is not None:
        neuro_names[ann_id] = topics[ann_id]["topic_name"]

    # 10 textbook-unambiguous neuroscience prerequisites (+ 1 Neuro -> AI bridge)
    positives: list[tuple[int, int]] = [
        (1001, 1002),  # Cell (biology) -> Neuron
        (1002, 1003),  # Neuron -> Action potential
        (1002, 1004),  # Neuron -> Synapse
        (1004, 1005),  # Synapse -> Synaptic plasticity
        (1005, 1006),  # Synaptic plasticity -> Long-term potentiation
        (1005, 1007),  # Synaptic plasticity -> Hebbian theory
        (1006, 1009),  # Long-term potentiation -> Memory consolidation
        (1008, 1009),  # Hippocampus -> Memory consolidation
        (1008, 1011),  # Hippocampus -> Episodic memory
    ]
    if ann_id is not None:
        positives.append((1007, ann_id))  # Hebbian theory -> Artificial neural network (Bridge!)
    else:
        positives.append((1003, 1004))

    siblings_and_unrelated: list[tuple[int, int]] = [
        (1010, 1006),  # Working memory <-> Long-term potentiation (siblings/distinct)
        (1003, 1008),  # Action potential <-> Hippocampus (not direct prerequisite)
        (1011, 1007),  # Episodic memory <-> Hebbian theory
        (1001, 1010),  # Cell (biology) <-> Working memory (too distant)
    ]

    rows: list[dict[str, Any]] = []
    idx = 1
    for a, b in positives:
        rows.append(
            {
                "pair_id": f"NEURO_{idx:04d}",
                "src_id": a,
                "dst_id": b,
                "src_name": neuro_names[a],
                "dst_name": neuro_names[b],
                "label": 1,
                "kind": "pos",
                "unseen_concepts": 2 if (a >= 1000 and b >= 1000) else 1,
                "is_bidirectional_noise": False,
            }
        )
        idx += 1
        rows.append(
            {
                "pair_id": f"NEURO_{idx:04d}",
                "src_id": b,
                "dst_id": a,
                "src_name": neuro_names[b],
                "dst_name": neuro_names[a],
                "label": 0,
                "kind": "reversed",
                "unseen_concepts": 2 if (a >= 1000 and b >= 1000) else 1,
                "is_bidirectional_noise": False,
            }
        )
        idx += 1

    for a, b in siblings_and_unrelated:
        rows.append(
            {
                "pair_id": f"NEURO_{idx:04d}",
                "src_id": a,
                "dst_id": b,
                "src_name": neuro_names[a],
                "dst_name": neuro_names[b],
                "label": 0,
                "kind": "random",
                "unseen_concepts": 2,
                "is_bidirectional_noise": False,
            }
        )
        idx += 1

    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    """Write rows to JSONL and return the file's SHA-256 hex digest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
