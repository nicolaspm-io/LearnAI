"""Data loading, Wikipedia chunking, and leakage-free 1:1:1:1 split construction for LearnAI."""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd

BOILERPLATE_HEADING_RE = re.compile(
    r"(?im)^==+\s*(see also|references|external links|"
    r"further reading|notes|bibliography|sources)\s*==+\s*$"
)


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


def clean_pairs_df(
    pairs_df: pd.DataFrame,
    valid_ids: set[int],
) -> tuple[pd.DataFrame, list[list[int]], int]:
    """Filter self-pairs/orphans, drop conflicting ordered pairs, and deduplicate rows.

    Returns:
        (clean_df, conflicting_ordered_pairs, duplicate_rows_removed)
    """
    df = pairs_df[
        (pairs_df["src_id"] != pairs_df["dst_id"])
        & (pairs_df["src_id"].isin(valid_ids))
        & (pairs_df["dst_id"].isin(valid_ids))
    ].copy()

    lbl_nunique = df.groupby(["src_id", "dst_id"])["label"].nunique()
    conflict_pairs = sorted(
        [int(s), int(d)] for (s, d), n_uniq in lbl_nunique.items() if int(n_uniq) > 1
    )
    conflict_set = {(s, d) for s, d in conflict_pairs}

    if conflict_set:
        keep_mask = [
            (int(s), int(d)) not in conflict_set
            for s, d in zip(df["src_id"], df["dst_id"])
        ]
        df = df[keep_mask].copy()

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["src_id", "dst_id"], keep="first").reset_index(drop=True)
    duplicates_removed = before_dedup - len(df)
    return df, conflict_pairs, duplicates_removed


def find_bidirectional_positives(df: pd.DataFrame) -> set[frozenset[int]]:
    """Return unordered pairs {a, b} where both (a, b) and (b, a) have label == 1."""
    pos = set(zip(df.loc[df["label"] == 1, "src_id"], df.loc[df["label"] == 1, "dst_id"]))
    return {frozenset((a, b)) for (a, b) in pos if (b, a) in pos and a < b}


def strip_wiki_boilerplate(text: str) -> str:
    """Truncate Wikipedia plain-text extract at the first trailing boilerplate section."""
    match = BOILERPLATE_HEADING_RE.search(text)
    if match:
        return text[: match.start()].strip()
    return text.strip()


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
    strip_boilerplate: bool = True,
) -> list[dict[str, Any]]:
    """Chunk all downloaded Wikipedia JSONs into one shared passage pool."""
    records: list[dict[str, Any]] = []
    json_files = sorted(
        (p for p in wiki_dir.glob("*.json") if p.stem.isdigit()),
        key=lambda p: int(p.stem),
    )
    for path in json_files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        tid = int(doc["topic_id"])
        raw_text = str(doc.get("text", ""))
        text = strip_wiki_boilerplate(raw_text) if strip_boilerplate else raw_text.strip()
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


def extract_wiki_linked_unordered(
    wiki_dir: Path,
    valid_ids: set[int],
) -> set[frozenset[int]]:
    """Return unordered concept pairs {a, b} connected by a direct Wikipedia hyperlink."""
    title_to_tids: dict[str, list[int]] = {}
    docs: dict[int, dict[str, Any]] = {}
    for path in sorted(wiki_dir.glob("*.json")):
        if not path.stem.isdigit():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        tid = int(doc["topic_id"])
        if tid not in valid_ids:
            continue
        docs[tid] = doc
        resolved_title = str(doc.get("resolved_title", "")).strip()
        if resolved_title:
            title_to_tids.setdefault(resolved_title, []).append(tid)

    linked: set[frozenset[int]] = set()
    for tid, doc in docs.items():
        for link_title in doc.get("internal_links", []):
            for dst_tid in title_to_tids.get(str(link_title), []):
                if dst_tid != tid:
                    linked.add(frozenset((tid, dst_tid)))
    return linked


def build_splits(
    pairs_df: pd.DataFrame,
    topics: dict[int, dict[str, Any]],
    wiki_linked_unordered: set[frozenset[int]] | None = None,
    seed: int = 439,
    n_unseen_concepts: int = 20,
    dev_pos_count: int = 100,
    test_seen_pos_count: int = 240,
    cap_unseen_pos: int | None = None,
) -> tuple[dict[str, list[dict[str, Any]]], list[int], list[list[int]], dict[str, Any]]:
    """Construct leakage-free train, dev, test_seen, and test_unseen_concepts splits.

    Guarantees:
    1. Duplicate ordered pairs are removed and conflicting ordered pairs are dropped.
    2. No unordered pair {src, dst} appears in more than one split.
    3. The `n_unseen_concepts` held-out concepts appear ZERO times in train or dev.
    4. When `wiki_linked_unordered` is provided, dev, test_seen, and test_unseen_concepts
       follow an exact 1:1:1:1 balance (pos : reversed : wiki_linked : random).
       Otherwise they fall back to 1:1:2 (pos : reversed : random).
    """
    rng = random.Random(seed)
    valid_ids = set(topics.keys())
    wiki_linked = wiki_linked_unordered or set()

    df, conflict_pairs, duplicates_removed = clean_pairs_df(pairs_df, valid_ids)
    conflict_unordered = {frozenset((s, d)) for s, d in conflict_pairs}
    bidir_sets = find_bidirectional_positives(df)

    label_lookup: dict[tuple[int, int], int] = {
        (int(r.src_id), int(r.dst_id)): int(r.label) for r in df.itertuples(index=False)
    }

    pos_df = df[df["label"] == 1]
    pos_degree: dict[int, int] = {}
    for r in pos_df.itertuples(index=False):
        pos_degree[int(r.src_id)] = pos_degree.get(int(r.src_id), 0) + 1
        pos_degree[int(r.dst_id)] = pos_degree.get(int(r.dst_id), 0) + 1

    # Exclude high-outdegree hub roots (>30 outgoing positives) from unseen holdout
    # so train retains core foundational roots.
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

    # Partition clean (non-bidirectional, non-conflicting) positive edges into unseen vs seen
    unseen_pos: list[tuple[int, int]] = []
    seen_pos: list[tuple[int, int]] = []
    for r in pos_df.itertuples(index=False):
        a, b = int(r.src_id), int(r.dst_id)
        key = frozenset((a, b))
        if key in bidir_sets or key in conflict_unordered:
            continue
        if a in unseen_set or b in unseen_set:
            unseen_pos.append((a, b))
        else:
            seen_pos.append((a, b))

    rng.shuffle(unseen_pos)
    rng.shuffle(seen_pos)

    # 1. Unseen-concept test positives (use ALL by default for maximum statistical power)
    if cap_unseen_pos is not None:
        unseen_pos_selected = unseen_pos[: min(cap_unseen_pos, len(unseen_pos))]
    else:
        unseen_pos_selected = list(unseen_pos)

    # 2. Seen dev & test positives
    dev_pos_selected = seen_pos[:dev_pos_count]
    test_seen_pos_selected = seen_pos[dev_pos_count : dev_pos_count + test_seen_pos_count]

    used_unordered: set[frozenset[int]] = set()
    for group in (unseen_pos_selected, dev_pos_selected, test_seen_pos_selected):
        for a, b in group:
            used_unordered.add(frozenset((a, b)))

    # Partition true negative pairs (both directions label == 0) into wiki_linked vs random
    wiki_neg_seen: list[tuple[int, int]] = []
    wiki_neg_unseen: list[tuple[int, int]] = []
    rand_neg_seen: list[tuple[int, int]] = []
    rand_neg_unseen: list[tuple[int, int]] = []

    for (a, b), lbl in label_lookup.items():
        if lbl != 0 or label_lookup.get((b, a), 0) != 0:
            continue
        key = frozenset((a, b))
        if key in used_unordered or key in conflict_unordered:
            continue
        is_unseen = a in unseen_set or b in unseen_set
        is_wiki = key in wiki_linked
        if is_unseen:
            (wiki_neg_unseen if is_wiki else rand_neg_unseen).append((a, b))
        else:
            (wiki_neg_seen if is_wiki else rand_neg_seen).append((a, b))

    for pool in (wiki_neg_seen, wiki_neg_unseen, rand_neg_seen, rand_neg_unseen):
        rng.shuffle(pool)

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

    use_wiki_stratum = bool(wiki_linked)
    if use_wiki_stratum:
        unseen_wiki_neg = sample_unique_negatives(wiki_neg_unseen, len(unseen_pos_selected))
        dev_wiki_neg = sample_unique_negatives(wiki_neg_seen, len(dev_pos_selected))
        test_seen_wiki_neg = sample_unique_negatives(wiki_neg_seen, len(test_seen_pos_selected))

        unseen_rand_neg = sample_unique_negatives(rand_neg_unseen, len(unseen_pos_selected))
        dev_rand_neg = sample_unique_negatives(rand_neg_seen, len(dev_pos_selected))
        test_seen_rand_neg = sample_unique_negatives(rand_neg_seen, len(test_seen_pos_selected))
    else:
        unseen_wiki_neg, dev_wiki_neg, test_seen_wiki_neg = [], [], []
        unseen_rand_neg = sample_unique_negatives(rand_neg_unseen, 2 * len(unseen_pos_selected))
        dev_rand_neg = sample_unique_negatives(rand_neg_seen, 2 * len(dev_pos_selected))
        test_seen_rand_neg = sample_unique_negatives(rand_neg_seen, 2 * len(test_seen_pos_selected))

    counter = 1

    def assemble(
        positives: list[tuple[int, int]],
        wiki_negs: list[tuple[int, int]],
        rand_negs: list[tuple[int, int]],
    ) -> list[dict[str, Any]]:
        nonlocal counter
        out: list[dict[str, Any]] = []
        for a, b in positives:
            out.append(make_row(counter, a, b, 1, "pos"))
            counter += 1
            out.append(make_row(counter, b, a, 0, "reversed"))
            counter += 1
        for a, b in wiki_negs:
            out.append(make_row(counter, a, b, 0, "wiki_linked"))
            counter += 1
        for a, b in rand_negs:
            out.append(make_row(counter, a, b, 0, "random"))
            counter += 1
        rng.shuffle(out)
        return out

    dev_rows = assemble(dev_pos_selected, dev_wiki_neg, dev_rand_neg)
    test_seen_rows = assemble(test_seen_pos_selected, test_seen_wiki_neg, test_seen_rand_neg)
    test_unseen_rows = assemble(unseen_pos_selected, unseen_wiki_neg, unseen_rand_neg)

    # Train gets all remaining clean deduplicated pairs strictly among SEEN concepts
    # with zero unordered-pair overlap with dev/test.
    train_rows: list[dict[str, Any]] = []
    for r in df.itertuples(index=False):
        a, b, lbl = int(r.src_id), int(r.dst_id), int(r.label)
        if a in unseen_set or b in unseen_set:
            continue
        key = frozenset((a, b))
        if key in used_unordered:
            continue
        if lbl == 1:
            kind = "pos"
        elif label_lookup.get((b, a), 0) == 1:
            kind = "reversed"
        elif key in wiki_linked:
            kind = "wiki_linked"
        else:
            kind = "random"
        train_rows.append(make_row(counter, a, b, lbl, kind))
        counter += 1

    # Compute natural negative-stratum proportions in the full clean dataset for Bayes adjustment
    neg_counts = {"reversed": 0, "wiki_linked": 0, "random": 0}
    for (a, b), lbl in label_lookup.items():
        if lbl != 0:
            continue
        if label_lookup.get((b, a), 0) == 1:
            neg_counts["reversed"] += 1
        elif frozenset((a, b)) in wiki_linked:
            neg_counts["wiki_linked"] += 1
        else:
            neg_counts["random"] += 1
    total_negs = sum(neg_counts.values())
    natural_neg_weights = {
        k: (v / total_negs if total_negs > 0 else 0.0) for k, v in neg_counts.items()
    }

    # Top-10 hub source concepts by outgoing positive count in train
    train_pos_out: dict[int, int] = {}
    for r in train_rows:
        if r["label"] == 1:
            s = int(r["src_id"])
            train_pos_out[s] = train_pos_out.get(s, 0) + 1
    top10_hub_ids = sorted(
        train_pos_out.keys(), key=lambda cid: (-train_pos_out[cid], cid)
    )[:10]

    splits = {
        "train": train_rows,
        "dev": dev_rows,
        "test_seen": test_seen_rows,
        "test_unseen_concepts": test_unseen_rows,
    }
    bidir_list = sorted(sorted(list(s)) for s in bidir_sets)
    diagnostics = {
        "clean_deduplicated_pairs": len(df),
        "duplicate_rows_removed": duplicates_removed,
        "conflicting_ordered_pairs": conflict_pairs,
        "natural_prevalence": float((df["label"] == 1).mean()),
        "natural_negative_counts": neg_counts,
        "natural_negative_weights": natural_neg_weights,
        "top10_train_hub_ids": top10_hub_ids,
        "top10_train_hub_names": [topics[cid]["topic_name"] for cid in top10_hub_ids],
    }
    return splits, unseen_concepts, bidir_list, diagnostics


def build_neuro_probe_split(topics: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    """Build the 24-pair qualitative cross-domain Neuroscience & Neuro->AI Bridge demo probe."""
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
        positives.append((1007, ann_id))  # Hebbian theory -> Artificial neural network
    else:
        positives.append((1003, 1004))

    siblings_and_unrelated: list[tuple[int, int]] = [
        (1010, 1006),  # Working memory <-> Long-term potentiation
        (1003, 1008),  # Action potential <-> Hippocampus
        (1011, 1007),  # Episodic memory <-> Hebbian theory
        (1001, 1010),  # Cell (biology) <-> Working memory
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
                "kind": "sibling_or_distant",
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
