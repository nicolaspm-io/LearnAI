"""Standalone Colab/local script to embed concepts, lead definitions & chunks with bge-large.

Usage on Google Colab T4 (~25 seconds):
1. Upload `data/processed/concepts.json`, `data/processed/concept_defs.json`,
   and `data/processed/chunks.jsonl`
2. Run this script -> writes `embeddings_baai_bge_large_en_v1.5.npz` (with SHA-256 corpus_hash)
3. Place the .npz file into `LearnAI/data/processed/`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-large-en-v1.5"
CHUNKS_PATH = Path("chunks.jsonl")
TOPICS_JSON_PATH = Path("concepts.json")
DEFS_JSON_PATH = Path("concept_defs.json")
OUT_NPZ = Path("embeddings_baai_bge_large_en_v1.5.npz")


def _select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _compute_hash(
    model_name: str,
    concepts: dict[int, str],
    chunks: list[dict],
    concept_defs: dict[int, str] | None,
) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    h.update(b"\n---CONCEPTS---\n")
    for cid in sorted(concepts.keys()):
        h.update(f"{cid}\t{concepts[cid]}\n".encode("utf-8"))
    if concept_defs is not None:
        h.update(b"\n---CONCEPT_DEFS---\n")
        for cid in sorted(concept_defs.keys()):
            h.update(f"{cid}\t{concept_defs[cid]}\n".encode("utf-8"))
    h.update(b"\n---CHUNKS---\n")
    for c in chunks:
        h.update(f"{c['chunk_id']}\t{c['text']}\n".encode("utf-8"))
    return h.hexdigest()


def main() -> None:
    """Encode concept names, lead definitions, and chunks; save compressed .npz."""
    concepts: dict[int, str] = {
        int(k): v for k, v in json.loads(TOPICS_JSON_PATH.read_text(encoding="utf-8")).items()
    }
    concept_defs: dict[int, str] | None = None
    if DEFS_JSON_PATH.exists():
        concept_defs = {
            int(k): v for k, v in json.loads(DEFS_JSON_PATH.read_text(encoding="utf-8")).items()
        }
    chunks = [
        json.loads(line)
        for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
        if line
    ]

    sorted_cids = sorted(concepts.keys())
    concept_names = [concepts[cid] for cid in sorted_cids]
    def_texts = [
        (concept_defs[cid] if concept_defs and cid in concept_defs else concepts[cid])
        for cid in sorted_cids
    ]
    chunk_ids = [c["chunk_id"] for c in chunks]
    chunk_texts = [c["text"] for c in chunks]
    corpus_hash = _compute_hash(MODEL_NAME, concepts, chunks, concept_defs)

    device = _select_device()
    batch_size = 128 if device == "cuda" else 32
    model = SentenceTransformer(MODEL_NAME, device=device)

    concept_vecs = model.encode(
        concept_names, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True
    ).astype(np.float32)
    concept_def_vecs = model.encode(
        def_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True
    ).astype(np.float32)
    chunk_vecs = model.encode(
        chunk_texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True
    ).astype(np.float32)

    np.savez_compressed(
        OUT_NPZ,
        corpus_hash=np.array(corpus_hash),
        concept_ids=np.array(sorted_cids, dtype=np.int32),
        concept_vecs=concept_vecs,
        concept_def_vecs=concept_def_vecs,
        chunk_ids=np.array(chunk_ids),
        chunk_vecs=chunk_vecs,
    )
    print(
        f"Saved {OUT_NPZ} | device={device} | dim={concept_vecs.shape[1]} | "
        f"chunks={len(chunk_ids)} | hash={corpus_hash[:12]}"
    )


if __name__ == "__main__":
    main()
