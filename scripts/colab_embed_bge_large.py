"""Standalone Colab/local script to embed concepts + chunks with BAAI/bge-large-en-v1.5.

Usage on Google Colab T4 (~20 seconds) or local GPU/MPS/CPU:
1. Upload `data/processed/concepts.json` + `data/processed/chunks.jsonl`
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
TOPICS_JSON_PATH = Path("concepts.json")  # {str(topic_id): topic_name}
OUT_NPZ = Path("embeddings_baai_bge_large_en_v1.5.npz")


def _select_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _compute_hash(model_name: str, concepts: dict[int, str], chunks: list[dict]) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    h.update(b"\n---CONCEPTS---\n")
    for cid in sorted(concepts.keys()):
        h.update(f"{cid}\t{concepts[cid]}\n".encode("utf-8"))
    h.update(b"\n---CHUNKS---\n")
    for c in chunks:
        h.update(f"{c['chunk_id']}\t{c['text']}\n".encode("utf-8"))
    return h.hexdigest()


def main() -> None:
    """Encode concepts and chunks and save compressed .npz with input SHA-256 hash."""
    concepts: dict[int, str] = {
        int(k): v for k, v in json.loads(TOPICS_JSON_PATH.read_text(encoding="utf-8")).items()
    }
    chunks = [
        json.loads(line)
        for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
        if line
    ]

    sorted_cids = sorted(concepts.keys())
    concept_names = [concepts[cid] for cid in sorted_cids]
    chunk_ids = [c["chunk_id"] for c in chunks]
    chunk_texts = [c["text"] for c in chunks]
    corpus_hash = _compute_hash(MODEL_NAME, concepts, chunks)

    device = _select_device()
    batch_size = 128 if device == "cuda" else 32
    model = SentenceTransformer(MODEL_NAME, device=device)
    concept_vecs = model.encode(
        concept_names,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)
    chunk_vecs = model.encode(
        chunk_texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    np.savez_compressed(
        OUT_NPZ,
        corpus_hash=np.array(corpus_hash),
        concept_ids=np.array(sorted_cids, dtype=np.int32),
        concept_vecs=concept_vecs,
        chunk_ids=np.array(chunk_ids),
        chunk_vecs=chunk_vecs,
    )
    print(
        f"Saved {OUT_NPZ} | device={device} | dim={concept_vecs.shape[1]} | "
        f"chunks={len(chunk_ids)} | hash={corpus_hash[:12]}"
    )


if __name__ == "__main__":
    main()
