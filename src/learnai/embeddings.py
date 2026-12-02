"""Frozen local embedding cache for concepts and Wikipedia chunks.

Supports swapping between BAAI/bge-small-en-v1.5 (384-dim, fast CPU) and
BAAI/bge-large-en-v1.5 (1024-dim, generated on Colab T4 or locally) via config.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _model_slug(model_name: str) -> str:
    return model_name.replace("/", "_").replace("-", "_").lower()


def cache_path_for_model(processed_dir: Path, model_name: str) -> Path:
    """Return the .npz cache path for a given embedding model."""
    return processed_dir / f"embeddings_{_model_slug(model_name)}.npz"


def encode_texts(texts: list[str], model_name: str, batch_size: int = 64) -> np.ndarray:
    """Encode texts into L2-normalized float32 embeddings using SentenceTransformers."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return np.asarray(vecs, dtype=np.float32)


def load_or_build_embeddings(
    concepts: dict[int, str],
    chunks: list[dict[str, Any]],
    processed_dir: Path,
    model_name: str = "BAAI/bge-small-en-v1.5",
) -> dict[str, Any]:
    """Load cached embeddings from disk or compute and cache them once."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_path_for_model(processed_dir, model_name)

    if cache_file.exists():
        data = np.load(cache_file, allow_pickle=False)
        concept_ids = data["concept_ids"].tolist()
        concept_vecs = data["concept_vecs"]
        chunk_ids = data["chunk_ids"].tolist()
        chunk_vecs = data["chunk_vecs"]
        return {
            "model_name": model_name,
            "concept_id_to_vec": {int(cid): concept_vecs[i] for i, cid in enumerate(concept_ids)},
            "chunk_ids": [str(c) for c in chunk_ids],
            "chunk_vecs": chunk_vecs,
        }

    sorted_cids = sorted(concepts.keys())
    concept_names = [concepts[cid] for cid in sorted_cids]
    chunk_ids = [c["chunk_id"] for c in chunks]
    chunk_texts = [c["text"] for c in chunks]

    print(f"[Embed] Encoding {len(concept_names)} concepts with {model_name}...")
    concept_vecs = encode_texts(concept_names, model_name=model_name)
    print(f"[Embed] Encoding {len(chunk_texts)} chunks with {model_name}...")
    chunk_vecs = encode_texts(chunk_texts, model_name=model_name)

    np.savez_compressed(
        cache_file,
        concept_ids=np.array(sorted_cids, dtype=np.int32),
        concept_vecs=concept_vecs,
        chunk_ids=np.array(chunk_ids),
        chunk_vecs=chunk_vecs,
    )
    meta = {
        "model_name": model_name,
        "dim": int(concept_vecs.shape[1]),
        "num_concepts": len(sorted_cids),
        "num_chunks": len(chunk_ids),
    }
    (cache_file.with_suffix(".json")).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[OK] Cached embeddings -> {cache_file.name} (dim={meta['dim']})")

    return {
        "model_name": model_name,
        "concept_id_to_vec": {int(cid): concept_vecs[i] for i, cid in enumerate(sorted_cids)},
        "chunk_ids": chunk_ids,
        "chunk_vecs": chunk_vecs,
    }
