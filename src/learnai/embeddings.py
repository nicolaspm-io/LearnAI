"""Frozen local embedding cache for concepts, concept definitions, and Wikipedia chunks.

Supports BAAI/bge-large-en-v1.5 (1024-dim, Colab T4 or local) with SHA-256 input
hash verification and BGE asymmetric query instruction prefixing.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from learnai.config import BGE_QUERY_PREFIX


def _model_slug(model_name: str) -> str:
    return model_name.replace("/", "_").replace("-", "_").lower()


def cache_path_for_model(processed_dir: Path, model_name: str) -> Path:
    """Return the .npz cache path for a given embedding model."""
    return processed_dir / f"embeddings_{_model_slug(model_name)}.npz"


def compute_corpus_hash(
    model_name: str,
    concepts: dict[int, str],
    chunks: list[dict[str, Any]],
    concept_defs: dict[int, str] | None = None,
) -> str:
    """Compute a deterministic SHA-256 hash over model_name, concepts, optional defs, and chunks."""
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


def select_torch_device() -> str:
    """Select the fastest available PyTorch device (cuda -> mps -> cpu)."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def is_bge_model(model_name: str) -> bool:
    """Return True if model_name uses BGE's asymmetric query instruction prefix."""
    return "bge-" in model_name.lower()


def encode_texts(
    texts: list[str],
    model_name: str,
    batch_size: int = 64,
    device: str | None = None,
) -> np.ndarray:
    """Encode texts into L2-normalized float32 embeddings using SentenceTransformers."""
    from sentence_transformers import SentenceTransformer

    dev = device or select_torch_device()
    model = SentenceTransformer(model_name, device=dev)
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    return np.asarray(vecs, dtype=np.float32)


def encode_queries(
    queries: list[str],
    model_name: str,
    batch_size: int = 64,
    device: str | None = None,
) -> np.ndarray:
    """Encode retrieval queries, prepending BGE's instruction prefix when applicable."""
    prefix = BGE_QUERY_PREFIX if is_bge_model(model_name) else ""
    prefixed = [f"{prefix}{q}" for q in queries]
    return encode_texts(prefixed, model_name=model_name, batch_size=batch_size, device=device)


def load_or_build_embeddings(
    concepts: dict[int, str],
    chunks: list[dict[str, Any]],
    processed_dir: Path,
    model_name: str = "BAAI/bge-large-en-v1.5",
    concept_defs: dict[int, str] | None = None,
    strict_hash: bool = True,
) -> dict[str, Any]:
    """Load cached embeddings (verifying input SHA-256) or compute and cache them."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_path_for_model(processed_dir, model_name)
    expected_hash = compute_corpus_hash(model_name, concepts, chunks, concept_defs=concept_defs)

    if cache_file.exists():
        data = np.load(cache_file, allow_pickle=False)
        cached_hash = (
            str(data["corpus_hash"].item()) if "corpus_hash" in data.files else ""
        )
        if cached_hash == expected_hash or not strict_hash:
            concept_ids = data["concept_ids"].tolist()
            concept_vecs = data["concept_vecs"]
            chunk_ids = data["chunk_ids"].tolist()
            chunk_vecs = data["chunk_vecs"]
            def_vecs = data["concept_def_vecs"] if "concept_def_vecs" in data.files else None
            cid_to_vec = {int(cid): concept_vecs[i] for i, cid in enumerate(concept_ids)}
            cid_to_def_vec = (
                {int(cid): def_vecs[i] for i, cid in enumerate(concept_ids)}
                if def_vecs is not None
                else cid_to_vec
            )
            return {
                "model_name": model_name,
                "corpus_hash": cached_hash or expected_hash,
                "concept_id_to_vec": cid_to_vec,
                "concept_id_to_def_vec": cid_to_def_vec,
                "chunk_ids": [str(c) for c in chunk_ids],
                "chunk_vecs": chunk_vecs,
            }
        print(
            f"[Embed] Stale cache detected for {cache_file.name} "
            f"(cached={cached_hash[:10]} != expected={expected_hash[:10]}). Recomputing..."
        )

    sorted_cids = sorted(concepts.keys())
    concept_names = [concepts[cid] for cid in sorted_cids]
    def_texts = [
        (concept_defs[cid] if concept_defs and cid in concept_defs else concepts[cid])
        for cid in sorted_cids
    ]
    chunk_ids = [c["chunk_id"] for c in chunks]
    chunk_texts = [c["text"] for c in chunks]

    dev = select_torch_device()
    print(f"[Embed] Encoding {len(concept_names)} concepts on {dev} with {model_name}...")
    concept_vecs = encode_texts(concept_names, model_name=model_name, device=dev)
    print(f"[Embed] Encoding {len(def_texts)} concept definitions on {dev}...")
    concept_def_vecs = encode_texts(def_texts, model_name=model_name, device=dev)
    print(f"[Embed] Encoding {len(chunk_texts)} chunks on {dev} with {model_name}...")
    chunk_vecs = encode_texts(chunk_texts, model_name=model_name, device=dev)

    np.savez_compressed(
        cache_file,
        corpus_hash=np.array(expected_hash),
        concept_ids=np.array(sorted_cids, dtype=np.int32),
        concept_vecs=concept_vecs,
        concept_def_vecs=concept_def_vecs,
        chunk_ids=np.array(chunk_ids),
        chunk_vecs=chunk_vecs,
    )
    meta = {
        "model_name": model_name,
        "corpus_hash": expected_hash,
        "dim": int(concept_vecs.shape[1]),
        "num_concepts": len(sorted_cids),
        "num_chunks": len(chunk_ids),
        "has_concept_defs": concept_defs is not None,
    }
    cache_file.with_suffix(".json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[OK] Cached embeddings -> {cache_file.name} "
        f"(dim={meta['dim']}, hash={expected_hash[:12]})"
    )

    cid_to_vec = {int(cid): concept_vecs[i] for i, cid in enumerate(sorted_cids)}
    cid_to_def_vec = {int(cid): concept_def_vecs[i] for i, cid in enumerate(sorted_cids)}
    return {
        "model_name": model_name,
        "corpus_hash": expected_hash,
        "concept_id_to_vec": cid_to_vec,
        "concept_id_to_def_vec": cid_to_def_vec,
        "chunk_ids": chunk_ids,
        "chunk_vecs": chunk_vecs,
    }
