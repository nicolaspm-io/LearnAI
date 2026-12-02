"""Standalone Google Colab script to embed concepts + chunks with BAAI/bge-large-en-v1.5.

Run on a Colab T4 GPU (~20 seconds):
1. Upload `data/splits/manifest.json` (or `208topics.csv`) + `data/processed/chunks.jsonl`
2. Run this script -> downloads `embeddings_baai_bge_large_en_v1.5.npz`
3. Place the .npz file into `LearnAI/data/processed/` on your Mac!
"""

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-large-en-v1.5"
CHUNKS_PATH = Path("chunks.jsonl")
TOPICS_JSON_PATH = Path("concepts.json")  # {str(topic_id): topic_name}
OUT_NPZ = Path("embeddings_baai_bge_large_en_v1.5.npz")


def main() -> None:
    """Encode concepts and chunks on GPU and save compressed .npz."""
    concepts: dict[int, str] = {
        int(k): v for k, v in json.loads(TOPICS_JSON_PATH.read_text()).items()
    }
    chunks = [json.loads(line) for line in CHUNKS_PATH.read_text().splitlines() if line]

    sorted_cids = sorted(concepts.keys())
    concept_names = [concepts[cid] for cid in sorted_cids]
    chunk_ids = [c["chunk_id"] for c in chunks]
    chunk_texts = [c["text"] for c in chunks]

    model = SentenceTransformer(MODEL_NAME, device="cuda")
    concept_vecs = model.encode(
        concept_names, batch_size=128, normalize_embeddings=True, show_progress_bar=True
    ).astype(np.float32)
    chunk_vecs = model.encode(
        chunk_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=True
    ).astype(np.float32)

    np.savez_compressed(
        OUT_NPZ,
        concept_ids=np.array(sorted_cids, dtype=np.int32),
        concept_vecs=concept_vecs,
        chunk_ids=np.array(chunk_ids),
        chunk_vecs=chunk_vecs,
    )
    print(f"Saved {OUT_NPZ} | dim={concept_vecs.shape[1]} | chunks={len(chunk_ids)}")


if __name__ == "__main__":
    main()
