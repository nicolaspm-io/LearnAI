"""Unit tests for data hygiene, chunking, boilerplate stripping, and structural baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from learnai.baselines import (
    fit_and_tune_b1_bilinear,
    fit_and_tune_degree_prior,
    fit_and_tune_onehot_id,
)
from learnai.data import (
    chunk_text,
    clean_pairs_df,
    load_topics,
    strip_wiki_boilerplate,
)


def test_load_topics_handles_commas_and_double_null(tmp_path: Path) -> None:
    """Parser must handle unquoted commas in topic names and trailing ',NULL,NULL'."""
    csv_path = tmp_path / "topics.csv"
    csv_path.write_text(
        "205,Information Theory: coding, compression, mutual information,NULL,NULL\n"
        "203,Probability,NULL\n"
        "2,Text Mining,https://en.wikipedia.org/wiki/Text_mining\n",
        encoding="utf-8",
    )
    topics = load_topics(csv_path)
    expected_205 = "Information Theory: coding, compression, mutual information"
    assert topics[205]["topic_name"] == expected_205
    assert topics[205]["wiki_url"] == "NULL"
    assert topics[203]["topic_name"] == "Probability"
    assert topics[2]["wiki_url"] == "https://en.wikipedia.org/wiki/Text_mining"


def test_clean_pairs_df_deduplicates_and_drops_conflicts() -> None:
    """Orphans, self-pairs, exact duplicates, and conflicting pairs must be cleaned."""
    df = pd.DataFrame(
        [
            {"src_id": 1, "dst_id": 2, "label": 1},
            {"src_id": 1, "dst_id": 2, "label": 1},  # exact dup
            {"src_id": 1, "dst_id": 3, "label": 0},  # conflict
            {"src_id": 1, "dst_id": 3, "label": 1},  # conflict
            {"src_id": 1, "dst_id": 1, "label": 0},  # self-pair
            {"src_id": 1, "dst_id": 99, "label": 0},  # orphan
            {"src_id": 2, "dst_id": 3, "label": 0},  # clean
        ]
    )
    clean, conflicts, dups_removed = clean_pairs_df(df, valid_ids={1, 2, 3})
    assert conflicts == [[1, 3]]
    assert dups_removed == 1
    assert sorted(zip(clean["src_id"], clean["dst_id"], clean["label"])) == [
        (1, 2, 1),
        (2, 3, 0),
    ]


def test_strip_wiki_boilerplate_and_chunk_text() -> None:
    """Trailing Wikipedia footer sections are stripped and overlap chunking works."""
    raw = (
        "Main intro text.\n\n== Theory ==\nCore math.\n\n"
        "== See also ==\nNoise link.\n== References ==\nRef 1."
    )
    cleaned = strip_wiki_boilerplate(raw)
    assert "Core math." in cleaned
    assert "See also" not in cleaned
    assert "References" not in cleaned

    words = " ".join(f"w{i}" for i in range(50))
    chunks = chunk_text(words, chunk_words=20, overlap_words=5)
    assert len(chunks) == 3
    assert chunks[0].split()[:2] == ["w0", "w1"]
    assert chunks[1].split()[:2] == ["w15", "w16"]
    assert chunk_text("") == []


def test_degree_prior_and_onehot_id_baselines() -> None:
    """Structural identity baselines should separate hub sources from non-hub sources."""
    train_rows = [
        {"src_id": 1, "dst_id": 2, "label": 1},
        {"src_id": 1, "dst_id": 3, "label": 1},
        {"src_id": 1, "dst_id": 4, "label": 1},
        {"src_id": 2, "dst_id": 1, "label": 0},
        {"src_id": 3, "dst_id": 1, "label": 0},
        {"src_id": 4, "dst_id": 1, "label": 0},
        {"src_id": 2, "dst_id": 3, "label": 0},
        {"src_id": 3, "dst_id": 4, "label": 0},
    ]
    dev_rows = [
        {"src_id": 1, "dst_id": 5, "label": 1},
        {"src_id": 5, "dst_id": 1, "label": 0},
        {"src_id": 2, "dst_id": 4, "label": 0},
    ]
    deg_model, _, deg_m = fit_and_tune_degree_prior(train_rows, dev_rows)
    assert deg_m["f1"] == pytest.approx(1.0)
    assert deg_model.score_rows([dev_rows[0]])[0] > deg_model.score_rows([dev_rows[1]])[0]

    _, _, _, _, oh_m = fit_and_tune_onehot_id(train_rows, dev_rows)
    assert oh_m["f1"] == pytest.approx(1.0)


def test_b1_bilinear_baseline() -> None:
    """Low-rank bilinear head learns asymmetric direction (skipped if torch not in CI)."""
    pytest.importorskip("torch")
    train_rows = [
        {"src_id": 1, "dst_id": 2, "label": 1},
        {"src_id": 1, "dst_id": 3, "label": 1},
        {"src_id": 1, "dst_id": 4, "label": 1},
        {"src_id": 2, "dst_id": 1, "label": 0},
        {"src_id": 3, "dst_id": 1, "label": 0},
        {"src_id": 4, "dst_id": 1, "label": 0},
        {"src_id": 2, "dst_id": 3, "label": 0},
        {"src_id": 3, "dst_id": 4, "label": 0},
    ]
    dev_rows = [
        {"src_id": 1, "dst_id": 5, "label": 1},
        {"src_id": 5, "dst_id": 1, "label": 0},
        {"src_id": 2, "dst_id": 4, "label": 0},
    ]
    vecs = {
        1: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        2: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        3: np.array([0.0, 0.8, 0.6, 0.0], dtype=np.float32),
        4: np.array([0.0, 0.6, 0.8, 0.0], dtype=np.float32),
        5: np.array([0.0, 0.7, 0.7, 0.1], dtype=np.float32),
    }
    bi_model, _, _, bi_m = fit_and_tune_b1_bilinear(
        train_rows, dev_rows, vecs, rank=4, weight_decay_grid=(1e-3,), epochs=40
    )
    assert bi_m["f1"] == pytest.approx(1.0)
    p_ab = bi_model.predict_proba([dev_rows[0]], vecs)[0]
    p_ba = bi_model.predict_proba([dev_rows[1]], vecs)[0]
    assert p_ab > p_ba
