"""Export 1-sentence Wikipedia lead definitions (concept_defs.json) for Upgrade C."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from learnai.config import PROCESSED_DATA_DIR, RAW_DATA_DIR  # noqa: E402
from learnai.data import load_topics  # noqa: E402
from learnai.kg import load_wiki_docs  # noqa: E402


def extract_first_sentence(text: str, max_chars: int = 240) -> str:
    """Extract a clean 1-sentence lead summary from a Wikipedia plain-text extract."""
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return ""
    # Split at sentence boundary followed by whitespace and capital letter
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", clean, maxsplit=1)
    first = parts[0].strip()
    if len(first) > max_chars:
        first = first[:max_chars].rsplit(" ", 1)[0].rstrip(",;:") + "..."
    return first


def main() -> int:
    """Build data/processed/concepts.json and data/processed/concept_defs.json."""
    topics = load_topics(RAW_DATA_DIR / "lecturebank" / "208topics.csv")
    concepts = {tid: d["topic_name"] for tid, d in topics.items()}
    wiki_docs = load_wiki_docs([RAW_DATA_DIR / "wiki", RAW_DATA_DIR / "wiki_neuro"])
    for tid, doc in wiki_docs.items():
        if tid not in concepts:
            concepts[tid] = str(doc["topic_name"])

    concept_defs: dict[str, str] = {}
    for tid in sorted(concepts.keys()):
        name = concepts[tid]
        lead = extract_first_sentence(str(wiki_docs.get(tid, {}).get("text", "")))
        concept_defs[str(tid)] = f"{name}: {lead}" if lead else name

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (PROCESSED_DATA_DIR / "concepts.json").write_text(
        json.dumps({str(k): v for k, v in sorted(concepts.items())}, indent=2) + "\n",
        encoding="utf-8",
    )
    (PROCESSED_DATA_DIR / "concept_defs.json").write_text(
        json.dumps(concept_defs, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] Wrote {len(concepts)} concepts and concept_defs.json to data/processed/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
