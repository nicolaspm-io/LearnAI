"""Fetch 11 Neuroscience & Learning Wikipedia articles for the cross-domain unseen probe.

Stored in data/raw/wiki_neuro/ (gitignored). Uses the exact same MediaWiki API
helper as scripts/fetch_wikipedia.py.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from fetch_wikipedia import fetch_wiki_page

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_NEURO_DIR = PROJECT_ROOT / "data" / "raw" / "wiki_neuro"

# 11 Neuroscience concepts spanning biological roots -> learning & memory -> AI bridges
NEURO_TOPICS: list[tuple[int, str, str]] = [
    (1001, "Cell (biology)", "Cell_(biology)"),
    (1002, "Neuron", "Neuron"),
    (1003, "Action potential", "Action_potential"),
    (1004, "Synapse", "Synapse"),
    (1005, "Synaptic plasticity", "Synaptic_plasticity"),
    (1006, "Long-term potentiation", "Long-term_potentiation"),
    (1007, "Hebbian theory", "Hebbian_theory"),
    (1008, "Hippocampus", "Hippocampus"),
    (1009, "Memory consolidation", "Memory_consolidation"),
    (1010, "Working memory", "Working_memory"),
    (1011, "Episodic memory", "Episodic_memory"),
]


def main() -> int:
    """Download Wikipedia text and internal links for the 11 neuroscience probe topics."""
    RAW_NEURO_DIR.mkdir(parents=True, exist_ok=True)
    ok = 0
    for tid, name, wiki_title in NEURO_TOPICS:
        out_path = RAW_NEURO_DIR / f"{tid}.json"
        if out_path.exists():
            ok += 1
            continue
        page_data = fetch_wiki_page(wiki_title)
        record = {
            "topic_id": str(tid),
            "topic_name": name,
            "wiki_url": f"https://en.wikipedia.org/wiki/{wiki_title}",
            "source_mode": "neuro_probe",
            "requested_title": wiki_title,
            **page_data,
        }
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        words = len(page_data.get("text", "").split())
        print(f"[OK] [{tid}] {name:<25} -> {page_data['resolved_title']} ({words:,} words)")
        ok += 1
        time.sleep(0.35)
    print(f"\n[DONE] Neuroscience probe fetch complete: {ok}/{len(NEURO_TOPICS)} OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
