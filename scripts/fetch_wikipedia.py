"""Download Wikipedia article text, revision IDs, and internal links for LectureBank concepts.

Uses the MediaWiki API (CC BY-SA) and saves one JSON per concept into
data/raw/wiki/ (gitignored). Resumable: skips concepts already cached on disk
unless the cached page was missing or a manual override changed its target title.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import unquote, urlparse

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_LB_DIR = PROJECT_ROOT / "data" / "raw" / "lecturebank"
RAW_WIKI_DIR = PROJECT_ROOT / "data" / "raw" / "wiki"

WIKI_API = "https://en.wikipedia.org/w/api.php"
HEADERS = {
    "User-Agent": (
        "LearnAI-MA439-LSE/1.0 "
        "(https://github.com/nicolaspm-io/LearnAI; academic-research)"
    )
}

# Explicit Wikipedia article overrides for LectureBank's 24 NULL-URL topics where
# blind srlimit=1 search lands on disambiguation stubs or wrong domains.
MANUAL_TITLE_OVERRIDES: dict[int, str] = {
    9: "Abstract_(summary)",
    12: "Attention_(machine_learning)",
    17: "Question_answering",
    22: "Capsule_neural_network",
    25: "Deep_reinforcement_learning",
    37: "Information_extraction",
    55: "Tree-adjoining_grammar",
    73: "Cross-lingual_information_retrieval",
    152: "Principle_of_compositionality",
    172: "Feature_scaling",
    186: "Language_model",
    193: "Pointer_network",
    194: "Vector_space_model",
    195: "Seq2seq",
    197: "Graph_neural_network",
    200: "Long_short-term_memory",
    202: "Linear_algebra",
    203: "Probability",
    204: "Statistical_hypothesis_testing",
    205: "Information_theory",
    206: "Data_structure",
    207: "Graph_theory",
    208: "Relational_database",
    209: "Lagrangian_relaxation",
}


def _parse_retry_after(header_val: str | None, fallback: float) -> float:
    """Parse Retry-After header as either seconds or an HTTP-date."""
    if not header_val:
        return fallback
    try:
        return max(0.0, float(header_val))
    except ValueError:
        try:
            dt = parsedate_to_datetime(header_val)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            delta = (dt - datetime.now(timezone.utc)).total_seconds()
            return max(fallback, delta)
        except (TypeError, ValueError):
            return fallback


def get_with_retry(
    params: dict[str, object],
    timeout: int = 30,
    max_retries: int = 5,
) -> dict:
    """GET from MediaWiki API with exponential backoff on network errors and HTTP 429/5xx."""
    delay = 1.0
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_exc = exc
            if attempt == max_retries - 1:
                raise
            time.sleep(delay)
            delay *= 2
            continue

        if resp.status_code == 429 or resp.status_code >= 500:
            wait_s = max(_parse_retry_after(resp.headers.get("Retry-After"), delay), delay)
            if attempt == max_retries - 1:
                resp.raise_for_status()
            time.sleep(wait_s)
            delay *= 2
            continue

        resp.raise_for_status()
        return resp.json()

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Unreachable retry loop")


def extract_title_from_url(url: str) -> str:
    """Extract the Wikipedia page title from a Wikipedia URL."""
    path = urlparse(str(url).strip()).path
    if "/wiki/" in path:
        title = path.split("/wiki/", 1)[1]
    else:
        title = path.rsplit("/", 1)[-1]
    return unquote(title).replace(" ", "_")


def search_wikipedia_title(query: str, timeout: int = 30) -> str | None:
    """Fallback: search Wikipedia for a topic name when Wiki_Page_URL is NULL."""
    params: dict[str, object] = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srsearch": query,
        "srlimit": 1,
    }
    data = get_with_retry(params, timeout=timeout)
    hits = data.get("query", {}).get("search", [])
    if hits:
        return str(hits[0]["title"]).replace(" ", "_")
    return None


def fetch_wiki_page(title: str, timeout: int = 30) -> dict:
    """Fetch plain-text extract, revision metadata, and main-namespace internal links."""
    params_text: dict[str, object] = {
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "extracts|revisions",
        "explaintext": 1,
        "rvprop": "ids|timestamp",
        "redirects": 1,
    }
    data = get_with_retry(params_text, timeout=timeout)
    pages = data.get("query", {}).get("pages", {})
    page = next(iter(pages.values()), {})
    resolved_title = page.get("title", title)
    text = page.get("extract", "")
    missing = "missing" in page
    revs = page.get("revisions", [])
    revid = int(revs[0]["revid"]) if revs and "revid" in revs[0] else None
    rev_timestamp = revs[0].get("timestamp") if revs else None

    links: list[str] = []
    plcontinue: str | None = None
    while not missing:
        params_links: dict[str, object] = {
            "action": "query",
            "format": "json",
            "titles": resolved_title,
            "prop": "links",
            "plnamespace": 0,
            "pllimit": "max",
            "redirects": 1,
        }
        if plcontinue:
            params_links["plcontinue"] = plcontinue
        d_links = get_with_retry(params_links, timeout=timeout)
        p_links = next(iter(d_links.get("query", {}).get("pages", {}).values()), {})
        for item in p_links.get("links", []):
            if "title" in item:
                links.append(item["title"])
        plcontinue = d_links.get("continue", {}).get("plcontinue")
        if not plcontinue:
            break

    return {
        "resolved_title": resolved_title,
        "revid": revid,
        "rev_timestamp": rev_timestamp,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "missing": missing,
        "text": text,
        "internal_links": links,
    }


def load_topics_csv(path: Path) -> pd.DataFrame:
    """Parse headerless 208topics.csv, handling unquoted commas in topic names."""
    rows = []
    for raw_line in path.read_text(encoding="utf-8").splitlines():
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
        rows.append({"topic_id": topic_id, "topic_name": topic_name, "wiki_url": wiki_url})
    return pd.DataFrame(rows)


def main() -> int:
    """Download Wikipedia articles for all topics in 208topics.csv."""
    topics_path = RAW_LB_DIR / "208topics.csv"
    if not topics_path.exists():
        print(f"[ERR] Missing {topics_path}. Run scripts/fetch_lecturebank.py first.")
        return 1

    RAW_WIKI_DIR.mkdir(parents=True, exist_ok=True)
    df = load_topics_csv(topics_path)
    null_urls = int((df["wiki_url"].str.upper() == "NULL").sum())
    print(
        f"Loaded {len(df)} topics ({null_urls} NULL URLs -> resolved via manual overrides/search)"
    )

    ok_count = 0
    missing_list: list[str] = []

    for idx, row in df.iterrows():
        tid_int = int(row["topic_id"])
        topic_id = str(tid_int)
        topic_name = str(row["topic_name"]).strip()
        wiki_url = str(row["wiki_url"]).strip()
        out_path = RAW_WIKI_DIR / f"{topic_id}.json"

        override_title = MANUAL_TITLE_OVERRIDES.get(tid_int)
        if out_path.exists():
            cached = json.loads(out_path.read_text(encoding="utf-8"))
            cached_missing = bool(cached.get("missing")) or not str(cached.get("text", "")).strip()
            override_changed = (
                override_title is not None and cached.get("requested_title") != override_title
            )
            if not cached_missing and not override_changed:
                ok_count += 1
                continue

        try:
            if override_title is not None:
                title = override_title
                source_mode = "manual_override"
            elif wiki_url.upper() == "NULL" or not wiki_url:
                title = search_wikipedia_title(topic_name) or topic_name.replace(" ", "_")
                source_mode = "search_fallback"
            else:
                title = extract_title_from_url(wiki_url)
                source_mode = "lecturebank_url"

            page_data = fetch_wiki_page(title)
            is_empty = page_data["missing"] or not page_data["text"].strip()
            if is_empty and source_mode == "manual_override":
                fallback_title = search_wikipedia_title(topic_name)
                if fallback_title and fallback_title != title:
                    page_data = fetch_wiki_page(fallback_title)
                    title = fallback_title
                    source_mode = "search_fallback"
        except requests.RequestException as exc:
            print(f"[WARN] Failed {topic_id} ({topic_name}): {exc}")
            missing_list.append(topic_name)
            continue

        record = {
            "topic_id": topic_id,
            "topic_name": topic_name,
            "wiki_url": wiki_url,
            "source_mode": source_mode,
            "requested_title": title,
            **page_data,
        }
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

        if page_data["missing"] or not page_data["text"].strip():
            print(f"[WARN] Missing/empty text for {topic_id}: {topic_name} ({title})")
            missing_list.append(topic_name)
        else:
            ok_count += 1
            print(
                f"[REFRESHED] [{topic_id}] {topic_name} -> {page_data['resolved_title']} "
                f"({len(page_data['text'].split())} words, revid={page_data['revid']})"
            )

        if (idx + 1) % 25 == 0:
            print(f"Progress: {idx + 1}/{len(df)} topics processed...")
        time.sleep(0.25)

    summary = {
        "total_topics": len(df),
        "downloaded_ok": ok_count,
        "missing_or_empty": missing_list,
    }
    (RAW_WIKI_DIR / "manifest.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"\n[DONE] Wikipedia fetch complete: {ok_count}/{len(df)} OK, {len(missing_list)} missing."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
