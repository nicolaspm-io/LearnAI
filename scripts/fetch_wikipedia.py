"""Download Wikipedia article text and internal links for LectureBank concepts.

Uses the MediaWiki API (CC BY-SA) and saves one JSON per concept into
data/raw/wiki/ (gitignored). Resumable: skips concepts already cached on disk.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from urllib.parse import unquote, urlparse

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_LB_DIR = PROJECT_ROOT / "data" / "raw" / "lecturebank"
RAW_WIKI_DIR = PROJECT_ROOT / "data" / "raw" / "wiki"

WIKI_API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "LearnAI-MA439-LSE/1.0 (https://github.com/nicolaspm-io/LearnAI; academic-research)"}


def get_with_retry(params: dict[str, object], timeout: int = 30, max_retries: int = 5) -> dict:
    """GET from MediaWiki API with polite exponential backoff on HTTP 429/5xx."""
    delay = 1.0
    for attempt in range(max_retries):
        resp = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=timeout)
        if resp.status_code == 429 or resp.status_code >= 500:
            retry_after = float(resp.headers.get("Retry-After", delay))
            wait_s = max(retry_after, delay)
            if attempt == max_retries - 1:
                resp.raise_for_status()
            time.sleep(wait_s)
            delay *= 2
            continue
        resp.raise_for_status()
        return resp.json()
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
    params = {
        "action": "query",
        "format": "json",
        "list": "search",
        "srsearch": query,
        "srlimit": 1,
    }
    data = get_with_retry(params, timeout=timeout)
    hits = data.get("query", {}).get("search", [])
    if hits:
        return hits[0]["title"].replace(" ", "_")
    return None


def fetch_wiki_page(title: str, timeout: int = 30) -> dict:
    """Fetch plain-text extract and all main-namespace internal links for a title."""
    # 1. Fetch plain-text extract
    params_text = {
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "extracts",
        "explaintext": 1,
        "redirects": 1,
    }
    data = get_with_retry(params_text, timeout=timeout)
    pages = data.get("query", {}).get("pages", {})
    page = next(iter(pages.values()), {})
    resolved_title = page.get("title", title)
    text = page.get("extract", "")
    missing = "missing" in page

    # 2. Fetch internal Wikipedia links (paginated)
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
        # Strip trailing ',NULL' if duplicated (e.g. line 205)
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
    print(f"Loaded {len(df)} topics ({null_urls} have NULL URL -> will use Wikipedia search)")

    ok_count = 0
    missing_list: list[str] = []

    for idx, row in df.iterrows():
        topic_id = str(row["topic_id"]).strip()
        topic_name = str(row["topic_name"]).strip()
        wiki_url = str(row["wiki_url"]).strip()
        out_path = RAW_WIKI_DIR / f"{topic_id}.json"

        if out_path.exists():
            ok_count += 1
            continue

        if wiki_url.upper() == "NULL" or not wiki_url:
            title = search_wikipedia_title(topic_name) or topic_name.replace(" ", "_")
            source_mode = "search_fallback"
        else:
            title = extract_title_from_url(wiki_url)
            source_mode = "lecturebank_url"

        try:
            page_data = fetch_wiki_page(title)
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

        if (idx + 1) % 25 == 0:
            print(f"Progress: {idx + 1}/{len(df)} topics processed...")
        time.sleep(0.35)

    summary = {
        "total_topics": len(df),
        "downloaded_ok": ok_count,
        "missing_or_empty": missing_list,
    }
    (RAW_WIKI_DIR / "manifest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\n[DONE] Wikipedia fetch complete: {ok_count}/{len(df)} OK, {len(missing_list)} missing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
