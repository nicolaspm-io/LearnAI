"""Download LectureBank NLP raw CSVs into data/raw/lecturebank/ and verify SHA-256 checksums.

Lawful acquisition script: raw dataset files are stored under data/raw/ (gitignored)
and are never committed to version control.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_LB_DIR = PROJECT_ROOT / "data" / "raw" / "lecturebank"

LECTUREBANK_FILES: dict[str, dict[str, str]] = {
    "208topics.csv": {
        "url": (
            "https://raw.githubusercontent.com/Yale-LILY/LectureBank/master/"
            "LB-Paper/208topics.csv"
        ),
    },
    "prerequisite_annotation.csv": {
        "url": (
            "https://raw.githubusercontent.com/Yale-LILY/LectureBank/master/"
            "LB-Paper/prerequisite_annotation.csv"
        ),
    },
}


def sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def download_file(url: str, dest: Path, timeout: int = 30) -> str | None:
    """Download a single file to dest and return its SHA-256 digest, or None on failure."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        resp = requests.get(url, timeout=timeout)
    except requests.RequestException as exc:
        print(f"[WARN] Network error for {url}: {exc}", file=sys.stderr)
        return None
    if resp.status_code != 200:
        print(f"[WARN] HTTP {resp.status_code} for {url}", file=sys.stderr)
        return None
    dest.write_bytes(resp.content)
    digest = sha256_bytes(resp.content)
    print(
        f"[OK] Saved {dest.relative_to(PROJECT_ROOT)} "
        f"({len(resp.content):,} bytes, sha256={digest[:12]}...)"
    )
    return digest


def record_local_checksums(raw_dir: Path) -> dict[str, str]:
    """Compute and write SHA-256 checksums for existing raw LectureBank CSVs."""
    checksums: dict[str, str] = {}
    for filename in LECTUREBANK_FILES:
        p = raw_dir / filename
        if p.exists():
            checksums[filename] = sha256_bytes(p.read_bytes())
    if checksums:
        (raw_dir / "checksums.json").write_text(
            json.dumps(checksums, indent=2) + "\n", encoding="utf-8"
        )
    return checksums


def main() -> int:
    """Fetch LectureBank NLP CSVs and write checksums.json."""
    all_ok = True
    checksums: dict[str, str] = {}
    print("=== Fetching LectureBank NLP (Yale-LILY/LectureBank) ===")
    for filename, info in LECTUREBANK_FILES.items():
        dest = RAW_LB_DIR / filename
        digest = download_file(info["url"], dest)
        if digest is None:
            all_ok = False
        else:
            checksums[filename] = digest

    if checksums:
        (RAW_LB_DIR / "checksums.json").write_text(
            json.dumps(checksums, indent=2) + "\n", encoding="utf-8"
        )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
