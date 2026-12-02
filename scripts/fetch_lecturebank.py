"""Download LectureBank NLP (and optional LectureBankCD Biology) into data/raw/.

Lawful acquisition script: raw dataset files are stored under data/raw/ (gitignored)
and are never committed to version control.
"""

from pathlib import Path
import sys

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_LB_DIR = PROJECT_ROOT / "data" / "raw" / "lecturebank"

LECTUREBANK_FILES = {
    "208topics.csv": (
        "https://raw.githubusercontent.com/Yale-LILY/LectureBank/master/"
        "LB-Paper/208topics.csv"
    ),
    "prerequisite_annotation.csv": (
        "https://raw.githubusercontent.com/Yale-LILY/LectureBank/master/"
        "LB-Paper/prerequisite_annotation.csv"
    ),
}

# Cross-domain Biology probe from LectureBankCD (Li et al., COLING 2020)
LECTUREBANK_CD_FILES = {
    "bio_topics.csv": (
        "https://raw.githubusercontent.com/Yale-LILY/LectureBankCD/master/"
        "data/BIO.topics.csv"
    ),
    "bio_prereq.csv": (
        "https://raw.githubusercontent.com/Yale-LILY/LectureBankCD/master/"
        "data/BIO.prereq.csv"
    ),
}


def download_file(url: str, dest: Path, timeout: int = 30) -> bool:
    """Download a single file to dest, returning True on success."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=timeout)
    if resp.status_code != 200:
        print(f"[WARN] HTTP {resp.status_code} for {url}", file=sys.stderr)
        return False
    dest.write_bytes(resp.content)
    print(f"[OK] Saved {dest.relative_to(PROJECT_ROOT)} ({len(resp.content):,} bytes)")
    return True


def main() -> int:
    """Fetch LectureBank NLP and optional Biology cross-domain probe."""
    all_ok = True
    print("=== Fetching LectureBank NLP (Yale-LILY/LectureBank) ===")
    for filename, url in LECTUREBANK_FILES.items():
        ok = download_file(url, RAW_LB_DIR / filename)
        all_ok = all_ok and ok

    print("\n=== Fetching LectureBankCD Biology Probe (optional) ===")
    for filename, url in LECTUREBANK_CD_FILES.items():
        download_file(url, RAW_LB_DIR / filename)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
