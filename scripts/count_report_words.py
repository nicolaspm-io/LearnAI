"""Count prose words in a Markdown report against the MA439 word limit.

What is EXCLUDED from the count (per the MA439 brief: "excluding references,
equations, tables and appendices"):
    * YAML front matter and HTML comments (<!-- ... -->)
    * Fenced code blocks (``` or ~~~) and indented code blocks
    * Display equations ($$ ... $$, \\[ ... \\], \\begin{equation|align|...})
    * Inline equations ($...$, \\( ... \\))
    * Markdown tables (any line starting with '|')
    * Any section whose heading is "References", "Bibliography", or starts with
      "Appendix" (everything until the next heading of the same or higher level)
    * Image embeds, link URLs (link text is kept), bare URLs
    * Numeric citation markers such as [1] or [2, 3] and *_PLACEHOLDER tokens

What is COUNTED: headings (unless --exclude-headings), paragraphs, bullet lists,
block quotes and figure captions. A "word" is a whitespace-separated token that
contains at least one letter or digit.

Usage:
    python scripts/count_report_words.py                       # report/LearnAI_Report.md
    python scripts/count_report_words.py report/Individual_Note.md --limit 500
    python scripts/count_report_words.py --by-section --json
Exit code is 1 when the count exceeds --limit, so it can gate CI or a pre-submit check.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = PROJECT_ROOT / "report" / "LearnAI_Report.md"

EXCLUDED_SECTION_RE = re.compile(
    r"^\s*(?:\d+[.)]?\s*)?(references|bibliography|works cited|appendix\b.*|appendices)\s*$",
    re.IGNORECASE,
)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
MATH_ENV_BEGIN_RE = re.compile(r"\\begin\{(equation|align|gather|multline|eqnarray)\*?\}")
MATH_ENV_END_RE = re.compile(r"\\end\{(equation|align|gather|multline|eqnarray)\*?\}")

INLINE_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\$\$.*?\$\$", re.DOTALL), " "),  # one-line display math
    (re.compile(r"(?<!\\)\$(?!\s)(?:\\.|[^$\\])+?(?<!\s)\$"), " "),  # inline $...$
    (re.compile(r"\\\(.*?\\\)", re.DOTALL), " "),  # inline \( ... \)
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), " "),  # image embeds
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),  # [text](url) -> text
    (re.compile(r"https?://\S+"), " "),  # bare URLs
    (re.compile(r"\[\d+(?:\s*[,\u2013-]\s*\d+)*\]"), " "),  # numeric citations [1], [2, 3]
    (re.compile(r"\[[A-Z_]*PLACEHOLDER[A-Z_]*\]"), " "),  # [RESULTS_PLACEHOLDER]
    (re.compile(r"<[^>]+>"), " "),  # stray inline HTML tags
]
WORD_RE = re.compile(r"[A-Za-z0-9\u00C0-\u024F]")


def _strip_inline(text: str) -> str:
    # Inline code counts as words: keep its text, but drop <> so it is not mistaken for HTML
    text = re.sub(r"`([^`]*)`", lambda m: m.group(1).replace("<", " ").replace(">", " "), text)
    for pattern, repl in INLINE_PATTERNS:
        text = pattern.sub(repl, text)
    # Drop Markdown emphasis / list / quote markers so they never form "words" on their own
    text = re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", " ", text)
    text = re.sub(r"^\s*>+\s?", " ", text)
    return text.replace("`", "")


def count_words_in_text(text: str) -> int:
    """Count tokens containing at least one letter or digit."""
    return sum(1 for tok in text.split() if WORD_RE.search(tok))


def extract_prose(markdown: str, include_headings: bool = True) -> list[tuple[str, str]]:
    """Return (section_heading, prose_line) pairs with all excluded material removed."""
    # Front matter and HTML comments
    markdown = re.sub(r"\A---\n.*?\n---\n", "", markdown, flags=re.DOTALL)
    markdown = re.sub(r"<!--.*?-->", "", markdown, flags=re.DOTALL)

    out: list[tuple[str, str]] = []
    section = "(preamble)"
    in_fence = False
    in_display_math = False
    in_math_env = False
    excluded_level: int | None = None
    prev_blank = True

    for raw in markdown.splitlines():
        line = raw.rstrip("\n")
        stripped = line.strip()

        # --- Fenced code blocks -------------------------------------------------
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue

        # --- Multi-line display math ($$ ... $$, \[ ... \], \begin{env}) --------
        if in_display_math:
            if stripped.endswith("$$") or stripped.endswith("\\]"):
                in_display_math = False
            continue
        if in_math_env:
            if MATH_ENV_END_RE.search(stripped):
                in_math_env = False
            continue
        if stripped.startswith("$$") and not (stripped.endswith("$$") and len(stripped) > 2):
            in_display_math = True
            continue
        if stripped.startswith("\\[") and not stripped.endswith("\\]"):
            in_display_math = True
            continue
        if (stripped.startswith("$$") and stripped.endswith("$$")) or (
            stripped.startswith("\\[") and stripped.endswith("\\]")
        ):
            continue
        if MATH_ENV_BEGIN_RE.search(stripped):
            if not MATH_ENV_END_RE.search(stripped):
                in_math_env = True
            continue

        # --- Headings and excluded sections (References / Appendix) -------------
        heading = HEADING_RE.match(line)
        if heading:
            level = len(heading.group(1))
            title = heading.group(2)
            if excluded_level is not None and level <= excluded_level:
                excluded_level = None
            if excluded_level is None and EXCLUDED_SECTION_RE.match(re.sub(r"[*_`]", "", title)):
                excluded_level = level
            if excluded_level is None:
                section = title
                if include_headings:
                    out.append((section, _strip_inline(title)))
            prev_blank = False
            continue
        if excluded_level is not None:
            continue

        # --- Tables and indented code -------------------------------------------
        if stripped.startswith("|"):
            prev_blank = False
            continue
        if prev_blank and (line.startswith("    ") or line.startswith("\t")) and stripped:
            # Indented code block (only when preceded by a blank line, not list continuation)
            if not re.match(r"^\s*(?:[-*+]|\d+[.)])\s", line):
                continue

        prev_blank = not stripped
        if stripped:
            out.append((section, _strip_inline(line)))
    return out


def count_file(path: Path, include_headings: bool = True) -> dict[str, object]:
    prose = extract_prose(path.read_text(encoding="utf-8"), include_headings=include_headings)
    by_section: dict[str, int] = {}
    for section, text in prose:
        by_section[section] = by_section.get(section, 0) + count_words_in_text(text)
    return {
        "file": str(path),
        "total": sum(by_section.values()),
        "by_section": by_section,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="*", type=Path, default=[DEFAULT_REPORT])
    parser.add_argument("--limit", type=int, default=2000, help="Word limit (default 2000).")
    parser.add_argument("--by-section", action="store_true", help="Print per-section counts.")
    parser.add_argument(
        "--exclude-headings", action="store_true", help="Do not count heading text."
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    args = parser.parse_args(argv)

    results = []
    for f in args.files:
        if not f.exists():
            print(f"[ERROR] {f} not found", file=sys.stderr)
            return 2
        results.append(count_file(f, include_headings=not args.exclude_headings))

    over = any(int(r["total"]) > args.limit for r in results)  # type: ignore[arg-type]
    if args.json:
        print(json.dumps({"limit": args.limit, "results": results, "over_limit": over}, indent=2))
        return 1 if over else 0

    for r in results:
        total = int(r["total"])  # type: ignore[arg-type]
        status = "OVER LIMIT" if total > args.limit else "OK"
        print(
            f"{r['file']}: {total:,} / {args.limit:,} prose words "
            f"({args.limit - total:+,} remaining) [{status}]"
        )
        if args.by_section:
            for section, n in r["by_section"].items():  # type: ignore[union-attr]
                print(f"  {n:>5}  {section}")
    return 1 if over else 0


if __name__ == "__main__":
    raise SystemExit(main())
