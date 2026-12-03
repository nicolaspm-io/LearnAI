"""Unit tests for scripts/count_report_words.py (prose-only word counting)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "count_report_words.py"
_spec = importlib.util.spec_from_file_location("count_report_words", SCRIPT)
assert _spec is not None and _spec.loader is not None
crw = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(crw)


def _count(md: str, include_headings: bool = True) -> int:
    prose = crw.extract_prose(md, include_headings=include_headings)
    return sum(crw.count_words_in_text(t) for _, t in prose)


def test_excludes_equations_tables_code_and_references() -> None:
    md = "\n".join(
        [
            "---",
            "title: ignored front matter words",
            "---",
            "# Title Here",
            "",
            "One two three $x^2 + y$ four.",
            "",
            "$$",
            "\\pi = (1 - \\alpha) P^T \\pi + \\alpha s",
            "$$",
            "",
            "$$ inline display math $$",
            "",
            "| col a | col b |",
            "|---|---|",
            "| many table words | here |",
            "",
            "```python",
            "print('code words are ignored')",
            "```",
            "",
            "<!-- comment words ignored -->",
            "Five six [1] [RESULTS_PLACEHOLDER] [link text](https://example.com).",
            "",
            "## References",
            "",
            "[1] Author, A. (2020). Many reference words here.",
            "",
            "## Appendix A: Extra",
            "",
            "Appendix words ignored.",
        ]
    )
    # Heading "Title Here" (2) + "One two three four." (4) + "Five six link text." (4)
    assert _count(md) == 10
    assert _count(md, include_headings=False) == 8


def test_section_after_references_is_counted_again() -> None:
    md = "## References\n\nRef words.\n\n## Conclusion\n\nCounted words here.\n"
    assert _count(md, include_headings=False) == 3


def test_cli_exit_code_respects_limit(tmp_path: Path) -> None:
    f = tmp_path / "r.md"
    f.write_text("alpha beta gamma delta\n", encoding="utf-8")
    assert crw.main([str(f), "--limit", "4"]) == 0
    assert crw.main([str(f), "--limit", "3"]) == 1
