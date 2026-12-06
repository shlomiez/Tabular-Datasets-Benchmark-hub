#!/usr/bin/env python3
"""Build the Report 4.1.2 DOCX from its markdown source.

Report 4.1.2 (reports/report_4_1_2.md) was written directly in Markdown. This script
converts it into a styled DOCX using the same document conventions (fonts, heading color,
table style) as the other reports/*.docx files, via a small generic Markdown parser --
headings (#/##/###), paragraphs (bold when the whole paragraph is wrapped in **...**),
and GitHub-style pipe tables.
"""

from __future__ import annotations

import argparse
import re
from io import StringIO
from pathlib import Path

import pandas as pd

from build_snr_madelon_report import (
    Document,
    _add_heading,
    _add_paragraph,
    _add_table,
    _style_document,
)
from src.utils import ensure_dir

INLINE_MD = re.compile(r"\*\*(.+?)\*\*|`([^`]+)`")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Report 4.1.2 DOCX from its markdown source.")
    parser.add_argument("--markdown-input", default="reports/report_4_1_2.md")
    parser.add_argument("--docx-output", default="reports/report_4_1_2.docx")
    return parser.parse_args()


def _strip_inline_md(text: str) -> str:
    return INLINE_MD.sub(lambda m: m.group(1) if m.group(1) is not None else m.group(2), text)


def _parse_markdown_table(lines: list[str]) -> pd.DataFrame:
    # Drop the "| --- | --- |" separator row (index 1).
    body = [lines[0]] + lines[2:]
    csv_like = "\n".join(
        "|".join(cell.strip() for cell in line.strip().strip("|").split("|")) for line in body
    )
    return pd.read_csv(StringIO(csv_like), sep="|", dtype=str).fillna("")


def _blocks(markdown_text: str):
    """Yield (kind, payload) blocks: ('title'|'h1'|'h2', text), ('table', DataFrame),
    or ('para', text, bold)."""
    lines = markdown_text.splitlines()
    i = 0
    n = len(lines)
    paragraph_buf: list[str] = []

    def flush_paragraph():
        if not paragraph_buf:
            return None
        text = " ".join(paragraph_buf).strip()
        paragraph_buf.clear()
        if not text:
            return None
        bold = text.startswith("**") and text.endswith("**") and text.count("**") == 2
        return ("para", _strip_inline_md(text), bold)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("| "):
            flushed = flush_paragraph()
            if flushed:
                yield flushed
            table_lines = []
            while i < n and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            yield ("table", _parse_markdown_table(table_lines))
            continue

        if stripped.startswith("# "):
            flushed = flush_paragraph()
            if flushed:
                yield flushed
            yield ("title", _strip_inline_md(stripped[2:]))
            i += 1
            continue

        if stripped.startswith("## "):
            flushed = flush_paragraph()
            if flushed:
                yield flushed
            yield ("h1", _strip_inline_md(stripped[3:]))
            i += 1
            continue

        if stripped.startswith("### "):
            flushed = flush_paragraph()
            if flushed:
                yield flushed
            yield ("h2", _strip_inline_md(stripped[4:]))
            i += 1
            continue

        if not stripped:
            flushed = flush_paragraph()
            if flushed:
                yield flushed
            i += 1
            continue

        paragraph_buf.append(stripped)
        i += 1

    flushed = flush_paragraph()
    if flushed:
        yield flushed


def main() -> None:
    args = _parse_args()

    markdown_path = Path(args.markdown_input).expanduser().resolve()
    docx_path = Path(args.docx_output).expanduser().resolve()
    ensure_dir(docx_path.parent)

    markdown_text = markdown_path.read_text(encoding="utf-8")

    if Document is None:
        raise ImportError("python-docx is required; install the dependency before building the DOCX report.")

    table_captions = [
        "Table 1. Multi-constraint hardening results (mean ± std over 3 independently generated seeds)",
        "Table 2. Per-seed detail (winning selector per method)",
    ]
    table_count = 0

    document = Document()
    _style_document(document)

    for block in _blocks(markdown_text):
        kind = block[0]
        if kind == "title":
            from docx.enum.text import WD_ALIGN_PARAGRAPH

            title = document.add_heading(block[1], level=0)
            title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif kind == "h1":
            _add_heading(document, block[1], 1)
        elif kind == "h2":
            _add_heading(document, block[1], 2)
        elif kind == "table":
            caption = table_captions[table_count] if table_count < len(table_captions) else f"Table {table_count + 1}."
            table_count += 1
            _add_table(document, block[1], caption)
        elif kind == "para":
            _add_paragraph(document, block[1], bold=block[2])

    document.save(str(docx_path))
    print("Saved Report 4.1.2 DOCX:")
    print(f"- docx: {docx_path}")
    print(f"- source markdown: {markdown_path}")


if __name__ == "__main__":
    main()
