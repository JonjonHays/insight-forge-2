#!/usr/bin/env python3
"""Concatenate ``docs/*.md`` (sorted by filename) into ``insight-forge-writeup.pdf``.

Uses ReportLab: each chapter is the raw Markdown in a monospace flowable
(with a filename banner), so all ``docs/*.md`` content appears in order.

Requires: ``pip install reportlab`` (listed in ``requirements.txt``).
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
OUT_PDF = REPO_ROOT / "insight-forge-writeup.pdf"


def main() -> None:
    try:
        from reportlab.lib.pagesizes import LETTER
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.platypus import PageBreak, Preformatted, SimpleDocTemplate
    except ImportError as e:
        raise SystemExit(
            "Missing dependency: pip install reportlab\n" + str(e)
        ) from e

    paths = sorted(DOCS_DIR.glob("*.md"))
    if not paths:
        raise SystemExit(f"No .md files under {DOCS_DIR}")

    body_style = ParagraphStyle(
        "MdBody",
        fontName="Courier",
        fontSize=8,
        leading=9.5,
    )

    story: list = []
    for i, path in enumerate(paths):
        text = path.read_text(encoding="utf-8")
        block = f"{'=' * 76}\n{path.name}\n{'=' * 76}\n\n{text}"
        story.append(Preformatted(block, body_style, maxLineLength=96))
        if i < len(paths) - 1:
            story.append(PageBreak())

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=LETTER,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    doc.build(story)
    print(f"Wrote {OUT_PDF} ({len(paths)} files)", file=sys.stderr)


if __name__ == "__main__":
    main()
