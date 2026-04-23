"""Tests for ``insight_forge.data.pdf_loader``.

Most of the logic in pdf_loader is glue around third-party loaders. We
focus on:

- ``discover_pdfs`` - pure filesystem behaviour, easy to test without LLMs.
- ``ChunkingConfig`` defaults - guard against accidental edits.

The full loader + chunker pipeline is tested as an integration test that's
skipped unless the real PDF folder exists, because we don't want CI to need
to vendor the course PDFs.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from insight_forge.data.pdf_loader import (
    DEFAULT_CHUNKING,
    ChunkingConfig,
    discover_pdfs,
)


def test_chunking_config_defaults_are_stable():
    """Chunking knobs are part of the public contract; lock them down."""
    assert DEFAULT_CHUNKING.chunk_size == 1000
    assert DEFAULT_CHUNKING.chunk_overlap == 150
    # Overlap should always be strictly less than chunk size, otherwise the
    # splitter would loop forever.
    assert DEFAULT_CHUNKING.chunk_overlap < DEFAULT_CHUNKING.chunk_size


def test_chunking_config_is_immutable():
    cfg = ChunkingConfig()
    with pytest.raises(Exception):
        cfg.chunk_size = 9999  # type: ignore[misc]


def test_discover_pdfs_raises_when_folder_missing(tmp_path: Path):
    missing = tmp_path / "nope"
    with pytest.raises(FileNotFoundError):
        discover_pdfs(missing)


def test_discover_pdfs_lists_only_pdfs(tmp_path: Path):
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4 stub")
    (tmp_path / "b.pdf").write_bytes(b"%PDF-1.4 stub")
    (tmp_path / "ignored.txt").write_text("nope")
    found = discover_pdfs(tmp_path)
    assert [p.name for p in found] == ["a.pdf", "b.pdf"]


@pytest.mark.integration
def test_real_pdf_folder_has_expected_files():
    """Sanity check: the four course PDFs are where we expect them.

    Marked ``integration`` so it's skipped on machines without the data.
    Run with ``pytest -m integration``.
    """
    from insight_forge.config import get_settings

    settings = get_settings()
    if not settings.pdf_dir.exists():
        pytest.skip(f"PDF folder not found at {settings.pdf_dir}")
    names = {p.name for p in discover_pdfs(settings.pdf_dir)}
    expected = {
        "AI business model innovation.pdf",
        "BI approaches.pdf",
        "Time-Series-Data-Prediction-using-IoT-and-Machine-Le_2020_Procedia-Computer-.pdf",
        "Walmarts sales data analysis.pdf",
    }
    assert expected.issubset(names), f"Missing: {expected - names}"
