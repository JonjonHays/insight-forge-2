"""scripts/ingest_pdfs.py - one-shot CLI that builds the Chroma index.

Usage
-----
    python scripts/ingest_pdfs.py
    python scripts/ingest_pdfs.py --chunk-size 1500 --chunk-overlap 200
    python scripts/ingest_pdfs.py --pdf-dir /custom/path

Why a separate script?
----------------------
Embedding is the expensive step in any RAG pipeline (it costs OpenAI credits
and a few seconds per document). Splitting it into its own command means:

- The Streamlit app starts instantly (it just opens the persisted store).
- You can re-run ingestion when you add new PDFs without restarting the UI.
- CI can skip ingestion entirely by checking ``data/processed/chroma_db``.

Further reading
---------------
- argparse: https://docs.python.org/3/library/argparse.html
- "RAG ingestion patterns":
  https://python.langchain.com/docs/tutorials/rag/
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from insight_forge.config import get_settings, resolved_openai_api_key
from insight_forge.data.pdf_loader import ChunkingConfig, load_and_chunk
from insight_forge.logging_setup import configure_logging
from insight_forge.retrieval.pdf_vectorstore import build_vectorstore


logger = logging.getLogger("insight_forge.scripts.ingest_pdfs")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the InsightForge PDF vector store.")
    p.add_argument(
        "--pdf-dir",
        type=Path,
        default=None,
        help="Directory of PDFs (default: settings.pdf_dir).",
    )
    p.add_argument(
        "--persist-dir",
        type=Path,
        default=None,
        help="Where to write the Chroma DB (default: settings.chroma_dir).",
    )
    p.add_argument("--chunk-size", type=int, default=1000)
    p.add_argument("--chunk-overlap", type=int, default=150)
    return p.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()
    settings = get_settings()

    pdf_dir = args.pdf_dir or settings.pdf_dir
    persist_dir = args.persist_dir or settings.chroma_dir
    cfg = ChunkingConfig(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)

    logger.info("Loading + chunking PDFs from %s", pdf_dir)
    chunks = load_and_chunk(pdf_dir=pdf_dir, config=cfg)
    logger.info("Produced %d chunks", len(chunks))

    if not chunks:
        logger.error("No chunks produced - aborting.")
        raise SystemExit(1)

    if not resolved_openai_api_key():
        logger.error(
            "OPENAI_API_KEY is not set. Add it to .env before running ingestion."
        )
        raise SystemExit(2)

    build_vectorstore(chunks, persist_dir=persist_dir)
    logger.info("Done. Chroma store written to %s", persist_dir)


if __name__ == "__main__":
    main()
