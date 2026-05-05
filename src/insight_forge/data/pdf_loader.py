"""Load and chunk the BI PDF library.

Turns the four PDFs in ``data/raw/PDF Folder/`` into
``langchain_core.documents.Document`` chunks suitable for embedding.

Pipeline
--------
1. **Discover**: list every ``*.pdf`` in the PDF folder.
2. **Load**: parse each PDF into per-page ``Document`` objects via
   :class:`PyPDFLoader`. Each page becomes one ``Document`` whose
   ``metadata`` includes ``source`` (filename) and ``page`` (0-indexed).
3. **Chunk**: split each page into overlapping chunks with
   :class:`RecursiveCharacterTextSplitter`.

Chunking parameters
-------------------
- ``chunk_size=1000`` characters (~200 tokens) keeps every chunk well under
  the embedding-model context window and fits a few chunks in a chat
  prompt without crowding.
- ``chunk_overlap=150`` (~15%) softens the edges so a sentence split across
  two chunks contributes to retrieval for both.

References
----------
- LangChain text splitters:
  https://python.langchain.com/docs/concepts/text_splitters/
- PyPDFLoader:
  https://python.langchain.com/docs/integrations/document_loaders/pypdfloader/
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from langchain_core.documents import Document

from insight_forge.config import get_settings


@dataclass(frozen=True)
class ChunkingConfig:
    """Knobs for the text splitter."""

    chunk_size: int = 1000
    chunk_overlap: int = 150


DEFAULT_CHUNKING = ChunkingConfig()


def discover_pdfs(pdf_dir: Optional[Path] = None) -> list[Path]:
    """Return every ``*.pdf`` directly inside ``pdf_dir`` (no recursion)."""
    folder = pdf_dir or get_settings().pdf_dir
    if not folder.exists():
        raise FileNotFoundError(f"PDF folder not found at {folder}.")
    return sorted(folder.glob("*.pdf"))


def load_pdfs_as_documents(pdf_paths: Iterable[Path]) -> list[Document]:
    """Parse each PDF into per-page ``Document`` objects.

    Each yielded ``Document`` has ``metadata = {"source": <basename>, "page": <int>}``.
    The ``source`` is shortened to the basename so prompts cite a readable
    filename instead of an absolute path.
    """
    # Lazy import to keep test collection light.
    from langchain_community.document_loaders import PyPDFLoader

    docs: list[Document] = []
    for path in pdf_paths:
        loader = PyPDFLoader(str(path))
        pages = loader.load()
        for d in pages:
            d.metadata["source"] = path.name
        docs.extend(pages)
    return docs


def chunk_documents(
    docs: list[Document],
    config: ChunkingConfig = DEFAULT_CHUNKING,
) -> list[Document]:
    """Split per-page documents into ~``chunk_size``-char overlapping chunks.

    The splitter preserves and merges metadata, so each chunk still knows
    which file and page it came from.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    return splitter.split_documents(docs)


def load_and_chunk(
    pdf_dir: Optional[Path] = None,
    config: ChunkingConfig = DEFAULT_CHUNKING,
) -> list[Document]:
    """Convenience: discover -> load -> chunk in one call."""
    paths = discover_pdfs(pdf_dir)
    page_docs = load_pdfs_as_documents(paths)
    return chunk_documents(page_docs, config)
