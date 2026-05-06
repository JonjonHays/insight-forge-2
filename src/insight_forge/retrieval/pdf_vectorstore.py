"""Chroma vector store for the BI literature PDFs.

Lifecycle
---------
1. **Build (one-time, expensive)**: chunk PDFs (see
   :mod:`insight_forge.data.pdf_loader`), embed each chunk with OpenAI's
   embedding model, persist to disk.
2. **Load (cheap)**: every other process opens the persisted store.
3. **Query**: similarity search returns the top-k most relevant chunks.

Retrieval parameters
--------------------
``k=4`` four ~1000-character chunks gives the LLM enough context without
crowding the prompt. We do not set a similarity-score threshold; with
cosine distance and embedded prose, hard threshold tuning is fragile,
and the prompt's "say I don't know if context is weak" rule handles
low-quality retrievals more robustly.

References
----------
- LangChain Chroma:
  https://python.langchain.com/docs/integrations/vectorstores/chroma/
- OpenAI embedding models:
  https://platform.openai.com/docs/guides/embeddings
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from insight_forge.config import get_settings, resolved_openai_api_key


logger = logging.getLogger(__name__)


COLLECTION_NAME = "insight_forge_pdfs"


def _embeddings():
    """Construct the OpenAI embedding client lazily."""
    from langchain_openai import OpenAIEmbeddings

    settings = get_settings()
    params: dict = {"model": settings.embedding_model}
    key = resolved_openai_api_key()
    if key:
        params["api_key"] = key
    return OpenAIEmbeddings(**params)


def build_vectorstore(
    chunks: list[Document],
    persist_dir: Optional[Path] = None,
):
    """Embed ``chunks`` and persist a fresh Chroma collection.

    Replaces any existing collection at ``persist_dir`` so the index is
    reproducible from raw inputs.
    """
    from langchain_chroma import Chroma

    settings = get_settings()
    target = persist_dir or settings.chroma_dir
    target.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Building Chroma store: %d chunks -> %s (model=%s)",
        len(chunks),
        target,
        settings.embedding_model,
    )

    store = Chroma.from_documents(
        documents=chunks,
        embedding=_embeddings(),
        collection_name=COLLECTION_NAME,
        persist_directory=str(target),
    )
    return store


def load_vectorstore(persist_dir: Optional[Path] = None):
    """Open an existing Chroma collection from disk."""
    from langchain_chroma import Chroma

    target = persist_dir or get_settings().chroma_dir
    if not target.exists():
        raise FileNotFoundError(
            f"No Chroma store at {target}. Run `python scripts/ingest_pdfs.py` first."
        )

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=_embeddings(),
        persist_directory=str(target),
    )


def get_pdf_retriever(
    k: int = 4,
    persist_dir: Optional[Path] = None,
) -> VectorStoreRetriever:
    """Return a ready-to-use retriever over the persisted PDF store."""
    store = load_vectorstore(persist_dir)
    return store.as_retriever(search_kwargs={"k": k})
