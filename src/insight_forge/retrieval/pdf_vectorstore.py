"""insight_forge.retrieval.pdf_vectorstore - Chroma vector store for PDFs.

Purpose
-------
Build, persist, and query a Chroma collection of embedded chunks from the
four PDFs in ``data/raw/PDF Folder/``.

The lifecycle is:

1. **Build (one-time, expensive)**: chunk PDFs (see ``data/pdf_loader.py``),
   embed each chunk with OpenAI's embedding model, persist to disk.
2. **Load (cheap)**: every other process opens the persisted store.
3. **Query**: similarity search returns the top-k most relevant chunks for a
   user question.

Why Chroma?
-----------
- **Persistent on disk by default.** No separate server to run.
- **Local, no SaaS account.** Great for teaching and CI.
- **Plays nice with LangChain** through ``langchain_chroma``.

Alternatives:

- **FAISS** - simpler, in-memory by default, but you have to roll your own
  persistence and metadata handling.
- **Pinecone / Weaviate / Qdrant Cloud** - production-grade but require
  accounts, API keys, and a network round-trip.
- **PGVector** - if you already have Postgres, use this.

Why this embedding model?
-------------------------
``text-embedding-3-small`` is OpenAI's cheap, recent embedder. It produces
1536-dim vectors and is plenty for a few hundred chunks of business prose.
Step up to ``text-embedding-3-large`` only if recall on hard questions is
poor.

Why these search params?
------------------------
``k=4`` is the LangChain tutorial default. Pulling four ~1000-char chunks
gives the LLM enough context without crowding the prompt. ``score_threshold``
is intentionally *not* set: with cosine distance and embedded prose, hard
threshold tuning is fragile. Filter by ``k`` and let the LLM say "I don't
know" when context is weak.

Further reading
---------------
- LangChain Chroma integration:
  https://python.langchain.com/docs/integrations/vectorstores/chroma/
- Chroma docs: https://docs.trychroma.com/
- OpenAI embedding models:
  https://platform.openai.com/docs/guides/embeddings
- "How does retrieval-augmented generation work?":
  https://research.ibm.com/blog/retrieval-augmented-generation-RAG
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from insight_forge.config import get_settings


logger = logging.getLogger(__name__)


COLLECTION_NAME = "insight_forge_pdfs"
"""Single named collection inside the Chroma DB. Keeping it stable means you
can rebuild/upgrade without losing UI bookmarks that reference the name."""


def _embeddings():
    """Construct the OpenAI embedding client lazily.

    Imported inside the function so importing this module doesn't require an
    API key (handy for tests that only touch the discovery code path).
    """
    from langchain_openai import OpenAIEmbeddings

    settings = get_settings()
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key or None,
    )


def build_vectorstore(
    chunks: list[Document],
    persist_dir: Optional[Path] = None,
):
    """Embed ``chunks`` and persist a fresh Chroma collection.

    This *replaces* any existing collection at ``persist_dir`` so the index
    is reproducible from raw inputs.

    Returns the ``Chroma`` instance.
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

    # TODO(you): create the Chroma store from the chunks.
    # Hint:
    #   store = Chroma.from_documents(
    #       documents=chunks,
    #       embedding=_embeddings(),
    #       collection_name=COLLECTION_NAME,
    #       persist_directory=str(target),
    #   )
    #   return store
    #
    # Modern langchain-chroma persists automatically; no explicit .persist()
    # call is needed (see https://python.langchain.com/docs/integrations/vectorstores/chroma/).
    raise NotImplementedError("Implement build_vectorstore per the docstring above.")


def load_vectorstore(persist_dir: Optional[Path] = None):
    """Open an existing Chroma collection from disk.

    Raises ``FileNotFoundError`` if the directory doesn't exist - reminds
    you to run the ingest script first.
    """
    from langchain_chroma import Chroma

    target = persist_dir or get_settings().chroma_dir
    if not target.exists():
        raise FileNotFoundError(
            f"No Chroma store at {target}. Run `python scripts/ingest_pdfs.py` first."
        )

    # TODO(you): open the existing store.
    # Hint:
    #   return Chroma(
    #       collection_name=COLLECTION_NAME,
    #       embedding_function=_embeddings(),
    #       persist_directory=str(target),
    #   )
    raise NotImplementedError("Implement load_vectorstore per the docstring above.")


def get_pdf_retriever(
    k: int = 4,
    persist_dir: Optional[Path] = None,
) -> VectorStoreRetriever:
    """Return a ready-to-use retriever over the persisted PDF store.

    This is the function the agent and the chains actually depend on.
    """
    store = load_vectorstore(persist_dir)
    # `as_retriever` wraps the vector store in the BaseRetriever interface
    # so it composes with everything else in LangChain.
    return store.as_retriever(search_kwargs={"k": k})
