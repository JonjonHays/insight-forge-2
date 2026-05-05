"""Shared retrieval helpers.

Both retrievers in this project (the pandas-backed ``SalesRetriever`` and
the Chroma-backed PDF retriever) produce ``langchain_core.documents.Document``
objects. The helpers here keep their ``metadata`` shape consistent without
forcing them to share a base class beyond LangChain's ``BaseRetriever``.
"""
from __future__ import annotations

from typing import Any

from langchain_core.documents import Document


class RetrievalSource:
    """String constants for the ``source`` metadata key."""

    SALES_CSV = "sales_csv"
    PDF_LIBRARY = "pdf_library"


def make_stat_document(
    summary_text: str,
    *,
    metric: str,
    payload: Any,
) -> Document:
    """Build a ``Document`` carrying both a textual summary and raw numbers.

    The LLM reads ``page_content``; downstream code that wants the raw
    numbers (e.g. the visualization layer) reads ``metadata["payload"]``.
    """
    return Document(
        page_content=summary_text,
        metadata={
            "source": RetrievalSource.SALES_CSV,
            "metric": metric,
            "payload": payload,
        },
    )
