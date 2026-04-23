"""insight_forge.retrieval.base - shared retrieval helpers.

Why this exists
---------------
The two retrievers in this project (the pandas-backed ``SalesRetriever`` and
the Chroma-backed PDF retriever) both produce ``langchain_core.documents.Document``
objects, but they fill ``page_content`` and ``metadata`` from very different
sources. Having a couple of small shared helpers here keeps the two
retrievers consistent without forcing them to subclass anything beyond
LangChain's ``BaseRetriever``.

Further reading
---------------
- Document schema:
  https://python.langchain.com/api_reference/core/documents/langchain_core.documents.base.Document.html
- BaseRetriever:
  https://python.langchain.com/api_reference/core/retrievers/langchain_core.retrievers.BaseRetriever.html
"""
from __future__ import annotations

from typing import Any

from langchain_core.documents import Document


class RetrievalSource:
    """String constants for the ``source`` metadata key.

    We use a class instead of an Enum because LangChain serializes metadata
    to JSON in several places and plain strings round-trip cleanly.
    """

    SALES_CSV = "sales_csv"
    PDF_LIBRARY = "pdf_library"


def make_stat_document(
    summary_text: str,
    *,
    metric: str,
    payload: dict[str, Any],
) -> Document:
    """Build a ``Document`` carrying both a textual summary and raw numbers.

    The LLM reads ``page_content``; downstream code that wants the actual
    numbers (e.g. the visualization layer) reads ``metadata["payload"]``.

    Parameters
    ----------
    summary_text
        Compact natural-language description of the stat (1-3 sentences).
    metric
        Short slug identifying which aggregation produced this doc (e.g.
        ``"sales_by_region"``). Used by the router for debug logging.
    payload
        Raw numeric result (``DataFrame.to_dict("records")`` is fine).
    """
    return Document(
        page_content=summary_text,
        metadata={
            "source": RetrievalSource.SALES_CSV,
            "metric": metric,
            "payload": payload,
        },
    )
