"""Decide which retrievers to call for a given user question.

A user question can need one or both of:

- The pandas-backed ``SalesRetriever`` (for hard numbers).
- The Chroma PDF retriever (for BI methodology / interpretation).

This module picks. The result is passed to
:func:`insight_forge.chains.insight_chain.build_insight_chain`.

Strategy
--------
Cheap rule-based router. Two signals:

1. **Numeric intent**: keywords like "trend", "median", "by region",
   "top product"; fire ``SalesRetriever``.
2. **Conceptual intent**: words like "why", "how should we", "what does
   X mean", "best practice"; fire the PDF retriever.

These are not exclusive: most BI questions need both. When neither
signal fires, we fire both (the LLM is good at ignoring an irrelevant
context block, and skipping retrieval risks a thin answer).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever


logger = logging.getLogger(__name__)


NUMERIC_HINTS = (
    "trend", "median", "average", "mean", "std", "deviation", "variance",
    "total", "top", "bottom", "compare", "by region", "by product",
    "monthly", "weekly", "yearly", "quarter", "demograph", "segment",
)
CONCEPTUAL_HINTS = (
    "why", "how should", "best practice", "framework", "approach",
    "interpret", "recommend", "strategy", "what does", "definition",
)


@dataclass
class RoutedDocs:
    """The output of :func:`route_query`.

    Either list may be empty. The agent forwards both to the prompt; the
    prompt template handles "(no relevant context found)" gracefully.
    """

    stats_docs: list[Document]
    pdf_docs: list[Document]


def _wants_numeric(query: str) -> bool:
    q = query.lower()
    return any(h in q for h in NUMERIC_HINTS)


def _wants_conceptual(query: str) -> bool:
    q = query.lower()
    return any(h in q for h in CONCEPTUAL_HINTS)


def route_query(
    query: str,
    *,
    sales_retriever: BaseRetriever,
    pdf_retriever: Optional[BaseRetriever],
) -> RoutedDocs:
    """Decide which retrievers to fire and return their documents."""
    numeric = _wants_numeric(query)
    conceptual = _wants_conceptual(query)

    # When neither signal fires, default to firing both.
    if not numeric and not conceptual:
        numeric = conceptual = True

    logger.debug("route_query: numeric=%s conceptual=%s", numeric, conceptual)

    stats = sales_retriever.invoke(query) if numeric else []
    pdfs = (
        pdf_retriever.invoke(query)
        if (conceptual and pdf_retriever is not None)
        else []
    )
    return RoutedDocs(stats_docs=stats, pdf_docs=pdfs)
