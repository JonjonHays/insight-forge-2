"""insight_forge.retrieval.router - decide which retrievers to call.

Purpose
-------
A user question can need one or both of:

- The pandas-backed ``SalesRetriever`` (for hard numbers).
- The Chroma PDF retriever (for BI methodology / interpretation).

This module's job is to look at a query and decide which to fire. The
result is then passed to ``insight_chain.build_insight_chain``.

Routing strategy
----------------
We use a *cheap rule-based router* by default. It checks for two signals:

1. **Numeric intent.** Keywords like "trend", "median", "by region", "top
   product", anything that suggests the user wants computed numbers.
   When present, fire ``SalesRetriever``.
2. **Conceptual intent.** Words like "why", "how should we", "what does
   X mean", "best practice". When present, fire the PDF retriever.

These are not exclusive: most real BI questions ("why did sales dip in
Q3?") need both. So we fire both when in doubt - the LLM is good at
ignoring an irrelevant context block, and the cost is small.

Why not an LLM-powered router (``MultiRetrievalQAChain``)?
----------------------------------------------------------
- Adds an LLM call to every turn just to pick a retriever.
- Non-deterministic: the same question can route differently across runs.
- Harder to test.

If you outgrow the rule-based router, swap this module out for
``MultiRetrievalQAChain``
(https://python.langchain.com/api_reference/langchain/chains/langchain.chains.router.multi_retrieval_qa.MultiRetrievalQAChain.html)
without touching the rest of the codebase. The interface
(``RoutedDocs``) is what guarantees that.

Further reading
---------------
- LangChain router chains:
  https://python.langchain.com/docs/how_to/routing/
- "Routing" pattern in agentic systems:
  https://www.anthropic.com/research/building-effective-agents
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
    """Decide which retrievers to fire and return their documents.

    Parameters
    ----------
    query
        The user's question, raw string.
    sales_retriever
        Always-available pandas-backed retriever.
    pdf_retriever
        May be ``None`` if the Chroma store hasn't been built yet (the
        agent then operates in stats-only mode and surfaces a warning).

    Returns
    -------
    RoutedDocs
        Two lists of documents to feed into the insight chain.
    """
    numeric = _wants_numeric(query)
    conceptual = _wants_conceptual(query)

    # When neither signal fires, default to firing both. LLMs are good at
    # ignoring irrelevant context, and skipping retrieval risks a thin
    # answer.
    if not numeric and not conceptual:
        numeric = conceptual = True

    logger.debug("route_query: numeric=%s conceptual=%s", numeric, conceptual)

    # TODO(you): call the retrievers conditionally and assemble RoutedDocs.
    # Hint:
    #   stats = sales_retriever.invoke(query) if numeric else []
    #   pdfs  = pdf_retriever.invoke(query) if (conceptual and pdf_retriever) else []
    #   return RoutedDocs(stats_docs=stats, pdf_docs=pdfs)
    raise NotImplementedError("Implement route_query per the docstring above.")
