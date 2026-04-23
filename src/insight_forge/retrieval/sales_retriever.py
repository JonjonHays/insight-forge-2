"""insight_forge.retrieval.sales_retriever - pandas-backed BaseRetriever.

Purpose
-------
A custom :class:`langchain_core.retrievers.BaseRetriever` that classifies a
natural-language question, calls the appropriate function in
``sales_metrics``, and returns the result as a list of ``Document`` objects.

Why a custom retriever instead of a SQL agent or pandas DataFrame agent?
------------------------------------------------------------------------
Frameworks like ``create_pandas_dataframe_agent`` work, but they:

- Run arbitrary LLM-generated Python on your DataFrame (security smell).
- Are non-deterministic - the same question can yield different code on
  different runs.
- Cost an LLM call *per query just to figure out the aggregation*.

A custom retriever moves that decision into normal Python code: cheap,
deterministic, debuggable, unit-testable. The trade-off is that we have to
maintain a small classifier ourselves. For a tutorial-scale project that
trade is well worth it; for a real product you'd add LLM-powered query
understanding once the rule set gets too tangled.

The capstone problem statement explicitly calls for *"a custom retriever to
extract relevant statistics"* - that's exactly what this module is.

How classification works
------------------------
We use a tiny rule-based classifier in :func:`_classify_query`. It scans the
query for keyword groups:

- "trend / over time / monthly / weekly" -> ``sales_over_time``
- "product / per product / which product" -> ``sales_by_product``
- "region / by region / where" -> ``sales_by_region``
- "demograph / age / gender / segment" -> ``sales_by_demographics``
- "median / std / variance / spread" -> ``basic_stats``

If nothing matches, we fall back to ``headline_kpis``. You can replace the
rules with an LLM classifier later without touching the rest of the system.

Further reading
---------------
- LangChain how-to: write a custom retriever:
  https://python.langchain.com/docs/how_to/custom_retriever/
- BaseRetriever API:
  https://python.langchain.com/api_reference/core/retrievers/langchain_core.retrievers.BaseRetriever.html
- Why retrieval beats "let the LLM do math":
  https://www.anthropic.com/research/measuring-faithfulness-in-chain-of-thought-reasoning
"""
from __future__ import annotations

import logging
from typing import List

import pandas as pd
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from insight_forge.retrieval import sales_metrics as M
from insight_forge.retrieval.base import make_stat_document


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Query classification
# ---------------------------------------------------------------------------
KEYWORDS: dict[str, tuple[str, ...]] = {
    "time":         ("trend", "over time", "monthly", "weekly", "yearly", "quarter", "season"),
    "product":      ("product", "widget", "per product", "by product", "which product"),
    "region":       ("region", "by region", "north", "south", "east", "west", "where"),
    "demographics": ("demograph", "age", "gender", "segment", "customer type"),
    "stats":        ("median", "std", "standard deviation", "variance", "spread", "distribution"),
}


def _classify_query(query: str) -> str:
    """Return the slug of the metric to call.

    Order matters: more specific intents are checked before more general
    ones. ``"stats"`` wins over ``"product"`` in a query like *"std dev of
    product sales"* because we look at ``"stats"`` first.
    """
    q = query.lower()
    for slug in ("stats", "demographics", "time", "product", "region"):
        if any(kw in q for kw in KEYWORDS[slug]):
            return slug
    return "headline"


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------
class SalesRetriever(BaseRetriever):
    """Routes a NL query to a pandas aggregation and returns docs.

    Parameters
    ----------
    df
        Validated sales dataframe (see ``data/sales_loader.py``).

    Notes
    -----
    LangChain's ``BaseRetriever`` is a Pydantic model, so subclasses must
    declare their fields as class-level annotations. ``df`` is stored on
    the instance via Pydantic's normal mechanism. ``arbitrary_types_allowed``
    is needed because a DataFrame isn't a Pydantic-native type.
    """

    df: pd.DataFrame

    model_config = {"arbitrary_types_allowed": True}

    # The signature LangChain expects. The ``run_manager`` lets you emit
    # callbacks (e.g. for LangSmith tracing) - we ignore it here for clarity.
    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        slug = _classify_query(query)
        logger.debug("SalesRetriever classified query as %r", slug)

        # TODO(you): dispatch to the right helper below.
        # Hint: build a small mapping from slug -> handler function and
        # call the matching one. Each handler returns a list[Document].
        # See _doc_for_* helpers below for the recipe.
        #
        #   handlers = {
        #       "time":         self._doc_for_time,
        #       "product":      self._doc_for_product,
        #       "region":       self._doc_for_region,
        #       "demographics": self._doc_for_demographics,
        #       "stats":        self._doc_for_stats,
        #       "headline":     self._doc_for_headline,
        #   }
        #   return handlers[slug](query)
        raise NotImplementedError(
            "Implement SalesRetriever._get_relevant_documents per the docstring above."
        )

    # ------------------------------------------------------------------
    # Per-intent handlers - each returns a small list[Document]
    # ------------------------------------------------------------------
    # Each handler is a tiny adapter: call the metric function, summarize
    # the result as text, and wrap it with `make_stat_document`. They are
    # left as TODOs so you write them yourself once `sales_metrics` works.
    # ------------------------------------------------------------------

    def _doc_for_time(self, query: str) -> List[Document]:
        # TODO(you): call M.sales_over_time(self.df, freq="M"); summarize
        # the top 3 and bottom 3 months; return [make_stat_document(...)]
        raise NotImplementedError

    def _doc_for_product(self, query: str) -> List[Document]:
        # TODO(you): call M.sales_by_product; mention the top product and
        # its share of total sales.
        raise NotImplementedError

    def _doc_for_region(self, query: str) -> List[Document]:
        # TODO(you): call M.sales_by_region; mention the leading region.
        raise NotImplementedError

    def _doc_for_demographics(self, query: str) -> List[Document]:
        # TODO(you): call M.sales_by_demographics; mention the top
        # (age_bucket, gender) cell.
        raise NotImplementedError

    def _doc_for_stats(self, query: str) -> List[Document]:
        # TODO(you): call M.basic_stats; format median and std into a
        # one-sentence summary.
        raise NotImplementedError

    def _doc_for_headline(self, query: str) -> List[Document]:
        # TODO(you): call M.headline_kpis; format as a few lines of text.
        raise NotImplementedError
