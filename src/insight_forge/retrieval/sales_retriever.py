"""Pandas-backed ``BaseRetriever`` for quantitative sales questions.

Classifies a natural-language question with a small rule-based router,
then dispatches to the matching pure function in
:mod:`insight_forge.retrieval.sales_metrics`. Each handler wraps its
result in a ``Document`` whose ``page_content`` is a compact natural-
language summary and whose ``metadata["payload"]`` carries the raw
numbers for downstream code (e.g. visualizations).

Why a custom retriever rather than a pandas dataframe agent
-----------------------------------------------------------
- Deterministic and debuggable; the same question always picks the same
  handler.
- Cheap; no LLM call to figure out the aggregation.
- Safe; we never ``exec()`` LLM-generated code against the dataframe.

References
----------
- LangChain custom retrievers:
  https://python.langchain.com/docs/how_to/custom_retriever/
- BaseRetriever API:
  https://python.langchain.com/api_reference/core/retrievers/langchain_core.retrievers.BaseRetriever.html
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
    "time": (
        "trend", "over time", "monthly", "weekly", "yearly", "quarter", "season",
    ),
    "product": (
        "product", "widget", "per product", "by product", "which product",
    ),
    "region": (
        "region", "by region", "north", "south", "east", "west", "where",
    ),
    "demographics": ("demograph", "age", "gender", "segment", "customer type"),
    "stats": (
        "median", "std", "standard deviation", "variance", "spread", "distribution",
    ),
}


def _classify_query(query: str) -> str:
    """Return the slug of the metric the query is asking about.

    Order matters: more specific intents are checked before more general
    ones, so e.g. "std dev of product sales" resolves to ``"stats"``.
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
    """Routes a natural-language query to a pandas aggregation."""

    df: pd.DataFrame

    model_config = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        slug = _classify_query(query)
        logger.debug("SalesRetriever classified query as %r", slug)

        handlers = {
            "time": self._doc_for_time,
            "product": self._doc_for_product,
            "region": self._doc_for_region,
            "demographics": self._doc_for_demographics,
            "stats": self._doc_for_stats,
            "headline": self._doc_for_headline,
        }
        return handlers[slug](query)

    # ------------------------------------------------------------------
    # Per-intent handlers
    # ------------------------------------------------------------------
    def _doc_for_time(self, query: str) -> List[Document]:
        series = M.sales_over_time(self.df, freq="ME").iloc[:, 0]
        if series.empty:
            text = "No sales data found across any month."
        else:
            top = series.nlargest(3)
            bot = series.nsmallest(3)
            top_str = ", ".join(
                f"{ts.strftime('%Y-%m')}=${v:,.0f}" for ts, v in top.items()
            )
            bot_str = ", ".join(
                f"{ts.strftime('%Y-%m')}=${v:,.0f}" for ts, v in bot.items()
            )
            text = (
                f"Monthly sales totals span {len(series)} months. "
                f"Best months: {top_str}. Weakest months: {bot_str}."
            )
        payload = {
            ts.isoformat(): float(v) for ts, v in series.items()
        }
        return [make_stat_document(text, metric="sales_over_time", payload=payload)]

    def _doc_for_product(self, query: str) -> List[Document]:
        agg = M.sales_by_product(self.df)
        if agg.empty:
            text = "No product-level sales data found."
        else:
            total = float(agg["total_sales"].sum())
            top_prod = agg.index[0]
            top_total = float(agg["total_sales"].iloc[0])
            share = top_total / total if total else 0
            ranked = ", ".join(
                f"{p}=${agg.loc[p, 'total_sales']:,.0f}" for p in agg.index
            )
            text = (
                f"Top product is {top_prod} at ${top_total:,.0f} "
                f"({share:.0%} of ${total:,.0f} total). Full ranking: {ranked}."
            )
        payload = agg.reset_index().to_dict("records")
        return [make_stat_document(text, metric="sales_by_product", payload=payload)]

    def _doc_for_region(self, query: str) -> List[Document]:
        agg = M.sales_by_region(self.df)
        if agg.empty:
            text = "No regional sales data found."
        else:
            total = float(agg["total_sales"].sum())
            top_reg = agg.index[0]
            top_total = float(agg["total_sales"].iloc[0])
            share = top_total / total if total else 0
            ranked = ", ".join(
                f"{r}=${agg.loc[r, 'total_sales']:,.0f}" for r in agg.index
            )
            text = (
                f"Leading region is {top_reg} at ${top_total:,.0f} "
                f"({share:.0%} of ${total:,.0f} total). Full ranking: {ranked}."
            )
        payload = agg.reset_index().to_dict("records")
        return [make_stat_document(text, metric="sales_by_region", payload=payload)]

    def _doc_for_demographics(self, query: str) -> List[Document]:
        long = M.sales_by_demographics(self.df)
        if long.empty:
            text = "No demographic sales data found."
        else:
            top = long.sort_values("Sales", ascending=False).iloc[0]
            top_total = float(long["Sales"].sum())
            text = (
                f"Top demographic cell is age={top['age_bucket']}, "
                f"gender={top['Customer_Gender']} at ${top['Sales']:,.0f} "
                f"of ${top_total:,.0f} total. "
                f"Cells reported: {len(long)}."
            )
        payload = long.to_dict("records")
        return [make_stat_document(text, metric="sales_by_demographics", payload=payload)]

    def _doc_for_stats(self, query: str) -> List[Document]:
        stats = M.basic_stats(self.df)
        text = (
            f"Sales statistics across {stats['count']:,} orders: "
            f"mean=${stats['mean']:,.2f}, median=${stats['median']:,.2f}, "
            f"std=${stats['std']:,.2f}, "
            f"range=[${stats['min']:,.2f}, ${stats['max']:,.2f}]."
        )
        return [make_stat_document(text, metric="basic_stats", payload=stats)]

    def _doc_for_headline(self, query: str) -> List[Document]:
        kpis = M.headline_kpis(self.df)
        text = (
            f"Headline KPIs: total sales=${kpis['total_sales']:,}, "
            f"orders={kpis['n_orders']:,}, "
            f"avg order=${kpis['avg_order_value']:,.2f}, "
            f"top product={kpis['top_product']}, "
            f"top region={kpis['top_region']}, "
            f"avg satisfaction={kpis['avg_satisfaction']:.2f}."
        )
        return [make_stat_document(text, metric="headline_kpis", payload=kpis)]
