"""Tests for ``insight_forge.retrieval.sales_retriever``.

The classifier is fully implemented and worth testing now. The retriever
itself returns ``NotImplementedError`` until you fill in the handlers; the
end-to-end ``test_returns_documents`` is xfail until then.
"""
from __future__ import annotations

import pandas as pd
import pytest

from insight_forge.data.sales_loader import SCHEMA
from insight_forge.retrieval.sales_retriever import (
    SalesRetriever,
    _classify_query,
)


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "query, expected",
    [
        ("show me the sales trend over time", "time"),
        ("what's the top performing product?", "product"),
        ("compare regions", "region"),
        ("break sales down by age and gender", "demographics"),
        ("what's the median order size?", "stats"),
        ("standard deviation of sales", "stats"),
        # The fallback when nothing matches.
        ("hello there", "headline"),
        # "Stats" beats "product" because we check stats first.
        ("std dev of product sales", "stats"),
    ],
)
def test_classify_query(query: str, expected: str):
    assert _classify_query(query) == expected


# ---------------------------------------------------------------------------
# Retriever wiring
# ---------------------------------------------------------------------------
@pytest.fixture
def tiny_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            SCHEMA.date: pd.to_datetime(["2022-01-01", "2022-02-01"]),
            SCHEMA.product: ["A", "B"],
            SCHEMA.region: ["North", "South"],
            SCHEMA.sales: [100, 200],
            SCHEMA.age: [30, 50],
            SCHEMA.gender: ["F", "M"],
            SCHEMA.satisfaction: [4.0, 3.5],
        }
    )


def test_retriever_constructs(tiny_df):
    """The Pydantic model accepts a DataFrame field."""
    retriever = SalesRetriever(df=tiny_df)
    assert retriever.df.shape == (2, 7)


@pytest.mark.xfail(reason="TODO(you): implement _get_relevant_documents", strict=False)
def test_returns_documents(tiny_df):
    retriever = SalesRetriever(df=tiny_df)
    docs = retriever.invoke("sales by region")
    assert len(docs) >= 1
    assert all(d.metadata.get("source") == "sales_csv" for d in docs)
