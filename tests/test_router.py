"""Tests for ``insight_forge.retrieval.router``."""
from __future__ import annotations

from typing import List

import pytest
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from insight_forge.retrieval.router import (
    RoutedDocs,
    _wants_conceptual,
    _wants_numeric,
    route_query,
)


# ---------------------------------------------------------------------------
# Hint detection (fully implemented, runs today)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "query, expected",
    [
        ("show me sales by region", True),
        ("what is the median order value?", True),
        ("hello", False),
    ],
)
def test_wants_numeric(query, expected):
    assert _wants_numeric(query) is expected


@pytest.mark.parametrize(
    "query, expected",
    [
        ("why did sales drop last quarter?", True),
        ("what does seasonality mean here?", True),
        ("total sales last month", False),
    ],
)
def test_wants_conceptual(query, expected):
    assert _wants_conceptual(query) is expected


# ---------------------------------------------------------------------------
# Stub retrievers + routing tests
# ---------------------------------------------------------------------------
class _StubRetriever(BaseRetriever):
    label: str

    def _get_relevant_documents(self, query, *, run_manager):
        return [Document(page_content=f"{self.label}:{query}", metadata={})]


@pytest.mark.xfail(reason="TODO(you): implement route_query", strict=False)
def test_route_numeric_only_calls_sales():
    sales = _StubRetriever(label="sales")
    pdfs = _StubRetriever(label="pdf")
    out = route_query("show me sales by region", sales_retriever=sales, pdf_retriever=pdfs)
    assert isinstance(out, RoutedDocs)
    assert len(out.stats_docs) == 1
    assert out.pdf_docs == []


@pytest.mark.xfail(reason="TODO(you): implement route_query", strict=False)
def test_route_conceptual_only_calls_pdfs():
    sales = _StubRetriever(label="sales")
    pdfs = _StubRetriever(label="pdf")
    out = route_query("why did sales dip?", sales_retriever=sales, pdf_retriever=pdfs)
    assert out.stats_docs == []
    assert len(out.pdf_docs) == 1


@pytest.mark.xfail(reason="TODO(you): implement route_query", strict=False)
def test_route_unknown_intent_calls_both():
    sales = _StubRetriever(label="sales")
    pdfs = _StubRetriever(label="pdf")
    out = route_query("hello", sales_retriever=sales, pdf_retriever=pdfs)
    assert len(out.stats_docs) == 1
    assert len(out.pdf_docs) == 1


@pytest.mark.xfail(reason="TODO(you): implement route_query", strict=False)
def test_route_handles_missing_pdf_retriever():
    sales = _StubRetriever(label="sales")
    out = route_query("why did sales dip?", sales_retriever=sales, pdf_retriever=None)
    assert out.pdf_docs == []
