"""Tests for ``insight_forge.chains``.

We test the *pure* helpers (``format_docs``, ``format_stats_context``)
because they don't need an API key. The chains themselves and the agent's
``ask`` method need a live LLM, so those are marked as integration tests.
"""
from __future__ import annotations

import pytest
from langchain_core.documents import Document


@pytest.mark.xfail(reason="TODO(you): implement format_docs", strict=False)
def test_format_docs_concatenates_with_separators():
    from insight_forge.chains.insight_chain import format_docs

    docs = [
        Document(page_content="alpha", metadata={"source": "a.pdf"}),
        Document(page_content="beta", metadata={"source": "b.pdf"}),
    ]
    out = format_docs(docs)
    assert "alpha" in out and "beta" in out
    # Separator marker between docs.
    assert "---" in out


@pytest.mark.xfail(reason="TODO(you): implement format_docs", strict=False)
def test_format_docs_empty_returns_placeholder():
    from insight_forge.chains.insight_chain import format_docs

    out = format_docs([])
    assert "no relevant context" in out.lower()


@pytest.mark.xfail(reason="TODO(you): implement format_stats_context", strict=False)
def test_format_stats_context_basic():
    from insight_forge.chains.summary_chain import format_stats_context

    out = format_stats_context({"total_sales": 1000, "n_orders": 4})
    assert "total_sales" in out
    assert "1000" in out


@pytest.mark.integration
def test_summary_chain_smoke():
    """Live smoke test: needs OPENAI_API_KEY."""
    from insight_forge.config import get_settings
    from insight_forge.chains.summary_chain import build_summary_chain, format_stats_context

    if not get_settings().openai_api_key:
        pytest.skip("OPENAI_API_KEY not set")

    chain = build_summary_chain()
    text = chain.invoke({"context": format_stats_context({"total_sales": 1000})})
    assert isinstance(text, str) and len(text) > 0
