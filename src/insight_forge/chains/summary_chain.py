"""Advanced data summary chain.

Takes a small bag of pre-computed statistics about the sales data and
asks the LLM to write an executive-style summary.

Composition::

    prompt | llm | StrOutputParser

The chain takes a single key ``"context"`` (a string built by
:func:`format_stats_context`).
"""
from __future__ import annotations

from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable

from insight_forge.chains.prompts import SUMMARY_PROMPT
from insight_forge.config import get_settings, resolved_openai_api_key


def _llm():
    """Construct ``ChatOpenAI`` lazily, using settings."""
    from langchain_openai import ChatOpenAI

    s = get_settings()
    params: dict = {"model": s.chat_model, "temperature": s.temperature}
    key = resolved_openai_api_key()
    if key:
        params["api_key"] = key
    return ChatOpenAI(**params)


def format_stats_context(stats: dict[str, Any]) -> str:
    """Render a stats dict as a markdown bullet list for the prompt."""
    lines = [f"- **{k}**: {v}" for k, v in stats.items()]
    return "\n".join(lines)


def build_summary_chain() -> Runnable:
    """Construct the LCEL chain that produces an executive summary string."""
    return SUMMARY_PROMPT | _llm() | StrOutputParser()
