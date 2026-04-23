"""insight_forge.chains.summary_chain - "Advanced data summary" chain.

Purpose
-------
Take a small bag of pre-computed statistics about the sales data and ask
the LLM to write the executive-style summary requested by the capstone
problem statement (step 3, "Advanced data summary").

This is the simplest LCEL chain in the project. We use it as the *first*
example because it shows the four pieces of every LangChain chain in
isolation:

::

    prompt | model | parser

Or with a pre-step that formats inputs:

::

    inputs -> {context} -> prompt | model | parser

Why LCEL ("LangChain Expression Language")?
-------------------------------------------
LCEL is the modern way to compose runnables. It gives you:

- ``|`` pipe syntax (familiar from shells).
- Free streaming, batching, and async without writing extra code.
- Built-in tracing through LangSmith.

The legacy ``LLMChain`` class still works but is being phased out. See
https://python.langchain.com/docs/concepts/lcel/ for the migration story.

Further reading
---------------
- LCEL concept doc:
  https://python.langchain.com/docs/concepts/lcel/
- ChatOpenAI:
  https://python.langchain.com/api_reference/openai/chat_models/langchain_openai.chat_models.base.ChatOpenAI.html
- StrOutputParser:
  https://python.langchain.com/api_reference/core/output_parsers/langchain_core.output_parsers.string.StrOutputParser.html
"""
from __future__ import annotations

from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable

from insight_forge.chains.prompts import SUMMARY_PROMPT
from insight_forge.config import get_settings


def _llm():
    """Construct ``ChatOpenAI`` lazily, using settings.

    Lazy import keeps this module importable in tests that don't need a
    real model.
    """
    from langchain_openai import ChatOpenAI

    s = get_settings()
    return ChatOpenAI(
        model=s.chat_model,
        api_key=s.openai_api_key or None,
        temperature=s.temperature,
    )


def format_stats_context(stats: dict[str, Any]) -> str:
    """Render a stats dict as a markdown bullet list for the prompt.

    Pure function so you can inspect what's actually being sent to the LLM
    without spinning up a model. Hand it the output of
    ``sales_metrics.headline_kpis(df)`` (or any flat dict).
    """
    # TODO(you): turn the dict into a markdown bullet list.
    # Hint:
    #   lines = [f"- **{k}**: {v}" for k, v in stats.items()]
    #   return "\n".join(lines)
    raise NotImplementedError("Implement format_stats_context per the docstring above.")


def build_summary_chain() -> Runnable:
    """Construct the LCEL chain.

    Returns a runnable whose ``.invoke({"context": "..."})`` produces a
    markdown string.

    Composition::

        prompt | llm | str_parser

    The chain takes a single key ``"context"`` (a string built by
    :func:`format_stats_context`).
    """
    # TODO(you): wire the prompt, the LLM, and a StrOutputParser together
    # using LCEL's `|` operator.
    # Hint:
    #   return SUMMARY_PROMPT | _llm() | StrOutputParser()
    raise NotImplementedError("Implement build_summary_chain per the docstring above.")
