"""Main grounded-insight chain.

Given a user question, computed-stats documents from the
``SalesRetriever``, and BI-literature documents from the Chroma PDF
retriever, build the prompt, call the LLM, and return the answer.

Composition::

    RunnablePassthrough.assign(stats_context=..., pdf_context=...)
        | INSIGHT_PROMPT
        | llm
        | StrOutputParser()
"""
from __future__ import annotations

from typing import Iterable

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnablePassthrough

from insight_forge.chains.prompts import INSIGHT_PROMPT
from insight_forge.chains.summary_chain import _llm


def format_docs(docs: Iterable[Document]) -> str:
    """Stringify a list of documents into a markdown context block.

    Each block is delimited by a markdown rule and prefixed with its
    ``source`` so the LLM can cite it.
    """
    blocks: list[str] = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        blocks.append(f"### Source: {src}\n{d.page_content}")
    return "\n\n---\n\n".join(blocks) or "(no relevant context found)"


def build_insight_chain() -> Runnable:
    """Construct the LCEL chain.

    Expected input dict::

        {
            "question":   "What's driving Widget A's growth in the South?",
            "stats_docs": [Document, ...],
            "pdf_docs":   [Document, ...],
            "history":    [BaseMessage, ...]   # optional
        }
    """
    return (
        RunnablePassthrough.assign(
            stats_context=lambda x: format_docs(x["stats_docs"]),
            pdf_context=lambda x: format_docs(x["pdf_docs"]),
        )
        | INSIGHT_PROMPT
        | _llm()
        | StrOutputParser()
    )
