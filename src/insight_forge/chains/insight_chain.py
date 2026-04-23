"""insight_forge.chains.insight_chain - main grounded-insight chain.

Purpose
-------
Given:

- A user question.
- The list of stat documents from ``SalesRetriever``.
- The list of literature documents from the Chroma PDF retriever.
- (Optional) chat history from memory.

...build the prompt, call the LLM, and return the answer.

This is the chain the Streamlit app and the QA evaluation actually invoke.

Why a single chain instead of separate "stats" and "literature" chains?
-----------------------------------------------------------------------
Two reasons:

1. **The model needs both contexts to write a grounded answer.** Splitting
   them and post-merging would force a second LLM call that adds latency
   without improving quality.
2. **The prompt template already separates them** (``{stats_context}`` and
   ``{pdf_context}`` are distinct sections), which is enough structure for
   the model to keep them straight.

LCEL pattern
------------
This chain showcases an LCEL pattern that beginners often miss: how to
*pre-process* the dict that gets passed into a prompt. We use
``RunnablePassthrough.assign(...)`` to compute extra keys without losing
the original ones.

Further reading
---------------
- LCEL Cookbook (great recipes):
  https://python.langchain.com/docs/how_to/lcel_cheatsheet/
- ``RunnablePassthrough``:
  https://python.langchain.com/api_reference/core/runnables/langchain_core.runnables.passthrough.RunnablePassthrough.html
- "Build a RAG application" (LangChain tutorial):
  https://python.langchain.com/docs/tutorials/rag/
"""
from __future__ import annotations

from typing import Iterable

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnablePassthrough

from insight_forge.chains.prompts import INSIGHT_PROMPT
from insight_forge.chains.summary_chain import _llm  # reuse the same LLM factory


def format_docs(docs: Iterable[Document]) -> str:
    """Stringify a list of documents into a context block for the prompt.

    Each block is delimited by a markdown rule and prefixed with its
    ``source`` so the LLM can cite it.
    """
    # TODO(you): join the docs into a markdown-flavored string.
    # Hint:
    #   blocks = []
    #   for d in docs:
    #       src = d.metadata.get("source", "unknown")
    #       blocks.append(f"### Source: {src}\n{d.page_content}")
    #   return "\n\n---\n\n".join(blocks) or "(no relevant context found)"
    raise NotImplementedError("Implement format_docs per the docstring above.")


def build_insight_chain() -> Runnable:
    """Construct the LCEL chain.

    Expected input dict::

        {
            "question": "What's driving Widget A's growth in the South?",
            "stats_docs": [Document, ...],   # from SalesRetriever
            "pdf_docs":   [Document, ...],   # from Chroma retriever
            "history":    [BaseMessage, ...] # optional, from memory
        }

    Composition::

        passthrough.assign(stats_context=..., pdf_context=...)
            | INSIGHT_PROMPT
            | llm
            | StrOutputParser()
    """
    # TODO(you): build the chain.
    # Hint:
    #   return (
    #       RunnablePassthrough.assign(
    #           stats_context=lambda x: format_docs(x["stats_docs"]),
    #           pdf_context=lambda x:   format_docs(x["pdf_docs"]),
    #       )
    #       | INSIGHT_PROMPT
    #       | _llm()
    #       | StrOutputParser()
    #   )
    raise NotImplementedError("Implement build_insight_chain per the docstring above.")
