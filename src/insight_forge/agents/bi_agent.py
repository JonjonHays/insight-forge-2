"""Top-level orchestration for the BI assistant.

Glues the retrievers + chain + memory into one object the UI and the eval
harness can call without thinking about plumbing.

Lifecycle
---------
::

    settings = get_settings()
    df = load_sales_data()
    sales_ret = SalesRetriever(df=df)
    pdf_ret = get_pdf_retriever()              # may raise if not ingested
    memory = build_memory()
    chain = build_insight_chain()
    agent = BIAgent(...)
    answer = agent.ask("Which region drives the most revenue?")
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable

from insight_forge.chains.insight_chain import build_insight_chain
from insight_forge.chains.memory import build_memory, load_history, save_turn
from insight_forge.data.sales_loader import load_sales_data
from insight_forge.retrieval.pdf_vectorstore import get_pdf_retriever
from insight_forge.retrieval.router import RoutedDocs, route_query
from insight_forge.retrieval.sales_retriever import SalesRetriever


logger = logging.getLogger(__name__)


@dataclass
class BIAgent:
    """Hold the wired-up pipeline for one chat session."""

    sales_retriever: BaseRetriever
    pdf_retriever: Optional[BaseRetriever]
    chain: Runnable
    memory: object  # ConversationSummaryBufferMemory

    def ask(self, question: str) -> str:
        """Run the question through the full pipeline and return text.

        Steps:
            1. Route -> retrieve.
            2. Load chat history from memory.
            3. Invoke the chain.
            4. Save the turn into memory so the next call has context.
        """
        routed = route_query(
            question,
            sales_retriever=self.sales_retriever,
            pdf_retriever=self.pdf_retriever,
        )
        history = load_history(self.memory)
        answer = self.chain.invoke(
            {
                "question": question,
                "stats_docs": routed.stats_docs,
                "pdf_docs": routed.pdf_docs,
                "history": history,
            }
        )
        save_turn(self.memory, user_input=question, ai_output=answer)
        return answer

    def routed_for(self, question: str) -> RoutedDocs:
        """Expose the routing result for debugging / UI inspection."""
        return route_query(
            question,
            sales_retriever=self.sales_retriever,
            pdf_retriever=self.pdf_retriever,
        )


def build_default_agent(*, allow_missing_pdfs: bool = False) -> BIAgent:
    """Wire up the agent from settings + the persisted Chroma store.

    Parameters
    ----------
    allow_missing_pdfs
        If ``True`` and the Chroma store doesn't exist yet, return an
        agent with ``pdf_retriever=None`` (stats-only mode). Useful for
        demos where the user hasn't run the ingestion script yet.
    """
    df = load_sales_data()
    sales_ret = SalesRetriever(df=df)

    try:
        pdf_ret: Optional[BaseRetriever] = get_pdf_retriever()
    except FileNotFoundError:
        if not allow_missing_pdfs:
            raise
        logger.warning(
            "PDF vector store not found; running in stats-only mode. "
            "Run scripts/ingest_pdfs.py to enable PDF RAG."
        )
        pdf_ret = None

    return BIAgent(
        sales_retriever=sales_ret,
        pdf_retriever=pdf_ret,
        chain=build_insight_chain(),
        memory=build_memory(),
    )
