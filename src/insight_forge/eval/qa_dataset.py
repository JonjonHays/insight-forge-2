"""insight_forge.eval.qa_dataset - hand-curated Q/A pairs for evaluation.

Purpose
-------
Define the small set of questions whose answers we *know*, so we can grade
the assistant's output with ``QAEvalChain``.

Why hand-curated instead of synthetic?
--------------------------------------
Synthetic eval sets (LLM generates the questions and answers) are great for
volume but suffer from a circularity problem: if the same model that wrote
the questions also writes the answers being graded, you mostly measure
self-consistency. A small hand-curated set is a better trustable
foundation. Once that works, you can layer synthetic generation on top.

Coverage strategy
-----------------
We mix three categories so the eval exercises both retrieval paths and
both intents the agent must handle:

1. **Numeric questions** (force the SalesRetriever to fire). Their reference
   answers can be computed exactly from the CSV; they should be reproducible.
2. **Conceptual questions** (force the PDF retriever). Reference answers
   are short statements grounded in the BI literature PDFs.
3. **Mixed questions** (need both retrievers). Reference answers reference
   both a number and a concept.

Tip
---
Keep this file under 50 entries. Tiny eval sets you understand are more
useful than huge sets you don't.

Further reading
---------------
- "Evaluation" overview:
  https://python.langchain.com/docs/concepts/evaluation/
- ``QAEvalChain`` API (legacy but required by the course spec):
  https://python.langchain.com/api_reference/langchain/evaluation/langchain.evaluation.qa.eval_chain.QAEvalChain.html
- Modern evaluator framework (good to know about):
  https://python.langchain.com/docs/how_to/string/
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


Category = Literal["numeric", "conceptual", "mixed"]


@dataclass(frozen=True)
class QAItem:
    """One graded example."""

    question: str
    reference_answer: str
    category: Category


# ---------------------------------------------------------------------------
# Curated examples
# ---------------------------------------------------------------------------
# These are intentionally short and verifiable. The reference answers for
# numeric questions are placeholders ("approximately X") because the exact
# values depend on the CSV; once you've explored the data in
# notebooks/01_explore_sales_data.ipynb, fill in the real numbers.
# ---------------------------------------------------------------------------
QA_DATASET: tuple[QAItem, ...] = (
    QAItem(
        question="Which product generates the highest total sales across all regions?",
        reference_answer=(
            "TODO(you): fill in once you've run sales_by_product. "
            "Format: 'Widget X has the highest total sales at approximately $N.'"
        ),
        category="numeric",
    ),
    QAItem(
        question="What is the median order value?",
        reference_answer=(
            "TODO(you): fill in from sales_metrics.basic_stats. "
            "Format: 'The median order value is approximately $N.'"
        ),
        category="numeric",
    ),
    QAItem(
        question="Compare total sales by region. Which region leads?",
        reference_answer=(
            "TODO(you): fill in from sales_by_region. Mention the leading "
            "region and roughly how much of the total it represents."
        ),
        category="numeric",
    ),
    QAItem(
        question="What is business intelligence and what are its main approaches?",
        reference_answer=(
            "Business intelligence (BI) is the use of data analysis tools "
            "and methodologies to support business decision-making. Common "
            "approaches include descriptive, diagnostic, predictive, and "
            "prescriptive analytics. (See BI approaches.pdf.)"
        ),
        category="conceptual",
    ),
    QAItem(
        question="Why is time-series analysis useful for sales forecasting?",
        reference_answer=(
            "Time-series analysis exploits the temporal ordering of "
            "observations to detect trend, seasonality, and cyclical "
            "patterns, which can then be projected forward to forecast "
            "future demand. (See Time-Series-Data-Prediction... and "
            "Walmarts sales data analysis.pdf.)"
        ),
        category="conceptual",
    ),
    QAItem(
        question=(
            "Which region drives the most revenue, and what BI framework "
            "would you use to investigate why?"
        ),
        reference_answer=(
            "TODO(you): fill numeric leader from sales_by_region, then "
            "name a BI framework from BI approaches.pdf (e.g. "
            "diagnostic analytics) to explain your investigation plan."
        ),
        category="mixed",
    ),
)


def by_category(category: Category) -> tuple[QAItem, ...]:
    """Filter the dataset by category - handy for partial eval runs."""
    return tuple(item for item in QA_DATASET if item.category == category)
