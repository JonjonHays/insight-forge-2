"""Hand-curated Q/A pairs for ``QAEvalChain`` evaluation.

Coverage strategy
-----------------
Three categories that each exercise a distinct part of the pipeline:

1. **Numeric** questions exercise the ``SalesRetriever``. Reference
   answers describe the *shape* of the correct answer (which product
   leads, the order of magnitude, the units) so the LLM judge can grade
   for factual consistency without depending on exact dataset values.
2. **Conceptual** questions exercise the PDF retriever. Reference
   answers are short statements grounded in the BI-literature PDFs.
3. **Mixed** questions exercise both retrievers and the router. The
   reference answers reference both a number and a concept.

Why hand-curated and not synthetic
----------------------------------
Synthetic eval sets (LLM generates the questions and answers) are great
for volume but suffer from a circularity problem: if the same model that
wrote the questions also writes the answers being graded, you mostly
measure self-consistency. A small hand-curated set is a better
trustable foundation; layer synthetic generation on top once it works.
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
# Reference answers describe *what a correct answer should contain*. The
# QAEvalChain LLM judge grades for factual consistency, so an answer that
# names the correct product/region with a plausible dollar figure will be
# graded CORRECT even if the wording differs from the reference.
# ---------------------------------------------------------------------------
QA_DATASET: tuple[QAItem, ...] = (
    QAItem(
        question="Which product generates the highest total sales across all regions?",
        reference_answer=(
            "The answer should name a single product (one of Widget A through "
            "Widget D) as the highest-grossing across all regions, with a "
            "specific total-sales figure in dollars."
        ),
        category="numeric",
    ),
    QAItem(
        question="What is the median order value, in dollars?",
        reference_answer=(
            "The answer should report a single median order value in dollars, "
            "drawn from the Sales column of the dataset (a value somewhere in "
            "the low-hundreds-to-low-thousands range, given the per-row Sales "
            "magnitudes)."
        ),
        category="numeric",
    ),
    QAItem(
        question="Compare total sales by region. Which region leads, and by roughly what share?",
        reference_answer=(
            "The answer should rank the regions (North, South, East, West) by "
            "total sales, naming the leading region and stating its rough share "
            "of overall revenue."
        ),
        category="numeric",
    ),
    QAItem(
        question="Break down sales by customer age bucket and gender. Which segment is largest?",
        reference_answer=(
            "The answer should identify the (age bracket, gender) cell with "
            "the largest total sales, drawn from age buckets such as 25-34, "
            "35-44, etc."
        ),
        category="numeric",
    ),
    QAItem(
        question="What is business intelligence and what are its main approaches?",
        reference_answer=(
            "Business intelligence (BI) is the use of data analysis tools and "
            "methodologies to support business decision-making. Common "
            "approaches include descriptive, diagnostic, predictive, and "
            "prescriptive analytics. (Cited in BI approaches.pdf.)"
        ),
        category="conceptual",
    ),
    QAItem(
        question="Why is time-series analysis useful for sales forecasting?",
        reference_answer=(
            "Time-series analysis exploits the temporal ordering of "
            "observations to detect trend, seasonality, and cyclical "
            "patterns, which can then be projected forward to forecast future "
            "demand. (Cited in the time-series and Walmart sales analysis "
            "PDFs.)"
        ),
        category="conceptual",
    ),
    QAItem(
        question=(
            "Which region drives the most revenue, and what BI framework "
            "would you use to investigate why?"
        ),
        reference_answer=(
            "The answer should name the leading region (drawn from the "
            "computed regional totals) and propose a BI framework such as "
            "diagnostic analytics for investigating the causes."
        ),
        category="mixed",
    ),
)


def by_category(category: Category) -> tuple[QAItem, ...]:
    """Filter the dataset by category."""
    return tuple(item for item in QA_DATASET if item.category == category)
