"""Hand-curated Q/A pairs for ``QAEvalChain`` evaluation.

Coverage strategy
-----------------
Three categories that each exercise a distinct part of the pipeline:

1. **Numeric** questions exercise the ``SalesRetriever``. Reference answers
   embed **computed ground truth** from ``sales_data.csv`` (via the same
   loader and metrics as production) so the LLM judge compares the student's
   numbers to authoritative figures, not to vague rubric prose.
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


def _build_qa_dataset() -> tuple[QAItem, ...]:
    """Assemble examples; numeric ``reference_answer`` values match the CSV."""
    from insight_forge.data.sales_loader import SCHEMA, load_sales_data
    from insight_forge.retrieval import sales_metrics as M

    df = load_sales_data()

    by_prod = M.sales_by_product(df)
    top_product = str(by_prod.index[0])
    top_product_total = float(by_prod.iloc[0]["total_sales"])

    median_sales = float(M.basic_stats(df)["median"])

    by_reg = M.sales_by_region(df)
    regions_ranked = ", ".join(str(x) for x in by_reg.index)
    lead_region = str(by_reg.index[0])
    total_rev = float(df[SCHEMA.sales].sum())
    lead_share = float(by_reg.iloc[0]["total_sales"] / total_rev)

    demo = M.sales_by_demographics(df)
    top_demo = demo.loc[demo[SCHEMA.sales].idxmax()]
    age_b = str(top_demo["age_bucket"])
    gender = str(top_demo[SCHEMA.gender])
    demo_sales = float(top_demo[SCHEMA.sales])

    return (
        QAItem(
            question="Which product generates the highest total sales across all regions?",
            reference_answer=(
                f"Ground truth from the CSV: {top_product} has the highest total "
                f"sales, about ${top_product_total:,.0f} across all regions. "
                "A correct student answer names this product and a compatible total."
            ),
            category="numeric",
        ),
        QAItem(
            question="What is the median order value, in dollars?",
            reference_answer=(
                f"Ground truth from the CSV (median of the Sales column): "
                f"${median_sales:,.2f}. Answers within about $1.00 due to rounding "
                "or formatting still count as correct."
            ),
            category="numeric",
        ),
        QAItem(
            question=(
                "Compare total sales by region. Which region leads, and by "
                "roughly what share?"
            ),
            reference_answer=(
                f"Ground truth from the CSV: regions by descending total sales are "
                f"{regions_ranked}. {lead_region} leads with about {lead_share:.0%} "
                f"of all sales (${total_rev:,.0f} total). Share within a few "
                "percentage points is acceptable."
            ),
            category="numeric",
        ),
        QAItem(
            question=(
                "Break down sales by customer age bucket and gender. "
                "Which segment is largest?"
            ),
            reference_answer=(
                f"Ground truth from the CSV: largest total sales are in the "
                f"{age_b} / {gender} segment, about ${demo_sales:,.0f}. "
                "Minor label variants for buckets are acceptable if they identify "
                "the same segment."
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
                f"Ground truth from the CSV: {lead_region} drives the most revenue. "
                "For causes/why, answers proposing diagnostic analytics (or an "
                "equivalent diagnostic BI lens) are correct."
            ),
            category="mixed",
        ),
    )


QA_DATASET: tuple[QAItem, ...] = _build_qa_dataset()


def by_category(category: Category) -> tuple[QAItem, ...]:
    """Filter the dataset by category."""
    return tuple(item for item in QA_DATASET if item.category == category)
