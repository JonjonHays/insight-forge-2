"""insight_forge.retrieval.sales_metrics - pure pandas aggregations.

Purpose
-------
Every quantitative answer the BI assistant gives ultimately comes from one
of the functions in this module. They are deliberately:

- **Pure** (DataFrame in, DataFrame/Series/dict out, no IO, no global state)
- **Composable** (callable from the retriever, the visualizations, tests, and
  notebooks)
- **Unit-testable** (the test file builds tiny fixture DataFrames and
  asserts on the exact aggregated output)

This split between *math* and *retrieval glue* matters for two reasons:

1. **Determinism.** The numbers an LLM cites are computed by Python, not
   produced by Python's *guess at* what an LLM would say. The LLM only
   verbalizes what we hand it. This kills entire categories of hallucination.
2. **Cost.** Aggregation is free. Doing it in code instead of asking the
   model to add up rows saves tokens and latency.

What the capstone asks for
--------------------------
Step 3 of the problem statement requires:

- Sales performance by time period
- Product and regional analysis
- Customer segmentation by demographics
- Statistical measures (e.g., median, standard deviation)

Each of those maps to a function below.

Further reading
---------------
- pandas groupby:
  https://pandas.pydata.org/docs/user_guide/groupby.html
- pandas resample (for time bucketing):
  https://pandas.pydata.org/docs/user_guide/timeseries.html#resampling
- "Modern Pandas" (Tom Augspurger):
  https://tomaugspurger.net/posts/modern-1-intro/
- Interpretation of the numbers themselves: see
  ``data/raw/PDF Folder/BI approaches.pdf`` and
  ``Walmarts sales data analysis.pdf``.
"""
from __future__ import annotations

from typing import Literal

import pandas as pd

from insight_forge.data.sales_loader import SCHEMA


# ---------------------------------------------------------------------------
# Type aliases for readability
# ---------------------------------------------------------------------------
TimeFreq = Literal["D", "W", "M", "Q", "Y"]
"""pandas offset alias: D=daily, W=weekly, M=month-end, Q=quarter, Y=year."""


# ---------------------------------------------------------------------------
# Sales performance by time period
# ---------------------------------------------------------------------------
def sales_over_time(df: pd.DataFrame, freq: TimeFreq = "M") -> pd.DataFrame:
    """Total sales bucketed by ``freq``.

    Returns a DataFrame indexed by period-end timestamp with a single
    ``Sales`` column. The chart in ``viz/sales_plots.py`` consumes this
    directly.

    Parameters
    ----------
    df
        Validated sales dataframe (see ``data/sales_loader.py``).
    freq
        pandas offset alias; ``"M"`` (month) is the default because the
        course's data spans ~7 years - daily would be noisy, yearly too
        coarse.
    """
    # TODO(you): bucket the rows by `freq` and sum Sales.
    # Hint:
    #   return (df.set_index(SCHEMA.date)[[SCHEMA.sales]]
    #             .resample(freq).sum())
    # If you want both sum and count, add an .agg({...}) instead of .sum().
    raise NotImplementedError("Implement sales_over_time per the docstring above.")


# ---------------------------------------------------------------------------
# Product analysis
# ---------------------------------------------------------------------------
def sales_by_product(df: pd.DataFrame) -> pd.DataFrame:
    """Total + mean sales per product, sorted descending by total.

    Returns a DataFrame with index ``Product`` and columns
    ``["total_sales", "mean_sales", "n_orders"]``.
    """
    # TODO(you): groupby Product and aggregate.
    # Hint:
    #   agg = df.groupby(SCHEMA.product)[SCHEMA.sales].agg(
    #       total_sales="sum", mean_sales="mean", n_orders="count"
    #   )
    #   return agg.sort_values("total_sales", ascending=False)
    raise NotImplementedError("Implement sales_by_product per the docstring above.")


# ---------------------------------------------------------------------------
# Regional analysis
# ---------------------------------------------------------------------------
def sales_by_region(df: pd.DataFrame) -> pd.DataFrame:
    """Total + mean sales per region.

    Same shape as :func:`sales_by_product` but indexed by ``Region``.
    """
    # TODO(you): same recipe as sales_by_product, swapping Product for Region.
    raise NotImplementedError("Implement sales_by_region per the docstring above.")


def sales_by_product_and_region(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot table: rows = Product, cols = Region, values = total Sales.

    Useful for spotting "Widget A is huge in the South but flat in the North"
    style insights.
    """
    # TODO(you): use pd.pivot_table.
    # Hint:
    #   return pd.pivot_table(df, index=SCHEMA.product, columns=SCHEMA.region,
    #                         values=SCHEMA.sales, aggfunc="sum", fill_value=0)
    raise NotImplementedError(
        "Implement sales_by_product_and_region per the docstring above."
    )


# ---------------------------------------------------------------------------
# Customer segmentation
# ---------------------------------------------------------------------------
AGE_BUCKETS = [(0, 17), (18, 24), (25, 34), (35, 44), (45, 54), (55, 64), (65, 200)]
"""Standard marketing age brackets. Edit here if the course expects others."""


def _age_bucket_label(age: int) -> str:
    for lo, hi in AGE_BUCKETS:
        if lo <= age <= hi:
            return f"{lo}-{hi if hi < 100 else '+'}"
    return "unknown"


def add_age_bucket(df: pd.DataFrame, col: str = "age_bucket") -> pd.DataFrame:
    """Return a copy of ``df`` with an extra categorical age-bucket column.

    Bucketing turns a continuous variable into something you can groupby.
    """
    out = df.copy()
    out[col] = out[SCHEMA.age].map(_age_bucket_label)
    return out


def sales_by_demographics(df: pd.DataFrame) -> pd.DataFrame:
    """Total sales by (age bucket x gender).

    Returns a long-form DataFrame so plotly can pivot it however the chart
    needs.
    """
    # TODO(you):
    #   1. Call add_age_bucket(df) so you have an age_bucket column.
    #   2. Group by [age_bucket, gender] and sum Sales.
    #   3. reset_index() so the result is long-form.
    raise NotImplementedError(
        "Implement sales_by_demographics per the docstring above."
    )


# ---------------------------------------------------------------------------
# Statistical measures
# ---------------------------------------------------------------------------
def basic_stats(df: pd.DataFrame, column: str = SCHEMA.sales) -> dict[str, float]:
    """Return a dict of summary statistics for ``column``.

    The keys mirror what the problem statement names: median, std, plus
    a few free extras (mean, min, max, count).
    """
    # TODO(you):
    #   series = df[column]
    #   return {
    #       "count": int(series.count()),
    #       "mean":   float(series.mean()),
    #       "median": float(series.median()),
    #       "std":    float(series.std()),
    #       "min":    float(series.min()),
    #       "max":    float(series.max()),
    #   }
    raise NotImplementedError("Implement basic_stats per the docstring above.")


# ---------------------------------------------------------------------------
# Headline numbers (used by the dashboard summary card)
# ---------------------------------------------------------------------------
def headline_kpis(df: pd.DataFrame) -> dict[str, float | str]:
    """Single-number summaries for the dashboard top strip.

    Returns:
        ``total_sales``, ``avg_order_value``, ``n_orders``,
        ``top_product``, ``top_region``, ``avg_satisfaction``.
    """
    # TODO(you): compute each KPI. Bonus: format big numbers with thousands
    # separators in the UI layer, NOT here - this function should return raw
    # numbers so the same dict is unit-testable.
    raise NotImplementedError("Implement headline_kpis per the docstring above.")
