"""Pure pandas aggregations over the validated sales dataframe.

Every quantitative answer the BI assistant gives ultimately comes from one
of the functions in this module. They are deliberately:

- **Pure** (DataFrame in, DataFrame/Series/dict out, no IO, no global state)
- **Composable** (callable from the retriever, the visualizations, tests,
  and notebooks)
- **Unit-testable** (the test file builds tiny fixture DataFrames and
  asserts on the exact aggregated output)

This split between *math* and *retrieval glue* matters for two reasons:

1. **Determinism**: the numbers an LLM cites are computed by Python, not
   produced by Python's guess at what an LLM would say. The LLM only
   verbalizes what we hand it. This kills entire categories of
   hallucination.
2. **Cost**: aggregation is free. Doing it in code instead of asking the
   model to add up rows saves tokens and latency.

Coverage
--------
- Sales performance by time period
- Product and regional analysis
- Customer segmentation by demographics
- Statistical measures (median, standard deviation, mean, ...)
"""
from __future__ import annotations

from typing import Literal

import pandas as pd

from insight_forge.data.sales_loader import SCHEMA


TimeFreq = Literal["D", "W", "ME", "QE", "YE"]
"""pandas offset alias: D=daily, W=weekly, ME=month-end, QE=quarter-end, YE=year-end."""


# ---------------------------------------------------------------------------
# Sales performance by time period
# ---------------------------------------------------------------------------
def sales_over_time(df: pd.DataFrame, freq: TimeFreq = "ME") -> pd.DataFrame:
    """Total sales bucketed by ``freq``.

    Returns a DataFrame indexed by period-end timestamp with a single
    ``Sales`` column.
    """
    out = (
        df.set_index(SCHEMA.date)[[SCHEMA.sales]]
        .resample(freq)
        .sum()
    )
    return out


# ---------------------------------------------------------------------------
# Product analysis
# ---------------------------------------------------------------------------
def sales_by_product(df: pd.DataFrame) -> pd.DataFrame:
    """Total + mean sales per product, sorted descending by total.

    Returns a DataFrame with index ``Product`` and columns
    ``["total_sales", "mean_sales", "n_orders"]``.
    """
    agg = df.groupby(SCHEMA.product)[SCHEMA.sales].agg(
        total_sales="sum", mean_sales="mean", n_orders="count"
    )
    return agg.sort_values("total_sales", ascending=False)


# ---------------------------------------------------------------------------
# Regional analysis
# ---------------------------------------------------------------------------
def sales_by_region(df: pd.DataFrame) -> pd.DataFrame:
    """Total + mean sales per region, sorted descending by total."""
    agg = df.groupby(SCHEMA.region)[SCHEMA.sales].agg(
        total_sales="sum", mean_sales="mean", n_orders="count"
    )
    return agg.sort_values("total_sales", ascending=False)


def sales_by_product_and_region(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot table: rows = Product, cols = Region, values = total Sales."""
    return pd.pivot_table(
        df,
        index=SCHEMA.product,
        columns=SCHEMA.region,
        values=SCHEMA.sales,
        aggfunc="sum",
        fill_value=0,
    )


# ---------------------------------------------------------------------------
# Customer segmentation
# ---------------------------------------------------------------------------
AGE_BUCKETS = [(0, 17), (18, 24), (25, 34), (35, 44), (45, 54), (55, 64), (65, 200)]
"""Standard marketing age brackets."""


def _age_bucket_label(age: int) -> str:
    for lo, hi in AGE_BUCKETS:
        if lo <= age <= hi:
            return f"{lo}-{hi if hi < 100 else '+'}"
    return "unknown"


def add_age_bucket(df: pd.DataFrame, col: str = "age_bucket") -> pd.DataFrame:
    """Return a copy of ``df`` with an extra categorical age-bucket column."""
    out = df.copy()
    out[col] = out[SCHEMA.age].map(_age_bucket_label)
    return out


def sales_by_demographics(df: pd.DataFrame) -> pd.DataFrame:
    """Total sales by ``(age bucket, gender)``.

    Returns a long-form DataFrame with columns
    ``[age_bucket, Customer_Gender, Sales]``.
    """
    bucketed = add_age_bucket(df)
    grouped = (
        bucketed.groupby(["age_bucket", SCHEMA.gender])[SCHEMA.sales]
        .sum()
        .reset_index()
    )
    return grouped


# ---------------------------------------------------------------------------
# Statistical measures
# ---------------------------------------------------------------------------
def basic_stats(df: pd.DataFrame, column: str = SCHEMA.sales) -> dict[str, float]:
    """Return summary statistics for ``column``."""
    series = df[column]
    return {
        "count": int(series.count()),
        "mean": float(series.mean()),
        "median": float(series.median()),
        "std": float(series.std()),
        "min": float(series.min()),
        "max": float(series.max()),
    }


# ---------------------------------------------------------------------------
# Headline numbers (used by the dashboard summary card)
# ---------------------------------------------------------------------------
def headline_kpis(df: pd.DataFrame) -> dict[str, float | str | int]:
    """Single-number summaries for the dashboard top strip."""
    by_product = sales_by_product(df)
    by_region = sales_by_region(df)
    return {
        "total_sales": int(df[SCHEMA.sales].sum()),
        "avg_order_value": float(df[SCHEMA.sales].mean()),
        "n_orders": int(len(df)),
        "top_product": by_product.index[0] if len(by_product) else "",
        "top_region": by_region.index[0] if len(by_region) else "",
        "avg_satisfaction": float(df[SCHEMA.satisfaction].mean()),
    }
