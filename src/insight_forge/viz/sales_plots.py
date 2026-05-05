"""Plotly chart builders for sales data.

Each function takes the validated sales DataFrame and returns a
``plotly.graph_objects.Figure``. The Streamlit app calls these directly
with ``st.plotly_chart(fig, use_container_width=True)``.

Why Plotly
----------
- Interactive in the browser (hover, zoom, pan).
- Streamlit-native (``st.plotly_chart``).
- Better defaults for dashboards than Matplotlib's static raster output.

Why figure-builder functions (no plotting side effects)
-------------------------------------------------------
A function that *returns* a figure is unit-testable (the test asserts on
``fig.data`` and ``fig.layout``) and reusable from notebooks, the UI, or
a report writer. A function that *displays* a figure is locked to its
caller.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from insight_forge.data.sales_loader import SCHEMA
from insight_forge.retrieval import sales_metrics as M


def sales_trend_figure(df: pd.DataFrame, freq: M.TimeFreq = "ME") -> go.Figure:
    """Line chart of total sales over time."""
    data = M.sales_over_time(df, freq=freq).reset_index()
    fig = px.line(
        data,
        x=SCHEMA.date,
        y=SCHEMA.sales,
        title=f"Sales over time ({freq})",
        markers=True,
    )
    fig.update_layout(xaxis_title="Period", yaxis_title="Sales")
    return fig


def product_comparison_figure(df: pd.DataFrame) -> go.Figure:
    """Bar chart of total sales per product, sorted descending."""
    data = M.sales_by_product(df).reset_index()
    fig = px.bar(
        data,
        x=SCHEMA.product,
        y="total_sales",
        title="Total sales by product",
    )
    fig.update_layout(xaxis_title="Product", yaxis_title="Total sales")
    return fig


def regional_figure(df: pd.DataFrame) -> go.Figure:
    """Bar chart of total sales per region."""
    data = M.sales_by_region(df).reset_index()
    fig = px.bar(
        data,
        x=SCHEMA.region,
        y="total_sales",
        title="Total sales by region",
    )
    fig.update_layout(xaxis_title="Region", yaxis_title="Total sales")
    return fig


def product_region_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap of product (rows) x region (cols) totals."""
    pivot = M.sales_by_product_and_region(df)
    fig = px.imshow(
        pivot,
        text_auto=True,
        aspect="auto",
        title="Sales: product x region",
    )
    fig.update_layout(xaxis_title="Region", yaxis_title="Product")
    return fig
