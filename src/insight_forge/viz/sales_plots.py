"""insight_forge.viz.sales_plots - Plotly chart builders for sales data.

Purpose
-------
Each function takes a DataFrame (the validated sales frame) and returns a
``plotly.graph_objects.Figure``. The Streamlit app calls these directly
with ``st.plotly_chart(fig, use_container_width=True)``.

Why Plotly instead of Matplotlib?
---------------------------------
- **Interactive in the browser.** Hovering a bar shows the exact value;
  zooming and panning are free.
- **Streamlit-native.** ``st.plotly_chart`` is a built-in.
- **Better defaults for dashboards** than Matplotlib's static raster
  output.

Matplotlib is still fine for notebooks, and we use it in
``notebooks/01_explore_sales_data.ipynb`` to demonstrate both flavors.

Why "figure-builder functions" (no plotting side effects)?
----------------------------------------------------------
A function that *returns* a figure is unit-testable (the test asserts on
``fig.data`` and ``fig.layout``) and reusable from notebooks, the UI, or a
report writer. A function that *displays* a figure is locked to its caller.

The capstone problem statement step 7 calls for visualizations of:

- Sales trends over time
- Product performance comparisons
- Regional analysis
- Customer demographics and segmentation

We have one builder for each.

Further reading
---------------
- Plotly Python docs: https://plotly.com/python/
- ``plotly.express`` quick reference:
  https://plotly.com/python/plotly-express/
- Streamlit + Plotly:
  https://docs.streamlit.io/library/api-reference/charts/st.plotly_chart
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from insight_forge.data.sales_loader import SCHEMA
from insight_forge.retrieval import sales_metrics as M


def sales_trend_figure(df: pd.DataFrame, freq: M.TimeFreq = "M") -> go.Figure:
    """Line chart of total sales over time.

    Uses :func:`sales_metrics.sales_over_time` so the math stays in one
    place.
    """
    # TODO(you): build the figure.
    # Hint:
    #   data = M.sales_over_time(df, freq=freq).reset_index()
    #   fig = px.line(
    #       data,
    #       x=SCHEMA.date,
    #       y=SCHEMA.sales,
    #       title=f"Sales over time ({freq})",
    #       markers=True,
    #   )
    #   fig.update_layout(xaxis_title="Period", yaxis_title="Sales")
    #   return fig
    raise NotImplementedError("Implement sales_trend_figure per the docstring above.")


def product_comparison_figure(df: pd.DataFrame) -> go.Figure:
    """Bar chart of total sales per product, sorted descending."""
    # TODO(you):
    #   data = M.sales_by_product(df).reset_index()
    #   return px.bar(data, x=SCHEMA.product, y="total_sales",
    #                 title="Total sales by product")
    raise NotImplementedError(
        "Implement product_comparison_figure per the docstring above."
    )


def regional_figure(df: pd.DataFrame) -> go.Figure:
    """Bar chart of total sales per region."""
    # TODO(you): same recipe as product_comparison_figure for region.
    raise NotImplementedError("Implement regional_figure per the docstring above.")


def product_region_heatmap(df: pd.DataFrame) -> go.Figure:
    """Heatmap of product (rows) x region (cols) totals.

    A heatmap is the right choice when you want to spot 2-D patterns at a
    glance. With four products and four regions it's tiny, but it scales.
    """
    # TODO(you):
    #   pivot = M.sales_by_product_and_region(df)
    #   fig = px.imshow(pivot, text_auto=True, aspect="auto",
    #                   title="Sales: product x region")
    #   return fig
    raise NotImplementedError(
        "Implement product_region_heatmap per the docstring above."
    )
