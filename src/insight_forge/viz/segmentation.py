"""insight_forge.viz.segmentation - demographic / segmentation charts.

Purpose
-------
Visualize the customer-segmentation output of
``sales_metrics.sales_by_demographics``.

Why a separate module from ``sales_plots``?
-------------------------------------------
The capstone problem statement specifically calls out *"Customer
demographics and segmentation"* as its own visualization category. Keeping
it in its own file makes it obvious what implements that requirement, and
encourages you to add more segmentation views (RFM, satisfaction cohorts,
etc.) without bloating sales_plots.py.

Why grouped bars instead of a sunburst or treemap?
--------------------------------------------------
With ~7 age buckets and 2 genders, grouped bars (or a single stacked bar)
are the most legible chart at this resolution. We provide both:

- :func:`age_gender_bar_figure` - grouped bars (best for comparisons).
- :func:`satisfaction_by_gender_box` - distribution comparison (box plot).

If your data has many more dimensions, a sunburst (``px.sunburst``) is the
right next step.

Further reading
---------------
- "Customer segmentation 101":
  https://www.shopify.com/blog/customer-segmentation
- Plotly grouped bars:
  https://plotly.com/python/bar-charts/#grouped-bar-chart
- Plotly box plots:
  https://plotly.com/python/box-plots/
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from insight_forge.data.sales_loader import SCHEMA
from insight_forge.retrieval import sales_metrics as M


def age_gender_bar_figure(df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of total sales by age bucket and gender."""
    # TODO(you):
    #   data = M.sales_by_demographics(df)
    #   fig = px.bar(
    #       data,
    #       x="age_bucket",
    #       y=SCHEMA.sales,
    #       color=SCHEMA.gender,
    #       barmode="group",
    #       title="Total sales by age bucket and gender",
    #   )
    #   return fig
    raise NotImplementedError(
        "Implement age_gender_bar_figure per the docstring above."
    )


def satisfaction_by_gender_box(df: pd.DataFrame) -> go.Figure:
    """Box plot of customer satisfaction split by gender.

    Reveals whether one gender's experience is systematically different.
    """
    # TODO(you):
    #   return px.box(
    #       df,
    #       x=SCHEMA.gender,
    #       y=SCHEMA.satisfaction,
    #       points="outliers",
    #       title="Customer satisfaction distribution by gender",
    #   )
    raise NotImplementedError(
        "Implement satisfaction_by_gender_box per the docstring above."
    )
