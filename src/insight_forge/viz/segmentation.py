"""Demographic / segmentation chart builders.

Visualizes the customer-segmentation output of
:func:`insight_forge.retrieval.sales_metrics.sales_by_demographics`.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from insight_forge.data.sales_loader import SCHEMA
from insight_forge.retrieval import sales_metrics as M


def age_gender_bar_figure(df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of total sales by age bucket and gender."""
    data = M.sales_by_demographics(df)
    fig = px.bar(
        data,
        x="age_bucket",
        y=SCHEMA.sales,
        color=SCHEMA.gender,
        barmode="group",
        title="Total sales by age bucket and gender",
    )
    fig.update_layout(xaxis_title="Age bucket", yaxis_title="Total sales")
    return fig


def satisfaction_by_gender_box(df: pd.DataFrame) -> go.Figure:
    """Box plot of customer satisfaction split by gender."""
    fig = px.box(
        df,
        x=SCHEMA.gender,
        y=SCHEMA.satisfaction,
        points="outliers",
        title="Customer satisfaction distribution by gender",
    )
    fig.update_layout(xaxis_title="Gender", yaxis_title="Satisfaction")
    return fig
