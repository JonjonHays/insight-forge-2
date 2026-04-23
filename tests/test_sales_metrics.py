"""Tests for ``insight_forge.retrieval.sales_metrics``.

Each test uses a tiny hand-built fixture DataFrame so the *expected*
numbers are obvious by inspection. This is the right pattern for testing
analytics: don't compare against a snapshot of pandas output, compare
against numbers you computed in your head.
"""
from __future__ import annotations

import pandas as pd
import pytest

from insight_forge.data.sales_loader import SCHEMA
from insight_forge.retrieval import sales_metrics as M


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------
@pytest.fixture
def tiny_df() -> pd.DataFrame:
    """4 rows, 2 products, 2 regions, 2 dates - small enough to verify by eye."""
    return pd.DataFrame(
        {
            SCHEMA.date: pd.to_datetime(
                ["2022-01-01", "2022-01-02", "2022-02-01", "2022-02-02"]
            ),
            SCHEMA.product: ["A", "B", "A", "B"],
            SCHEMA.region: ["North", "South", "North", "South"],
            SCHEMA.sales: [100, 200, 150, 250],
            SCHEMA.age: [25, 40, 30, 60],
            SCHEMA.gender: ["F", "M", "F", "M"],
            SCHEMA.satisfaction: [4.0, 3.5, 4.5, 3.0],
        }
    )


# ---------------------------------------------------------------------------
# Helper coverage (these are implemented, not TODO)
# ---------------------------------------------------------------------------
def test_age_bucket_label_boundaries():
    """Boundary check on the bucket helper - guards against off-by-one."""
    assert M._age_bucket_label(0) == "0-17"
    assert M._age_bucket_label(17) == "0-17"
    assert M._age_bucket_label(18) == "18-24"
    assert M._age_bucket_label(65) == "65-+"
    assert M._age_bucket_label(200) == "65-+"


def test_add_age_bucket_does_not_mutate_input(tiny_df):
    before = tiny_df.copy()
    out = M.add_age_bucket(tiny_df)
    pd.testing.assert_frame_equal(tiny_df, before)
    assert "age_bucket" in out.columns
    assert out["age_bucket"].tolist() == ["25-34", "35-44", "25-34", "55-64"]


# ---------------------------------------------------------------------------
# TODO functions: skipped until implemented
# ---------------------------------------------------------------------------
# Each of these tests asserts the *shape and exact values* the implementation
# should produce. They start as `xfail(strict=False)` so an unimplemented
# function gives a yellow "expected fail" rather than a red error - flip to
# `strict=True` once you've finished a function and want CI to enforce it.
# ---------------------------------------------------------------------------


@pytest.mark.xfail(reason="TODO(you): implement sales_over_time", strict=False)
def test_sales_over_time_monthly(tiny_df):
    out = M.sales_over_time(tiny_df, freq="M")
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == [SCHEMA.sales]
    # 2 month buckets: Jan 2022 = 300, Feb 2022 = 400
    assert out[SCHEMA.sales].tolist() == [300, 400]


@pytest.mark.xfail(reason="TODO(you): implement sales_by_product", strict=False)
def test_sales_by_product(tiny_df):
    out = M.sales_by_product(tiny_df)
    assert set(out.columns) == {"total_sales", "mean_sales", "n_orders"}
    # Product B totals 450, A totals 250; B should be on top.
    assert out.index.tolist() == ["B", "A"]
    assert out.loc["B", "total_sales"] == 450
    assert out.loc["A", "n_orders"] == 2


@pytest.mark.xfail(reason="TODO(you): implement sales_by_region", strict=False)
def test_sales_by_region(tiny_df):
    out = M.sales_by_region(tiny_df)
    assert out.loc["South", "total_sales"] == 450
    assert out.loc["North", "total_sales"] == 250


@pytest.mark.xfail(
    reason="TODO(you): implement sales_by_product_and_region", strict=False
)
def test_pivot_product_region(tiny_df):
    out = M.sales_by_product_and_region(tiny_df)
    # rows = products, cols = regions
    assert set(out.index) == {"A", "B"}
    assert set(out.columns) == {"North", "South"}
    assert out.loc["A", "North"] == 250
    assert out.loc["B", "South"] == 450


@pytest.mark.xfail(reason="TODO(you): implement sales_by_demographics", strict=False)
def test_sales_by_demographics(tiny_df):
    out = M.sales_by_demographics(tiny_df)
    # long form: each row = (age_bucket, gender, sales)
    assert {"age_bucket", SCHEMA.gender, SCHEMA.sales}.issubset(out.columns)
    assert out[SCHEMA.sales].sum() == 700  # 100+200+150+250


@pytest.mark.xfail(reason="TODO(you): implement basic_stats", strict=False)
def test_basic_stats(tiny_df):
    stats = M.basic_stats(tiny_df, column=SCHEMA.sales)
    assert stats["count"] == 4
    assert stats["min"] == 100
    assert stats["max"] == 250
    assert stats["mean"] == pytest.approx(175.0)
    assert stats["median"] == pytest.approx(175.0)


@pytest.mark.xfail(reason="TODO(you): implement headline_kpis", strict=False)
def test_headline_kpis(tiny_df):
    k = M.headline_kpis(tiny_df)
    assert k["total_sales"] == 700
    assert k["n_orders"] == 4
    assert k["top_product"] == "B"
    assert k["top_region"] == "South"
