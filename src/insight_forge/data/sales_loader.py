"""Typed loader for ``sales_data.csv``.

The dataset is treated as pre-prepared, so this module does not clean it.
It only:

1. Loads the CSV.
2. Coerces dtypes (date parsing, numeric types).
3. Validates the schema and raises a clear error if columns are missing.

Why a validation step at all
----------------------------
Every downstream module (the metrics functions, the retriever, the
visualizations) assumes specific column names and types. Failing fast here
with a descriptive error means the rest of the package can trust the
DataFrame's shape and skip its own defensive checks (the
*parse-don't-validate* pattern applied to dataframes).

References
----------
- pandas read_csv:
  https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html
- Parse, don't validate:
  https://lexi-lambda.github.io/blog/2019/11/05/parse-don-t-validate/
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from insight_forge.config import get_settings


@dataclass(frozen=True)
class SalesSchema:
    """The expected schema for ``sales_data.csv``."""

    date: str = "Date"
    product: str = "Product"
    region: str = "Region"
    sales: str = "Sales"
    age: str = "Customer_Age"
    gender: str = "Customer_Gender"
    satisfaction: str = "Customer_Satisfaction"

    def required(self) -> tuple[str, ...]:
        """Tuple of every column we expect, in canonical order."""
        return (
            self.date,
            self.product,
            self.region,
            self.sales,
            self.age,
            self.gender,
            self.satisfaction,
        )


SCHEMA = SalesSchema()


class SalesSchemaError(ValueError):
    """Raised when ``sales_data.csv`` does not match :class:`SalesSchema`."""


def load_sales_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Load and validate the sales CSV.

    Parameters
    ----------
    path
        Override path for tests. Defaults to ``Settings.sales_csv_path``.

    Returns
    -------
    pandas.DataFrame
        With ``Date`` parsed as ``datetime64[ns]`` and numeric columns
        coerced to numeric dtypes, sorted by date.

    Raises
    ------
    FileNotFoundError
        If the CSV is missing from ``data/raw/``.
    SalesSchemaError
        If columns are missing or dtypes can't be coerced.
    """
    csv_path = path or get_settings().sales_csv_path
    if not csv_path.exists():
        raise FileNotFoundError(f"sales_data.csv not found at {csv_path}.")

    df = pd.read_csv(csv_path, parse_dates=[SCHEMA.date])
    _validate_columns(df)
    df = df.astype(
        {SCHEMA.sales: int, SCHEMA.age: int, SCHEMA.satisfaction: float}
    )
    df = df.sort_values(by=SCHEMA.date).reset_index(drop=True)
    return df


def _validate_columns(df: pd.DataFrame, schema: SalesSchema = SCHEMA) -> None:
    """Raise :class:`SalesSchemaError` if any required column is missing."""
    missing = [c for c in schema.required() if c not in df.columns]
    if missing:
        raise SalesSchemaError(
            f"sales_data.csv is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )


def date_range(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return ``(min_date, max_date)`` for the dataset."""
    return df[SCHEMA.date].min(), df[SCHEMA.date].max()


def unique_values(df: pd.DataFrame, columns: Iterable[str]) -> dict[str, list]:
    """Return a dict of column -> sorted unique values."""
    return {c: sorted(df[c].dropna().unique().tolist()) for c in columns}
