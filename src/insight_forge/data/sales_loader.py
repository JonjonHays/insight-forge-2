"""insight_forge.data.sales_loader - typed loader for sales_data.csv.

Purpose
-------
Read ``data/raw/sales_data.csv`` into a validated ``pandas.DataFrame``.

The capstone problem statement says: *"Focus on analyzing and extracting
insights from pre-prepared data, rather than on data cleaning."* So this
module does **not** clean the data; it only:

1. Loads the CSV.
2. Coerces dtypes (date parsing, numeric types).
3. **Validates the schema**: checks the columns, rejects missing required
   ones, and raises a clear error otherwise.

Why a validation step at all if we're not cleaning?
---------------------------------------------------
Downstream code (the metrics functions, the retriever, the visualizations)
all assume specific column names and types. By failing fast here with a
descriptive error, every other module can trust the DataFrame's shape and
skip its own defensive checks. This is the *parse-don't-validate* pattern
applied to dataframes.

Why not pandera or great_expectations?
--------------------------------------
Either would work, but they add a dependency. For a 7-column dataset a
hand-rolled check is clearer to learners and keeps the install slim. The
docstring of :func:`SalesSchema` lists the equivalent pandera schema for
reference.

Further reading
---------------
- pandas read_csv:
  https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html
- "Parse, don't validate":
  https://lexi-lambda.github.io/blog/2019/11/05/parse-don-t-validate/
- pandera (alternative we *didn't* use):
  https://pandera.readthedocs.io/
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import pandas as pd

from insight_forge.config import get_settings


@dataclass(frozen=True)
class SalesSchema:
    """The expected schema for sales_data.csv.

    Equivalent pandera schema (for reference, not used at runtime)::

        DataFrameSchema({
            "Date": Column(pd.DatetimeTZDtype | "datetime64[ns]"),
            "Product": Column(str),
            "Region": Column(str),
            "Sales": Column(int),
            "Customer_Age": Column(int),
            "Customer_Gender": Column(str),
            "Customer_Satisfaction": Column(float),
        })
    """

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
    """Raised when ``sales_data.csv`` doesn't match :class:`SalesSchema`."""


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
        coerced to numeric dtypes.

    Raises
    ------
    FileNotFoundError
        If the CSV is missing from ``data/raw/``.
    SalesSchemaError
        If columns are missing or dtypes can't be coerced.
    """
    csv_path = path or get_settings().sales_csv_path
    if not csv_path.exists():
        raise FileNotFoundError(
            f"sales_data.csv not found at {csv_path}. "
            "Did you copy the course's Datasets_New/ contents into data/raw/?"
        )

    # TODO(you): read the CSV with pandas.
    # Hint:
    #   df = pd.read_csv(csv_path, parse_dates=[SCHEMA.date])
    # Then:
    #   1. Validate columns by calling _validate_columns(df).
    #   2. Coerce dtypes (Sales -> int, Customer_Age -> int,
    #      Customer_Satisfaction -> float). Use df.astype({...}).
    #   3. Sort by Date so downstream time-series code is monotonic.
    #   4. Return the cleaned DataFrame.
    raise NotImplementedError("Implement load_sales_data per the docstring above.")


def _validate_columns(df: pd.DataFrame, schema: SalesSchema = SCHEMA) -> None:
    """Raise :class:`SalesSchemaError` if any required column is missing."""
    missing = [c for c in schema.required() if c not in df.columns]
    if missing:
        raise SalesSchemaError(
            f"sales_data.csv is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )


def date_range(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return ``(min_date, max_date)``. Useful for UI summaries.

    A tiny helper, but encapsulating it here keeps callers from re-importing
    the column name constant.
    """
    return df[SCHEMA.date].min(), df[SCHEMA.date].max()


def unique_values(df: pd.DataFrame, columns: Iterable[str]) -> dict[str, list]:
    """Return a dict of column -> sorted unique values.

    Used to populate dropdowns in the Streamlit sidebar.
    """
    return {c: sorted(df[c].dropna().unique().tolist()) for c in columns}
