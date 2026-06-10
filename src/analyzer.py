"""
analyzer.py
===========
DataAnalyzer class — computes statistics and aggregations using the
schema-detected column names so it works with any housing dataset.

Author: House Prices Analyzer Project
"""

import pandas as pd
import numpy as np


class DataAnalyzer:
    """
    Performs statistical analysis using detected schema column names.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame from DataPreprocessor.run().
    schema : dict
        Column-concept mapping from DataLoader.schema.
    """

    def __init__(self, df: pd.DataFrame, schema: dict | None = None):
        self.df: pd.DataFrame = df
        self.schema: dict = schema or {}

        # Convenience shortcuts resolved once
        self.price_col        = self.schema.get("price")
        self.area_col         = self.schema.get("area")
        self.quality_col      = self.schema.get("quality")
        self.style_col        = self.schema.get("style")
        self.neighborhood_col = self.schema.get("neighborhood")
        self.year_built_col   = self.schema.get("year_built")
        self.bedrooms_col     = self.schema.get("bedrooms")

    # ------------------------------------------------------------------
    # Descriptive statistics
    # ------------------------------------------------------------------

    def get_summary_stats(self) -> pd.DataFrame:
        """Return a summary statistics table for all numeric columns."""
        numeric_df = self.df.select_dtypes(include=[np.number])
        stats = numeric_df.describe().T
        stats.insert(2, "median", numeric_df.median())
        stats = stats[["count", "mean", "median", "std", "min", "25%", "75%", "max"]]
        return stats.round(2)

    def get_price_stats(self) -> dict:
        """Return quick sale-price stats for the home panel cards."""
        if not self.price_col or self.price_col not in self.df.columns:
            return {"Status": "No price column detected"}
        sp = self.df[self.price_col]
        return {
            "Total Properties": f"{len(self.df):,}",
            "Min Price":        f"${sp.min():,.0f}",
            "Max Price":        f"${sp.max():,.0f}",
            "Mean Price":       f"${sp.mean():,.0f}",
            "Median Price":     f"${sp.median():,.0f}",
            "Std Deviation":    f"${sp.std():,.0f}",
        }

    # ------------------------------------------------------------------
    # Correlation
    # ------------------------------------------------------------------

    def get_top_correlations(self, n: int = 12) -> pd.Series:
        """Return top-n features most correlated with the price column."""
        if not self.price_col or self.price_col not in self.df.columns:
            return pd.Series(dtype=float)
        numeric_df = self.df.select_dtypes(include=[np.number])
        corr = numeric_df.corr()[self.price_col].drop(self.price_col, errors="ignore")
        return corr.abs().sort_values(ascending=False).head(n)

    def get_correlation_matrix(self, top_n: int = 12) -> pd.DataFrame:
        """Correlation matrix for top-n SalePrice-correlated columns."""
        top_cols = self.get_top_correlations(n=top_n - 1).index.tolist()
        price_col = self.price_col or ""
        cols = [price_col] + [c for c in top_cols if c != price_col]
        cols = [c for c in cols if c in self.df.columns]
        return self.df[cols].corr().round(3)

    # ------------------------------------------------------------------
    # Group aggregations  (auto-adapt to available columns)
    # ------------------------------------------------------------------

    def _group_avg_price(self, group_col: str | None) -> pd.DataFrame:
        """Generic: average price grouped by *group_col*."""
        if (
            not group_col
            or group_col not in self.df.columns
            or not self.price_col
            or self.price_col not in self.df.columns
        ):
            return pd.DataFrame()
        result = (
            self.df.groupby(group_col)[self.price_col]
            .mean()
            .sort_values(ascending=False)
            .reset_index()
        )
        result.columns = [group_col, "AvgPrice"]
        return result

    def avg_price_by_group(self) -> tuple[pd.DataFrame, str]:
        """
        Returns (DataFrame, group_col_name) using the best available grouping:
        Neighborhood > furnishingstatus > bedrooms > stories
        """
        for col in [
            self.neighborhood_col,
            self.style_col,
            self.bedrooms_col,
            self.quality_col,
        ]:
            df = self._group_avg_price(col)
            if not df.empty:
                return df, col
        return pd.DataFrame(), ""

    def avg_price_by_year_or_quality(self) -> tuple[pd.DataFrame, str]:
        """
        Line-chart data: avg price by year_built if available,
        else by bedrooms, else by quality.
        """
        for col in [self.year_built_col, self.bedrooms_col, self.quality_col]:
            df = self._group_avg_price(col)
            if not df.empty:
                df = df.rename(columns={col: col, "AvgPrice": "AvgPrice"})
                df_sorted = df.sort_values(col)
                return df_sorted, col
        return pd.DataFrame(), ""

    def price_by_quality(self) -> pd.DataFrame:
        """Box-plot data: price grouped by quality/stories/bedrooms."""
        col = self.quality_col
        if (
            not col
            or col not in self.df.columns
            or not self.price_col
            or self.price_col not in self.df.columns
        ):
            return pd.DataFrame()
        return self.df[[col, self.price_col]].sort_values(col)

    def style_distribution(self) -> pd.Series:
        """Pie chart: value counts for style/furnishing column."""
        col = self.style_col
        if not col or col not in self.df.columns:
            return pd.Series(dtype=int)
        return self.df[col].value_counts()

    def avg_price_per_sqft_by_group(self) -> tuple[pd.DataFrame, str]:
        """Bar chart: avg PricePerSqFt grouped by style/neighborhood."""
        if "PricePerSqFt" not in self.df.columns:
            return pd.DataFrame(), ""
        for col in [self.neighborhood_col, self.style_col, self.bedrooms_col]:
            if col and col in self.df.columns:
                result = (
                    self.df.groupby(col)["PricePerSqFt"]
                    .mean()
                    .sort_values(ascending=False)
                    .reset_index()
                )
                result.columns = [col, "AvgPricePerSqFt"]
                return result, col
        return pd.DataFrame(), ""

    # ------------------------------------------------------------------
    # Filter
    # ------------------------------------------------------------------

    def get_filtered_df(
        self,
        min_price: float | None = None,
        max_price: float | None = None,
        group_value: str | None = None,
        group_col: str | None = None,
    ) -> pd.DataFrame:
        df = self.df.copy()
        if self.price_col and self.price_col in df.columns:
            if min_price is not None:
                df = df[df[self.price_col] >= min_price]
            if max_price is not None:
                df = df[df[self.price_col] <= max_price]
        if group_value and group_value != "All" and group_col and group_col in df.columns:
            df = df[df[group_col] == group_value]
        return df

    def get_group_values(self) -> tuple[list[str], str]:
        """Return (sorted unique values, col_name) for the best categorical column."""
        for col in [self.neighborhood_col, self.style_col]:
            if col and col in self.df.columns:
                vals = sorted(self.df[col].dropna().astype(str).unique().tolist())
                return vals, col
        return [], ""

    def __repr__(self) -> str:
        return (
            f"DataAnalyzer(rows={len(self.df)}, "
            f"price_col={self.price_col}, area_col={self.area_col})"
        )
