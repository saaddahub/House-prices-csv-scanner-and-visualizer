"""
preprocessor.py
===============
DataPreprocessor class — cleans and transforms any Housing Prices DataFrame,
working with the schema dict supplied by DataLoader so it handles both
the Kaggle competition dataset and the yasserh Housing Prices dataset.

Author: House Prices Analyzer Project
"""

import pandas as pd
import numpy as np


# Binary yes/no columns present in the yasserh dataset
YES_NO_COLS = [
    "mainroad", "guestroom", "basement",
    "hotwaterheating", "airconditioning", "prefarea",
]


class DataPreprocessor:
    """
    Cleans and transforms a raw Housing Prices DataFrame.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Raw DataFrame from DataLoader.load().
    schema : dict
        Column-concept mapping from DataLoader.schema.
    """

    def __init__(self, raw_df: pd.DataFrame, schema: dict | None = None):
        self._raw_df: pd.DataFrame = raw_df.copy()
        self.schema: dict = schema or {}
        self._clean_df: pd.DataFrame | None = None
        self.log: list[str] = []

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self) -> pd.DataFrame:
        """Execute all preprocessing steps and return the cleaned DataFrame."""
        self.log = []
        df = self._raw_df.copy()

        df = self._remove_duplicates(df)
        df = self._convert_data_types(df)
        df = self._encode_binary_columns(df)
        df = self._handle_missing_values(df)
        df = self._filter_outliers(df)
        df = self._engineer_features(df)

        self._clean_df = df
        self.log.append(
            f"\n[DONE] Preprocessing complete -- "
            f"{len(df)} rows x {len(df.columns)} columns."
        )
        return df

    def get_clean_df(self) -> pd.DataFrame:
        if self._clean_df is None:
            raise RuntimeError("Call run() first.")
        return self._clean_df

    def get_missing_summary(self) -> pd.DataFrame:
        """Missing-value counts/percentages for the *raw* dataset."""
        total = len(self._raw_df)
        missing = self._raw_df.isnull().sum()
        pct = (missing / total * 100).round(2)
        summary = pd.DataFrame({"Missing Count": missing, "Missing %": pct})
        return summary[summary["Missing Count"] > 0].sort_values(
            "Missing Count", ascending=False
        )

    def get_log_text(self) -> str:
        return "\n".join(self.log)

    # ------------------------------------------------------------------
    # Private steps
    # ------------------------------------------------------------------

    def _remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        before = len(df)
        df = df.drop_duplicates()
        removed = before - len(df)
        self.log.append(
            f"[Duplicates] Removed {removed} duplicate row(s). "
            f"Rows remaining: {len(df)}."
        )
        return df

    def _convert_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert all clearly-numeric columns to the correct dtype."""
        # Columns we know are numeric across both datasets
        known_numeric = [
            "SalePrice", "price", "GrLivArea", "area",
            "LotArea", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF",
            "GarageArea", "OverallQual", "OverallCond",
            "YearBuilt", "YrSold", "MoSold",
            "BedroomAbvGr", "bedrooms", "bathrooms", "stories",
            "TotRmsAbvGrd", "Fireplaces", "parking",
        ]
        converted = []
        for col in known_numeric:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                converted.append(col)
        self.log.append(
            f"[Type Conversion] Confirmed {len(converted)} numeric column(s): "
            f"{', '.join(converted[:6])}{'…' if len(converted) > 6 else ''}."
        )
        return df

    def _encode_binary_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode yes/no columns as 1/0 integers."""
        encoded = []
        for col in YES_NO_COLS:
            if col in df.columns:
                df[col] = df[col].map({"yes": 1, "no": 0}).fillna(
                    df[col].map({"yes": 1, "no": 0}).median()
                )
                encoded.append(col)
        if encoded:
            self.log.append(
                f"[Encoding] Converted {len(encoded)} yes/no column(s) to 0/1: "
                f"{', '.join(encoded)}."
            )
        else:
            self.log.append("[Encoding] No yes/no columns detected -- skipped.")
        return df

    def _handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill numeric NaNs with median; categorical with mode."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        cat_cols     = df.select_dtypes(include=["object"]).columns

        numeric_filled = 0
        for col in numeric_cols:
            n = df[col].isnull().sum()
            if n > 0:
                df[col] = df[col].fillna(df[col].median())
                numeric_filled += n

        cat_filled = 0
        for col in cat_cols:
            n = df[col].isnull().sum()
            if n > 0:
                mode_val = df[col].mode()
                if not mode_val.empty:
                    df[col] = df[col].fillna(mode_val[0])
                    cat_filled += n

        self.log.append(
            f"[Missing Values] Filled {numeric_filled} numeric NaN(s) with median, "
            f"{cat_filled} categorical NaN(s) with mode."
        )
        return df

    def _filter_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove extreme price outliers using the 1st–99th percentile range."""
        price_col = self.schema.get("price")
        if not price_col or price_col not in df.columns:
            self.log.append("[Outliers] Price column not found -- skipped.")
            return df

        before = len(df)
        q1 = df[price_col].quantile(0.01)
        q3 = df[price_col].quantile(0.99)
        df = df[(df[price_col] >= q1) & (df[price_col] <= q3)]
        removed = before - len(df)
        self.log.append(
            f"[Outliers] Removed {removed} extreme price row(s) "
            f"(1st-99th pct range: ${q1:,.0f} - ${q3:,.0f})."
        )
        return df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create derived columns."""
        added = []
        price_col = self.schema.get("price")
        area_col  = self.schema.get("area")
        year_built = self.schema.get("year_built")
        year_sold  = self.schema.get("year_sold")

        # Price per sq ft
        if price_col and area_col and price_col in df.columns and area_col in df.columns:
            df["PricePerSqFt"] = (df[price_col] / df[area_col].replace(0, np.nan)).round(2)
            added.append("PricePerSqFt")

        # House age
        if year_built and year_sold and year_built in df.columns and year_sold in df.columns:
            df["HouseAge"] = df[year_sold] - df[year_built]
            added.append("HouseAge")

        # Total SF (Kaggle competition dataset)
        if "TotalBsmtSF" in df.columns and "GrLivArea" in df.columns:
            df["TotalSF"] = df["TotalBsmtSF"] + df["GrLivArea"]
            added.append("TotalSF")

        self.log.append(
            f"[Feature Engineering] Created {len(added)} new column(s): "
            f"{', '.join(added) if added else 'none'}."
        )
        return df

    def __repr__(self) -> str:
        status = "processed" if self._clean_df is not None else "not processed"
        return f"DataPreprocessor(rows={len(self._raw_df)}, status={status})"
