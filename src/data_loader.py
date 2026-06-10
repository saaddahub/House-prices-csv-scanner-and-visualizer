"""
data_loader.py
==============
DataLoader class — loads any House/Housing Prices CSV and auto-detects
the column schema so the rest of the app adapts automatically.

Supports both:
  • Kaggle "House Prices: Advanced Regression Techniques" (train.csv)
    columns: SalePrice, GrLivArea, OverallQual, YearBuilt, Neighborhood …
  • Kaggle "Housing Prices Dataset" by yasserh
    columns: price, area, bedrooms, bathrooms, stories, furnishingstatus …

Author: House Prices Analyzer Project
"""

import os
import pandas as pd


# ── Candidate column names for each concept ───────────────────────────────────
# The first match found in the loaded DataFrame wins.

PRICE_CANDIDATES        = ["SalePrice",    "price",              "Price",        "PRICE"]
AREA_CANDIDATES         = ["GrLivArea",    "area",               "Area",         "living_area"]
QUALITY_CANDIDATES      = ["OverallQual",  "stories",            "Stories",      "quality"]
STYLE_CANDIDATES        = ["HouseStyle",   "furnishingstatus",   "house_type",   "type"]
NEIGHBORHOOD_CANDIDATES = ["Neighborhood", "neighborhood",       "location",     "prefarea"]
YEAR_BUILT_CANDIDATES   = ["YearBuilt",    "year_built",         "yearbuilt"]
YEAR_SOLD_CANDIDATES    = ["YrSold",       "year_sold",          "yearsold"]
BEDROOM_CANDIDATES      = ["BedroomAbvGr", "bedrooms",           "Bedrooms"]
BATHROOM_CANDIDATES     = ["FullBath",     "bathrooms",          "Bathrooms"]


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first candidate column that exists in *df*, or None."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


class DataLoader:
    """
    Handles loading a Housing-Prices CSV from disk and detecting its schema.

    After load() is called, access self.schema for a dict mapping
    concept keys → actual column names found in the file.

    Schema keys (value is None if column not found):
        'price', 'area', 'quality', 'style', 'neighborhood',
        'year_built', 'year_sold', 'bedrooms', 'bathrooms'
    """

    def __init__(self, filepath: str = ""):
        self.filepath: str = filepath
        self._dataframe: pd.DataFrame | None = None
        self._load_notes: list[str] = []
        self.schema: dict[str, str | None] = {}

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def set_filepath(self, filepath: str) -> None:
        """Update the filepath and reset cached data."""
        self.filepath = filepath
        self._dataframe = None
        self._load_notes = []
        self.schema = {}

    def load(self) -> pd.DataFrame:
        """
        Load the CSV and auto-detect the column schema.

        Returns
        -------
        pd.DataFrame
            The raw (unprocessed) DataFrame.
        """
        self._load_notes = []

        if not self.filepath:
            raise ValueError("No file path set. Please select a CSV file.")

        if not os.path.isfile(self.filepath):
            raise FileNotFoundError(f"File not found: {self.filepath}")

        try:
            df = pd.read_csv(self.filepath)
        except Exception as exc:
            raise ValueError(f"Could not parse CSV: {exc}") from exc

        if df.empty:
            raise ValueError("The selected file contains no data.")

        self._dataframe = df
        self._detect_schema(df)
        return df

    def get_dataframe(self) -> pd.DataFrame:
        if self._dataframe is None:
            raise RuntimeError("Dataset not loaded. Call load() first.")
        return self._dataframe

    def get_load_notes(self) -> list[str]:
        """Return informational notes generated during load (no popups)."""
        return list(self._load_notes)

    def get_shape(self) -> tuple[int, int]:
        if self._dataframe is None:
            return (0, 0)
        return self._dataframe.shape

    def is_loaded(self) -> bool:
        return self._dataframe is not None

    def is_valid_housing_file(self) -> bool:
        """Return True if a price column was detected."""
        return self.schema.get("price") is not None

    # ------------------------------------------------------------------
    # Schema detection
    # ------------------------------------------------------------------

    def _detect_schema(self, df: pd.DataFrame) -> None:
        """Populate self.schema by scanning df for known column names."""
        self.schema = {
            "price":        _find_col(df, PRICE_CANDIDATES),
            "area":         _find_col(df, AREA_CANDIDATES),
            "quality":      _find_col(df, QUALITY_CANDIDATES),
            "style":        _find_col(df, STYLE_CANDIDATES),
            "neighborhood": _find_col(df, NEIGHBORHOOD_CANDIDATES),
            "year_built":   _find_col(df, YEAR_BUILT_CANDIDATES),
            "year_sold":    _find_col(df, YEAR_SOLD_CANDIDATES),
            "bedrooms":     _find_col(df, BEDROOM_CANDIDATES),
            "bathrooms":    _find_col(df, BATHROOM_CANDIDATES),
        }
        detected = {k: v for k, v in self.schema.items() if v}
        missing  = [k for k, v in self.schema.items() if not v]
        self._load_notes.append(
            f"Schema detected: {detected}\n"
            f"Concepts not found: {missing}"
        )

    def __repr__(self) -> str:
        rows, cols = self.get_shape()
        return (
            f"DataLoader(filepath='{self.filepath}', "
            f"loaded={self.is_loaded()}, shape=({rows}x{cols}), "
            f"price_col={self.schema.get('price')})"
        )
