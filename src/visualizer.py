"""
visualizer.py
=============
DataVisualizer class — 8 dark-themed Matplotlib charts that automatically
adapt their axis labels and groupings to whichever dataset is loaded.

Author: House Prices Analyzer Project
"""

import matplotlib
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.figure import Figure


# ─── Shared colour palette ────────────────────────────────────────────────────
ACCENT      = "#7C5CBF"
BG_DARK     = "#1A1A2E"
BG_PANEL    = "#16213E"
TEXT_LIGHT  = "#E0E0E0"
TEXT_DIM    = "#9E9E9E"
GRID_COLOR  = "#2A2A4A"

PALETTE = [
    "#7C5CBF", "#E94560", "#F5A623", "#4ECDC4",
    "#45B7D1", "#96CEB4", "#FFEAA7", "#DDA0DD",
    "#98D8C8", "#F7DC6F", "#BB8FCE", "#82E0AA",
]


def _apply_dark_style(fig: Figure, axes) -> None:
    fig.patch.set_facecolor(BG_DARK)
    ax_list = axes if isinstance(axes, (list, np.ndarray)) else [axes]
    for ax in np.ravel(ax_list):
        ax.set_facecolor(BG_PANEL)
        ax.tick_params(colors=TEXT_LIGHT, labelsize=8)
        ax.xaxis.label.set_color(TEXT_LIGHT)
        ax.yaxis.label.set_color(TEXT_LIGHT)
        ax.title.set_color(TEXT_LIGHT)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_COLOR)
        ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.5, alpha=0.7)


def _price_fmt(x, _):
    """Format large numbers as $Xk or $X."""
    if x >= 1_000:
        return f"${x:.0f}k"
    return f"${x:.0f}"


class DataVisualizer:
    """
    Creates Matplotlib figures for the Tkinter GUI.

    Parameters
    ----------
    analyzer : DataAnalyzer
        Provides pre-computed data and schema info.
    """

    def __init__(self, analyzer):
        self.analyzer = analyzer
        self.df: pd.DataFrame = analyzer.df
        self.price_col  = analyzer.price_col
        self.area_col   = analyzer.area_col
        self.quality_col = analyzer.quality_col

    # ------------------------------------------------------------------
    # Helper: price series in $000s if values look large
    # ------------------------------------------------------------------

    def _price_series(self) -> pd.Series | None:
        if not self.price_col or self.price_col not in self.df.columns:
            return None
        sp = self.df[self.price_col].dropna()
        # Divide by 1000 only if median > 10,000 (i.e. not already in $k)
        return sp / 1_000 if sp.median() > 10_000 else sp

    def _price_label(self) -> str:
        sp = self.df[self.price_col].dropna() if self.price_col else pd.Series()
        unit = "($000s)" if sp.median() > 10_000 else "($)"
        col = self.price_col or "Price"
        return f"{col} {unit}"

    def _price_formatter(self) -> mticker.FuncFormatter:
        sp = self.df[self.price_col].dropna() if self.price_col else pd.Series()
        if sp.median() > 10_000:
            return mticker.FuncFormatter(lambda x, _: f"${x:.0f}k")
        return mticker.FuncFormatter(lambda x, _: f"${x:,.0f}")

    # ------------------------------------------------------------------
    # 1. Histogram — Price Distribution
    # ------------------------------------------------------------------

    def plot_price_distribution(self) -> Figure:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        _apply_dark_style(fig, ax)

        prices = self._price_series()
        if prices is None:
            ax.set_title("Price column not found", color=TEXT_LIGHT)
            return fig

        n, bins, patches = ax.hist(prices, bins=35, color=ACCENT, edgecolor=BG_DARK, alpha=0.85)
        norm = plt.Normalize(bins.min(), bins.max())
        cmap = plt.cm.get_cmap("cool")
        for patch, left in zip(patches, bins[:-1]):
            patch.set_facecolor(cmap(norm(left)))

        ax.set_xlabel(self._price_label(), fontsize=10)
        ax.set_ylabel("Number of Properties", fontsize=10)
        ax.set_title("Distribution of Prices", fontsize=13, fontweight="bold")
        ax.xaxis.set_major_formatter(self._price_formatter())

        fig.tight_layout(pad=2)
        return fig

    # ------------------------------------------------------------------
    # 2. Bar — Avg Price by Group
    # ------------------------------------------------------------------

    def plot_avg_price_by_group(self) -> Figure:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        _apply_dark_style(fig, ax)

        data, group_col = self.analyzer.avg_price_by_group()
        if data.empty:
            ax.set_title("No grouping column available", color=TEXT_LIGHT)
            return fig

        data = data.head(15)
        sp = self.df[self.price_col].dropna() if self.price_col else pd.Series([1])
        divisor = 1_000 if sp.median() > 10_000 else 1
        suffix   = "k" if divisor == 1_000 else ""

        colors = [PALETTE[i % len(PALETTE)] for i in range(len(data))]
        bars = ax.barh(data[group_col].astype(str), data["AvgPrice"] / divisor,
                       color=colors, edgecolor=BG_DARK, height=0.7)

        for bar, val in zip(bars, data["AvgPrice"] / divisor):
            ax.text(val + val * 0.01, bar.get_y() + bar.get_height() / 2,
                    f"${val:.0f}{suffix}", va="center", color=TEXT_LIGHT, fontsize=7.5)

        ax.set_xlabel(f"Average Price ({suffix}$)", fontsize=10)
        ax.set_title(f"Average Price by {group_col} (Top 15)", fontsize=13, fontweight="bold")
        ax.invert_yaxis()
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"${x:.0f}{suffix}"
        ))
        fig.tight_layout(pad=2)
        return fig

    # ------------------------------------------------------------------
    # 3. Scatter — Area vs Price
    # ------------------------------------------------------------------

    def plot_area_vs_price(self) -> Figure:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        _apply_dark_style(fig, ax)

        if not self.area_col or self.area_col not in self.df.columns:
            ax.set_title("Area column not found", color=TEXT_LIGHT)
            return fig

        prices = self._price_series()
        if prices is None:
            ax.set_title("Price column not found", color=TEXT_LIGHT)
            return fig

        cvar = self.df[self.quality_col] if self.quality_col and self.quality_col in self.df.columns else None
        sc = ax.scatter(
            self.df[self.area_col], prices,
            c=cvar, cmap="plasma", alpha=0.6, s=20, edgecolors="none",
        )
        if cvar is not None:
            cbar = fig.colorbar(sc, ax=ax)
            cbar.set_label(self.quality_col, color=TEXT_LIGHT, fontsize=9)
            cbar.ax.yaxis.set_tick_params(color=TEXT_LIGHT)
            plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_LIGHT)

        ax.set_xlabel(f"{self.area_col} (sq ft)", fontsize=10)
        ax.set_ylabel(self._price_label(), fontsize=10)
        ax.set_title(f"{self.area_col} vs. Price", fontsize=13, fontweight="bold")
        ax.yaxis.set_major_formatter(self._price_formatter())

        fig.tight_layout(pad=2)
        return fig

    # ------------------------------------------------------------------
    # 4. Box Plot — Price by Quality/Stories/Bedrooms
    # ------------------------------------------------------------------

    def plot_price_by_quality(self) -> Figure:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        _apply_dark_style(fig, ax)

        data = self.analyzer.price_by_quality()
        if data.empty:
            ax.set_title("Quality / grouping column not found", color=TEXT_LIGHT)
            return fig

        col = self.quality_col
        prices = self._price_series()
        price_data = data.copy()
        if prices is not None:
            sp = self.df[self.price_col].dropna()
            divisor = 1_000 if sp.median() > 10_000 else 1
            price_data[self.price_col] = price_data[self.price_col] / divisor
        else:
            divisor = 1

        groups = [
            price_data[price_data[col] == q][self.price_col].values
            for q in sorted(price_data[col].unique())
        ]
        labels = [str(q) for q in sorted(price_data[col].unique())]

        bp = ax.boxplot(
            groups, labels=labels, patch_artist=True, notch=False,
            medianprops={"color": "#F5A623", "linewidth": 2},
            whiskerprops={"color": TEXT_DIM},
            capprops={"color": TEXT_DIM},
            flierprops={"marker": "o", "markerfacecolor": ACCENT,
                        "markersize": 3, "alpha": 0.4},
        )
        for patch, color in zip(bp["boxes"], PALETTE):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)

        suffix = "k" if divisor == 1_000 else ""
        ax.set_xlabel(col, fontsize=10)
        ax.set_ylabel(f"Price ({suffix}$)" if suffix else "Price ($)", fontsize=10)
        ax.set_title(f"Price Distribution by {col}", fontsize=13, fontweight="bold")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"${x:.0f}{suffix}"
        ))

        fig.tight_layout(pad=2)
        return fig

    # ------------------------------------------------------------------
    # 5. Pie Chart — Style / Furnishing Distribution
    # ------------------------------------------------------------------

    def plot_style_distribution(self) -> Figure:
        fig, ax = plt.subplots(figsize=(7, 5))
        _apply_dark_style(fig, ax)

        data = self.analyzer.style_distribution()
        if data.empty:
            ax.set_title("Style/type column not found", color=TEXT_LIGHT)
            return fig

        col_name = self.analyzer.style_col or "Style"
        wedges, texts, autotexts = ax.pie(
            data.values, labels=data.index, autopct="%1.1f%%",
            startangle=140, colors=PALETTE[: len(data)],
            wedgeprops={"edgecolor": BG_DARK, "linewidth": 1.5},
            pctdistance=0.8,
        )
        for t in texts:
            t.set_color(TEXT_LIGHT); t.set_fontsize(9)
        for at in autotexts:
            at.set_color(BG_DARK); at.set_fontweight("bold"); at.set_fontsize(8)

        ax.set_title(f"{col_name} Distribution", fontsize=13, fontweight="bold")
        fig.tight_layout(pad=2)
        return fig

    # ------------------------------------------------------------------
    # 6. Heatmap — Correlation Matrix
    # ------------------------------------------------------------------

    def plot_correlation_heatmap(self) -> Figure:
        corr = self.analyzer.get_correlation_matrix(top_n=11)
        n = len(corr)

        fig, ax = plt.subplots(figsize=(8, 6))
        _apply_dark_style(fig, ax)

        if n == 0:
            ax.set_title("Not enough numeric columns for heatmap", color=TEXT_LIGHT)
            return fig

        cax = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
        cbar = fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Correlation", color=TEXT_LIGHT, fontsize=9)
        cbar.ax.yaxis.set_tick_params(color=TEXT_LIGHT)
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEXT_LIGHT)

        ax.set_xticks(range(n)); ax.set_yticks(range(n))
        ax.set_xticklabels(corr.columns, rotation=40, ha="right",
                           fontsize=8, color=TEXT_LIGHT)
        ax.set_yticklabels(corr.index, fontsize=8, color=TEXT_LIGHT)
        ax.grid(False)

        for i in range(n):
            for j in range(n):
                val = corr.values[i, j]
                color = "white" if abs(val) > 0.5 else TEXT_LIGHT
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=6.5, color=color)

        ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
        fig.tight_layout(pad=2)
        return fig

    # ------------------------------------------------------------------
    # 7. Line Chart — Avg Price by Year / Bedrooms / Quality
    # ------------------------------------------------------------------

    def plot_avg_price_by_year_or_feature(self) -> Figure:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        _apply_dark_style(fig, ax)

        data, x_col = self.analyzer.avg_price_by_year_or_quality()
        if data.empty:
            ax.set_title("No suitable column for line chart", color=TEXT_LIGHT)
            return fig

        sp = self.df[self.price_col].dropna() if self.price_col else pd.Series([0])
        divisor = 1_000 if sp.median() > 10_000 else 1
        suffix  = "k" if divisor == 1_000 else ""

        ax.plot(
            data[x_col], data["AvgPrice"] / divisor,
            color=ACCENT, linewidth=2, marker="o", markersize=4,
            markerfacecolor="#F5A623", zorder=3,
        )
        ax.fill_between(data[x_col], data["AvgPrice"] / divisor,
                        alpha=0.15, color=ACCENT)

        ax.set_xlabel(x_col, fontsize=10)
        ax.set_ylabel(f"Average Price ({suffix}$)", fontsize=10)
        ax.set_title(f"Average Price by {x_col}", fontsize=13, fontweight="bold")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"${x:.0f}{suffix}"
        ))

        fig.tight_layout(pad=2)
        return fig

    # ------------------------------------------------------------------
    # 8. Bar — Price per SqFt by Group
    # ------------------------------------------------------------------

    def plot_price_per_sqft_by_group(self) -> Figure:
        fig, ax = plt.subplots(figsize=(8, 5))
        _apply_dark_style(fig, ax)

        data, group_col = self.analyzer.avg_price_per_sqft_by_group()
        if data.empty:
            ax.set_title("PricePerSqFt not available", color=TEXT_LIGHT)
            return fig

        data = data.head(15)
        colors = [PALETTE[i % len(PALETTE)] for i in range(len(data))]
        ax.bar(data[group_col].astype(str), data["AvgPricePerSqFt"],
               color=colors, edgecolor=BG_DARK, width=0.7)

        ax.set_xlabel(group_col, fontsize=10)
        ax.set_ylabel("Avg Price per sq ft ($)", fontsize=10)
        ax.set_title(f"Avg Price per sq ft by {group_col}",
                     fontsize=13, fontweight="bold")
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:.0f}"))

        fig.tight_layout(pad=2)
        return fig

    # ------------------------------------------------------------------
    # Registry
    # ------------------------------------------------------------------

    def get_chart_options(self) -> dict:
        group_col = (self.analyzer.avg_price_by_group()[1] or "Group")
        x_col     = (self.analyzer.avg_price_by_year_or_quality()[1] or "Feature")
        style_col = (self.analyzer.style_col or "Style")
        sqft_col  = (self.analyzer.avg_price_per_sqft_by_group()[1] or "Group")

        return {
            f"1. Price Distribution (Histogram)":                  self.plot_price_distribution,
            f"2. Avg Price by {group_col} (Bar)":                  self.plot_avg_price_by_group,
            f"3. Area vs Price (Scatter)":                         self.plot_area_vs_price,
            f"4. Price by {self.quality_col or 'Quality'} (Box)":  self.plot_price_by_quality,
            f"5. {style_col} Distribution (Pie)":                  self.plot_style_distribution,
            f"6. Feature Correlation Heatmap":                     self.plot_correlation_heatmap,
            f"7. Avg Price by {x_col} (Line)":                     self.plot_avg_price_by_year_or_feature,
            f"8. Price/SqFt by {sqft_col} (Bar)":                  self.plot_price_per_sqft_by_group,
        }
