"""
app.py
======
HousePriceApp — the main Tkinter application window.

Orchestrates the sidebar navigation and the five content panels:
  • Home / Dashboard
  • Dataset Viewer
  • Preprocessing Report
  • Visualizations
  • Filter & Explore

Author: House Prices Analyzer Project
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import pandas as pd

from src.data_loader import DataLoader
from src.preprocessor import DataPreprocessor
from src.analyzer import DataAnalyzer
from src.visualizer import DataVisualizer


# ─── Colour constants ────────────────────────────────────────────────────────
BG_DARK    = "#1A1A2E"
BG_PANEL   = "#16213E"
BG_SURFACE = "#0F3460"
ACCENT     = "#7C5CBF"
ACCENT2    = "#E94560"
TEXT_LIGHT = "#E0E0E0"
TEXT_DIM   = "#9E9E9E"
SUCCESS    = "#4ECDC4"
WARNING    = "#F5A623"


class HousePriceApp(tk.Tk):
    """
    Root Tkinter window for the House Prices Analyzer.

    Manages the top-level layout (sidebar + content area) and
    coordinates data loading, preprocessing, and visualization.
    """

    def __init__(self):
        super().__init__()
        self.title("🏠  House Prices Analyzer")
        self.geometry("1200x750")
        self.minsize(900, 600)
        self.configure(bg=BG_DARK)

        # ── Data pipeline objects (populated after load) ──────────────
        self.loader     : DataLoader | None     = None
        self.preprocessor: DataPreprocessor | None = None
        self.analyzer   : DataAnalyzer | None   = None
        self.visualizer : DataVisualizer | None = None

        # ── Track currently displayed chart canvas ────────────────────
        self._current_canvas = None

        self._build_ui()
        self._show_panel("home")

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        """Build the top-level layout: sidebar on left, content on right."""
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        # ── Sidebar ────────────────────────────────────────────────────
        self._sidebar = self._build_sidebar()
        self._sidebar.grid(row=0, column=0, sticky="ns")

        # ── Content area ───────────────────────────────────────────────
        self._content = tk.Frame(self, bg=BG_DARK)
        self._content.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        self._content.columnconfigure(0, weight=1)
        self._content.rowconfigure(0, weight=1)

        # Build all panels (hidden initially)
        self._panels: dict[str, tk.Widget] = {
            "home":        self._build_home_panel(),
            "dataset":     self._build_dataset_panel(),
            "preprocess":  self._build_preprocess_panel(),
            "visualize":   self._build_visualize_panel(),
            "filter":      self._build_filter_panel(),
        }
        for panel in self._panels.values():
            panel.grid(row=0, column=0, sticky="nsew")

    # ── Sidebar ────────────────────────────────────────────────────────

    def _build_sidebar(self) -> tk.Frame:
        sb = tk.Frame(self, bg=BG_PANEL, width=220)
        sb.pack_propagate(False)

        # Logo / title block
        logo_frame = tk.Frame(sb, bg=BG_SURFACE, pady=20)
        logo_frame.pack(fill="x")
        tk.Label(logo_frame, text="🏠", font=("Segoe UI Emoji", 32),
                 bg=BG_SURFACE, fg=ACCENT).pack()
        tk.Label(logo_frame, text="House Prices\nAnalyzer",
                 font=("Segoe UI", 12, "bold"), bg=BG_SURFACE,
                 fg=TEXT_LIGHT, justify="center").pack()

        # Load button
        tk.Frame(sb, bg=BG_PANEL, height=16).pack()
        load_btn = tk.Button(
            sb, text="  📂  Load Dataset", anchor="w",
            font=("Segoe UI", 10, "bold"),
            bg=ACCENT, fg="white", bd=0, pady=10, padx=18,
            activebackground="#9B7DD4", activeforeground="white",
            cursor="hand2", command=self._load_dataset,
        )
        load_btn.pack(fill="x", padx=14, pady=(0, 12))

        # Nav buttons
        nav_items = [
            ("🏠  Home",              "home"),
            ("📋  Dataset Viewer",   "dataset"),
            ("⚙️   Preprocessing",   "preprocess"),
            ("📊  Visualizations",   "visualize"),
            ("🔍  Filter & Explore", "filter"),
        ]
        self._nav_buttons: dict[str, tk.Button] = {}
        for label, key in nav_items:
            btn = tk.Button(
                sb, text=label, anchor="w",
                font=("Segoe UI", 10),
                bg=BG_PANEL, fg=TEXT_DIM, bd=0, pady=10, padx=22,
                activebackground=BG_SURFACE, activeforeground=TEXT_LIGHT,
                cursor="hand2", command=lambda k=key: self._show_panel(k),
            )
            btn.pack(fill="x")
            self._nav_buttons[key] = btn

        # Status label at bottom
        tk.Frame(sb, bg=BG_PANEL).pack(fill="both", expand=True)
        self._status_label = tk.Label(
            sb, text="No dataset loaded", font=("Segoe UI", 8),
            bg=BG_PANEL, fg=TEXT_DIM, wraplength=190, justify="center",
        )
        self._status_label.pack(padx=10, pady=12)

        return sb

    # ── Panels ─────────────────────────────────────────────────────────

    def _build_home_panel(self) -> tk.Frame:
        frame = tk.Frame(self._content, bg=BG_DARK)

        tk.Label(frame, text="Welcome to House Prices Analyzer",
                 font=("Segoe UI", 22, "bold"), bg=BG_DARK,
                 fg=TEXT_LIGHT).pack(pady=(40, 8))
        tk.Label(frame,
                 text="Load a Kaggle House Prices CSV to begin your analysis.",
                 font=("Segoe UI", 12), bg=BG_DARK, fg=TEXT_DIM).pack()

        # Stats cards (populated after load)
        self._home_cards_frame = tk.Frame(frame, bg=BG_DARK)
        self._home_cards_frame.pack(pady=30, padx=40, fill="x")

        # Steps guide
        steps_frame = tk.Frame(frame, bg=BG_PANEL, bd=0)
        steps_frame.pack(padx=60, pady=10, fill="x")

        steps = [
            ("1", "Click 'Load Dataset'", "Browse to your house_prices train.csv file"),
            ("2", "View Dataset",         "Explore rows, columns and summary stats"),
            ("3", "Preprocessing",        "See how the data was cleaned step by step"),
            ("4", "Visualizations",       "Choose from 8 interactive charts"),
            ("5", "Filter & Explore",     "Narrow down by price range or neighborhood"),
        ]
        tk.Label(steps_frame, text="Getting Started", font=("Segoe UI", 11, "bold"),
                 bg=BG_PANEL, fg=ACCENT, pady=12).pack()
        for num, title, desc in steps:
            row = tk.Frame(steps_frame, bg=BG_PANEL)
            row.pack(fill="x", padx=20, pady=4)
            tk.Label(row, text=num, font=("Segoe UI", 10, "bold"),
                     bg=ACCENT, fg="white", width=3, height=1).pack(side="left")
            tk.Label(row, text=f"  {title}", font=("Segoe UI", 10, "bold"),
                     bg=BG_PANEL, fg=TEXT_LIGHT, width=22, anchor="w").pack(side="left")
            tk.Label(row, text=desc, font=("Segoe UI", 9),
                     bg=BG_PANEL, fg=TEXT_DIM, anchor="w").pack(side="left")

        tk.Frame(steps_frame, bg=BG_PANEL, height=12).pack()
        return frame

    def _build_dataset_panel(self) -> tk.Frame:
        frame = tk.Frame(self._content, bg=BG_DARK)

        # Header
        hdr = tk.Frame(frame, bg=BG_DARK)
        hdr.pack(fill="x", padx=4, pady=(6, 4))
        tk.Label(hdr, text="Dataset Viewer", font=("Segoe UI", 16, "bold"),
                 bg=BG_DARK, fg=TEXT_LIGHT).pack(side="left")
        self._row_col_label = tk.Label(hdr, text="", font=("Segoe UI", 10),
                                       bg=BG_DARK, fg=ACCENT)
        self._row_col_label.pack(side="left", padx=16)

        # Search bar
        search_frame = tk.Frame(frame, bg=BG_PANEL, pady=6)
        search_frame.pack(fill="x", padx=4, pady=(0, 4))
        tk.Label(search_frame, text="Filter column:", font=("Segoe UI", 9),
                 bg=BG_PANEL, fg=TEXT_DIM).pack(side="left", padx=(10, 4))
        self._search_col_var = tk.StringVar()
        self._search_col_combo = ttk.Combobox(search_frame, textvariable=self._search_col_var,
                                              width=18, font=("Segoe UI", 9))
        self._search_col_combo.pack(side="left", padx=4)
        self._search_val_var = tk.StringVar()
        tk.Entry(search_frame, textvariable=self._search_val_var,
                 font=("Segoe UI", 9), bg=BG_SURFACE, fg=TEXT_LIGHT,
                 insertbackground=TEXT_LIGHT, relief="flat", width=18).pack(side="left", padx=4)
        tk.Button(search_frame, text="Search", font=("Segoe UI", 9),
                  bg=ACCENT, fg="white", bd=0, padx=10,
                  command=self._search_dataset, cursor="hand2").pack(side="left", padx=4)
        tk.Button(search_frame, text="Reset", font=("Segoe UI", 9),
                  bg=BG_SURFACE, fg=TEXT_DIM, bd=0, padx=10,
                  command=self._reset_search, cursor="hand2").pack(side="left", padx=4)

        # Treeview table
        table_frame = tk.Frame(frame, bg=BG_DARK)
        table_frame.pack(fill="both", expand=True, padx=4, pady=4)

        self._tree = ttk.Treeview(table_frame, show="headings", selectmode="browse")
        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self._tree.yview)
        hsb = ttk.Scrollbar(table_frame, orient="horizontal", command=self._tree.xview)
        self._tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

        vsb.pack(side="right", fill="y")
        hsb.pack(side="bottom", fill="x")
        self._tree.pack(fill="both", expand=True)

        self._style_treeview()
        return frame

    def _build_preprocess_panel(self) -> tk.Frame:
        frame = tk.Frame(self._content, bg=BG_DARK)
        tk.Label(frame, text="Preprocessing Report", font=("Segoe UI", 16, "bold"),
                 bg=BG_DARK, fg=TEXT_LIGHT).pack(anchor="w", padx=8, pady=(8, 4))

        pane = tk.PanedWindow(frame, orient="horizontal", bg=BG_DARK, sashwidth=6)
        pane.pack(fill="both", expand=True, padx=4, pady=4)

        # Left: log
        log_frame = tk.Frame(pane, bg=BG_PANEL)
        tk.Label(log_frame, text="Processing Log", font=("Segoe UI", 10, "bold"),
                 bg=BG_PANEL, fg=ACCENT, pady=8).pack()
        self._log_text = tk.Text(log_frame, font=("Consolas", 9), bg=BG_PANEL,
                                 fg=SUCCESS, bd=0, insertbackground=SUCCESS,
                                 wrap="word", state="disabled")
        log_scroll = ttk.Scrollbar(log_frame, command=self._log_text.yview)
        self._log_text.configure(yscrollcommand=log_scroll.set)
        log_scroll.pack(side="right", fill="y")
        self._log_text.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        pane.add(log_frame, minsize=320)

        # Right: missing values table
        miss_frame = tk.Frame(pane, bg=BG_PANEL)
        tk.Label(miss_frame, text="Missing Values (Before Cleaning)",
                 font=("Segoe UI", 10, "bold"), bg=BG_PANEL, fg=WARNING, pady=8).pack()
        self._miss_tree = ttk.Treeview(miss_frame, show="headings",
                                       columns=("col", "count", "pct"),
                                       height=20, selectmode="none")
        self._miss_tree.heading("col",   text="Column")
        self._miss_tree.heading("count", text="Missing")
        self._miss_tree.heading("pct",   text="%")
        self._miss_tree.column("col",   width=160, anchor="w")
        self._miss_tree.column("count", width=70,  anchor="center")
        self._miss_tree.column("pct",   width=70,  anchor="center")
        miss_scroll = ttk.Scrollbar(miss_frame, command=self._miss_tree.yview)
        self._miss_tree.configure(yscrollcommand=miss_scroll.set)
        miss_scroll.pack(side="right", fill="y")
        self._miss_tree.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        pane.add(miss_frame, minsize=320)

        return frame

    def _build_visualize_panel(self) -> tk.Frame:
        frame = tk.Frame(self._content, bg=BG_DARK)

        # Toolbar
        toolbar = tk.Frame(frame, bg=BG_PANEL, pady=10)
        toolbar.pack(fill="x", padx=4, pady=(4, 0))
        tk.Label(toolbar, text="Select Chart:", font=("Segoe UI", 10),
                 bg=BG_PANEL, fg=TEXT_LIGHT).pack(side="left", padx=(14, 6))
        self._chart_var = tk.StringVar()
        self._chart_combo = ttk.Combobox(toolbar, textvariable=self._chart_var,
                                         state="readonly", width=48, font=("Segoe UI", 9))
        self._chart_combo.pack(side="left", padx=4)
        tk.Button(toolbar, text="  Generate  ", font=("Segoe UI", 10, "bold"),
                  bg=ACCENT, fg="white", bd=0, padx=8, pady=4,
                  activebackground="#9B7DD4", activeforeground="white",
                  cursor="hand2", command=self._render_chart).pack(side="left", padx=10)

        # Canvas area
        self._chart_frame = tk.Frame(frame, bg=BG_DARK)
        self._chart_frame.pack(fill="both", expand=True, padx=4, pady=4)

        self._chart_placeholder = tk.Label(
            self._chart_frame,
            text="📊\n\nLoad a dataset, then choose a chart from the dropdown above.",
            font=("Segoe UI", 12), bg=BG_DARK, fg=TEXT_DIM, justify="center",
        )
        self._chart_placeholder.pack(expand=True)
        return frame

    def _build_filter_panel(self) -> tk.Frame:
        frame = tk.Frame(self._content, bg=BG_DARK)
        tk.Label(frame, text="Filter & Explore", font=("Segoe UI", 16, "bold"),
                 bg=BG_DARK, fg=TEXT_LIGHT).pack(anchor="w", padx=8, pady=(8, 4))

        # Filter controls
        ctrl = tk.Frame(frame, bg=BG_PANEL, pady=12)
        ctrl.pack(fill="x", padx=4, pady=(0, 6))

        # Price range
        tk.Label(ctrl, text="Min Price ($):", font=("Segoe UI", 9),
                 bg=BG_PANEL, fg=TEXT_LIGHT).grid(row=0, column=0, padx=(16, 4), pady=4, sticky="e")
        self._min_price_var = tk.StringVar(value="0")
        tk.Entry(ctrl, textvariable=self._min_price_var, font=("Segoe UI", 9),
                 bg=BG_SURFACE, fg=TEXT_LIGHT, insertbackground=TEXT_LIGHT,
                 relief="flat", width=14).grid(row=0, column=1, padx=4, pady=4)

        tk.Label(ctrl, text="Max Price ($):", font=("Segoe UI", 9),
                 bg=BG_PANEL, fg=TEXT_LIGHT).grid(row=0, column=2, padx=(16, 4), pady=4, sticky="e")
        self._max_price_var = tk.StringVar(value="9999999")
        tk.Entry(ctrl, textvariable=self._max_price_var, font=("Segoe UI", 9),
                 bg=BG_SURFACE, fg=TEXT_LIGHT, insertbackground=TEXT_LIGHT,
                 relief="flat", width=14).grid(row=0, column=3, padx=4, pady=4)

        # Neighborhood
        tk.Label(ctrl, text="Neighborhood:", font=("Segoe UI", 9),
                 bg=BG_PANEL, fg=TEXT_LIGHT).grid(row=0, column=4, padx=(16, 4), pady=4, sticky="e")
        self._nbr_var = tk.StringVar(value="All")
        self._nbr_combo = ttk.Combobox(ctrl, textvariable=self._nbr_var,
                                       state="readonly", width=16, font=("Segoe UI", 9))
        self._nbr_combo.grid(row=0, column=5, padx=4, pady=4)

        tk.Button(ctrl, text="Apply Filter", font=("Segoe UI", 9, "bold"),
                  bg=ACCENT, fg="white", bd=0, padx=12, pady=4,
                  cursor="hand2", command=self._apply_filter).grid(row=0, column=6, padx=16)
        tk.Button(ctrl, text="Reset", font=("Segoe UI", 9),
                  bg=BG_SURFACE, fg=TEXT_DIM, bd=0, padx=10, pady=4,
                  cursor="hand2", command=self._reset_filter).grid(row=0, column=7, padx=4)

        # Result label
        self._filter_info = tk.Label(frame, text="", font=("Segoe UI", 9),
                                     bg=BG_DARK, fg=SUCCESS)
        self._filter_info.pack(anchor="w", padx=12)

        # Stats card area for filtered results
        self._filter_stats_frame = tk.Frame(frame, bg=BG_DARK)
        self._filter_stats_frame.pack(fill="x", padx=8, pady=6)

        # Filtered table
        f_table = tk.Frame(frame, bg=BG_DARK)
        f_table.pack(fill="both", expand=True, padx=4, pady=4)
        self._filter_tree = ttk.Treeview(f_table, show="headings", selectmode="browse")
        fvsb = ttk.Scrollbar(f_table, orient="vertical", command=self._filter_tree.yview)
        fhsb = ttk.Scrollbar(f_table, orient="horizontal", command=self._filter_tree.xview)
        self._filter_tree.configure(yscrollcommand=fvsb.set, xscrollcommand=fhsb.set)
        fvsb.pack(side="right", fill="y")
        fhsb.pack(side="bottom", fill="x")
        self._filter_tree.pack(fill="both", expand=True)

        return frame

    # ------------------------------------------------------------------
    # Styling helpers
    # ------------------------------------------------------------------

    def _style_treeview(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Treeview",
                        background=BG_PANEL, foreground=TEXT_LIGHT,
                        rowheight=22, fieldbackground=BG_PANEL,
                        font=("Segoe UI", 8))
        style.configure("Treeview.Heading",
                        background=BG_SURFACE, foreground=ACCENT,
                        font=("Segoe UI", 8, "bold"), relief="flat")
        style.map("Treeview",
                  background=[("selected", ACCENT)],
                  foreground=[("selected", "white")])

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------

    def _show_panel(self, key: str):
        """Raise the named panel and highlight the matching nav button."""
        self._panels[key].tkraise()
        for k, btn in self._nav_buttons.items():
            if k == key:
                btn.configure(bg=BG_SURFACE, fg=TEXT_LIGHT, font=("Segoe UI", 10, "bold"))
            else:
                btn.configure(bg=BG_PANEL, fg=TEXT_DIM, font=("Segoe UI", 10))

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _load_dataset(self):
        """Open file dialog, load CSV, run preprocessing, refresh UI."""
        filepath = filedialog.askopenfilename(
            title="Select House Prices CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not filepath:
            return

        self._status_label.configure(text="⏳ Loading…", fg=WARNING)
        self.update_idletasks()

        try:
            # 1. Load + schema detection
            self.loader = DataLoader(filepath)
            raw_df = self.loader.load()
            schema = self.loader.schema

            # 2. Preprocess (schema-aware)
            self.preprocessor = DataPreprocessor(raw_df, schema=schema)
            clean_df = self.preprocessor.run()

            # 3. Analyze (schema-aware)
            self.analyzer = DataAnalyzer(clean_df, schema=schema)

            # 4. Visualize
            self.visualizer = DataVisualizer(self.analyzer)

        except Exception as exc:
            messagebox.showerror("Error Loading Dataset", str(exc))
            self._status_label.configure(text="Load failed", fg=ACCENT2)
            return

        # Refresh all panels
        self._refresh_all_panels()

        rows, cols = self.loader.get_shape()
        price_col = self.loader.schema.get('price') or 'unknown'
        self._status_label.configure(
            text=f"Loaded\n{rows:,} rows x {cols} cols\nPrice col: '{price_col}'",
            fg=SUCCESS,
        )

        self._show_panel("home")

    # ------------------------------------------------------------------
    # Panel refresh after data load
    # ------------------------------------------------------------------

    def _refresh_all_panels(self):
        self._refresh_home()
        self._refresh_dataset_panel()
        self._refresh_preprocess_panel()
        self._refresh_visualize_panel()
        self._refresh_filter_panel()

    def _refresh_home(self):
        """Populate the home screen stat cards."""
        for w in self._home_cards_frame.winfo_children():
            w.destroy()

        stats = self.analyzer.get_price_stats()
        for i, (label, value) in enumerate(stats.items()):
            card = tk.Frame(self._home_cards_frame, bg=BG_SURFACE, padx=16, pady=14)
            card.grid(row=0, column=i, padx=8, pady=4, sticky="ew")
            self._home_cards_frame.columnconfigure(i, weight=1)
            tk.Label(card, text=value, font=("Segoe UI", 14, "bold"),
                     bg=BG_SURFACE, fg=ACCENT).pack()
            tk.Label(card, text=label, font=("Segoe UI", 8),
                     bg=BG_SURFACE, fg=TEXT_DIM).pack()

    def _refresh_dataset_panel(self):
        """Populate the Treeview with cleaned DataFrame columns and rows."""
        df = self.analyzer.df
        rows, cols = df.shape
        self._row_col_label.configure(
            text=f"  {rows:,} rows × {cols} columns (cleaned)"
        )

        # Update search column combobox
        self._search_col_combo["values"] = [""] + list(df.columns)

        self._populate_tree(self._tree, df.head(500))

    def _populate_tree(self, tree: ttk.Treeview, df: pd.DataFrame):
        tree.delete(*tree.get_children())
        tree["columns"] = list(df.columns)
        for col in df.columns:
            tree.heading(col, text=col)
            tree.column(col, width=max(80, len(col) * 8), anchor="center", minwidth=60)
        for _, row in df.iterrows():
            tree.insert("", "end", values=[
                str(v) if not isinstance(v, float) else f"{v:.2f}" for v in row
            ])

    def _refresh_preprocess_panel(self):
        """Fill preprocessing log and missing values table."""
        # Log
        log_text = self.preprocessor.get_log_text()
        self._log_text.configure(state="normal")
        self._log_text.delete("1.0", "end")
        self._log_text.insert("end", log_text)
        self._log_text.configure(state="disabled")

        # Missing values
        for row in self._miss_tree.get_children():
            self._miss_tree.delete(row)
        miss_df = self.preprocessor.get_missing_summary()
        if miss_df.empty:
            self._miss_tree.insert("", "end", values=("(none)", "0", "0%"))
        else:
            for col_name, row in miss_df.iterrows():
                self._miss_tree.insert("", "end", values=(
                    col_name, int(row["Missing Count"]), f"{row['Missing %']}%"
                ))

    def _refresh_visualize_panel(self):
        """Populate the chart dropdown."""
        options = list(self.visualizer.get_chart_options().keys())
        self._chart_combo["values"] = options
        if options:
            self._chart_combo.current(0)

    def _refresh_filter_panel(self):
        """Set up filter controls with real data ranges."""
        df = self.analyzer.df
        price_col = self.analyzer.price_col
        if price_col and price_col in df.columns:
            self._min_price_var.set(str(int(df[price_col].min())))
            self._max_price_var.set(str(int(df[price_col].max())))

        group_vals, group_col = self.analyzer.get_group_values()
        self._nbr_combo["values"] = ["All"] + group_vals
        self._nbr_combo.current(0)
        # Store detected group column for filtering
        self._filter_group_col = group_col

        self._populate_tree(self._filter_tree, df.head(500))
        self._filter_info.configure(text=f"Showing all {len(df):,} rows")

    # ------------------------------------------------------------------
    # Dataset search
    # ------------------------------------------------------------------

    def _search_dataset(self):
        if self.analyzer is None:
            return
        col = self._search_col_var.get().strip()
        val = self._search_val_var.get().strip()
        df = self.analyzer.df
        if col and col in df.columns and val:
            filtered = df[df[col].astype(str).str.contains(val, case=False, na=False)]
            self._populate_tree(self._tree, filtered.head(500))
            self._row_col_label.configure(
                text=f"  {len(filtered):,} matches for '{val}' in '{col}'"
            )

    def _reset_search(self):
        if self.analyzer is None:
            return
        self._search_col_var.set("")
        self._search_val_var.set("")
        df = self.analyzer.df
        self._populate_tree(self._tree, df.head(500))
        rows, cols = df.shape
        self._row_col_label.configure(text=f"  {rows:,} rows × {cols} columns (cleaned)")

    # ------------------------------------------------------------------
    # Visualizations
    # ------------------------------------------------------------------

    def _render_chart(self):
        if self.visualizer is None:
            messagebox.showinfo("No Data", "Please load a dataset first.")
            return

        chart_name = self._chart_var.get()
        chart_options = self.visualizer.get_chart_options()
        if chart_name not in chart_options:
            return

        # Clear old canvas
        if self._current_canvas:
            self._current_canvas.get_tk_widget().destroy()
            self._current_canvas = None
        self._chart_placeholder.pack_forget()

        import matplotlib.pyplot as plt
        plt.close("all")

        fig = chart_options[chart_name]()

        canvas = FigureCanvasTkAgg(fig, master=self._chart_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self._current_canvas = canvas

    # ------------------------------------------------------------------
    # Filter & Explore
    # ------------------------------------------------------------------

    def _apply_filter(self):
        if self.analyzer is None:
            return
        try:
            min_p = float(self._min_price_var.get() or 0)
            max_p = float(self._max_price_var.get() or 9_999_999)
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter numeric values for price range.")
            return

        group_val = self._nbr_var.get()
        group_col = getattr(self, '_filter_group_col', None)
        filtered = self.analyzer.get_filtered_df(
            min_price=min_p, max_price=max_p,
            group_value=group_val, group_col=group_col,
        )
        self._populate_tree(self._filter_tree, filtered.head(1000))
        price_col = self.analyzer.price_col
        if price_col and price_col in filtered.columns and not filtered.empty:
            avg = filtered[price_col].mean()
            self._filter_info.configure(
                text=f"Filter result: {len(filtered):,} properties  |  Avg Price: ${avg:,.0f}"
            )
        else:
            self._filter_info.configure(text=f"Filter result: {len(filtered):,} rows")

        # Refresh summary cards
        for w in self._filter_stats_frame.winfo_children():
            w.destroy()
        price_col = self.analyzer.price_col
        if price_col and price_col in filtered.columns and not filtered.empty:
            sp = filtered[price_col]
            cards = [
                ("Properties", f"{len(filtered):,}"),
                ("Min Price",  f"${sp.min():,.0f}"),
                ("Max Price",  f"${sp.max():,.0f}"),
                ("Avg Price",  f"${sp.mean():,.0f}"),
                ("Median",     f"${sp.median():,.0f}"),
            ]
            for i, (lbl, val) in enumerate(cards):
                card = tk.Frame(self._filter_stats_frame, bg=BG_SURFACE, padx=12, pady=10)
                card.grid(row=0, column=i, padx=6, pady=4, sticky="ew")
                self._filter_stats_frame.columnconfigure(i, weight=1)
                tk.Label(card, text=val, font=("Segoe UI", 12, "bold"),
                         bg=BG_SURFACE, fg=SUCCESS).pack()
                tk.Label(card, text=lbl, font=("Segoe UI", 8),
                         bg=BG_SURFACE, fg=TEXT_DIM).pack()

    def _reset_filter(self):
        if self.analyzer is None:
            return
        self._refresh_filter_panel()
