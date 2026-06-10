# House Prices Analyzer

A Python desktop application for analyzing the **Kaggle House Prices Dataset**.
Built as a semester project for Programming for AI (PFAI).

---

## Features

| Feature | Details |
|---|---|
| **Data Loading** | Browse for any House Prices CSV (e.g. Kaggle `train.csv`) |
| **Preprocessing** | Missing values, duplicates, type conversion, outlier removal, feature engineering |
| **Visualizations** | 8 interactive charts (histogram, bar, scatter, box, pie, heatmap, line, stacked bar) |
| **OOP Design** | 5 classes: DataLoader, DataPreprocessor, DataAnalyzer, DataVisualizer, HousePriceApp |
| **GUI** | Dark-themed Tkinter app with sidebar navigation and 5 content panels |
| **Filter & Explore** | Filter by price range and neighborhood |

---

## Project Structure

```
house_prices_analyzer/
├── main.py                  ← Run this to start the app
├── src/
│   ├── data_loader.py       ← DataLoader class
│   ├── preprocessor.py      ← DataPreprocessor class
│   ├── analyzer.py          ← DataAnalyzer class
│   ├── visualizer.py        ← DataVisualizer class (8 charts)
│   └── gui/
│       └── app.py           ← HousePriceApp (Tkinter GUI)
└── data/                    ← Place your train.csv here (optional)
```

---

## Requirements

```
python >= 3.10
pandas
numpy
matplotlib
```

Install with:
```bash
pip install pandas numpy matplotlib
```

---

## Running the App

```bash
cd house_prices_analyzer
python main.py
```

Then click **"📂 Load Dataset"** and browse to your `train.csv` file from Kaggle.

> Download the dataset from: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data

---

## Dataset

The project uses the **House Prices: Advanced Regression Techniques** dataset from Kaggle.
- File: `train.csv`
- Rows: ~1,460 properties
- Columns: 81 features (area, quality, neighborhood, year built, sale price, etc.)

---

## OOP Classes

| Class | File | Responsibility |
|---|---|---|
| `DataLoader` | `src/data_loader.py` | Load and validate CSV |
| `DataPreprocessor` | `src/preprocessor.py` | Clean and transform data |
| `DataAnalyzer` | `src/analyzer.py` | Statistics and aggregations |
| `DataVisualizer` | `src/visualizer.py` | Generate all 8 Matplotlib charts |
| `HousePriceApp` | `src/gui/app.py` | Main Tkinter GUI window |

---

## Preprocessing Steps

1. Remove duplicate rows
2. Convert columns to correct data types
3. Fill missing values (median for numeric, mode for categorical)
4. Remove extreme outliers (1st–99th percentile for SalePrice)
5. Feature engineering: `PricePerSqFt`, `HouseAge`, `TotalSF`

---

## Visualizations

1. Sale Price Distribution (Histogram)
2. Average Price by Neighborhood (Horizontal Bar)
3. Living Area vs Sale Price (Scatter, colored by Quality)
4. Sale Price by Quality Rating (Box Plot)
5. House Style Distribution (Pie Chart)
6. Feature Correlation Heatmap
7. Average Price by Year Built (Line Chart)
8. Price per SqFt by Neighborhood (Vertical Bar)
