# Sales Prediction using Python — CodeAlpha Data Science Task 4

Predicts product sales from multi-platform advertising budgets (`TV`, `Radio`, `Newspaper`) using Python, Pandas, Seaborn, and Scikit-learn. The pipeline audits data quality, enforces leakage-safe preprocessing, compares 8 regression models via 5-fold cross-validation and a held-out test split, quantifies channel ROI and TV × Radio synergy, and delivers actionable marketing strategy insights.

## Project Structure

```text
CodeAlpha_Sales Prediction using Python/
├── Advertising.csv           # Advertising budget & sales dataset (200 campaigns)
├── sales_prediction.py       # End-to-end training, evaluation, and impact analysis script
├── sales_prediction.ipynb    # Executed Jupyter notebook with inline tables & plots
├── requirements.txt          # Python dependencies
├── README.md                 # Project overview, visual results, and marketing insights
├── .gitignore                # Git ignore rules for local Python caches & environments
└── outputs/                  # Generated charts, saved model, and evaluation metrics
    ├── 01_distributions.png
    ├── 02_correlation_heatmap.png
    ├── 03_channel_vs_sales.png
    ├── 04_model_comparison.png
    ├── 05_actual_vs_predicted_residuals.png
    ├── 06_feature_importance.png
    ├── 07_tv_radio_synergy.png
    ├── best_sales_model.joblib
    └── model_metrics.json
```

## Dataset & Schema

- **File:** `Advertising.csv` (200 rows, 5 raw columns; `Unnamed: 0` row index dropped during cleaning -> 4 modeling columns)
- **Features:**
  - `TV`: TV advertising spend ($ thousands), range `0.7` to `296.4`, mean `147.04`
  - `Radio`: Radio advertising spend ($ thousands), range `0.0` to `49.6`, mean `23.26`
  - `Newspaper`: Newspaper advertising spend ($ thousands), range `0.3` to `114.0`, mean `30.55`
- **Target:**
  - `Sales`: Product sales (thousands of units), range `1.6` to `27.0`, mean `14.02`
- **Data Quality Audit:** `0` missing values, `0` duplicate rows, `0` negative values, `1` zero entry (`Radio = 0.0`), and `2` IQR-flagged high-spend observations in `Newspaper` (retained as valid campaign spends).
- *Note:* The standard CodeAlpha `Advertising.csv` dataset tracks platform spend (`TV`, `Radio`, `Newspaper`) and does not include a separate `Target_Segment` column.

## Methodology

1. **Data Cleaning & Audit:** Removed the redundant `Unnamed: 0` index column and verified nulls, duplicates, and value bounds.
2. **Exploratory Data Analysis (EDA):** Visualized feature/target distributions, pairwise correlations, and per-channel spend-vs-sales trends.
3. **Leakage-Safe Preprocessing & Feature Engineering:** Split data 80/20 (`160` train / `40` test, `random_state=42`) **before** fitting `StandardScaler` or `PolynomialFeatures(degree=2)` inside Scikit-learn `Pipeline`s.
4. **Model Comparison:** Benchmarked a naive mean baseline against Linear Regression (All 3 channels and `TV + Radio` feature-selected), Ridge, Lasso, Degree-2 Polynomial Regression (with Ridge), Random Forest, and Gradient Boosting using 5-fold CV on train and held-out test metrics.
5. **Impact & Budget Optimization Analysis:** Quantified marginal linear effects, test-set permutation importance, TV × Radio synergy surface, and $200k budget reallocation scenarios.

## Exploratory Visuals & Model Results

![Advertising Channel Spend vs Product Sales](outputs/03_channel_vs_sales.png)

| Model | 5-Fold CV R² | CV RMSE | Test R² | Test RMSE | Test MAE | Test MAPE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Polynomial Regression (deg=2, Ridge)** | **0.9771** | **0.6714** | **0.9878** | **0.6210** | **0.4848** | **4.94%** |
| Gradient Boosting | 0.9686 | 0.8589 | 0.9833 | 0.7259 | 0.6084 | 5.02% |
| Random Forest | 0.9660 | 0.8950 | 0.9826 | 0.7406 | 0.6139 | 5.39% |
| Linear Regression (TV + Radio) | 0.8736 | 1.6483 | 0.9006 | 1.7714 | 1.4443 | 15.09% |
| Lasso Regression | 0.8726 | 1.6681 | 0.8983 | 1.7913 | 1.4613 | 15.03% |
| Ridge Regression | 0.8705 | 1.6770 | 0.8988 | 1.7872 | 1.4643 | 15.20% |
| Linear Regression (All 3) | 0.8703 | 1.6758 | 0.8994 | 1.7816 | 1.4608 | 15.20% |
| Baseline (Mean) | -0.0991 | 5.1503 | -0.0048 | 5.6315 | 4.9625 | 44.43% |

- **Best Model:** `Polynomial Regression (deg=2, Ridge)` achieved **Test R² = 0.9878** (95% bootstrap CI: `[0.9775, 0.9931]`) and **Test RMSE = 0.6210** (95% bootstrap CI: `[0.4571, 0.7758]`), cutting Test RMSE by **~65%** compared to standard linear regression (`1.7816` → `0.6210`).

![Regression Model Comparison](outputs/04_model_comparison.png)

![Actual vs Predicted Sales and Residual Plot](outputs/05_actual_vs_predicted_residuals.png)

## Key Marketing Insights

![TV x Radio Spend Synergy Surface](outputs/07_tv_radio_synergy.png)

- **TV & Radio Drive Sales; Newspaper Adds Negligible Direct Lift:** Test-set permutation importance on the best model is `1.3770` for `TV`, `0.5653` for `Radio`, and `0.00015` for `Newspaper`. Dropping `Newspaper` in linear regression improves 5-fold CV R² (`0.8703` → `0.8736`) and Test R² (`0.8994` → `0.9006`).
- **Highest Marginal Return per Dollar:** In the linear model, every additional **$1,000** on `Radio` adds **+0.1892k units** (~189 units), compared to **+0.0447k units** (~45 units) for `TV` and **+0.0028k units** (~3 units) for `Newspaper`.
- **TV × Radio Synergy:** Splitting a fixed **$200k** budget into **$150k TV + $50k Radio + $0 Newspaper** yields a predicted **19.71k units** of sales, compared to **15.50k units** for a balanced mix ($140k TV / $30k Radio / $30k Newspaper) and **10.64k units** for a newspaper-heavy mix ($100k TV / $10k Radio / $90k Newspaper).

## How to Run

```bash
pip install -r requirements.txt
python sales_prediction.py
```

Or open `sales_prediction.ipynb` in Jupyter / VS Code.

### Quick Prediction Example (Saved Model)

```python
import joblib
import pandas as pd

model = joblib.load("outputs/best_sales_model.joblib")
campaign = pd.DataFrame([{"TV": 150.0, "Radio": 50.0, "Newspaper": 0.0}])
print(f"Predicted Sales: {model.predict(campaign)[0]:.2f}k units")
```
