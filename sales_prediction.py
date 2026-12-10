"""
CodeAlpha Data Science Internship - Task 4: Sales Prediction using Python
=======================================================================
Predicts product sales from multi-platform advertising spend (TV, Radio,
Newspaper), compares regression models with strict train/test separation
and cross-validation, analyzes channel impact/synergy, and generates
visualizations and actionable marketing insights.
"""

from pathlib import Path
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Advertising.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = OUTPUT_DIR / "best_sales_model.joblib"
METRICS_PATH = OUTPUT_DIR / "model_metrics.json"

FEATURE_COLS = ["TV", "Radio", "Newspaper"]
TARGET_COL = "Sales"
RANDOM_STATE = 42


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load the advertising dataset, drop redundant index columns, and audit data quality."""
    raw_df = pd.read_csv(csv_path)
    unnamed_cols = [c for c in raw_df.columns if c.startswith("Unnamed:") or c == ""]

    df = raw_df.drop(columns=unnamed_cols) if unnamed_cols else raw_df.copy()
    duplicate_count = int(df.duplicated().sum())
    missing_counts = df.isnull().sum().to_dict()
    zero_counts = {col: int((df[col] == 0).sum()) for col in df.columns}
    negative_counts = {col: int((df[col] < 0).sum()) for col in df.columns}

    # IQR outlier audit (retained in data since ad budgets can legitimately vary widely)
    outlier_counts = {}
    for col in df.columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_counts[col] = int(((df[col] < lower) | (df[col] > upper)).sum())

    audit = {
        "raw_shape": list(raw_df.shape),
        "clean_shape": list(df.shape),
        "dropped_columns": unnamed_cols,
        "missing_counts": {k: int(v) for k, v in missing_counts.items()},
        "duplicate_count": duplicate_count,
        "zero_counts": zero_counts,
        "negative_counts": negative_counts,
        "iqr_outlier_counts": outlier_counts,
    }
    return df, audit


def create_eda_plots(df: pd.DataFrame, output_dir: Path) -> None:
    """Generate EDA visualizations: distributions, correlations, and spend-vs-sales plots."""
    sns.set_theme(style="whitegrid", palette="colorblind")

    # 1. Target and feature distributions
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for ax, col, color in zip(axes.flat, [*FEATURE_COLS, TARGET_COL], colors):
        sns.histplot(df[col], kde=True, ax=ax, color=color, bins=20)
        unit = "k units" if col == TARGET_COL else "$k spend"
        ax.set_title(f"{col} Distribution ({unit})", fontsize=11, fontweight="bold")
        ax.set_xlabel(f"{col} ({unit})")
        ax.set_ylabel("Count")
    fig.suptitle("Feature & Target Distributions", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "01_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Correlation heatmap
    fig, ax = plt.subplots(figsize=(7, 5.5))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".3f", cmap="RdBu_r", center=0, square=True, ax=ax)
    ax.set_title("Correlation Matrix: Ad Spend vs Sales", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "02_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Spend vs Sales scatter + regression trend by platform
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, col, color in zip(axes, FEATURE_COLS, colors[:3]):
        sns.regplot(
            data=df,
            x=col,
            y=TARGET_COL,
            ax=ax,
            scatter_kws={"alpha": 0.7, "s": 35, "color": color},
            line_kws={"color": "#222222", "linewidth": 2},
        )
        r_val = df[col].corr(df[TARGET_COL])
        ax.set_title(f"{col} vs Sales (r = {r_val:.3f})", fontsize=11, fontweight="bold")
        ax.set_xlabel(f"{col} Spend ($k)")
        ax.set_ylabel("Sales (k units)" if col == "TV" else "")
    fig.suptitle("Advertising Channel Spend vs Product Sales", fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(output_dir / "03_channel_vs_sales.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_candidate_models() -> dict[str, Pipeline]:
    """Define baseline and candidate regression pipelines with leakage-safe preprocessing."""
    tv_radio_selector = ColumnTransformer(
        transformers=[("select_tv_radio", StandardScaler(), ["TV", "Radio"])],
        remainder="drop",
    )

    return {
        "Baseline (Mean)": Pipeline([
            ("model", DummyRegressor(strategy="mean")),
        ]),
        "Linear Regression (All 3)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Linear Regression (TV + Radio)": Pipeline([
            ("features", tv_radio_selector),
            ("model", LinearRegression()),
        ]),
        "Ridge Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "Lasso Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", Lasso(alpha=0.1, random_state=RANDOM_STATE)),
        ]),
        "Polynomial Regression (deg=2, Ridge)": Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "Random Forest": Pipeline([
            ("model", RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE)),
        ]),
        "Gradient Boosting": Pipeline([
            ("model", GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE)),
        ]),
    }


def regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard regression evaluation metrics."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_true, y_pred)),
    }


def bootstrap_test_ci(
    y_true: pd.Series, y_pred: np.ndarray, n_boot: int = 1000
) -> dict[str, list[float]]:
    """Compute 95% bootstrap confidence intervals for R^2 and RMSE on test predictions."""
    rng = np.random.default_rng(RANDOM_STATE)
    y_true_arr = np.asarray(y_true)
    n = len(y_true_arr)
    r2_scores, rmse_scores = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        r2_scores.append(r2_score(y_true_arr[idx], y_pred[idx]))
        rmse_scores.append(np.sqrt(mean_squared_error(y_true_arr[idx], y_pred[idx])))
    return {
        "r2_ci95": [float(np.percentile(r2_scores, 2.5)), float(np.percentile(r2_scores, 97.5))],
        "rmse_ci95": [float(np.percentile(rmse_scores, 2.5)), float(np.percentile(rmse_scores, 97.5))],
    }


def evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, np.ndarray]]:
    """Cross-validate all candidate models on train, fit on full train, and score on test."""
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "r2": "r2",
        "neg_rmse": "neg_root_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error",
    }

    models = build_candidate_models()
    rows = []
    predictions = {}

    for name, pipe in models.items():
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        pipe.fit(X_train, y_train)

        train_pred = pipe.predict(X_train)
        test_pred = pipe.predict(X_test)
        predictions[name] = test_pred

        train_m = regression_metrics(y_train, train_pred)
        test_m = regression_metrics(y_test, test_pred)

        rows.append({
            "Model": name,
            "CV_R2": float(np.mean(cv_res["test_r2"])),
            "CV_RMSE": float(-np.mean(cv_res["test_neg_rmse"])),
            "CV_MAE": float(-np.mean(cv_res["test_neg_mae"])),
            "Train_R2": train_m["r2"],
            "Train_RMSE": train_m["rmse"],
            "Test_R2": test_m["r2"],
            "Test_RMSE": test_m["rmse"],
            "Test_MAE": test_m["mae"],
            "Test_MAPE": test_m["mape"],
        })

    results_df = pd.DataFrame(rows).sort_values("CV_R2", ascending=False).reset_index(drop=True)
    return results_df, models, predictions


def create_model_plots(
    results_df: pd.DataFrame,
    best_name: str,
    best_model: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path,
) -> pd.DataFrame:
    """Visualize model comparison, actual-vs-predicted, residuals, and feature importance."""
    # 4. Model comparison bar chart (CV R^2 and Test RMSE)
    plot_df = results_df[results_df["Model"] != "Baseline (Mean)"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    sns.barplot(data=plot_df, y="Model", x="CV_R2", ax=axes[0], color="#2a7ab0")
    axes[0].set_title("5-Fold CV R² Score (Higher is Better)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("CV R²")
    axes[0].set_ylabel("")
    axes[0].set_xlim(max(0.75, plot_df["CV_R2"].min() - 0.05), 1.01)

    sns.barplot(data=plot_df, y="Model", x="Test_RMSE", ax=axes[1], color="#d95f02")
    axes[1].set_title("Held-Out Test RMSE (Lower is Better)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Test RMSE (k units)")
    axes[1].set_ylabel("")

    fig.suptitle("Regression Model Comparison", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "04_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 5. Actual vs Predicted & Residual Plot for best model
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)
    train_res = y_train - y_train_pred
    test_res = y_test - y_test_pred

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    axes[0].scatter(y_train, y_train_pred, alpha=0.65, label="Train", color="#1f77b4")
    axes[0].scatter(y_test, y_test_pred, alpha=0.85, label="Test", color="#d62728", marker="D")
    lims = [min(y_train.min(), y_test.min()) - 1, max(y_train.max(), y_test.max()) + 1]
    axes[0].plot(lims, lims, "k--", lw=1.5, label="Ideal Fit")
    axes[0].set_title(f"Actual vs Predicted Sales — {best_name}", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Actual Sales (k units)")
    axes[0].set_ylabel("Predicted Sales (k units)")
    axes[0].legend()

    axes[1].scatter(y_train_pred, train_res, alpha=0.65, label="Train", color="#1f77b4")
    axes[1].scatter(y_test_pred, test_res, alpha=0.85, label="Test", color="#d62728", marker="D")
    axes[1].axhline(0, color="black", linestyle="--", lw=1.5)
    axes[1].set_title(f"Residual Plot — {best_name}", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Predicted Sales (k units)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "05_actual_vs_predicted_residuals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 6. Permutation feature importance on held-out test set
    perm = permutation_importance(
        best_model, X_test, y_test, n_repeats=30, random_state=RANDOM_STATE, scoring="r2"
    )
    imp_df = pd.DataFrame({
        "Feature": FEATURE_COLS,
        "Importance_Mean": perm.importances_mean,
        "Importance_Std": perm.importances_std,
    }).sort_values("Importance_Mean", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(
        imp_df["Feature"][::-1],
        imp_df["Importance_Mean"][::-1],
        xerr=imp_df["Importance_Std"][::-1],
        color=["#2ca02c", "#ff7f0e", "#1f77b4"],
        capsize=4,
    )
    ax.set_title(f"Test-Set Permutation Importance ({best_name})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Decrease in R² when feature is shuffled")
    fig.tight_layout()
    fig.savefig(output_dir / "06_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return imp_df


def analyze_ad_impact_and_synergy(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    best_model: Pipeline,
    df: pd.DataFrame,
    output_dir: Path,
) -> dict:
    """Quantify marginal ad spend ROI, TV-Radio synergy, and future budget scenarios."""
    # Unscaled linear regression on training set for direct dollar-to-sales marginal coefficients
    ols = LinearRegression().fit(X_train, y_train)
    marginal_effects = {
        col: float(coef) for col, coef in zip(FEATURE_COLS, ols.coef_)
    }
    marginal_effects["Intercept"] = float(ols.intercept_)

    # 7. Synergy heatmap: predicted sales across TV x Radio spend (Newspaper fixed at median)
    tv_grid = np.linspace(df["TV"].min(), df["TV"].max(), 40)
    radio_grid = np.linspace(df["Radio"].min(), df["Radio"].max(), 40)
    tv_mesh, radio_mesh = np.meshgrid(tv_grid, radio_grid)
    news_med = float(df["Newspaper"].median())

    grid_df = pd.DataFrame({
        "TV": tv_mesh.ravel(),
        "Radio": radio_mesh.ravel(),
        "Newspaper": np.full(tv_mesh.size, news_med),
    })
    sales_surface = best_model.predict(grid_df).reshape(tv_mesh.shape)

    fig, ax = plt.subplots(figsize=(8.5, 6))
    contour = ax.contourf(tv_mesh, radio_mesh, sales_surface, levels=20, cmap="viridis")
    cbar = fig.colorbar(contour, ax=ax)
    cbar.set_label("Predicted Sales (k units)")
    ax.set_title(
        f"TV × Radio Spend Synergy Surface (Newspaper fixed at ${news_med:.1f}k)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("TV Advertising Spend ($k)")
    ax.set_ylabel("Radio Advertising Spend ($k)")
    fig.tight_layout()
    fig.savefig(output_dir / "07_tv_radio_synergy.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # What-if scenario predictions (same $200k total budget across different allocations)
    scenarios = pd.DataFrame([
        {"Scenario": "Balanced Current Mix", "TV": 140.0, "Radio": 30.0, "Newspaper": 30.0},
        {"Scenario": "TV-Heavy", "TV": 180.0, "Radio": 10.0, "Newspaper": 10.0},
        {"Scenario": "Newspaper-Heavy", "TV": 100.0, "Radio": 10.0, "Newspaper": 90.0},
        {"Scenario": "Optimized TV + Radio (No Newspaper)", "TV": 150.0, "Radio": 50.0, "Newspaper": 0.0},
    ])
    scenarios["Total_Budget_$k"] = scenarios[FEATURE_COLS].sum(axis=1)
    scenarios["Predicted_Sales_k_units"] = best_model.predict(scenarios[FEATURE_COLS])

    return {
        "linear_marginal_effects_per_1k_spend": marginal_effects,
        "scenarios": scenarios.to_dict(orient="records"),
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df, audit = load_and_clean_data(DATA_PATH)

    print("=== DATA AUDIT ===")
    print(json.dumps(audit, indent=2))
    print("\n=== SUMMARY STATISTICS ===")
    print(df.describe().round(3))

    create_eda_plots(df, OUTPUT_DIR)

    # Strict train/test split BEFORE fitting any preprocessing/scaling
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    results_df, models, predictions = evaluate_models(X_train, X_test, y_train, y_test)
    print("\n=== MODEL COMPARISON (sorted by 5-Fold CV R²) ===")
    print(results_df.to_string(index=False))

    # Select best model by CV R² (excluding baseline)
    best_name = str(results_df.iloc[0]["Model"])
    best_model = models[best_name]
    ci95 = bootstrap_test_ci(y_test, predictions[best_name])

    imp_df = create_model_plots(
        results_df, best_name, best_model, X_train, X_test, y_train, y_test, OUTPUT_DIR
    )
    print(f"\n=== TEST-SET PERMUTATION IMPORTANCE ({best_name}) ===")
    print(imp_df.to_string(index=False))

    impact = analyze_ad_impact_and_synergy(X_train, y_train, best_model, df, OUTPUT_DIR)
    print("\n=== LINEAR MARGINAL IMPACT (units in k per $1k spend) ===")
    print(json.dumps(impact["linear_marginal_effects_per_1k_spend"], indent=2))

    print("\n=== $200K BUDGET ALLOCATION SCENARIOS ===")
    print(pd.DataFrame(impact["scenarios"]).to_string(index=False))

    joblib.dump(best_model, MODEL_PATH)
    summary_payload = {
        "audit": audit,
        "best_model": best_name,
        "best_model_test_ci95": ci95,
        "model_results": results_df.to_dict(orient="records"),
        "permutation_importance": imp_df.to_dict(orient="records"),
        "impact_analysis": impact,
    }
    METRICS_PATH.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"\nSaved best model to {MODEL_PATH} and metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
