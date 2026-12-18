"""End-to-end CLI runner: clean data, export test split, train models, save plots, and build PDF report."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    ARTIFACTS_DIR,
    DATA_PATH,
    RANDOM_STATE,
    REPORT_PATH,
    TEST_DATA_PATH,
    TEST_SIZE,
    VISUALIZATIONS_DIR,
)
from data_preprocessing import clean_dataset, load_raw_data
from generate_report import generate_project_report
from model_training import train_and_select_models
from visualizations import (
    plot_actual_vs_predicted,
    plot_area_vs_price,
    plot_city_and_property_analysis,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_model_comparison,
    plot_price_distribution,
)


def export_test_csv() -> pd.DataFrame:
    """Export the deterministic 20% held-out test records to CSV."""
    raw_df = load_raw_data(DATA_PATH)
    _, test_raw = train_test_split(raw_df, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    test_raw = test_raw.reset_index(drop=True)
    test_raw.to_csv(TEST_DATA_PATH, index=False)
    return test_raw


def save_all_visualizations(summary: dict) -> None:
    """Generate and persist all EDA and model evaluation plots to visualizations/."""
    VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = load_raw_data(DATA_PATH)
    cleaned_df, _ = clean_dataset(raw_df)
    preds_df = pd.read_csv(ARTIFACTS_DIR / "test_predictions.csv")

    charts = {
        "price_distribution.png": plot_price_distribution(cleaned_df),
        "city_and_property_analysis.png": plot_city_and_property_analysis(cleaned_df),
        "area_vs_price.png": plot_area_vs_price(cleaned_df),
        "correlation_heatmap.png": plot_correlation_heatmap(cleaned_df),
        "model_comparison.png": plot_model_comparison(summary["metrics"]),
        "actual_vs_predicted.png": plot_actual_vs_predicted(preds_df, summary["best_model_name"]),
        "feature_importance.png": plot_feature_importance(summary["feature_importance"]["grouped"], top_n=12),
    }

    for filename, fig in charts.items():
        fig.savefig(VISUALIZATIONS_DIR / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    print("1/4 Exporting held-out test dataset CSV...")
    test_df = export_test_csv()
    print(f"    Saved {len(test_df)} rows -> {TEST_DATA_PATH.name}")

    print("2/4 Cleaning data, training Linear Regression & Random Forest, and evaluating models...")
    summary = train_and_select_models(DATA_PATH, ARTIFACTS_DIR)
    for model_name, metrics in summary["metrics"].items():
        print(
            f"    {model_name}: R2={metrics['r2']:.4f}, MAE={metrics['mae']:.4f}, "
            f"RMSE={metrics['rmse']:.4f}, CV_R2={metrics['cv_r2_mean']:.4f}"
        )
    print(f"    Selected Best Model: {summary['best_model_name']}")

    print("3/4 Generating EDA and model evaluation plots in visualizations/...")
    save_all_visualizations(summary)
    print(f"    Saved 7 charts -> {VISUALIZATIONS_DIR}")

    print("4/4 Building Project Report PDF...")
    report_file = generate_project_report(REPORT_PATH, VISUALIZATIONS_DIR, ARTIFACTS_DIR)
    print(f"    Saved report -> {report_file.name}")


if __name__ == "__main__":
    main()
