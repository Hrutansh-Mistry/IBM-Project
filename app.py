"""Modern Streamlit dashboard for the House Price Prediction System."""

from __future__ import annotations

from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from config import ARTIFACTS_DIR, CURRENT_YEAR, DATA_PATH, QUALITY_TO_LOCALITY
from data_preprocessing import clean_dataset, load_raw_data
from model_training import load_training_summary, train_and_select_models
from predictor import (
    build_feature_row,
    find_comparable_properties,
    load_trained_models,
    predict_house_price,
)
from visualizations import (
    plot_actual_vs_predicted,
    plot_area_vs_price,
    plot_city_and_property_analysis,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_model_comparison,
    plot_price_distribution,
)

st.set_page_config(
    page_title="House Price Prediction System",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main {
        background-color: #F8FAFC;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #2563EB 100%);
        padding: 1.75rem 2rem;
        border-radius: 16px;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.14);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #DBEAFE;
        margin: 0;
    }
    .badge-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.25);
        color: #FFFFFF;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-top: 0.8rem;
        margin-right: 0.45rem;
    }
    .prediction-card {
        background: linear-gradient(135deg, #EFF6FF 0%, #FFFFFF 100%);
        border: 1px solid #BFDBFE;
        border-left: 6px solid #2563EB;
        border-radius: 14px;
        padding: 1.4rem 1.6rem;
        box-shadow: 0 6px 18px rgba(37, 99, 235, 0.08);
        margin-bottom: 1rem;
    }
    .prediction-label {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #1D4ED8;
        margin-bottom: 0.25rem;
    }
    .prediction-value {
        font-size: 2.35rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
    }
    .prediction-sub {
        font-size: 0.95rem;
        color: #475569;
        margin-top: 0.4rem;
    }
    .metric-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_cleaned_data() -> pd.DataFrame:
    raw_df = load_raw_data(DATA_PATH)
    cleaned_df, _ = clean_dataset(raw_df)
    return cleaned_df


@st.cache_resource(show_spinner="Training ML models and preparing evaluation metrics...")
def get_model_summary() -> dict:
    return load_training_summary(ARTIFACTS_DIR)


@st.cache_resource(show_spinner=False)
def get_trained_models() -> dict:
    return load_trained_models(ARTIFACTS_DIR)


@st.cache_data(show_spinner=False)
def get_test_predictions() -> pd.DataFrame:
    return pd.read_csv(ARTIFACTS_DIR / "test_predictions.csv")


def _fig_to_png(fig: plt.Figure) -> bytes:
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def get_performance_charts(metrics: dict, feature_importance_grouped: list, best_model: str, test_preds_df: pd.DataFrame) -> dict[str, bytes]:
    return {
        "comparison": _fig_to_png(plot_model_comparison(metrics)),
        "actual_vs_pred": _fig_to_png(plot_actual_vs_predicted(test_preds_df, best_model)),
        "importance": _fig_to_png(plot_feature_importance(feature_importance_grouped, top_n=12)),
    }


@st.cache_data(show_spinner=False)
def get_eda_charts(df: pd.DataFrame, cities_key: tuple[str, ...]) -> dict[str, bytes]:
    return {
        "price_dist": _fig_to_png(plot_price_distribution(df)),
        "city_prop": _fig_to_png(plot_city_and_property_analysis(df)),
        "area_price": _fig_to_png(plot_area_vs_price(df)),
        "corr": _fig_to_png(plot_correlation_heatmap(df)),
    }


def format_inr(lakhs: float) -> str:
    """Format INR Lakhs value cleanly into Lakhs or Crores."""
    if lakhs >= 100.0:
        return f"₹{lakhs:,.2f} Lakhs (₹{lakhs / 100.0:.2f} Cr)"
    return f"₹{lakhs:,.2f} Lakhs"


def main() -> None:
    summary = get_model_summary()
    trained_models = get_trained_models()
    cleaned_df = get_cleaned_data()
    test_preds_df = get_test_predictions()

    best_model = summary["best_model_name"]
    metrics = summary["metrics"]
    best_metrics = metrics[best_model]
    defaults = summary["feature_defaults"]
    cleaning = summary["cleaning_report"]

    # Sidebar status and controls
    with st.sidebar:
        st.header("System Controls")
        st.markdown(
            f"**Selected Model:** `{best_model}`  \n"
            f"**Test R² Score:** `{best_metrics['r2']:.4f}`  \n"
            f"**Test MAE:** `₹{best_metrics['mae']:.2f} L`  \n"
            f"**Test RMSE:** `₹{best_metrics['rmse']:.2f} L`"
        )
        st.divider()
        if st.button("Retrain Models on Dataset", width="stretch"):
            with st.spinner("Re-running preprocessing and model training..."):
                train_and_select_models(DATA_PATH, ARTIFACTS_DIR)
                st.cache_resource.clear()
                st.cache_data.clear()
            st.success("Models retrained successfully.")
            st.rerun()

        st.divider()
        st.caption(
            "Dataset Schema Mapping: Living Area → Carpet Area (Sq.Ft.), "
            "Lot Area → Super Area (Sq.Ft.), Year Built → Property Age, "
            "Overall Quality → Locality Tier, Garage Capacity → Parking."
        )

    # Hero Header
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">🏠 House Price Prediction System</div>
            <p class="hero-subtitle">
                End-to-End Machine Learning Valuation Dashboard trained on {cleaning['cleaned_rows']:,} residential listings
            </p>
            <div>
                <span class="badge-pill">Champion Model: {best_model}</span>
                <span class="badge-pill">R² Score: {best_metrics['r2']:.4f}</span>
                <span class="badge-pill">RMSE: ₹{best_metrics['rmse']:.2f} Lakhs</span>
                <span class="badge-pill">MAE: ₹{best_metrics['mae']:.2f} Lakhs</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_predict, tab_performance, tab_eda = st.tabs(
        ["🎯 Price Predictor", "📊 Model Performance & Feature Importance", "🔍 Data & Visualizations"]
    )

    # ------------------------------------------------------------------
    # TAB 1: PRICE PREDICTOR
    # ------------------------------------------------------------------
    with tab_predict:
        left_col, right_col = st.columns([1.15, 1.0], gap="large")

        with left_col:
            st.subheader("Property Valuation Input Form")
            st.caption("Enter the core property details below to estimate market value.")

            with st.form("prediction_form"):
                c1, c2 = st.columns(2)
                with c1:
                    living_area = st.number_input(
                        "Living Area (Sq.Ft.)",
                        min_value=300,
                        max_value=5000,
                        value=int(defaults["Carpet_Area_SqFt"]["median"]),
                        step=50,
                        help="Mapped to Carpet_Area_SqFt in train.csv",
                    )
                    bedrooms = st.number_input(
                        "Number of Bedrooms (BHK)",
                        min_value=1,
                        max_value=10,
                        value=int(defaults["BHK"]["median"]),
                        step=1,
                    )
                    year_built = st.number_input(
                        "Year Built",
                        min_value=1980,
                        max_value=CURRENT_YEAR,
                        value=CURRENT_YEAR - int(defaults["Age_of_Property"]["median"]),
                        step=1,
                        help=f"Automatically converted to Age_of_Property relative to {CURRENT_YEAR}.",
                    )
                    garage_capacity = st.selectbox(
                        "Garage Capacity (Parking Spaces)",
                        options=[0, 1, 2, 3],
                        index=min(int(defaults["Parking"]["median"]), 3),
                    )

                with c2:
                    lot_area = st.number_input(
                        "Lot / Super Area (Sq.Ft.)",
                        min_value=350,
                        max_value=6000,
                        value=int(defaults["Super_Area_SqFt"]["median"]),
                        step=50,
                        help="Mapped to Super_Area_SqFt in train.csv (automatically >= Living Area).",
                    )
                    bathrooms = st.number_input(
                        "Number of Bathrooms",
                        min_value=1,
                        max_value=10,
                        value=int(defaults["Bathrooms"]["median"]),
                        step=1,
                    )
                    overall_quality = st.selectbox(
                        "Overall Quality (Locality Tier)",
                        options=list(QUALITY_TO_LOCALITY.keys()),
                        index=1,
                        help="Mapped to Locality_Type (Affordable, Mid-Range, Premium).",
                    )
                    city = st.selectbox(
                        "City",
                        options=defaults["City"]["options"],
                        index=defaults["City"]["options"].index(defaults["City"]["mode"]),
                    )

                with st.expander("Additional Location & Property Specifications (Optional)", expanded=False):
                    e1, e2, e3 = st.columns(3)
                    with e1:
                        property_type = st.selectbox(
                            "Property Type",
                            options=defaults["Property_Type"]["options"],
                            index=defaults["Property_Type"]["options"].index(
                                defaults["Property_Type"]["mode"]
                            ),
                        )
                        furnishing_status = st.selectbox(
                            "Furnishing Status",
                            options=defaults["Furnishing_Status"]["options"],
                            index=defaults["Furnishing_Status"]["options"].index(
                                defaults["Furnishing_Status"]["mode"]
                            ),
                        )
                    with e2:
                        distance_to_metro = st.slider(
                            "Distance to Metro (km)",
                            min_value=0.0,
                            max_value=25.0,
                            value=float(round(defaults["Distance_to_Metro_km"]["median"], 1)),
                            step=0.5,
                        )
                        distance_to_center = st.slider(
                            "Distance to City Center (km)",
                            min_value=0.5,
                            max_value=35.0,
                            value=float(round(defaults["Distance_to_City_Center_km"]["median"], 1)),
                            step=0.5,
                        )
                    with e3:
                        total_floors = st.number_input(
                            "Total Floors",
                            min_value=1,
                            max_value=40,
                            value=int(defaults["Total_Floors"]["median"]),
                            step=1,
                        )
                        floor_number = st.number_input(
                            "Floor Number",
                            min_value=1,
                            max_value=40,
                            value=int(defaults["Floor_Number"]["median"]),
                            step=1,
                        )
                        lift_available = st.checkbox(
                            "Lift Available",
                            value=bool(round(defaults["Lift_Available"]["median"])),
                        )
                        gated_community = st.checkbox(
                            "Gated Community",
                            value=bool(round(defaults["Gated_Community"]["median"])),
                        )

                submitted = st.form_submit_button(
                    "Predict House Price", type="primary", width="stretch"
                )

        input_df = build_feature_row(
            living_area=living_area,
            lot_area=lot_area,
            bedrooms=bedrooms,
            bathrooms=bathrooms,
            year_built=year_built,
            overall_quality=overall_quality,
            garage_capacity=garage_capacity,
            city=city,
            property_type=property_type,
            furnishing_status=furnishing_status,
            distance_to_metro_km=distance_to_metro,
            distance_to_city_center_km=distance_to_center,
            floor_number=floor_number,
            total_floors=total_floors,
            lift_available=lift_available,
            gated_community=gated_community,
        )
        prediction = predict_house_price(
            input_df, best_model, metrics, ARTIFACTS_DIR, models=trained_models
        )

        with right_col:
            st.subheader("Estimated Market Valuation")
            if lot_area < living_area:
                st.info(
                    f"Lot/Super Area was adjusted to match Living Area ({living_area:,} Sq.Ft.) "
                    "to maintain a valid physical ratio."
                )

            price_lakhs = prediction["predicted_price_lakhs"]
            price_inr = prediction["predicted_price_inr"]
            effective_super = max(lot_area, living_area)
            price_per_sqft = (price_inr / effective_super) if effective_super > 0 else 0.0

            st.markdown(
                f"""
                <div class="prediction-card">
                    <div class="prediction-label">Predicted House Price ({prediction['best_model_name']})</div>
                    <div class="prediction-value">{format_inr(price_lakhs)}</div>
                    <div class="prediction-sub">
                        Approx. <strong>₹{price_inr:,}</strong> &nbsp;|&nbsp;
                        Expected Range: <strong>₹{prediction['range_low_lakhs']:,.2f}L – ₹{prediction['range_high_lakhs']:,.2f}L</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            k1, k2, k3 = st.columns(3)
            k1.metric("Rate per Sq.Ft.", f"₹{price_per_sqft:,.0f}")
            k2.metric("Property Age", f"{max(0, CURRENT_YEAR - year_built)} yrs")
            k3.metric(
                "Living / Super Ratio",
                f"{min(living_area, effective_super) / effective_super:.0%}",
            )

            st.markdown("#### Model-by-Model Estimate")
            m1, m2 = st.columns(2)
            m1.metric(
                "Random Forest Regressor" + (" ★" if best_model == "Random Forest Regressor" else ""),
                f"₹{prediction['random_forest_lakhs']:,.2f} Lakhs",
            )
            m2.metric(
                "Linear Regression" + (" ★" if best_model == "Linear Regression" else ""),
                f"₹{prediction['linear_regression_lakhs']:,.2f} Lakhs",
            )

            if submitted:
                st.toast("Valuation updated using current property inputs.", icon="✅")

            st.markdown("#### Closest Comparable Properties in Dataset")
            comparables = find_comparable_properties(cleaned_df, input_df, top_k=5)
            st.dataframe(comparables, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 2: MODEL PERFORMANCE & FEATURE IMPORTANCE
    # ------------------------------------------------------------------
    with tab_performance:
        st.subheader("Model Comparison & Automated Selection")
        st.success(
            f"**Selected Model: {best_model}** — chosen automatically based on highest test R² "
            f"({best_metrics['r2']:.4f}) and lowest RMSE (₹{best_metrics['rmse']:.2f} Lakhs) "
            f"across {summary['test_samples']} held-out test records."
        )

        comp_rows = []
        for name, m in metrics.items():
            comp_rows.append(
                {
                    "Model": f"{name} (Selected)" if name == best_model else name,
                    "R² Score": m["r2"],
                    "5-Fold CV R²": f"{m['cv_r2_mean']:.4f} ± {m['cv_r2_std']:.4f}",
                    "MAE (INR Lakhs)": m["mae"],
                    "RMSE (INR Lakhs)": m["rmse"],
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

        perf_charts = get_performance_charts(
            metrics, summary["feature_importance"]["grouped"], best_model, test_preds_df
        )
        st.image(perf_charts["comparison"], width="stretch")

        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            st.markdown("#### Actual vs. Predicted & Residuals")
            st.image(perf_charts["actual_vs_pred"], width="stretch")
        with col_b:
            st.markdown("#### Feature Importance (Random Forest)")
            st.image(perf_charts["importance"], width="stretch")

        with st.expander("Detailed Encoded Feature Weights & Importances"):
            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**Top 15 Encoded Random Forest Importances**")
                rf_detail = pd.DataFrame(summary["feature_importance"]["detailed"])
                rf_detail["importance_pct"] = (rf_detail["importance"] * 100).round(2)
                st.dataframe(
                    rf_detail[["feature", "importance_pct"]].rename(
                        columns={"feature": "Encoded Feature", "importance_pct": "Importance (%)"}
                    ),
                    width="stretch",
                    hide_index=True,
                )
            with d2:
                st.markdown("**Top 15 Linear Regression Standardized Coefficients**")
                lr_detail = pd.DataFrame(summary["linear_coefficients"])
                st.dataframe(
                    lr_detail[["feature", "coefficient"]].rename(
                        columns={"feature": "Encoded Feature", "coefficient": "Coefficient (₹ Lakhs)"}
                    ),
                    width="stretch",
                    hide_index=True,
                )

    # ------------------------------------------------------------------
    # TAB 3: DATA CLEANING & VISUALIZATIONS
    # ------------------------------------------------------------------
    with tab_eda:
        st.subheader("Data Cleaning & Preprocessing Summary")
        c_col1, c_col2, c_col3, c_col4 = st.columns(4)
        c_col1.metric("Raw Rows", f"{cleaning['raw_rows']:,}")
        c_col2.metric("Cleaned Rows", f"{cleaning['cleaned_rows']:,}")
        c_col3.metric("Duplicates Removed", f"{cleaning['duplicates_removed']}")
        c_col4.metric(
            "Categorical Columns Encoded",
            f"{len(cleaning['categorical_columns'])}",
        )

        st.markdown(
            "- **Missing-Value Strategy:** Numeric features use `SimpleImputer(strategy='median')`; "
            "categorical features use `SimpleImputer(strategy='most_frequent')` inside the scikit-learn pipeline.\n"
            f"- **Categorical Encoding:** `OneHotEncoder(handle_unknown='ignore')` applied to "
            f"`{', '.join(cleaning['categorical_columns'])}`.\n"
            f"- **Engineered Features:** `{', '.join(cleaning['engineered_columns'])}`."
        )

        st.divider()
        st.subheader("Exploratory Visualizations")
        filter_cities = st.multiselect(
            "Filter Visualizations by City",
            options=sorted(cleaned_df["City"].unique().tolist()),
            default=sorted(cleaned_df["City"].unique().tolist()),
        )
        filtered_df = cleaned_df[cleaned_df["City"].isin(filter_cities)] if filter_cities else cleaned_df

        eda_charts = get_eda_charts(filtered_df, tuple(sorted(filter_cities)))
        st.image(eda_charts["price_dist"], width="stretch")
        st.image(eda_charts["city_prop"], width="stretch")
        st.image(eda_charts["area_price"], width="stretch")
        st.image(eda_charts["corr"], width="stretch")

        with st.expander("Preview Cleaned Dataset (`train.csv`)"):
            st.dataframe(filtered_df.head(100), width="stretch")


if __name__ == "__main__":
    main()
