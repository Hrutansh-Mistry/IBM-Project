# House Price Prediction System

An end-to-end Machine Learning web application that predicts residential house prices from the provided **train.csv** dataset (2,000 residential property listings across 8 Indian cities).

---

## Project Highlights

- **Automated Data Cleaning & Preprocessing:** Validates `train.csv` (`2,000` records, `18` columns), removes identifier/duplicate entries, enforces physical bounds (`Carpet_Area_SqFt <= Super_Area_SqFt`, `Floor_Number <= Total_Floors`), imputes missing numeric/categorical values (`SimpleImputer`), one-hot encodes categorical columns (`OneHotEncoder`), and engineers domain ratios (`Carpet_to_Super_Ratio`, `Floor_Ratio`, `Area_per_BHK`).
- **Multi-Model Benchmarking & Selection:** Trains and compares **Linear Regression** and **Random Forest Regressor** on an 80/20 split (`1,600` training / `400` testing) using **R² Score**, **MAE**, **RMSE**, and **5-Fold Cross-Validation R²**.
- **Model Persistence:** Automatically selects the better-performing model (**Random Forest Regressor — 0.9302 R²**) and saves trained pipelines and metrics in `artifacts/`.
- **Interactive Streamlit Dashboard:** Features an intuitive property valuation input form (Living Area, Lot/Super Area, Bedrooms, Bathrooms, Year Built, Overall Quality, Garage Capacity + optional specifications), predicted price & interval, comparable properties lookup, model comparison charts, feature importance, and EDA visualizations.
- **Project Report & Saved Visuals:** Generates `House_Price_Prediction_Project_Report.pdf`, held-out test split `House Price Prediction System_test.csv`, and high-resolution plots in `visualizations/`.

---

## Project Files

```text
House Price Prediction System/
├── app.py                                       # Interactive Streamlit web dashboard
├── config.py                                    # Centralized paths, feature schemas, and UI mappings
├── data_preprocessing.py                        # Cleaning, missing-value imputation, encoding, feature engineering
├── model_training.py                            # Linear Regression & Random Forest training & evaluation
├── predictor.py                                 # Inference helper & comparable-property matcher
├── visualizations.py                            # Matplotlib & Seaborn EDA & model evaluation plots
├── generate_report.py                           # Generates the 5-page ML Project Report PDF
├── run_training.py                              # End-to-end CLI pipeline (test CSV, models, plots, PDF report)
├── requirements.txt                             # Required Python libraries
├── README.md                                    # Project documentation
├── train.csv                                    # Provided residential housing dataset (2,000 rows)
├── House Price Prediction System_test.csv       # Held-out 20% test split (400 rows)
├── House_Price_Prediction_Project_Report.pdf    # 5-page ML project report with evaluation & charts
├── artifacts/                                   # Saved trained .joblib models, predictions & metrics JSON
└── visualizations/                              # Generated EDA, performance & feature importance PNG plots
```

---

## Model Evaluation Summary (Test Set: 400 Properties)

| Model | Test R² Score | 5-Fold CV R² | MAE (INR Lakhs) | RMSE (INR Lakhs) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest Regressor** | **0.9302** | **0.9191 ± 0.0101** | **12.8172** | **17.9936** | **Selected Best Model** |
| **Linear Regression** | 0.9020 | 0.8857 ± 0.0079 | 15.2491 | 21.3267 | Baseline |

**Selected Best Model:** `Random Forest Regressor` (`artifacts/best_model.joblib`)

---

## Input Form Feature Mapping (`train.csv`)

| UI Input Field | Dataset Feature | Notes |
| :--- | :--- | :--- |
| Living Area | `Carpet_Area_SqFt` | Usable indoor living area in Sq.Ft. |
| Lot / Super Area | `Super_Area_SqFt` | Total built-up / super area in Sq.Ft. |
| Number of Bedrooms | `BHK` | Bedroom count (1–6+) |
| Number of Bathrooms | `Bathrooms` | Bathroom count |
| Year Built | `Age_of_Property` | Converted automatically relative to current year |
| Overall Quality | `Locality_Type` | Mapped to `Affordable`, `Mid-Range`, `Premium` |
| Garage Capacity | `Parking` | Parking spaces (`0`, `1`, `2`, `3`) |

---

## How to Run Locally

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Data Cleaning, Training, Visualizations & Report Generation

```bash
python run_training.py
```

### 4. Launch the Interactive Streamlit Web App

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`) in your browser.
