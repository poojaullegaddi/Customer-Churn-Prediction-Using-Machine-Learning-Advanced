# Telco Customer Churn — End-to-End Data Science Project

An end-to-end customer churn classification project built with Python, Pandas, scikit-learn, XGBoost, SHAP, and Streamlit. The project covers data acquisition, data-quality checks, exploratory data analysis, feature engineering, preprocessing, model comparison, hyperparameter tuning, threshold selection, holdout evaluation, explainability, and an interactive dashboard.

## Dataset (read this first)

This version uses the **IBM Telco Customer Churn public sample dataset**, not the synthetic dataset from the earlier version of this project.

- 7,043 rows and 21 original columns.
- The data describes a fictional telecommunications company and is intended as a public sample for learning/analysis; it is not a live production customer database.
- Target: `Churn` (`Yes` / `No`).
- Source CSV: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
- Source repository: https://github.com/IBM/telco-customer-churn-on-icp4d
- The downloader verifies the SHA-256 checksum before saving the file.

**Internet is required for the first run** so the project can download the public CSV. After it has been downloaded, subsequent runs can use the local verified copy.

The source CSV is not included in this ZIP; it is downloaded automatically. This keeps the repository small and preserves a reproducible data-acquisition step.

## Project capabilities

1. **Data acquisition and validation**
   - Downloads the IBM sample CSV.
   - Verifies the expected SHA-256 checksum.
   - Checks the required schema and duplicate customer IDs.
   - Converts `TotalCharges` to numeric and handles blank values.

2. **Exploratory data analysis**
   - Target class distribution.
   - Churn rate by contract, payment method, and service.
   - Tenure and monthly-charge comparisons.
   - Numeric correlation heatmap.
   - Exports a data profile and data-quality audit.

3. **Feature engineering**
   - Service count.
   - Internet-service indicator.
   - Month-to-month contract indicator.
   - Electronic-check payment indicator.
   - Tenure bands.
   - Monthly charges per tenure month.

4. **Leakage-safe machine learning**
   - Numeric median imputation and scaling.
   - Categorical most-frequent imputation and one-hot encoding.
   - Preprocessing is fitted inside each cross-validation fold.

5. **Model comparison**
   - Logistic Regression.
   - Decision Tree.
   - Random Forest.
   - Gradient Boosting.
   - XGBoost.
   - Five-fold stratified cross-validation with ROC-AUC.

6. **Model tuning and evaluation**
   - RandomizedSearchCV tunes the best baseline model family.
   - A validation set selects the F1-based decision threshold.
   - The final test partition is kept separate from model and threshold selection.
   - Reports accuracy, precision, recall, F1, ROC-AUC, PR-AUC and confusion matrix.

7. **Explainability**
   - Permutation feature importance.
   - SHAP summary plot computed on the transformed numeric feature matrix (the fitted preprocessing step is applied before SHAP, so categorical string columns are not passed to the explainer). If SHAP itself fails, the core evaluation still finishes and the reason is recorded in `reports/test_metrics.json`).

8. **Interactive dashboard**
   - EDA charts and churn-rate breakdowns.
   - Model performance metrics.
   - Confusion matrix and feature importance.
   - Customer profile form for estimated churn probability.

## Setup on Windows (VS Code)

Recommended Python version: **Python 3.11**.

### A. Extract and open

1. Extract `Customer_Churn_Prediction_Advanced.zip`.
2. Open the extracted `customer-churn-prediction-v2` folder in VS Code.
3. Select **Terminal → New Terminal**.
4. Confirm that the terminal is at the project root (the folder containing `run_pipeline.py` and `requirements.txt`).

### B. Create and activate a clean virtual environment

For **Command Prompt (cmd)**:

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
```

For **PowerShell**:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

The terminal should show `(.venv)` at the beginning.

### C. Install dependencies

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This project pins compatible package versions, including NumPy, PyArrow, scikit-learn, XGBoost, SHAP, and Streamlit.

### D. Run the full pipeline

```cmd
python run_pipeline.py
```

The script runs, in order:
- Dataset download and checksum verification.
- EDA and data-quality reporting.
- Baseline model comparison.
- Hyperparameter tuning of the top baseline model.
- Validation-based threshold selection.
- Final holdout evaluation and explainability outputs.

The first run can take several minutes because cross-validation, randomized hyperparameter search, and SHAP explanations require computation.

### E. Launch the dashboard

```cmd
streamlit run app.py
```

Open the local URL printed in the terminal, usually `http://localhost:8501`.

### F. Run tests

```cmd
python -m pytest -v
```

## Run individual steps

```cmd
python -m src.data
python -m src.eda
python -m src.train
python -m src.evaluate
```

Run them in that order. `python run_pipeline.py` is the recommended command because it executes all steps in the correct order.

## Generated outputs

| Path | Contents |
|---|---|
| `data/raw/Telco-Customer-Churn.csv` | Downloaded and checksum-verified raw data |
| `artifacts/best_model.joblib` | Fitted preprocessing + model pipeline |
| `artifacts/metadata.json` | Model name, threshold, tuned parameters and feature metadata |
| `reports/data_profile.json` | Dataset size, churn rate and data-quality summary |
| `reports/data_quality_audit.csv` | Missing-value audit |
| `reports/model_comparison.csv` | Cross-validation model comparison |
| `reports/test_metrics.json` | Final holdout metrics |
| `reports/classification_report.txt` | Per-class precision, recall and F1 |
| `reports/permutation_importance.csv` | Permutation feature importance |
| `reports/figures/` | EDA and model evaluation charts |

## Important interpretation and limitations

- The IBM dataset represents a **fictional telecom company**. It is a public sample dataset, not production customer data.
- It is a cross-sectional labelled snapshot, not a monthly time-series dataset. Do not describe the model as a proven forecast for a specific future month.
- A predicted churn probability is a model estimate, not a guarantee.
- A classification threshold trades off precision and recall. The threshold is selected using validation data, not the test set.
- Permutation importance and SHAP show model associations/contributions; they do not establish causation.
- Results depend on the train/test split, data preparation, and model configuration. Always quote the metrics generated by your own run.

## Suggested GitHub repository description

End-to-end telecom customer churn analysis and prediction using Python, Pandas, scikit-learn, XGBoost, cross-validation, hyperparameter tuning, SHAP explainability, and Streamlit.

## Suggested resume entry (use only after your own run)

**Telco Customer Churn Prediction | Python, Pandas, Scikit-learn, XGBoost, SHAP, Streamlit**
- Analyzed the IBM Telco Customer Churn sample dataset, performing data-quality checks, exploratory analysis, and feature engineering to identify customer churn patterns.
- Built and compared Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost classifiers using stratified cross-validation and tuned the top-performing model with RandomizedSearchCV.
- Evaluated the selected model using precision, recall, F1-score, ROC-AUC, and PR-AUC; added permutation importance and SHAP-based explainability.
- Developed an interactive Streamlit dashboard for churn analysis, model evaluation, and customer-level risk scoring.

Do not add performance numbers to the resume until you have run this version and verified the values in `reports/test_metrics.json`.
