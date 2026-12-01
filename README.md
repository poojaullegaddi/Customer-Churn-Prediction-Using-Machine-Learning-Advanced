# Customer Churn Prediction Using Machine Learning

An end-to-end machine learning project that predicts customer churn using classification algorithms. The project includes data preprocessing, exploratory data analysis (EDA), feature engineering, model comparison, hyperparameter tuning, model evaluation, explainable AI, and an interactive Streamlit dashboard.

## Project Overview

Customer churn occurs when customers stop using a company's products or services. For subscription-based businesses, identifying customers who are likely to leave is important for improving customer retention.

This project uses the **IBM Telco Customer Churn dataset** to build a machine learning model that predicts whether a customer is likely to leave a telecommunications service.

The objective is to identify potential churn customers and understand the factors associated with customer churn.

## Business Problem

Telecommunication companies face challenges in retaining customers. Losing customers can affect revenue and increase customer acquisition costs.

Instead of identifying churn only after a customer leaves, a machine learning model can estimate the probability of churn in advance.

This project addresses the following questions:

- Which customers are more likely to churn?
- What customer characteristics are associated with churn?
- Which machine learning algorithm performs best?
- How accurately can the model identify potential churn customers?
- How can the prediction results support customer retention strategies?

## Project Objectives

- Analyze customer data to understand churn patterns.
- Clean and preprocess raw customer data.
- Perform exploratory data analysis.
- Create meaningful features for model training.
- Compare multiple classification algorithms.
- Perform hyperparameter tuning.
- Evaluate the final model using appropriate classification metrics.
- Interpret model predictions using feature importance and SHAP.
- Build an interactive dashboard using Streamlit.

## Dataset

**Dataset:** IBM Telco Customer Churn

**Source:** [IBM Telco Customer Churn Dataset](https://github.com/IBM/telco-customer-churn-on-icp4d)

Dataset characteristics:

| Attribute | Value |
|---|---:|
| Total customer records | 7,043 |
| Original columns | 21 |
| Churned customers | 1,869 |
| Customers who stayed | 5,174 |
| Churn rate | 26.5% |
| Target variable | Churn |

The target column is `Churn`:

- `Yes` = 1 (Customer churned)
- `No` = 0 (Customer stayed)

The `customerID` column is excluded from model training because it is an identifier rather than a useful predictive feature.

For more information, see [`docs/DATASET.md`](docs/DATASET.md).

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Model Explainability | SHAP |
| Model Persistence | Joblib |
| Dashboard | Streamlit |
| Testing | Pytest |

## Machine Learning Workflow

The project follows an end-to-end machine learning workflow:

1. **Data Collection:** Download and load the IBM Telco Customer Churn dataset.
2. **Data Validation:** Verify the dataset structure, expected columns, and duplicate customer IDs.
3. **Data Preprocessing:** Handle missing values and convert categorical target labels into numerical values.
4. **Exploratory Data Analysis:** Analyze customer characteristics and identify churn patterns.
5. **Feature Engineering:** Create additional features such as service count, tenure bands, and customer charge-related features.
6. **Data Splitting:** Split the dataset into training, validation, and testing sets using stratification.
7. **Preprocessing Pipeline:** Apply numerical imputation, standardization, categorical imputation, and one-hot encoding.
8. **Model Training:** Train and compare five classification algorithms.
9. **Hyperparameter Tuning:** Optimize the selected model using RandomizedSearchCV.
10. **Threshold Optimization:** Select a classification threshold using validation data and F1-score.
11. **Model Evaluation:** Evaluate the final model on unseen test data.
12. **Explainability:** Analyze feature importance and SHAP values.
13. **Dashboard:** Build an interactive Streamlit application for customer churn prediction.

## Machine Learning Algorithms

The following classification algorithms were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost

### Model Comparison

The models were compared using 5-fold stratified cross-validation with ROC-AUC as the evaluation metric.

| Model | Mean CV ROC-AUC | Standard Deviation |
|---|---:|---:|
| Logistic Regression | 0.8466 | 0.0100 |
| Decision Tree | 0.7794 | 0.0143 |
| Random Forest | 0.8392 | 0.0095 |
| Gradient Boosting | 0.8423 | 0.0103 |
| XGBoost | 0.8440 | 0.0107 |

**Selected baseline model:** Logistic Regression

The selected model was further optimized using hyperparameter tuning.

## Final Model Performance

The tuned Logistic Regression model was evaluated on a separate holdout test dataset containing 1,409 customer records.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 77.93% |
| Precision | 57.02% |
| Recall | 68.45% |
| F1-score | 62.21% |
| ROC-AUC | 0.8462 |
| PR-AUC (Average Precision) | 0.6646 |

The classification threshold selected using validation data was approximately **0.62**.

### Confusion Matrix

| | Predicted Stayed | Predicted Churn |
|---|---:|---:|
| Actual Stayed | 842 | 193 |
| Actual Churn | 118 | 256 |

### Model Interpretation

- **Accuracy:** Approximately 77.9% of test predictions were correct.
- **Precision:** Of the customers predicted to churn, approximately 57% actually churned.
- **Recall:** The model identified approximately 68.4% of actual churn customers.
- **F1-score:** Provides a balance between precision and recall.
- **ROC-AUC:** Measures how effectively the model distinguishes between churn and non-churn customers.
- **PR-AUC:** Summarizes the precision-recall trade-off, which is useful when working with imbalanced classes.

## Exploratory Data Analysis

The exploratory analysis examines relationships between customer characteristics and churn.

Some observed patterns include:

- Month-to-month contract customers show higher churn rates than customers with longer contracts.
- Customers with shorter tenure are more concentrated among churned customers.
- Customers using electronic check payments show higher observed churn rates.
- Customer charges and service-related characteristics provide additional information for understanding churn.

These are observed associations in the dataset and should not be interpreted as proof of causation.

## Interactive Streamlit Dashboard

The project includes an interactive dashboard built using Streamlit.

Dashboard capabilities:

- View customer churn statistics.
- Explore exploratory data analysis visualizations.
- Review model evaluation metrics.
- Examine confusion matrix and model performance.
- View feature importance and explainability results when available.
- Enter customer details to obtain an estimated churn probability.
- Classify customers into higher or lower estimated churn risk based on the selected threshold.

### Run the Dashboard

```bash
python -m streamlit run app.py
```

The dashboard will generally open at:

```text
http://localhost:8501
```

## Project Structure

```text
customer-churn-prediction-v2/
│
├── app.py
├── run_pipeline.py
├── requirements.txt
├── README.md
│
├── data/
│   └── raw/
│
├── artifacts/
│
├── reports/
│   └── figures/
│
├── docs/
│   ├── DATASET.md
│   └── PROJECT_WALKTHROUGH.md
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── eda.py
│   ├── modeling.py
│   ├── train.py
│   └── evaluate.py
│
└── tests/
    ├── test_data.py
    └── test_modeling.py
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/customer-churn-prediction.git
```

### 2. Navigate to the Project Directory

```bash
cd customer-churn-prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
.venv\Scripts\activate
```

For macOS/Linux:

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Run the Complete ML Pipeline

```bash
python run_pipeline.py
```

The pipeline performs data preparation, exploratory data analysis, model training, and model evaluation.

The dataset is downloaded automatically when it is not already available locally.

### 7. Launch the Dashboard

```bash
python -m streamlit run app.py
```

## Testing

Run the project tests using:

```bash
python -m pytest tests -v
```

The tests validate important data preparation and machine learning pipeline functionality.

## Generated Outputs

The project generates outputs such as:

- Processed dataset information.
- Exploratory data analysis reports.
- Data visualization charts.
- Trained machine learning model.
- Model evaluation metrics.
- Classification report.
- Confusion matrix.
- ROC and Precision-Recall curves.
- Permutation feature importance.
- SHAP explainability visualization, when successfully generated.

Generated models and reports are stored in the `artifacts/` and `reports/` directories.

## Limitations

- The project uses a publicly available sample dataset rather than live telecom customer data.
- Model performance may differ on real-world production data.
- The model identifies statistical patterns and does not establish causal relationships.
- The churn threshold is selected based on validation performance and may need adjustment according to business requirements.
- The dashboard provides model-based estimates and is not connected to a live customer management system.
- Business revenue impact and actual retention improvements have not been measured.

## Future Improvements

- Experiment with advanced models and ensemble techniques.
- Perform more extensive feature selection and feature engineering.
- Explore cost-sensitive learning based on the business impact of false positives and false negatives.
- Add model monitoring and data drift detection.
- Deploy the dashboard to a cloud platform.
- Integrate the model with a customer relationship management system.
- Evaluate the model on additional and more recent customer datasets.
