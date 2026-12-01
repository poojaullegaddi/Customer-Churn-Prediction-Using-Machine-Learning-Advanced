
# Customer Churn Prediction - Project Walkthrough

## 1. Project Architecture

The project follows this workflow:

```text
IBM Telco Customer Churn Dataset
              |
              v
       Data Collection
              |
              v
       Data Validation
              |
              v
      Data Preprocessing
              |
              v
 Feature Engineering and EDA
              |
              v
       Data Splitting
              |
              v
     Preprocessing Pipeline
              |
              v
       Model Training
              |
              v
    Model Comparison (5 Models)
              |
              v
      Hyperparameter Tuning
              |
              v
      Threshold Selection
              |
              v
       Model Evaluation
              |
              v
   Feature Importance and SHAP
              |
              v
    Streamlit Prediction App
```

## 2. Source Code Description

### config.py

Stores project paths and common configuration values such as:

- Dataset location
- Artifact directory
- Reports directory
- Random state
- Target column

### data.py

Responsible for:

- Downloading the dataset.
- Validating the dataset.
- Checking duplicate customer IDs.
- Handling missing values.
- Encoding the target variable.
- Creating additional features.
- Separating input features and target labels.

### eda.py

Performs exploratory data analysis.

It generates visualizations and reports to understand:

- Customer churn distribution.
- Churn by contract type.
- Tenure patterns.
- Monthly charges.
- Categorical feature relationships.

### modeling.py

Contains the machine learning preprocessing and model-building logic.

It implements:

- Numerical feature imputation.
- Numerical feature scaling.
- Categorical feature imputation.
- One-hot encoding.
- Scikit-learn pipelines.
- Classification algorithms.
- F1-based threshold selection.

### train.py

Responsible for:

- Training and comparing classification algorithms.
- Performing stratified cross-validation.
- Selecting the best baseline model.
- Performing hyperparameter tuning.
- Selecting the classification threshold using validation data.
- Saving the final fitted model and metadata.

### evaluate.py

Evaluates the final model on the holdout test dataset.

It calculates:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision / PR-AUC

It also generates:

- Confusion matrix
- ROC curve
- Precision-Recall curve
- Permutation feature importance
- SHAP explainability output when available

### app.py

Contains the Streamlit dashboard.

It allows users to:

- Explore customer churn information.
- Review model performance.
- Enter customer information.
- Generate an estimated churn probability.
- View the estimated churn risk.

### run_pipeline.py

Runs the main project stages in sequence:

1. Data preparation
2. Exploratory data analysis
3. Model training
4. Model evaluation

## 3. Model Training Strategy

Five classification algorithms are compared using 5-fold stratified cross-validation.

ROC-AUC is used as the primary model comparison metric.

The best baseline model is selected and tuned using RandomizedSearchCV.

The validation dataset is used for classification threshold selection.

The test dataset is kept separate for final evaluation.

## 4. Model Evaluation

The final model is evaluated using a separate holdout test dataset.

The evaluation considers both classification performance and the trade-off between identifying churn customers and avoiding false alarms.

## 5. Model Explainability

Permutation feature importance is used to understand how much model performance changes when individual features are shuffled.

SHAP is also used to interpret the contribution of features to model predictions when the explainability step runs successfully.

## 6. Dashboard

The Streamlit application provides an interactive interface for exploring the project and generating churn predictions for entered customer details.
