import pandas as pd
from src.data import prepare_data

def test_feature_engineering_and_target_encoding():
    row = {
        "customerID": "X1", "gender": "Female", "SeniorCitizen": 0,
        "Partner": "No", "Dependents": "No", "tenure": 12,
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL",
        "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 60.0,
        "TotalCharges": "720", "Churn": "Yes"
    }
    X, y, audit = prepare_data(pd.DataFrame([row]))
    assert y.iloc[0] == 1
    assert X.iloc[0]["service_count"] == 2
    assert X.iloc[0]["is_month_to_month"] == 1
    assert "customerID" not in X.columns
    assert "TotalCharges" in X.columns
