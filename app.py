"""Streamlit dashboard for the IBM Telco customer churn case study."""
import json
import joblib
import pandas as pd
import streamlit as st
from src.config import RAW_DATA, ARTIFACTS, REPORTS, FIGURES
from src.data import load_raw_data, prepare_data

st.set_page_config(page_title="Telco Churn Intelligence", page_icon="📊", layout="wide")
st.title("📊 Telco Customer Churn Intelligence")
st.caption("Exploratory analysis, model evaluation, feature importance, and customer-level risk scoring.")

model_path = ARTIFACTS / "best_model.joblib"
meta_path = ARTIFACTS / "metadata.json"
metrics_path = REPORTS / "test_metrics.json"
if not RAW_DATA.exists() or not model_path.exists() or not meta_path.exists():
    st.warning("Project data/model files are missing. Run `python run_pipeline.py` in the VS Code terminal first.")
    st.stop()

raw = load_raw_data()
X, y, _ = prepare_data(raw)
model = joblib.load(model_path)
metadata = json.loads(meta_path.read_text())
metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

a, b, c, d = st.columns(4)
a.metric("Customers", f"{len(raw):,}")
b.metric("Observed churn rate", f"{y.mean():.1%}")
c.metric("Selected model", metadata["model"])
d.metric("Test ROC-AUC", f"{metrics.get('roc_auc', 0):.3f}")

st.subheader("Exploratory data analysis")
left, right = st.columns(2)
with left:
    st.write("**Churn rate by contract**")
    st.bar_chart(raw.assign(churn=y).groupby("Contract")["churn"].mean().sort_values(ascending=False))
with right:
    st.write("**Customer tenure distribution by churn outcome**")
    tenure_plot = FIGURES / "tenure_by_churn.png"
    if tenure_plot.exists():
        st.image(str(tenure_plot), use_container_width=True)
    else:
        st.info("Run the pipeline to generate the tenure distribution chart.")

st.write("**Churn rate by payment method**")
st.bar_chart(raw.assign(churn=y).groupby("PaymentMethod")["churn"].mean().sort_values(ascending=False))

st.subheader("Holdout model performance")
metric_cols = st.columns(5)
for col, key, label in zip(metric_cols, ["accuracy", "precision", "recall", "f1_score", "pr_auc"],
                           ["Accuracy", "Precision", "Recall", "F1-score", "PR-AUC"]):
    col.metric(label, f"{metrics.get(key, 0):.3f}")

fig_left, fig_right = st.columns(2)
with fig_left:
    p = FIGURES / "confusion_matrix.png"
    if p.exists():
        st.image(str(p), caption="Confusion matrix")
with fig_right:
    p = FIGURES / "permutation_importance.png"
    if p.exists():
        st.image(str(p), caption="Permutation feature importance")
shap_path = FIGURES / "shap_summary.png"
if shap_path.exists():
    st.image(str(shap_path), caption="SHAP summary plot")

st.divider()
st.subheader("Score a customer profile")
st.caption("Enter the customer's service and billing details to estimate churn probability.")
with st.form("score_form"):
    col1, col2, col3 = st.columns(3)
    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])
    with col2:
        phone = st.selectbox("Phone service", ["Yes", "No"])
        lines = st.selectbox("Multiple lines", ["Yes", "No", "No phone service"])
        internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        security = st.selectbox("Online security", ["Yes", "No", "No internet service"])
        backup = st.selectbox("Online backup", ["Yes", "No", "No internet service"])
        protection = st.selectbox("Device protection", ["Yes", "No", "No internet service"])
        tech = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
    with col3:
        tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        movies = st.selectbox("Streaming movies", ["Yes", "No", "No internet service"])
        payment = st.selectbox("Payment method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)",
            "Credit card (automatic)"
        ])
        monthly = st.number_input("Monthly charges", min_value=0.0, max_value=200.0, value=70.0)
        total = st.number_input("Total charges", min_value=0.0, max_value=20000.0, value=monthly * tenure)
    submit = st.form_submit_button("Estimate churn risk", type="primary")

if submit:
    row = pd.DataFrame([{
        "customerID": "DEMO-CUSTOMER", "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "MultipleLines": lines,
        "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": protection, "TechSupport": tech, "StreamingTV": tv,
        "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total
    }])
    row, _, _ = prepare_data(pd.concat([row.assign(Churn="No")], ignore_index=True))
    probability = float(model.predict_proba(row)[0, 1])
    threshold = float(metadata["decision_threshold"])
    st.metric("Estimated churn probability", f"{probability:.1%}")
    st.progress(min(max(probability, 0), 1))
    if probability >= threshold:
        st.warning(f"Higher estimated churn risk (decision threshold: {threshold:.2f})")
    else:
        st.success(f"Lower estimated churn risk (decision threshold: {threshold:.2f})")
    st.caption("This is a model estimate from a public sample dataset, not a guarantee of future customer behavior.")
