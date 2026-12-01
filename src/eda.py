"""Exploratory data analysis outputs and concise business-oriented summaries."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from src.config import REPORTS, FIGURES
from src.data import load_raw_data, prepare_data

def run_eda():
    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    raw = load_raw_data()
    X, y, audit = prepare_data(raw)

    profile = {
        "rows": int(raw.shape[0]),
        "raw_columns": int(raw.shape[1]),
        "duplicate_customer_ids": int(raw["customerID"].duplicated().sum()),
        "churn_count": int(y.sum()),
        "non_churn_count": int((y == 0).sum()),
        "churn_rate": float(y.mean()),
        "missing_values_before_cleaning": int(raw.isna().sum().sum()),
        "total_charges_blank_rows": int(pd.to_numeric(raw["TotalCharges"], errors="coerce").isna().sum())
    }
    (REPORTS / "data_profile.json").write_text(json.dumps(profile, indent=2))
    audit.to_csv(REPORTS / "data_quality_audit.csv", index=False)

    eda = X.copy()
    eda["Churn"] = y
    categorical = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
                   "OnlineSecurity", "PaperlessBilling"]
    for col in categorical:
        rates = eda.groupby(col, observed=False)["Churn"].mean().sort_values(ascending=False)
        rates.rename("churn_rate").to_csv(REPORTS / f"churn_rate_by_{col.lower()}.csv")

    plt.figure(figsize=(7, 5))
    sns.countplot(data=eda, x="Churn")
    plt.xticks([0, 1], ["Stayed", "Churned"])
    plt.title("Customer churn class distribution")
    plt.tight_layout()
    plt.savefig(FIGURES / "churn_distribution.png", dpi=160)
    plt.close()

    contract = eda.groupby("Contract", observed=False)["Churn"].mean().sort_values(ascending=False)
    plt.figure(figsize=(7, 5))
    contract.plot(kind="bar")
    plt.ylabel("Churn rate")
    plt.title("Churn rate by contract type")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(FIGURES / "churn_by_contract.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(data=eda, x="tenure", hue="Churn", bins=24, element="step",
                 stat="density", common_norm=False)
    plt.title("Customer tenure distribution by churn outcome")
    plt.xlim(0, 72)
    plt.xlabel("Tenure (months)")
    plt.tight_layout()
    plt.savefig(FIGURES / "tenure_by_churn.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=eda, x="Churn", y="MonthlyCharges")
    plt.xticks([0, 1], ["Stayed", "Churned"])
    plt.title("Monthly charges by churn outcome")
    plt.tight_layout()
    plt.savefig(FIGURES / "monthly_charges_by_churn.png", dpi=160)
    plt.close()

    numeric = eda.select_dtypes(include="number").corr(numeric_only=True)
    plt.figure(figsize=(10, 7))
    sns.heatmap(numeric, cmap="coolwarm", center=0, annot=False)
    plt.title("Numeric feature correlation")
    plt.tight_layout()
    plt.savefig(FIGURES / "correlation_heatmap.png", dpi=160)
    plt.close()

    print("EDA completed. Profile:", json.dumps(profile, indent=2))
    print(f"EDA reports and charts saved under {REPORTS}")
    return profile

if __name__ == "__main__":
    run_eda()
