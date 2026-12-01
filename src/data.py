"""Download, validate, clean, and engineer features for the IBM Telco sample."""
import hashlib
from pathlib import Path
from urllib.request import urlopen, Request

import numpy as np
import pandas as pd

from src.config import RAW_DATA, DATA_URL, DATA_SHA256, TARGET

EXPECTED_COLUMNS = {
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"
}

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def download_dataset(force: bool = False) -> Path:
    """Fetch IBM's public sample dataset and verify its published SHA-256."""
    RAW_DATA.parent.mkdir(parents=True, exist_ok=True)
    if RAW_DATA.exists() and not force:
        existing_hash = sha256_file(RAW_DATA)
        if existing_hash == DATA_SHA256:
            return RAW_DATA
        raise ValueError(
            "An existing dataset file failed SHA-256 verification. Delete "
            "data/raw/Telco-Customer-Churn.csv and rerun the pipeline to download a verified copy."
        )

    request = Request(DATA_URL, headers={"User-Agent": "CustomerChurnPortfolio/1.0"})
    try:
        with urlopen(request, timeout=45) as response:
            content = response.read()
    except Exception as exc:
        raise RuntimeError(
            "Could not download the IBM Telco sample dataset. Check your internet "
            "connection and try: python -m src.data --download"
        ) from exc

    actual_hash = hashlib.sha256(content).hexdigest()
    if actual_hash != DATA_SHA256:
        raise ValueError(
            "Dataset checksum did not match the expected IBM sample. "
            "The downloaded file may have changed; do not train on an unverified file."
        )
    RAW_DATA.write_bytes(content)
    print(f"Downloaded and verified dataset: {RAW_DATA}")
    return RAW_DATA

def load_raw_data(path: Path = RAW_DATA) -> pd.DataFrame:
    if not path.exists():
        download_dataset()
    df = pd.read_csv(path)
    missing = EXPECTED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {sorted(missing)}")
    if df["customerID"].duplicated().any():
        raise ValueError("Duplicate customerID values found.")
    return df

def prepare_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return engineered features, binary target, and a cleaning audit."""
    data = df.copy()
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    missing_before = data.isna().sum()
    data["TotalCharges"] = data["TotalCharges"].fillna(0)

    y = data[TARGET].map({"No": 0, "Yes": 1})
    if y.isna().any():
        raise ValueError("Unexpected target labels. Expected 'Yes' and 'No'.")

    # Feature engineering from existing customer attributes only.
    service_columns = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    data["service_count"] = sum((data[c] == "Yes").astype(int) for c in service_columns)
    data["has_internet"] = (data["InternetService"] != "No").astype(int)
    data["is_month_to_month"] = (data["Contract"] == "Month-to-month").astype(int)
    data["is_electronic_check"] = (data["PaymentMethod"] == "Electronic check").astype(int)
    data["tenure_band"] = pd.cut(
        data["tenure"], bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49-72"]
    ).astype(str)
    data["monthly_charge_per_tenure"] = (
        data["MonthlyCharges"] / data["tenure"].replace(0, np.nan)
    )

    # customerID is an identifier, not a predictive feature.
    X = data.drop(columns=["customerID", TARGET])
    audit = pd.DataFrame({
        "column": missing_before.index,
        "missing_values_before_cleaning": missing_before.values
    })
    return X, y.astype(int), audit

def main():
    path = download_dataset()
    print(f"Dataset saved to {path}")

if __name__ == "__main__":
    main()
