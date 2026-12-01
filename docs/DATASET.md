# Dataset provenance

Dataset: IBM Telco Customer Churn public sample.

Source CSV: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

Source repository: https://github.com/IBM/telco-customer-churn-on-icp4d

The dataset contains 7,043 rows and 21 original columns. It represents a fictional telecommunications company and is a public sample for educational/analytical use, not a live production customer database.

The download utility in `src/data.py` verifies SHA-256:
`16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`

The dataset is downloaded on first execution and stored in `data/raw/`. Review the original source repository for its terms and attribution requirements before redistributing the raw CSV.
