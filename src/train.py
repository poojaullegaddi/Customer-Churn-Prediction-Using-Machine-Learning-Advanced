"""Compare classifiers, tune the best family, select threshold, and save model."""
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.metrics import f1_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.config import ARTIFACTS, REPORTS, RANDOM_STATE
from src.data import load_raw_data, prepare_data
from src.modeling import model_candidates, make_pipeline, threshold_by_f1

def main():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    raw = load_raw_data()
    X, y, _ = prepare_data(raw)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.20, stratify=y_trainval,
        random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    candidates = model_candidates()
    for name, estimator in candidates.items():
        pipe = make_pipeline(X_train, estimator)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        rows.append({"model": name, "cv_roc_auc_mean": scores.mean(),
                     "cv_roc_auc_std": scores.std()})
        print(f"{name}: CV ROC-AUC {scores.mean():.4f} ± {scores.std():.4f}")

    comparison = pd.DataFrame(rows).sort_values("cv_roc_auc_mean", ascending=False)
    comparison.to_csv(REPORTS / "model_comparison.csv", index=False)
    best_name = comparison.iloc[0]["model"]
    best_estimator = candidates[best_name]
    print(f"Best baseline model: {best_name}")

    # Tune the winning model family on training data only. Validation data is
    # reserved for threshold selection; test data remains untouched.
    if best_name == "Random Forest":
        params = {
            "classifier__n_estimators": [200, 300, 400],
            "classifier__max_depth": [None, 5, 8, 12],
            "classifier__min_samples_leaf": [2, 3, 5, 8],
            "classifier__max_features": ["sqrt", 0.8]
        }
    elif best_name == "XGBoost":
        params = {
            "classifier__n_estimators": [150, 250, 350],
            "classifier__max_depth": [2, 3, 4],
            "classifier__learning_rate": [0.02, 0.04, 0.07],
            "classifier__subsample": [0.75, 0.9, 1.0],
            "classifier__colsample_bytree": [0.75, 0.9, 1.0]
        }
    elif best_name == "Decision Tree":
        params = {
            "classifier__max_depth": [3, 4, 5, 7, None],
            "classifier__min_samples_leaf": [5, 10, 15, 25],
            "classifier__criterion": ["gini", "entropy"]
        }
    elif best_name == "Gradient Boosting":
        params = {
            "classifier__n_estimators": [80, 120, 180, 240],
            "classifier__learning_rate": [0.02, 0.04, 0.07, 0.1],
            "classifier__max_depth": [1, 2, 3],
            "classifier__subsample": [0.75, 0.9, 1.0]
        }
    else:
        params = {
            "classifier__C": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
        }
    search = RandomizedSearchCV(
        make_pipeline(X_train, best_estimator),
        param_distributions=params, n_iter=8, scoring="roc_auc",
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE, n_jobs=1, refit=True
    )
    search.fit(X_train, y_train)
    tuned_model = search.best_estimator_
    val_prob = tuned_model.predict_proba(X_val)[:, 1]
    threshold = threshold_by_f1(y_val, val_prob)

    # Refit on train + validation after selecting the threshold.
    X_fit = pd.concat([X_train, X_val])
    y_fit = pd.concat([y_train, y_val])
    tuned_model.fit(X_fit, y_fit)
    joblib.dump(tuned_model, ARTIFACTS / "best_model.joblib")

    metadata = {
        "model": best_name,
        "decision_threshold": float(threshold),
        "best_cv_roc_auc": float(search.best_score_),
        "best_params": search.best_params_,
        "features": X.columns.tolist(),
        "categorical_features": X.select_dtypes(exclude="number").columns.tolist(),
        "numeric_features": X.select_dtypes(include="number").columns.tolist(),
        "data_source": "IBM Telco Customer Churn public sample dataset",
        "synthetic_data": False
    }
    (ARTIFACTS / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print("Best tuning CV ROC-AUC:", round(search.best_score_, 4))
    print("Validation-selected threshold:", round(threshold, 2))
    print("Saved fitted model and metadata.")
    return tuned_model

if __name__ == "__main__":
    main()
