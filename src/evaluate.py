"""Evaluate on untouched holdout data and generate feature explanations."""
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve
)
from sklearn.inspection import permutation_importance

from src.config import ARTIFACTS, REPORTS, FIGURES, RANDOM_STATE
from src.data import load_raw_data, prepare_data

def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    model = joblib.load(ARTIFACTS / "best_model.joblib")
    metadata = json.loads((ARTIFACTS / "metadata.json").read_text())
    raw = load_raw_data()
    X, y, _ = prepare_data(raw)
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    threshold = float(metadata["decision_threshold"])
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "model": metadata["model"],
        "decision_threshold": threshold,
        "test_rows": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities))
    }
    (REPORTS / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    (REPORTS / "classification_report.txt").write_text(
        classification_report(y_test, predictions, target_names=["Stayed", "Churned"], zero_division=0)
    )

    cm = confusion_matrix(y_test, predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Stayed", "Churned"], yticklabels=["Stayed", "Churned"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.tight_layout(); plt.savefig(FIGURES / "confusion_matrix.png", dpi=160); plt.close()

    fpr, tpr, _ = roc_curve(y_test, probabilities)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {metrics['roc_auc']:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve"); plt.legend(); plt.tight_layout()
    plt.savefig(FIGURES / "roc_curve.png", dpi=160); plt.close()

    precision, recall, _ = precision_recall_curve(y_test, probabilities)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"PR-AUC = {metrics['pr_auc']:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall Curve"); plt.legend(); plt.tight_layout()
    plt.savefig(FIGURES / "precision_recall_curve.png", dpi=160); plt.close()

    perm = permutation_importance(
        model, X_test, y_test, n_repeats=8, random_state=RANDOM_STATE,
        scoring="roc_auc", n_jobs=1
    )
    importance = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std
    }).sort_values("importance_mean", ascending=False)
    importance.to_csv(REPORTS / "permutation_importance.csv", index=False)

    top = importance.head(15).sort_values("importance_mean")
    plt.figure(figsize=(9, 7))
    plt.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"])
    plt.xlabel("Mean decrease in ROC-AUC after shuffling")
    plt.title("Permutation Feature Importance")
    plt.tight_layout(); plt.savefig(FIGURES / "permutation_importance.png", dpi=160); plt.close()

    # Explain the fitted classifier on the numeric matrix produced by the
    # already-fitted preprocessing step. Passing raw string categories to
    # SHAP caused the earlier str-minus-str TypeError.
    shap_status = "not generated"
    try:
        import shap
        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]
        background_raw = X_trainval.sample(min(60, len(X_trainval)), random_state=RANDOM_STATE)
        explain_raw = X_test.sample(min(100, len(X_test)), random_state=RANDOM_STATE)
        background_matrix = preprocessor.transform(background_raw)
        explain_matrix = preprocessor.transform(explain_raw)
        if hasattr(background_matrix, "toarray"):
            background_matrix = background_matrix.toarray()
        if hasattr(explain_matrix, "toarray"):
            explain_matrix = explain_matrix.toarray()
        feature_names = preprocessor.get_feature_names_out()

        if hasattr(classifier, "coef_"):
            explainer = shap.LinearExplainer(classifier, background_matrix)
            shap_values = explainer.shap_values(explain_matrix)
        else:
            explainer = shap.Explainer(classifier.predict_proba, background_matrix)
            shap_output = explainer(explain_matrix, max_evals=2 * explain_matrix.shape[1] + 1)
            shap_values = shap_output.values
            if shap_values.ndim == 3:
                shap_values = shap_values[:, :, 1]

        plt.figure()
        shap.summary_plot(
            shap_values, explain_matrix, feature_names=feature_names,
            show=False, max_display=15
        )
        plt.tight_layout()
        plt.savefig(FIGURES / "shap_summary.png", dpi=160, bbox_inches="tight")
        plt.close()
        shap_status = "generated"
    except Exception as exc:
        plt.close("all")
        shap_status = f"not generated: {type(exc).__name__}: {exc}"

    metrics["shap_status"] = shap_status
    (REPORTS / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Evaluation reports saved to {REPORTS}")

if __name__ == "__main__":
    main()
