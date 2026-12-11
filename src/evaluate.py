
"""Evaluate the trained model and generate evaluation plots."""

import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from src import config as C


def main():
    print("Loading trained model and test data...")

    model = joblib.load(C.MODELS_DIR / "best_model.pkl")
    test_df = pd.read_csv(C.MODELS_DIR / "test_set.csv")

    X_test = test_df[C.MODEL_FEATURES]
    y_test = test_df["label"].astype(int)
    sources = test_df["source"].astype(str)

    predictions = model.predict(X_test)

    # 1. Overall metrics
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(
            precision_score(y_test, predictions, average="macro",
                            zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, predictions, average="macro",
                         zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_test, predictions, average="macro",
                     zero_division=0)
        ),
    }

    print("\n========== OVERALL METRICS ==========")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    # 2. Per-class report
    print("\n========== CLASSIFICATION REPORT ==========")

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1, 2],
        target_names=["Normal", "Suspicious", "Fake"],
        zero_division=0,
    )

    print(report)

    # 3. Confusion matrix
    C.PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_test, predictions, labels=[0, 1, 2])

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Suspicious", "Fake"],
        yticklabels=["Normal", "Suspicious", "Fake"],
    )
    plt.title("XGBoost Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    cm_path = C.PLOTS_DIR / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=150)
    plt.close()

    print(f"Confusion matrix saved: {cm_path}")

    # 4. Feature importance
    classifier = model.named_steps["classifier"]

    if hasattr(classifier, "feature_importances_"):
        importance = pd.DataFrame({
            "feature": C.MODEL_FEATURES,
            "importance": classifier.feature_importances_,
        }).sort_values("importance", ascending=False)

        plt.figure(figsize=(9, 7))
        sns.barplot(
            data=importance,
            x="importance",
            y="feature",
        )
        plt.title("XGBoost Feature Importance")
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.tight_layout()

        importance_path = C.PLOTS_DIR / "feature_importance.png"
        plt.savefig(importance_path, dpi=150)
        plt.close()

        print(f"Feature importance saved: {importance_path}")

    # 5. Per-source evaluation
    print("\n========== PER-SOURCE PERFORMANCE ==========")

    per_source = {}

    for source in sorted(sources.unique()):
        mask = sources == source

        per_source[source] = {
            "accuracy": float(
                accuracy_score(y_test[mask], predictions[mask])
            ),
            "macro_f1": float(
                f1_score(
                    y_test[mask],
                    predictions[mask],
                    average="macro",
                    zero_division=0,
                )
            ),
            "test_rows": int(mask.sum()),
        }

        print(
            f"{source}: "
            f"Accuracy={per_source[source]['accuracy']:.4f}, "
            f"Macro F1={per_source[source]['macro_f1']:.4f}, "
            f"Rows={per_source[source]['test_rows']}"
        )

    # 6. Save evaluation results
    output = {
        "best_model": "XGBoost",
        "overall_metrics": metrics,
        "per_class_report": classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2],
            target_names=["Normal", "Suspicious", "Fake"],
            output_dict=True,
            zero_division=0,
        ),
        "per_source_scores": per_source,
    }

    output_path = C.MODELS_DIR / "evaluation.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\nEvaluation complete!")
    print(f"Results saved: {output_path}")


if __name__ == "__main__":
    main()
