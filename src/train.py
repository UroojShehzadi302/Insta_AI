
"""Train and compare Logistic Regression, Random Forest and XGBoost."""

import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

from src import config as C


RANDOM_STATE = 42
TEST_SIZE = 0.20


def main():
    # 1. Load hybrid dataset
    print("Loading hybrid dataset...")

    df = pd.read_csv(C.HYBRID_DATASET)

    required = C.MODEL_FEATURES + ["label", "source"]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df[required].isna().any().any():
        raise ValueError("Dataset contains missing values.")

    X = df[C.MODEL_FEATURES].astype(float)
    y = df["label"].astype(int)
    sources = df["source"].astype(str)

    print(f"Dataset shape: {df.shape}")
    print("Class distribution:")
    print(y.value_counts().sort_index())

    # 2. Stratified train/test split
    X_train, X_test, y_train, y_test, src_train, src_test = (
        train_test_split(
            X,
            y,
            sources,
            test_size=TEST_SIZE,
            random_state=RANDOM_STATE,
            stratify=y,
        )
    )

    # 3. Models and parameter grids
    models = {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            {
                "classifier__C": [0.1, 1, 10],
                "classifier__solver": ["lbfgs"],
            },
        ),

        "Random Forest": (
            RandomForestClassifier(
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [None, 15],
            },
        ),

        "XGBoost": (
            XGBClassifier(
                objective="multi:softprob",
                num_class=3,
                eval_metric="mlogloss",
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.05, 0.1],
            },
        ),
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = {}
    best_score = -1
    best_name = None
    best_model = None

    # 4. Train and tune each model
    for name, (classifier, parameters) in models.items():
        print(f"\nTraining {name}...")

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", classifier),
        ])

        search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameters,
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            verbose=1,
            refit=True,
        )

        search.fit(X_train, y_train)

        predictions = search.predict(X_test)

        test_f1 = f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )

        results[name] = {
            "cv_macro_f1": float(search.best_score_),
            "test_accuracy": float(accuracy_score(y_test, predictions)),
            "test_precision_macro": float(
                precision_score(y_test, predictions, average="macro",
                                zero_division=0)
            ),
            "test_recall_macro": float(
                recall_score(y_test, predictions, average="macro",
                             zero_division=0)
            ),
            "test_f1_macro": float(test_f1),
            "best_parameters": search.best_params_,
        }

        print(f"Best CV Macro F1: {search.best_score_:.4f}")
        print(f"Test Macro F1: {test_f1:.4f}")

        if search.best_score_ > best_score:
            best_score = search.best_score_
            best_name = name
            best_model = search.best_estimator_

    # 5. Save best model
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = C.MODELS_DIR / "best_model.pkl"
    joblib.dump(best_model, model_path)

    # 6. Calculate final best model metrics
    final_predictions = best_model.predict(X_test)

    metrics = {
        "best_model": best_name,
        "best_cv_macro_f1": float(best_score),
        "models": results,
        "classification_report": classification_report(
            y_test,
            final_predictions,
            labels=[0, 1, 2],
            target_names=["Normal", "Suspicious", "Fake"],
            output_dict=True,
            zero_division=0,
        ),
        "per_source_scores": {},
    }

    # 7. Evaluate performance separately for each data source
    for source in sorted(src_test.unique()):
        mask = src_test == source

        metrics["per_source_scores"][source] = {
            "accuracy": float(
                accuracy_score(y_test[mask], final_predictions[mask])
            ),
            "macro_f1": float(
                f1_score(
                    y_test[mask],
                    final_predictions[mask],
                    average="macro",
                    zero_division=0,
                )
            ),
            "test_rows": int(mask.sum()),
        }

    metrics_path = C.MODELS_DIR / "metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    # Save the held-out test data for evaluate.py
    test_data = X_test.copy()
    test_data["label"] = y_test
    test_data["source"] = src_test
    test_data["prediction"] = final_predictions

    test_data.to_csv(C.MODELS_DIR / "test_set.csv", index=False)

    print("\n========== TRAINING COMPLETE ==========")
    print(f"Best model: {best_name}")
    print(f"Best CV Macro F1: {best_score:.4f}")
    print(f"Model saved: {model_path}")
    print(f"Metrics saved: {metrics_path}")
    print("Test data saved: models/test_set.csv")


if __name__ == "__main__":
    main()
