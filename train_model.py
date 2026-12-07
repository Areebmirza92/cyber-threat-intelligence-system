"""Training, evaluation, and benchmarking pipeline for the NLP-Driven CTI Prediction System."""

from __future__ import annotations

import ast
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "Cybersecurity_Dataset (1).csv"
MODEL_PATH = BASE_DIR / "cti_model.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"

CATEGORICAL_FEATURES = ["Attack Vector", "Threat Actor", "Geographical Location"]
NUMERICAL_FEATURES = ["Severity Score", "Sentiment in Forums", "Word Count"]
TEXT_FEATURE = "combined_text"
FEATURE_COLUMNS = [TEXT_FEATURE] + CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def parse_list_field(value: Any) -> list[str]:
    """Safely parse stringified Python list columns using ast.literal_eval."""
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple, set)):
            return [str(item).strip() for item in parsed if str(item).strip()]
        return [str(parsed).strip()]
    except (ValueError, SyntaxError):
        return [part.strip(" []'\"") for part in text.split(",") if part.strip(" []'\"")]


def cramers_v(series_x: pd.Series, series_y: pd.Series) -> dict[str, float]:
    """Compute Chi-square p-value and Cramér's V association strength."""
    contingency = pd.crosstab(series_x, series_y)
    chi2, p_val, _, _ = chi2_contingency(contingency)
    n = contingency.to_numpy().sum()
    min_dim = min(contingency.shape) - 1
    v = float(np.sqrt(chi2 / (n * min_dim))) if n > 0 and min_dim > 0 else 0.0
    return {"chi2": round(float(chi2), 4), "p_value": round(float(p_val), 4), "cramers_v": round(v, 4)}


def load_and_preprocess(csv_path: Path = DATASET_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the CTI dataset, parse list columns, engineer combined NLP text, and collect EDA stats."""
    df = pd.read_csv(csv_path)
    raw_rows, raw_cols = int(df.shape[0]), int(df.shape[1])
    raw_missing = {k: int(v) for k, v in df.isnull().sum().items()}

    df["parsed_iocs"] = df["IOCs (Indicators of Compromise)"].apply(parse_list_field)
    df["parsed_keywords"] = df["Keyword Extraction"].apply(parse_list_field)
    df["parsed_ner"] = df["Named Entities (NER)"].apply(parse_list_field)

    df["keywords_text"] = df["parsed_keywords"].apply(lambda items: " ".join(items))
    df[TEXT_FEATURE] = (
        df["Cleaned Threat Description"].fillna("").astype(str).str.strip()
        + " "
        + df["keywords_text"].fillna("").astype(str).str.strip()
    ).str.strip()

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()

    for col in NUMERICAL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(df[col].median())

    ioc_counter = Counter(item for items in df["parsed_iocs"] for item in items)
    kw_counter = Counter(item for items in df["parsed_keywords"] for item in items)
    ner_counter = Counter(item for items in df["parsed_ner"] for item in items)

    eda_summary: dict[str, Any] = {
        "total_rows": raw_rows,
        "total_columns": raw_cols,
        "missing_values": raw_missing,
        "threat_category_counts": {str(k): int(v) for k, v in df["Threat Category"].value_counts().items()},
        "defense_mechanism_counts": {
            str(k): int(v) for k, v in df["Suggested Defense Mechanism"].value_counts().items()
        },
        "attack_vector_counts": {str(k): int(v) for k, v in df["Attack Vector"].value_counts().items()},
        "threat_actor_counts": {str(k): int(v) for k, v in df["Threat Actor"].value_counts().items()},
        "geo_counts": {str(k): int(v) for k, v in df["Geographical Location"].value_counts().items()},
        "top_iocs": [{"ioc": k, "count": int(v)} for k, v in ioc_counter.most_common(10)],
        "top_keywords": [{"keyword": k, "count": int(v)} for k, v in kw_counter.most_common(10)],
        "top_ner_entities": [{"entity": k, "count": int(v)} for k, v in ner_counter.most_common(10)],
        "numerical_summary": {
            col: {
                "min": round(float(df[col].min()), 3),
                "max": round(float(df[col].max()), 3),
                "mean": round(float(df[col].mean()), 3),
                "std": round(float(df[col].std()), 3),
            }
            for col in NUMERICAL_FEATURES + ["Risk Level Prediction"]
        },
    }

    return df, eda_summary


def build_preprocessor() -> ColumnTransformer:
    """Create hybrid TF-IDF (IOC-preserving regex tokenizer) + OHE + Scaler ColumnTransformer."""
    return ColumnTransformer(
        transformers=[
            (
                "nlp_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=3000,
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b[A-Za-z0-9_.\-/:]+\b",
                ),
                TEXT_FEATURE,
            ),
            (
                "cat_ohe",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            (
                "num_scaler",
                StandardScaler(),
                NUMERICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def get_candidate_models() -> dict[str, Any]:
    """Return candidate classifiers for CTI multi-class classification."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight="balanced",
            random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "LinearSVC (Calibrated)": CalibratedClassifierCV(
            estimator=LinearSVC(C=1.0, class_weight="balanced", random_state=42, dual="auto"),
            cv=5,
            method="sigmoid",
        ),
    }


def evaluate_target(
    df: pd.DataFrame,
    target_col: str,
) -> tuple[Pipeline, LabelEncoder, str, dict[str, Any]]:
    """Train, cross-validate, and compare all candidate models for a given target column."""
    X = df[FEATURE_COLUMNS].copy()
    le = LabelEncoder()
    y = le.fit_transform(df[target_col].astype(str))
    class_names = [str(c) for c in le.classes_]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results: dict[str, Any] = {}
    trained_pipelines: dict[str, Pipeline] = {}

    for model_name, estimator in get_candidate_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        cv_scores = cross_val_score(
            Pipeline([("preprocessor", build_preprocessor()), ("classifier", estimator)]),
            X,
            y,
            cv=cv,
            scoring="accuracy",
        )

        report_dict = classification_report(
            y_test,
            y_pred,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )
        cm = confusion_matrix(y_test, y_pred).tolist()

        results[model_name] = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision_weighted": round(
                float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4
            ),
            "recall_weighted": round(
                float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4
            ),
            "f1_weighted": round(
                float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
            ),
            "f1_macro": round(
                float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4
            ),
            "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
            "cv_accuracy_std": round(float(cv_scores.std()), 4),
            "classification_report": report_dict,
            "confusion_matrix": cm,
            "labels": class_names,
        }
        trained_pipelines[model_name] = pipeline

    # Select best model prioritizing weighted F1 then test accuracy
    best_model_name = max(
        results,
        key=lambda m: (results[m]["f1_weighted"], results[m]["accuracy"], results[m]["cv_accuracy_mean"]),
    )
    return trained_pipelines[best_model_name], le, best_model_name, results


def compute_baseline_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate the dataset's existing 'Predicted Threat Category' baseline column."""
    y_true = df["Threat Category"].astype(str)
    y_pred = df["Predicted Threat Category"].astype(str)
    labels = sorted(y_true.unique().tolist())

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    return {
        "column_name": "Predicted Threat Category",
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_weighted": round(
            float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "recall_weighted": round(
            float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "f1_weighted": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "classification_report": report_dict,
        "confusion_matrix": cm,
        "labels": labels,
    }


def main() -> None:
    print(f"[INFO] Loading dataset from {DATASET_PATH} ...")
    df, eda_summary = load_and_preprocess(DATASET_PATH)
    print(f"[INFO] Dataset loaded: {eda_summary['total_rows']} rows x {eda_summary['total_columns']} columns")

    baseline_metrics = compute_baseline_metrics(df)
    print(
        f"[INFO] Existing Dataset Baseline ('Predicted Threat Category') Accuracy: "
        f"{baseline_metrics['accuracy']:.2%}"
    )

    print("[INFO] Training and evaluating models for 'Threat Category' ...")
    threat_model, threat_le, best_threat_name, threat_results = evaluate_target(df, "Threat Category")

    print("[INFO] Training and evaluating models for 'Suggested Defense Mechanism' ...")
    defense_model, defense_le, best_defense_name, defense_results = evaluate_target(
        df, "Suggested Defense Mechanism"
    )

    diagnostic_cols = [
        "Cleaned Threat Description",
        "Keyword Extraction",
        "IOCs (Indicators of Compromise)",
        "Named Entities (NER)",
        "Topic Modeling Labels",
        "Attack Vector",
        "Threat Actor",
        "Geographical Location",
        "Severity Score",
    ]
    feature_diagnostics = {
        col: cramers_v(df[col].astype(str), df["Threat Category"].astype(str))
        for col in diagnostic_cols
    }

    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    model_bundle = {
        "threat_model": threat_model,
        "defense_model": defense_model,
        "threat_label_encoder": threat_le,
        "defense_label_encoder": defense_le,
        "feature_columns": FEATURE_COLUMNS,
        "metadata_categories": {
            col: sorted(df[col].unique().tolist()) for col in CATEGORICAL_FEATURES
        },
        "best_threat_model_name": best_threat_name,
        "best_defense_model_name": best_defense_name,
        "trained_at": trained_at,
    }
    joblib.dump(model_bundle, MODEL_PATH)
    print(f"[INFO] Saved model bundle to {MODEL_PATH}")

    metrics_payload = {
        "trained_at": trained_at,
        "dataset_file": DATASET_PATH.name,
        "eda_summary": eda_summary,
        "baseline_metrics": baseline_metrics,
        "best_threat_model": best_threat_name,
        "threat_category_models": threat_results,
        "best_defense_model": best_defense_name,
        "defense_mechanism_models": defense_results,
        "feature_diagnostics": feature_diagnostics,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"[INFO] Saved evaluation metrics to {METRICS_PATH}")

    print("\n=== Threat Category Model Comparison ===")
    for name, res in threat_results.items():
        print(
            f"  - {name:24s} | Test Acc: {res['accuracy']:.2%} | "
            f"F1 (W): {res['f1_weighted']:.4f} | 5-Fold CV: {res['cv_accuracy_mean']:.2%} +/- {res['cv_accuracy_std']:.2%}"
        )
    print(f"  => Best Threat Model: {best_threat_name}")

    print("\n=== Suggested Defense Mechanism Model Comparison ===")
    for name, res in defense_results.items():
        print(
            f"  - {name:24s} | Test Acc: {res['accuracy']:.2%} | "
            f"F1 (W): {res['f1_weighted']:.4f} | 5-Fold CV: {res['cv_accuracy_mean']:.2%} +/- {res['cv_accuracy_std']:.2%}"
        )
    print(f"  => Best Defense Model: {best_defense_name}")


if __name__ == "__main__":
    main()
