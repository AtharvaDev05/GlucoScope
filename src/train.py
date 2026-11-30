"""Leak-free model benchmarking, calibration, and artifact persistence."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.data_prep import CLEAN_DATA_PATH, CLASS_LABELS
from src.features import ALL_FEATURES, BASE_FEATURES, ClinicalFeatureEngineer

logger = logging.getLogger(__name__)

MODEL_PATH = Path("models/diabetes_pipeline.joblib")
METADATA_PATH = Path("models/metadata.json")
RANDOM_STATE = 42


def _prediabetic_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Recall specifically for Class 1 (Prediabetic)."""
    return float(recall_score(y_true, y_pred, labels=[1], average="macro", zero_division=0))


def build_candidate_pipelines() -> dict[str, Any]:
    """Return leak-free candidate pipelines for 5-fold stratified CV benchmarking."""
    candidates: dict[str, Any] = {
        "Decision Tree (Regularized + SMOTE)": ImbPipeline(
            steps=[
                ("features", ClinicalFeatureEngineer()),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=6,
                        min_samples_leaf=5,
                        ccp_alpha=0.005,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest (Balanced)": SkPipeline(
            steps=[
                ("features", ClinicalFeatureEngineer()),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=10,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Random Forest (SMOTE)": ImbPipeline(
            steps=[
                ("features", ClinicalFeatureEngineer()),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=3)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=10,
                        min_samples_leaf=2,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting (Balanced)": SkPipeline(
            steps=[
                ("features", ClinicalFeatureEngineer()),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        max_depth=5,
                        learning_rate=0.06,
                        min_samples_leaf=10,
                        l2_regularization=1.0,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "SVC (RBF + Balanced)": SkPipeline(
            steps=[
                ("features", ClinicalFeatureEngineer()),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        C=2.0,
                        gamma="scale",
                        class_weight="balanced",
                        probability=True,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Logistic Regression (Multinomial + Balanced)": SkPipeline(
            steps=[
                ("features", ClinicalFeatureEngineer()),
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }
    return candidates


def assert_zero_split_overlap(X_train: pd.DataFrame, X_test: pd.DataFrame) -> None:
    """Verify zero overlapping patient feature rows between train and test splits."""
    train_hashes = set(pd.util.hash_pandas_object(X_train[BASE_FEATURES], index=False))
    test_hashes = set(pd.util.hash_pandas_object(X_test[BASE_FEATURES], index=False))
    overlap = train_hashes.intersection(test_hashes)
    assert len(overlap) == 0, f"Data leakage detected: {len(overlap)} overlapping rows!"


def train_and_evaluate(
    clean_path: Path | str = CLEAN_DATA_PATH,
    model_path: Path | str = MODEL_PATH,
    metadata_path: Path | str = METADATA_PATH,
) -> dict[str, Any]:
    """Run leak-free CV benchmark, calibrate winner, evaluate holdout, and save artifacts."""
    clean_path = Path(clean_path)
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)

    df = pd.read_csv(clean_path)
    X = df[BASE_FEATURES].copy()
    y = df["CLASS"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    assert_zero_split_overlap(X_train, X_test)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "macro_f1": "f1_macro",
        "weighted_f1": "f1_weighted",
        "prediabetic_recall": make_scorer(_prediabetic_recall),
    }

    candidates = build_candidate_pipelines()
    cv_results: list[dict[str, Any]] = []

    for name, pipe in candidates.items():
        scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            error_score="raise",
        )
        summary = {
            "model": name,
            "cv_accuracy_mean": round(float(np.mean(scores["test_accuracy"])), 4),
            "cv_accuracy_std": round(float(np.std(scores["test_accuracy"])), 4),
            "cv_macro_f1_mean": round(float(np.mean(scores["test_macro_f1"])), 4),
            "cv_macro_f1_std": round(float(np.std(scores["test_macro_f1"])), 4),
            "cv_weighted_f1_mean": round(float(np.mean(scores["test_weighted_f1"])), 4),
            "cv_prediabetic_recall_mean": round(
                float(np.mean(scores["test_prediabetic_recall"])), 4
            ),
        }
        cv_results.append(summary)
        print(
            f"{name:45s} | Macro F1: {summary['cv_macro_f1_mean']:.4f} ± {summary['cv_macro_f1_std']:.4f} "
            f"| Prediabetic Recall: {summary['cv_prediabetic_recall_mean']:.4f} "
            f"| Acc: {summary['cv_accuracy_mean']:.4f}"
        )

    # Select winning model optimizing Macro F1 with Prediabetic Recall tie-breaker
    cv_results.sort(
        key=lambda r: (r["cv_macro_f1_mean"], r["cv_prediabetic_recall_mean"]),
        reverse=True,
    )
    winner_name = cv_results[0]["model"]
    winner_pipeline = candidates[winner_name]
    print(f"\nSelected winning model: {winner_name}")

    # Wrap winning leak-free pipeline in CalibratedClassifierCV for well-calibrated 3-class probabilities
    calibrated_model = CalibratedClassifierCV(
        estimator=winner_pipeline,
        method="sigmoid",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
    )
    calibrated_model.fit(X_train, y_train)

    # Evaluate on untouched 20% holdout test set
    y_pred = calibrated_model.predict(X_test)
    y_proba = calibrated_model.predict_proba(X_test)

    # Verify calibrated probabilities sum to 1.0
    prob_sums = np.sum(y_proba, axis=1)
    assert np.allclose(prob_sums, 1.0, atol=1e-6), "Probabilities do not sum to 1.0"

    report = classification_report(
        y_test,
        y_pred,
        target_names=[CLASS_LABELS[i] for i in sorted(CLASS_LABELS)],
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, y_pred).tolist()
    roc_auc = float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro"))

    holdout_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_test, y_pred, average="weighted")), 4),
        "macro_roc_auc_ovr": round(roc_auc, 4),
        "confusion_matrix": cm,
        "per_class": {
            label: {
                "precision": round(float(report[label]["precision"]), 4),
                "recall": round(float(report[label]["recall"]), 4),
                "f1": round(float(report[label]["f1-score"]), 4),
                "support": int(report[label]["support"]),
            }
            for label in [CLASS_LABELS[i] for i in sorted(CLASS_LABELS)]
        },
    }

    print(
        f"Holdout Test Metrics -> Accuracy: {holdout_metrics['accuracy']:.4f} | "
        f"Macro F1: {holdout_metrics['macro_f1']:.4f} | "
        f"Weighted F1: {holdout_metrics['weighted_f1']:.4f} | "
        f"Macro ROC-AUC: {holdout_metrics['macro_roc_auc_ovr']:.4f}"
    )

    # Create compact stratified background dataset from X_train for SHAP KernelExplainer
    bg_size = min(60, len(X_train))
    _, X_bg, _, _ = train_test_split(
        X_train, y_train, test_size=bg_size, stratify=y_train, random_state=RANDOM_STATE
    )
    # Impute any NaN in background using X_train medians so SHAP background is complete
    train_medians = X_train.median(numeric_only=True).to_dict()
    X_bg_clean = X_bg.fillna(train_medians).reset_index(drop=True)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(calibrated_model, model_path)

    metadata: dict[str, Any] = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "total_deduplicated_rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "class_distribution_total": {
                CLASS_LABELS[int(k)]: int(v)
                for k, v in df["CLASS"].value_counts().sort_index().items()
            },
        },
        "base_features": BASE_FEATURES,
        "derived_features": [f for f in ALL_FEATURES if f not in BASE_FEATURES],
        "class_labels": {str(k): v for k, v in CLASS_LABELS.items()},
        "winning_model": winner_name,
        "calibration_method": "sigmoid (5-fold)",
        "cv_benchmarks": cv_results,
        "holdout_metrics": holdout_metrics,
        "train_medians": {k: round(float(v), 4) for k, v in train_medians.items()},
        "shap_background": X_bg_clean.to_dict(orient="records"),
    }

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    train_and_evaluate()
