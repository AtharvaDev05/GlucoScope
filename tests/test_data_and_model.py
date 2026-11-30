"""Automated tests for data curation, leak-free splitting, model pipeline, and SHAP."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.explainer import explain_patient
from src.features import BASE_FEATURES, DERIVED_FEATURES, ClinicalFeatureEngineer
from src.train import assert_zero_split_overlap

CLEAN_CSV = Path("data/processed/diabetes_clean.csv")
MODEL_FILE = Path("models/diabetes_pipeline.joblib")
METADATA_FILE = Path("models/metadata.json")


def test_clean_dataset_has_no_duplicates_or_unstripped_labels():
    assert CLEAN_CSV.exists()
    df = pd.read_csv(CLEAN_CSV)
    assert len(df) == 823
    assert df.duplicated(subset=BASE_FEATURES).sum() == 0
    assert set(df["CLASS"].unique()) == {0, 1, 2}
    assert set(df["Gender"].unique()) == {0, 1}
    assert (df[["Glucose", "BMI", "Urea", "Cr", "Chol", "TG", "HDL", "LDL", "VLDL"]] == 0).sum().sum() == 0


def test_train_test_split_has_zero_overlap():
    df = pd.read_csv(CLEAN_CSV)
    X = df[BASE_FEATURES]
    y = df["CLASS"]
    X_train, X_test, _, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)
    assert_zero_split_overlap(X_train, X_test)


def test_feature_engineer_computes_derived_biomarkers():
    df = pd.DataFrame(
        [
            {
                "Gender": 1,
                "AGE": 50,
                "Urea": 5.0,
                "Cr": 50.0,
                "Glucose": 110.0,
                "Chol": 5.5,
                "TG": 2.4,
                "HDL": 1.2,
                "LDL": 3.2,
                "VLDL": 1.1,
                "BMI": 28.0,
            }
        ]
    )
    out = ClinicalFeatureEngineer().fit_transform(df)
    assert list(out.columns) == BASE_FEATURES + DERIVED_FEATURES
    assert np.isclose(out["TG_HDL_Ratio"].iloc[0], 2.0)
    assert np.isclose(out["Non_HDL_Chol"].iloc[0], 4.3)
    assert np.isclose(out["Urea_Cr_Ratio"].iloc[0], 0.1)


def test_pipeline_handles_high_glucose_and_missing_values():
    assert MODEL_FILE.exists()
    model = joblib.load(MODEL_FILE)

    high_glucose = pd.DataFrame(
        [
            {
                "Gender": 1,
                "AGE": 58,
                "Urea": 6.2,
                "Cr": 80.0,
                "Glucose": 350.0,
                "Chol": np.nan,  # verify in-pipeline median imputation
                "TG": 3.1,
                "HDL": 0.8,
                "LDL": 3.8,
                "VLDL": 1.4,
                "BMI": 34.0,
            }
        ]
    )
    probs = model.predict_proba(high_glucose)[0]
    assert np.isclose(probs.sum(), 1.0, atol=1e-5)
    assert np.argmax(probs) == 2  # Diabetic


def test_shap_explainer_returns_matching_contributions():
    assert METADATA_FILE.exists()
    with open(METADATA_FILE, "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert "holdout_metrics" in meta

    sample = {
        "Gender": 1,
        "AGE": 52,
        "Urea": 5.0,
        "Cr": 72.0,
        "Glucose": 240.0,
        "Chol": 5.8,
        "TG": 2.5,
        "HDL": 0.9,
        "LDL": 3.5,
        "VLDL": 1.1,
        "BMI": 31.5,
    }
    res = explain_patient(sample)
    assert res["predicted_class"] in {"Non Diabetic", "Prediabetic", "Diabetic"}
    assert 0.0 <= res["risk_score"] <= 100.0
    assert np.isclose(sum(res["probabilities"].values()), 1.0, atol=1e-3)
    returned_features = {c["feature"] for c in res["shap_contributions"]}
    assert returned_features == set(BASE_FEATURES)
