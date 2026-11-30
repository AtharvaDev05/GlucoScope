"""SHAP-based per-patient clinical explainability and metabolic risk scoring."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.data_prep import CLASS_LABELS
from src.features import BASE_FEATURES, compute_derived_biomarkers

MODEL_PATH = Path("models/diabetes_pipeline.joblib")
METADATA_PATH = Path("models/metadata.json")

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "Gender": "Biological Sex",
    "AGE": "Age (years)",
    "Urea": "Blood Urea (mmol/L)",
    "Cr": "Serum Creatinine (µmol/L)",
    "Glucose": "Fasting/Random Glucose (mg/dL)",
    "Chol": "Total Cholesterol (mmol/L)",
    "TG": "Triglycerides (mmol/L)",
    "HDL": "HDL Cholesterol (mmol/L)",
    "LDL": "LDL Cholesterol (mmol/L)",
    "VLDL": "VLDL Cholesterol (mmol/L)",
    "BMI": "Body Mass Index (kg/m²)",
}


def compute_metabolic_risk_score(probabilities: np.ndarray | list[float]) -> float:
    """Compute continuous 0-100 Metabolic Risk Score from 3-class probabilities."""
    p_prediabetic = float(probabilities[1])
    p_diabetic = float(probabilities[2])
    return round((0.5 * p_prediabetic + 1.0 * p_diabetic) * 100.0, 1)


@lru_cache(maxsize=1)
def _load_artifacts(
    model_path: str = str(MODEL_PATH),
    metadata_path: str = str(METADATA_PATH),
) -> tuple[Any, dict[str, Any], shap.KernelExplainer]:
    """Load cached model, metadata, and SHAP KernelExplainer."""
    model = joblib.load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    bg_df = pd.DataFrame(metadata["shap_background"])[BASE_FEATURES]

    def _predict_fn(data: np.ndarray | pd.DataFrame) -> np.ndarray:
        df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data, columns=BASE_FEATURES)
        return model.predict_proba(df[BASE_FEATURES])

    explainer = shap.KernelExplainer(_predict_fn, bg_df)
    return model, metadata, explainer


def explain_patient(
    patient_data: dict[str, Any],
    model_path: str = str(MODEL_PATH),
    metadata_path: str = str(METADATA_PATH),
) -> dict[str, Any]:
    """Run inference and SHAP explanation for a single patient record."""
    model, metadata, explainer = _load_artifacts(model_path, metadata_path)

    row_df = pd.DataFrame([{col: patient_data.get(col, np.nan) for col in BASE_FEATURES}])
    probs = model.predict_proba(row_df)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = CLASS_LABELS[pred_idx]
    risk_score = compute_metabolic_risk_score(probs)

    # Compute derived biomarkers (fill missing with training medians if any)
    medians = metadata.get("train_medians", {})
    filled_df = row_df.fillna(medians)
    derived_df = compute_derived_biomarkers(filled_df)
    derived_ratios = {
        "TG_HDL_Ratio": round(float(derived_df["TG_HDL_Ratio"].iloc[0]), 2),
        "Non_HDL_Chol": round(float(derived_df["Non_HDL_Chol"].iloc[0]), 2),
        "Urea_Cr_Ratio": round(float(derived_df["Urea_Cr_Ratio"].iloc[0]), 3),
    }

    # Compute SHAP values for the filled input row
    # Explain combined diabetic/metabolic risk (P_diabetic + 0.5 * P_prediabetic)
    # so positive SHAP values consistently mean "increases metabolic/diabetes risk"
    shap_vals = explainer.shap_values(filled_df, nsamples=100, silent=True)

    # shap_values can return a list of (1, n_features) arrays or a 3D array (1, n_features, 3)
    if isinstance(shap_vals, list):
        sv_prediab = np.asarray(shap_vals[1])[0]
        sv_diab = np.asarray(shap_vals[2])[0]
    else:
        arr = np.asarray(shap_vals)
        if arr.ndim == 3:
            sv_prediab = arr[0, :, 1]
            sv_diab = arr[0, :, 2]
        else:
            sv_prediab = arr[0]
            sv_diab = arr[0]

    risk_shap = 0.5 * sv_prediab + 1.0 * sv_diab

    contributions: list[dict[str, Any]] = []
    for idx, feat in enumerate(BASE_FEATURES):
        val = float(risk_shap[idx])
        contributions.append(
            {
                "feature": feat,
                "label": FEATURE_DISPLAY_NAMES.get(feat, feat),
                "value": None if pd.isna(row_df[feat].iloc[0]) else float(row_df[feat].iloc[0]),
                "shap_value": round(val, 4),
                "direction": "risk_increasing" if val >= 0 else "protective",
            }
        )

    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)
    positive_drivers = [c for c in contributions if c["shap_value"] > 0]
    protective_factors = [c for c in contributions if c["shap_value"] < 0]

    return {
        "predicted_class_id": pred_idx,
        "predicted_class": pred_label,
        "probabilities": {
            "Non Diabetic": round(float(probs[0]), 4),
            "Prediabetic": round(float(probs[1]), 4),
            "Diabetic": round(float(probs[2]), 4),
        },
        "risk_score": risk_score,
        "derived_ratios": derived_ratios,
        "shap_contributions": contributions,
        "top_risk_drivers": positive_drivers[:5],
        "top_protective_factors": protective_factors[:5],
    }
