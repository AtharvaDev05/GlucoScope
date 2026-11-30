"""Single source of truth for clinical input validation, units, and reference ranges."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.features import BASE_FEATURES

# Field definitions: bounds, units, defaults, and clinical thresholds
BIOMARKER_SCHEMA: dict[str, dict[str, Any]] = {
    "Gender": {
        "label": "Biological Sex",
        "unit": "",
        "type": "categorical",
        "allowed": {"F": 0, "M": 1, "0": 0, "1": 1},
        "default": "M",
        "modifiable": False,
        "description": "Biological sex (F = Female, M = Male).",
    },
    "AGE": {
        "label": "Age",
        "unit": "years",
        "type": "numeric",
        "min": 18.0,
        "max": 110.0,
        "step": 1.0,
        "default": 50.0,
        "modifiable": False,
        "normal": (18.0, 44.9),
        "borderline": (45.0, 64.9),
        "high": (65.0, 110.0),
        "normal_text": "< 45 yrs",
        "borderline_text": "45–64 yrs",
        "high_text": ">= 65 yrs",
    },
    "Glucose": {
        "label": "Glucose",
        "unit": "mg/dL",
        "type": "numeric",
        "min": 45.0,
        "max": 450.0,
        "step": 1.0,
        "default": 98.0,
        "modifiable": True,
        "normal": (70.0, 99.9),
        "borderline": (100.0, 125.9),
        "high": (126.0, 450.0),
        "normal_text": "70–99 mg/dL",
        "borderline_text": "100–125 mg/dL",
        "high_text": ">= 126 mg/dL",
    },
    "BMI": {
        "label": "BMI",
        "unit": "kg/m²",
        "type": "numeric",
        "min": 14.0,
        "max": 65.0,
        "step": 0.1,
        "default": 24.5,
        "modifiable": True,
        "normal": (18.5, 24.9),
        "borderline": (25.0, 29.9),
        "high": (30.0, 65.0),
        "normal_text": "18.5–24.9",
        "borderline_text": "25.0–29.9",
        "high_text": ">= 30.0",
    },
    "Chol": {
        "label": "Total Cholesterol",
        "unit": "mmol/L",
        "type": "numeric",
        "min": 1.5,
        "max": 15.0,
        "step": 0.1,
        "default": 4.5,
        "modifiable": True,
        "normal": (1.5, 5.19),
        "borderline": (5.2, 6.19),
        "high": (6.2, 15.0),
        "normal_text": "< 5.2 mmol/L",
        "borderline_text": "5.2–6.1 mmol/L",
        "high_text": ">= 6.2 mmol/L",
    },
    "TG": {
        "label": "Triglycerides",
        "unit": "mmol/L",
        "type": "numeric",
        "min": 0.3,
        "max": 15.0,
        "step": 0.1,
        "default": 1.3,
        "modifiable": True,
        "normal": (0.3, 1.69),
        "borderline": (1.7, 2.29),
        "high": (2.3, 15.0),
        "normal_text": "< 1.7 mmol/L",
        "borderline_text": "1.7–2.2 mmol/L",
        "high_text": ">= 2.3 mmol/L",
    },
    "HDL": {
        "label": "HDL Cholesterol",
        "unit": "mmol/L",
        "type": "numeric",
        "min": 0.3,
        "max": 5.0,
        "step": 0.1,
        "default": 1.4,
        "modifiable": True,
        "inverse_risk": True,
        "normal": (1.3, 5.0),
        "borderline": (1.0, 1.29),
        "high": (0.3, 0.99),
        "normal_text": ">= 1.3 mmol/L",
        "borderline_text": "1.0–1.29 mmol/L",
        "high_text": "< 1.0 mmol/L (Low)",
    },
    "LDL": {
        "label": "LDL Cholesterol",
        "unit": "mmol/L",
        "type": "numeric",
        "min": 0.3,
        "max": 10.0,
        "step": 0.1,
        "default": 2.4,
        "modifiable": True,
        "normal": (0.3, 2.59),
        "borderline": (2.6, 3.39),
        "high": (3.4, 10.0),
        "normal_text": "< 2.6 mmol/L",
        "borderline_text": "2.6–3.3 mmol/L",
        "high_text": ">= 3.4 mmol/L",
    },
    "VLDL": {
        "label": "VLDL Cholesterol",
        "unit": "mmol/L",
        "type": "numeric",
        "min": 0.1,
        "max": 20.0,
        "step": 0.1,
        "default": 0.6,
        "modifiable": False,
        "normal": (0.1, 0.79),
        "borderline": (0.8, 1.19),
        "high": (1.2, 20.0),
        "normal_text": "< 0.8 mmol/L",
        "borderline_text": "0.8–1.1 mmol/L",
        "high_text": ">= 1.2 mmol/L",
    },
    "Urea": {
        "label": "Blood Urea",
        "unit": "mmol/L",
        "type": "numeric",
        "min": 1.0,
        "max": 40.0,
        "step": 0.1,
        "default": 4.8,
        "modifiable": False,
        "normal": (2.5, 7.8),
        "borderline": (7.81, 10.9),
        "high": (11.0, 40.0),
        "normal_text": "2.5–7.8 mmol/L",
        "borderline_text": "7.9–10.9 mmol/L",
        "high_text": ">= 11.0 mmol/L",
    },
    "Cr": {
        "label": "Serum Creatinine",
        "unit": "µmol/L",
        "type": "numeric",
        "min": 20.0,
        "max": 900.0,
        "step": 1.0,
        "default": 68.0,
        "modifiable": False,
        "normal": (45.0, 106.0),
        "borderline": (106.1, 135.0),
        "high": (135.1, 900.0),
        "normal_text": "45–106 µmol/L",
        "borderline_text": "107–135 µmol/L",
        "high_text": "> 135 µmol/L",
    },
}

DERIVED_RATIO_SCHEMA: dict[str, dict[str, Any]] = {
    "TG_HDL_Ratio": {
        "label": "TG / HDL Ratio",
        "unit": "ratio",
        "min": 0.1,
        "max": 15.0,
        "normal": (0.1, 1.99),
        "borderline": (2.0, 2.99),
        "high": (3.0, 15.0),
        "normal_text": "< 2.0 (Insulin sensitive)",
        "borderline_text": "2.0–2.9 (Borderline IR)",
        "high_text": ">= 3.0 (High IR risk)",
    },
    "Non_HDL_Chol": {
        "label": "Non-HDL Cholesterol",
        "unit": "mmol/L",
        "min": 0.5,
        "max": 12.0,
        "normal": (0.5, 3.39),
        "borderline": (3.4, 4.09),
        "high": (4.1, 12.0),
        "normal_text": "< 3.4 mmol/L",
        "borderline_text": "3.4–4.0 mmol/L",
        "high_text": ">= 4.1 mmol/L",
    },
    "Urea_Cr_Ratio": {
        "label": "Urea / Creatinine Ratio",
        "unit": "ratio",
        "min": 0.01,
        "max": 0.50,
        "normal": (0.04, 0.12),
        "borderline": (0.121, 0.18),
        "high": (0.181, 0.50),
        "normal_text": "0.04–0.12",
        "borderline_text": "0.12–0.18",
        "high_text": "> 0.18 or < 0.04",
    },
}


def validate_patient_payload(
    payload: dict[str, Any], allow_missing: bool = False
) -> tuple[dict[str, float | int], list[str]]:
    """Validate and normalize a patient biomarker dictionary against BIOMARKER_SCHEMA."""
    cleaned: dict[str, float | int] = {}
    errors: list[str] = []

    for field in BASE_FEATURES:
        spec = BIOMARKER_SCHEMA[field]
        raw_val = payload.get(field)

        if raw_val is None or str(raw_val).strip() == "":
            if allow_missing and field != "Gender":
                cleaned[field] = np.nan
                continue
            errors.append(f"{spec['label']} ({field}) is required.")
            continue

        if spec["type"] == "categorical":
            key = str(raw_val).strip().upper()
            if key not in spec["allowed"]:
                errors.append(
                    f"{spec['label']} ({field}) must be 'M' or 'F' (or 0/1), got '{raw_val}'."
                )
            else:
                cleaned[field] = int(spec["allowed"][key])
        else:
            try:
                num = float(raw_val)
            except (TypeError, ValueError):
                errors.append(f"{spec['label']} ({field}) must be a valid number.")
                continue

            if not np.isfinite(num):
                errors.append(f"{spec['label']} ({field}) must be a finite number.")
                continue

            if num < spec["min"] or num > spec["max"]:
                errors.append(
                    f"{spec['label']} ({field}) must be between {spec['min']} and "
                    f"{spec['max']} {spec['unit']} (got {num}).".strip()
                )
            else:
                cleaned[field] = round(num, 4)

    return cleaned, errors


def _classify_range(value: float, spec: dict[str, Any]) -> str:
    """Classify a numeric value as Normal, Borderline, or High."""
    if spec.get("inverse_risk"):
        if value >= spec["normal"][0]:
            return "Normal"
        if value >= spec["borderline"][0]:
            return "Borderline"
        return "High"

    norm_lo, norm_hi = spec["normal"]
    bord_lo, bord_hi = spec["borderline"]
    if norm_lo <= value <= norm_hi:
        return "Normal"
    if bord_lo <= value <= bord_hi:
        return "Borderline"
    return "High"


def evaluate_biomarker_statuses(
    patient_data: dict[str, Any], derived_ratios: dict[str, float]
) -> list[dict[str, Any]]:
    """Return clinical range classifications and visual bar positions for all numeric biomarkers."""
    statuses: list[dict[str, Any]] = []

    for field in BASE_FEATURES:
        if field == "Gender":
            continue
        spec = BIOMARKER_SCHEMA[field]
        val = patient_data.get(field)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            continue
        val_f = float(val)
        pct = max(0.0, min(100.0, ((val_f - spec["min"]) / (spec["max"] - spec["min"])) * 100.0))
        statuses.append(
            {
                "key": field,
                "label": spec["label"],
                "value": round(val_f, 2),
                "unit": spec["unit"],
                "status": _classify_range(val_f, spec),
                "normal_text": spec["normal_text"],
                "borderline_text": spec["borderline_text"],
                "high_text": spec["high_text"],
                "bar_percent": round(pct, 1),
                "is_derived": False,
            }
        )

    for key, spec in DERIVED_RATIO_SCHEMA.items():
        val_f = float(derived_ratios[key])
        pct = max(0.0, min(100.0, ((val_f - spec["min"]) / (spec["max"] - spec["min"])) * 100.0))
        statuses.append(
            {
                "key": key,
                "label": spec["label"],
                "value": round(val_f, 3 if key == "Urea_Cr_Ratio" else 2),
                "unit": spec["unit"],
                "status": _classify_range(val_f, spec),
                "normal_text": spec["normal_text"],
                "borderline_text": spec["borderline_text"],
                "high_text": spec["high_text"],
                "bar_percent": round(pct, 1),
                "is_derived": True,
            }
        )

    return statuses
