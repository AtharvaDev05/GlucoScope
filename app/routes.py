"""Flask web routes and REST API endpoints for clinical diabetes screening."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import Blueprint, Response, current_app, jsonify, render_template, request

from app.database import get_distinct_tags, get_screenings, save_screening
from src.data_prep import CLASS_LABELS
from src.explainer import compute_metabolic_risk_score, explain_patient
from src.features import BASE_FEATURES, compute_derived_biomarkers
from src.schema import (
    BIOMARKER_SCHEMA,
    DERIVED_RATIO_SCHEMA,
    evaluate_biomarker_statuses,
    validate_patient_payload,
)

bp = Blueprint("main", __name__)


def _load_metadata() -> dict[str, Any]:
    meta_path = Path(current_app.config["METADATA_PATH"])
    if not meta_path.exists():
        return {}
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _run_single_inference(cleaned: dict[str, Any]) -> dict[str, Any]:
    result = explain_patient(
        cleaned,
        model_path=current_app.config["MODEL_PATH"],
        metadata_path=current_app.config["METADATA_PATH"],
    )
    result["biomarker_statuses"] = evaluate_biomarker_statuses(
        cleaned, result["derived_ratios"]
    )
    result["inputs"] = cleaned
    return result


@bp.route("/", methods=["GET"])
def landing():
    """Render landing page with honest CV and holdout benchmarks from metadata.json."""
    metadata = _load_metadata()
    return render_template("landing.html", metadata=metadata)


@bp.route("/screen", methods=["GET"])
def screen():
    """Render single-patient screening form and CSV batch upload workspace."""
    return render_template(
        "screen.html",
        schema=BIOMARKER_SCHEMA,
        base_features=BASE_FEATURES,
        errors=[],
        form_values={},
    )


@bp.route("/predict", methods=["POST"])
def predict_form():
    """Handle single-patient HTML form submission, persist to SQLite, and render result."""
    payload = request.form.to_dict()
    patient_tag = payload.get("patient_tag", "")
    cleaned, errors = validate_patient_payload(payload)

    if errors:
        return (
            render_template(
                "screen.html",
                schema=BIOMARKER_SCHEMA,
                base_features=BASE_FEATURES,
                errors=errors,
                form_values=payload,
            ),
            400,
        )

    result = _run_single_inference(cleaned)
    screening_id = save_screening(
        patient_tag=patient_tag,
        input_data=cleaned,
        derived_ratios=result["derived_ratios"],
        predicted_class=result["predicted_class"],
        risk_score=result["risk_score"],
        probabilities=result["probabilities"],
        db_path=current_app.config["DATABASE_PATH"],
    )

    return render_template(
        "result.html",
        result=result,
        schema=BIOMARKER_SCHEMA,
        patient_tag=patient_tag.strip() if patient_tag else "Anonymous",
        screening_id=screening_id,
    )


@bp.route("/api/v1/predict", methods=["POST"])
def api_predict():
    """Stateless JSON REST API returning prediction, probabilities, risk score, and SHAP drivers."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "Request body must be a valid JSON object."}), 400

    cleaned, errors = validate_patient_payload(payload)
    if errors:
        return jsonify({"error": "Validation failed", "details": errors}), 400

    result = _run_single_inference(cleaned)
    return jsonify(result), 200


@bp.route("/api/v1/batch-predict", methods=["POST"])
def api_batch_predict():
    """Accept a CSV upload, validate rows, run vectorized inference, and return summary + CSV."""
    if "file" not in request.files:
        return jsonify({"error": "No CSV file uploaded under form key 'file'."}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Uploaded file has an empty filename."}), 400

    try:
        df_raw = pd.read_csv(file)
    except Exception as exc:
        return jsonify({"error": f"Failed to parse CSV: {exc}"}), 400

    if df_raw.empty:
        return jsonify({"error": "Uploaded CSV contains zero rows."}), 400

    missing_cols = [col for col in BASE_FEATURES if col not in df_raw.columns]
    if missing_cols:
        return (
            jsonify(
                {
                    "error": "CSV is missing required clinical columns.",
                    "missing_columns": missing_cols,
                }
            ),
            400,
        )

    cleaned_rows: list[dict[str, Any]] = []
    row_errors: list[dict[str, Any]] = []

    for idx, row in df_raw.iterrows():
        cleaned, errs = validate_patient_payload(row.to_dict(), allow_missing=True)
        if errs:
            row_errors.append({"row": int(idx) + 1, "errors": errs})
        else:
            cleaned_rows.append(cleaned)

    if row_errors:
        return (
            jsonify(
                {
                    "error": "Batch CSV validation failed on one or more rows.",
                    "row_errors": row_errors[:20],
                }
            ),
            400,
        )

    batch_df = pd.DataFrame(cleaned_rows)[BASE_FEATURES]
    model = joblib.load(current_app.config["MODEL_PATH"])
    probs = model.predict_proba(batch_df)
    pred_indices = np.argmax(probs, axis=1)

    with open(current_app.config["METADATA_PATH"], "r", encoding="utf-8") as f:
        metadata = json.load(f)
    medians = metadata.get("train_medians", {})
    derived_df = compute_derived_biomarkers(batch_df.fillna(medians))

    results: list[dict[str, Any]] = []
    for i in range(len(batch_df)):
        p_row = probs[i]
        pred_idx = int(pred_indices[i])
        risk_score = compute_metabolic_risk_score(p_row)
        record = {
            "row_number": i + 1,
            **{col: (None if pd.isna(batch_df.iloc[i][col]) else float(batch_df.iloc[i][col])) for col in BASE_FEATURES},
            "TG_HDL_Ratio": round(float(derived_df["TG_HDL_Ratio"].iloc[i]), 2),
            "Non_HDL_Chol": round(float(derived_df["Non_HDL_Chol"].iloc[i]), 2),
            "Urea_Cr_Ratio": round(float(derived_df["Urea_Cr_Ratio"].iloc[i]), 3),
            "predicted_class": CLASS_LABELS[pred_idx],
            "risk_score": risk_score,
            "p_non_diabetic": round(float(p_row[0]), 4),
            "p_prediabetic": round(float(p_row[1]), 4),
            "p_diabetic": round(float(p_row[2]), 4),
        }
        results.append(record)

    results_sorted = sorted(results, key=lambda r: r["risk_score"], reverse=True)
    out_df = pd.DataFrame(results_sorted)
    csv_buffer = io.StringIO()
    out_df.to_csv(csv_buffer, index=False)

    if request.args.get("download") == "1":
        return Response(
            csv_buffer.getvalue(),
            mimetype="text/csv",
            headers={"Content-Disposition": "attachment; filename=diabetes_batch_predictions.csv"},
        )

    class_counts = {
        "Non Diabetic": sum(1 for r in results if r["predicted_class"] == "Non Diabetic"),
        "Prediabetic": sum(1 for r in results if r["predicted_class"] == "Prediabetic"),
        "Diabetic": sum(1 for r in results if r["predicted_class"] == "Diabetic"),
    }
    avg_risk = round(float(np.mean([r["risk_score"] for r in results])), 1)

    return jsonify(
        {
            "summary": {
                "total_patients": len(results),
                "average_risk_score": avg_risk,
                "class_counts": class_counts,
            },
            "results": results_sorted,
            "csv_data": csv_buffer.getvalue(),
        }
    ), 200


@bp.route("/history", methods=["GET"])
def history():
    """Display anonymized screening history and longitudinal risk trends."""
    selected_tag = request.args.get("tag", "").strip()
    screenings = get_screenings(
        limit=100,
        patient_tag=selected_tag or None,
        db_path=current_app.config["DATABASE_PATH"],
    )
    tags = get_distinct_tags(db_path=current_app.config["DATABASE_PATH"])
    return render_template(
        "history.html",
        screenings=screenings,
        tags=tags,
        selected_tag=selected_tag,
    )


@bp.route("/info", methods=["GET"])
def info():
    """Render clinical biomarker guide, derived ratios, and medical disclaimers."""
    return render_template(
        "info.html",
        schema=BIOMARKER_SCHEMA,
        derived_schema=DERIVED_RATIO_SCHEMA,
    )
