"""Automated tests for Flask routes, REST API validation, batch inference, and SQLite history."""

from __future__ import annotations

import io
import pytest

from app import create_app


@pytest.fixture()
def client(tmp_path):
    db_file = tmp_path / "test_screenings.db"
    app = create_app({"TESTING": True, "DATABASE_PATH": str(db_file)})
    with app.test_client() as test_client:
        yield test_client


VALID_PATIENT = {
    "Gender": "M",
    "AGE": 54,
    "Urea": 5.1,
    "Cr": 74.0,
    "Glucose": 210.0,
    "Chol": 5.8,
    "TG": 2.4,
    "HDL": 0.9,
    "LDL": 3.6,
    "VLDL": 1.1,
    "BMI": 31.5,
}


def test_html_pages_render_200(client):
    for route in ["/", "/screen", "/history", "/info"]:
        resp = client.get(route)
        assert resp.status_code == 200


def test_api_predict_valid_patient(client):
    resp = client.post("/api/v1/predict", json=VALID_PATIENT)
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["predicted_class"] in {"Non Diabetic", "Prediabetic", "Diabetic"}
    assert 0.0 <= data["risk_score"] <= 100.0
    assert abs(sum(data["probabilities"].values()) - 1.0) < 1e-3
    assert "TG_HDL_Ratio" in data["derived_ratios"]
    assert len(data["shap_contributions"]) == 11
    assert len(data["biomarker_statuses"]) == 13


@pytest.mark.parametrize(
    "bad_override",
    [
        {"Glucose": -5},
        {"Glucose": 900},
        {"BMI": 5},
        {"AGE": 150},
        {"Gender": "X"},
    ],
)
def test_api_predict_rejects_out_of_range_inputs(client, bad_override):
    payload = {**VALID_PATIENT, **bad_override}
    resp = client.post("/api/v1/predict", json=payload)
    assert resp.status_code == 400
    data = resp.get_json()
    assert "error" in data


def test_api_batch_predict_and_csv_download(client):
    csv_content = (
        "Gender,AGE,Urea,Cr,Glucose,Chol,TG,HDL,LDL,VLDL,BMI\n"
        "M,54,5.1,74,210,5.8,2.4,0.9,3.6,1.1,31.5\n"
        "F,34,4.1,58,88,4.2,0.9,1.7,2.1,0.4,22.0\n"
    ).encode("utf-8")

    resp = client.post(
        "/api/v1/batch-predict",
        data={"file": (io.BytesIO(csv_content), "batch.csv")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["summary"]["total_patients"] == 2
    assert len(data["results"]) == 2
    assert data["results"][0]["risk_score"] >= data["results"][1]["risk_score"]
    assert "predicted_class" in data["csv_data"]


def test_form_predict_persists_to_history(client):
    form_data = {**VALID_PATIENT, "patient_tag": "Checkup-UnitTest"}
    resp = client.post("/predict", data=form_data)
    assert resp.status_code == 200
    assert b"What-If" in resp.data

    hist = client.get("/history?tag=Checkup-UnitTest")
    assert hist.status_code == 200
    assert b"Checkup-UnitTest" in hist.data
