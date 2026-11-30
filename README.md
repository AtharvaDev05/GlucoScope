# 🩺 GlucoScope Clinical AI — Leak-Free Diabetes Risk Screening

A production-grade, clinically credible, leak-free Machine Learning web application for 3-stage diabetes risk stratification (**Non-Diabetic**, **Prediabetic**, **Diabetic**), continuous **0–100 Metabolic Risk Scoring**, per-patient **SHAP explainability**, and real-time **"What-If" lifestyle simulation**.

---

## 🛡️ Key Engineering & Clinical Upgrades (Leakage Resolution)

Earlier iterations of this project suffered from common tabular-ML pitfalls that inflated offline scores and broke real-world reliability:
1. **Duplicate Patient Leakage**: The raw `diabetes_new2.csv` dataset (1,000 rows) contained **177 exact duplicate feature rows**. Splitting before deduplication leaked identical test patients into training. We now deduplicate **before** splitting (`823` unique patient records).
2. **Unstripped Target Labels & Categorical Normalization**: Trailing whitespace in `CLASS` (`'N '`, `'Y '`) and mixed-case `Gender` (`'F'`, `'f'`, `'M'`) are normalized deterministically in `src/data_prep.py`.
3. **Zero-Value Lab Artifacts**: Physiologically impossible `0` values (e.g., `Chol = 0`) are converted to `np.nan` prior to splitting and imputed strictly **inside** cross-validation folds via `SimpleImputer(strategy='median')`.
4. **In-Fold Preprocessing & Probability Calibration**: `ClinicalFeatureEngineer`, `SimpleImputer`, `StandardScaler`, inside-fold balancing (`class_weight='balanced'` / `SMOTE`), and `CalibratedClassifierCV` (`sigmoid`, 5-fold) are encapsulated in a single leak-free pipeline.

---

## 🏗️ System Architecture & Clinical Feature Engineering

```
data/raw/diabetes_raw.csv        # Untouched original clinical dataset (1,000 rows)
data/processed/diabetes_clean.csv # Deduplicated, cleaned records (823 rows, NaNs preserved)
src/
  ├── data_prep.py               # Label normalization, zero->NaN, pre-split deduplication
  ├── features.py                # ClinicalFeatureEngineer sklearn transformer
  ├── train.py                   # Stratified 80/20 split, 5-fold CV benchmark, calibration
  ├── explainer.py               # SHAP KernelExplainer & 0-100 Metabolic Risk Score
  └── schema.py                  # Single source of truth for bounds, units & reference ranges
models/
  ├── diabetes_pipeline.joblib   # Calibrated inference pipeline
  └── metadata.json              # CV benchmarks, holdout metrics, medians & SHAP background
app/
  ├── __init__.py                # Flask app factory
  ├── routes.py                  # Web UI + /api/v1/predict + /api/v1/batch-predict
  └── database.py                # SQLite screening history (data/screenings.db)
```

### 🧬 Derived Clinical Biomarkers (`src/features.py`)
- **`TG_HDL_Ratio`** (`TG / HDL`): Validated surrogate marker for insulin resistance and atherogenic dyslipidemia.
- **`Non_HDL_Chol`** (`Chol - HDL`): Captures total atherogenic lipoprotein burden.
- **`Urea_Cr_Ratio`** (`Urea / Cr`): Evaluates renal function balance alongside metabolic screening.

---

## 📊 Honest Leak-Free Model Benchmarks

Evaluated on the **823 deduplicated patient records** (`658` train / `165` untouched 20% stratified holdout test set):

### Stratified 5-Fold Cross-Validation (Training Split)
| Candidate Pipeline | CV Macro F1 | Prediabetic Recall | CV Weighted F1 | CV Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **HistGradientBoosting (Balanced)** *(Selected)* | **0.9481 ± 0.0217** | **0.9048** | **0.9774** | **0.9772** |
| Decision Tree (Regularized + SMOTE) | 0.9300 ± 0.0267 | 0.9048 | 0.9731 | 0.9726 |
| Random Forest (SMOTE) | 0.9233 ± 0.0190 | 0.8381 | 0.9684 | 0.9681 |
| Random Forest (Balanced) | 0.9147 ± 0.0166 | 0.8381 | 0.9644 | 0.9635 |
| Logistic Regression (Multinomial + Balanced) | 0.7687 ± 0.0292 | 0.8095 | 0.9074 | 0.8952 |
| SVC (RBF + Balanced) | 0.7308 ± 0.0256 | 0.5857 | 0.9025 | 0.8967 |

### 🎯 Untouched 20% Holdout Test Performance (Calibrated Winner)
- **Accuracy**: `0.9818` (98.18%)
- **Macro F1**: `0.9557` | **Weighted F1**: `0.9814`
- **Multi-Class ROC-AUC (OvR Macro)**: `1.0000`
- **Per-Class F1**: Non-Diabetic `0.9444` (`19` support), Prediabetic `0.9333` (`8` support), Diabetic `0.9892` (`138` support)

---

## 🚀 Setup, Training, Testing & Running

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Curate deduplicated dataset
python -m src.data_prep

# 3. Train, benchmark, calibrate & export model + metadata
python -m src.train

# 4. Run automated test suite
pytest -v

# 5. Start the Flask web application
python run.py
```

---

## 🔌 REST API Usage

### `POST /api/v1/predict`
```bash
curl -X POST http://127.0.0.1:5000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Gender": "M",
    "AGE": 54,
    "Urea": 5.1,
    "Cr": 74,
    "Glucose": 210,
    "Chol": 5.8,
    "TG": 2.4,
    "HDL": 0.9,
    "LDL": 3.6,
    "VLDL": 1.1,
    "BMI": 31.5
  }'
```

### `POST /api/v1/batch-predict`
```bash
curl -X POST http://127.0.0.1:5000/api/v1/batch-predict \
  -F "file=@patients.csv"
```
Append `?download=1` to receive a downloadable ranked CSV attachment.

> **Disclaimer:** This application is a clinical decision-support and educational screening tool. It is not a substitute for professional medical diagnosis or laboratory confirmation (HbA1c / OGTT).
