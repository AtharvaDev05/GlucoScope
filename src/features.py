"""Custom scikit-learn transformer for leak-free clinical biomarker engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

BASE_FEATURES: list[str] = [
    "Gender",
    "AGE",
    "Urea",
    "Cr",
    "Glucose",
    "Chol",
    "TG",
    "HDL",
    "LDL",
    "VLDL",
    "BMI",
]

DERIVED_FEATURES: list[str] = [
    "TG_HDL_Ratio",
    "Non_HDL_Chol",
    "Urea_Cr_Ratio",
]

ALL_FEATURES: list[str] = BASE_FEATURES + DERIVED_FEATURES


def compute_derived_biomarkers(df: pd.DataFrame) -> pd.DataFrame:
    """Compute clinically validated derived biomarkers on a copy of the DataFrame.

    - TG_HDL_Ratio = TG / HDL (insulin resistance / metabolic syndrome marker)
    - Non_HDL_Chol = Chol - HDL (atherogenic cholesterol burden)
    - Urea_Cr_Ratio = Urea / Cr (renal function balance)

    Zero denominators are replaced with NaN so downstream in-pipeline imputation
    handles missing/invalid ratios without division-by-zero errors.
    """
    out = df[BASE_FEATURES].copy()

    hdl_safe = out["HDL"].replace(0, np.nan)
    cr_safe = out["Cr"].replace(0, np.nan)

    out["TG_HDL_Ratio"] = out["TG"] / hdl_safe
    out["Non_HDL_Chol"] = out["Chol"] - out["HDL"]
    out["Urea_Cr_Ratio"] = out["Urea"] / cr_safe
    return out


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer that appends derived clinical ratios."""

    def fit(self, X: pd.DataFrame | np.ndarray, y=None):
        """Stateless transformer; records feature names and returns self."""
        self.feature_names_in_ = np.asarray(BASE_FEATURES, dtype=object)
        self.n_features_in_ = len(BASE_FEATURES)
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        """Transform input features by appending derived clinical biomarkers."""
        if isinstance(X, pd.DataFrame):
            df = X[BASE_FEATURES].copy()
        else:
            df = pd.DataFrame(X, columns=BASE_FEATURES)
        return compute_derived_biomarkers(df)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return output feature names including derived clinical biomarkers."""
        return np.asarray(ALL_FEATURES, dtype=object)
