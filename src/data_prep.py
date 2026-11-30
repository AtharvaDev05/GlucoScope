"""Leak-free data curation and cleaning pipeline for clinical diabetes records."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import BASE_FEATURES

logger = logging.getLogger(__name__)

RAW_DATA_PATH = Path("data/raw/diabetes_raw.csv")
CLEAN_DATA_PATH = Path("data/processed/diabetes_clean.csv")

CLASS_MAPPING: dict[str, int] = {"N": 0, "P": 1, "Y": 2}
CLASS_LABELS: dict[int, str] = {0: "Non Diabetic", 1: "Prediabetic", 2: "Diabetic"}
GENDER_MAPPING: dict[str, int] = {"F": 0, "M": 1}

CLINICAL_LAB_COLUMNS: list[str] = [
    "Glucose",
    "BMI",
    "Urea",
    "Cr",
    "Chol",
    "TG",
    "HDL",
    "LDL",
    "VLDL",
]
IDENTIFIER_COLUMNS: list[str] = ["ID", "No_Pation"]


def curate_dataset(
    raw_path: Path | str = RAW_DATA_PATH,
    output_path: Path | str = CLEAN_DATA_PATH,
) -> pd.DataFrame:
    """Load raw clinical CSV, fix data quality issues, deduplicate, and save.

    Imputation is intentionally NOT performed here so that median imputation
    occurs strictly inside cross-validation folds and training splits.
    """
    raw_path = Path(raw_path)
    output_path = Path(output_path)

    df = pd.read_csv(raw_path)
    raw_count = len(df)

    # Drop non-predictive identifier columns if present
    cols_to_drop = [col for col in IDENTIFIER_COLUMNS if col in df.columns]
    if cols_to_drop:
        df = df.drop(columns=cols_to_drop)

    # Normalize target labels (strip trailing spaces like 'N ' / 'Y ')
    df["CLASS"] = df["CLASS"].astype(str).str.strip().str.upper()
    df["CLASS"] = df["CLASS"].map(CLASS_MAPPING)
    assert df["CLASS"].isna().sum() == 0, "Unexpected NaN values in CLASS after mapping"
    df["CLASS"] = df["CLASS"].astype(int)

    # Normalize Gender ('F'/'f' -> 0, 'M'/'m' -> 1)
    df["Gender"] = df["Gender"].astype(str).str.strip().str.upper().map(GENDER_MAPPING)
    assert df["Gender"].isna().sum() == 0, "Unexpected NaN values in Gender after mapping"
    df["Gender"] = df["Gender"].astype(int)

    # Replace physiologically impossible 0 values in clinical lab columns with NaN
    zero_replacements: dict[str, int] = {}
    for col in CLINICAL_LAB_COLUMNS:
        if col in df.columns:
            zero_count = int((df[col] == 0).sum())
            if zero_count > 0:
                zero_replacements[col] = zero_count
                df.loc[df[col] == 0, col] = np.nan

    # Deduplicate exact patient feature rows BEFORE any train/test splitting
    df = df[BASE_FEATURES + ["CLASS"]].copy()
    dedup_df = df.drop_duplicates(subset=BASE_FEATURES, keep="first").reset_index(drop=True)
    dedup_count = len(dedup_df)

    class_dist = {
        CLASS_LABELS[k]: int(v)
        for k, v in dedup_df["CLASS"].value_counts().sort_index().items()
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dedup_df.to_csv(output_path, index=False)

    logger.info(
        "Curated dataset: raw_rows=%d, deduplicated_rows=%d, removed_duplicates=%d, "
        "zero_to_nan=%s, class_distribution=%s",
        raw_count,
        dedup_count,
        raw_count - dedup_count,
        zero_replacements,
        class_dist,
    )
    print(
        f"Raw rows: {raw_count} | Deduplicated rows: {dedup_count} | "
        f"Removed duplicates: {raw_count - dedup_count}"
    )
    print(f"Zero values replaced with NaN: {zero_replacements}")
    print(f"Class distribution: {class_dist}")
    return dedup_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    curate_dataset()
