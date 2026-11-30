"""SQLite persistence layer for anonymized clinical screening history."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

DEFAULT_DB_PATH = Path("data/screenings.db")


@contextmanager
def _connect(db_path: Path | str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Create the screenings table if it does not already exist."""
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS screenings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                patient_tag TEXT,
                input_json TEXT NOT NULL,
                derived_json TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                risk_score REAL NOT NULL,
                probabilities_json TEXT NOT NULL
            )
            """
        )


def save_screening(
    *,
    patient_tag: str | None,
    input_data: dict[str, Any],
    derived_ratios: dict[str, Any],
    predicted_class: str,
    risk_score: float,
    probabilities: dict[str, float],
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Persist an anonymized screening result and return the new record ID."""
    init_db(db_path)
    tag = patient_tag.strip() if patient_tag and patient_tag.strip() else None
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO screenings (
                created_at, patient_tag, input_json, derived_json,
                predicted_class, risk_score, probabilities_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                tag,
                json.dumps(input_data),
                json.dumps(derived_ratios),
                predicted_class,
                float(risk_score),
                json.dumps(probabilities),
            ),
        )
        return int(cursor.lastrowid)


def _deserialize_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "created_at": row["created_at"],
        "patient_tag": row["patient_tag"] or "Anonymous",
        "inputs": json.loads(row["input_json"]),
        "derived_ratios": json.loads(row["derived_json"]),
        "predicted_class": row["predicted_class"],
        "risk_score": row["risk_score"],
        "probabilities": json.loads(row["probabilities_json"]),
    }


def get_screenings(
    limit: int = 100,
    patient_tag: str | None = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Retrieve recent anonymized screenings, optionally filtered by patient_tag."""
    init_db(db_path)
    with _connect(db_path) as conn:
        if patient_tag and patient_tag.strip():
            rows = conn.execute(
                """
                SELECT * FROM screenings
                WHERE patient_tag = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (patient_tag.strip(), limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM screenings
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
    return [_deserialize_row(r) for r in rows]


def get_distinct_tags(db_path: Path | str = DEFAULT_DB_PATH) -> list[str]:
    """Return sorted distinct non-empty patient tags for history filtering."""
    init_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT DISTINCT patient_tag FROM screenings
            WHERE patient_tag IS NOT NULL AND patient_tag != ''
            ORDER BY patient_tag ASC
            """
        ).fetchall()
    return [r["patient_tag"] for r in rows]
