"""Flask application factory for Diabetes Risk Screening & Analytics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from flask import Flask

from app.database import DEFAULT_DB_PATH, init_db


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    """Create and configure the Flask application."""
    root_dir = Path(__file__).resolve().parent.parent
    app = Flask(
        __name__,
        template_folder=str(root_dir / "templates"),
        static_folder=str(root_dir / "static"),
    )
    app.config.from_mapping(
        SECRET_KEY="clinical-diabetes-screening-dev-key",
        DATABASE_PATH=str(root_dir / DEFAULT_DB_PATH),
        MODEL_PATH=str(root_dir / "models" / "diabetes_pipeline.joblib"),
        METADATA_PATH=str(root_dir / "models" / "metadata.json"),
    )

    if test_config:
        app.config.update(test_config)

    init_db(app.config["DATABASE_PATH"])

    from app.routes import bp

    app.register_blueprint(bp)
    return app
