"""Core MLflow helpers — setup, safe logging, git tagging."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

import mlflow

TRACKING_URI = "http://127.0.0.1:5005"

_REPO_ROOT = Path(__file__).resolve().parents[2]


def get_git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def setup_tracking(experiment_name: str, tracking_uri: str = TRACKING_URI) -> None:
    """Set MLflow tracking URI + experiment. Auto-tag git commit."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_metric_safe(key: str, value: Any) -> None:
    """Log a metric only if the value is a finite number."""
    if value is None:
        return
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return
    if math.isfinite(numeric):
        mlflow.log_metric(key, numeric)


def log_params_dict(d: dict, prefix: str = "") -> None:
    """Log a dict as MLflow params. JSON-serializes complex values.

    Nested keys are flattened with dots: ``{"a": {"b": 1}}`` → param ``a.b``.
    """
    for key, value in d.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            log_params_dict(value, prefix=full_key)
        else:
            str_value = json.dumps(value, default=str) if not isinstance(value, str) else value
            # MLflow param values are limited to 500 chars
            if len(str_value) > 500:
                str_value = str_value[:497] + "..."
            mlflow.log_param(full_key, str_value)
