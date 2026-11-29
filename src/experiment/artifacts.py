"""Artifact logging helpers for matplotlib figures, DataFrames, and JSON."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import mlflow

if TYPE_CHECKING:
    import matplotlib.figure
    import pandas as pd


def log_figure(
    fig: matplotlib.figure.Figure,
    name: str,
    artifact_path: str = "charts",
) -> None:
    """Save a matplotlib figure as a PNG artifact."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / f"{name}.png"
        fig.savefig(path, bbox_inches="tight", dpi=150)
        mlflow.log_artifact(str(path), artifact_path=artifact_path)


def log_dataframe(
    df: pd.DataFrame,
    name: str,
    fmt: str = "csv",
    artifact_path: str = "tables",
) -> None:
    """Log a DataFrame as a CSV or parquet artifact."""
    with tempfile.TemporaryDirectory() as tmpdir:
        if fmt == "parquet":
            path = Path(tmpdir) / f"{name}.parquet"
            df.to_parquet(path)
        else:
            path = Path(tmpdir) / f"{name}.csv"
            df.to_csv(path)
        mlflow.log_artifact(str(path), artifact_path=artifact_path)


def log_json(
    data: dict | list,
    name: str,
    artifact_path: str = "metadata",
) -> None:
    """Log a dict or list as a JSON artifact."""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / f"{name}.json"
        path.write_text(json.dumps(data, indent=2, default=str))
        mlflow.log_artifact(str(path), artifact_path=artifact_path)


def log_directory(path: str | Path, artifact_path: str = "") -> None:
    """Log all files in a directory as artifacts."""
    mlflow.log_artifacts(str(path), artifact_path=artifact_path)
