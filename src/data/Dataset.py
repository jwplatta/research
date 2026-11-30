"""Dataset — wraps a DataFrame with provenance for MLflow logging."""

from __future__ import annotations

import inspect
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    import duckdb

_REPO_ROOT = Path(__file__).resolve().parents[2]


class Dataset:
    """Wraps a DataFrame with provenance (query, source, description).

    Subclass and override ``load()`` to define reusable dataset pipelines
    in the ``datasets/`` folder.
    """

    def __init__(
        self,
        df: pd.DataFrame | None = None,
        query: str = "",
        source: str = "unknown",
        description: str = "",
    ):
        self.df = df if df is not None else pd.DataFrame()
        self.query = query
        self.source = source
        self.description = description
        self.definition_path = getattr(type(self), "_definition_path", "")

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # Capture the file that defines the subclass at class creation time,
        # before importlib dynamic loading loses track of it.
        frame = inspect.stack()[1]
        try:
            src_file = Path(frame.filename).resolve()
            cls._definition_path = str(src_file.relative_to(_REPO_ROOT))
        except ValueError:
            cls._definition_path = frame.filename

    def load(self) -> pd.DataFrame:
        """Override in subclasses to define query + transform pipeline."""
        return self.df

    # ------------------------------------------------------------------
    # Backtest streaming interface
    # ------------------------------------------------------------------

    def open(self, start: date, end: date) -> None:
        """Called by BacktestEngine before the run begins.

        Use to open connections, pre-compute URI maps, or load small reference
        data upfront. Default: no-op.
        """

    def load_day(self, trade_date: date) -> pd.DataFrame | None:
        """Load data for a single trading day.

        Called per day by BacktestEngine. Returns None to signal the engine
        to skip that trading day.

        Default: slice self.df by date (suitable for small datasets loaded
        upfront in open()). Subclasses handling large data should override
        to fetch one day at a time.
        """
        if self.df.empty:
            return None
        if "sampled_at" in self.df.columns:
            mask = pd.to_datetime(self.df["sampled_at"]).dt.date == trade_date
            day = self.df[mask]
        elif hasattr(self.df.index, "date"):
            day = self.df[self.df.index.date == trade_date]
        else:
            return self.df
        return day.sort_index() if not day.empty else None

    def close(self) -> None:
        """Called by BacktestEngine after the run ends. Release connections. Default: no-op."""

    @classmethod
    def from_duckdb(
        cls,
        sql: str,
        conn: duckdb.DuckDBPyConnection | None = None,
    ) -> Dataset:
        """Execute SQL against a MinIO-configured DuckDB connection."""
        from util.minio import get_duckdb_conn

        own_conn = conn is None
        if own_conn:
            conn = get_duckdb_conn()
        try:
            df = conn.execute(sql).df()
        finally:
            if own_conn:
                conn.close()
        return cls(df=df, query=sql, source="duckdb+minio")

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, description: str = "") -> Dataset:
        """Wrap an existing DataFrame."""
        return cls(df=df, source="dataframe", description=description)

    def log_to_mlflow(self, name: str = "dataset") -> None:
        """Log dataset to MLflow using mlflow.log_input() so it appears in the Dataset column.

        Also logs provenance (query, source, row count) as params.
        """
        import mlflow
        from mlflow.data.pandas_dataset import from_pandas

        # Use the dataset definition file path as the MLflow source so it
        # shows up as "Path" in the UI Dataset panel.
        mlflow_source = self.definition_path or self.source
        mlflow_ds = from_pandas(self.df, source=mlflow_source, name=name)
        mlflow.log_input(mlflow_ds, context=name)

        # Also log provenance as params for easy querying
        if self.definition_path:
            mlflow.log_param(f"{name}.definition", self.definition_path)
        if self.query:
            q = self.query if len(self.query) <= 500 else self.query[:497] + "..."
            mlflow.log_param(f"{name}.query", q)
        if self.source:
            mlflow.log_param(f"{name}.source", self.source)
        if self.description:
            desc = self.description[:500]
            mlflow.log_param(f"{name}.description", desc)
        mlflow.log_param(f"{name}.rows", len(self.df))
        cols = ",".join(self.df.columns)
        if len(cols) > 500:
            cols = cols[:497] + "..."
        mlflow.log_param(f"{name}.columns", cols)
