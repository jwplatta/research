"""Dataset — wraps a DataFrame with provenance for MLflow logging."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    import duckdb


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

    def load(self) -> pd.DataFrame:
        """Override in subclasses to define query + transform pipeline."""
        return self.df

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

        # Register as an MLflow Dataset so it shows in the UI Dataset column
        mlflow_ds = from_pandas(
            self.df,
            source=self.source,
            name=name,
        )
        mlflow.log_input(mlflow_ds, context=name)

        # Also log provenance as params for easy querying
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
