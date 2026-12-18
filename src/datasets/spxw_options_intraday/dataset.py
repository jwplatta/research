"""---
created_at: 2026-11-30
tags: [spxw, options, backtest]
description: SPXW intraday option chain snapshots streamed one day at a time from tractatus-lakehouse
---
"""
from __future__ import annotations

import logging

from datetime import date, datetime, time, timezone
from typing import TYPE_CHECKING

import pandas as pd


from src.data.Dataset import Dataset
from src.util.minio import get_duckdb_conn, option_parquet_uris

if TYPE_CHECKING:
    import duckdb

ET = "America/New_York"


class SpxwOptionsIntraday(Dataset):
    """SPXW intraday option chain snapshots, streamed one trading day at a time.

    Designed for use with BacktestEngine. Never loads the full date range into
    memory -- opens a persistent DuckDB connection in open() and queries one
    day's parquet file per load_day() call.

    Args:
        columns: Column projection (list of column names). None means all columns.
        before_time: If set, only rows with sampled_at before this ET time are
            returned. Pushed into the DuckDB WHERE clause for efficiency.
        root: Option root symbol (default: "SPXW").
        provider: Data provider (default: "schwab").
        bucket: MinIO bucket (default: "tractatus-lakehouse").
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        before_time: time | None = None,
        root: str = "SPXW",
        provider: str = "schwab",
        bucket: str = "tractatus-lakehouse",
    ) -> None:
        super().__init__(
            source=f"duckdb+minio ({bucket}/{provider}/{root})",
            description=(
                f"{root} intraday option chain snapshots ({provider}), "
                f"streamed per day"
                + (f", before {before_time} ET" if before_time else "")
            ),
        )
        self.columns = columns
        self.before_time = before_time
        self.root = root
        self.provider = provider
        self.bucket = bucket
        self._uri_map: dict[date, str] = {}
        self._conn: duckdb.DuckDBPyConnection | None = None

    def open(self, start: date, end: date) -> None:
        """Build URI map and open persistent DuckDB connection."""
        uris = option_parquet_uris(self.root, start, end, self.provider, self.bucket)
        d = start
        from datetime import timedelta
        for uri in uris:
            self._uri_map[d] = uri
            d += timedelta(days=1)
        self._conn = get_duckdb_conn()
        select = ", ".join(self.columns) if self.columns else "*"
        self.query = (
            f"SELECT {select} FROM read_parquet('<uri>', union_by_name=true)"
            + (f" WHERE sampled_at < {self.before_time} ET" if self.before_time else "")
        )

    def load_day(self, trade_date: date, zero_dte_only: bool = False) -> pd.DataFrame | None:
        """Query one day's parquet from MinIO. Returns None to skip the day.

        Args:
            trade_date: The trading day to load.
            zero_dte_only: If True, adds WHERE expiration_date = trade_date to
                the DuckDB query, filtering to 0DTE contracts before loading
                into memory.
        """
        uri = self._uri_map.get(trade_date)
        if uri is None:
            return None

        select = ", ".join(self.columns) if self.columns else "*"

        clauses = []
        if self.before_time is not None:
            before_dt = datetime.combine(trade_date, self.before_time).replace(
                tzinfo=__import__("zoneinfo").ZoneInfo(ET)
            )
            before_utc = before_dt.astimezone(timezone.utc)
            ts_str = before_utc.strftime("%Y-%m-%d %H:%M:%S")
            clauses.append(f"sampled_at < TIMESTAMPTZ '{ts_str}'")
        if zero_dte_only:
            clauses.append(f"expiration_date = DATE '{trade_date}'")

        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"SELECT {select} FROM read_parquet('{uri}', union_by_name=true){where}"

        try:
            df = self._conn.execute(query).df()
        except Exception as exc:
            logging.getLogger("backtest").warning(
                "Failed to load option data for %s from %s: %s: %s",
                trade_date,
                uri,
                type(exc).__name__,
                exc,
            )
            return None

        if df.empty:
            return None

        if "sampled_at" in df.columns:
            df["sampled_at"] = pd.to_datetime(df["sampled_at"], utc=True).dt.tz_convert(ET)
            df = df.sort_values("sampled_at").reset_index(drop=True)

        return df

    def close(self) -> None:
        """Close the DuckDB connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None
