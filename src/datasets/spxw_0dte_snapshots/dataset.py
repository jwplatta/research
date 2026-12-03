"""---
created_at: 2026-12-01
tags: [spxw, options, 0dte]
description: 0DTE SPXW option chain snapshots for each trading day
---
"""

from __future__ import annotations

from datetime import date, time, timedelta

import pandas as pd

from src.data.Dataset import Dataset
from src.datasets.spxw_options_intraday.dataset import SpxwOptionsIntraday

CT = "America/Chicago"


class Spxw0dteSnapshots(Dataset):
    """0DTE SPXW option chain snapshots for a given trading day.

    Wraps SpxwOptionsIntraday, filters to same-day expiry contracts, and
    converts sampled_at to CT.

    Args:
        provider: Data provider (default: "schwab").
        entry_window: Optional tuple of (start_time, end_time) in CT. When
            provided, load_day() returns only the last snapshot within that
            window rather than all snapshots. The end_time is pushed down to
            DuckDB via SpxwOptionsIntraday's before_time (converted to ET by
            adding 1 hour — CT is always 1 hour behind ET). The start_time
            filter is applied in Python after loading.
    """

    def __init__(
        self,
        provider: str = "schwab",
        entry_window: tuple[time, time] | None = None,
    ) -> None:
        self.provider = provider
        self.entry_window = entry_window

        if entry_window is not None:
            _, window_end_ct = entry_window
            # CT is always 1 hour behind ET — add 1 hour to get ET cutoff.
            # Use timedelta arithmetic on a dummy date to handle hour overflow.
            dummy = pd.Timestamp("2000-01-01").replace(
                hour=window_end_ct.hour, minute=window_end_ct.minute
            ) + timedelta(hours=1)
            before_time_et = time(dummy.hour, dummy.minute)
        else:
            before_time_et = None

        super().__init__(
            source=f"duckdb+minio (tractatus-lakehouse/{provider}/SPXW)",
            description=(
                f"0DTE SPXW snapshots ({provider}), CT timezone"
                + (
                    f", entry window {entry_window[0].strftime('%H:%M')}"
                    f"–{entry_window[1].strftime('%H:%M')} CT"
                    if entry_window
                    else ", all intraday samples"
                )
            ),
        )
        self._inner = SpxwOptionsIntraday(
            provider=provider, before_time=before_time_et
        )

    def open(self, start: date, end: date) -> None:
        self._inner.open(start, end)

    def load_day(self, trade_date: date) -> pd.DataFrame | None:
        """Return 0DTE snapshots for trade_date in CT.

        Without entry_window: returns all snapshots for the day.
        With entry_window: returns only the last snapshot within the window.
        Returns None if no data or no snapshot found in the window.
        """
        chain_df = self._inner.load_day(trade_date)
        if chain_df is None or chain_df.empty:
            return None

        zero_dte = chain_df[
            pd.to_datetime(chain_df["expiration_date"]).dt.date == trade_date
        ].copy()
        del chain_df

        if zero_dte.empty:
            return None

        if zero_dte["sampled_at"].dt.tz is None:
            zero_dte["sampled_at"] = (
                zero_dte["sampled_at"].dt.tz_localize("UTC").dt.tz_convert(CT)
            )
        else:
            zero_dte["sampled_at"] = zero_dte["sampled_at"].dt.tz_convert(CT)

        if self.entry_window is None:
            return zero_dte

        window_start_ct, window_end_ct = self.entry_window
        start_ts = pd.Timestamp(trade_date, tz=CT).replace(
            hour=window_start_ct.hour, minute=window_start_ct.minute, second=0
        )
        end_ts = pd.Timestamp(trade_date, tz=CT).replace(
            hour=window_end_ct.hour, minute=window_end_ct.minute, second=59
        )

        window = zero_dte[
            (zero_dte["sampled_at"] >= start_ts) & (zero_dte["sampled_at"] <= end_ts)
        ]
        if window.empty:
            return None

        last_time = window["sampled_at"].max()
        return zero_dte[zero_dte["sampled_at"] == last_time].copy()

    def close(self) -> None:
        self._inner.close()

    def log_to_mlflow(self, name: str = "dataset") -> None:
        super().log_to_mlflow(name)
