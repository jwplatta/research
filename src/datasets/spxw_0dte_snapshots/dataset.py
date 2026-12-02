"""---
created_at: 2026-12-01
tags: [spxw, options, 0dte]
description: 0DTE SPXW entry/exit snapshot pairs for each trading day
---
"""

from __future__ import annotations

from datetime import date, datetime

import pandas as pd

from src.data.Dataset import Dataset

CT = "America/Chicago"

# Entry window: latest snapshot in the first hour of the session (08:30-09:30 CT)
_ENTRY_START_H = 8
_ENTRY_START_M = 30
_ENTRY_END_H = 9
_ENTRY_END_M = 30


def _load_spxw_intraday():
    spec = importlib.util.spec_from_file_location(
        "spxw_options_intraday",
        ROOT / "datasets" / "spxw-options-intraday" / "dataset.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.SpxwOptionsIntraday


class Spxw0dteSnapshots(Dataset):
    """0DTE SPXW entry snapshots, one trading day at a time.

    Wraps SpxwOptionsIntraday and returns a dict with the entry snapshot
    DataFrame and the underlying price at entry. Exit PNL is computed from
    SPX 1-min candle close prices, not from an exit option chain snapshot.

    Entry snap: latest snapshot with sampled_at in [09:30, 10:00] ET.
    Filtered to 0DTE contracts only (expiration_date == trade_date).
    Returns None for any day with no snapshot in the entry window.
    """

    def __init__(self, provider: str = "schwab") -> None:
        super().__init__(
            source=f"duckdb+minio (tractatus-lakehouse/{provider}/SPXW)",
            description=(
                f"0DTE SPXW entry snapshots ({provider}), "
                "entry at latest snap in 09:30-10:00 ET window"
            ),
        )
        self.provider = provider
        SpxwOptionsIntraday = _load_spxw_intraday()
        self._inner = SpxwOptionsIntraday(provider=provider)

    def open(self, start: date, end: date) -> None:
        """Open the underlying options dataset."""
        self._inner.open(start, end)

    def load_day(self, trade_date: date) -> dict | None:
        """Load entry snapshot for one 0DTE trading day.

        Returns a dict with keys:
            entry (pd.DataFrame): option chain at the entry snapshot
            underlying_price (float): median underlying_price at entry

        Returns None if the day has no snapshot in the [09:30, 10:00] ET window.
        """
        chain_df = self._inner.load_day(trade_date)
        if chain_df is None or chain_df.empty:
            return None

        # Filter to 0DTE contracts
        zero_dte = chain_df[
            pd.to_datetime(chain_df["expiration_date"]).dt.date == trade_date
        ].copy()
        if zero_dte.empty:
            return None

        # Convert sampled_at to CT
        if zero_dte["sampled_at"].dt.tz is None:
            zero_dte["sampled_at"] = zero_dte["sampled_at"].dt.tz_localize("UTC").dt.tz_convert(CT)
        else:
            zero_dte["sampled_at"] = zero_dte["sampled_at"].dt.tz_convert(CT)

        entry_start = pd.Timestamp(trade_date, tz=CT).replace(
            hour=_ENTRY_START_H, minute=_ENTRY_START_M, second=0, microsecond=0
        )
        entry_end = pd.Timestamp(trade_date, tz=CT).replace(
            hour=_ENTRY_END_H, minute=_ENTRY_END_M, second=0, microsecond=0
        )

        # Entry: latest snapshot in [09:30, 10:00] window
        window = zero_dte[
            (zero_dte["sampled_at"] >= entry_start)
            & (zero_dte["sampled_at"] <= entry_end)
        ]
        if window.empty:
            return None
        entry_time = window["sampled_at"].max()
        entry_snap = zero_dte[zero_dte["sampled_at"] == entry_time].copy()

        # Underlying price from entry
        underlying_col = None
        for col in ("underlying_price", "underlying", "spot"):
            if col in entry_snap.columns:
                underlying_col = col
                break
        if underlying_col is None:
            return None
        underlying_price = float(entry_snap[underlying_col].median())

        return {
            "entry": entry_snap,
            "underlying_price": underlying_price,
        }

    def close(self) -> None:
        """Close the underlying options dataset."""
        self._inner.close()

    def log_to_mlflow(self, name: str = "dataset") -> None:
        """Log dataset provenance to MLflow."""
        super().log_to_mlflow(name)
