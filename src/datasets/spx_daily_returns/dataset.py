"""---
created_at: 2026-11-30
tags: [spx, candles]
description: SPX daily open-to-close returns from IBKR 1-min candles
---
"""

from __future__ import annotations

from datetime import time

import pandas as pd


from src.data.Dataset import Dataset


class SpxDailyReturns(Dataset):
    """Load daily SPX returns from local regular-session candles."""

    def __init__(self):
        super().__init__(
            source="local IBKR 1-min SPX parquet candles",
            description="SPX daily open-to-close returns from IBKR 1-min candles",
        )

    def load(self) -> pd.DataFrame:
        columns = ["date", "open", "close", "daily_ret", "abs_daily_ret"]
        candle_dir = Path.home() / ".tickrake/data/candles/ibkr-paper/1min"
        frames = []
        for year in (2025, 2026):
            path = candle_dir / str(year) / "SPX.parquet"
            if not path.exists():
                continue
            candles = pd.read_parquet(path, columns=["datetime", "open", "close"])
            timestamps = pd.to_datetime(candles["datetime"])
            if timestamps.dt.tz is None:
                timestamps = timestamps.dt.tz_localize("US/Eastern")
            else:
                timestamps = timestamps.dt.tz_convert("US/Eastern")
            candles["datetime"] = timestamps
            frames.append(candles)

        if not frames:
            self.df = pd.DataFrame(columns=columns)
            return self.df

        candles = pd.concat(frames, ignore_index=True).sort_values("datetime")
        session_time = candles["datetime"].dt.time
        candles = candles[(session_time >= time(9, 30)) & (session_time < time(16, 0))].copy()
        candles["date"] = candles["datetime"].dt.date
        daily = candles.groupby("date", sort=True).agg(open=("open", "first"), close=("close", "last"))
        daily["daily_ret"] = daily["close"] / daily["open"] - 1
        daily["abs_daily_ret"] = daily["daily_ret"].abs()
        self.df = daily.reset_index()[columns]
        return self.df
