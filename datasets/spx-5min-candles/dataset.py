"""SPX 5-minute candle dataset, RTH only."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data.Dataset import Dataset

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "candles"


class Spx5MinCandles(Dataset):
    """SPX 5-min candles from local parquet, converted to CT, filtered to RTH."""

    def __init__(self, years: list[int] | None = None):
        self.years = years or [2026]
        super().__init__(
            source="local parquet",
            description=f"SPX 5-min candles, years={self.years}, RTH 08:30–15:00 CT",
        )

    def load(self) -> pd.DataFrame:
        frames = []
        for year in self.years:
            path = DATA_DIR / f"spx_5min_{year}.parquet"
            if path.exists():
                frames.append(pd.read_parquet(path))
        if not frames:
            self.df = pd.DataFrame()
            return self.df

        df = pd.concat(frames, ignore_index=True)
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_convert(
            "America/Chicago"
        )
        df = df.set_index("datetime").sort_index()
        df = df.between_time("08:30", "15:00")
        self.df = df
        self.query = f"local parquet: spx_5min_{{year}}.parquet for years {self.years}"
        return self.df
