"""ES daily candle dataset with volume metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data.Dataset import Dataset

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "candles"


class EsDaily(Dataset):
    """ES daily candles with es_vol_units and 21-day rolling avg volume."""

    def __init__(self):
        super().__init__(
            source="local csv",
            description="ES daily candles with 21-day avg volume (shifted)",
        )

    def load(self) -> pd.DataFrame:
        path = DATA_DIR / "es_daily.csv"
        df = pd.read_csv(path, parse_dates=["datetime"])
        df["datetime"] = (
            pd.to_datetime(df["datetime"], utc=True).dt.tz_convert("America/Chicago")
        )
        df["sample_date"] = df["datetime"].dt.tz_localize(None).dt.normalize()
        df = df.set_index("sample_date").sort_index()
        assert df.index.is_unique, "Duplicate ES session dates"

        df["es_vol_units"] = df["volume"] * 50
        df["avg_vol_21"] = (
            df["es_vol_units"].rolling(21, min_periods=21).mean().shift(1)
        )

        self.df = df
        self.query = f"local csv: {path.name}"
        return self.df
