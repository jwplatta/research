"""---
created_at: 2026-11-30
tags: [candles, backtest, iceberg]
description: Intraday candle datasets loaded from the tractatus-iceberg lakehouse (tractatus.candles table)
---
"""

from __future__ import annotations
from pathlib import Path
import os
from datetime import date

import pandas as pd
from dotenv import load_dotenv


from src.data.Dataset import Dataset

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

ET = "America/New_York"


class DataNotAvailableError(RuntimeError):
    """Raised when candle data is not present in the Iceberg lakehouse."""


def _load_catalog():
    from pyiceberg.catalog import load_catalog
    return load_catalog("sql", **{
        "type": "sql",
        "uri": os.environ["ICEBERG_POSTGRES_URL"],
        "warehouse": f"s3://{os.environ['MINIO_ICEBERG_BUCKET']}",
        "s3.endpoint": f"http://{os.environ['MINIO_ENDPOINT']}",
        "s3.path-style-access": "true",
        "s3.access-key-id": os.environ["MINIO_ACCESS_KEY"],
        "s3.secret-access-key": os.environ["MINIO_SECRET_KEY"],
        "s3.region": "us-east-1",
    })


class CandleDataset(Dataset):
    """Base class for intraday candle datasets sourced from tractatus.candles (Iceberg).

    Subclasses declare symbol and interval as class attributes. The full date
    range is loaded upfront in open() -- candle data is small enough for this.
    load_day() uses the base class default to slice self.df by date.

    If no data is found for the requested range, raises DataNotAvailableError
    with the tractatus CLI command needed to fetch it.
    """

    symbol: str   # e.g. "SPX", "VIX", "SPY"
    interval: str  # e.g. "1min", "5min"

    def __init__(self) -> None:
        super().__init__(
            source="pyiceberg (tractatus.candles)",
            description=f"{self.__class__.symbol} {self.__class__.interval} candles from tractatus-iceberg",
        )

    def open(self, start: date, end: date) -> None:
        """Load all candles for [start, end) from the Iceberg table."""
        from pyiceberg.expressions import And, EqualTo, GreaterThanOrEqual, LessThan

        catalog = _load_catalog()
        table = catalog.load_table("tractatus.candles")

        arrow = table.scan(
            row_filter=And(
                And(
                    EqualTo("symbol", self.symbol),
                    EqualTo("interval", self.interval),
                ),
                And(
                    GreaterThanOrEqual("datetime", f"{start}T00:00:00+00:00"),
                    LessThan("datetime", f"{end}T00:00:00+00:00"),
                ),
            ),
            selected_fields=("datetime", "open", "high", "low", "close", "volume"),
        ).to_arrow()

        df = arrow.to_pandas()

        if df.empty:
            raise DataNotAvailableError(
                f"No {self.symbol} {self.interval} candles found in tractatus.candles "
                f"for {start} to {end}. "
                f"Fetch with:\n"
                f"  tractatus fetch candles --symbol {self.symbol} --freq {self.interval} "
                f"--start-date {start} --end-date {end}"
            )

        # All tractatus-lakehouse data is stored in UTC.
        # Intraday bars (1min, 5min) are converted to ET for consistency with market hours.
        # Daily bars are timestamped at 00:00 UTC of the *next* calendar day (19:00 ET close
        # = midnight UTC), so normalizing in UTC gives the correct trade date.
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        if self.interval == "daily":
            df["datetime"] = df["datetime"].dt.normalize()
        else:
            df["datetime"] = df["datetime"].dt.tz_convert(ET)
        df = df.set_index("datetime").sort_index()
        self.df = df

    # load_day() and close() use Dataset base class defaults


class Spx1MinCandles(CandleDataset):
    symbol = "SPX"
    interval = "1min"


class Spx5MinCandles(CandleDataset):
    symbol = "SPX"
    interval = "5min"


class Vix5MinCandles(CandleDataset):
    symbol = "VIX"
    interval = "5min"


class Vix9d1MinCandles(CandleDataset):
    symbol = "VIX9D"
    interval = "1min"


class Spy5MinCandles(CandleDataset):
    symbol = "SPY"
    interval = "5min"


class SpxDailyCandles(CandleDataset):
    symbol = "SPX"
    interval = "daily"


class VixDailyCandles(CandleDataset):
    symbol = "VIX"
    interval = "daily"


class Vix9dDailyCandles(CandleDataset):
    symbol = "VIX9D"
    interval = "daily"
