"""SPXW option chain dataset from schwab provider, 2026.

Loads the first pre-open snapshot (08:30–09:30 CT) per expiry per day
from the tractatus-lakehouse MinIO bucket.
"""

from __future__ import annotations

import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data.Dataset import Dataset
from util.minio import get_duckdb_conn

CT = ZoneInfo("America/Chicago")

QUERY = """\
SELECT
    contract_type,
    underlying_symbol,
    underlying_price,
    symbol,
    option_root,
    strike,
    expiration_date,
    last,
    last_size,
    mark,
    bid,
    bid_size,
    ask,
    ask_size,
    open_interest,
    total_volume,
    volatility,
    theoretical_volatility,
    delta,
    gamma,
    theta,
    vega,
    sampled_at,
    CAST(timezone('America/Chicago', sampled_at) AS DATE) AS sample_date
FROM read_parquet('s3://tractatus-lakehouse/options/schwab/2026/*/*/SPXW_samples_*.parquet')
WHERE expiration_date >= CAST(timezone('America/Chicago', sampled_at) AS DATE)
  AND timezone('America/Chicago', sampled_at) > TIMESTAMP '2026-01-01 00:00:00'
  AND timezone('America/Chicago', sampled_at) < TIMESTAMP '2026-11-20 00:00:00'
  AND CAST(timezone('America/Chicago', sampled_at) AS TIME) >= TIME '08:30:00'
  AND CAST(timezone('America/Chicago', sampled_at) AS TIME) < TIME '09:30:00'
QUALIFY sampled_at = MIN(sampled_at) OVER (
    PARTITION BY expiration_date, CAST(timezone('America/Chicago', sampled_at) AS DATE)
)
"""


class SpxwSchwab2026(Dataset):
    """SPXW schwab 2026 — first RTH snapshot per expiry/day."""

    def __init__(self):
        super().__init__(
            query=QUERY,
            source="duckdb+minio (tractatus-lakehouse/schwab)",
            description="SPXW option chains, schwab provider, Jan-Nov 2026, "
            "first snapshot 08:30-09:30 CT per expiry/day",
        )

    def load(self) -> pd.DataFrame:
        conn = get_duckdb_conn()
        try:
            self.df = conn.execute(QUERY).df()
        finally:
            conn.close()

        self.df["sampled_at"] = pd.to_datetime(self.df["sampled_at"], utc=True)
        self.df["sampled_at_ct"] = self.df["sampled_at"].dt.tz_convert(CT)
        return self.df
