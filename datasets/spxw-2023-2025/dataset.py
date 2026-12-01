"""---
created_at: 2026-11-30
tags: [spxw, options, backtest]
description: SPXW intraday option chain snapshots (massive provider, 2023-09-26 to 2025-10-10) streamed one day at a time
---
"""

from __future__ import annotations

import importlib.util
import sys
from datetime import date, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

_spec = importlib.util.spec_from_file_location(
    "spxw_options_intraday",
    Path(__file__).resolve().parents[1] / "spxw-options-intraday" / "dataset.py",
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
SpxwOptionsIntraday = _mod.SpxwOptionsIntraday


PROVIDER = "massive"
ROOT = "SPXW"
FIRST_DATE = date(2023, 9, 26)
LAST_DATE = date(2025, 10, 10)


class SpxwOptions20232025(SpxwOptionsIntraday):
    """SPXW intraday option chain snapshots, 2023-09-26 to 2025-10-10.

    Coverage: ~513 trading days.
    Frequency: 1-minute snapshots, 08:30-15:00 CT (~390 snapshots/day).
    Data volume: ~16k rows/day -- never load the full range; streams one day
    at a time via BacktestEngine (open/load_day/close interface).

    Args:
        columns: Column projection. None returns all columns.
        before_time: If set, only rows with sampled_at before this ET time are
            returned (pushed into DuckDB WHERE clause).
    """

    def __init__(
        self,
        columns: list[str] | None = None,
        before_time: time | None = None,
    ) -> None:
        super().__init__(
            columns=columns,
            before_time=before_time,
            root=ROOT,
            provider=PROVIDER,
        )
        self.description = (
            f"SPXW intraday option chain snapshots, "
            f"{FIRST_DATE} to {LAST_DATE}, 1-min frequency"
            + (f", before {before_time} ET" if before_time else "")
        )
