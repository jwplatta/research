"""BacktestEngine -- iterates time buckets and calls strategy.step()."""

from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from backtest.logger import configure as configure_logger
from backtest.portfolio import Portfolio
from backtest.result import BacktestResult
from backtest.strategy import Strategy

TZ = ZoneInfo("America/New_York")

_BAR_SIZES = {
    "1min": timedelta(minutes=1),
    "5min": timedelta(minutes=5),
    "30min": timedelta(minutes=30),
    "1d": None,  # daily -- single step per day, full day's data
}

_RTH_START = time(9, 30)
_RTH_END = time(16, 0)


class BacktestEngine:
    """Drives a backtest by iterating trading days and time buckets.

    For each trading day:
    - Calls ``dataset.load_day(trade_date)`` for each dataset declared on the strategy.
    - If any dataset returns None, skips the day.
    - If ``bar_size != '1d'``, splits RTH into fixed-width time buckets and
      calls ``strategy.step()`` once per bucket, passing only data with
      ``sampled_at < bucket_end`` (no lookahead).
    - If ``bar_size == '1d'``, calls ``strategy.step()`` once with the full day's data.

    At the end of the run, calls ``BacktestResult.build()`` to write outputs.

    Args:
        strategy: A fully constructed ``Strategy`` subclass instance with
            ``self.datasets`` populated.
        start_date: First date to include (inclusive).
        end_date: Last date to exclude (exclusive).
        out_dir: Directory where charts, CSVs, and the log file are saved.
        bar_size: Time bucket granularity -- ``'1min'``, ``'5min'``, ``'30min'``,
            or ``'1d'`` for one step per day.

    Raises:
        ValueError: If ``bar_size`` is not a supported value.
    """

    def __init__(
        self,
        strategy: Strategy,
        start_date: date,
        end_date: date,
        out_dir: str | Path = "./out/backtests",
        bar_size: str = "1d",
    ) -> None:
        if bar_size not in _BAR_SIZES:
            raise ValueError(
                f"bar_size must be one of {list(_BAR_SIZES)}, got '{bar_size}'"
            )
        self.strategy = strategy
        self.start_date = start_date
        self.end_date = end_date
        self.out_dir = Path(out_dir)
        self.bar_size = bar_size

        strategy.portfolio = Portfolio(strategy.start_portfolio_amt)

    def run(self) -> None:
        """Execute the backtest."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = self.out_dir / f"{self.strategy.name}_{ts}"
        run_dir.mkdir(parents=True, exist_ok=True)

        log = configure_logger(run_dir, self.strategy.name)
        self.strategy.log = log

        log.info("Running backtest: %s", self.strategy.name)
        log.info("Period: %s to %s", self.start_date, self.end_date)
        log.info("Bar size: %s", self.bar_size)

        datasets = self.strategy.datasets

        for name, dataset in datasets.items():
            log.info("Opening dataset '%s'...", name)
            dataset.open(self.start_date, self.end_date)

        trading_days = self._build_trading_days()
        log.info("Trading days: %d", len(trading_days))

        try:
            for trade_date in trading_days:
                day_slice: dict[str, pd.DataFrame] = {}
                skip = False
                for name, dataset in datasets.items():
                    df = dataset.load_day(trade_date)
                    if df is None:
                        log.debug("%s SKIP: no data for '%s'", trade_date, name)
                        skip = True
                        break
                    day_slice[name] = df

                if skip:
                    continue

                if self.bar_size == "1d":
                    day_start = datetime(
                        trade_date.year, trade_date.month, trade_date.day,
                        _RTH_START.hour, _RTH_START.minute, tzinfo=TZ
                    )
                    self.strategy.step(day_slice, timestamp=day_start)
                else:
                    self._run_intraday_buckets(trade_date, day_slice, log)
        finally:
            for name, dataset in datasets.items():
                try:
                    dataset.close()
                except Exception as exc:
                    log.warning("Error closing dataset '%s': %s", name, exc)

        BacktestResult(self.strategy, run_dir, log).build()

    def _build_trading_days(self) -> list[date]:
        """Build a sorted list of calendar days in [start_date, end_date)."""
        days = []
        d = self.start_date
        while d < self.end_date:
            days.append(d)
            d += timedelta(days=1)
        return days

    def _run_intraday_buckets(
        self,
        trade_date: date,
        full_day_slice: dict[str, pd.DataFrame],
        log,
    ) -> None:
        """Split RTH into fixed buckets and call strategy.step() for each.

        ``full_day_slice`` contains the full day's data for each dataset.
        Each bucket receives a slice filtered to ``sampled_at < bucket_end``
        (no lookahead).
        """
        delta = _BAR_SIZES[self.bar_size]
        assert delta is not None

        rth_start = datetime(
            trade_date.year, trade_date.month, trade_date.day,
            _RTH_START.hour, _RTH_START.minute, tzinfo=TZ
        )
        rth_end = datetime(
            trade_date.year, trade_date.month, trade_date.day,
            _RTH_END.hour, _RTH_END.minute, tzinfo=TZ
        )

        bucket_start = rth_start
        while bucket_start < rth_end:
            bucket_end = bucket_start + delta

            bucket_slice: dict[str, pd.DataFrame] = {}
            missing = []
            for name, df in full_day_slice.items():
                if "sampled_at" in df.columns:
                    sliced = df[df["sampled_at"] < bucket_end]
                elif hasattr(df.index, "tzinfo") and df.index.tzinfo is not None:
                    sliced = df[df.index < bucket_end]
                else:
                    sliced = df

                if sliced.empty:
                    missing.append(name)
                else:
                    bucket_slice[name] = sliced

            if missing:
                log.debug(
                    "%s %s SKIP: no data for %s",
                    trade_date, bucket_start.strftime("%H:%M"), missing,
                )
                bucket_start = bucket_end
                continue

            self.strategy.step(bucket_slice, timestamp=bucket_start)

            bucket_start = bucket_end
