"""BacktestEngine -- iterates time buckets and calls strategy.step()."""

from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
from tqdm.auto import tqdm

import pandas as pd
import logging

from backtest.expiration import settle_expired_options
from backtest.logger import configure as configure_logger
from backtest.option_chain import ChainConfig, OptionChainGenerator
from backtest.portfolio import Portfolio
from backtest.result import BacktestResult
from backtest.strategy import Strategy
from backtest.option_chain.generator import NoOptionBarsError, NoUsableForwardError
from backtest.execution import ExecutionSimulator
from backtest.market_calendar import session_close, is_session
from backtest.option_chain.constraints import CurveProjectionError

MARKET_TZ = ZoneInfo("America/New_York")
DEFAULT_TIMEZONE = "America/Chicago"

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
      timestamps at or before the bucket end, which is the step timestamp.
    - If ``bar_size == '1d'``, calls ``strategy.step()`` at 16:00 with data
      available at or before that time.

    At the end of the run, calls ``BacktestResult.build()`` to write outputs.

    Args:
        strategy: A fully constructed ``Strategy`` subclass instance with
            ``self.datasets`` populated.
        start_date: First date to include (inclusive).
        end_date: Last date to exclude (exclusive).
        out_dir: Directory where charts, CSVs, and the log file are saved.
        bar_size: Time bucket granularity -- ``'1min'``, ``'5min'``, ``'30min'``,
            or ``'1d'`` for one step per day.
        timezone: IANA timezone for strategy and provider timestamps. The US
            regular trading session remains 09:30-16:00 New York time.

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
        price_provider=None,
        settlement_provider=None,
        timezone: str = DEFAULT_TIMEZONE,
        option_chain: ChainConfig | None = None,
        chain_generator=None,
        console_level: int = logging.INFO,
        show_progress: bool = True,
    ) -> None:
        if bar_size not in _BAR_SIZES:
            raise ValueError(
                f"bar_size must be one of {list(_BAR_SIZES)}, got '{bar_size}'"
            )
        self.strategy = strategy
        self.start_date = start_date
        self.end_date = end_date
        self.out_dir = Path(out_dir)
        self.console_level = console_level
        self.show_progress = show_progress
        self.bar_size = bar_size
        self.timezone = ZoneInfo(timezone)
        self.settlement_provider = settlement_provider
        if option_chain is not None and chain_generator is not None:
            raise ValueError("Specify option_chain or chain_generator, not both")
        self.chain_generator = chain_generator or (
            OptionChainGenerator(option_chain) if option_chain else None
        )
        if option_chain is not None:
            for name in (option_chain.option_dataset, option_chain.underlying_dataset):
                if name not in strategy.datasets:
                    raise ValueError(f"Option chain requires dataset {name!r}")
            dataset = strategy.datasets[option_chain.option_dataset]
            provider = getattr(dataset, "provider", option_chain.provider)
            if provider != option_chain.provider:
                raise ValueError(
                    f"Option dataset provider {provider!r} does not match "
                    f"configured provider {option_chain.provider!r}"
                )

        strategy.portfolio = Portfolio(strategy.start_portfolio_amt)
        strategy.execution = ExecutionSimulator(strategy.portfolio)
        strategy.price_provider = price_provider

    def run(self) -> Path:
        """Execute the backtest."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = self.out_dir / f"{self.strategy.name}_{ts}"
        run_dir.mkdir(parents=True, exist_ok=True)

        log = configure_logger(
            run_dir, self.strategy.name, console_level=self.console_level
        )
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

        skipped_data_days = []

        try:
            for trade_date in trading_days:
                day_slice: dict[str, pd.DataFrame] = {}
                skip = False
                for name, dataset in datasets.items():
                    df = dataset.load_day(trade_date)
                    if df is None:
                        log.warning("%s SKIP: no data for dataset '%s'", trade_date, name)
                        skipped_data_days.append((trade_date, name))
                        skip = True
                        break
                    day_slice[name] = df

                if skip:
                    continue

                if self.bar_size == "1d":
                    day_end = datetime(
                        trade_date.year, trade_date.month, trade_date.day,
                        _RTH_END.hour, _RTH_END.minute, tzinfo=MARKET_TZ
                    ).astimezone(self.timezone)
                    filtered = {name: self._as_of(df, day_end, name)
                                for name, df in day_slice.items()}
                    if all(not df.empty for df in filtered.values()):
                        self._step(filtered, day_end)
                else:
                    self._run_intraday_buckets(trade_date, day_slice, log)
        finally:
            for name, dataset in datasets.items():
                try:
                    dataset.close()
                except Exception as exc:
                    log.warning("Error closing dataset '%s': %s", name, exc)

        if skipped_data_days:
            log.warning(
                "Skipped %d session(s) because data was unavailable: %s",
                len(skipped_data_days),
                ", ".join(f"{day} ({name})" for day, name in skipped_data_days),
            )
        unsettled = [p.id for p in self.strategy.portfolio.open_positions
                     if any(leg.instrument.kind == "option" and
                            leg.instrument.expiration < self.end_date for leg in p.legs)]
        if unsettled:
            raise RuntimeError(f"Expired positions were not settled: {unsettled}")
        BacktestResult(self.strategy, run_dir, log, skipped_data_days).build()

        return run_dir

    def _step(self, data_slice: dict[str, pd.DataFrame], timestamp: datetime) -> None:
        settle_expired_options(self.strategy.portfolio, data_slice, timestamp,
                               self.settlement_provider)
        if self.chain_generator is not None and self.strategy.needs_option_chain(timestamp):
            try:
                data_slice = self.chain_generator.transform(
                    data_slice, timestamp, self.strategy.portfolio
                )
            except (NoOptionBarsError, NoUsableForwardError, CurveProjectionError) as exc:
                self.strategy.log.warning("Skipping %s: %s", timestamp, exc)
                return

        self.strategy.step(data_slice, timestamp)

    def _build_trading_days(self) -> list[date]:
        """Build a sorted list of calendar days in [start_date, end_date)."""
        days = []
        d = self.start_date

        while d < self.end_date:
            if is_session(d):
                days.append(d)
            d += timedelta(days=1)

        return days

    @staticmethod
    def _as_of(df: pd.DataFrame, timestamp: datetime, name: str) -> pd.DataFrame:
        if "sampled_at" in df.columns:
            return df[df["sampled_at"] <= timestamp]
        if isinstance(df.index, pd.DatetimeIndex) and df.index.tz is not None:
            return df[df.index <= timestamp]
        raise ValueError(
            f"Dataset '{name}' needs a sampled_at column or timezone-aware "
            "datetime index for point-in-time filtering"
        )

    def _run_intraday_buckets(
        self,
        trade_date: date,
        full_day_slice: dict[str, pd.DataFrame],
        log,
    ) -> None:
        """Split RTH into fixed buckets and call strategy.step() for each.

        ``full_day_slice`` contains the full day's data for each dataset.
        Each bucket receives rows timestamped at or before the bucket end.
        """
        delta = _BAR_SIZES[self.bar_size]
        assert delta is not None

        rth_start = datetime(
            trade_date.year, trade_date.month, trade_date.day,
            _RTH_START.hour, _RTH_START.minute, tzinfo=MARKET_TZ
        )
        rth_end = session_close(trade_date).to_pydatetime()

        bucket_start = rth_start
        progress = tqdm(
            total=int((rth_end - rth_start) / delta),
            desc=f"{trade_date} intraday",
            unit="step",
            leave=False,
            disable=not self.show_progress
        )
        while bucket_start < rth_end:
            progress.update(1)
            bucket_end = bucket_start + delta

            bucket_slice: dict[str, pd.DataFrame] = {}
            missing = []
            for name, df in full_day_slice.items():
                sliced = self._as_of(df, bucket_end, name)

                if sliced.empty:
                    missing.append(name)
                else:
                    bucket_slice[name] = sliced

            if missing:
                log.debug(
                    "%s %s SKIP: no data for %s",
                    trade_date, bucket_end.strftime("%H:%M"), missing,
                )
                bucket_start = bucket_end
                continue

            self._step(bucket_slice, bucket_end.astimezone(self.timezone))

            if (not self.strategy.portfolio.open_positions and self.strategy.is_done_for_day(bucket_end.astimezone(self.timezone))):
                if bucket_end < rth_end:
                    self.strategy.portfolio.record_equity(rth_end.astimezone(self.timezone))
                break

            if bucket_end < rth_end and self.strategy.hold_until_close(bucket_end.astimezone(self.timezone)):
                bucket_start = rth_end - delta
            else:
                bucket_start = bucket_end

        progress.close()