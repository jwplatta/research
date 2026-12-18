"""Abstract base class for backtest strategies."""

import logging
from abc import ABC, abstractmethod
from datetime import datetime

import pandas as pd

from backtest.portfolio import Portfolio
from backtest.execution import ExecutionSimulator
from src.data.Dataset import Dataset


class Strategy(ABC):
    """Base class for all backtest strategies.

    Subclasses must implement ``_step()``. Do NOT override ``step()`` -- the
    base class uses it as a template method to guarantee ``portfolio.record_equity()``
    is called on every bar, even if ``_step()`` does nothing.

    ``self.portfolio`` and ``self.log`` are both injected by ``BacktestEngine``
    after the strategy object is fully constructed.

    Declare data dependencies as Dataset instances::

        self.datasets = {
            'spxw_options': SpxwOptionsIntraday(columns=[...]),
            'spx_1min':     Spx1MinCandles(),
        }

    The engine calls ``dataset.open(start, end)`` before the run,
    ``dataset.load_day(trade_date)`` per day, and ``dataset.close()`` after.
    """

    def __init__(self) -> None:
        self.name: str = "unnamed_strategy"
        self.start_portfolio_amt: float = 10_000.0
        self.execution: ExecutionSimulator | None = None # injected by BacktestEngine
        self.portfolio: Portfolio | None = None  # injected by BacktestEngine
        self.log: logging.Logger = logging.getLogger("backtest")  # injected by BacktestEngine
        self.datasets: dict[str, Dataset] = {}
        self.price_provider = None  # injected by BacktestEngine

    def step(self, data_slice: dict[str, pd.DataFrame], timestamp: datetime) -> None:
        """Called by the engine on every bar. Calls ``_step()`` then ``portfolio.record_equity()``.

        Do not override this method. Implement ``_step()`` instead.
        """
        assert self.portfolio is not None, "portfolio not injected -- engine did not call run()"
        self.portfolio.mark_positions(self.price_provider, data_slice, timestamp)
        self._step(data_slice, timestamp)
        self.portfolio.mark_positions(self.price_provider, data_slice, timestamp)
        self.portfolio.record_equity(timestamp)


    def is_done_for_day(self, timestamp: datetime) -> bool:
        return False

    def hold_until_close(self, timestamp: datetime) -> bool:
        return False

    def needs_option_chain(self, timestamp: datetime) -> bool:
        return True

    @abstractmethod
    def _step(self, data_slice: dict[str, pd.DataFrame], timestamp: datetime) -> None:
        """Implement your strategy logic here.

        Args:
            data_slice: Dict mapping each dataset name to a DataFrame
                containing rows timestamped at or before the step time.
                All DataFrames are sorted ascending by their timestamp column.
            timestamp: End of the current time bucket in the engine's timezone.
        """
        ...
