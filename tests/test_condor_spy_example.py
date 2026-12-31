"""Check the example's trade selection, hedge, and position lifecycle."""

import importlib.util
import logging
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("condor_example", ROOT / "backtests/spxw_condor_spy_hedge/example.py")
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


@pytest.mark.parametrize("settlement, expected_equity", [(1200, 100395), (1310, 99395), (1340, 98395)])
def test_condor_and_single_spy_hedge_open_and_close(settlement, expected_equity):
    tz = ZoneInfo("America/New_York")
    entry = datetime(2026, 6, 1, 10, 0, tzinfo=tz)
    exit_at = datetime(2026, 6, 1, 16, 0, tzinfo=tz)
    legs = [(1100, "PUT", -0.10, 1), (1120, "PUT", -0.25, 3),
            (1300, "CALL", 0.25, 3), (1320, "CALL", 0.05, 1)]
    def data(timestamp):
        return {
            "options": pd.DataFrame([{"sampled_at": timestamp, "expiration_date": timestamp.date(),
                                      "contract_type": side, "strike": strike,
                                      "delta": delta, "mark": mark, "underlying_price": 1200}
                                     for strike, side, delta, mark in legs]),
            "spy": pd.DataFrame({"close": [120]}, index=pd.DatetimeIndex([timestamp])),
            "spx": pd.DataFrame({"close": [1200]}, index=pd.DatetimeIndex([timestamp])),
        }
    strategy = example.CondorWithSpyHedge()
    engine = example.BacktestEngine(strategy, entry.date(), exit_at.date(), bar_size="5min",
                                    price_provider=example.mark_price,
                                    settlement_provider=example.settlement_price)
    strategy.log = logging.getLogger(__name__)
    engine._step(data(entry), entry)
    assert len(strategy.portfolio.open_positions) == 2
    hedge = strategy.portfolio.get_position(strategy.hedge_id)
    # Sum of signed deltas is -0.05; index-to-ETF ratio is 10.
    assert hedge.legs[0].quantity == 50
    assert strategy.portfolio.current_equity == pytest.approx(99_995)
    closing_data = data(exit_at)
    closing_data["spx"]["close"] = settlement
    engine._step(closing_data, exit_at)
    assert strategy.portfolio.open_positions == ()
    assert strategy.portfolio.current_equity == pytest.approx(expected_equity)
    assert len(strategy.portfolio.trade_history) == 2
    assert engine.strategy is strategy


def test_missing_spy_price_returns_none():
    assert example.mark_price(example.SPY, {"spy": pd.DataFrame({"close": []},
                              index=pd.DatetimeIndex([], tz="America/New_York"))},
                              datetime(2026, 6, 1, 15, 55, tzinfo=ZoneInfo("America/New_York"))) is None
