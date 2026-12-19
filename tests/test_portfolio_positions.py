"""Instrument-level positions, cash flows, and per-step valuation."""

import logging
import sys
from pathlib import Path
import math
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from backtest import BacktestEngine, Instrument, Leg, Portfolio, Strategy
from backtest.result import BacktestResult

TZ = ZoneInfo("America/New_York")
T0 = datetime(2026, 1, 15, 9, 35, tzinfo=TZ)
T1 = datetime(2026, 1, 15, 9, 40, tzinfo=TZ)
T2 = datetime(2026, 1, 15, 9, 45, tzinfo=TZ)


def test_equity_long_short_and_close():
    stock = Instrument("SPY")
    put = Instrument("SPY", "option", date(2026, 1, 16), 100, "PUT", 100)
    portfolio = Portfolio(10_000)
    position_id = portfolio.open_position([Leg(stock, 10), Leg(put, -1)],
                                           {stock: 100, put: 2}, 5, 1000, T0)
    assert portfolio.free_cash == 9195
    assert portfolio.get_position(position_id).legs == (Leg(stock, 10), Leg(put, -1))
    assert math.isnan(portfolio.current_equity)
    portfolio.mark_positions(lambda inst, data, ts: {stock: 105, put: 3}[inst], {}, T1)
    assert portfolio.current_equity == 9945
    portfolio.close_position(position_id, {stock: 104, put: 1}, 5, T1)
    assert portfolio.free_cash == 10130
    assert portfolio.current_equity == 10130
    assert portfolio.trade_history[0]["exit_pnl"] == 130
    assert portfolio.open_positions == ()


def test_condor_signed_legs_and_mark():
    legs = [Leg(Instrument("SPXW", "option", date(2026, 1, 15), strike, side, 100), qty)
            for strike, side, qty in [(90, "PUT", 1), (95, "PUT", -1),
                                       (105, "CALL", -1), (110, "CALL", 1)]]
    entry = dict(zip((leg.instrument for leg in legs), [1, 3, 3, 1]))
    marks = dict(zip((leg.instrument for leg in legs), [1, 4, 5, 1]))
    portfolio = Portfolio(10_000)
    position_id = portfolio.open_position(legs, entry, 4, 500, T0)
    assert portfolio.free_cash == 10396
    portfolio.mark_positions(lambda instrument, data, ts: marks[instrument], {}, T1)
    assert portfolio.current_equity == 9696
    portfolio.close_position(position_id, {leg.instrument: 0 for leg in legs}, 0, T1)
    assert portfolio.current_equity == 10396
    assert portfolio.trade_history[0]["exit_pnl"] == 396


def test_missing_marks_not_carried_and_results_not_fabricated(tmp_path):
    instrument = Instrument("SPY")
    portfolio = Portfolio()
    portfolio.open_position([Leg(instrument, 1)], {instrument: 100}, 0, 100, T0)
    portfolio.mark_positions(lambda *args: 101, {}, T0)
    portfolio.record_equity(T0)
    portfolio.mark_positions(lambda *args: None, {}, T1)
    portfolio.record_equity(T1)
    assert math.isnan(portfolio.current_equity)
    strategy = type("S", (), {"portfolio": portfolio, "name": "test", "start_portfolio_amt": 10_000})()
    result = BacktestResult(strategy, tmp_path, logging.getLogger(__name__))
    result.build()
    assert result.summary_as_dict() == {}
    assert (tmp_path / "test_trades.csv").exists()
    history = pd.read_csv(tmp_path / "test_equity.csv")
    assert history["equity"].iloc[0] == 10_001
    assert pd.isna(history["equity"].iloc[1])
    assert not (tmp_path / "test_summary.csv").exists()


def test_invalid_fills_leave_portfolio_unchanged():
    instrument = Instrument("SPY")
    portfolio = Portfolio()
    with pytest.raises(ValueError, match="Missing fill"):
        portfolio.open_position([Leg(instrument, 1)], {}, 0, 100, T0)
    assert portfolio.free_cash == 10_000
    position_id = portfolio.open_position([Leg(instrument, 1)], {instrument: 100}, 0, 100, T0)
    with pytest.raises(ValueError, match="Invalid fill"):
        portfolio.close_position(position_id, {instrument: float("nan")}, 0, T1)
    assert portfolio.get_position(position_id)
    assert portfolio.free_cash == 9900


def test_calendar_spread_rejected_before_cash_changes():
    near = Instrument("SPY", "option", date(2026, 1, 16), 100, "CALL", 100)
    far = Instrument("SPY", "option", date(2026, 1, 23), 100, "CALL", 100)
    portfolio = Portfolio()
    with pytest.raises(ValueError, match="multiple expiration dates are not supported"):
        portfolio.open_position([Leg(near, -1), Leg(far, 1)], {near: 2, far: 3}, 0, 100, T0)
    assert portfolio.free_cash == 10_000
    assert portfolio.open_positions == ()
    assert portfolio.trade_history == []


def test_engine_marks_each_step_with_injected_prices():
    instrument = Instrument("SPY")

    class BuyAndClose(Strategy):
        def __init__(self):
            super().__init__()
            self.position_id = None

        def _step(self, data_slice, timestamp):
            price = float(data_slice["prices"].iloc[-1]["price"])
            if self.position_id is None:
                self.position_id = self.portfolio.open_position(
                    [Leg(instrument, 2)], {instrument: price}, 0, 200, timestamp)
            elif timestamp == T2:
                self.portfolio.close_position(self.position_id, {instrument: price}, 0, timestamp)

    def price_provider(asset, data_slice, timestamp):
        rows = data_slice["prices"]
        rows = rows[rows["sampled_at"] == timestamp]
        return None if rows.empty else float(rows.iloc[-1]["price"])

    strategy = BuyAndClose()
    engine = BacktestEngine(strategy, T0.date(), date(2026, 1, 16), bar_size="5min",
                            price_provider=price_provider)
    prices = pd.DataFrame({"sampled_at": [T0, T1, T2], "price": [100, 110, 105]})
    # Exercise entry, an unrealized mark, and exit.
    strategy.step({"prices": engine._as_of(prices, T0, "prices")}, T0)
    strategy.step({"prices": engine._as_of(prices, T1, "prices")}, T1)
    strategy.step({"prices": engine._as_of(prices, T2, "prices")}, T2)
    assert strategy.portfolio.equity_history == [(T0, 10_000), (T1, 10_020), (T2, 10_010)]


def test_close_one_condor_spread_and_hold_other_to_expiration():
    legs = [
        Leg(Instrument("SPXW", "option", date(2026, 1, 15), strike, side, 100), qty)
        for strike, side, qty in [
            (90, "PUT", 1),
            (95, "PUT", -1),
            (105, "CALL", -1),
            (110, "CALL", 1),
        ]
    ]
    entry_prices = dict(zip((leg.instrument for leg in legs), [1, 3, 3, 1]))
    portfolio = Portfolio(10_000)
    position_id = portfolio.open_position(legs, entry_prices, 4, 500, T0)

    put_legs = legs[:2]
    portfolio.close_position_legs(
        position_id,
        instruments=[leg.instrument for leg in put_legs],
        prices={put_legs[0].instrument: 1, put_legs[1].instrument: 4},
        fees=2,
        timestamp=T1,
        remaining_max_risk=500,
        close_reason="tested_side_exit",
    )

    assert portfolio.free_cash == 10_094
    assert portfolio.get_position(position_id).legs == tuple(legs[2:])

    portfolio.close_position(
        position_id,
        {leg.instrument: 0 for leg in legs[2:]},
        fees=0,
        timestamp=T2,
        close_reason="expiration",
    )

    assert portfolio.free_cash == 10_094
    assert portfolio.open_positions == ()
    assert sum(trade["exit_pnl"] for trade in portfolio.trade_history) == 94
    assert sum(trade["total_fees"] for trade in portfolio.trade_history) == 6


def test_invalid_partial_close_leaves_position_unchanged():
    put = Instrument("SPXW", "option", date(2026, 1, 15), 95, "PUT", 100)
    call = Instrument("SPXW", "option", date(2026, 1, 15), 105, "CALL", 100)
    portfolio = Portfolio(10_000)
    position_id = portfolio.open_position(
        [Leg(put, -1), Leg(call, -1)],
        {put: 2, call: 2},
        fees=4,
        max_risk=500,
        timestamp=T0,
    )

    with pytest.raises(ValueError, match="Invalid fill"):
        portfolio.close_position_legs(
            position_id,
            instruments=[put],
            prices={put: float("nan")},
            fees=2,
            timestamp=T1,
            remaining_max_risk=500,
        )

    assert portfolio.free_cash == 10_396
    assert portfolio.get_position(position_id).legs == (Leg(put, -1), Leg(call, -1))
    assert len(portfolio.trade_history) == 1
    assert portfolio.trade_history[0]["closed_at"] is None