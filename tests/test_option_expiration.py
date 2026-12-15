"""Cash-settled option expiration is independent of strategy logic."""
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from backtest import Instrument, Leg, Portfolio
from backtest.expiration import settle_expired_options

ET = ZoneInfo("America/New_York")
OPEN = datetime(2026, 6, 1, 10, tzinfo=ET)
CLOSE = datetime(2026, 6, 1, 16, tzinfo=ET)


def contract(strike, kind, settlement="cash"):
    return Instrument("SPXW", "option", date(2026, 6, 1), strike, kind, 100, settlement)


@pytest.mark.parametrize("kind,quantity,spot,expected", [
    ("CALL", 1, 110, 1000), ("CALL", -1, 110, -1000),
    ("PUT", 1, 90, 1000), ("PUT", -1, 90, -1000),
    ("CALL", 1, 90, 0), ("PUT", -1, 110, 0),
])
def test_settles_long_and_short_intrinsic_value(kind, quantity, spot, expected):
    inst = contract(100, kind)
    p = Portfolio()
    position_id = p.open_position([Leg(inst, quantity)], {inst: 0}, 0, 1000, OPEN)
    settle_expired_options(p, {}, CLOSE, lambda *args: spot)
    assert p.free_cash == 10_000 + expected
    assert not p.open_positions
    assert p.trade_history[0]["key"] == position_id
    assert p.trade_history[0]["close_reason"] == "expiration"
    assert p.trade_history[0]["exit_pnl"] == expected


def test_no_settlement_before_close():
    inst = contract(100, "CALL")
    p = Portfolio()
    p.open_position([Leg(inst, 1)], {inst: 1}, 0, 100, OPEN)
    settle_expired_options(p, {}, CLOSE.replace(hour=15, minute=55), None)
    assert len(p.open_positions) == 1


def test_central_timestamp_settles_at_same_market_close():
    inst = contract(100, "CALL")
    p = Portfolio()
    p.open_position([Leg(inst, 1)], {inst: 1}, 0, 100, OPEN)
    central = ZoneInfo("America/Chicago")
    settle_expired_options(p, {}, CLOSE.astimezone(central), lambda *_: 110)
    assert not p.open_positions
    assert p.trade_history[0]["closed_at"].hour == 15


def test_missing_price_is_atomic_across_positions():
    first = contract(100, "CALL")
    second = contract(110, "PUT")
    p = Portfolio()
    p.open_position([Leg(first, 1)], {first: 1}, 0, 100, OPEN)
    p.open_position([Leg(second, 1)], {second: 1}, 0, 100, OPEN)
    with pytest.raises(ValueError, match="settlement value"):
        settle_expired_options(p, {}, CLOSE, lambda inst, *_: 100 if inst == first else None)
    assert len(p.open_positions) == 2
    assert p.free_cash == 9800


def test_unsupported_settlement_and_missed_expiration_fail():
    inst = contract(100, "CALL", "physical")
    p = Portfolio()
    p.open_position([Leg(inst, 1)], {inst: 1}, 0, 100, OPEN)
    with pytest.raises(ValueError, match="settlement type"):
        settle_expired_options(p, {}, CLOSE, lambda *_: 100)
    with pytest.raises(RuntimeError, match="Missed expiration"):
        settle_expired_options(p, {}, CLOSE.replace(day=2), lambda *_: 100)
    assert len(p.open_positions) == 1


def test_mixed_equity_and_options_is_rejected_at_expiration():
    inst, equity = contract(100, "CALL"), Instrument("SPY")
    p = Portfolio()
    p.open_position([Leg(inst, -1), Leg(equity, 100)], {inst: 1, equity: 100}, 0, 100, OPEN)
    with pytest.raises(ValueError, match="mixing equities and options"):
        settle_expired_options(p, {}, CLOSE, lambda *_: 100)
    assert len(p.open_positions) == 1
