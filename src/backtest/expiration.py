"""Settle expiring cash-settled option positions at the session close."""

import math
from datetime import time
from zoneinfo import ZoneInfo
from backtest.market_calendar import session_close

ET = ZoneInfo("America/New_York")


def settle_expired_options(portfolio, data_slice, timestamp, settlement_provider):
    """Close due option-only positions using injected underlying settlement values.

    The provider is called as ``provider(instrument, data_slice, timestamp)``.
    It must return the underlying's settlement value, or None if unavailable.
    All due positions are validated before any of them are closed.
    """
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Expiration timestamp must be timezone-aware")
    local_time = timestamp.astimezone(ET)
    pending = []
    for position in portfolio.open_positions:
        options = [leg for leg in position.legs if leg.instrument.kind == "option"]
        if not options:
            continue
        expiration = options[0].instrument.expiration
        if expiration > local_time.date():
            continue
        if expiration == local_time.date() and timestamp < session_close(expiration):
            continue
        if expiration < local_time.date():
            raise RuntimeError(f"Missed expiration settlement for position {position.id}")
        if len(options) != len(position.legs):
            raise ValueError("Expiration of positions mixing equities and options is not supported yet")
        prices = {}
        for leg in options:
            inst = leg.instrument
            if inst.settlement != "cash":
                raise ValueError(f"Option settlement type is not supported: {inst.settlement!r}")
            spot = None if settlement_provider is None else settlement_provider(inst, data_slice, timestamp)
            if spot is None or not math.isfinite(spot) or spot <= 0:
                raise ValueError(f"Missing or invalid settlement value for {inst.symbol}")
            prices[inst] = (max(spot - inst.strike, 0.0) if inst.option_type == "CALL"
                            else max(inst.strike - spot, 0.0))
        pending.append((position.id, prices))
    for position_id, prices in pending:
        portfolio.close_position(position_id, prices, fees=0, timestamp=timestamp,
                                 close_reason="expiration")
