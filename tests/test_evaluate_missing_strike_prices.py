"""Test that held-out option prices cannot leak into the fitted model."""
import importlib.util
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

path = Path(__file__).resolve().parents[1] / "scripts/evaluate_missing_strike_prices.py"
spec = importlib.util.spec_from_file_location("evaluate_missing_strike_prices", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_holdout_excludes_call_and_put_before_forward_and_fit():
    spot, rate, dividend = 100.0, .04, .015
    decision = datetime(2024, 6, 3, 15, 1, tzinfo=timezone.utc)
    expiry = date(2024, 7, 3)
    years = (datetime(2024, 7, 3, 20, tzinfo=timezone.utc) - decision).total_seconds() / (365 * 86400)
    rows = []
    for strike in (90., 95., 100., 105., 110.):
        for side in ("CALL", "PUT"):
            price = m.base.price_greeks(spot, strike, years, rate, dividend, .25, side)[0]
            rows.append(dict(sampled_at=decision, expiration_date=expiry, contract_type=side,
                             strike=strike, open=price, high=price, low=price, close=price,
                             total_volume=1, transactions=1))
    data = pd.DataFrame(rows)
    args = (100., [90., 95., 100., 105., 110.], spot, decision, expiry, rate, 10., 5., 3., .05)
    first, fwd1, removed = m.fit_without_strike(data, *args)
    altered = data.copy()
    altered.loc[altered.strike == 100, "close"] *= 3
    second, fwd2, removed2 = m.fit_without_strike(altered, *args)
    assert removed == removed2 == 2
    assert fwd1["implied_forward"] == pytest.approx(fwd2["implied_forward"])
    assert first.loc[("CALL", 100.), "model_price"] == pytest.approx(
        second.loc[("CALL", 100.), "model_price"])
    assert first.loc[("PUT", 100.), "model_price"] == pytest.approx(
        second.loc[("PUT", 100.), "model_price"])


def test_sample_dates_spans_eligible_dates():
    rows = [dict(date=f"2024-01-{day:02d}", target_dte=dte, target_delta=delta)
            for day in range(1, 11) for dte in (0, 7) for delta in (.08, .10)]
    chosen = m.sample_dates(pd.DataFrame(rows), 3)
    assert chosen == ["2024-01-01", "2024-01-05", "2024-01-10"]
