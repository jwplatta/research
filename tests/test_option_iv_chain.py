"""Checks for IV inversion, Greek units and arbitrage-free model output."""
import importlib.util
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

path = Path(__file__).resolve().parents[1] / "scripts" / "option_iv_chain.py"
spec = importlib.util.spec_from_file_location("option_iv_chain", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_iv_round_trip_and_delta():
    spot, strike, years, rate, dividend, vol = 100, 105, 0.25, 0.04, 0.01, 0.3
    price, delta, *_ = m.price_greeks(spot, strike, years, rate, dividend, vol, "CALL")
    assert m.implied_vol(price, spot, strike, years, rate, dividend, "CALL") == pytest.approx(vol)
    h = 0.001
    up = m.price_greeks(spot + h, strike, years, rate, dividend, vol, "CALL")[0]
    down = m.price_greeks(spot - h, strike, years, rate, dividend, vol, "CALL")[0]
    assert delta == pytest.approx((up - down) / (2 * h), rel=1e-6)


def test_projection_corrects_nonmonotonic_and_nonconvex_call_prices():
    strikes = np.array([80, 90, 100, 110, 120], dtype=float)
    spot, years, rate, dividend = 100, 0.5, 0.04, 0.01
    target = np.array([22, 15, 16, 3, 1], dtype=float)
    calls = m.project_call_curve(strikes, target, spot, years, rate, dividend)
    puts = calls - spot * np.exp(-dividend * years) + strikes * np.exp(-rate * years)
    assert all(m.assert_no_arbitrage(strikes, calls, puts, spot, years, rate, dividend).values())
    with pytest.raises(ValueError, match="no-arbitrage"):
        m.assert_no_arbitrage(strikes, target, puts, spot, years, rate, dividend)


def test_chain_preserves_observations_and_labels_synthetic_bars():
    spot, rate, dividend = 100., 0.04, 0.01
    when = datetime(2025, 9, 2, 15, 1, tzinfo=timezone.utc)
    expiry = date(2025, 9, 2)
    years = (datetime(2025, 9, 2, 20, tzinfo=timezone.utc) - when).total_seconds() / (365 * 86400)
    rows = []
    for strike in (95., 97., 99., 101., 103., 105.):
        for side in ("CALL", "PUT"):
            price = m.price_greeks(spot, strike, years, rate, dividend, 0.3, side)[0]
            rows.append(dict(sampled_at=when, expiration_date=expiry, contract_type=side,
                             strike=strike, open=price, high=price, low=price,
                             close=price, total_volume=3, transactions=1))
    observations = pd.DataFrame(rows)
    invalid = (observations.strike == 99) & (observations.contract_type == "CALL")
    observations.loc[invalid, "close"] = 0.01
    chain, _, checks = m.build_chain(observations, spot, when, expiry, rate, dividend, 5, 1)
    assert all(checks.values())
    synthetic = chain[chain.source == "interpolated"]
    assert not synthetic.empty
    assert synthetic.volume.isna().all()
    assert (synthetic["close"] == synthetic.model_price).all()
    assert synthetic.loc[synthetic.observation_status == "absent", "observed_close"].isna().all()
    observed = chain[chain.source == "observed"]
    assert observed.observed_close.notna().all()
    assert observed.observed_delta.notna().all()
    rejected = chain[(chain.strike == 99) & (chain.contract_type == "CALL")].iloc[0]
    assert rejected.observation_status == "rejected"
    assert rejected.source == "interpolated"
    assert np.isnan(rejected.volume)
    assert rejected.observed_close == 0.01
    assert np.isfinite(rejected.iv)


def test_extrapolation_covers_held_strikes_and_remains_arbitrage_free():
    spot, rate, dividend = 100.0, 0.04, 0.01
    when = datetime(2025, 9, 2, 15, 1, tzinfo=timezone.utc)
    expiry = date(2025, 10, 2)
    years = (datetime(2025, 10, 2, 20, tzinfo=timezone.utc) - when).total_seconds() / (365 * 86400)
    rows = []
    for strike in (95., 97., 99., 101., 103., 105.):
        for side in ("CALL", "PUT"):
            price = m.price_greeks(spot, strike, years, rate, dividend, 0.3, side)[0]
            rows.append(dict(sampled_at=when, expiration_date=expiry, contract_type=side,
                             strike=strike, open=price, high=price, low=price,
                             close=price, total_volume=3, transactions=1))
    chain, _, checks = m.build_chain(pd.DataFrame(rows), spot, when, expiry, rate,
                                      dividend, 6, 1, held_strikes=[90, 110])
    assert all(checks.values())
    for strike in (90, 110):
        rows = chain[chain.strike == strike]
        assert len(rows) == 2
        assert (rows.source == "extrapolated").all()
        assert (rows.model_region == "extrapolated").all()
        assert rows.iv.notna().all()
        assert rows.volume.isna().all()
