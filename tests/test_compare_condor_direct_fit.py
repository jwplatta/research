"""Tests for direct observed-price fitting and matched comparisons."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

path = Path(__file__).resolve().parents[1] / "scripts" / "compare_condor_direct_fit.py"
spec = importlib.util.spec_from_file_location("compare_condor_direct_fit", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_direct_fit_reduces_observed_price_error_and_preserves_constraints():
    spot, years, rate, dividend = 100.0, 0.25, 0.04, 0.01
    baseline, observed = [], []
    for side in ("CALL", "PUT"):
        for strike in (80., 90., 100., 110., 120.):
            p0, delta, gamma, vega, theta, rho = m.base.price_greeks(
                spot, strike, years, rate, dividend, 0.2, side)
            p1, delta1, *_ = m.base.price_greeks(spot, strike, years, rate, dividend, 0.3, side)
            baseline.append(dict(contract_type=side, strike=strike, model_price=p0,
                                 iv=0.2, delta=delta, gamma=gamma, vega=vega,
                                 theta=theta, rho=rho, open=p0, high=p0, low=p0, close=p0))
            observed.append(dict(contract_type=side, strike=strike, close=p1, observed_delta=delta1))
    baseline, observed = pd.DataFrame(baseline), pd.DataFrame(observed)
    direct, checks = m.direct_price_fit(baseline, observed, spot, years, rate, dividend,
                                        focus_weight=0, regularization=0.05)
    assert all(checks.values())
    initial = baseline.merge(observed, on=["contract_type", "strike"])
    final = direct.merge(observed, on=["contract_type", "strike"])
    assert np.square(final.model_price - final.close_y).sum() < np.square(initial.model_price - initial.close_y).sum()
    calls = direct[direct.contract_type == "CALL"].sort_values("strike")
    puts = direct[direct.contract_type == "PUT"].sort_values("strike")
    assert all(m.base.assert_no_arbitrage(calls.strike, calls.model_price, puts.model_price,
                                          spot, years, rate, dividend).values())


def test_price_fit_rejects_invalid_regularization():
    with pytest.raises(ValueError, match="regularization"):
        m.direct_price_fit(pd.DataFrame(), pd.DataFrame(), 100, 1, .04, .01, regularization=0)


def test_summary_uses_paired_absolute_condor_errors():
    frame = pd.DataFrame({
        "target_dte": [0, 0], "target_delta": [.08, .08],
        "observed_minus_baseline": [1., -2.], "observed_minus_direct": [.5, -3.],
        "short_put_observed_delta": [-.08, -.10], "short_call_observed_delta": [.07, .09],
        "actual_dte": [0, 0],
    })
    row = m.summarize_results(frame).iloc[0]
    assert row["count"] == 2
    assert row.baseline_median_abs_error == pytest.approx(1.5)
    assert row.direct_median_abs_error == pytest.approx(1.75)
    assert row.fraction_direct_closer == pytest.approx(.5)


def test_direct_fit_can_preserve_prices_when_tail_iv_is_undefined(monkeypatch):
    spot, years, rate, dividend = 100.0, 0.25, 0.04, 0.01
    rows, valid = [], []
    for side in ("CALL", "PUT"):
        for strike in (80., 90., 100., 110., 120.):
            price, delta, gamma, vega, theta, rho = m.base.price_greeks(
                spot, strike, years, rate, dividend, .2, side)
            rows.append(dict(contract_type=side, strike=strike, model_price=price,
                             iv=.2, delta=delta, gamma=gamma, vega=vega,
                             theta=theta, rho=rho, open=price, high=price, low=price, close=price))
            valid.append(dict(contract_type=side, strike=strike, close=price, observed_delta=delta))
    original = m.base.implied_vol
    def fake_iv(price, spot, strike, years, rate, dividend, side):
        if strike == 80:
            return float("nan")
        return original(price, spot, strike, years, rate, dividend, side)
    monkeypatch.setattr(m.base, "implied_vol", fake_iv)
    with pytest.raises(ValueError, match="Model IV undefined"):
        m.direct_price_fit(pd.DataFrame(rows), pd.DataFrame(valid), spot, years, rate, dividend)
    fitted, checks = m.direct_price_fit(pd.DataFrame(rows), pd.DataFrame(valid), spot, years,
                                        rate, dividend, allow_missing_model_iv=True)
    assert all(checks.values())
    assert fitted.loc[fitted.strike == 80, "iv"].isna().all()
    assert fitted.loc[fitted.strike == 80, "model_price"].notna().all()


def test_local_weight_applies_to_nearby_observations(monkeypatch):
    spot, years, rate, dividend = 100.0, .25, .04, .01
    rows, observations = [], []
    for side in ('CALL', 'PUT'):
        for strike in (80., 90., 100., 110., 120.):
            price, delta, gamma, vega, theta, rho = m.base.price_greeks(
                spot, strike, years, rate, dividend, .2, side)
            rows.append(dict(contract_type=side, strike=strike, model_price=price,
                             iv=.2, delta=delta, gamma=gamma, vega=vega,
                             theta=theta, rho=rho, open=price, high=price, low=price, close=price))
            observations.append(dict(contract_type=side, strike=strike, close=price, observed_delta=delta))
    original = m.base.project_call_curve
    weights_seen = []
    def capture(*args, **kwargs):
        weights_seen.append(kwargs['weights'].copy())
        return original(*args, **kwargs)
    monkeypatch.setattr(m.base, 'project_call_curve', capture)
    m.direct_price_fit(pd.DataFrame(rows), pd.DataFrame(observations), spot, years, rate, dividend,
                       local_centers=(100.,), local_weight=4., local_scale=10.)
    m.direct_price_fit(pd.DataFrame(rows), pd.DataFrame(observations), spot, years, rate, dividend)
    increment = weights_seen[0] - weights_seen[1]
    assert increment[2] == pytest.approx(8.)
    assert increment[2] > increment[1] > increment[0] > 0
    with pytest.raises(ValueError, match='local_weight'):
        m.direct_price_fit(pd.DataFrame(), pd.DataFrame(), spot, years, rate, dividend, local_weight=-1)
