"""Tests for observed-knot price interpolation."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evaluate_price_interpolation import fit_price_knots, interpolate_calls
from option_iv_chain import price_greeks


def test_linear_interpolation_and_boundary_secant_extrapolation():
    values = interpolate_calls([90., 100., 110.], [12., 6., 2.], [85., 95., 105., 115.])
    assert np.allclose(values, [15., 9., 4., 0.])
    assert interpolate_calls([100., 110.], [6., 2.], [125.])[0] == 0.
    with pytest.raises(ValueError, match='increasing'):
        interpolate_calls([90., 90.], [12., 6.], [95.])


def test_fits_calls_and_puts_to_same_curve_and_excludes_held_strikes():
    spot, years, rate, q = 100., .25, .04, .01
    raw = []
    for k in (80., 90., 100., 110., 120.):
        for side in ('CALL', 'PUT'):
            price = price_greeks(spot, k, years, rate, q, .25, side)[0]
            raw.append(dict(strike=k, contract_type=side, close=price))
    frame = pd.DataFrame(raw)
    remaining = frame[~frame.strike.isin([95., 105.])]
    prices, regions, count, kmin, kmax = fit_price_knots(remaining, spot, years, rate, q, 80., 120., [95., 105.])
    assert regions == ['interpolated', 'interpolated']
    assert (count, kmin, kmax) == (5, 80., 120.)
    assert prices[0] > prices[1] > 0
    discount = math.exp(-rate * years)
    put_prices = prices - spot * math.exp(-q * years) + np.array([95., 105.]) * discount
    assert put_prices[1] > put_prices[0] >= 0
    knot_prices, *_ = fit_price_knots(remaining, spot, years, rate, q, 80., 120., [100.])
    observed = frame[(frame.strike == 100.) & (frame.contract_type == 'CALL')].close.iloc[0]
    assert knot_prices[0] == pytest.approx(observed, abs=1e-4)


def test_extends_range_to_neighbors_of_requested_strikes():
    spot, years, rate, q = 100., .25, .04, .01
    rows = []
    for strike in (60., 70., 80., 90., 100., 110., 120., 130., 140.):
        for side in ('CALL', 'PUT'):
            rows.append(dict(strike=strike, contract_type=side,
                close=price_greeks(spot, strike, years, rate, q, .3, side)[0]))
    _, regions, _, low, high = fit_price_knots(pd.DataFrame(rows), spot, years, rate, q,
                                                90., 110., [75., 125.])
    assert low == 70. and high == 130.
    assert regions == ['interpolated', 'interpolated']
