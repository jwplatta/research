"""Research-derived IV interpolation and direct-price fitting."""

import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from .constraints import assert_no_arbitrage, project_call_curve
from .pricing import price_greeks


def fit_curve(valid, strikes, spot, years, rate, dividend, method):
    knots = valid.groupby("strike", as_index=False).observed_iv.median().sort_values("strike")
    if len(knots) < 4:
        raise ValueError(f"Need at least four usable IV strikes; got {len(knots)}")
    clipped = np.clip(strikes, knots.strike.min(), knots.strike.max())
    ivs = PchipInterpolator(knots.strike, knots.observed_iv)(clipped)
    target = np.array(
        [price_greeks(spot, k, years, rate, dividend, iv, "CALL")[0] for k, iv in zip(strikes, ivs)]
    )
    calls = project_call_curve(strikes, target, spot, years, rate, dividend)
    if method == "direct_price":
        index = {float(k): i for i, k in enumerate(strikes)}
        weights = np.full(len(strikes), 0.05)
        weighted = 0.05 * calls
        ds, dk = math.exp(-dividend * years), math.exp(-rate * years)
        for row in valid.itertuples():
            i = index.get(float(row.strike))
            if i is None:
                continue
            price = float(row.close)
            if row.contract_type == "PUT":
                price += spot * ds - float(row.strike) * dk
            delta = abs(float(row.observed_delta))
            distance = max(0.08 - delta, delta - 0.15, 0.0)
            weight = 1.0 + 3.0 * math.exp(-0.5 * (distance / 0.05) ** 2)
            weights[i] += weight
            weighted[i] += weight * price
        calls = project_call_curve(
            strikes, weighted / weights, spot, years, rate, dividend, weights=weights
        )
    elif method != "iv_curve":
        raise ValueError(f"Unsupported fitting method: {method!r}")
    puts = calls - spot * math.exp(-dividend * years) + strikes * math.exp(-rate * years)
    assert_no_arbitrage(strikes, calls, puts, spot, years, rate, dividend)
    return calls
