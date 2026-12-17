"""European option prices, IV inversion, and Greeks."""

import math

from scipy.optimize import brentq
from scipy.stats import norm


def price_greeks(spot, strike, years, rate, dividend, vol, side):
    """Price and Greeks. Vega/rho are per one percentage point; theta per day."""
    d1 = (math.log(spot / strike) + (rate - dividend + vol * vol / 2) * years) / (
        vol * math.sqrt(years)
    )
    d2 = d1 - vol * math.sqrt(years)
    ds, dk = math.exp(-dividend * years), math.exp(-rate * years)
    call = spot * ds * norm.cdf(d1) - strike * dk * norm.cdf(d2)
    gamma = ds * norm.pdf(d1) / (spot * vol * math.sqrt(years))
    vega = spot * ds * norm.pdf(d1) * math.sqrt(years) / 100
    common = -spot * ds * norm.pdf(d1) * vol / (2 * math.sqrt(years))
    if side == "CALL":
        return (
            call,
            ds * norm.cdf(d1),
            gamma,
            vega,
            (common - rate * strike * dk * norm.cdf(d2) + dividend * spot * ds * norm.cdf(d1))
            / 365,
            strike * years * dk * norm.cdf(d2) / 100,
        )
    return (
        call - spot * ds + strike * dk,
        ds * (norm.cdf(d1) - 1),
        gamma,
        vega,
        (common + rate * strike * dk * norm.cdf(-d2) - dividend * spot * ds * norm.cdf(-d1)) / 365,
        -strike * years * dk * norm.cdf(-d2) / 100,
    )


def implied_vol(price, spot, strike, years, rate, dividend, side):
    if not math.isfinite(price) or price <= 0:
        return math.nan

    def residual(vol):
        return price_greeks(spot, strike, years, rate, dividend, vol, side)[0] - price

    try:
        return brentq(residual, 1e-5, 5.0, xtol=1e-9)
    except ValueError:
        return math.nan
