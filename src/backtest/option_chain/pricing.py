"""European option prices, IV inversion, and Greeks."""

import math

from scipy.optimize import brentq
from scipy.stats import norm
import numpy as np
from scipy.special import ndtr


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


def price_greeks_array(spot, strikes, years, rate, dividend, vols, side):
    strikes = np.asarray(strikes, dtype=float)
    vols = np.asarray(vols, dtype=float)

    sqrt_years = np.sqrt(years)
    d1 = (
        np.log(spot / strikes)
        + (rate - dividend + vols**2 / 2) * years
    ) / (vols * sqrt_years)
    d2 = d1 - vols * sqrt_years

    ds = np.exp(-dividend * years)
    dk = np.exp(-rate * years)
    pdf_d1 = np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi)

    call = spot * ds * ndtr(d1) - strikes * dk * ndtr(d2)
    gamma = ds * pdf_d1 / (spot * vols * sqrt_years)
    vega = spot * ds * pdf_d1 * sqrt_years / 100
    common = -spot * ds * pdf_d1 * vols / (2 * sqrt_years)

    if side == "CALL":
        delta = ds * ndtr(d1)
        theta = (
            common
            - rate * strikes * dk * ndtr(d2)
            + dividend * spot * ds * ndtr(d1)
        ) / 365
        rho = strikes * years * dk * ndtr(d2) / 100
        return call, delta, gamma, vega, theta, rho

    put = call - spot * ds + strikes * dk
    delta = ds * (ndtr(d1) - 1)
    theta = (
        common
        + rate * strikes * dk * ndtr(-d2)
        - dividend * spot * ds * ndtr(-d1)
    ) / 365
    rho = -strikes * years * dk * ndtr(-d2) / 100
    return put, delta, gamma, vega, theta, rho


def option_price_array(spot, strikes, years, rate, dividend, vols, side):
    strikes = np.asarray(strikes, dtype=float)
    vols = np.asarray(vols, dtype=float)

    sqrt_years = np.sqrt(years)
    d1 = (
        np.log(spot / strikes)
        + (rate - dividend + vols**2 / 2) * years
    ) / (vols * sqrt_years)
    d2 = d1 - vols * sqrt_years

    ds = np.exp(-dividend * years)
    dk = np.exp(-rate * years)
    call = spot * ds * ndtr(d1) - strikes * dk * ndtr(d2)

    if side == "CALL":
        return call

    return call - spot * ds + strikes * dk


def implied_vol(price, spot, strike, years, rate, dividend, side):
    if not math.isfinite(price) or price <= 0:
        return math.nan

    def residual(vol):
        return price_greeks(spot, strike, years, rate, dividend, vol, side)[0] - price

    upper = 6.0
    for _ in range(4):
        try:
            return brentq(residual, 1e-5, upper, xtol=1e-9)
        except ValueError:
            upper *= 2

    return math.nan


def implied_vol_array(prices, spot, strikes, years, rate, dividend, side):
    prices, strikes = np.broadcast_arrays(
        np.asarray(prices, dtype=float),
        np.asarray(strikes, dtype=float),
    )

    lower = np.full(prices.shape, 1e-5)
    upper = np.full(prices.shape, 6.0)

    lower_prices = option_price_array(
        spot, strikes, years, rate, dividend, lower, side
    )
    upper_prices = option_price_array(
        spot, strikes, years, rate, dividend, upper, side
    )
    for _ in range(3):
        needs_expansion = np.isfinite(prices) & (prices > upper_prices)
        if not np.any(needs_expansion):
            break

        upper = np.where(needs_expansion, upper * 2, upper)
        upper_prices = option_price_array(
            spot, strikes, years, rate, dividend, upper, side
        )

    valid = (
        np.isfinite(prices)
        & (prices > 0)
        & (prices >= lower_prices)
        & (prices <= upper_prices)
    )

    for _ in range(40):
        middle = (lower + upper) / 2
        modeled = option_price_array(
            spot, strikes, years, rate, dividend, middle, side
        )
        below = modeled < prices
        lower = np.where(valid & below, middle, lower)
        upper = np.where(valid & ~below, middle, upper)

    return np.where(valid, (lower + upper) / 2, np.nan)