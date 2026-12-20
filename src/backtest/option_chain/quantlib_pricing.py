"""QuantLib pricing for European options."""

import math

import numpy as np
import QuantLib as ql


def price_greeks(spot, strike, years, rate, dividend, vol, side):
    """Return price and Greeks using the backtest's existing units."""
    option_type = ql.Option.Call if side == "CALL" else ql.Option.Put
    forward = spot * math.exp((rate - dividend) * years)
    discount = math.exp(-rate * years)

    payoff = ql.PlainVanillaPayoff(option_type, float(strike))
    calculator = ql.BlackCalculator(
        payoff,
        forward,
        vol * math.sqrt(years),
        discount,
    )

    return (
        calculator.value(),
        calculator.delta(spot),
        calculator.gamma(spot),
        calculator.vega(years) / 100,
        calculator.theta(spot, years) / 365,
        calculator.rho(years) / 100,
    )


def price_greeks_array(spot, strikes, years, rate, dividend, vols, side):
    """Return price and Greek arrays for a batch of strikes."""
    strikes, vols = np.broadcast_arrays(
        np.asarray(strikes, dtype=float),
        np.asarray(vols, dtype=float),
    )

    results = np.empty(strikes.shape + (6,), dtype=float)

    for index in np.ndindex(strikes.shape):
        results[index] = price_greeks(
            spot,
            float(strikes[index]),
            years,
            rate,
            dividend,
            float(vols[index]),
            side,
        )

    return tuple(results[..., i] for i in range(6))


def implied_vol(price, spot, strike, years, rate, dividend, side):
    """Return implied volatility, or NaN if it cannot be calculated."""
    if not math.isfinite(price) or price <= 0:
        return math.nan

    option_type = ql.Option.Call if side == "CALL" else ql.Option.Put
    forward = spot * math.exp((rate - dividend) * years)
    discount = math.exp(-rate * years)
    sqrt_years = math.sqrt(years)

    try:
        stddev = ql.blackFormulaImpliedStdDev(
            option_type,
            float(strike),
            forward,
            float(price),
            discount,
            0.0,
            0.2 * sqrt_years,
            1e-12,
            100,
        )
    except RuntimeError:
        return math.nan

    vol = stddev / sqrt_years
    if not math.isfinite(vol) or not 1e-5 <= vol <= 48.0:
        return math.nan

    return vol


def implied_vol_array(prices, spot, strikes, years, rate, dividend, side):
    """Return implied volatilities for a batch of option prices."""
    prices, strikes = np.broadcast_arrays(
        np.asarray(prices, dtype=float),
        np.asarray(strikes, dtype=float),
    )

    results = np.empty(prices.shape, dtype=float)

    for index in np.ndindex(prices.shape):
        results[index] = implied_vol(
            float(prices[index]),
            spot,
            float(strikes[index]),
            years,
            rate,
            dividend,
            side,
        )

    return results


def option_price_array(spot, strikes, years, rate, dividend, vols, side):
    """Return European option prices for a batch of strikes."""
    strikes, vols = np.broadcast_arrays(
        np.asarray(strikes, dtype=float),
        np.asarray(vols, dtype=float),
    )

    option_type = ql.Option.Call if side == "CALL" else ql.Option.Put
    forward = spot * math.exp((rate - dividend) * years)
    discount = math.exp(-rate * years)
    sqrt_years = math.sqrt(years)

    results = np.empty(strikes.shape, dtype=float)

    for index in np.ndindex(strikes.shape):
        results[index] = ql.blackFormula(
            option_type,
            float(strikes[index]),
            forward,
            float(vols[index]) * sqrt_years,
            discount,
        )

    return results