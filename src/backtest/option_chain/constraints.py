"""Arbitrage constraints and price-curve projection."""

import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from .quantlib_pricing import option_price_array


class CurveProjectionError(RuntimeError):
    """The constrained option-price curve could not be fitted."""


def project_call_curve(
    strikes, target, spot, years, rate, dividend, weights=None, spread_terms=None
):
    """Least-squares projection to bounded, decreasing, convex call prices."""
    strikes = np.asarray(strikes, dtype=float)
    x = strikes / spot
    target = np.asarray(target, dtype=float) / spot
    weights = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != x.shape or not np.all(np.isfinite(weights)) or np.any(weights <= 0):
        raise ValueError("Projection weights must be positive and finite")
    if spread_terms is None:
        spread_matrix = np.empty((0, len(x)))
        spread_targets = spread_weights = np.empty(0)
    else:
        spread_matrix, spread_targets, spread_weights = spread_terms
        spread_matrix = np.asarray(spread_matrix, dtype=float)
        spread_targets = np.asarray(spread_targets, dtype=float) / spot
        spread_weights = np.asarray(spread_weights, dtype=float)
        n = len(spread_targets)
        if (
            spread_matrix.shape != (n, len(x))
            or spread_weights.shape != (n,)
            or not np.all(np.isfinite(spread_matrix))
            or not np.all(np.isfinite(spread_targets))
            or not np.all(np.isfinite(spread_weights))
            or np.any(spread_weights < 0)
        ):
            raise ValueError("Invalid spread fitting terms")
    disc_k, disc_s = math.exp(-rate * years), math.exp(-dividend * years)
    rows, lower, upper = [], [], []
    for i in range(len(x) - 1):
        row = np.zeros(len(x))
        row[i], row[i + 1] = -1 / (x[i + 1] - x[i]), 1 / (x[i + 1] - x[i])
        rows.append(row)
        lower.append(-disc_k)
        upper.append(0.0)
    for i in range(len(x) - 2):
        row = np.zeros(len(x))
        d1, d2 = x[i + 1] - x[i], x[i + 2] - x[i + 1]
        row[i], row[i + 1], row[i + 2] = 1 / d1, -1 / d1 - 1 / d2, 1 / d2
        rows.append(row)
        lower.append(0.0)
        upper.append(np.inf)
    intrinsic = np.maximum(disc_s - x * disc_k, 0)
    # A flat-volatility price curve supplies a feasible starting point.
    start = option_price_array(
        spot,
        strikes,
        years,
        rate,
        dividend,
        np.full(len(strikes), 0.2),
        "CALL",
    ) / spot


    def objective(p):
        residual = spread_matrix @ p - spread_targets
        return float(np.sum(weights * (p - target) ** 2) + np.sum(spread_weights * residual**2))

    def jac(p):
        residual = spread_matrix @ p - spread_targets
        return 2 * weights * (p - target) + 2 * spread_matrix.T @ (spread_weights * residual)

    result = minimize(
        objective,
        start,
        jac=jac,
        method="SLSQP",
        bounds=Bounds(intrinsic, np.full(len(x), disc_s)),
        constraints=[LinearConstraint(np.array(rows), lower, upper)],
        options={"ftol": 1e-12, "maxiter": 2000},
    )
    if not result.success:
        raise CurveProjectionError(f"Arbitrage-free projection failed: {result.message}")
    return result.x * spot


def assert_no_arbitrage(strikes, calls, puts, spot, years, rate, dividend):
    """Check bounds, monotonicity, vertical slopes, convexity and parity."""
    k = np.asarray(strikes, dtype=float)
    c = np.asarray(calls, dtype=float)
    p = np.asarray(puts, dtype=float)
    dk, ds = math.exp(-rate * years), math.exp(-dividend * years)
    tol = 1e-6
    slopes = np.diff(c) / np.diff(k)
    checks = {
        "call_bounds": np.all(c >= np.maximum(spot * ds - k * dk, 0) - tol)
        and np.all(c <= spot * ds + tol),
        "put_bounds": np.all(p >= np.maximum(k * dk - spot * ds, 0) - tol)
        and np.all(p <= k * dk + tol),
        "call_monotonic": np.all(slopes <= tol),
        "put_monotonic": np.all(np.diff(p) >= -tol),
        "vertical_bounds": np.all(slopes >= -dk - tol),
        "convexity": np.all(np.diff(slopes) >= -tol),
        "put_call_parity": np.allclose(c - p, spot * ds - k * dk, atol=tol, rtol=0),
    }
    if not all(checks.values()):
        raise ValueError(f"Model failed no-arbitrage checks: {checks}")
    return checks
