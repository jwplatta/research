"""Estimate quotes from trade-bar ranges, not observed bid/ask quotes."""

import numpy as np


def estimate_quotes(strike, side, mark, observations, neighbors=5, minimum_spread=0.05):
    candidates = observations[observations.contract_type == side].copy()
    candidates = candidates[
        np.isfinite(candidates["high"])
        & np.isfinite(candidates["low"])
        & (candidates["high"] >= candidates["low"])
    ]
    if candidates.empty:
        raise ValueError(f"No usable OHLC ranges for {side} quotes")
    candidates["distance"] = (candidates.strike - strike).abs()
    nearest = candidates.sort_values(["distance", "strike"]).head(neighbors)
    spread = max(minimum_spread, float((nearest["high"] - nearest["low"]).median()))
    half = min(spread / 2.0, max(0.0, mark))
    return max(0.0, mark - half), mark + half


def estimate_quotes_array(
    strikes, side, marks, observations, neighbors=5, minimum_spread=0.05
):
    candidates = observations[observations.contract_type == side]
    candidates = candidates[
        np.isfinite(candidates["high"])
        & np.isfinite(candidates["low"])
        & (candidates["high"] >= candidates["low"])
    ]
    if candidates.empty:
        raise ValueError(f"No usable OHLC ranges for {side} quotes")

    strikes = np.asarray(strikes, dtype=float)
    marks = np.asarray(marks, dtype=float)
    candidate_strikes = candidates["strike"].to_numpy(dtype=float)
    ranges = (candidates["high"] - candidates["low"]).to_numpy(dtype=float)

    distances = np.abs(strikes[:, None] - candidate_strikes[None, :])
    strike_order = np.broadcast_to(candidate_strikes, distances.shape)
    order = np.lexsort((strike_order, distances), axis=1)
    nearest_ranges = ranges[order[:, :neighbors]]

    spread = np.maximum(minimum_spread, np.median(nearest_ranges, axis=1))
    half = np.minimum(spread / 2.0, np.maximum(0.0, marks))
    return np.maximum(0.0, marks - half), marks + half