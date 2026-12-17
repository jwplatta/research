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
