"""Parity-derived forward estimation and paired-error summary."""
import importlib.util
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

path = Path(__file__).resolve().parents[1] / "scripts" / "compare_condor_implied_forward.py"
spec = importlib.util.spec_from_file_location("compare_condor_implied_forward", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_infers_forward_from_matched_strikes():
    ts = datetime(2024, 6, 3, 15, 0, tzinfo=timezone.utc)
    rows = []
    # F = K + (C - P) when r = 0; all pairs imply F = 102.
    for strike in (95, 100, 105):
        call, put = max(102 - strike, 0) + 5, max(strike - 102, 0) + 5
        rows.extend([dict(strike=strike, contract_type="CALL", close=call, sampled_at=ts),
                     dict(strike=strike, contract_type="PUT", close=put, sampled_at=ts)])
    result = m.estimate_forward(pd.DataFrame(rows), 100, .1, 0, max_pairs=3, min_pairs=3)
    assert result["implied_forward"] == pytest.approx(102)
    assert result["parity_pairs"] == 3
    assert result["parity_forward_mad"] == 0
    assert result["parity_max_pair_time_gap_seconds"] == 0


def test_missing_pairs_are_rejected():
    frame = pd.DataFrame([dict(strike=100, contract_type="CALL", close=3,
                               sampled_at=datetime(2024, 6, 3, 15, tzinfo=timezone.utc))])
    with pytest.raises(ValueError, match="no_matched"):
        m.estimate_forward(frame, 100, .1, .04)


def test_summary_compares_fixed_direct_with_inferred_direct():
    frame = pd.DataFrame({"target_dte": [0, 0], "target_delta": [.08, .08],
                          "observed_minus_direct": [1., -2.], "observed_minus_inferred": [.5, -3.],
                          "short_put_observed_delta": [-.08, -.10], "short_call_observed_delta": [.07, .09],
                          "actual_dte": [0, 0], "parity_pairs": [3, 5], "forward_difference": [-1., 1.]})
    row = m.summarize_results(frame).iloc[0]
    assert row["count"] == 2
    assert row.baseline_median_abs_error == pytest.approx(1.5)
    assert row.direct_median_abs_error == pytest.approx(1.75)
    assert row.fixed_carry_median_abs_error == pytest.approx(1.5)
    assert row.implied_forward_median_abs_error == pytest.approx(1.75)
    assert row.fraction_direct_closer == pytest.approx(.5)
