"""Check that comparisons use the same four observed contracts on both sides."""
import importlib.util
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

path = Path(__file__).resolve().parents[1] / "scripts" / "compare_condor_chain_prices.py"
spec = importlib.util.spec_from_file_location("compare_condor_chain_prices", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_condor_prices_and_signs_from_four_contracts():
    spot, rate, dividend = 1000.0, 0.04, 0.015
    decision = datetime(2024, 6, 3, 15, 1, tzinfo=timezone.utc)
    expiry = date(2024, 7, 3)
    years = (datetime(2024, 7, 3, 20, tzinfo=timezone.utc) - decision).total_seconds() / (365 * 86400)
    rows = []
    for strike in range(900, 1101, 5):
        for side in ("CALL", "PUT"):
            price = m.price_greeks(spot, strike, years, rate, dividend, 0.2, side)[0]
            if price <= 0:
                continue
            rows.append(dict(sampled_at=decision, expiration_date=expiry, contract_type=side,
                             strike=float(strike), open=price, high=price, low=price, close=price,
                             total_volume=1, transactions=1))
    output, status = m.compare_expiration(pd.DataFrame(rows), spot, decision, expiry, 30, rate, dividend)
    assert status == "ok"
    assert output["actual_dte"] == 30
    assert output["long_put_strike"] == output["short_put_strike"] - 20
    assert output["long_call_strike"] == output["short_call_strike"] + 20
    assert abs(abs(output["short_put_observed_delta"]) - .15) < .02
    assert abs(abs(output["short_call_observed_delta"]) - .15) < .02
    for variant in ("observed", "modeled"):
        expected = (output[f"short_put_{variant}_price"] - output[f"long_put_{variant}_price"] +
                    output[f"short_call_{variant}_price"] - output[f"long_call_{variant}_price"])
        assert output[f"{variant}_ic_price"] == pytest.approx(expected)
    assert output["observed_minus_modeled"] == pytest.approx(
        output["observed_ic_price"] - output["modeled_ic_price"])


def test_selection_requires_observed_wings():
    df = pd.DataFrame([dict(sampled_at=datetime(2024, 6, 3, 15, tzinfo=timezone.utc),
                            expiration_date=date(2024, 7, 3), contract_type="PUT",
                            strike=950., close=1.)])
    assert m.select_legs(df, 1000., datetime(2024, 6, 3, 15, 1, tzinfo=timezone.utc),
                         date(2024, 7, 3), 0.04, 0.015) is None


def test_identical_spx_candles_are_deduplicated(monkeypatch):
    from datetime import time
    index = pd.DatetimeIndex([datetime(2024, 6, 3, 15, tzinfo=timezone.utc)] * 2)
    frame = pd.DataFrame({"open": [100, 100], "high": [102, 102], "low": [99, 99],
                          "close": [101, 101], "volume": [5, 5]}, index=index)
    class FakeDataset:
        def open(self, start, end):
            self.df = frame
    monkeypatch.setattr(m, "Spx1MinCandles", FakeDataset)
    assert m.spot_by_day(date(2024, 6, 3), date(2024, 6, 4), time(10)) == {date(2024, 6, 3): 101.0}
    frame.iloc[1, frame.columns.get_loc("close")] = 102
    assert m.spot_by_day(date(2024, 6, 3), date(2024, 6, 4), time(10)) == {}
