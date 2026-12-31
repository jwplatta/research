"""Timing and exposure checks for the prior-session expiry experiment."""

import importlib.util
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/gamma_fragility/prior_session_expiry.py"
spec = importlib.util.spec_from_file_location("prior_session_expiry", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_weekend_holiday_and_missing_sample_do_not_change_source():
    pairs = module.session_pairs(date(2026, 1, 5), date(2026, 1, 20))
    assert pairs.loc["2026-01-05", "source_date"] == pd.Timestamp("2026-01-02")
    assert pairs.loc["2026-01-05", "calendar_dte"] == 3
    assert pairs.loc["2026-01-20", "source_date"] == pd.Timestamp("2026-01-16")
    assert pairs.loc["2026-01-20", "calendar_dte"] == 4


def test_snapshot_query_selects_correct_expiry_and_earliest_regular_snapshot(tmp_path, monkeypatch):
    rows = []
    for expiry in ["2026-01-02", "2026-01-05", "2026-01-06"]:
        for stamp in ["2026-01-02 14:00Z", "2026-01-02 14:35Z", "2026-01-02 15:00Z"]:
            for side in ["CALL", "PUT"]:
                rows.append(
                    dict(
                        symbol=f"{expiry}-{side}",
                        sampled_at=pd.Timestamp(stamp),
                        expiration_date=pd.Timestamp(expiry),
                        contract_type=side,
                        strike=100.0,
                        underlying_price=100.0,
                        gamma=0.01,
                        open_interest=10.0 if side == "CALL" else 5.0,
                        volatility=20.0,
                    )
                )
    path = tmp_path / "options.parquet"
    pd.DataFrame(rows).to_parquet(path)
    monkeypatch.setattr(module, "option_parquet_uris", lambda *a: [str(path)])
    con = duckdb.connect()
    try:
        selected = module.read_snapshots(
            con, pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-05")
        )
        all_selected = module.read_snapshots(
            con, pd.Timestamp("2026-01-02"), pd.Timestamp("2026-01-05"), "all-nonzero"
        )
        assert len(all_selected) == 6
    finally:
        con.close()
    assert len(selected) == 4
    assert (
        pd.to_datetime(selected["sampled_at"], utc=True).eq(pd.Timestamp("2026-01-02 14:35Z")).all()
    )
    result = module.summarize_options(selected, pd.Timestamp("2026-01-05"))
    assert result["option_status"] == "ok"
    assert result["gamma_numr"] == 500.0
    assert result["prev_atm_iv"] == 20.0


def test_denominator_excludes_current_volume(tmp_path):
    dates = pd.bdate_range("2026-01-01", periods=23)
    path = tmp_path / "es.csv"
    pd.DataFrame(
        {"datetime": dates + pd.Timedelta(hours=6), "volume": [100] * 21 + [10000, 100]}
    ).to_csv(path, index=False)
    denominator = module.load_denominator(path)
    assert denominator.iloc[:21].isna().all()
    assert denominator.iloc[21] == 5000.0
    assert denominator.iloc[22] > 5000.0


def test_outcomes_reject_missing_bars_and_use_exchange_close(tmp_path):
    pairs = module.session_pairs(date(2026, 1, 5), date(2026, 1, 6))
    first = pd.date_range("2026-01-05 09:30", "2026-01-05 14:55", freq="5min", tz=module.TZ)
    second = pd.date_range(
        "2026-01-06 09:30", "2026-01-06 14:55", freq="5min", tz=module.TZ
    ).delete(5)
    index = first.append(second)
    prices = 100 + np.arange(len(index)) * 0.01
    frame = pd.DataFrame(
        {"datetime": index.tz_convert("UTC"), "open": prices, "close": prices + 0.01}
    )
    path = tmp_path / "spx.parquet"
    frame.to_parquet(path)
    outcomes = module.load_outcomes(path, pairs)
    assert outcomes.loc["2026-01-05", "outcome_status"] == "ok"
    assert np.isclose(outcomes.loc["2026-01-05", "abs_ret"], 0.0066)
    assert outcomes.loc["2026-01-05", "n_returns"] == 65
    assert "autocorr_10m" not in outcomes.columns
    assert "autocorr_60m" not in outcomes.columns
    assert outcomes.loc["2026-01-06", "outcome_status"] == "incomplete_spx_window"


def test_bad_gamma_zero_oi_is_safe_but_positive_or_missing_oi_rejects():
    base = pd.DataFrame(
        {
            "symbol": ["call", "put", "unused"],
            "sampled_at": pd.to_datetime(["2026-01-02 14:35Z"] * 3),
            "expiration_date": pd.to_datetime(["2026-01-05"] * 3),
            "contract_type": ["CALL", "PUT", "CALL"],
            "strike": [100.0, 100.0, 200.0],
            "underlying_price": [100.0] * 3,
            "gamma": [0.01, 0.01, -999.0],
            "open_interest": [10.0, 5.0, 0.0],
            "volatility": [20.0, 20.0, -999.0],
        }
    )
    result = module.summarize_options(base, pd.Timestamp("2026-01-05"))
    assert result["option_status"] == "ok"
    assert result["gamma_numr"] == 500.0
    assert result["zero_oi_invalid_rows_ignored"] == 1
    for oi in [1.0, np.nan, -1.0]:
        bad = base.copy()
        bad.loc[2, "open_interest"] = oi
        assert (
            module.summarize_options(bad, pd.Timestamp("2026-01-05"))["option_status"]
            == "invalid_target_fields"
        )


def test_all_nonzero_includes_later_expiries_but_not_snapshot_day():
    rows = []
    for expiry, oi in [("2026-01-02", 1000), ("2026-01-05", 10), ("2026-02-02", 20)]:
        for side in ["CALL", "PUT"]:
            rows.append(
                dict(
                    symbol=f"{expiry}-{side}",
                    sampled_at=pd.Timestamp("2026-01-02 14:35Z"),
                    expiration_date=pd.Timestamp(expiry),
                    contract_type=side,
                    strike=100.0,
                    underlying_price=100.0,
                    gamma=0.01,
                    open_interest=oi if side == "CALL" else 0.0,
                    volatility=20.0,
                )
            )
    result = module.summarize_options(pd.DataFrame(rows), pd.Timestamp("2026-01-05"), "all-nonzero")
    assert result["option_status"] == "ok"
    assert result["gamma_numr"] == 3000.0
    assert result["n_expirations"] == 2
    assert result["max_calendar_dte"] == 31


def test_native_minute_outcomes_use_329_returns(tmp_path):
    pairs = module.session_pairs(date(2026, 1, 5), date(2026, 1, 5))
    index = pd.date_range("2026-01-05 09:30", "2026-01-05 14:59", freq="1min", tz=module.TZ)
    increments = np.random.default_rng(1).normal(0, 0.001, len(index))
    prices = 100 * np.exp(increments.cumsum())
    path = tmp_path / "minute.parquet"
    pd.DataFrame({"datetime": index.tz_convert("UTC"), "open": prices, "close": prices}).to_parquet(
        path
    )
    result = module.load_outcomes(path, pairs, bar_minutes=1)
    assert result.loc["2026-01-05", "n_returns"] == 329
    expected = pd.Series(np.log(prices)).diff().dropna().autocorr()
    assert np.isclose(result.loc["2026-01-05", "autocorr_1m"], expected)
    assert "autocorr_5m" not in result.columns
