"""Tests for modeled option chains, caching, quotes, and engine integration."""

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from backtest import (
    BacktestEngine,
    ChainConfig,
    ChainMarkProvider,
    Instrument,
    OptionChainGenerator,
    Strategy,
)
from backtest.option_chain.constraints import assert_no_arbitrage, CurveProjectionError
from backtest.option_chain.pricing import price_greeks
from backtest.option_chain.quotes import estimate_quotes
from backtest.option_chain.generator import NoOptionBarsError, NoUsableForwardError

CT = ZoneInfo("America/Chicago")
NOW = datetime(2024, 6, 3, 10, 1, tzinfo=CT)


def sample_data(expiry=date(2024, 6, 3)):
    years = (
        datetime(expiry.year, expiry.month, expiry.day, 15, 0, tzinfo=CT) - NOW
    ).total_seconds() / (365 * 86400)
    rows = []
    for side in ("CALL", "PUT"):
        for strike in range(70, 131, 5):
            price = price_greeks(100.0, strike, years, 0.04, 0.015, 0.4, side)[0]
            if price <= 1e-8:
                continue
            rows.append(
                dict(
                    sampled_at=NOW - timedelta(minutes=1),
                    expiration_date=expiry,
                    contract_type=side,
                    strike=float(strike),
                    open=price,
                    high=price + 0.04,
                    low=max(0.0, price - 0.04),
                    close=price,
                    total_volume=10,
                )
            )
    options = pd.DataFrame(rows)
    candles = pd.DataFrame({"close": [100.0]}, index=pd.DatetimeIndex([NOW - timedelta(minutes=1)]))
    return {"options": options, "spx": candles}


def config(tmp_path, **kwargs):
    return ChainConfig(
        "options", "spx", "source", width=30, step=5, cache_path=tmp_path / "cache.sqlite", **kwargs
    )


@pytest.mark.parametrize("method", ["iv_curve", "direct_price"])
def test_generator_prices_quotes_constraints_and_cache(tmp_path, monkeypatch, method):
    cfg = config(tmp_path, method=method)
    gen = OptionChainGenerator(cfg)
    sample = sample_data()
    result = gen.transform(sample, NOW, None)["options"]
    assert {"iv", "delta", "gamma", "vega", "theta", "rho", "bid", "mark", "ask"}.issubset(
        result.columns
    )
    assert np.all(result.bid >= 0)
    assert np.all(result.bid <= result["mark"]) and np.all(result["mark"] <= result.ask)
    assert result.observation_status.eq("absent").any()
    calls = result[result.contract_type == "CALL"].sort_values("strike")
    puts = result[result.contract_type == "PUT"].sort_values("strike")
    years = (datetime(2024, 6, 3, 15, 0, tzinfo=CT) - NOW).total_seconds() / (365 * 86400)
    q = 0.04 - np.log(result.implied_forward.iloc[0] / 100.0) / years
    assert all(
        assert_no_arbitrage(
            calls.strike, calls["mark"], puts["mark"], 100.0, years, 0.04, q
        ).values()
    )
    import backtest.option_chain.generator as module

    def should_not_fit(*args, **kwargs):
        raise AssertionError("cache miss")

    monkeypatch.setattr(module, "fit_curve", should_not_fit)
    cached = OptionChainGenerator(cfg).transform(sample, NOW, None)["options"]
    pd.testing.assert_frame_equal(result, cached)
    sample["spx"].iloc[0, 0] = 100.1
    with pytest.raises(ValueError, match="cache miss"):
        gen.transform(sample, NOW, None)


def test_quote_uses_nearest_same_side_median_and_floor():
    data = pd.DataFrame(
        {
            "contract_type": ["PUT"] * 5 + ["CALL"],
            "strike": [90, 95, 100, 105, 110, 100],
            "high": [3, 3.1, 3.2, 3.3, 3.4, 10],
            "low": [3, 3, 3, 3, 3, 0],
        }
    )
    bid, ask = estimate_quotes(100, "PUT", 1.0, data, neighbors=3, minimum_spread=0.05)
    assert bid == pytest.approx(0.9) and ask == pytest.approx(1.1)
    assert estimate_quotes(90, "PUT", 0.01, data, neighbors=1, minimum_spread=0.05) == (0.0, 0.02)
    with pytest.raises(ValueError, match="OHLC"):
        estimate_quotes(100, "OTHER", 1, data)


def test_config_errors_and_completed_bar_boundary(tmp_path):
    with pytest.raises(ValueError, match="European"):
        config(tmp_path, exercise="american")
    with pytest.raises(ValueError, match="method"):
        config(tmp_path, method="unknown")
    sample = sample_data()
    changed = sample["options"].copy()
    changed["sampled_at"] = NOW
    changed["close"] = 9999.0
    sample["options"] = pd.concat([sample["options"], changed])
    future_spot = pd.DataFrame({"close": [9999.0]}, index=pd.DatetimeIndex([NOW]))
    sample["spx"] = pd.concat([sample["spx"], future_spot])
    result = OptionChainGenerator(config(tmp_path)).transform(sample, NOW, None)["options"]
    assert result.underlying_price.eq(100.0).all()
    assert result.observed_close.dropna().max() < 9999.0


def test_engine_injects_generated_chain_and_leaves_unconfigured_unchanged(tmp_path):
    class Capture(Strategy):
        def __init__(self):
            super().__init__()
            self.datasets = {"options": object(), "spx": object()}
            self.seen = None

        def _step(self, data_slice, timestamp):
            self.seen = data_slice["options"]

    strategy = Capture()
    engine = BacktestEngine(
        strategy, date(2024, 6, 3), date(2024, 6, 4), option_chain=config(tmp_path)
    )
    engine._step(sample_data(), NOW)
    assert "iv" in strategy.seen and "mark" in strategy.seen
    other = Capture()
    plain = BacktestEngine(other, date(2024, 6, 3), date(2024, 6, 4))
    plain._step(sample_data(), NOW)
    assert "iv" not in other.seen


def test_held_strike_outside_grid_and_mark_provider(tmp_path):
    from types import SimpleNamespace

    expiry = date(2024, 6, 10)
    inst = Instrument("SPXW", "option", expiry, 115.0, "CALL", 100, "cash")
    portfolio = SimpleNamespace(
        open_positions=[SimpleNamespace(legs=[SimpleNamespace(instrument=inst)])]
    )
    cfg = ChainConfig(
        "options",
        "spx",
        "source",
        dtes=(7,),
        width=10,
        step=5,
        cache_path=tmp_path / "curve.sqlite",
    )
    output = OptionChainGenerator(cfg).transform(sample_data(expiry), NOW, portfolio)
    chain = output["options"]
    selected = chain[(chain.strike == 115.0) & (chain.contract_type == "CALL")]
    assert len(selected) == 1 and np.isfinite(selected.iv.iloc[0])
    provider = ChainMarkProvider("options", fallback=lambda *_: 123.0)
    assert provider(inst, output, NOW) == pytest.approx(selected["mark"].iloc[0])
    assert provider(Instrument("SPY"), output, NOW) == 123.0


def test_invalid_observations_are_reported_and_unsupported_settlement_errors(tmp_path):
    from types import SimpleNamespace

    sample = sample_data()
    sample["options"].loc[sample["options"].index[0], "close"] = 0.0
    chain = OptionChainGenerator(config(tmp_path)).transform(sample, NOW, None)["options"]
    assert "rejected" in set(chain.observation_status)
    inst = Instrument("SPXW", "option", date(2024, 6, 3), 100.0, "CALL", 100, "physical")
    portfolio = SimpleNamespace(
        open_positions=[SimpleNamespace(legs=[SimpleNamespace(instrument=inst)])]
    )
    with pytest.raises(ValueError, match="provider=source.*Unsupported settlement"):
        OptionChainGenerator(config(tmp_path)).transform(sample, NOW, portfolio)


def test_fit_methods_match_research_reference():
    from backtest.option_chain.fitting import fit_curve
    from backtest.option_chain.pricing import implied_vol

    years = (datetime(2024, 6, 10, 15, 0, tzinfo=CT) - NOW).total_seconds() / (365 * 86400)
    observations = []
    for side in ("CALL", "PUT"):
        for strike in range(70, 131, 5):
            vol = 0.3 + 0.002 * abs(100 - strike)
            price = price_greeks(100, strike, years, 0.04, 0.015, vol, side)[0]
            if price <= 1e-8:
                continue
            iv = implied_vol(price, 100, strike, years, 0.04, 0.015, side)
            if not np.isfinite(iv):
                continue
            delta = price_greeks(100, strike, years, 0.04, 0.015, iv, side)[1]
            observations.append(
                dict(
                    contract_type=side,
                    strike=float(strike),
                    close=price,
                    observed_iv=iv,
                    observed_delta=delta,
                )
            )
    valid = pd.DataFrame(observations)
    strikes = np.unique(np.r_[np.arange(70.0, 131.0, 5.0), valid.strike])
    references = {
        "iv_curve": [10.054753567404703, 1.705575354839297, 0.02977115353533666],
        "direct_price": [10.054753800990694, 1.705575425745121, 0.02977112555841945],
    }
    for method, expected in references.items():
        fitted = fit_curve(valid, strikes, 100.0, years, 0.04, 0.015, method)
        assert fitted[np.isin(strikes, [90.0, 100.0, 110.0])] == pytest.approx(expected, abs=1e-6)


def test_missing_current_option_bar_raises_specific_error(tmp_path):
    sample = sample_data()
    sample["options"]["sampled_at"] = NOW - timedelta(minutes=2)

    generator = OptionChainGenerator(config(tmp_path))

    with pytest.raises(NoOptionBarsError):
        generator.transform(sample, NOW, None)


def test_engine_skips_missing_option_bar_when_flat(tmp_path):
    class TestStrategy(Strategy):
        def _step(self, data_slice, timestamp):
            pytest.fail("Strategy should not run without option bars")

    strategy = TestStrategy()
    strategy.datasets = {"options": object(), "spx": object()}
    engine = BacktestEngine(
        strategy,
        start_date=NOW.date(),
        end_date=NOW.date() + timedelta(days=1),
        out_dir=tmp_path,
        option_chain=config(tmp_path),
    )
    sample = sample_data()
    sample["options"]["sampled_at"] = NOW - timedelta(minutes=2)

    engine._step(sample, NOW)


def test_engine_skips_unusable_forward_when_flat(tmp_path):
    class TestStrategy(Strategy):
        def _step(self, data_slice, timestamp):
            pytest.fail("Strategy should not run without a usable forward")

    class FailingChain:
        def transform(self, data_slice, timestamp, portfolio):
            raise NoUsableForwardError("No usable pairs")

    strategy = TestStrategy()
    engine = BacktestEngine(
        strategy,
        start_date=NOW.date(),
        end_date=NOW.date() + timedelta(days=1),
        out_dir=tmp_path,
        chain_generator=FailingChain(),
    )

    engine._step({}, NOW)

@pytest.mark.parametrize("error_type", [NoOptionBarsError, NoUsableForwardError, CurveProjectionError])
def test_engine_skips_unusable_forward_with_open_position(tmp_path, error_type):
    from backtest import Leg

    class TestStrategy(Strategy):
        def _step(self, data_slice, timestamp):
            pytest.fail("Strategy should not run without a usable forward")

    class FailingChain:
        def transform(self, data_slice, timestamp, portfolio):
            raise error_type("Missing option data")

    strategy = TestStrategy()
    engine = BacktestEngine(
        strategy,
        start_date=NOW.date(),
        end_date=NOW.date() + timedelta(days=1),
        out_dir=tmp_path,
        chain_generator=FailingChain(),
    )
    instrument = Instrument("SPY")
    strategy.portfolio.open_position(
        legs=[Leg(instrument, quantity=1)],
        prices={instrument: 100.0},
        fees=0,
        max_risk=100.0,
        timestamp=NOW,
    )

    engine._step({}, NOW)
    assert len(strategy.portfolio.open_positions) == 1


def test_generator_preserves_unusable_forward_error(tmp_path):
    sample = sample_data()
    sample["options"] = sample["options"][
        sample["options"]["contract_type"] == "CALL"
    ]

    generator = OptionChainGenerator(config(tmp_path))

    with pytest.raises(NoUsableForwardError):
        generator.transform(sample, NOW, None)


def test_generator_preserves_curve_projection_error(tmp_path, monkeypatch):
    import backtest.option_chain.generator as generator_module

    def fail_projection(*args, **kwargs):
        raise CurveProjectionError("Projection failed")

    monkeypatch.setattr(generator_module, "fit_curve", fail_projection)
    generator = OptionChainGenerator(config(tmp_path))

    with pytest.raises(CurveProjectionError):
        generator.transform(sample_data(), NOW, None)


@pytest.mark.parametrize("side", ["CALL", "PUT"])
def test_array_pricing_matches_scalar(side):
    from backtest.option_chain.pricing import option_price_array, price_greeks_array

    strikes = np.array([90.0, 100.0, 110.0])
    vols = np.array([0.2, 0.3, 0.4])
    spot, years, rate, dividend = 100.0, 0.1, 0.04, 0.015

    actual = price_greeks_array(
        spot, strikes, years, rate, dividend, vols, side
    )
    expected = np.array([
        price_greeks(spot, strike, years, rate, dividend, vol, side)
        for strike, vol in zip(strikes, vols)
    ])

    np.testing.assert_allclose(np.column_stack(actual), expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        option_price_array(spot, strikes, years, rate, dividend, vols, side),
        expected[:, 0],
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize("side", ["CALL", "PUT"])
def test_array_implied_vol_matches_scalar(side):
    from backtest.option_chain.pricing import implied_vol, implied_vol_array

    strikes = np.array([90.0, 100.0, 110.0, 100.0, 100.0])
    vols = np.array([0.2, 0.3, 0.4, 0.3, 0.3])
    spot, years, rate, dividend = 100.0, 0.1, 0.04, 0.015

    prices = np.array([
        price_greeks(spot, strike, years, rate, dividend, vol, side)[0]
        for strike, vol in zip(strikes, vols)
    ])
    prices[-2:] = [0.0, np.nan]

    actual = implied_vol_array(prices, spot, strikes, years, rate, dividend, side)
    expected = np.array([
        implied_vol(price, spot, strike, years, rate, dividend, side)
        for price, strike in zip(prices, strikes)
    ])

    np.testing.assert_allclose(
        actual, expected, rtol=1e-7, atol=1e-8, equal_nan=True
    )


def test_array_implied_vol_near_expiration():
    from backtest.option_chain.pricing import implied_vol, implied_vol_array

    spot = 5086.36
    strikes = np.array([5360.0])
    prices = np.array([0.047484937477258536])
    years = 5 / (365 * 24 * 60)
    rate = 0.04
    dividend = 57.51012551678307

    actual = implied_vol_array(
        prices, spot, strikes, years, rate, dividend, "CALL"
    )
    expected = implied_vol(
        prices[0], spot, strikes[0], years, rate, dividend, "CALL"
    )

    np.testing.assert_allclose(actual, [expected], rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("side", ["CALL", "PUT"])
@pytest.mark.parametrize("neighbors", [1, 3, 10])
def test_array_quotes_match_scalar(side, neighbors):
    from backtest.option_chain.quotes import estimate_quotes_array

    observations = pd.DataFrame({
        "contract_type": ["CALL"] * 4 + ["PUT"] * 4,
        "strike": [90, 95, 105, 110] * 2,
        "high": [2.1, 2.2, 2.3, 2.4] * 2,
        "low": [2.0, 2.0, 2.0, 2.0] * 2,
    })
    strikes = np.array([90.0, 100.0, 110.0])
    marks = np.array([0.01, 1.0, 2.0])

    actual = estimate_quotes_array(
        strikes, side, marks, observations, neighbors=neighbors
    )
    expected = np.array([
        estimate_quotes(strike, side, mark, observations, neighbors=neighbors)
        for strike, mark in zip(strikes, marks)
    ])

    np.testing.assert_allclose(np.column_stack(actual), expected)


def test_completed_option_window_boundaries():
    from backtest.option_chain.generator import completed_option_window

    options = pd.DataFrame({
        "sampled_at": [
            NOW,
            NOW - timedelta(minutes=1),
            NOW - timedelta(minutes=10),
            NOW - timedelta(minutes=11),
        ],
        "value": [0, 1, 10, 11],
    })

    result = completed_option_window(options, NOW)

    assert result["value"].tolist() == [1, 10]


def test_completed_option_window_sorted():
    from backtest.option_chain.generator import completed_option_window

    options = pd.DataFrame({
        "sampled_at": [
            NOW - timedelta(minutes=11),
            NOW - timedelta(minutes=10),
            NOW - timedelta(minutes=1),
            NOW,
        ],
        "value": [11, 10, 1, 0],
    })

    result = completed_option_window(options, NOW)

    assert result["value"].tolist() == [10, 1]
    assert str(result["sampled_at"].dt.tz) == "UTC"


def test_array_implied_vol_above_600_percent():
    from backtest.option_chain.pricing import implied_vol, implied_vol_array

    spot = 5086.36
    strikes = np.array([5380.0])
    prices = np.array([0.051101614458061884])
    years = 5 / (365 * 24 * 60)

    result = implied_vol_array(
        prices, spot, strikes, years, 0.04, 57.51012551678307, "CALL"
    )

    assert result[0] == pytest.approx(6.29035, abs=0.001)
    assert implied_vol(
        prices[0], spot, strikes[0], years, 0.04, 57.51012551678307, "CALL"
    ) == pytest.approx(6.29035, abs=0.001)


def test_implied_vol_returns_nan_when_price_cannot_be_bracketed():
    from backtest.option_chain.pricing import implied_vol, implied_vol_array

    price = 200.0
    spot = 100.0
    strike = 100.0
    years = 0.1
    rate = 0.04
    dividend = 0.015

    scalar = implied_vol(price, spot, strike, years, rate, dividend, "CALL")
    batch = implied_vol_array(
        np.array([price]), spot, np.array([strike]), years, rate, dividend, "CALL"
    )

    assert np.isnan(scalar)
    assert np.isnan(batch[0])


@pytest.mark.parametrize(
    ("trade_date", "hours_to_close"),
    [
        (date(2023, 11, 22), 6),
        (date(2023, 11, 24), 3),
    ],
)
def test_generator_uses_expiration_session_close(
    tmp_path, monkeypatch, trade_date, hours_to_close
):
    timestamp = datetime(
        trade_date.year, trade_date.month, trade_date.day, 9, 0, tzinfo=CT
    )
    bar_time = timestamp - timedelta(minutes=1)
    sample = {
        "options": pd.DataFrame([{
            "sampled_at": bar_time,
            "expiration_date": trade_date,
            "contract_type": "CALL",
            "strike": 100.0,
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "close": 1.0,
        }]),
        "spx": pd.DataFrame(
            {"close": [100.0]},
            index=pd.DatetimeIndex([bar_time]),
        ),
    }
    captured = []

    def capture_chain(data, spot, years, expiry, decision_time, held):
        captured.append(years)
        return pd.DataFrame({"strike": [100.0]})

    generator = OptionChainGenerator(config(tmp_path))
    monkeypatch.setattr(generator, "_chain", capture_chain)

    generator.transform(sample, timestamp, None)

    assert captured == pytest.approx([hours_to_close / (365 * 24)])


@pytest.mark.parametrize("side", ["CALL", "PUT"])
@pytest.mark.parametrize("minutes_to_expiry", [360, 5])
def test_pricing_matches_quantlib(side, minutes_to_expiry):
    import QuantLib as ql

    from backtest.option_chain.pricing import price_greeks_array

    spot = 5300.0
    strikes = np.array([5280.0, 5300.0, 5320.0])
    vols = np.array([0.20, 0.25, 0.30])
    years = minutes_to_expiry / (365 * 24 * 60)
    rate = 0.04
    dividend = 0.015

    actual = np.column_stack(
        price_greeks_array(spot, strikes, years, rate, dividend, vols, side)
    )

    forward = spot * np.exp((rate - dividend) * years)
    discount = np.exp(-rate * years)
    option_type = ql.Option.Call if side == "CALL" else ql.Option.Put

    expected = []
    for strike, vol in zip(strikes, vols):
        payoff = ql.PlainVanillaPayoff(option_type, float(strike))
        calculator = ql.BlackCalculator(
            payoff,
            forward,
            float(vol) * np.sqrt(years),
            discount,
        )
        expected.append([
            calculator.value(),
            calculator.delta(spot),
            calculator.gamma(spot),
            calculator.vega(years) / 100,
            calculator.theta(spot, years) / 365,
            calculator.rho(years) / 100,
        ])

    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("side", ["CALL", "PUT"])
@pytest.mark.parametrize("minutes_to_expiry", [360, 5])
def test_quantlib_scalar_pricing_matches_existing(side, minutes_to_expiry):
    from backtest.option_chain.quantlib_pricing import (
        price_greeks as quantlib_price_greeks,
    )

    spot = 5300.0
    years = minutes_to_expiry / (365 * 24 * 60)
    rate = 0.04
    dividend = 0.015

    for strike, vol in [(5280.0, 0.20), (5300.0, 0.25), (5320.0, 0.30)]:
        expected = price_greeks(spot, strike, years, rate, dividend, vol, side)
        actual = quantlib_price_greeks(
            spot, strike, years, rate, dividend, vol, side
        )

        np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("side", ["CALL", "PUT"])
@pytest.mark.parametrize("minutes_to_expiry", [360, 5])
def test_quantlib_batch_pricing_matches_existing(side, minutes_to_expiry):
    from backtest.option_chain.pricing import price_greeks_array
    from backtest.option_chain.quantlib_pricing import (
        price_greeks_array as quantlib_price_greeks_array,
    )

    spot = 5300.0
    strikes = np.array([5280.0, 5300.0, 5320.0])
    vols = np.array([0.20, 0.25, 0.30])
    years = minutes_to_expiry / (365 * 24 * 60)
    rate = 0.04
    dividend = 0.015

    expected = price_greeks_array(
        spot, strikes, years, rate, dividend, vols, side
    )
    actual = quantlib_price_greeks_array(
        spot, strikes, years, rate, dividend, vols, side
    )

    np.testing.assert_allclose(
        np.column_stack(actual),
        np.column_stack(expected),
        rtol=1e-8,
        atol=1e-8,
    )


@pytest.mark.parametrize("side", ["CALL", "PUT"])
@pytest.mark.parametrize("minutes_to_expiry", [360, 5])
def test_quantlib_implied_vol_matches_known_vol(side, minutes_to_expiry):
    from backtest.option_chain.quantlib_pricing import (
        implied_vol as quantlib_implied_vol,
    )

    spot = 5300.0
    strike = 5300.0
    years = minutes_to_expiry / (365 * 24 * 60)
    rate = 0.04
    dividend = 0.015
    expected_vol = 0.25

    price = price_greeks(
        spot, strike, years, rate, dividend, expected_vol, side
    )[0]

    actual = quantlib_implied_vol(
        price, spot, strike, years, rate, dividend, side
    )

    assert actual == pytest.approx(expected_vol, abs=1e-7)


def test_quantlib_implied_vol_high_and_invalid_prices():
    from backtest.option_chain.quantlib_pricing import (
        implied_vol as quantlib_implied_vol,
    )

    spot = 5086.36
    strike = 5380.0
    years = 5 / (365 * 24 * 60)
    rate = 0.04
    dividend = 57.51012551678307

    high_iv = quantlib_implied_vol(
        0.051101614458061884,
        spot,
        strike,
        years,
        rate,
        dividend,
        "CALL",
    )

    assert high_iv == pytest.approx(6.29035, abs=0.001)

    invalid = quantlib_implied_vol(
        0.0, spot, strike, years, rate, dividend, "CALL"
    )

    assert np.isnan(invalid)


@pytest.mark.parametrize("side", ["CALL", "PUT"])
@pytest.mark.parametrize("minutes_to_expiry", [360, 5])
def test_quantlib_batch_iv_matches_existing(side, minutes_to_expiry):
    from backtest.option_chain.pricing import (
        implied_vol_array,
        option_price_array,
    )
    from backtest.option_chain.quantlib_pricing import (
        implied_vol_array as quantlib_implied_vol_array,
    )

    spot = 5300.0
    strikes = np.array([5295.0, 5300.0, 5305.0, 5300.0, 5300.0])
    years = minutes_to_expiry / (365 * 24 * 60)
    rate = 0.04
    dividend = 0.015

    prices = option_price_array(
        spot, strikes, years, rate, dividend, np.full(5, 0.25), side
    )
    prices[-2:] = [0.0, np.nan]

    expected = implied_vol_array(
        prices, spot, strikes, years, rate, dividend, side
    )
    actual = quantlib_implied_vol_array(
        prices, spot, strikes, years, rate, dividend, side
    )

    np.testing.assert_allclose(
        actual, expected, rtol=1e-7, atol=1e-8, equal_nan=True
    )


@pytest.mark.parametrize("side", ["CALL", "PUT"])
@pytest.mark.parametrize("minutes_to_expiry", [360, 5])
def test_quantlib_batch_prices_match_existing(side, minutes_to_expiry):
    from backtest.option_chain.pricing import option_price_array
    from backtest.option_chain.quantlib_pricing import (
        option_price_array as quantlib_option_price_array,
    )

    spot = 5300.0
    strikes = np.array([5280.0, 5300.0, 5320.0])
    vols = np.array([0.20, 0.25, 0.30])
    years = minutes_to_expiry / (365 * 24 * 60)
    rate = 0.04
    dividend = 0.015

    expected = option_price_array(
        spot, strikes, years, rate, dividend, vols, side
    )
    actual = quantlib_option_price_array(
        spot, strikes, years, rate, dividend, vols, side
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)