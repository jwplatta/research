"""Unit tests for the backtest harness (src/backtest/).

Covers the main code paths and high-leverage joints:
- Portfolio: cash math, buying power, trade history, error conditions
- Strategy: template method guarantees record_equity on every bar
- BacktestEngine: data source validation, run-dir naming, no-lookahead bucket slicing
"""

import sys
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from backtest.portfolio import Portfolio
from backtest.strategy import Strategy

TZ = ZoneInfo("America/New_York")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ts(h: int, m: int = 0) -> datetime:
    return datetime(2026, 1, 15, h, m, tzinfo=TZ)


# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------

class TestPortfolio:
    def test_initial_state(self):
        p = Portfolio(10_000.0)
        assert p.free_cash == 10_000.0
        assert p.free_buying_power == 10_000.0
        assert p.current_equity == 10_000.0
        assert p.trade_history == []
        assert p.equity_history == []

    def test_enter_reduces_buying_power(self):
        p = Portfolio(10_000.0)
        p.enter_position("pos1", premium=200.0, fees=5.0, max_risk=2_000.0, timestamp=_ts(10))
        assert p.free_cash == 10_195.0           # 10000 + 200 credit - 5 fees
        assert p.free_buying_power == 8_195.0    # free_cash - 2000 max_risk
        assert p.current_equity == 9_995.0  # credit offsets the short position value

    def test_credit_spread_expires_worthless(self):
        """Credit spread: premium already in cash; structure_pnl=0 (no assignment)."""
        p = Portfolio(10_000.0)
        p.enter_position("pos1", premium=200.0, fees=5.0, max_risk=2_000.0, timestamp=_ts(10))
        p.exit_position("pos1", structure_pnl=0.0, fees=0.0, timestamp=_ts(16))
        assert p.free_buying_power == pytest.approx(10_195.0)  # cash after entry, max_risk released
        trade = p.trade_history[0]
        assert trade["exit_pnl"] == pytest.approx(195.0)       # 200 premium - 5 entry fees
        assert trade["is_winner"] is True

    def test_credit_spread_full_assignment(self):
        """Credit spread fully assigned: structure_pnl = -(spread_width * multiplier)."""
        p = Portfolio(10_000.0)
        p.enter_position("pos1", premium=200.0, fees=5.0, max_risk=2_000.0, timestamp=_ts(10))
        # Full 20-pt spread assigned: structure_pnl = -(20 * 100) = -2000
        p.exit_position("pos1", structure_pnl=-2_000.0, fees=0.0, timestamp=_ts(16))
        trade = p.trade_history[0]
        assert trade["exit_pnl"] == pytest.approx(-1_805.0)    # 200 premium - 2000 loss - 5 fees
        assert trade["is_winner"] is False

    def test_credit_spread_partial_loss(self):
        """Credit spread partially assigned: structure_pnl = -(partial_loss * multiplier)."""
        p = Portfolio(10_000.0)
        p.enter_position("pos1", premium=200.0, fees=5.0, max_risk=2_000.0, timestamp=_ts(10))
        # 5-pt assignment out of 20-pt spread: structure_pnl = -(5 * 100) = -500
        p.exit_position("pos1", structure_pnl=-500.0, fees=0.0, timestamp=_ts(16))
        trade = p.trade_history[0]
        assert trade["exit_pnl"] == pytest.approx(-305.0)      # 200 premium - 500 loss - 5 fees
        assert trade["is_winner"] is False

    def test_debit_spread_exit_with_gain(self):
        """Debit spread: negative premium at entry, positive structure_pnl at exit."""
        p = Portfolio(10_000.0)
        p.enter_position("pos1", premium=-300.0, fees=5.0, max_risk=2_000.0, timestamp=_ts(10))
        assert p.current_equity == pytest.approx(9_995.0)
        p.exit_position("pos1", structure_pnl=800.0, fees=5.0, timestamp=_ts(16))
        assert p.current_equity == pytest.approx(10_490.0)
        trade = p.trade_history[0]
        assert trade["exit_pnl"] == pytest.approx(490.0)       # -300 + 800 - 5 - 5
        assert trade["is_winner"] is True

    def test_equity_with_open_credit_and_debit(self):
        p = Portfolio(10_000.0)
        p.enter_position("credit", premium=200.0, fees=5.0, max_risk=1_000.0, timestamp=_ts(10))
        p.enter_position("debit", premium=-300.0, fees=5.0, max_risk=1_000.0, timestamp=_ts(10))
        assert p.current_equity == pytest.approx(9_990.0)
        p.exit_position("credit", structure_pnl=-50.0, fees=5.0, timestamp=_ts(16))
        assert p.current_equity == pytest.approx(10_135.0)

    def test_exit_releases_buying_power(self):
        p = Portfolio(10_000.0)
        p.enter_position("pos1", premium=200.0, fees=5.0, max_risk=2_000.0, timestamp=_ts(10))
        assert p.free_buying_power == pytest.approx(8_195.0)
        p.exit_position("pos1", structure_pnl=0.0, fees=0.0, timestamp=_ts(16))
        assert p.free_buying_power == pytest.approx(10_195.0)  # max_risk released

    def test_double_enter_raises(self):
        p = Portfolio(10_000.0)
        p.enter_position("pos1", premium=100.0, fees=5.0, max_risk=500.0, timestamp=_ts(10))
        with pytest.raises(ValueError, match="already open"):
            p.enter_position("pos1", premium=100.0, fees=5.0, max_risk=500.0, timestamp=_ts(10))

    def test_exit_unknown_key_raises(self):
        p = Portfolio(10_000.0)
        with pytest.raises(KeyError):
            p.exit_position("ghost", structure_pnl=100.0, fees=0.0, timestamp=_ts(16))

    def test_insufficient_buying_power_raises(self):
        p = Portfolio(1_000.0)
        with pytest.raises(ValueError, match="Insufficient buying power"):
            p.enter_position("pos1", premium=100.0, fees=5.0, max_risk=2_000.0, timestamp=_ts(10))

    def test_negative_fees_raises(self):
        p = Portfolio(10_000.0)
        with pytest.raises(ValueError, match="fees must be non-negative"):
            p.enter_position("pos1", premium=100.0, fees=-1.0, max_risk=500.0, timestamp=_ts(10))

    def test_record_equity_appends(self):
        p = Portfolio(10_000.0)
        p.record_equity(_ts(9, 30))
        p.record_equity(_ts(10, 0))
        assert len(p.equity_history) == 2
        assert p.equity_history[0] == (_ts(9, 30), 10_000.0)

    def test_multiple_open_positions_buying_power(self):
        p = Portfolio(10_000.0)
        p.enter_position("a", premium=100.0, fees=5.0, max_risk=1_000.0, timestamp=_ts(10))
        p.enter_position("b", premium=100.0, fees=5.0, max_risk=1_000.0, timestamp=_ts(10))
        # committed = 2000; free_cash = 10000 + 200 - 10 = 10190
        assert p.free_buying_power == pytest.approx(8_190.0)


# ---------------------------------------------------------------------------
# Strategy template method
# ---------------------------------------------------------------------------

class _NullStrategy(Strategy):
    """Strategy that does nothing -- used to verify template method behaviour."""
    def __init__(self):
        super().__init__()
        self.name = "null"
        self.start_portfolio_amt = 5_000.0
        self.data_sources = {}
        self.step_calls = 0

    def _step(self, data_slice, timestamp):
        self.step_calls += 1


class _ErrorStrategy(Strategy):
    """Strategy whose _step() raises -- record_equity should NOT be called."""
    def __init__(self):
        super().__init__()
        self.name = "error"
        self.start_portfolio_amt = 5_000.0
        self.data_sources = {}

    def _step(self, data_slice, timestamp):
        raise RuntimeError("boom")


class TestStrategyTemplateMethod:
    def test_record_equity_called_on_every_step(self):
        s = _NullStrategy()
        s.portfolio = Portfolio(5_000.0)
        for i in range(5):
            s.step({}, _ts(9, 30 + i))
        assert s.step_calls == 5
        assert len(s.portfolio.equity_history) == 5

    def test_portfolio_not_injected_raises(self):
        s = _NullStrategy()
        # portfolio is None -- step() should raise AssertionError
        with pytest.raises(AssertionError):
            s.step({}, _ts(10))

    def test_record_equity_not_called_if_step_raises(self):
        s = _ErrorStrategy()
        s.portfolio = Portfolio(5_000.0)
        with pytest.raises(RuntimeError):
            s.step({}, _ts(10))
        assert len(s.portfolio.equity_history) == 0


# ---------------------------------------------------------------------------
# BacktestEngine -- validation and run-dir naming
# ---------------------------------------------------------------------------

class TestBacktestEngineValidation:
    def test_invalid_bar_size_raises(self):
        from backtest.engine import BacktestEngine
        s = _NullStrategy()
        with pytest.raises(ValueError, match="bar_size"):
            BacktestEngine(s, date(2026, 1, 1), date(2026, 2, 1), bar_size="2min")

    def test_run_dir_created_under_out_dir(self, tmp_path):
        """run() must create a {strategy_name}_{timestamp} subfolder."""
        from unittest.mock import patch
        from backtest.engine import BacktestEngine

        s = _NullStrategy()
        engine = BacktestEngine(s, date(2026, 1, 1), date(2026, 1, 2),
                                out_dir=tmp_path, bar_size="1d")

        # Patch data loading so run() completes without real data
        with patch.object(engine, "_build_trading_days", return_value=[]):
            engine.run()

        subdirs = [d for d in tmp_path.iterdir() if d.is_dir()]
        assert len(subdirs) == 1
        assert subdirs[0].name.startswith("null_")


# ---------------------------------------------------------------------------
# BacktestEngine -- no-lookahead bucket slicing
# ---------------------------------------------------------------------------

class TestPointInTimeSlicing:
    @pytest.mark.parametrize("timezone, expected_hour", [
        ("America/Chicago", 8), ("America/New_York", 9), ("UTC", 14),
    ])
    def test_session_timestamps_use_configured_timezone(self, timezone, expected_hour):
        import logging
        from backtest.engine import BacktestEngine

        class Capture(Strategy):
            def __init__(self):
                super().__init__()
                self.calls = []

            def _step(self, data_slice, timestamp):
                self.calls.append(timestamp)

        strategy = Capture()
        engine = BacktestEngine(strategy, date(2026, 1, 15), date(2026, 1, 16),
                                bar_size="5min", timezone=timezone)
        df = pd.DataFrame({"sampled_at": [_ts(9, 35)], "value": [1]})
        engine._run_intraday_buckets(date(2026, 1, 15), {"prices": df}, logging.getLogger(__name__))
        assert strategy.calls[0].tzinfo.key == timezone
        assert strategy.calls[0].hour == expected_hour
        assert strategy.calls[0].minute == 35
        assert strategy.calls[-1] == _ts(16)

    def test_default_timezone_is_central(self):
        from backtest.engine import BacktestEngine
        engine = BacktestEngine(_NullStrategy(), date(2026, 1, 15), date(2026, 1, 16))
        assert engine.timezone.key == "America/Chicago"

    @pytest.mark.parametrize("indexed", [False, True])
    def test_step_at_bucket_end_includes_boundary_and_excludes_future(self, indexed):
        import logging
        from backtest.engine import BacktestEngine

        class Capture(Strategy):
            def __init__(self):
                super().__init__()
                self.calls = []

            def _step(self, data_slice, timestamp):
                self.calls.append((timestamp, data_slice["prices"].copy()))

        strategy = Capture()
        engine = BacktestEngine(strategy, date(2026, 1, 15), date(2026, 1, 16), bar_size="5min")
        df = pd.DataFrame({"sampled_at": [_ts(9, 34), _ts(9, 35), _ts(9, 36)], "value": [1, 2, 3]})
        if indexed:
            df = df.set_index("sampled_at")
        engine._run_intraday_buckets(date(2026, 1, 15), {"prices": df}, logging.getLogger(__name__))
        timestamp, observed = strategy.calls[0]
        assert timestamp == _ts(9, 35)
        assert observed["value"].tolist() == [1, 2]
        assert strategy.portfolio.equity_history[0][0] == timestamp
        assert strategy.calls[1][1]["value"].tolist() == [1, 2, 3]

    def test_untimestamped_data_is_rejected(self):
        from backtest.engine import BacktestEngine
        with pytest.raises(ValueError, match="point-in-time"):
            BacktestEngine._as_of(pd.DataFrame({"value": [1]}), _ts(9, 35), "prices")


def test_engine_skips_remaining_steps_when_strategy_is_done():
    import logging

    from backtest.engine import BacktestEngine

    class DoneAfterFirstStep(Strategy):
        def __init__(self):
            super().__init__()
            self.calls = []

        def _step(self, data_slice, timestamp):
            self.calls.append(timestamp)

        def is_done_for_day(self, timestamp):
            return True

    strategy = DoneAfterFirstStep()
    engine = BacktestEngine(
        strategy,
        date(2026, 1, 15),
        date(2026, 1, 16),
        bar_size="5min",
    )
    data = pd.DataFrame({"sampled_at": [_ts(9, 35)], "value": [1]})

    engine._run_intraday_buckets(
        date(2026, 1, 15),
        {"prices": data},
        logging.getLogger(__name__),
    )

    assert len(strategy.calls) == 1
    assert strategy.portfolio.equity_history[-1][0] == _ts(16)


def test_sharpe_uses_percentage_returns_including_first_day(tmp_path):
    import logging

    from backtest.result import BacktestResult

    strategy = _NullStrategy()
    strategy.start_portfolio_amt = 10_000.0
    strategy.portfolio = Portfolio(10_000.0)

    result = BacktestResult(strategy, tmp_path, logging.getLogger(__name__))
    summary = result.summary_as_dict(
        dates=[date(2026, 1, 15), date(2026, 1, 16)],
        equities=[11_000.0, 9_900.0],
    )

    assert summary["sharpe_ratio"] == pytest.approx(0.0)


def test_summary_counts_multiple_positions_on_same_day_once(tmp_path):
    import logging

    from backtest.result import BacktestResult

    strategy = _NullStrategy()
    strategy.start_portfolio_amt = 10_000.0
    strategy.portfolio = Portfolio(10_000.0)
    strategy.portfolio.trade_history = [
        {"opened_at": _ts(9), "closed_at": _ts(10), "exit_pnl": 10.0},
        {"opened_at": _ts(10), "closed_at": _ts(16), "exit_pnl": -5.0},
    ]
    result = BacktestResult(strategy, tmp_path, logging.getLogger(__name__))

    summary = result.summary_as_dict(dates=[date(2026, 1, 15)], equities=[10_005.0])

    assert summary["trade_count"] == 2
    assert summary["days_not_traded"] == 0


def test_engine_skips_chain_when_strategy_does_not_need_it():
    from backtest.engine import BacktestEngine

    class NoChainStrategy(Strategy):
        def needs_option_chain(self, timestamp):
            return False

        def _step(self, data_slice, timestamp):
            self.called = True

    class UnexpectedChain:
        def transform(self, data_slice, timestamp, portfolio):
            pytest.fail("Chain generation should be skipped")

    strategy = NoChainStrategy()
    engine = BacktestEngine(
        strategy,
        date(2026, 1, 15),
        date(2026, 1, 16),
        chain_generator=UnexpectedChain(),
    )

    engine._step({}, _ts(9, 35))
    assert strategy.called


def test_trading_days_exclude_weekends_and_holidays():
    from backtest.engine import BacktestEngine

    engine = BacktestEngine(
        _NullStrategy(),
        start_date=date(2023, 11, 22),
        end_date=date(2023, 11, 28),
    )

    assert engine._build_trading_days() == [
        date(2023, 11, 22),
        date(2023, 11, 24),
        date(2023, 11, 27),
    ]


def test_option_dataset_logs_query_failure(caplog):
    from src.datasets.spxw_options_intraday.dataset import SpxwOptionsIntraday

    class FailingConnection:
        def execute(self, query):
            raise RuntimeError("simulated read failure")

    trade_date = date(2023, 11, 20)
    uri = "s3://test-bucket/options/test.parquet"
    dataset = SpxwOptionsIntraday()
    dataset._uri_map[trade_date] = uri
    dataset._conn = FailingConnection()

    with caplog.at_level("WARNING", logger="backtest"):
        result = dataset.load_day(trade_date)

    assert result is None
    assert "2023-11-20" in caplog.text
    assert uri in caplog.text
    assert "RuntimeError: simulated read failure" in caplog.text


def test_engine_reports_skipped_session(tmp_path):
    from backtest.engine import BacktestEngine

    class MissingDataset:
        def open(self, start, end):
            pass

        def load_day(self, trade_date):
            return None

        def close(self):
            pass

    strategy = _NullStrategy()
    strategy.datasets = {"options": MissingDataset()}
    engine = BacktestEngine(
        strategy,
        start_date=date(2023, 11, 20),
        end_date=date(2023, 11, 21),
        out_dir=tmp_path,
        bar_size="5min",
    )

    run_dir = engine.run()
    log_text = next(run_dir.glob("*.log")).read_text()

    assert "Skipped 1 session(s)" in log_text
    assert "2023-11-20 (options)" in log_text


def test_summary_reports_skipped_data_days(tmp_path):
    import logging

    from backtest.result import BacktestResult

    strategy = _NullStrategy()
    strategy.portfolio = Portfolio(10_000.0)
    result = BacktestResult(
        strategy,
        tmp_path,
        logging.getLogger(__name__),
        skipped_data_days=[
            (date(2023, 11, 20), "options"),
            (date(2023, 11, 21), "options"),
        ],
    )

    summary = result.summary_as_dict(
        dates=[date(2023, 11, 22)],
        equities=[10_000.0],
    )

    assert summary["skipped_data_days"] == 2
