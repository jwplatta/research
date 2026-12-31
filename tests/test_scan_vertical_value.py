import importlib.util
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).resolve().parents[1] / 'scripts/trade/scan_vertical_value.py'
spec = importlib.util.spec_from_file_location('scan_vertical_value', PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_volatility_uses_60_sample_returns():
    returns = np.linspace(-0.02, 0.03, 60)
    closes = 100 * np.exp(np.r_[0, np.cumsum(returns)])
    assert module.historical_vol(closes) == pytest.approx(np.std(returns, ddof=1) * np.sqrt(252))
    with pytest.raises(ValueError):
        module.historical_vol(closes[:-1])


def test_black_scholes_and_put_call_parity():
    call, cd = module.price_delta(100, 100, 1, 0.05, 0, 0.2, 'call')
    put, pd_ = module.price_delta(100, 100, 1, 0.05, 0, 0.2, 'put')
    assert call == pytest.approx(10.45058357)
    assert put == pytest.approx(5.57352602)
    assert cd - pd_ == pytest.approx(1)


@pytest.mark.parametrize('kind', ['call', 'put'])
def test_spreads_price_sides_and_exclude_crossed(kind):
    frame = pd.DataFrame({'strike': [95, 100, 105, 110], 'bid': [6, 3, 1, 2],
                          'ask': [7, 4, 2, 1], 'underlying_price': [100]*4,
                          'multiplier': [100]*4})
    result, excluded = module.scan(frame, kind, 5, 0.25, 0, 0, 0.25)
    assert len(result) == 2 and excluded == 1
    row = result[result.lower == 95].iloc[0]
    assert row['buy'] == (4 if kind == 'call' else -2)
    assert row['sell'] == (2 if kind == 'call' else -4)
    assert row['mid'] == pytest.approx((row['buy'] + row['sell']) / 2)
    assert row['buy_gap'] == pytest.approx(row['theory'] - row['buy'])
    assert row['sell_gap'] == pytest.approx(row['sell'] - row['theory'])
    assert result.gap.abs().is_monotonic_decreasing


def test_missing_history_reports_missing_dates():
    sessions = pd.bdate_range('2026-01-01', periods=61).date
    complete = pd.Series(np.arange(61) + 100., index=sessions)
    with patch.object(module, 'completed_sessions', return_value=sessions), \
         patch.object(module, 'read_closes', return_value=complete.iloc[:-1]):
        with pytest.raises(ValueError, match=str(sessions[-1])):
            module.load_history(datetime.now(timezone.utc))


def test_completed_sessions_excludes_current_before_close():
    sessions = module.completed_sessions(datetime(2026, 12, 7, 18, tzinfo=timezone.utc))
    assert sessions[-1] == date(2026, 12, 4)


def test_duplicate_daily_closes_are_checked():
    day = pd.Timestamp('2026-12-01', tz='UTC')
    class FakeDataset:
        def open(self, start, end):
            self.df = pd.DataFrame({'close': [100.0, 100.0]}, index=[day, day])
    with patch.object(module, 'SpxDailyCandles', FakeDataset):
        result = module.read_closes(date(2026, 12, 1), date(2026, 12, 1))
    assert result.loc[date(2026, 12, 1)] == 100

    class ConflictingDataset:
        def open(self, start, end):
            self.df = pd.DataFrame({'close': [100.0, 101.0]}, index=[day, day])
    with patch.object(module, 'SpxDailyCandles', ConflictingDataset):
        with pytest.raises(ValueError, match='Conflicting'):
            module.read_closes(date(2026, 12, 1), date(2026, 12, 1))


def test_configurable_volatility_lookback():
    returns = np.linspace(-0.02, 0.03, 20)
    closes = 100 * np.exp(np.r_[0, np.cumsum(returns)])
    assert module.historical_vol(closes, 20) == pytest.approx(np.std(returns, ddof=1) * np.sqrt(252))
    with pytest.raises(ValueError):
        module.historical_vol(closes, 19)
    sessions = module.completed_sessions(datetime(2026, 12, 7, 18, tzinfo=timezone.utc), 20)
    assert len(sessions) == 21
    assert sessions[-1] == date(2026, 12, 4)
