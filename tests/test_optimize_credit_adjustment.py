import importlib.util
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

path = Path(__file__).resolve().parents[1] / 'scripts/trade/optimize_credit_adjustment.py'
spec = importlib.util.spec_from_file_location('credit_adjustment', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def chain():
    rows = []
    for expiry in ('2026-12-11', '2026-12-14'):
        for strike, mid in [(90, 1), (95, 2), (100, 4), (105, 7)]:
            rows.append({'expiration_date': expiry, 'strike': strike, 'bid': mid - .1,
                         'ask': mid + .1, 'underlying_price': 100, 'multiplier': 100,
                         'sampled_at': pd.Timestamp('2026-12-07T15:00:00Z')})
    return pd.DataFrame(rows)


def test_roll_nets_common_leg_and_ranks_both_edge_types():
    # Model option value is strike/10 for easy independent arithmetic.
    with patch.object(module, 'price_delta', side_effect=lambda spot, strike, *a: (strike / 10, 0)):
        result = module.evaluate_adjustments(chain(), date(2026, 12, 11), 100, 95, 'put', 0, 0, .2)
    same = result[(result.expiry == date(2026, 12, 11)) & (result.short == 95)].iloc[0]
    assert same.orders == 4  # 95 changes from long to short, requiring two sales
    assert same.mid_cash == pytest.approx(-1)
    assert same.market_cash == pytest.approx(-1.4)
    assert same.mid_edge == pytest.approx(-1)
    assert same.market_edge == pytest.approx(-1.4)
    later = result[(result.expiry == date(2026, 12, 14)) & (result.short == 100)].iloc[0]
    assert later.orders == 4  # same strikes, different contracts
    assert later.mid_edge == pytest.approx(0)
    assert later.market_edge == pytest.approx(-.4)


def test_bounds_and_missing_current_leg():
    result = module.evaluate_adjustments(chain(), date(2026, 12, 11), 100, 95, 'put', 0, 0, .2, 95, 105)
    assert all((result.long >= 95) & (result.short <= 105))
    with pytest.raises(ValueError, match='Current spread legs'):
        module.evaluate_adjustments(chain(), date(2026, 12, 11), 100, 80, 'put', 0, 0, .2)
