import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / 'src/sims/kelly_coin_sim.py'
spec = importlib.util.spec_from_file_location('kelly_coin_sim', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_fixed_loss_exhausts_balance_without_negative_cash():
    balances, wins, _, _, reason = module.simulate(250, 0, 100, 1000, 'fixed', 100, 0.5, 10000, 0, 1, 1)
    assert balances == [250, 150, 50, 0]
    assert wins == 0 and reason == 'ruin threshold reached'


def test_kelly_asymmetric_win_and_fraction():
    balances, wins, full, risk, reason = module.simulate(10000, .95, 100, 1000, 'kelly', 1000, .5, 10200, .01, 1, 42)
    assert full == pytest.approx(.45)
    assert risk == pytest.approx(.225)
    assert balances[1] == pytest.approx(10225)
    assert wins == 1 and reason == 'target reached'


def test_zero_edge_kelly_stops_instead_of_looping():
    with pytest.raises(ValueError, match='no positive expected edge'):
        module.simulate(10000, .55, 100, 1000, 'kelly', 1000, .5, 1e11, .01, 1, 42)
