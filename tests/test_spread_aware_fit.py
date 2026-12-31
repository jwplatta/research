import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from evaluate_spread_aware_fit import spread_terms
from option_iv_chain import project_call_curve


def test_spread_terms_translate_puts_and_exclude_missing_strikes():
    data = pd.DataFrame([
        ('PUT', 80., 1., -.05), ('PUT', 100., 3., -.1),
        ('CALL', 100., 3., .1), ('CALL', 120., 1., .05),
    ], columns=['contract_type', 'strike', 'close', 'observed_delta'])
    matrix, targets, weights = spread_terms(data, [80., 100., 120.], .99, 2.)
    assert np.allclose(matrix, [[-1, 1, 0], [0, 1, -1]])
    assert np.allclose(targets, [2 - 20 * .99, 2])
    assert np.allclose(weights, [2, 2])
    hidden = data[~data.strike.isin([80., 100.])]
    assert len(spread_terms(hidden, [80., 100., 120.], .99)[1]) == 0


def test_spread_penalty_changes_constrained_fit_toward_target():
    strikes = np.array([80., 90., 100., 110., 120.])
    target = np.array([21., 13., 7., 3., 1.])
    matrix = np.array([[0., 0., 1., 0., -1.]])
    before = project_call_curve(strikes, target, 100., .5, .04, 0.)
    after = project_call_curve(strikes, target, 100., .5, .04, 0.,
                               spread_terms=(matrix, np.array([4.]), np.array([20.])))
    assert abs((matrix @ after)[0] - 4) < abs((matrix @ before)[0] - 4)
    assert np.all(np.diff(after) <= 1e-6)
    assert np.all(np.diff(after, n=2) >= -1e-6)
