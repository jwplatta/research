from datetime import date

import json
from backtest.logger import configure
from backtest.walk_forward import (
    WalkForwardFold,
    build_walk_forward_folds,
    run_walk_forward,
)
import logging


def test_walk_forward_keeps_partial_final_validation_window():
    folds = build_walk_forward_folds(
        start_date=date(2023, 11, 20),
        end_date=date(2023, 11, 30),
        train_sessions=2,
        validation_sessions=2,
    )

    assert len(folds) == 3
    assert folds[0] == WalkForwardFold(
        train_start=date(2023, 11, 20),
        train_end=date(2023, 11, 22),
        validation_start=date(2023, 11, 22),
        validation_end=date(2023, 11, 27),
    )
    assert folds[1].validation_end == folds[2].validation_start
    assert folds[2] == WalkForwardFold(
        train_start=date(2023, 11, 27),
        train_end=date(2023, 11, 29),
        validation_start=date(2023, 11, 29),
        validation_end=date(2023, 11, 30),
    )


def test_walk_forward_passes_fitted_params_and_writes_manifest(tmp_path):
    fold = WalkForwardFold(
        train_start=date(2023, 11, 20),
        train_end=date(2023, 11, 22),
        validation_start=date(2023, 11, 22),
        validation_end=date(2023, 11, 25),
    )
    fit_calls = []
    engine_calls = []

    def fit(start_date, end_date):
        fit_calls.append((start_date, end_date))
        return {"cutoff": 65}

    class FakeEngine:
        def __init__(self, *, start_date, end_date, params, out_dir):
            engine_calls.append((start_date, end_date, params.copy()))
            self.out_dir = out_dir

        def run(self):
            assert self.console_level == logging.WARNING
            assert self.show_progress is False
            self.out_dir.mkdir(parents=True)
            configure(self.out_dir, "fake_engine", console_level=self.console_level)
            return self.out_dir

    run_walk_forward([fold], fit, FakeEngine, tmp_path, show_progress=False)

    assert fit_calls == [(fold.train_start, fold.train_end)]
    assert engine_calls == [
        (fold.train_start, fold.train_end, {"cutoff": 65}),
        (fold.validation_start, fold.validation_end, {"cutoff": 65}),
    ]

    [record] = json.loads((tmp_path / "manifest.json").read_text())
    assert record["params"] == {"cutoff": 65}
    assert record["validation_end_exclusive"] == "2023-11-25"
    assert record["train_run_dir"] == str(tmp_path / "fold_001" / "train")
    assert record["validation_run_dir"] == str(tmp_path / "fold_001" / "validation")

    [walk_forward_log] = tmp_path.glob("walk_forward_*.log")
    text = walk_forward_log.read_text()
    assert "Fold 1/1" in text
    assert "Completed 1 folds." in text
