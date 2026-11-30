"""Run GEX wall and delta IC backtests and compare their daily P&L."""

import importlib.util
import logging
import sys
from datetime import date
from pathlib import Path

import mlflow
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from backtest import BacktestEngine
from backtest.result import BacktestResult
from experiment.artifacts import log_dataframe
from experiment.contexts import (
    backtest_run,
    log_backtest_metrics,
    log_regression_results,
    regression_run,
)

EXPERIMENT = "backtest/gex-wall-ic"
OUT_DIR = Path("./out/backtests/gex_wall_ic")
STRATEGIES = (
    ("ic_delta", "DeltaIC"),
    ("ic_delta_15", "DeltaIC15"),
    ("ic_delta_20", "DeltaIC20"),
    ("ic_gex_wall", "GexWallIC"),
    ("ic_gex_wall_5pt", "GexWallIC5pt"),
    ("ic_gex_wall_10pt", "GexWallIC10pt"),
    ("ic_gex_wall_15pt", "GexWallIC15pt"),
    ("ic_gex_wall_20pt", "GexWallIC20pt"),
)


def _load_dataset_class(folder, class_name):
    spec = importlib.util.spec_from_file_location(
        f"datasets.{folder}",
        ROOT / "datasets" / folder / "dataset.py",
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, class_name)


def load_strategy_module(filename):
    path = ROOT / "backtests" / "gex_wall_ic" / f"{filename}.py"
    spec = importlib.util.spec_from_file_location(f"gex_wall_ic_{filename}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load strategy from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_backtests():
    daily_pnls = {}
    for filename, class_name in STRATEGIES:
        module = load_strategy_module(filename)
        strategy = getattr(module, class_name)()
        params = {
            name.lower(): str(getattr(module, name))
            for name in ("SPREAD_WIDTH", "ENTRY_START", "WALL_OFFSET", "DELTA_TARGET")
            if hasattr(module, name)
        }
        if class_name == "GexWallIC":
            params["wall_offset"] = 0.0

        before = set(OUT_DIR.glob(f"{strategy.name}_*"))
        engine = BacktestEngine(
            strategy,
            start_date=date(2025, 12, 15),
            end_date=date(2026, 10, 31),
            out_dir=OUT_DIR,
            bar_size="5min",
        )
        engine.run()
        run_dirs = [p for p in set(OUT_DIR.glob(f"{strategy.name}_*")) - before if p.is_dir()]
        if len(run_dirs) != 1:
            raise RuntimeError(f"Cannot identify output directory for {strategy.name}: {run_dirs}")
        result = BacktestResult(strategy, OUT_DIR, logging.getLogger(strategy.name))
        trades_df = pd.DataFrame(strategy.trades)
        with backtest_run(EXPERIMENT, run_name=strategy.name, params=params):
            for name, dataset in strategy.datasets.items():
                dataset.log_to_mlflow(name=name)
            log_backtest_metrics(result.summary_as_dict())
            log_dataframe(trades_df, "trades")
            patterns = (
                f"{strategy.name}_equity.png",
                f"{strategy.name}_drawdown.png",
                f"*_{strategy.name}.png",
                f"*_{strategy.name}_drawdown.png",
            )
            charts = {path for pattern in patterns for path in run_dirs[0].glob(pattern)}
            for path in sorted(charts):
                mlflow.log_artifact(str(path))
        daily_pnls[class_name] = daily_pnl(trades_df, class_name)
    return daily_pnls


def daily_pnl(trades, name):
    """Sum settled trade P&L by date, excluding unsettled trades."""
    if not {"date", "pnl"}.issubset(trades.columns):
        return pd.Series(dtype=float, name=name)
    frame = trades[["date", "pnl"]].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.date
    frame["pnl"] = pd.to_numeric(frame["pnl"], errors="coerce")
    frame = frame.dropna(subset=["date", "pnl"])
    return frame.groupby("date")["pnl"].sum().rename(name)


def run_regression(run_name, y, predictors, spx_ds):
    data = pd.concat([y.rename("pnl"), predictors], axis=1).dropna().sort_index()
    x = data[predictors.columns]
    std = x.std()
    if len(data) <= len(x.columns) + 1 or std.isna().any() or (std == 0).any():
        raise ValueError(f"Insufficient observations or constant predictor for {run_name}")
    x = sm.add_constant((x - x.mean()) / std, has_constant="add")
    model = sm.OLS(data["pnl"], x).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    with regression_run(EXPERIMENT, run_name=run_name):
        spx_ds.log_to_mlflow("spx_candles")
        log_regression_results(model)
    print(f"{run_name}: " + ", ".join(
        f"{name} p-value={value:.6g}" for name, value in model.pvalues.items()
    ))


def main():
    spx_ds_class = _load_dataset_class("spx-daily-returns", "SpxDailyReturns")
    spx_ds = spx_ds_class()
    spx_ds.load()
    returns = spx_ds.df.set_index("date")[["daily_ret", "abs_daily_ret"]].rename(
        columns={"daily_ret": "spx_daily_ret", "abs_daily_ret": "spx_abs_ret"}
    )

    pnls = run_backtests()

    run_regression("gex-wall-pnl-vs-spx", pnls["GexWallIC"], returns, spx_ds)
    run_regression("delta-ic-pnl-vs-spx", pnls["DeltaIC"], returns, spx_ds)
    predictors = pd.concat(
        [pnls["DeltaIC"].rename("delta_pnl"), returns["spx_abs_ret"]], axis=1
    )
    run_regression("gex-vs-delta-incremental", pnls["GexWallIC"], predictors, spx_ds)


if __name__ == "__main__":
    main()
