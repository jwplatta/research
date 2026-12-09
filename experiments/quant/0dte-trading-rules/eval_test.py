"""---
experiment: quant/0dte-trading-rules
description: Evaluate trained conditional model on test data (Oct–Nov 2026).
             Trains logistic regression on the full training period (Jan–Sep 2026),
             then scores each test day, and logs results to MLflow for comparison.
---

Usage:
    .venv/bin/python experiments/quant/0dte-trading-rules/eval_test.py

Logs one MLflow run per strategy (split=test) into quant/0dte-trading-rules.
Compare against the train runs (split=train) logged by run.py.
"""

from __future__ import annotations

from datetime import date, time, timedelta
from pathlib import Path

import importlib.util
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[3] / ".env")

from src.datasets.candles.dataset import Spx1MinCandles
from src.datasets.spxw_0dte_snapshots.dataset import Spxw0dteSnapshots

# Re-use shared helpers from run.py (same directory)
_run_path = Path(__file__).with_name("run.py")
_spec = importlib.util.spec_from_file_location("_run", _run_path)
_run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_run)

STRATEGIES                  = _run.STRATEGIES
BASKETS                     = _run.BASKETS
BASE_ONLY                   = _run.BASE_ONLY
FEATURE_COLS                = _run.FEATURE_COLS
build_pnl_and_option_features = _run.build_pnl_and_option_features
build_realized_features     = _run.build_realized_features
build_model_df              = _run.build_model_df
sharpe                      = _run.sharpe
max_drawdown                = _run.max_drawdown
max_drawdown_duration       = _run.max_drawdown_duration

# ---------------------------------------------------------------------------
# Period definitions
# ---------------------------------------------------------------------------

CT = "America/Chicago"

TRAIN_START = date(2026, 1, 2)
TRAIN_END   = date(2026, 9, 30)

TEST_START  = date(2026, 10, 1)
TEST_END    = date(2026, 11, 28)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _trading_days(start: date, end: date) -> list[date]:
    days = []
    d = start
    while d <= end:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def _load_period(start: date, end: date) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load candles + snapshots for [start, end], return (pnl_df, opt_features_df, realized_features_df)."""
    trading_days = _trading_days(start, end)
    print(f"  trading days: {len(trading_days)} ({start} -> {end})", flush=True)

    candles_ds = Spx1MinCandles()
    candles_ds.open(start, end)
    candles = candles_ds.df.copy()
    candles.index = candles.index.tz_convert(CT)

    ds = Spxw0dteSnapshots(provider="schwab", entry_window=(time(8, 30), time(9, 30)))
    ds.open(start, end)

    pnl, opt_features = build_pnl_and_option_features(trading_days, candles, ds)
    ds.close()

    realized_features = build_realized_features(candles)
    candles_ds.close()

    return pnl, opt_features, realized_features


def _build_full_model_df(pnl, opt_features, realized_features) -> pd.DataFrame:
    market_features = realized_features.join(opt_features, how="inner")
    return build_model_df(pnl, market_features)


# ---------------------------------------------------------------------------
# Test evaluation: train on full training set, apply to test period
# ---------------------------------------------------------------------------

def run_test_evaluation(train_model_df: pd.DataFrame, test_model_df: pd.DataFrame) -> pd.DataFrame:
    """Train one logistic regression per strategy on the full training set,
    then predict each test day. Returns scored test rows.

    Columns: date, strategy, y, pred, p_hat, net_pnl
    """
    rows: list[dict] = []

    for strategy in tqdm(list(STRATEGIES.keys()), desc="eval test", unit="strategy"):
        # Training data
        train_sub = (
            train_model_df[train_model_df["strategy"] == strategy]
            .sort_values("date")
            .copy()
        )
        train_clean = train_sub[FEATURE_COLS + ["y"]].dropna()

        if len(train_clean) < 10:
            print(f"  [{strategy}] insufficient training rows ({len(train_clean)}), skipping", flush=True)
            continue

        X_tr = train_clean[FEATURE_COLS].values
        y_tr = train_clean["y"].values

        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)

        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        clf.fit(X_tr_sc, y_tr)

        print(
            f"  [{strategy}] trained on {len(train_clean)} rows; "
            f"class balance: {y_tr.mean():.2f}",
            flush=True,
        )

        # Test data
        test_sub = (
            test_model_df[test_model_df["strategy"] == strategy]
            .sort_values("date")
            .copy()
        )

        for _, row in test_sub.iterrows():
            base = {
                "date": row["date"],
                "strategy": strategy,
                "y": int(row["y"]),
                "pred": np.nan,
                "p_hat": np.nan,
                "gross_pnl": row["gross_pnl"],
                "net_pnl": row["net_pnl"],
                "signed_pnl": np.nan,
            }

            row_feats = row[FEATURE_COLS].values.astype(float)
            if np.any(np.isnan(row_feats)):
                rows.append(base)
                continue

            X_row_sc = scaler.transform(row_feats.reshape(1, -1))
            p_hat = float(clf.predict_proba(X_row_sc)[0, 1])
            direction = 1 if p_hat > 0.5 else -1
            fee_pct = float(row["gross_pnl"]) - float(row["net_pnl"])
            if direction == -1 and strategy in BASE_ONLY:
                base.update({"pred": direction, "p_hat": p_hat})
            else:
                signed_pnl = direction * float(row["gross_pnl"]) - fee_pct
                base.update({"pred": direction, "p_hat": p_hat, "signed_pnl": signed_pnl})
            rows.append(base)

    result = pd.DataFrame(rows)
    if not result.empty:
        result["date"] = pd.to_datetime(result["date"])
    return result


# ---------------------------------------------------------------------------
# MLflow logging
# ---------------------------------------------------------------------------

def _log_uncond(mlflow, pnl_strat: pd.DataFrame) -> None:
    net = pnl_strat["net_pnl"].dropna()
    n = len(net)
    mlflow.log_metric("uncond_n_trades", n)
    if n == 0:
        return
    mlflow.log_metric("uncond_win_rate", float((net > 0).mean()))
    mlflow.log_metric("uncond_sharpe", sharpe(net))
    mlflow.log_metric("uncond_worst_day", float(net.min()))
    mlflow.log_metric("uncond_edge", float(net.mean()))
    mlflow.log_metric("uncond_max_drawdown", max_drawdown(net))
    mlflow.log_metric("uncond_max_dd_duration", max_drawdown_duration(net))


def _log_cond(mlflow, test_scored: pd.DataFrame) -> None:
    traded = test_scored.dropna(subset=["signed_pnl"]).copy()
    if traded.empty:
        return

    cond_pnl = traded["signed_pnl"]
    mlflow.log_metric("cond_n_trades", len(traded))
    mlflow.log_metric("cond_sharpe", sharpe(cond_pnl))
    mlflow.log_metric("cond_win_rate", float((cond_pnl > 0).mean()))
    mlflow.log_metric("cond_worst_day", float(cond_pnl.min()))
    mlflow.log_metric("cond_edge", float(cond_pnl.mean()))
    mlflow.log_metric("cond_max_drawdown", max_drawdown(cond_pnl))
    mlflow.log_metric("cond_max_dd_duration", max_drawdown_duration(cond_pnl))
    mlflow.log_metric("long_share", float((traded["pred"] == 1).mean()))

    # Unconditional over the same scored window (direct comparison baseline)
    oos_pnl = traded["net_pnl"]
    mlflow.log_metric("uncond_wf_sharpe", sharpe(oos_pnl))
    mlflow.log_metric("uncond_wf_win_rate", float((oos_pnl > 0).mean()))


def _log_basket(mlflow, basket_pnl: pd.Series) -> None:
    pnl = basket_pnl.dropna()
    if pnl.empty:
        return
    mlflow.log_metric("cond_n_trades", len(pnl))
    mlflow.log_metric("cond_sharpe", sharpe(pnl))
    mlflow.log_metric("cond_win_rate", float((pnl > 0).mean()))
    mlflow.log_metric("cond_worst_day", float(pnl.min()))
    mlflow.log_metric("cond_edge", float(pnl.mean()))
    mlflow.log_metric("cond_max_drawdown", max_drawdown(pnl))
    mlflow.log_metric("cond_max_dd_duration", max_drawdown_duration(pnl))


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== Loading training data ===", flush=True)
    train_pnl, train_opt, train_realized = _load_period(TRAIN_START, TRAIN_END)
    train_model_df = _build_full_model_df(train_pnl, train_opt, train_realized)
    train_model_df_clean = train_model_df.dropna(subset=FEATURE_COLS + ["y"])
    print(
        f"  train model_df rows: {len(train_model_df)}  clean: {len(train_model_df_clean)}",
        flush=True,
    )

    print("\n=== Loading test data ===", flush=True)
    test_pnl, test_opt, test_realized = _load_period(TEST_START, TEST_END)
    test_model_df = _build_full_model_df(test_pnl, test_opt, test_realized)
    test_model_df_clean = test_model_df.dropna(subset=FEATURE_COLS + ["y"])
    print(
        f"  test model_df rows: {len(test_model_df)}  clean: {len(test_model_df_clean)}",
        flush=True,
    )

    print("\n=== Evaluating conditional model on test period ===", flush=True)
    test_scored = run_test_evaluation(train_model_df_clean, test_model_df_clean)
    print(f"  scored rows: {len(test_scored)}", flush=True)

    # Save artifacts
    out_dir = Path(__file__).resolve().parents[3] / "out" / "0dte-trading-rules"
    out_dir.mkdir(parents=True, exist_ok=True)

    test_pnl_path = out_dir / "test_pnl.parquet"
    test_pnl.to_parquet(test_pnl_path, index=False)

    test_scored_path = out_dir / "test_scored.parquet"
    test_scored.to_parquet(test_scored_path, index=False)

    print(f"  artifacts saved to {out_dir}", flush=True)

    # MLflow
    import mlflow

    mlflow.set_tracking_uri("http://127.0.0.1:5005")
    mlflow.set_experiment("quant/0dte-trading-rules")
    mlflow.autolog(disable=True)

    test_pnl_ds = mlflow.data.from_pandas(
        test_pnl,
        name="spxw_0dte_test_pnl",
        source=f"tractatus-lakehouse/schwab/SPXW ({TEST_START} -> {TEST_END})",
    )

    print("\n=== Logging to MLflow ===", flush=True)
    for strategy in STRATEGIES:
        print(f"  run: {strategy}", flush=True)
        with mlflow.start_run(run_name=strategy):
            mlflow.set_tag("split", "test")
            mlflow.set_tag("strategy", strategy)
            mlflow.log_param("train_start", str(TRAIN_START))
            mlflow.log_param("train_end", str(TRAIN_END))
            mlflow.log_param("test_start", str(TEST_START))
            mlflow.log_param("test_end", str(TEST_END))

            mlflow.log_input(test_pnl_ds, context="evaluation")

            pnl_strat = test_pnl[test_pnl["strategy"] == strategy].copy()
            _log_uncond(mlflow, pnl_strat)

            test_scored_strat = test_scored[test_scored["strategy"] == strategy].copy()
            _log_cond(mlflow, test_scored_strat)

            mlflow.log_artifact(str(test_pnl_path))
            mlflow.log_artifact(str(test_scored_path))

    # Build and log equal-weight baskets
    print("\n=== Building equal-weight baskets (test) ===", flush=True)
    for basket_name, basket_strats in BASKETS.items():
        print(f"  basket: {basket_name} ({', '.join(basket_strats)})", flush=True)

        strat_series = []
        for s in basket_strats:
            sub = test_scored[
                (test_scored["strategy"] == s) & test_scored["signed_pnl"].notna()
            ][["date", "signed_pnl"]]
            sub = sub.set_index("date").rename(columns={"signed_pnl": s})
            strat_series.append(sub)

        basket_df = pd.concat(strat_series, axis=1).dropna()
        basket_pnl = basket_df[basket_strats].mean(axis=1)

        print(f"    days: {len(basket_pnl)}  sharpe: {sharpe(basket_pnl):.2f}", flush=True)

        with mlflow.start_run(run_name=f"basket_{basket_name}"):
            mlflow.set_tag("split", "test")
            mlflow.set_tag("strategy", f"basket_{basket_name}")
            mlflow.set_tag("basket_strategies", ",".join(basket_strats))
            mlflow.log_param("train_start", str(TRAIN_START))
            mlflow.log_param("train_end", str(TRAIN_END))
            mlflow.log_param("test_start", str(TEST_START))
            mlflow.log_param("test_end", str(TEST_END))
            _log_basket(mlflow, basket_pnl)
            mlflow.log_artifact(str(test_pnl_path))

    print("\n=== Done ===", flush=True)


if __name__ == "__main__":
    main()
