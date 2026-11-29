"""Gamma-fragility experiment: reproduce regressions from the notebook.

Runs 4 OLS regressions under MLflow experiment ``quant/gamma-fragility``:
  1. autocorr-1dte     — autocorr_5m ~ gamma_imbl + prev_atm_iv (1DTE chains)
  2. autocorr-1dte-plus — same, all expiries
  3. absret-1dte        — abs_ret ~ gamma_imbl + prev_atm_iv (1DTE)
  4. absret-1dte-plus   — same, all expiries

Plus bonus runs for the IV-only baseline and positive/negative gamma group tests.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from experiment.contexts import regression_run, log_regression_results
from experiment.tracking import log_metric_safe

EXPERIMENT = "quant/gamma-fragility"


# ---------------------------------------------------------------------------
# Dataset loaders (thin wrappers that return Dataset objects)
# ---------------------------------------------------------------------------

def _load_datasets():
    """Import and load all three datasets."""
    import importlib.util

    ds_dir = Path(__file__).resolve().parents[3] / "datasets"

    def _load_class(folder: str, class_name: str):
        spec = importlib.util.spec_from_file_location(
            f"datasets.{folder}", ds_dir / folder / "dataset.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return getattr(mod, class_name)

    SpxwSchwab2026 = _load_class("spxw-schwab-2026", "SpxwSchwab2026")
    Spx5MinCandles = _load_class("spx-5min-candles", "Spx5MinCandles")
    EsDaily = _load_class("es-daily", "EsDaily")

    spxw_ds = SpxwSchwab2026()
    spxw_ds.load()

    spx_ds = Spx5MinCandles()
    spx_ds.load()

    es_ds = EsDaily()
    es_ds.load()

    return spxw_ds, spx_ds, es_ds


# ---------------------------------------------------------------------------
# Feature engineering (matches notebook logic exactly)
# ---------------------------------------------------------------------------

def build_session_map() -> pd.DataFrame:
    schedule = mcal.get_calendar("NYSE").schedule(
        start_date="2025-12-01", end_date="2026-11-17"
    )
    session_map = pd.DataFrame(index=schedule.index)
    session_map.index.name = "outcome_date"
    session_map["source_date"] = session_map.index.to_series().shift(1)
    session_map["calendar_dte"] = (
        session_map.index.to_series() - session_map["source_date"]
    ).dt.days
    return session_map.loc["2026-01-02":]


def extract_source_iv(df: pd.DataFrame) -> pd.Series:
    iv_chain = df.copy()
    iv_chain["source_date"] = pd.to_datetime(iv_chain["sample_date"])
    iv_chain["expiration_date"] = pd.to_datetime(iv_chain["expiration_date"])
    iv_chain = iv_chain[iv_chain["expiration_date"] == iv_chain["source_date"]].copy()
    dist = (iv_chain["strike"] - iv_chain["underlying_price"]).abs()
    nearest = dist.groupby(iv_chain["source_date"]).transform("min")
    return (
        iv_chain.loc[dist == nearest]
        .groupby("source_date")["volatility"]
        .mean()
        .rename("prev_atm_iv")
    )


def build_chains(df: pd.DataFrame, session_map: pd.DataFrame):
    chains = df.copy()
    chains["source_date"] = pd.to_datetime(chains["sample_date"])
    chains["expiration_date"] = pd.to_datetime(chains["expiration_date"])
    mapping = session_map.reset_index()[["outcome_date", "source_date"]]
    matched = chains.merge(mapping, on="source_date", how="inner", validate="many_to_one")
    chains_1dte = matched[matched["expiration_date"] == matched["outcome_date"]].copy()
    chains_1dte_plus = matched[matched["expiration_date"] > matched["source_date"]].copy()
    return chains_1dte, chains_1dte_plus


def daily_numerator(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    fields = ["gamma", "open_interest", "underlying_price", "strike"]
    invalid = ~np.isfinite(data[fields]).all(axis=1)
    invalid |= (data[["gamma", "open_interest"]] < 0).any(axis=1)
    invalid |= data["underlying_price"].le(0)
    zero_oi = data["open_interest"].eq(0)
    bad_dates = data.loc[invalid & ~zero_oi, "outcome_date"].unique()
    clean = data[~data["outcome_date"].isin(bad_dates) & ~(invalid & zero_oi)].copy()
    sign = clean["contract_type"].map({"CALL": 1, "PUT": -1})
    assert sign.notna().all(), "unexpected contract type"
    clean["gamma_numr"] = (
        sign * clean["gamma"] * clean["open_interest"] * 100 * clean["underlying_price"]
    )
    return clean.groupby(["outcome_date", "source_date"])["gamma_numr"].sum(min_count=1).to_frame()


def normalize_exposure(numerator: pd.DataFrame, es_df: pd.DataFrame) -> pd.DataFrame:
    result = numerator.reset_index().merge(
        es_df[["avg_vol_21"]],
        left_on="source_date",
        right_index=True,
        how="left",
        validate="many_to_one",
    )
    result["gamma_imbl"] = result["gamma_numr"] / result["avg_vol_21"]
    return result.set_index("outcome_date").sort_index()


def add_iv(imbalance: pd.DataFrame, source_iv: pd.Series) -> pd.DataFrame:
    return (
        imbalance.reset_index()
        .merge(source_iv, left_on="source_date", right_index=True, how="left", validate="many_to_one")
        .set_index("outcome_date")
        .sort_index()
    )


def compute_autocorrelation(spx_df: pd.DataFrame) -> pd.Series:
    session = spx_df.between_time("08:30", "15:00").sort_index().copy()
    session["outcome_date"] = session.index.tz_localize(None).normalize()
    session["ret_5m"] = session.groupby("outcome_date")["close"].transform(
        lambda prices: np.log(prices).diff()
    )
    return (
        session.groupby("outcome_date")["ret_5m"]
        .apply(lambda r: r.dropna().autocorr(lag=1))
        .rename("autocorr_5m")
    )


def compute_abs_returns(spx_df: pd.DataFrame) -> pd.Series:
    post_first_hr = spx_df[spx_df.index.time == pd.Timestamp("09:30:00").time()]
    daily_close = spx_df.groupby(spx_df.index.date)["close"].last()
    daily_open = post_first_hr.groupby(post_first_hr.index.date)["open"].first()
    return (daily_close / daily_open - 1).abs().rename("ret_post_first_hour")


def fit_regression(data: pd.DataFrame, y_col: str, x_cols: list[str]):
    predictors = data[x_cols].copy()
    predictors = predictors.clip(
        lower=predictors.quantile(0.01),
        upper=predictors.quantile(0.99),
        axis="columns",
    )
    X = (predictors - predictors.mean()) / predictors.std(ddof=1)
    X = sm.add_constant(X)
    return sm.OLS(data[y_col], X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading datasets...")
    spxw_ds, spx_ds, es_ds = _load_datasets()

    print(f"SPXW: {len(spxw_ds.df):,} rows")
    print(f"SPX 5min: {len(spx_ds.df):,} rows")
    print(f"ES daily: {len(es_ds.df):,} rows")

    session_map = build_session_map()
    source_iv = extract_source_iv(spxw_ds.df)
    chains_1dte, chains_1dte_plus = build_chains(spxw_ds.df, session_map)

    numerator_1dte = daily_numerator(chains_1dte)
    numerator_1dte_plus = daily_numerator(chains_1dte_plus)
    imbalance_1dte = add_iv(normalize_exposure(numerator_1dte, es_ds.df), source_iv)
    imbalance_1dte_plus = add_iv(normalize_exposure(numerator_1dte_plus, es_ds.df), source_iv)

    dly_ac = compute_autocorrelation(spx_ds.df)
    abs_ret = compute_abs_returns(spx_ds.df)

    # Autocorrelation experiments
    ac_cols = ["gamma_imbl", "prev_atm_iv", "autocorr_5m"]
    exp_1dte = imbalance_1dte.join(dly_ac, how="left").dropna(subset=ac_cols).sort_index()
    exp_1dte_plus = imbalance_1dte_plus.join(dly_ac, how="left").dropna(subset=ac_cols).sort_index()

    # Absolute return experiments
    abs_cols = ["gamma_imbl", "prev_atm_iv", "abs_ret"]
    abs_ret.index = pd.to_datetime(abs_ret.index)
    abs_exp_1dte = imbalance_1dte.join(abs_ret.rename("abs_ret")).dropna(subset=abs_cols)
    abs_exp_1dte_plus = imbalance_1dte_plus.join(abs_ret.rename("abs_ret")).dropna(subset=abs_cols)

    x_cols = ["gamma_imbl", "prev_atm_iv"]

    # --- Run 1: autocorr-1dte ---
    print(f"\nRun 1: autocorr-1dte ({len(exp_1dte)} days)")
    with regression_run(EXPERIMENT, run_name="autocorr-1dte"):
        spxw_ds.log_to_mlflow("options")
        model = fit_regression(exp_1dte, "autocorr_5m", x_cols)
        log_regression_results(model)
        print(f"  R² = {model.rsquared:.4f}")

    # --- Run 2: autocorr-1dte-plus ---
    print(f"\nRun 2: autocorr-1dte-plus ({len(exp_1dte_plus)} days)")
    with regression_run(EXPERIMENT, run_name="autocorr-1dte-plus"):
        spxw_ds.log_to_mlflow("options")
        model_plus = fit_regression(exp_1dte_plus, "autocorr_5m", x_cols)
        log_regression_results(model_plus)
        print(f"  R² = {model_plus.rsquared:.4f}")

    # --- Run 3: absret-1dte ---
    print(f"\nRun 3: absret-1dte ({len(abs_exp_1dte)} days)")
    with regression_run(EXPERIMENT, run_name="absret-1dte"):
        spxw_ds.log_to_mlflow("options")
        model_abs = fit_regression(abs_exp_1dte, "abs_ret", x_cols)
        log_regression_results(model_abs)
        print(f"  R² = {model_abs.rsquared:.4f}")

    # --- Run 4: absret-1dte-plus ---
    print(f"\nRun 4: absret-1dte-plus ({len(abs_exp_1dte_plus)} days)")
    with regression_run(EXPERIMENT, run_name="absret-1dte-plus"):
        spxw_ds.log_to_mlflow("options")
        model_abs_plus = fit_regression(abs_exp_1dte_plus, "abs_ret", x_cols)
        log_regression_results(model_abs_plus)
        print(f"  R² = {model_abs_plus.rsquared:.4f}")

    # --- Bonus: IV-only baseline (1DTE+) ---
    print(f"\nBonus: iv-only-baseline ({len(exp_1dte_plus)} days)")
    with regression_run(EXPERIMENT, run_name="iv-only-baseline"):
        model_iv = fit_regression(exp_1dte_plus, "autocorr_5m", ["prev_atm_iv"])
        log_regression_results(model_iv)
        log_metric_safe("r_squared_full_model", model_plus.rsquared)
        log_metric_safe("r_squared_increase", model_plus.rsquared - model_iv.rsquared)
        print(f"  IV-only R² = {model_iv.rsquared:.4f}")
        print(f"  Full model R² = {model_plus.rsquared:.4f}")
        print(f"  Increase = {model_plus.rsquared - model_iv.rsquared:.4f}")

    # --- Bonus: gamma group test ---
    print(f"\nBonus: gamma-group-test")
    with regression_run(EXPERIMENT, run_name="gamma-group-test"):
        data = exp_1dte_plus.loc[exp_1dte_plus["gamma_imbl"] != 0].sort_index().copy()
        data["positive_gamma"] = (data["gamma_imbl"] > 0).astype(int)
        X_group = sm.add_constant(data[["positive_gamma"]])

        # Mean autocorrelation difference
        mean_diff = sm.OLS(data["autocorr_5m"], X_group).fit(
            cov_type="HAC", cov_kwds={"maxlags": 5}
        )
        log_metric_safe("mean_diff_coef", mean_diff.params["positive_gamma"])
        log_metric_safe("mean_diff_pvalue", mean_diff.pvalues["positive_gamma"])

        # Reversal fraction difference
        reversal_diff = sm.OLS(
            (data["autocorr_5m"] < 0).astype(float), X_group
        ).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        log_metric_safe("reversal_diff_coef", reversal_diff.params["positive_gamma"])
        log_metric_safe("reversal_diff_pvalue", reversal_diff.pvalues["positive_gamma"])

        print(f"  Mean diff: {mean_diff.params['positive_gamma']:.4f} (p={mean_diff.pvalues['positive_gamma']:.4f})")
        print(f"  Reversal diff: {reversal_diff.params['positive_gamma']:.4f} (p={reversal_diff.pvalues['positive_gamma']:.4f})")

    print("\nDone! Check MLflow at http://127.0.0.1:5005")


if __name__ == "__main__":
    main()
