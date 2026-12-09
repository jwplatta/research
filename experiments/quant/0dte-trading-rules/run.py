"""---
experiment: quant/0dte-trading-rules
description: Full 0DTE trading rules replication — build PNL + features, factor regressions, walk-forward conditional rules.
---
"""

from __future__ import annotations

from datetime import date, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[3] / ".env")

from src.datasets.candles.dataset import Spx1MinCandles
from src.datasets.spxw_0dte_snapshots.dataset import Spxw0dteSnapshots

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CT = "America/Chicago"
FEE_PER_LEG = 1.25  # dollars

TRAIN_START = date(2026, 1, 2)
TRAIN_END = date(2026, 9, 30)
MIN_TRAIN = 60

# Base strategy definitions. Each strategy is defined once; the conditional
# model signal sign(p̂ - 0.5) determines direction: +1 → trade as defined,
# -1 → trade the mirror (e.g. call_spread flips to short_call_spread).
STRATEGIES = {
    "call_spread":       [(+0.50, "CALL", +1), (+0.25, "CALL", -1)],
    "put_spread":        [(-0.50, "PUT",  +1), (-0.25, "PUT",  -1)],
    "iron_condor":       [(-0.10, "PUT",  +1), (-0.25, "PUT",  -1), (+0.25, "CALL", -1), (+0.10, "CALL", +1)],
    "iron_butterfly":    [(-0.10, "PUT",  +1), (-0.50, "PUT",  -1), (+0.50, "CALL", -1), (+0.10, "CALL", +1)],
}

# Equal-weight baskets. Each basket averages signed conditional PNL across its
# member strategies on days where all members have a valid signal.
#   short_premium: net short vol across call, put, and neutral axes — benefits
#                  from calm, range-bound days with time decay.
#   directional:   call and put spread pair — both have positive test cond
#                  Sharpe; benefits from days with large realized skewness.
BASKETS = {
    "equal_weight": ["call_spread", "put_spread", "iron_condor", "iron_butterfly"],
}

# Strategies where the classifier decides trade vs. no-trade (base direction only).
# For these, direction=-1 means skip rather than trade the mirror.
BASE_ONLY = {"iron_condor", "iron_butterfly"}

PANELS = {
    "A": ["SPX_lrv"],
    "B": ["SPX_lrv", "SPX_lrv_skew"],
    "C": ["SPX_lrv", "SPX_lrv_skew", "iv"],
    "D": ["SPX_lrv", "SPX_lrv_skew", "iv", "isk", "slope_up", "slope_dn", "gex_B", "gex_mkt", "flow_R", "liq_T"],
}

FEATURE_COLS = [
    "iv", "isk", "slope_up", "slope_dn",
    "gex_B", "gex_mkt", "flow_R", "liq_T",
    "SPX_lrv", "SPX_lrv_skew",
    "pnl_l1", "pnl_mean5_l1", "pnl_std5_l1",
]


# ---------------------------------------------------------------------------
# Option pricing helpers
# ---------------------------------------------------------------------------

def nearest_strike_by_delta(snap: pd.DataFrame, side: str, target_delta: float) -> pd.Series | None:
    """Return the row in snap whose delta is closest to target_delta (for given side)."""
    sub = snap[snap["contract_type"].str.upper() == side.upper()].copy()
    if sub.empty:
        return None
    idx = (sub["delta"].abs() - abs(target_delta)).abs().idxmin()
    return sub.loc[idx]


def _mid(row: pd.Series) -> float | None:
    bid = row.get("bid")
    ask = row.get("ask")
    if pd.isna(bid) or pd.isna(ask) or bid <= 0 or ask <= 0:
        return None
    return (float(bid) + float(ask)) / 2.0


def _intrinsic(contract_type: str, strike: float, spx_close: float) -> float:
    if contract_type.upper() == "CALL":
        return max(0.0, spx_close - strike)
    return max(0.0, strike - spx_close)


def price_strategy(entry: pd.DataFrame, spot: float, spx_close: float, legs: list) -> dict | None:
    """Price one strategy. legs: list of (target_delta, contract_type, sign).

    Returns dict with gross_pnl and net_pnl (both as % of spot * 100),
    or None if any leg is unpriced.
    """
    gross = 0.0
    n_legs = len(legs)

    for target_delta, ctype, sign in legs:
        row = nearest_strike_by_delta(entry, ctype, target_delta)
        if row is None:
            return None
        entry_mid = _mid(row)
        if entry_mid is None:
            return None
        strike = float(row["strike"])
        exit_val = _intrinsic(ctype, strike, spx_close)
        gross += sign * (exit_val - entry_mid)

    gross_pct = gross / spot * 100
    # FEE_PER_LEG is per contract; SPXW has a 100x multiplier, so fee per unit = FEE_PER_LEG / 100
    fee_pct = n_legs * FEE_PER_LEG / (100 * spot) * 100
    net_pct = gross_pct - fee_pct

    return {"gross_pnl": gross_pct, "net_pnl": net_pct}


# ---------------------------------------------------------------------------
# Build PNL + option features in one pass
# ---------------------------------------------------------------------------

def _spx_close_at_settlement(candles_day: pd.DataFrame, trade_date: date) -> float | None:
    """Return SPX close at the 14:59 CT candle (last bar before 15:00 CT)."""
    if candles_day is None or candles_day.empty:
        return None
    idx_ct = candles_day.index.tz_convert(CT)
    settle_ts = pd.Timestamp(trade_date, tz=CT).replace(
        hour=14, minute=59, second=0, microsecond=0
    )
    before = candles_day[idx_ct <= settle_ts]
    if before.empty:
        return None
    return float(before["close"].iloc[-1])


def _iv_col(snap: pd.DataFrame) -> str | None:
    for c in ("volatility", "implied_volatility", "iv"):
        if c in snap.columns:
            return c
    return None


def _compute_gex_mkt(snap: pd.DataFrame, spot: float) -> float:
    """Chain-wide net dealer GEX: sum(sign * gamma * OI * 100 * spot) / spot^2, calls +1 puts -1."""
    df = snap[["contract_type", "gamma", "open_interest"]].copy()
    df = df[df["gamma"].notna() & df["open_interest"].notna()]
    df = df[(df["gamma"] >= 0) & (df["open_interest"] >= 0)]
    if df.empty:
        return np.nan
    sign = df["contract_type"].str.upper().map({"CALL": 1, "PUT": -1})
    return float((sign * df["gamma"] * df["open_interest"] * 100 * spot).sum()) / (spot ** 2)


def _compute_strategy_features(snap: pd.DataFrame, spot: float, legs: list) -> dict:
    """Compute Vilkov-style B, R, T features for one strategy using leg-level data.

    For each leg, looks up the nearest-delta row from the entry snapshot and computes:
      - gex_B: normalized signed GEX balance = sum(q * OI * gamma * 100 * S^2) / (abs_sum + 1)
      - flow_R: delta-notional flow scaled by GEX = sum(|q| * vol * |delta| * 100 * S) / (abs_gex + 1)
      - liq_T: tightness = sum(|q| * half_spread) / (sum(|q| * depth) + 1)

    vol is total_volume at the entry snapshot (cumulative from open — equivalent to Vilkov's Vol_l).
    Returns NaN for all three if any required field is missing on any leg.
    """
    _nan = {"gex_B": np.nan, "flow_R": np.nan, "liq_T": np.nan}

    gex_n = 0.0        # signed: sum of q * OI * gamma * 100 * S^2
    gex_a = 0.0        # absolute: sum of |q| * OI * |gamma| * 100 * S^2
    flow_f = 0.0       # delta-notional flow: sum of |q| * vol * |delta| * 100 * S
    half_spread = 0.0  # sum of |q| * (ask - bid) / 2
    depth = 0.0        # sum of |q| * (bid_size + ask_size)

    for target_delta, ctype, q_sign in legs:
        row = nearest_strike_by_delta(snap, ctype, target_delta)
        if row is None:
            return _nan

        gamma = row.get("gamma")
        oi    = row.get("open_interest")
        vol   = row.get("total_volume")
        delta = row.get("delta")
        bid   = row.get("bid")
        ask   = row.get("ask")
        bsz   = row.get("bid_size")
        asz   = row.get("ask_size")

        if any(pd.isna(x) for x in [gamma, oi, vol, delta, bid, ask, bsz, asz]):
            return _nan
        if bid <= 0 or ask <= 0:
            return _nan

        q = abs(q_sign)
        gex_n      += q_sign * float(oi) * float(gamma) * 100 * spot ** 2
        gex_a      += q * float(oi) * abs(float(gamma)) * 100 * spot ** 2
        flow_f     += q * float(vol) * abs(float(delta)) * 100 * spot
        half_spread += q * (float(ask) - float(bid)) / 2
        depth      += q * (float(bsz) + float(asz))

    B = gex_n / (abs(gex_a) + 1)
    R = flow_f / (abs(gex_a) + 1)
    T = half_spread / (depth + 1)

    return {"gex_B": B, "flow_R": R, "liq_T": T}


def _build_option_features_day(snap: pd.DataFrame, spot: float) -> dict:
    """Compute market-wide IV-based and GEX features from one entry snapshot."""
    result = {"iv": np.nan, "isk": np.nan, "slope_up": np.nan, "slope_dn": np.nan,
              "gex_mkt": _compute_gex_mkt(snap, spot)}
    iv_col = _iv_col(snap)
    if iv_col is None:
        return result

    calls = snap[snap["contract_type"].str.upper() == "CALL"].copy()
    puts = snap[snap["contract_type"].str.upper() == "PUT"].copy()
    if calls.empty or puts.empty:
        return result

    # ATM IV: average of nearest call and nearest put
    atm_call_idx = (calls["strike"] - spot).abs().idxmin()
    atm_put_idx = (puts["strike"] - spot).abs().idxmin()
    atm_call_iv = calls.loc[atm_call_idx, iv_col]
    atm_put_iv = puts.loc[atm_put_idx, iv_col]

    if pd.isna(atm_call_iv) or pd.isna(atm_put_iv) or atm_call_iv <= 0 or atm_put_iv <= 0:
        return result

    atm_iv = (float(atm_call_iv) + float(atm_put_iv)) / 2.0
    result["iv"] = (atm_iv / 100.0) ** 2

    # ISK: (put_0.99 - call_1.01) / atm_iv
    put_target = spot * 0.99
    call_target = spot * 1.01
    put_idx = (puts["strike"] - put_target).abs().idxmin()
    call_idx = (calls["strike"] - call_target).abs().idxmin()
    put_iv_099 = puts.loc[put_idx, iv_col]
    call_iv_101 = calls.loc[call_idx, iv_col]

    if pd.notna(put_iv_099) and pd.notna(call_iv_101) and atm_iv > 0:
        result["isk"] = (float(put_iv_099) - float(call_iv_101)) / atm_iv

    # Slope up: polyfit on calls in [1.0, 1.02] moneyness
    calls_up = calls.copy()
    calls_up["moneyness"] = calls_up["strike"] / spot
    band_up = calls_up[(calls_up["moneyness"] >= 1.0) & (calls_up["moneyness"] <= 1.02)].dropna(subset=[iv_col])
    if len(band_up) >= 2:
        try:
            coef_up = np.polyfit(band_up["moneyness"].values, band_up[iv_col].values, 1)
            result["slope_up"] = float(coef_up[0])
        except Exception:
            pass

    # Slope down: polyfit on puts in [0.98, 1.0] moneyness
    puts_dn = puts.copy()
    puts_dn["moneyness"] = puts_dn["strike"] / spot
    band_dn = puts_dn[(puts_dn["moneyness"] >= 0.98) & (puts_dn["moneyness"] <= 1.0)].dropna(subset=[iv_col])
    if len(band_dn) >= 2:
        try:
            coef_dn = np.polyfit(band_dn["moneyness"].values, band_dn[iv_col].values, 1)
            result["slope_dn"] = float(coef_dn[0])
        except Exception:
            pass

    return result


def build_pnl_and_option_features(
    trading_days: list[date],
    candles: pd.DataFrame,
    ds: Spxw0dteSnapshots,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Single loop over trading_days — builds PNL records and option feature records.

    candles: full Spx1MinCandles DataFrame (tz-converted to CT by caller).
    ds: opened Spxw0dteSnapshots with entry_window set.

    Returns (pnl_df, opt_features_df).
    """
    pnl_records: list[dict] = []
    feat_records: list[dict] = []

    for d in tqdm(trading_days, desc="build pnl + features", unit="day"):
        entry_snap = ds.load_day(d)
        if entry_snap is None or entry_snap.empty:
            tqdm.write(f"  {d}: no entry snapshot, skipping")
            continue

        # Underlying price: use the mid of the ATM straddle as spot proxy,
        # or fall back to the most common strike near which delta=0.5
        # Simplest: use underlying_price column if present, else ATM strike estimate
        if "underlying_price" in entry_snap.columns:
            spot = float(entry_snap["underlying_price"].iloc[0])
        else:
            # Fallback: use strike of nearest-to-ATM call by mid delta
            calls = entry_snap[entry_snap["contract_type"].str.upper() == "CALL"]
            if calls.empty or "delta" not in calls.columns:
                tqdm.write(f"  {d}: cannot determine spot, skipping")
                continue
            spot = float(calls.loc[(calls["delta"].abs() - 0.5).abs().idxmin(), "strike"])

        # Settlement close from candles
        candles_day = candles[candles.index.date == d] if not candles.empty else pd.DataFrame()
        spx_close = _spx_close_at_settlement(candles_day, d)
        if spx_close is None:
            tqdm.write(f"  {d}: no SPX settlement candle, skipping PNL")

        # Market-wide IV/skew features (same for all strategies on this day)
        opt_feats = _build_option_features_day(entry_snap, spot)
        feat_records.append({"date": d, **opt_feats})

        # Per-strategy PNL + leg-level GEX/flow/liq features
        for strat_name, legs in STRATEGIES.items():
            strat_feats = _compute_strategy_features(entry_snap, spot, legs)

            if spx_close is not None:
                result = price_strategy(entry_snap, spot, spx_close, legs)
                if result is not None:
                    pnl_records.append({
                        "date": d,
                        "strategy": strat_name,
                        "spot": spot,
                        "spx_close": spx_close,
                        "gross_pnl": result["gross_pnl"],
                        "net_pnl": result["net_pnl"],
                        **strat_feats,
                    })

        tqdm.write(f"  {d}: spot={spot:.1f} close={spx_close if spx_close else 'N/A'}")

    pnl_df = pd.DataFrame(pnl_records) if pnl_records else pd.DataFrame(
        columns=["date", "strategy", "spot", "spx_close", "gross_pnl", "net_pnl",
                 "gex_B", "flow_R", "liq_T"]
    )
    feat_df = pd.DataFrame(feat_records).set_index("date") if feat_records else pd.DataFrame(
        columns=["iv", "isk", "slope_up", "slope_dn", "gex_mkt"]
    )
    return pnl_df, feat_df


# ---------------------------------------------------------------------------
# Realized features from candles
# ---------------------------------------------------------------------------

def build_realized_features(candles: pd.DataFrame) -> pd.DataFrame:
    """Compute realized variance features from 1-min candles (CT timezone).

    Session: 08:30–15:00 CT.
    Features: SPX_lrv = sum(r²), SPX_lrv_skew = sum(r³)/lrv^1.5, SPX_lret = sum(r).
    Shifted by 1 day so each date has the PRIOR day's realized metrics.
    """
    records: list[dict] = []

    for d, day_data in candles.groupby(candles.index.date):
        session_start = pd.Timestamp(d, tz=CT).replace(hour=8, minute=30)
        session_end = pd.Timestamp(d, tz=CT).replace(hour=15, minute=0)
        session = day_data[(day_data.index >= session_start) & (day_data.index < session_end)]

        if len(session) < 2:
            continue

        closes = session["close"].values
        r = np.log(closes[1:] / closes[:-1])
        r = r[~np.isnan(r)]
        if len(r) < 2:
            continue

        lrv = float(np.sum(r ** 2))
        lrv_skew = float(np.sum(r ** 3) / lrv ** 1.5) if lrv > 0 else np.nan
        lret = float(np.sum(r))
        records.append({"date": d, "SPX_lrv": lrv, "SPX_lrv_skew": lrv_skew, "SPX_lret": lret})

    if not records:
        return pd.DataFrame(columns=["SPX_lrv", "SPX_lrv_skew", "SPX_lret"])

    df = pd.DataFrame(records).set_index("date")
    df.index = pd.to_datetime(df.index)
    # Shift by 1 trading day: each row represents prior-day features available at open
    df = df.shift(1)
    return df


# ---------------------------------------------------------------------------
# Model DataFrame
# ---------------------------------------------------------------------------

def build_model_df(pnl: pd.DataFrame, market_features: pd.DataFrame) -> pd.DataFrame:
    """Merge PNL with market features and add lagged PNL features."""
    pnl = pnl.copy()
    pnl["date"] = pd.to_datetime(pnl["date"])

    mf = market_features.copy()
    mf.index = pd.to_datetime(mf.index)

    merged = pnl.merge(mf, left_on="date", right_index=True, how="left")
    merged = merged.sort_values(["strategy", "date"]).reset_index(drop=True)

    # Lagged PNL features per strategy
    lag_rows: list[dict] = []
    for strat, sub in merged.groupby("strategy"):
        sub = sub.sort_values("date").copy()
        sub["pnl_l1"] = sub["net_pnl"].shift(1)
        sub["pnl_mean5_l1"] = sub["net_pnl"].shift(1).rolling(5, min_periods=1).mean()
        sub["pnl_std5_l1"] = sub["net_pnl"].shift(1).rolling(5, min_periods=2).std()
        lag_rows.append(sub)

    model_df = pd.concat(lag_rows, ignore_index=True)
    model_df["y"] = (model_df["net_pnl"] > 0).astype(int)
    return model_df


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------

def sharpe(series: pd.Series) -> float:
    s = series.dropna()
    if len(s) < 2 or s.std() == 0:
        return np.nan
    return float(s.mean() / s.std() * np.sqrt(252))


def max_drawdown(series: pd.Series) -> float:
    """Peak-to-trough decline of cumulative PNL. Returns most negative value (<=0)."""
    s = series.dropna()
    if len(s) < 2:
        return np.nan
    cum = s.cumsum()
    return float((cum - cum.cummax()).min())


def max_drawdown_duration(series: pd.Series) -> int:
    """Longest number of days spent below a prior cumulative peak (not yet recovered)."""
    s = series.dropna()
    if len(s) < 2:
        return 0
    cum = s.cumsum()
    underwater = cum < cum.cummax()
    max_dur, cur_dur = 0, 0
    for v in underwater:
        if v:
            cur_dur += 1
            max_dur = max(max_dur, cur_dur)
        else:
            cur_dur = 0
    return max_dur


def sig_stars(pval: float) -> str:
    if pval < 0.01:
        return "***"
    if pval < 0.05:
        return "**"
    if pval < 0.10:
        return "*"
    return ""


def sig_int(pval: float) -> int:
    if pval < 0.01:
        return 3
    if pval < 0.05:
        return 2
    if pval < 0.10:
        return 1
    return 0


# ---------------------------------------------------------------------------
# Factor regressions
# ---------------------------------------------------------------------------

def run_factor_regressions(model_df: pd.DataFrame) -> dict:
    """OLS regressions of net_pnl on feature panels, cluster-robust SEs by month.

    Returns dict keyed by (strategy, panel, feature) -> {coef, tstat, pval, r2, n}.
    """
    results: dict = {}

    for strategy in STRATEGIES:
        sub = model_df[model_df["strategy"] == strategy].copy().sort_values("date")

        for panel_label, predictors in PANELS.items():
            cols = ["net_pnl"] + predictors
            panel_df = sub[cols].dropna()

            if len(panel_df) < 10:
                print(f"  [reg] {strategy}/{panel_label}: insufficient rows ({len(panel_df)}), skipping")
                continue

            y = panel_df["net_pnl"].values
            X_raw = panel_df[predictors]
            X_scaled = (X_raw - X_raw.mean()) / X_raw.std().replace(0, 1)
            X_const = sm.add_constant(X_scaled, has_constant="add")

            # Monthly clusters
            groups = sub.loc[panel_df.index, "date"].dt.to_period("M").astype(str)

            try:
                fit = sm.OLS(y, X_const).fit(
                    cov_type="cluster", cov_kwds={"groups": groups.values}
                )
            except Exception:
                fit = sm.OLS(y, X_const).fit(cov_type="HC1")

            for feat in predictors:
                if feat not in fit.params.index:
                    continue
                results[(strategy, panel_label, feat)] = {
                    "coef": float(fit.params[feat]),
                    "tstat": float(fit.tvalues[feat]),
                    "pval": float(fit.pvalues[feat]),
                    "r2": float(fit.rsquared),
                    "n": len(panel_df),
                }

            print(
                f"  [reg] {strategy}/{panel_label}: R2={fit.rsquared:.4f} n={len(panel_df)}",
                flush=True,
            )

    return results


# ---------------------------------------------------------------------------
# Walk-forward logistic regression
# ---------------------------------------------------------------------------

def run_walkforward(model_df: pd.DataFrame) -> pd.DataFrame:
    """Expanding-window logistic regression, one prediction per day per strategy.

    Train on all rows with date < current date, predict current date.
    Requires at least MIN_TRAIN clean rows before making a prediction.

    Returns DataFrame with: date, strategy, y, pred, p_hat, net_pnl.
    """
    wf_rows: list[dict] = []

    for strategy in tqdm(list(STRATEGIES.keys()), desc="walk-forward", unit="strategy"):
        sub = model_df[model_df["strategy"] == strategy].copy().sort_values("date").reset_index(drop=True)

        for i, row in sub.iterrows():
            train = sub.iloc[:i]
            train_clean = train[FEATURE_COLS + ["y"]].dropna()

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

            if len(train_clean) < MIN_TRAIN:
                wf_rows.append(base)
                continue

            X_tr = train_clean[FEATURE_COLS].values
            y_tr = train_clean["y"].values

            row_feats = row[FEATURE_COLS].values.astype(float)
            if np.any(np.isnan(row_feats)):
                wf_rows.append(base)
                continue

            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_tr)
            X_row_sc = scaler.transform(row_feats.reshape(1, -1))

            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
            clf.fit(X_tr_sc, y_tr)

            p_hat = float(clf.predict_proba(X_row_sc)[0, 1])
            direction = 1 if p_hat > 0.5 else -1
            fee_pct = float(row["gross_pnl"]) - float(row["net_pnl"])
            if direction == -1 and strategy in BASE_ONLY:
                # Skip: classifier predicts loss, do not trade
                base.update({"pred": direction, "p_hat": p_hat})
            else:
                signed_pnl = direction * float(row["gross_pnl"]) - fee_pct
                base.update({"pred": direction, "p_hat": p_hat, "signed_pnl": signed_pnl})
            wf_rows.append(base)

    wf_df = pd.DataFrame(wf_rows)
    wf_df["date"] = pd.to_datetime(wf_df["date"])
    return wf_df


# ---------------------------------------------------------------------------
# MLflow logging helpers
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


def apply_bh(reg_results: dict, fdr: float = 0.10) -> dict:
    """Apply Benjamini-Hochberg FDR correction across all regression tests.

    Adds 'qval' and 'bh_sig' (bool) to each result dict. Returns the same dict mutated.
    """
    keys = list(reg_results.keys())
    pvals = [reg_results[k]["pval"] for k in keys]
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    for rank, idx in enumerate(order):
        threshold = (rank + 1) / n * fdr
        reg_results[keys[idx]]["qval"] = pvals[idx] * n / (rank + 1)
        reg_results[keys[idx]]["bh_sig"] = pvals[idx] <= threshold
    return reg_results


def _log_reg(mlflow, reg_results: dict, strategy: str) -> None:
    for (strat, panel, feat), vals in reg_results.items():
        if strat != strategy:
            continue
        prefix = f"reg_{panel}_{feat}_"
        mlflow.log_metric(f"{prefix}coef", vals["coef"])
        mlflow.log_metric(f"{prefix}tstat", vals["tstat"])
        mlflow.log_metric(f"{prefix}pval", vals["pval"])
        mlflow.log_metric(f"{prefix}qval", vals.get("qval", float("nan")))
        mlflow.log_metric(f"{prefix}sig", sig_int(vals["pval"]))
        mlflow.log_metric(f"{prefix}bh_sig", int(vals.get("bh_sig", False)))


def _log_cond(mlflow, wf_strat: pd.DataFrame, pnl_strat: pd.DataFrame) -> None:
    # All post-burn-in rows have a signed_pnl: direction * net_pnl
    traded = wf_strat.dropna(subset=["signed_pnl"]).copy()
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

    # Unconditional over same OOS period
    oos_start = traded["date"].min()
    oos_pnl = pnl_strat[pd.to_datetime(pnl_strat["date"]) >= oos_start]["net_pnl"]
    mlflow.log_metric("uncond_wf_sharpe", sharpe(oos_pnl))
    mlflow.log_metric("uncond_wf_win_rate", float((oos_pnl > 0).mean()) if len(oos_pnl) > 0 else np.nan)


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
    trading_days = [
        TRAIN_START + timedelta(days=i)
        for i in range((TRAIN_END - TRAIN_START).days)
        if (TRAIN_START + timedelta(days=i)).weekday() < 5
    ]
    print(f"Trading days: {len(trading_days)} ({TRAIN_START} → {TRAIN_END})", flush=True)

    # Load candles
    print("Loading SPX 1-min candles ...", flush=True)
    candles_ds = Spx1MinCandles()
    candles_ds.open(TRAIN_START, TRAIN_END)
    candles = candles_ds.df.copy()
    candles.index = candles.index.tz_convert(CT)

    # Open options dataset once — reuse for both PNL and option features
    ds = Spxw0dteSnapshots(provider="schwab", entry_window=(time(8, 30), time(9, 30)))
    ds.open(TRAIN_START, TRAIN_END)

    print("Building PNL + option features (single pass) ...", flush=True)
    pnl, opt_features = build_pnl_and_option_features(trading_days, candles, ds)
    ds.close()
    print(f"  PNL rows: {len(pnl)}  option feature days: {len(opt_features)}", flush=True)

    print("Building realized features from candles ...", flush=True)
    realized_features = build_realized_features(candles)
    candles_ds.close()
    print(f"  Realized feature days: {len(realized_features)}", flush=True)

    market_features = realized_features.join(opt_features, how="inner")
    print(f"  Market feature days: {len(market_features)}", flush=True)

    print("Building model DataFrame ...", flush=True)
    model_df = build_model_df(pnl, market_features)
    model_df_clean = model_df.dropna(subset=FEATURE_COLS + ["y"])
    print(f"  model_df rows: {len(model_df)}  clean rows: {len(model_df_clean)}", flush=True)

    print("Running factor regressions ...", flush=True)
    reg_results = run_factor_regressions(model_df_clean)
    reg_results = apply_bh(reg_results, fdr=0.10)
    bh_count = sum(1 for v in reg_results.values() if v.get("bh_sig"))
    print(f"  Regression results: {len(reg_results)} entries  BH significant (q<0.10): {bh_count}", flush=True)

    print("Running walk-forward logistic regression ...", flush=True)
    wf_df = run_walkforward(model_df_clean)
    print(f"  Walk-forward rows: {len(wf_df)}", flush=True)

    # Save artifact
    out_dir = Path(__file__).resolve().parents[3] / "out" / "0dte-trading-rules"
    out_dir.mkdir(parents=True, exist_ok=True)
    pnl_path = out_dir / "train_pnl.parquet"
    pnl.to_parquet(pnl_path, index=False)
    print(f"Saved PNL artifact to {pnl_path}", flush=True)

    # MLflow logging
    import mlflow

    mlflow.set_tracking_uri("http://127.0.0.1:5005")
    mlflow.set_experiment("quant/0dte-trading-rules")
    mlflow.autolog(disable=True)

    # Build MLflow dataset object once — shared across all strategy runs
    pnl_mlflow_ds = mlflow.data.from_pandas(
        pnl,
        name="spxw_0dte_train_pnl",
        source=f"tractatus-lakehouse/schwab/SPXW ({TRAIN_START} → {TRAIN_END})",
    )

    print("Logging to MLflow ...", flush=True)
    for strategy in STRATEGIES:
        print(f"  run: {strategy}", flush=True)
        with mlflow.start_run(run_name=strategy):
            mlflow.set_tag("split", "train")
            mlflow.set_tag("strategy", strategy)
            mlflow.log_param("train_start", str(TRAIN_START))
            mlflow.log_param("train_end", str(TRAIN_END))

            mlflow.log_input(pnl_mlflow_ds, context="training")

            pnl_strat = pnl[pnl["strategy"] == strategy].copy()
            _log_uncond(mlflow, pnl_strat)
            _log_reg(mlflow, reg_results, strategy)

            wf_strat = wf_df[wf_df["strategy"] == strategy].copy()
            _log_cond(mlflow, wf_strat, pnl_strat)

            mlflow.log_artifact(str(pnl_path))

    # Build and log equal-weight baskets
    print("Building equal-weight baskets ...", flush=True)
    for basket_name, basket_strats in BASKETS.items():
        print(f"  basket: {basket_name} ({', '.join(basket_strats)})", flush=True)

        strat_series = []
        for s in basket_strats:
            mask = (wf_df["strategy"] == s) & wf_df["signed_pnl"].notna()
            sub = wf_df[mask][["date", "signed_pnl"]]
            sub = sub.set_index("date").rename(columns={"signed_pnl": s})
            strat_series.append(sub)

        basket_df = pd.concat(strat_series, axis=1).dropna()
        basket_pnl = basket_df[basket_strats].mean(axis=1)
        print(f"    days: {len(basket_pnl)}  sharpe: {sharpe(basket_pnl):.2f}", flush=True)

        with mlflow.start_run(run_name=f"basket_{basket_name}"):
            mlflow.set_tag("split", "train")
            mlflow.set_tag("strategy", f"basket_{basket_name}")
            mlflow.set_tag("basket_strategies", ",".join(basket_strats))
            mlflow.log_param("train_start", str(TRAIN_START))
            mlflow.log_param("train_end", str(TRAIN_END))
            _log_basket(mlflow, basket_pnl)
            mlflow.log_artifact(str(pnl_path))

    print("=== Done ===", flush=True)


if __name__ == "__main__":
    main()
