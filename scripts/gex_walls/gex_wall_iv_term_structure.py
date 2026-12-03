"""Phase 9, Item 6 — Next-Expiry IV at Wall Strike (Term Structure Contestedness).

Hypothesis: if the market is pricing significant vol specifically at the call wall strike
across multiple expirations, it's a structurally contested level — not just a 0DTE artifact.
A wall that shows elevated IV on 0DTE but flat IV on the next expiry is a temporary pinning
effect. A wall where next-expiry IV is also elevated (or higher) suggests the strike is a
structural price anchor that the market expects to remain relevant.

Measures (from bucket 0 chain, call IV at wall strike per expiry):
  iv_0dte_call_wall      — call IV at wall strike for 0DTE expiry
  iv_next_call_wall      — call IV at wall strike for next-expiry (next SPXW)
  iv_spread_wall         — iv_next_call_wall − iv_0dte_call_wall (term structure spread)
                           Positive = market pricing more vol at wall strike next expiry than today
                           Negative = 0DTE IV elevated, term structure normal (wall is a today artifact)
  n_expiries_with_iv     — how many expiries have IV data at the wall strike
  iv_0dte_vs_atm         — iv_0dte_call_wall / atm_iv (is wall IV elevated vs ATM?)

Also compare: does the same term structure signal hold at a random non-wall strike
(placebo test — does term structure just track overall vol, or is it specific to the wall)?

Output: summary tables to stdout + out/gex_walls/iv_term_structure.csv
"""

import sys
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr
from tqdm import tqdm

sys.path.insert(0, "src")
from util.minio import get_duckdb_conn, option_parquet_uris

TZ       = ZoneInfo("America/New_York")
PROVIDER = "schwab"
OUT_DIR  = Path("out/gex_walls")

MASTER_CSV = OUT_DIR / "master_features.csv"


# ---------------------------------------------------------------------------
# Load master features — tested call wall events, raw method only
# ---------------------------------------------------------------------------

def load_master() -> pd.DataFrame:
    df = pd.read_csv(MASTER_CSV)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    mask = (df["method"] == "raw") & (df["wall_type"] == "call") & (df["tested"] == True)
    df = df[mask].copy()
    print(f"  Tested raw call wall events: {len(df):,} across {df['date'].nunique()} days")
    return df


# ---------------------------------------------------------------------------
# Bucket 0 chain loading — includes volatility
# ---------------------------------------------------------------------------

def load_bucket0_chain(con, trade_date: date) -> pd.DataFrame | None:
    uris = option_parquet_uris("SPXW", trade_date, trade_date + timedelta(days=1), provider=PROVIDER)
    if not uris:
        return None
    uri = uris[0]
    try:
        con.execute(f"SELECT 1 FROM read_parquet('{uri}') LIMIT 1")
    except Exception:
        return None

    df = con.execute(f"""
        SELECT sampled_at, expiration_date, strike, contract_type,
               volatility, open_interest, underlying_price
        FROM read_parquet('{uri}', union_by_name=true)
        WHERE volatility IS NOT NULL AND volatility > 0
          AND open_interest IS NOT NULL AND open_interest > 0
    """).fetchdf()
    if df.empty:
        return None

    df["sampled_at"]      = pd.to_datetime(df["sampled_at"], utc=True).dt.tz_convert("America/New_York")
    df["expiration_date"] = pd.to_datetime(df["expiration_date"]).dt.date
    df["strike"]          = pd.to_numeric(df["strike"], errors="coerce")
    df["volatility"]      = pd.to_numeric(df["volatility"], errors="coerce")
    df["underlying_price"] = pd.to_numeric(df["underlying_price"], errors="coerce")

    bstart = pd.Timestamp(year=trade_date.year, month=trade_date.month, day=trade_date.day,
                          hour=9, minute=30, tzinfo=TZ)
    bend   = pd.Timestamp(year=trade_date.year, month=trade_date.month, day=trade_date.day,
                          hour=10, minute=0,  tzinfo=TZ)

    window = df[
        (df["sampled_at"] >= bstart) & (df["sampled_at"] < bend)
        & (df["sampled_at"].dt.date == trade_date)
    ]
    if window.empty:
        return None

    latest = window.groupby("expiration_date")["sampled_at"].max().reset_index()
    latest = latest.rename(columns={"sampled_at": "latest_snap"})
    merged = window.merge(latest, on="expiration_date")
    chain  = merged[merged["sampled_at"] == merged["latest_snap"]].drop(columns=["latest_snap"])
    return chain if not chain.empty else None


# ---------------------------------------------------------------------------
# IV term structure features at a given strike
# ---------------------------------------------------------------------------

def iv_at_strike(chain: pd.DataFrame, strike: float, trade_date: date) -> dict:
    """Extract call IV at a strike across expiries from the bucket 0 chain.

    Returns per-expiry call IV (median across any duplicate rows) and derived features.
    """
    at_strike = chain[
        chain["strike"].between(strike - 1, strike + 1)
        & (chain["contract_type"].str.upper() == "CALL")
        & chain["volatility"].notna()
        & (chain["volatility"] > 0)
    ]
    if at_strike.empty:
        return {}

    # Per-expiry median call IV (guard against duplicate rows at same expiry)
    per_expiry = at_strike.groupby("expiration_date")["volatility"].median()
    expiries   = sorted(per_expiry.index)

    n_expiries = len(expiries)
    iv_0dte    = float(per_expiry[trade_date]) if trade_date in per_expiry.index else float("nan")

    # Next expiry = closest expiry after trade_date with IV data
    future_expiries = [e for e in expiries if e > trade_date]
    iv_next = float(per_expiry[future_expiries[0]]) if future_expiries else float("nan")

    # Term structure spread: next-expiry IV minus 0DTE IV
    # Positive = more vol priced at this strike next expiry than today
    # Negative = 0DTE elevated, next expiry calmer (typical near-expiry vol crush)
    iv_spread = iv_next - iv_0dte if (not np.isnan(iv_0dte) and not np.isnan(iv_next)) else float("nan")

    # Slope across all available expiries (OLS: days_to_expiry → IV)
    if n_expiries >= 3:
        days = [(e - trade_date).days for e in expiries]
        ivs  = [float(per_expiry[e]) for e in expiries]
        slope = float(np.polyfit(days, ivs, 1)[0])  # IV per day-to-expiry
    else:
        slope = float("nan")

    return {
        "iv_0dte_call_wall":  iv_0dte,
        "iv_next_call_wall":  iv_next,
        "iv_spread_wall":     iv_spread,   # next − 0dte
        "n_expiries_iv_wall": n_expiries,
        "iv_slope_wall":      slope,       # +ve = term structure rising (unusual); −ve = normal contango
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading master features ...")
    master = load_master()

    dates_walls = (
        master.groupby("date")["wall_level"]
        .first()
        .reset_index()
    )
    print(f"  {len(dates_walls)} unique days with tested events\n")

    con = get_duckdb_conn()
    day_feats = {}

    for _, row in tqdm(dates_walls.iterrows(), total=len(dates_walls), desc="Loading chains"):
        trade_date = row["date"]
        wall_level = float(row["wall_level"])

        chain = load_bucket0_chain(con, trade_date)
        if chain is None:
            continue

        spot = float(chain["underlying_price"].dropna().median())
        if pd.isna(spot) or spot <= 0:
            continue

        wall_feats = iv_at_strike(chain, wall_level, trade_date)
        if not wall_feats:
            continue

        # ATM IV (0DTE call at nearest strike to spot) for relative measure
        nearest_strike = chain[chain["expiration_date"] == trade_date]["strike"].dropna()
        if not nearest_strike.empty:
            atm_k = nearest_strike.iloc[(nearest_strike - spot).abs().argsort().iloc[0]]
            atm_feats = iv_at_strike(chain, atm_k, trade_date)
            atm_iv_0dte = atm_feats.get("iv_0dte_call_wall", float("nan"))
        else:
            atm_iv_0dte = float("nan")

        iv_0dte_vs_atm = (
            wall_feats["iv_0dte_call_wall"] / atm_iv_0dte
            if (not np.isnan(atm_iv_0dte) and atm_iv_0dte > 0)
            else float("nan")
        )

        # ---------------------------------------------------------------------
        # Smile-adjusted IV: fit today's 0DTE OTM call smile as IV ~ distance
        # from spot, then take the wall strike's residual. No lookback needed.
        # Uses log-moneyness for a better smile parameterisation.
        # ---------------------------------------------------------------------
        dte_calls = chain[
            (chain["expiration_date"] == trade_date)
            & (chain["contract_type"].str.upper() == "CALL")
            & chain["volatility"].notna()
            & (chain["volatility"] > 0)
            & (chain["strike"] > spot)   # OTM calls only
        ].copy()

        smile_residual = float("nan")
        smile_fit_r2   = float("nan")
        if len(dte_calls) >= 5:
            # Per-strike median IV (guard duplicates)
            smile = dte_calls.groupby("strike")["volatility"].median().reset_index()
            smile["log_m"] = np.log(smile["strike"] / spot)   # log-moneyness
            # Fit quadratic in log-moneyness (standard SVI-lite smile shape)
            try:
                coeffs = np.polyfit(smile["log_m"], smile["volatility"], deg=2)
                wall_log_m = np.log(wall_level / spot)
                fitted_iv  = np.polyval(coeffs, wall_log_m)
                smile_residual = wall_feats["iv_0dte_call_wall"] - fitted_iv
                # R² of fit
                iv_hat  = np.polyval(coeffs, smile["log_m"])
                ss_res  = float(np.sum((smile["volatility"] - iv_hat) ** 2))
                ss_tot  = float(np.sum((smile["volatility"] - smile["volatility"].mean()) ** 2))
                smile_fit_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            except Exception:
                pass

        day_feats[trade_date] = {
            **wall_feats,
            "atm_iv_0dte":      atm_iv_0dte,
            "iv_0dte_vs_atm":   iv_0dte_vs_atm,
            "wall_distance":    wall_level - spot,
            "iv_smile_residual": smile_residual,   # wall IV minus smile-fitted IV for that moneyness
            "smile_fit_r2":      smile_fit_r2,
        }

    con.close()
    print(f"  Built IV term structure features for {len(day_feats)} days\n")

    feat_df = pd.DataFrame.from_dict(day_feats, orient="index").reset_index()
    feat_df = feat_df.rename(columns={"index": "date"})
    feat_df["date"] = pd.to_datetime(feat_df["date"]).dt.date

    print("=== Smile fit quality ===\n")
    r2s = feat_df["smile_fit_r2"].dropna()
    print(f"  Days with smile fit: {len(r2s)}  |  Median R²: {r2s.median():.3f}  |  pct R²>0.8: {(r2s>0.8).mean()*100:.0f}%")
    res = feat_df["iv_smile_residual"].dropna()
    print(f"  Smile residual: mean={res.mean():.2f}  std={res.std():.2f}  "
          f"p25={res.quantile(0.25):.2f}  p75={res.quantile(0.75):.2f}\n")

    merged = master.merge(feat_df, on="date", how="inner")
    print(f"  Merged events: {len(merged):,} (of {len(master):,})\n")

    out_csv = OUT_DIR / "iv_term_structure.csv"
    merged.to_csv(out_csv, index=False)
    print(f"Saved → {out_csv}\n")

    # Print distribution of key features
    print("=== Feature distributions ===\n")
    for col in ["iv_0dte_call_wall", "iv_next_call_wall", "iv_spread_wall", "iv_0dte_vs_atm", "iv_slope_wall"]:
        s = merged[col].dropna()
        print(f"  {col:<30}  mean={s.mean():>7.2f}  median={s.median():>7.2f}"
              f"  p25={s.quantile(0.25):>7.2f}  p75={s.quantile(0.75):>7.2f}  pct_nan={merged[col].isna().mean()*100:.1f}%")

    # ---------------------------------------------------------------------------
    # Point-biserial correlations
    # ---------------------------------------------------------------------------
    outcomes  = ["bounce_30m", "bounce_60m", "eod_held"]
    feat_cols = [
        "iv_0dte_call_wall",
        "iv_next_call_wall",
        "iv_spread_wall",
        "n_expiries_iv_wall",
        "iv_slope_wall",
        "iv_0dte_vs_atm",
        "iv_smile_residual",
    ]

    print("\n=== Point-biserial r vs outcomes ===\n")
    hdr = f"  {'Feature':<30} {'r(b30)':>8} {'r(b60)':>8} {'r(eod)':>8}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for col in feat_cols:
        if col not in merged.columns:
            continue
        x = merged[col].dropna()
        rows_ok = merged.loc[x.index]
        rs = []
        for out in outcomes:
            y = rows_ok[out].dropna()
            common = x.loc[y.index]
            yc = y.loc[common.index]
            if len(common) < 20:
                rs.append(float("nan"))
                continue
            r, _ = pointbiserialr(yc.astype(int), common)
            rs.append(r)
        print(f"  {col:<30} {rs[0]:>+8.3f} {rs[1]:>+8.3f} {rs[2]:>+8.3f}")

    # ---------------------------------------------------------------------------
    # iv_spread_wall quartile breakdown
    # ---------------------------------------------------------------------------
    for outcome in ["bounce_30m", "eod_held"]:
        print(f"\n=== IV spread (next − 0DTE) at wall strike — quartile vs {outcome} ===\n")
        col = "iv_spread_wall"
        valid = merged[merged[col].notna()].copy()
        valid[f"{col}_q"] = pd.qcut(valid[col], q=4, duplicates="drop")
        print(f"  {'Quartile':<28} {'N':>8} {f'{outcome} rate':>14} {'Avg spread':>12}")
        for q, grp in valid.groupby(f"{col}_q", observed=True):
            print(f"  {str(q):<28} {len(grp):>8,} {grp[outcome].mean()*100:>13.1f}%"
                  f" {grp[col].mean():>12.2f}")

    # ---------------------------------------------------------------------------
    # iv_0dte_vs_atm quartile breakdown (is wall IV elevated vs ATM?)
    # ---------------------------------------------------------------------------
    for outcome in ["bounce_30m", "eod_held"]:
        print(f"\n=== Wall 0DTE IV / ATM IV ratio — quartile vs {outcome} ===\n")
        col = "iv_0dte_vs_atm"
        valid = merged[merged[col].notna() & np.isfinite(merged[col])].copy()
        valid[f"{col}_q"] = pd.qcut(valid[col], q=4, duplicates="drop")
        print(f"  {'Quartile':<28} {'N':>8} {f'{outcome} rate':>14} {'Avg ratio':>12}")
        for q, grp in valid.groupby(f"{col}_q", observed=True):
            print(f"  {str(q):<28} {len(grp):>8,} {grp[outcome].mean()*100:>13.1f}%"
                  f" {grp[col].mean():>12.3f}")

    # ---------------------------------------------------------------------------
    # Number of expiries with IV at wall strike
    # ---------------------------------------------------------------------------
    print(f"\n=== # expiries with IV data at wall strike vs outcomes ===\n")
    col = "n_expiries_iv_wall"
    print(f"  {'# expiries':>12} {'N':>8} {'bounce_30m':>12} {'bounce_60m':>12} {'eod_held':>10}")
    for n, grp in merged.groupby(col):
        if len(grp) < 50:
            continue
        print(f"  {int(n):>12} {len(grp):>8,}"
              f" {grp['bounce_30m'].mean()*100:>11.1f}%"
              f" {grp['bounce_60m'].mean()*100:>11.1f}%"
              f" {grp['eod_held'].mean()*100:>9.1f}%")

    # ---------------------------------------------------------------------------
    # iv_smile_residual: same-day smile-adjusted IV elevation at wall strike
    # ---------------------------------------------------------------------------
    for outcome in ["bounce_30m", "eod_held"]:
        print(f"\n=== Wall IV smile residual (smile-adjusted elevation) — quartile vs {outcome} ===\n")
        col = "iv_smile_residual"
        valid = merged[merged[col].notna() & np.isfinite(merged[col])].copy()
        valid[f"{col}_q"] = pd.qcut(valid[col], q=4, duplicates="drop")
        print(f"  {'Quartile':<30} {'N':>8} {f'{outcome} rate':>14} {'Avg residual':>14}")
        for q, grp in valid.groupby(f"{col}_q", observed=True):
            print(f"  {str(q):<30} {len(grp):>8,} {grp[outcome].mean()*100:>13.1f}%"
                  f" {grp[col].mean():>14.2f}")

    # ---------------------------------------------------------------------------
    # iv_spread sign: positive = next-expiry priced higher than 0DTE at wall
    # ---------------------------------------------------------------------------
    print(f"\n=== IV spread sign (next-expiry vs 0DTE at wall strike) ===\n")
    valid = merged[merged["iv_spread_wall"].notna()].copy()
    pos_mask = valid["iv_spread_wall"] > 0
    neg_mask = valid["iv_spread_wall"] <= 0
    for label, mask in [("Spread > 0 (next IV > 0DTE IV)", pos_mask),
                        ("Spread ≤ 0 (next IV ≤ 0DTE IV)", neg_mask)]:
        grp = valid[mask]
        if len(grp) == 0:
            continue
        print(f"  {label:<40} N={len(grp):,}  b30={grp['bounce_30m'].mean()*100:.1f}%"
              f"  b60={grp['bounce_60m'].mean()*100:.1f}%  eod={grp['eod_held'].mean()*100:.1f}%"
              f"  avg_spread={grp['iv_spread_wall'].mean():.2f}")


if __name__ == "__main__":
    main()
