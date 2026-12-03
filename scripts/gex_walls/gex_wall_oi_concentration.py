"""Phase 9, Item 5 — Aggregate OI Concentration at Wall Strike.

Hypothesis: high total open interest (calls + puts) at the wall strike creates
bilateral hedging pressure. Even if call GEX dominates, large put OI at the same
strike means put dealers also hedge there, reinforcing the level as a contested
price point that is harder to break.

Measures (all from bucket 0 chain, summed across all expirations at the wall strike):
  total_oi_at_wall      — sum of call + put OI at wall strike (all expiries)
  call_oi_at_wall       — call OI at wall strike (all expiries)
  put_oi_at_wall        — put OI at wall strike (all expiries)
  call_put_oi_ratio     — call_oi / put_oi at wall strike
  oi_concentration_pct  — total_oi_at_wall / total_oi_in_chain (how dominant the wall strike is)

Compare against bounce_30m, bounce_60m, eod_held for tested raw call wall events.
Quartile breakdown on total_oi_at_wall and oi_concentration_pct.

Output: summary tables to stdout + out/gex_walls/oi_concentration.csv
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
# Bucket 0 chain loading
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
               open_interest
        FROM read_parquet('{uri}', union_by_name=true)
        WHERE open_interest IS NOT NULL AND open_interest > 0
    """).fetchdf()
    if df.empty:
        return None

    df["sampled_at"]      = pd.to_datetime(df["sampled_at"], utc=True).dt.tz_convert("America/New_York")
    df["expiration_date"] = pd.to_datetime(df["expiration_date"]).dt.date
    df["strike"]          = pd.to_numeric(df["strike"], errors="coerce")
    df["open_interest"]   = pd.to_numeric(df["open_interest"], errors="coerce")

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
# Compute OI features at the wall strike
# ---------------------------------------------------------------------------

def oi_features_at_wall(chain: pd.DataFrame, wall_level: float, trade_date) -> dict:
    """Sum OI at the wall strike across all expirations and contract types.

    Also splits 0DTE (expiration_date == trade_date) vs multi-expiry OI.
    """
    at_wall = chain[chain["strike"].between(wall_level - 1, wall_level + 1)]

    ct = at_wall["contract_type"].str.upper()
    call_oi = float(at_wall[ct == "CALL"]["open_interest"].sum())
    put_oi  = float(at_wall[ct == "PUT"]["open_interest"].sum())
    total_oi_at_wall = call_oi + put_oi

    # 0DTE only (expiry = trade_date)
    at_wall_0dte = at_wall[at_wall["expiration_date"] == trade_date]
    ct0 = at_wall_0dte["contract_type"].str.upper()
    call_oi_0dte = float(at_wall_0dte[ct0 == "CALL"]["open_interest"].sum())
    put_oi_0dte  = float(at_wall_0dte[ct0 == "PUT"]["open_interest"].sum())
    total_oi_0dte = call_oi_0dte + put_oi_0dte

    # Multi-expiry (everything except 0DTE)
    at_wall_multi = at_wall[at_wall["expiration_date"] != trade_date]
    ct_m = at_wall_multi["contract_type"].str.upper()
    call_oi_multi = float(at_wall_multi[ct_m == "CALL"]["open_interest"].sum())
    put_oi_multi  = float(at_wall_multi[ct_m == "PUT"]["open_interest"].sum())
    total_oi_multi = call_oi_multi + put_oi_multi

    # Fraction of wall OI that is 0DTE
    oi_0dte_frac = total_oi_0dte / total_oi_at_wall if total_oi_at_wall > 0 else 0.0

    # Total OI across entire chain (all strikes, all expiries, all types)
    total_chain_oi = float(chain["open_interest"].sum())

    oi_concentration_pct = total_oi_at_wall / total_chain_oi if total_chain_oi > 0 else 0.0
    call_put_ratio = call_oi / put_oi if put_oi > 0 else float("nan")

    return {
        "total_oi_at_wall":     total_oi_at_wall,
        "call_oi_at_wall":      call_oi,
        "put_oi_at_wall":       put_oi,
        "call_put_oi_ratio":    call_put_ratio,
        "oi_concentration_pct": oi_concentration_pct,
        "total_chain_oi":       total_chain_oi,
        # 0DTE split
        "total_oi_0dte":        total_oi_0dte,
        "call_oi_0dte":         call_oi_0dte,
        "put_oi_0dte":          put_oi_0dte,
        "total_oi_multi":       total_oi_multi,
        "oi_0dte_frac":         oi_0dte_frac,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading master features ...")
    master = load_master()

    # One OI structure per trading day (wall_level per day from master)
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

        feats = oi_features_at_wall(chain, wall_level, trade_date)
        if feats:
            day_feats[trade_date] = feats

    con.close()
    print(f"  Built OI features for {len(day_feats)} days\n")

    feat_df = pd.DataFrame.from_dict(day_feats, orient="index").reset_index()
    feat_df = feat_df.rename(columns={"index": "date"})
    feat_df["date"] = pd.to_datetime(feat_df["date"]).dt.date

    merged = master.merge(feat_df, on="date", how="inner")
    print(f"  Merged events: {len(merged):,} (of {len(master):,})\n")

    out_csv = OUT_DIR / "oi_concentration.csv"
    merged.to_csv(out_csv, index=False)
    print(f"Saved → {out_csv}\n")

    # ---------------------------------------------------------------------------
    # Point-biserial correlations
    # ---------------------------------------------------------------------------
    outcomes   = ["bounce_30m", "bounce_60m", "eod_held"]
    feat_cols  = [
        "total_oi_at_wall",
        "call_oi_at_wall",
        "put_oi_at_wall",
        "call_put_oi_ratio",
        "oi_concentration_pct",
        "total_oi_0dte",
        "call_oi_0dte",
        "put_oi_0dte",
        "total_oi_multi",
        "oi_0dte_frac",
    ]

    print("=== Point-biserial r vs outcomes ===\n")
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
    # Quartile breakdown: total_oi_at_wall
    # ---------------------------------------------------------------------------
    for outcome in ["bounce_30m", "eod_held"]:
        print(f"\n=== Total OI at Wall Strike — quartile vs {outcome} ===\n")
        col = "total_oi_at_wall"
        merged[f"{col}_q"] = pd.qcut(merged[col], q=4, duplicates="drop")
        print(f"  {'Quartile':<15} {'N':>8} {f'{outcome} rate':>14} {'Avg total_oi (K)':>18}")
        for q, grp in merged.groupby(f"{col}_q", observed=True):
            print(f"  {str(q):<15} {len(grp):>8,} {grp[outcome].mean()*100:>13.1f}%"
                  f" {grp[col].mean()/1e3:>18.0f}")

    # ---------------------------------------------------------------------------
    # Quartile breakdown: oi_concentration_pct
    # ---------------------------------------------------------------------------
    for outcome in ["bounce_30m", "eod_held"]:
        print(f"\n=== OI Concentration % at Wall Strike — quartile vs {outcome} ===\n")
        col = "oi_concentration_pct"
        merged[f"{col}_q"] = pd.qcut(merged[col], q=4, duplicates="drop")
        print(f"  {'Quartile':<15} {'N':>8} {f'{outcome} rate':>14} {'Avg conc%':>12}")
        for q, grp in merged.groupby(f"{col}_q", observed=True):
            print(f"  {str(q):<15} {len(grp):>8,} {grp[outcome].mean()*100:>13.1f}%"
                  f" {grp[col].mean()*100:>11.2f}%")

    # ---------------------------------------------------------------------------
    # Call/put OI ratio quintile breakdown
    # ---------------------------------------------------------------------------
    print(f"\n=== Call/Put OI Ratio at Wall Strike — quintile vs outcomes ===\n")
    col = "call_put_oi_ratio"
    valid = merged[merged[col].notna() & np.isfinite(merged[col])].copy()
    valid[f"{col}_q"] = pd.qcut(valid[col], q=5, duplicates="drop")
    print(f"  {'Quintile':<15} {'N':>8} {'bounce_30m':>12} {'bounce_60m':>12} {'eod_held':>10} {'Avg ratio':>10}")
    for q, grp in valid.groupby(f"{col}_q", observed=True):
        print(f"  {str(q):<15} {len(grp):>8,}"
              f" {grp['bounce_30m'].mean()*100:>11.1f}%"
              f" {grp['bounce_60m'].mean()*100:>11.1f}%"
              f" {grp['eod_held'].mean()*100:>9.1f}%"
              f" {grp[col].mean():>10.2f}")

    # ---------------------------------------------------------------------------
    # Total OI at wall vs VIX interaction (high OI + low VIX = best setup?)
    # ---------------------------------------------------------------------------
    print(f"\n=== Total OI at Wall × VIX interaction ===\n")
    oi_med = merged["total_oi_at_wall"].median()
    vix_med = merged["vix_open"].median() if "vix_open" in merged.columns else None

    if vix_med is not None:
        bins = [
            ("High OI + Low VIX",  (merged["total_oi_at_wall"] >= oi_med) & (merged["vix_open"] <= vix_med)),
            ("High OI + High VIX", (merged["total_oi_at_wall"] >= oi_med) & (merged["vix_open"] > vix_med)),
            ("Low OI  + Low VIX",  (merged["total_oi_at_wall"] < oi_med)  & (merged["vix_open"] <= vix_med)),
            ("Low OI  + High VIX", (merged["total_oi_at_wall"] < oi_med)  & (merged["vix_open"] > vix_med)),
        ]
        print(f"  OI median: {oi_med/1e3:.0f}K  |  VIX median: {vix_med:.1f}")
        print(f"  {'Bucket':<25} {'N':>8} {'bounce_30m':>12} {'bounce_60m':>12} {'eod_held':>10}")
        for label, mask in bins:
            grp = merged[mask]
            if len(grp) == 0:
                continue
            print(f"  {label:<25} {len(grp):>8,}"
                  f" {grp['bounce_30m'].mean()*100:>11.1f}%"
                  f" {grp['bounce_60m'].mean()*100:>11.1f}%"
                  f" {grp['eod_held'].mean()*100:>9.1f}%")
    else:
        print("  vix_open not in merged — skipping VIX interaction")

    # ---------------------------------------------------------------------------
    # 0DTE vs multi-expiry OI breakdown
    # ---------------------------------------------------------------------------
    print(f"\n=== 0DTE share of wall OI ===\n")
    print(f"  Avg 0DTE fraction of wall OI:   {merged['oi_0dte_frac'].mean()*100:.1f}%")
    print(f"  Median 0DTE fraction:           {merged['oi_0dte_frac'].median()*100:.1f}%")
    print(f"  Days with 0DTE OI at wall > 0:  {(merged['total_oi_0dte'] > 0).mean()*100:.1f}%")
    print()

    # Quartile breakdown: 0DTE OI at wall
    for outcome in ["bounce_30m", "eod_held"]:
        print(f"\n=== 0DTE OI at Wall — quartile vs {outcome} ===\n")
        col = "total_oi_0dte"
        # Many events may have zero 0DTE OI — split zero vs non-zero first
        zero_mask    = merged[col] == 0
        nonzero      = merged[~zero_mask].copy()
        zero_grp     = merged[zero_mask]
        print(f"  {'Bucket':<25} {'N':>8} {f'{outcome} rate':>14} {'Avg 0DTE OI (K)':>18}")
        if len(zero_grp) > 0:
            print(f"  {'Zero 0DTE OI':<25} {len(zero_grp):>8,} {zero_grp[outcome].mean()*100:>13.1f}%"
                  f" {'0':>18}")
        if len(nonzero) > 10:
            nonzero[f"{col}_q"] = pd.qcut(nonzero[col], q=4, duplicates="drop")
            for q, grp in nonzero.groupby(f"{col}_q", observed=True):
                print(f"  {str(q):<25} {len(grp):>8,} {grp[outcome].mean()*100:>13.1f}%"
                      f" {grp[col].mean()/1e3:>18.0f}")

    # 0DTE fraction quartile vs outcomes
    print(f"\n=== 0DTE fraction of wall OI — quartile vs outcomes ===\n")
    col = "oi_0dte_frac"
    merged[f"{col}_q"] = pd.qcut(merged[col], q=4, duplicates="drop")
    print(f"  {'Quartile':<25} {'N':>8} {'bounce_30m':>12} {'bounce_60m':>12} {'eod_held':>10} {'Avg 0dte%':>10}")
    for q, grp in merged.groupby(f"{col}_q", observed=True):
        print(f"  {str(q):<25} {len(grp):>8,}"
              f" {grp['bounce_30m'].mean()*100:>11.1f}%"
              f" {grp['bounce_60m'].mean()*100:>11.1f}%"
              f" {grp['eod_held'].mean()*100:>9.1f}%"
              f" {grp[col].mean()*100:>9.1f}%")

    # 0DTE vs multi-expiry: which drives the wall OI signal?
    print(f"\n=== 0DTE OI vs multi-expiry OI at wall — which matters? ===\n")
    oi0_med    = merged["total_oi_0dte"].median()
    oim_med    = merged["total_oi_multi"].median()
    bins2 = [
        ("High 0DTE + High multi", (merged["total_oi_0dte"] >= oi0_med) & (merged["total_oi_multi"] >= oim_med)),
        ("High 0DTE + Low multi",  (merged["total_oi_0dte"] >= oi0_med) & (merged["total_oi_multi"] < oim_med)),
        ("Low 0DTE  + High multi", (merged["total_oi_0dte"] < oi0_med)  & (merged["total_oi_multi"] >= oim_med)),
        ("Low 0DTE  + Low multi",  (merged["total_oi_0dte"] < oi0_med)  & (merged["total_oi_multi"] < oim_med)),
    ]
    print(f"  0DTE median: {oi0_med/1e3:.0f}K  |  Multi-expiry median: {oim_med/1e3:.0f}K")
    print(f"  {'Bucket':<30} {'N':>8} {'bounce_30m':>12} {'bounce_60m':>12} {'eod_held':>10}")
    for label, mask in bins2:
        grp = merged[mask]
        if len(grp) == 0:
            continue
        print(f"  {label:<30} {len(grp):>8,}"
              f" {grp['bounce_30m'].mean()*100:>11.1f}%"
              f" {grp['bounce_60m'].mean()*100:>11.1f}%"
              f" {grp['eod_held'].mean()*100:>9.1f}%")


if __name__ == "__main__":
    main()
