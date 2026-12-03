"""Phase 9, Item 2 (revised) — Surrounding Positive GEX Zone Study.

Revised hypothesis: a call wall surrounded by high positive net GEX in a ±10pt
band is structurally firmer. Multiple nearby strikes with positive net GEX means
dealers are hedging long gamma across a zone — the market has to absorb distributed
buying pressure, not just the single wall strike.

Measure: sum of POSITIVE net GEX in ±W pts around the call wall (W = 5, 10, 25).
Compare against bounce_30m, bounce_60m, eod_held outcomes for call wall tested events.

Also test the complementary: negative net GEX in the same window (opposing put pressure).
And compare against the existing gex_at_wall_strike baseline from Phase 3.

Output: summary tables to stdout + out/gex_walls/surrounding_gex.csv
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
from calc.gex import net_gex_by_strike
from util.minio import get_duckdb_conn, option_parquet_uris

TZ       = ZoneInfo("America/New_York")
PROVIDER = "schwab"
OUT_DIR  = Path("out/gex_walls")

MASTER_CSV = OUT_DIR / "master_features.csv"
WINDOWS    = [5, 10, 15, 25]   # ±pts around call wall


# ---------------------------------------------------------------------------
# Load master features — tested call wall events, raw method only
# ---------------------------------------------------------------------------

def load_master() -> pd.DataFrame:
    df = pd.read_csv(MASTER_CSV)
    df["date"] = pd.to_datetime(df["date"]).dt.date
    # Focus: raw call wall, tested events only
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
               gamma, open_interest, underlying_price
        FROM read_parquet('{uri}', union_by_name=true)
        WHERE gamma IS NOT NULL AND open_interest IS NOT NULL
          AND gamma > 0 AND open_interest > 0
    """).fetchdf()
    if df.empty:
        return None

    df["sampled_at"]       = pd.to_datetime(df["sampled_at"], utc=True).dt.tz_convert("America/New_York")
    df["expiration_date"]  = pd.to_datetime(df["expiration_date"]).dt.date
    df["strike"]           = pd.to_numeric(df["strike"], errors="coerce")
    df["gamma"]            = pd.to_numeric(df["gamma"], errors="coerce")
    df["open_interest"]    = pd.to_numeric(df["open_interest"], errors="coerce")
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
# Compute surrounding GEX features for one (chain, spot, wall_level)
# ---------------------------------------------------------------------------

def surrounding_gex_features(chain: pd.DataFrame, spot: float, wall_level: float) -> dict:
    net = net_gex_by_strike(chain, spot, strike_range=400)
    if net.empty:
        return {}

    result = {}
    for w in WINDOWS:
        band = net[net["strike"].between(wall_level - w, wall_level + w)]
        pos_gex = float(band[band["net_gex"] > 0]["net_gex"].sum()) if not band.empty else 0.0
        neg_gex = float(band[band["net_gex"] < 0]["net_gex"].sum()) if not band.empty else 0.0
        net_sum = float(band["net_gex"].sum()) if not band.empty else 0.0
        n_pos_strikes = int((band["net_gex"] > 0).sum()) if not band.empty else 0
        result[f"pos_gex_w{w}"]      = pos_gex
        result[f"neg_gex_w{w}"]      = neg_gex
        result[f"net_gex_w{w}"]      = net_sum
        result[f"n_pos_strikes_w{w}"] = n_pos_strikes
    return result


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading master features ...")
    master = load_master()

    # One GEX structure per trading day (wall_level per day from master)
    dates_walls = (
        master.groupby("date")["wall_level"]
        .first()   # all tested events on same day share the same opening wall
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

        feats = surrounding_gex_features(chain, spot, wall_level)
        if feats:
            day_feats[trade_date] = feats

    con.close()
    print(f"  Built GEX features for {len(day_feats)} days\n")

    # Merge features onto master events
    feat_df = pd.DataFrame.from_dict(day_feats, orient="index").reset_index()
    feat_df = feat_df.rename(columns={"index": "date"})
    feat_df["date"] = pd.to_datetime(feat_df["date"]).dt.date

    merged = master.merge(feat_df, on="date", how="inner")
    print(f"  Merged events: {len(merged):,} (of {len(master):,})\n")

    # Save
    out_csv = OUT_DIR / "surrounding_gex.csv"
    merged.to_csv(out_csv, index=False)
    print(f"Saved → {out_csv}\n")

    # ---------------------------------------------------------------------------
    # Point-biserial correlations — all surrounding GEX features vs outcomes
    # ---------------------------------------------------------------------------
    outcomes = ["bounce_30m", "bounce_60m", "eod_held"]
    feat_cols = (
        [f"pos_gex_w{w}" for w in WINDOWS]
        + [f"neg_gex_w{w}" for w in WINDOWS]
        + [f"net_gex_w{w}" for w in WINDOWS]
        + [f"n_pos_strikes_w{w}" for w in WINDOWS]
        + ["gex_at_wall_strike"]   # Phase 3 baseline
    )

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
    # Quartile breakdown: pos_gex_w10 vs bounce_30m and eod_held
    # ---------------------------------------------------------------------------
    for outcome in ["bounce_30m", "eod_held"]:
        print(f"\n=== Positive GEX ±10pt zone quartile vs {outcome} ===\n")
        col = "pos_gex_w10"
        merged[f"{col}_q"] = pd.qcut(merged[col], q=4,
                                     labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"],
                                     duplicates="drop")
        print(f"  {'Quartile':<15} {'N':>8} {f'{outcome} rate':>14} {'Avg pos_gex_w10 (B)':>22}")
        for q, grp in merged.groupby(f"{col}_q", observed=True):
            print(f"  {str(q):<15} {len(grp):>8,} {grp[outcome].mean()*100:>13.1f}%"
                  f" {grp[col].mean()/1e9:>22.2f}")

    # Count of positive-GEX strikes by window size
    for w in [10, 15]:
        col = f"n_pos_strikes_w{w}"
        max_strikes = (w // 5) * 2 + 1
        print(f"\n=== # Positive-GEX Strikes in ±{w}pt Zone (max {max_strikes}) vs outcomes ===\n")
        print(f"  {'# strikes':>10} {'N':>8} {'bounce_30m':>12} {'bounce_60m':>12} {'eod_held':>10}")
        for n_s, grp in merged.groupby(col):
            if len(grp) < 50:
                continue
            print(f"  {int(n_s):>10} {len(grp):>8,}"
                  f" {grp['bounce_30m'].mean()*100:>11.1f}%"
                  f" {grp['bounce_60m'].mean()*100:>11.1f}%"
                  f" {grp['eod_held'].mean()*100:>9.1f}%")


if __name__ == "__main__":
    main()
