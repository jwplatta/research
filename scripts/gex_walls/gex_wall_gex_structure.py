"""Phase 9, Item 2 — Net GEX Magnitude at and Near the Call Wall.

Hypothesis: a wall with high net GEX concentrated at a single strike (narrow spike)
is structurally firmer than one spread across neighboring strikes. Also: nearby
opposing (put) GEX reduces effective call wall strength.

Method:
  - Load bucket 0 chain per day (same logic as gex_wall_stability.py)
  - Compute net_gex_by_strike() for ±50pt window around the call wall
  - Measure four structural features:
      gex_at_wall        — net GEX at the wall strike itself
      gex_window_sum     — sum of net GEX in ±25pt window around wall
      gex_concentration  — gex_at_wall / sum(|net_gex| in window) — how spiked vs spread
      neg_gex_near_wall  — sum of NEGATIVE net GEX in ±25pt window (opposing put pressure)
  - Outcome: did the call wall move ≥25pts during the day?
  - Compare feature distributions: wall-held vs wall-moved days
  - Also: stratify by IV tertile

Output: out/gex_walls/gex_structure_analysis.csv + summary to stdout
"""

import sys
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, "src")
from calc.gex import net_gex_by_strike, find_raw_wall_strikes
from util.minio import get_duckdb_conn, option_parquet_uris

TZ       = ZoneInfo("America/New_York")
PROVIDER = "schwab"
OUT_DIR  = Path("out/gex_walls")

STABILITY_CSV = OUT_DIR / "wall_stability_30min.csv"

START_DATE = date(2025, 12, 1)
END_DATE   = date(2026, 8, 31)

WINDOW_PTS = 25    # ±pts around call wall for GEX structure
MOVE_THRESH = 25   # pts: meaningful call wall move


# ---------------------------------------------------------------------------
# Load stability CSV for outcomes
# ---------------------------------------------------------------------------

def load_stability() -> pd.DataFrame:
    df = pd.read_csv(STABILITY_CSV)
    df["sample_datetime"] = pd.to_datetime(df["sample_datetime"], utc=True)
    df["date"] = df["sample_datetime"].dt.date

    # Per-day: opening call wall (bucket 0), any move ≥25pts, opening atm_iv
    day_rows = []
    for d, grp in df.groupby("date"):
        grp = grp.sort_values("bucket_num")
        b0 = grp[grp["bucket_num"] == 0]
        if b0.empty:
            continue
        opening_wall = float(b0.iloc[0]["call_wall"]) if not pd.isna(b0.iloc[0]["call_wall"]) else None
        if opening_wall is None:
            continue
        any_move = grp["call_wall"].dropna().apply(
            lambda w: abs(w - opening_wall) >= MOVE_THRESH
        ).any()
        opening_iv = float(b0.iloc[0]["atm_iv"]) if "atm_iv" in b0.columns else None
        day_rows.append({
            "date":          d,
            "opening_wall":  opening_wall,
            "wall_moved":    bool(any_move),
            "opening_atm_iv": opening_iv,
        })
    return pd.DataFrame(day_rows)


# ---------------------------------------------------------------------------
# Bucket 0 chain loading (mirrors gex_wall_stability.py)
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

    # Latest snapshot per expiry
    latest = window.groupby("expiration_date")["sampled_at"].max().reset_index()
    latest = latest.rename(columns={"sampled_at": "latest_snap"})
    merged = window.merge(latest, on="expiration_date")
    chain  = merged[merged["sampled_at"] == merged["latest_snap"]].drop(columns=["latest_snap"])
    return chain if not chain.empty else None


# ---------------------------------------------------------------------------
# GEX structure features
# ---------------------------------------------------------------------------

def gex_structure(chain: pd.DataFrame, spot: float, call_wall: float) -> dict:
    """Compute net GEX structural features around the call wall."""
    net = net_gex_by_strike(chain, spot, strike_range=400)
    if net.empty:
        return {}

    # At wall strike (exact match within 1pt)
    at_wall = net[net["strike"].between(call_wall - 1, call_wall + 1)]
    gex_at_wall = float(at_wall["net_gex"].sum()) if not at_wall.empty else 0.0

    # ±WINDOW_PTS window
    window = net[net["strike"].between(call_wall - WINDOW_PTS, call_wall + WINDOW_PTS)]

    gex_window_sum = float(window["net_gex"].sum()) if not window.empty else 0.0
    gex_window_abs = float(window["net_gex"].abs().sum()) if not window.empty else 0.0

    # Concentration: how much of window GEX is at the wall strike vs spread across neighbors
    if gex_window_abs > 0:
        gex_concentration = abs(gex_at_wall) / gex_window_abs
    else:
        gex_concentration = 0.0

    # Opposing (negative) GEX in window — put sellers pushing against the call wall
    neg_in_window = window[window["net_gex"] < 0]["net_gex"].sum()
    neg_gex_near_wall = float(neg_in_window) if not window.empty else 0.0

    # Count of strikes with |net_gex| > 10% of gex_at_wall — spread measure
    threshold_10pct = abs(gex_at_wall) * 0.1
    n_competing = int((window["net_gex"].abs() > threshold_10pct).sum()) if gex_window_abs > 0 else 0

    return {
        "gex_at_wall":       gex_at_wall,
        "gex_window_sum":    gex_window_sum,
        "gex_window_abs":    gex_window_abs,
        "gex_concentration": gex_concentration,
        "neg_gex_near_wall": neg_gex_near_wall,
        "n_competing_strikes": n_competing,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading stability outcomes ...")
    outcomes = load_stability()
    print(f"  {len(outcomes)} days with bucket 0 data")
    print(f"  Wall moved ≥{MOVE_THRESH}pts: {outcomes['wall_moved'].sum()} "
          f"({outcomes['wall_moved'].mean()*100:.1f}%)")
    print(f"  Wall held: {(~outcomes['wall_moved']).sum()}\n")

    con = get_duckdb_conn()
    rows = []

    for _, row in tqdm(outcomes.iterrows(), total=len(outcomes), desc="GEX structure"):
        trade_date = row["date"]
        opening_wall = row["opening_wall"]
        wall_moved = row["wall_moved"]

        chain = load_bucket0_chain(con, trade_date)
        if chain is None:
            continue

        spot = float(chain["underlying_price"].dropna().median())
        if pd.isna(spot) or spot <= 0:
            continue

        feats = gex_structure(chain, spot, opening_wall)
        if not feats:
            continue

        rows.append({
            "date":           trade_date,
            "spot":           round(spot, 1),
            "opening_wall":   opening_wall,
            "wall_moved":     wall_moved,
            "opening_atm_iv": row["opening_atm_iv"],
            **feats,
        })

    con.close()

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "gex_structure_analysis.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved → {out_csv}  ({len(df)} rows)\n")

    # ---------------------------------------------------------------------------
    # Summary stats: held vs moved
    # ---------------------------------------------------------------------------
    held  = df[~df["wall_moved"]]
    moved = df[df["wall_moved"]]
    print(f"=== GEX Structure: Held ({len(held)} days) vs Moved ({len(moved)} days) ===\n")

    features = [
        ("gex_at_wall",         "Net GEX at wall strike (B)",     1e9),
        ("gex_window_sum",      f"Net GEX sum ±{WINDOW_PTS}pt window (B)", 1e9),
        ("gex_window_abs",      f"|Net GEX| sum ±{WINDOW_PTS}pt window (B)", 1e9),
        ("gex_concentration",   "GEX concentration (at_wall / window_abs)", 1.0),
        ("neg_gex_near_wall",   f"Negative GEX in ±{WINDOW_PTS}pt window (B)", 1e9),
        ("n_competing_strikes", "# competing strikes in window", 1.0),
    ]

    hdr = f"  {'Feature':<45} {'Held mean':>12} {'Moved mean':>12} {'Diff':>10} {'Held med':>10} {'Moved med':>10}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for col, label, scale in features:
        h_mean = held[col].mean() / scale
        m_mean = moved[col].mean() / scale
        h_med  = held[col].median() / scale
        m_med  = moved[col].median() / scale
        diff   = m_mean - h_mean
        fmt = ".3f" if scale == 1.0 else ".2f"
        print(f"  {label:<45} {h_mean:>12.{fmt[1]}f} {m_mean:>12.{fmt[1]}f} {diff:>+10.{fmt[1]}f}"
              f" {h_med:>10.{fmt[1]}f} {m_med:>10.{fmt[1]}f}")

    # ---------------------------------------------------------------------------
    # Concentration quartile breakdown
    # ---------------------------------------------------------------------------
    print(f"\n=== Wall Move Rate by GEX Concentration Quartile ===\n")
    df["conc_q"] = pd.qcut(df["gex_concentration"], q=4,
                            labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    print(f"  {'Quartile':<15} {'N':>5} {'% wall moved':>14} {'Avg conc':>10} {'Avg gex_at_wall (B)':>22}")
    for q, grp in df.groupby("conc_q", observed=False):
        print(f"  {str(q):<15} {len(grp):>5} {grp['wall_moved'].mean()*100:>13.1f}%"
              f" {grp['gex_concentration'].mean():>10.3f}"
              f" {grp['gex_at_wall'].mean()/1e9:>22.2f}")

    # ---------------------------------------------------------------------------
    # GEX at wall quartile breakdown
    # ---------------------------------------------------------------------------
    print(f"\n=== Wall Move Rate by GEX at Wall Quartile ===\n")
    df["gex_q"] = pd.qcut(df["gex_at_wall"], q=4,
                           labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    print(f"  {'Quartile':<15} {'N':>5} {'% wall moved':>14} {'Avg gex_at_wall (B)':>22}")
    for q, grp in df.groupby("gex_q", observed=False):
        print(f"  {str(q):<15} {len(grp):>5} {grp['wall_moved'].mean()*100:>13.1f}%"
              f" {grp['gex_at_wall'].mean()/1e9:>22.2f}")

    # ---------------------------------------------------------------------------
    # Negative GEX near wall quartile
    # ---------------------------------------------------------------------------
    print(f"\n=== Wall Move Rate by Opposing (Negative) GEX Near Wall ===\n")
    # Many days have zero negative GEX near wall — use binary split instead
    df["has_neg_gex"] = df["neg_gex_near_wall"] < 0
    bins_neg = [
        ("Zero opp. GEX",   ~df["has_neg_gex"]),
        ("Some opp. GEX",   df["has_neg_gex"] & (df["neg_gex_near_wall"] >= df["neg_gex_near_wall"].quantile(0.5))),
        ("High opp. GEX",   df["has_neg_gex"] & (df["neg_gex_near_wall"] < df["neg_gex_near_wall"].quantile(0.5))),
    ]
    print(f"  {'Bucket':<25} {'N':>5} {'% wall moved':>14} {'Avg neg GEX (B)':>18}")
    for label, mask in bins_neg:
        grp = df[mask]
        if len(grp) == 0:
            continue
        print(f"  {label:<25} {len(grp):>5} {grp['wall_moved'].mean()*100:>13.1f}%"
              f" {grp['neg_gex_near_wall'].mean()/1e9:>18.2f}")

    # Point-biserial correlations
    from scipy.stats import pointbiserialr
    print(f"\n=== Point-biserial correlation vs wall_moved (p-values) ===\n")
    for col, label, scale in features:
        r, p = pointbiserialr(df["wall_moved"].astype(int), df[col])
        print(f"  {label:<45}  r = {r:>+.3f}  p = {p:.4f}")


if __name__ == "__main__":
    main()
