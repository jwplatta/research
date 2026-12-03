"""GEX call/put wall stability analysis — 30-minute buckets.

For each 30-min RTH bucket, build the aggregate GEX chain by taking the
LATEST snapshot per expiry within that window, then compute call and put walls.

This gives a stable, forward-consistent view of the wall at each point in time
(we always use the most current data available within each bucket, not a single
snapshot that may be minutes stale).

Wall stability classification per day:
  - stable:          call wall never changes across buckets
  - any_change:      at least one bucket-to-bucket change
  - reversion:       A→B→A at any point (wall moved, then returned — test candidate)
  - genuine_move:    wall moves and does NOT return to any prior level for ≥2 consecutive buckets
  - revert_then_hold: A→B→A→B pattern (reverted, then held the new level)

Output:
  out/gex_walls/wall_stability_30min.csv
    sample_datetime, spot, bucket_num, call_wall, put_wall

Stdout: aggregate counts for the markdown note.
"""

import sys
from datetime import date, timedelta, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, "src")
from calc.gex import find_raw_wall_strikes
from util.minio import get_duckdb_conn, option_parquet_uris

TZ       = ZoneInfo("America/New_York")
PROVIDER = "schwab"
OUT_DIR  = Path("out/gex_walls")

START_DATE = date(2025, 12, 1)
END_DATE   = date(2026, 8, 31)

# RTH 30-min buckets: (bucket_num, start_hour, start_min, end_hour, end_min)
# 9:30-16:00 = 13 buckets
BUCKETS = []
t = datetime(2000, 1, 1, 9, 30)
end_t = datetime(2000, 1, 1, 16, 0)
n = 0
while t < end_t:
    nxt = t + timedelta(minutes=30)
    BUCKETS.append((n, t.hour, t.minute, nxt.hour, nxt.minute))
    t = nxt
    n += 1


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_day(con, trade_date: date) -> pd.DataFrame | None:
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
               gamma, open_interest, underlying_price,
               volatility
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
    df["volatility"]       = pd.to_numeric(df["volatility"], errors="coerce")

    rth = df[
        (df["sampled_at"].dt.hour >= 9) & (df["sampled_at"].dt.hour < 16)
        & (df["sampled_at"].dt.date == trade_date)
    ]
    return rth if not rth.empty else None


def bucket_chain(day_df: pd.DataFrame, trade_date: date,
                 bstart_h: int, bstart_m: int, bend_h: int, bend_m: int) -> pd.DataFrame | None:
    """Return the aggregate GEX chain for one 30-min bucket.

    For each expiry, take the latest snapshot within [bstart, bend).
    Then concatenate all expiries into one chain.
    """
    bstart = pd.Timestamp(year=trade_date.year, month=trade_date.month, day=trade_date.day,
                          hour=bstart_h, minute=bstart_m, tzinfo=TZ)
    bend   = pd.Timestamp(year=trade_date.year, month=trade_date.month, day=trade_date.day,
                          hour=bend_h,   minute=bend_m,   tzinfo=TZ)

    window = day_df[(day_df["sampled_at"] >= bstart) & (day_df["sampled_at"] < bend)]
    if window.empty:
        return None

    # Latest sampled_at per expiry
    latest_per_expiry = (
        window.groupby("expiration_date")["sampled_at"].max().reset_index()
        .rename(columns={"sampled_at": "latest_snap"})
    )
    # Merge back to get all rows at that latest snap for each expiry
    merged = window.merge(latest_per_expiry, on="expiration_date")
    chain = merged[merged["sampled_at"] == merged["latest_snap"]].drop(columns=["latest_snap"])
    return chain if not chain.empty else None


# ---------------------------------------------------------------------------
# ATM IV helpers
# ---------------------------------------------------------------------------

def nearest_0dte_snap(day_df: pd.DataFrame, trade_date: date, snap_ts: pd.Timestamp) -> pd.DataFrame:
    """Return the 0DTE subset from the snapshot nearest to snap_ts that has 0DTE data."""
    snaps_with_0dte = (
        day_df[day_df["expiration_date"] == trade_date]
        .dropna(subset=["volatility"])
        .groupby("sampled_at")
        .filter(lambda g: len(g) > 0)
        ["sampled_at"].unique()
    )
    if len(snaps_with_0dte) == 0:
        return pd.DataFrame()
    diffs = [(abs((s - snap_ts).total_seconds()), s) for s in snaps_with_0dte]
    best_ts = min(diffs, key=lambda x: x[0])[1]
    return day_df[(day_df["sampled_at"] == best_ts) & (day_df["expiration_date"] == trade_date)].copy()


def compute_atm_iv(snap0dte: pd.DataFrame, spot: float) -> float | None:
    """ATM IV from 0DTE chain: mean volatility at the nearest-to-ATM strike."""
    s = snap0dte.dropna(subset=["volatility", "strike"])
    s = s[s["volatility"] > 0]
    if s.empty:
        return None
    s = s.copy()
    s["dist"] = (s["strike"] - spot).abs()
    atm = s[s["dist"] == s["dist"].min()]
    return float(atm["volatility"].mean())


# ---------------------------------------------------------------------------
# Wall stability classification
# ---------------------------------------------------------------------------

def classify_day(walls: list[float | None]) -> dict:
    """Classify wall movement pattern for a day's sequence of wall levels.

    walls: list of call_wall values per bucket (None if no data for that bucket).
    Returns dict of boolean flags.
    """
    # Drop leading/trailing Nones, work with non-None consecutive pairs
    valid = [(i, w) for i, w in enumerate(walls) if w is not None]
    if len(valid) < 2:
        return dict(any_change=False, stable=True, reversion=False,
                    genuine_move=False, revert_then_hold=False)

    levels = [w for _, w in valid]

    # Compress to run-length encoded sequence of distinct levels
    rle = [levels[0]]
    for lv in levels[1:]:
        if lv != rle[-1]:
            rle.append(lv)

    any_change      = len(rle) > 1
    stable          = not any_change

    # Reversion: A→B→A anywhere in the sequence
    reversion = False
    for i in range(len(rle) - 2):
        if rle[i] == rle[i + 2]:
            reversion = True
            break

    # Genuine move: ends at a level different from start, with ≥2 consecutive
    # buckets at the final level (not just a single transient tick)
    final_level = rle[-1]
    genuine_move = any_change and (final_level != rle[0])
    # Also require the final level held for ≥2 raw buckets (not just RLE)
    if genuine_move:
        tail = [lv for lv in reversed(levels) if lv == final_level]
        genuine_move = len(tail) >= 2

    # Revert-then-hold: has a reversion AND ends at a level != start
    revert_then_hold = reversion and genuine_move

    return dict(
        any_change=any_change,
        stable=stable,
        reversion=reversion,
        genuine_move=genuine_move,
        revert_then_hold=revert_then_hold,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = get_duckdb_conn()

    all_dates = []
    d = START_DATE
    while d <= END_DATE:
        if d.weekday() < 5:
            all_dates.append(d)
        d += timedelta(days=1)

    rows = []          # for CSV
    day_stats = []     # for classification

    skipped = 0
    for trade_date in tqdm(all_dates, desc="Wall stability"):
        day_df = load_day(con, trade_date)
        if day_df is None:
            skipped += 1
            continue

        day_call_walls = []
        day_put_walls  = []

        for bucket_num, bsh, bsm, beh, bem in BUCKETS:
            chain = bucket_chain(day_df, trade_date, bsh, bsm, beh, bem)
            if chain is None:
                day_call_walls.append(None)
                day_put_walls.append(None)
                continue

            spot = float(chain["underlying_price"].dropna().median())
            if pd.isna(spot) or spot <= 0:
                day_call_walls.append(None)
                day_put_walls.append(None)
                continue

            call_wall, put_wall = find_raw_wall_strikes(chain, spot)
            day_call_walls.append(call_wall)
            day_put_walls.append(put_wall)

            # Bucket representative timestamp = midpoint of bucket window
            bstart = pd.Timestamp(year=trade_date.year, month=trade_date.month, day=trade_date.day,
                                  hour=bsh, minute=bsm, tzinfo=TZ)
            mid_ts = bstart + timedelta(minutes=15)

            # ATM IV from nearest 0DTE snapshot to bucket midpoint
            snap0 = nearest_0dte_snap(day_df, trade_date, mid_ts)
            atm_iv = compute_atm_iv(snap0, spot) if not snap0.empty else None

            rows.append({
                "sample_datetime": mid_ts,
                "spot":            round(spot, 2),
                "bucket_num":      bucket_num,
                "call_wall":       call_wall,
                "put_wall":        put_wall,
                "atm_iv":          round(atm_iv, 4) if atm_iv is not None else None,
            })

        # Classify this day
        cls = classify_day(day_call_walls)
        cls["date"] = trade_date
        # Count distinct call wall levels seen (ignoring None)
        seen = set(w for w in day_call_walls if w is not None)
        cls["n_distinct_levels"] = len(seen)
        # Count bucket-to-bucket changes
        changes = 0
        prev = None
        for w in day_call_walls:
            if w is None:
                continue
            if prev is not None and w != prev:
                changes += 1
            prev = w
        cls["n_changes"] = changes
        day_stats.append(cls)

    con.close()

    # Save CSV
    out_csv = pd.DataFrame(rows)
    csv_path = OUT_DIR / "wall_stability_30min.csv"
    out_csv.to_csv(csv_path, index=False)

    # Aggregate stats
    stats = pd.DataFrame(day_stats)
    n_days = len(stats)

    print(f"\n=== Call Wall Stability — 30-min buckets ===")
    print(f"Training days analyzed: {n_days}  |  Skipped (no data): {skipped}")
    print()
    for col, label in [
        ("stable",          "Stable all day (wall never changed)"),
        ("any_change",      "Any change during day"),
        ("reversion",       "Reversion: A→B→A (test candidate)"),
        ("genuine_move",    "Genuine move: wall moved and held"),
        ("revert_then_hold","Revert-then-hold: A→B→A→B"),
    ]:
        n = stats[col].sum()
        pct = n / n_days * 100
        print(f"  {label:50s} {n:3d} / {n_days}  ({pct:.1f}%)")

    print()
    print(f"  Avg bucket-to-bucket changes per day: {stats['n_changes'].mean():.2f}")
    print(f"  Avg distinct call wall levels per day: {stats['n_distinct_levels'].mean():.2f}")
    print()
    print(f"  Distribution of distinct levels per day:")
    print(stats["n_distinct_levels"].value_counts().sort_index().to_string())
    print()
    print(f"Saved → {csv_path}  ({len(out_csv):,} rows)")


if __name__ == "__main__":
    main()
