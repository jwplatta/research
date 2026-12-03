"""GEX Wall Candidate Stability

For each 30-min bucket in each trading day, compute the top 3 positive-GEX
strikes (call wall candidates) and top 3 negative-GEX strikes (put wall
candidates) from the latest snapshot in that bucket.

Then answer: is the #1 call wall in bucket n one of the top-3 candidates
from bucket n-1 or n-2?  Same question for put walls.

Date range: Dec 2025 – Aug 2026
Output: stdout summary + out/gex_walls/wall_candidate_stability.csv
"""

import sys
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
from tqdm import tqdm

sys.path.insert(0, "src")
from calc.gex import net_gex_by_strike
from util.minio import get_duckdb_conn, option_parquet_uris

TZ       = ZoneInfo("America/New_York")
PROVIDER = "schwab"
START    = date(2025, 12, 1)
END      = date(2026, 9, 1)
OUT_DIR  = Path("out/gex_walls")
OUT_CSV  = OUT_DIR / "wall_candidate_stability.csv"
TOP_N    = 3

# 30-min buckets: 0=09:30, 1=10:00, ..., 12=15:30
BUCKETS = []
from datetime import datetime as _dt
_t = _dt(2000, 1, 1, 9, 30)
while _t < _dt(2000, 1, 1, 16, 0):
    _nxt = _t + timedelta(minutes=30)
    BUCKETS.append((_t.hour, _t.minute, _nxt.hour, _nxt.minute))
    _t = _nxt

CHAIN_COLS = [
    "sampled_at", "expiration_date", "strike", "contract_type",
    "gamma", "open_interest", "underlying_price",
]


def load_day_chain(con, trade_date: date) -> pd.DataFrame | None:
    uris = option_parquet_uris("SPXW", trade_date, trade_date + timedelta(days=1), provider=PROVIDER)
    uri = uris[0]
    try:
        con.execute(f"SELECT 1 FROM read_parquet('{uri}') LIMIT 1")
    except Exception:
        return None

    cols = ", ".join(CHAIN_COLS)
    df = con.execute(f"""
        SELECT {cols}
        FROM read_parquet('{uri}', union_by_name=true)
        WHERE open_interest IS NOT NULL AND open_interest > 0
          AND gamma IS NOT NULL AND gamma > 0
    """).fetchdf()
    if df.empty:
        return None

    df["sampled_at"]       = pd.to_datetime(df["sampled_at"], utc=True).dt.tz_convert(TZ)
    df["expiration_date"]  = pd.to_datetime(df["expiration_date"]).dt.date
    df["strike"]           = pd.to_numeric(df["strike"],        errors="coerce")
    df["gamma"]            = pd.to_numeric(df["gamma"],         errors="coerce")
    df["open_interest"]    = pd.to_numeric(df["open_interest"], errors="coerce")
    df["underlying_price"] = pd.to_numeric(df["underlying_price"], errors="coerce")
    return df[df["sampled_at"].dt.date == trade_date]


def bucket_snapshot(day_df: pd.DataFrame, trade_date: date,
                    sh: int, sm: int, eh: int, em: int) -> pd.DataFrame | None:
    """Latest snapshot per (expiry, strike, contract_type) in the bucket window."""
    bstart = pd.Timestamp(year=trade_date.year, month=trade_date.month, day=trade_date.day,
                          hour=sh, minute=sm, tzinfo=TZ)
    bend   = pd.Timestamp(year=trade_date.year, month=trade_date.month, day=trade_date.day,
                          hour=eh, minute=em, tzinfo=TZ)
    window = day_df[(day_df["sampled_at"] >= bstart) & (day_df["sampled_at"] < bend)]
    if window.empty:
        return None
    snap = (
        window.sort_values("sampled_at")
        .groupby(["expiration_date", "strike", "contract_type"], as_index=False)
        .last()
    )
    return snap if not snap.empty else None


def top_candidates(snap: pd.DataFrame, spot: float) -> tuple[list[float], list[float]]:
    """Return (top3_call_strikes, top3_put_strikes) by net GEX magnitude."""
    net = net_gex_by_strike(snap, spot, strike_range=400)
    if net.empty:
        return [], []

    # Call wall candidates: top 3 positive net GEX above spot
    calls = net[(net["net_gex"] > 0) & (net["strike"] >= spot)].nlargest(TOP_N, "net_gex")
    # Put wall candidates: top 3 most negative net GEX below spot
    puts  = net[(net["net_gex"] < 0) & (net["strike"] <= spot)].nsmallest(TOP_N, "net_gex")

    return list(calls["strike"]), list(puts["strike"])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    all_dates = []
    d = START
    while d < END:
        all_dates.append(d)
        d += timedelta(days=1)

    con = get_duckdb_conn()
    rows = []

    for trade_date in tqdm(all_dates, desc="Days", unit="day"):
        day_df = load_day_chain(con, trade_date)
        if day_df is None:
            continue

        # Build per-bucket candidates
        day_buckets: list[dict] = []
        for bucket_num, (sh, sm, eh, em) in enumerate(BUCKETS):
            snap = bucket_snapshot(day_df, trade_date, sh, sm, eh, em)
            if snap is None:
                day_buckets.append(None)
                continue

            spot = float(snap["underlying_price"].dropna().median())
            if pd.isna(spot) or spot <= 0:
                day_buckets.append(None)
                continue

            call_cands, put_cands = top_candidates(snap, spot)
            day_buckets.append({
                "bucket_num":   bucket_num,
                "spot":         spot,
                "call_wall":    call_cands[0] if call_cands else None,
                "call_cands":   call_cands,
                "put_wall":     put_cands[0]  if put_cands  else None,
                "put_cands":    put_cands,
            })

        # For each bucket n, check if its #1 wall appears in top-3 of n-1 and n-2
        for n, bkt in enumerate(day_buckets):
            if bkt is None or bkt["call_wall"] is None:
                continue

            call_wall_n = bkt["call_wall"]
            put_wall_n  = bkt["put_wall"]

            def in_candidates(wall, prior_bkt):
                if prior_bkt is None or wall is None:
                    return None
                return wall in prior_bkt["call_cands"] if wall == call_wall_n \
                    else wall in prior_bkt["put_cands"]

            prev1 = day_buckets[n - 1] if n >= 1 else None
            prev2 = day_buckets[n - 2] if n >= 2 else None

            call_in_prev1 = (call_wall_n in prev1["call_cands"]) if prev1 else None
            call_in_prev2 = (call_wall_n in prev2["call_cands"]) if prev2 else None
            put_in_prev1  = (put_wall_n  in prev1["put_cands"])  if (prev1 and put_wall_n) else None
            put_in_prev2  = (put_wall_n  in prev2["put_cands"])  if (prev2 and put_wall_n) else None

            rows.append({
                "date":           trade_date,
                "bucket_num":     n,
                "spot":           bkt["spot"],
                "call_wall":      call_wall_n,
                "put_wall":       put_wall_n,
                "call_in_prev1":  call_in_prev1,
                "call_in_prev2":  call_in_prev2,
                "put_in_prev1":   put_in_prev1,
                "put_in_prev2":   put_in_prev2,
            })

    con.close()

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {len(df):,} rows → {OUT_CSV}\n")

    # ---------------------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------------------
    print("=== Call wall stability ===\n")
    print("Is bucket-n call wall among top-3 candidates in bucket n-1?")
    valid = df[df["call_in_prev1"].notna()]
    n_yes = valid["call_in_prev1"].sum()
    print(f"  {n_yes:,} / {len(valid):,} = {n_yes/len(valid)*100:.1f}%\n")

    print("Is bucket-n call wall among top-3 candidates in bucket n-2?")
    valid = df[df["call_in_prev2"].notna()]
    n_yes = valid["call_in_prev2"].sum()
    print(f"  {n_yes:,} / {len(valid):,} = {n_yes/len(valid)*100:.1f}%\n")

    print("=== Put wall stability ===\n")
    print("Is bucket-n put wall among top-3 candidates in bucket n-1?")
    valid = df[df["put_in_prev1"].notna()]
    n_yes = valid["put_in_prev1"].sum()
    print(f"  {n_yes:,} / {len(valid):,} = {n_yes/len(valid)*100:.1f}%\n")

    print("Is bucket-n put wall among top-3 candidates in bucket n-2?")
    valid = df[df["put_in_prev2"].notna()]
    n_yes = valid["put_in_prev2"].sum()
    print(f"  {n_yes:,} / {len(valid):,} = {n_yes/len(valid)*100:.1f}%\n")

    # Breakdown by bucket_num
    print("=== Call wall stability by bucket ===\n")
    print(f"  {'bucket':>8}  {'N':>6}  {'in_prev1%':>10}  {'in_prev2%':>10}")
    for bn, grp in df.groupby("bucket_num"):
        p1 = grp["call_in_prev1"].dropna()
        p2 = grp["call_in_prev2"].dropna()
        p1_pct = f"{p1.mean()*100:.1f}%" if len(p1) else "—"
        p2_pct = f"{p2.mean()*100:.1f}%" if len(p2) else "—"
        print(f"  {bn:>8}  {len(grp):>6}  {p1_pct:>10}  {p2_pct:>10}")


if __name__ == "__main__":
    main()
