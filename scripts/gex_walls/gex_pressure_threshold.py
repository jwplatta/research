"""Consecutive Bucket Pressure Threshold study (Phase 9, Item 1).

Hypothesis: when spot has been within N pts of the call wall for ≥K consecutive
30-min buckets, GEX resistance is being absorbed — the wall is at risk of moving.

Method:
  - Load wall_stability_30min.csv (1,649 rows, 165 days)
  - For each day, scan bucket-by-bucket and compute the running consecutive count
    where dist_to_wall < threshold (e.g. 15 pts = "spot pressing the wall")
  - Define a "pressure event": running consecutive count first reaches ≥K buckets
  - Outcome: does the call wall move ≥25 pts at any point AFTER the pressure event?
  - Compare wall-move rate on pressure days vs. non-pressure days

Sweep: thresholds 10, 15, 25 pts x K 2, 3 buckets
Output: summary table to stdout + out/gex_walls/pressure_threshold_sweep.csv
"""

import sys
from pathlib import Path

import pandas as pd

OUT_DIR = Path("out/gex_walls")
CSV     = OUT_DIR / "wall_stability_30min.csv"

THRESHOLDS  = [10, 15, 25]   # pts: "close to wall"
MIN_CONSEC  = [2, 3]         # consecutive buckets
MOVE_THRESH = 25             # pts: define a meaningful call wall move


def load_data() -> pd.DataFrame:
    df = pd.read_csv(CSV)
    df["sample_datetime"] = pd.to_datetime(df["sample_datetime"], utc=True)
    df["date"] = df["sample_datetime"].dt.date
    df["dist_to_wall"] = df["call_wall"] - df["spot"]   # positive = OTM (wall above spot)
    return df


def analyze_day(day: pd.DataFrame, threshold: float, min_k: int) -> dict | None:
    """Analyze one day for consecutive pressure events and subsequent wall moves."""
    day = day.sort_values("bucket_num").reset_index(drop=True)

    if day.empty or pd.isna(day.loc[0, "call_wall"]):
        return None

    opening_wall = float(day.loc[0, "call_wall"])
    pressure_bucket = None
    consec = 0

    for _, row in day.iterrows():
        if pd.isna(row["call_wall"]) or pd.isna(row["spot"]):
            consec = 0
            continue
        dist = float(row["call_wall"]) - float(row["spot"])
        if 0 <= dist < threshold:
            consec += 1
        else:
            consec = 0

        if consec >= min_k and pressure_bucket is None:
            pressure_bucket = int(row["bucket_num"])

    # Did wall move ≥25 pts AFTER pressure event?
    if pressure_bucket is not None:
        after = day[day["bucket_num"] > pressure_bucket]
        wall_moved_after = after["call_wall"].dropna().apply(
            lambda w: abs(w - opening_wall) >= MOVE_THRESH
        ).any() if not after.empty else False
    else:
        wall_moved_after = False

    # Did wall move ≥25pts anywhere during the day?
    any_move = day["call_wall"].dropna().apply(
        lambda w: abs(w - opening_wall) >= MOVE_THRESH
    ).any()

    # Direction: did wall end above or below opening?
    final_wall = day["call_wall"].dropna().iloc[-1] if not day["call_wall"].dropna().empty else None
    if final_wall is not None:
        net_move = final_wall - opening_wall
    else:
        net_move = 0.0

    # Max excursion above opening wall
    max_above = max(
        (w - opening_wall for w in day["call_wall"].dropna() if w > opening_wall),
        default=0.0,
    )

    return {
        "date":                    day["date"].iloc[0],
        "opening_wall":            opening_wall,
        "pressure_bucket":         pressure_bucket,
        "had_pressure":            pressure_bucket is not None,
        "wall_moved_after_pressure": wall_moved_after,
        "any_wall_move_25pt":      any_move,
        "net_move":                net_move,
        "max_above_opening":       max_above,
        "n_buckets":               len(day),
        "opening_atm_iv":          float(day.loc[0, "atm_iv"]) if "atm_iv" in day.columns else None,
    }


def run_sweep(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for threshold in THRESHOLDS:
        for min_k in MIN_CONSEC:
            day_results = [
                r for _, g in df.groupby("date")
                if (r := analyze_day(g, threshold, min_k)) is not None
            ]
            ddf = pd.DataFrame(day_results)
            n_days        = len(ddf)
            n_pressure    = ddf["had_pressure"].sum()
            n_no_pressure = n_days - n_pressure

            pdays  = ddf[ddf["had_pressure"]]
            npdays = ddf[~ddf["had_pressure"]]

            rate_p  = pdays["wall_moved_after_pressure"].mean() if n_pressure > 0 else float("nan")
            rate_np = npdays["any_wall_move_25pt"].mean() if n_no_pressure > 0 else float("nan")

            rows.append({
                "threshold_pts":       threshold,
                "min_consec_buckets":  min_k,
                "n_days":              n_days,
                "n_pressure_days":     int(n_pressure),
                "pct_pressure_days":   round(n_pressure / n_days * 100, 1),
                "move_rate_pressure":  round(rate_p * 100, 1),
                "move_rate_no_press":  round(rate_np * 100, 1),
                "lift_pct":            round((rate_p - rate_np) * 100, 1)
                                       if not pd.isna(rate_p) else float("nan"),
            })
    return pd.DataFrame(rows)


def wall_behavior_on_pressure_days(df: pd.DataFrame, threshold: float = 15, min_k: int = 2) -> None:
    """On pressure days, how does the wall behave — does it hold, drift up, or drop?"""
    day_results = [
        r for _, g in df.groupby("date")
        if (r := analyze_day(g, threshold, min_k)) is not None
        and r["had_pressure"]
    ]
    if not day_results:
        return

    ddf = pd.DataFrame(day_results)
    n = len(ddf)

    up25   = (ddf["net_move"] >= 25).sum()
    up_any = ((ddf["net_move"] > 0) & (ddf["net_move"] < 25)).sum()
    stable = (ddf["net_move"].abs() < 25).sum()
    down25 = (ddf["net_move"] <= -25).sum()

    print(f"\n--- Pressure (≤{threshold}pts, ≥{min_k} buckets): what happens to the wall? (n={n}) ---")
    print(f"  Wall ends ≥25pts ABOVE opening:  {up25:>3}  ({up25/n*100:.1f}%)")
    print(f"  Wall ends 0–25pts above opening: {up_any:>3}  ({up_any/n*100:.1f}%)")
    print(f"  Wall stays stable (< ±25pts):    {stable:>3}  ({stable/n*100:.1f}%)")
    print(f"  Wall ends ≥25pts BELOW opening:  {down25:>3}  ({down25/n*100:.1f}%)")
    print(f"  Avg net move: {ddf['net_move'].mean():.1f}pts  |  Median: {ddf['net_move'].median():.1f}pts")
    print(f"  Max above opening (avg): {ddf['max_above_opening'].mean():.1f}pts")


def pressure_bucket_distribution(df: pd.DataFrame, threshold: float = 15, min_k: int = 2) -> None:
    records = []
    for _, g in df.groupby("date"):
        r = analyze_day(g, threshold, min_k)
        if r and r["had_pressure"]:
            records.append(r["pressure_bucket"])
    if not records:
        return
    s = pd.Series(records)
    print(f"\n--- Pressure event fires at bucket (threshold={threshold}pts, K={min_k}) ---")
    print(s.value_counts().sort_index().rename("count").to_frame().to_string())
    print(f"  Median bucket: {s.median():.0f}  |  Mean: {s.mean():.1f}")


def pressure_by_iv(df: pd.DataFrame, threshold: float = 15, min_k: int = 2) -> None:
    day_results = [
        r for _, g in df.groupby("date")
        if (r := analyze_day(g, threshold, min_k)) is not None
    ]
    ddf = pd.DataFrame(day_results)
    q33 = ddf["opening_atm_iv"].quantile(0.333)
    q67 = ddf["opening_atm_iv"].quantile(0.667)

    def iv_bin(iv):
        if pd.isna(iv): return "unknown"
        if iv <= q33:   return f"Low (≤{q33:.1f})"
        if iv <= q67:   return f"Mid ({q33:.1f}–{q67:.1f})"
        return f"High (>{q67:.1f})"

    ddf["iv_bin"] = ddf["opening_atm_iv"].apply(iv_bin)
    print(f"\n--- Pressure (≤{threshold}pts, ≥{min_k} buckets) × IV tertile ---")
    hdr = f"  {'IV bin':<22} {'N':>5} {'% pressure':>12} {'move%(press)':>14} {'move%(no-press)':>16} {'lift':>6}"
    print(hdr)
    for label, grp in ddf.groupby("iv_bin"):
        pdays = grp[grp["had_pressure"]]
        ndays = grp[~grp["had_pressure"]]
        pct_p = grp["had_pressure"].mean() * 100
        r_p   = pdays["wall_moved_after_pressure"].mean() * 100 if len(pdays) > 0 else float("nan")
        r_n   = ndays["any_wall_move_25pt"].mean() * 100 if len(ndays) > 0 else float("nan")
        lift  = r_p - r_n
        print(f"  {label:<22} {len(grp):>5} {pct_p:>11.1f}% {r_p:>13.1f}% {r_n:>15.1f}% {lift:>+5.1f}%")


def main() -> None:
    print("Loading wall_stability_30min.csv ...")
    df = load_data()
    print(f"  {len(df):,} rows, {df['date'].nunique()} days\n")

    # --- Main sweep ---
    sweep = run_sweep(df)
    print("=== Consecutive Bucket Pressure Threshold — Sweep Results ===\n")
    print(f"  Wall move outcome: call wall moves ≥{MOVE_THRESH}pts from opening at any point after pressure event\n")
    print(f"  {'Threshold':>10}  {'K':>4}  {'N days':>7}  {'N press':>8}  {'%press':>7}"
          f"  {'Move%(press)':>13}  {'Move%(no-press)':>16}  {'Lift':>6}")
    for _, row in sweep.iterrows():
        print(f"  {row['threshold_pts']:>10.0f}  {row['min_consec_buckets']:>4.0f}"
              f"  {row['n_days']:>7.0f}  {row['n_pressure_days']:>8.0f}"
              f"  {row['pct_pressure_days']:>6.1f}%"
              f"  {row['move_rate_pressure']:>12.1f}%"
              f"  {row['move_rate_no_press']:>15.1f}%"
              f"  {row['lift_pct']:>+5.1f}%")

    # Save
    sweep_path = OUT_DIR / "pressure_threshold_sweep.csv"
    sweep.to_csv(sweep_path, index=False)
    print(f"\nSaved → {sweep_path}")

    # --- What actually happens on pressure days? ---
    for thr, k in [(10, 2), (15, 2), (15, 3)]:
        wall_behavior_on_pressure_days(df, threshold=thr, min_k=k)

    # --- Timing ---
    pressure_bucket_distribution(df, threshold=15, min_k=2)

    # --- IV breakdown ---
    pressure_by_iv(df, threshold=15, min_k=2)
    pressure_by_iv(df, threshold=15, min_k=3)


if __name__ == "__main__":
    main()
