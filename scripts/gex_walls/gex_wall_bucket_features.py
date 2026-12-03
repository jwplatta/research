"""Intraday wall firmness features at each 30-min bucket.

For each (date, bucket) row in wall_stability_30min.csv, load the option chain
for that bucket window and compute features that may indicate whether the current
call wall is reliable or about to shift.

Features computed per bucket:
  n_pos_strikes_w15   — # positive net GEX strikes in ±15pt zone (Surrounding GEX)
  dist_wall_to_zgl    — call wall level minus zero gamma level (ZGL regime)
  put_wall_tested_sf  — has spot been within 10pts of put wall at any prior bucket today
  put_oi_0dte         — 0DTE put OI at call wall strike
  call_put_oi_ratio   — call OI / put OI at call wall strike (all expiries)
  iv_smile_residual   — wall strike 0DTE call IV minus smile-fitted IV for that moneyness

Outcome:
  wall_moves_after    — does the call wall move ≥25pts from its current level
                        in any subsequent bucket today?

Output: out/gex_walls/bucket_features.csv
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
from calc.gex import net_gex_by_strike, find_zero_gamma_level
from util.minio import get_duckdb_conn, option_parquet_uris

TZ       = ZoneInfo("America/New_York")
PROVIDER = "schwab"
OUT_DIR  = Path("out/gex_walls")

STABILITY_CSV = OUT_DIR / "wall_stability_30min.csv"
MOVE_THRESH   = 25   # pts: meaningful call wall move
BUCKETS = []
from datetime import datetime as _dt
t = _dt(2000, 1, 1, 9, 30)
end_t = _dt(2000, 1, 1, 16, 0)
n = 0
while t < end_t:
    nxt = t + timedelta(minutes=30)
    BUCKETS.append((n, t.hour, t.minute, nxt.hour, nxt.minute))
    t = nxt
    n += 1


# ---------------------------------------------------------------------------
# Load full day option chain (all columns needed for all features)
# ---------------------------------------------------------------------------

def load_day_chain(con, trade_date: date) -> pd.DataFrame | None:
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
               gamma, open_interest, underlying_price, volatility
        FROM read_parquet('{uri}', union_by_name=true)
        WHERE open_interest IS NOT NULL AND open_interest > 0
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
    bstart = pd.Timestamp(year=trade_date.year, month=trade_date.month, day=trade_date.day,
                          hour=bstart_h, minute=bstart_m, tzinfo=TZ)
    bend   = pd.Timestamp(year=trade_date.year, month=trade_date.month, day=trade_date.day,
                          hour=bend_h,   minute=bend_m,   tzinfo=TZ)
    window = day_df[(day_df["sampled_at"] >= bstart) & (day_df["sampled_at"] < bend)]
    if window.empty:
        return None
    latest = (window.groupby("expiration_date")["sampled_at"].max()
              .reset_index().rename(columns={"sampled_at": "latest_snap"}))
    merged = window.merge(latest, on="expiration_date")
    chain  = merged[merged["sampled_at"] == merged["latest_snap"]].drop(columns=["latest_snap"])
    return chain if not chain.empty else None


# ---------------------------------------------------------------------------
# Feature functions
# ---------------------------------------------------------------------------

def compute_n_pos_strikes_w15(chain: pd.DataFrame, spot: float, wall_level: float) -> int:
    gex_chain = chain[(chain["gamma"].notna()) & (chain["gamma"] > 0)].copy()
    if gex_chain.empty:
        return 0
    net = net_gex_by_strike(gex_chain, spot, strike_range=400)
    if net.empty:
        return 0
    band = net[net["strike"].between(wall_level - 15, wall_level + 15)]
    return int((band["net_gex"] > 0).sum())


def compute_dist_wall_to_zgl(chain: pd.DataFrame, spot: float, wall_level: float) -> float:
    gex_chain = chain[(chain["gamma"].notna()) & (chain["gamma"] > 0)].copy()
    if gex_chain.empty:
        return float("nan")
    zgl = find_zero_gamma_level(gex_chain, spot)
    if zgl is None or np.isnan(zgl):
        return float("nan")
    return wall_level - zgl


def compute_oi_features(chain: pd.DataFrame, wall_level: float, trade_date: date) -> dict:
    at_wall = chain[chain["strike"].between(wall_level - 1, wall_level + 1)].copy()
    ct = at_wall["contract_type"].str.upper()

    # 0DTE put OI at call wall
    at_wall_0dte = at_wall[at_wall["expiration_date"] == trade_date]
    ct0 = at_wall_0dte["contract_type"].str.upper()
    put_oi_0dte = float(at_wall_0dte[ct0 == "PUT"]["open_interest"].sum())

    # Call/put ratio all expiries
    call_oi = float(at_wall[ct == "CALL"]["open_interest"].sum())
    put_oi  = float(at_wall[ct == "PUT"]["open_interest"].sum())
    ratio   = call_oi / put_oi if put_oi > 0 else float("nan")

    return {"put_oi_0dte": put_oi_0dte, "call_put_oi_ratio": ratio}


def compute_iv_smile_residual(chain: pd.DataFrame, spot: float,
                               wall_level: float, trade_date: date) -> float:
    dte_calls = chain[
        (chain["expiration_date"] == trade_date)
        & (chain["contract_type"].str.upper() == "CALL")
        & chain["volatility"].notna()
        & (chain["volatility"] > 0)
        & (chain["strike"] > spot)
    ].copy()
    if len(dte_calls) < 5:
        return float("nan")
    smile = dte_calls.groupby("strike")["volatility"].median().reset_index()
    smile["log_m"] = np.log(smile["strike"] / spot)
    try:
        coeffs    = np.polyfit(smile["log_m"], smile["volatility"], deg=2)
        wall_iv   = dte_calls[dte_calls["strike"].between(wall_level - 1, wall_level + 1)]["volatility"].median()
        if np.isnan(wall_iv):
            return float("nan")
        fitted_iv = np.polyval(coeffs, np.log(wall_level / spot))
        return float(wall_iv - fitted_iv)
    except Exception:
        return float("nan")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    stab = pd.read_csv(STABILITY_CSV)
    stab["sample_datetime"] = pd.to_datetime(stab["sample_datetime"], utc=True)
    stab["date"] = stab["sample_datetime"].dt.tz_convert("America/New_York").dt.date
    stab = stab.sort_values(["date", "bucket_num"]).reset_index(drop=True)

    # Pre-compute outcome per (date, bucket):
    # wall_moves_after = does call wall move ≥25pts from current level in any later bucket?
    def outcome_for_day(grp):
        grp = grp.sort_values("bucket_num").reset_index(drop=True)
        outcomes = []
        for i, row in grp.iterrows():
            current_wall = row["call_wall"]
            if pd.isna(current_wall):
                outcomes.append(None)
                continue
            later = grp[grp["bucket_num"] > row["bucket_num"]]["call_wall"].dropna()
            moved = any(abs(w - current_wall) >= MOVE_THRESH for w in later)
            outcomes.append(moved)
        grp["wall_moves_after"] = outcomes
        return grp

    stab = stab.groupby("date", group_keys=False).apply(outcome_for_day)

    # Pre-compute put_wall_tested_so_far: has spot been within 10pts of put wall
    # at any bucket up to and including the current one?
    def put_tested_so_far(grp):
        grp = grp.sort_values("bucket_num").reset_index(drop=True)
        tested = False
        flags = []
        for _, row in grp.iterrows():
            if not tested and not pd.isna(row["put_wall"]) and not pd.isna(row["spot"]):
                if abs(row["spot"] - row["put_wall"]) <= 10:
                    tested = True
            flags.append(tested)
        grp["put_wall_tested_sf"] = flags
        return grp

    stab = stab.groupby("date", group_keys=False).apply(put_tested_so_far)

    # Drop rows with no call wall or no outcome
    stab = stab[stab["call_wall"].notna() & stab["wall_moves_after"].notna()].copy()
    print(f"  {len(stab):,} bucket rows across {stab['date'].nunique()} days")
    print(f"  Outcome=True (wall moves ≥{MOVE_THRESH}pts after): {stab['wall_moves_after'].sum():,} "
          f"({stab['wall_moves_after'].mean()*100:.1f}%)\n")

    con = get_duckdb_conn()
    rows = []

    for trade_date, day_stab in tqdm(stab.groupby("date"), desc="Days"):
        day_df = load_day_chain(con, trade_date)
        if day_df is None:
            continue

        for _, brow in day_stab.iterrows():
            bucket_num = int(brow["bucket_num"])
            call_wall  = float(brow["call_wall"])
            spot       = float(brow["spot"])

            bsh, bsm, beh, bem = next(
                (sh, sm, eh, em) for n, sh, sm, eh, em in BUCKETS if n == bucket_num
            )
            chain = bucket_chain(day_df, trade_date, bsh, bsm, beh, bem)
            if chain is None:
                continue

            n_pos   = compute_n_pos_strikes_w15(chain, spot, call_wall)
            d_zgl   = compute_dist_wall_to_zgl(chain, spot, call_wall)
            oi_f    = compute_oi_features(chain, call_wall, trade_date)
            iv_res  = compute_iv_smile_residual(chain, spot, call_wall, trade_date)

            rows.append({
                "date":               trade_date,
                "bucket_num":         bucket_num,
                "call_wall":          call_wall,
                "spot":               spot,
                "wall_moves_after":   bool(brow["wall_moves_after"]),
                "put_wall_tested_sf": bool(brow["put_wall_tested_sf"]),
                "n_pos_strikes_w15":  n_pos,
                "dist_wall_to_zgl":   d_zgl,
                "put_oi_0dte":        oi_f["put_oi_0dte"],
                "call_put_oi_ratio":  oi_f["call_put_oi_ratio"],
                "iv_smile_residual":  iv_res,
                "atm_iv":             brow.get("atm_iv", float("nan")),
            })

    con.close()

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "bucket_features.csv"
    df.to_csv(out_csv, index=False)
    print(f"\nSaved → {out_csv}  ({len(df):,} rows)\n")

    # ---------------------------------------------------------------------------
    # Point-biserial r vs wall_moves_after
    # ---------------------------------------------------------------------------
    outcomes  = ["wall_moves_after"]
    feat_cols = [
        "n_pos_strikes_w15",
        "dist_wall_to_zgl",
        "put_wall_tested_sf",
        "put_oi_0dte",
        "call_put_oi_ratio",
        "iv_smile_residual",
    ]

    print("=== Point-biserial r vs wall_moves_after ===\n")
    hdr = f"  {'Feature':<25} {'r':>8}  {'p':>8}  {'N':>8}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for col in feat_cols:
        x = df[col]
        if col == "put_wall_tested_sf":
            x = x.astype(float)
        valid = df[x.notna() & np.isfinite(x.astype(float))].copy()
        if len(valid) < 20:
            continue
        r, p = pointbiserialr(valid["wall_moves_after"].astype(int), valid[col].astype(float))
        print(f"  {col:<25} {r:>+8.3f}  {p:>8.4f}  {len(valid):>8,}")

    # ---------------------------------------------------------------------------
    # Breakdown by bucket_num: when in the day does wall_moves_after vary most?
    # ---------------------------------------------------------------------------
    print(f"\n=== wall_moves_after rate by bucket ===\n")
    print(f"  {'bucket':>8} {'N':>8} {'moves_after%':>14} {'bucket time':>12}")
    for bn, grp in df.groupby("bucket_num"):
        bstart = f"{BUCKETS[bn][1]:02d}:{BUCKETS[bn][2]:02d}"
        print(f"  {bn:>8} {len(grp):>8,} {grp['wall_moves_after'].mean()*100:>13.1f}%  {bstart:>12}")

    # ---------------------------------------------------------------------------
    # Key feature breakdowns vs wall_moves_after
    # ---------------------------------------------------------------------------
    for col, label in [
        ("n_pos_strikes_w15",  "# positive GEX strikes ±15pt"),
        ("dist_wall_to_zgl",   "dist_wall_to_zgl (quartile)"),
        ("iv_smile_residual",  "IV smile residual (quartile)"),
    ]:
        print(f"\n=== {label} vs wall_moves_after ===\n")
        valid = df[df[col].notna() & np.isfinite(df[col].astype(float))].copy()
        if col == "n_pos_strikes_w15":
            for v, grp in valid.groupby(col):
                if len(grp) < 30:
                    continue
                print(f"  {int(v):>4}  N={len(grp):>5,}  moves_after={grp['wall_moves_after'].mean()*100:.1f}%")
        else:
            valid[f"{col}_q"] = pd.qcut(valid[col], q=4, duplicates="drop")
            print(f"  {'Quartile':<30} {'N':>8} {'moves_after%':>14} {'Avg val':>10}")
            for q, grp in valid.groupby(f"{col}_q", observed=True):
                print(f"  {str(q):<30} {len(grp):>8,} {grp['wall_moves_after'].mean()*100:>13.1f}%"
                      f" {grp[col].mean():>10.2f}")

    # put_wall_tested_sf
    print(f"\n=== put_wall_tested_so_far vs wall_moves_after ===\n")
    for v, grp in df.groupby("put_wall_tested_sf"):
        print(f"  tested={v}  N={len(grp):,}  moves_after={grp['wall_moves_after'].mean()*100:.1f}%")


if __name__ == "__main__":
    main()
