import argparse
from pathlib import Path
import pandas as pd


def load_trades(path: str | Path) -> pd.DataFrame:
    trades = pd.read_csv(path)
    trades["opened_at"] = pd.to_datetime(trades["opened_at"], utc=True)
    trades["trade_date"] = trades["opened_at"].dt.tz_convert(
        "America/Chicago"
    ).dt.date
    return trades


def compare_to_expiration(
    baseline_path: str | Path,
    variant_path: str | Path,
) -> pd.DataFrame:
    baseline = load_trades(baseline_path)
    variant = load_trades(variant_path)

    early_exits = variant[
        variant["close_reason"].isin(["stop_loss", "profit_target"])
    ]

    comparison = early_exits.merge(
        baseline,
        on=["trade_date", "legs"],
        how="left",
        suffixes=("_exit", "_expiration"),
        validate="one_to_one",
        indicator=True,
    )

    if (comparison["_merge"] != "both").any():
        raise ValueError("An early-exit trade has no matching baseline trade")

    comparison["stop_would_have_won"] = (
      (comparison["close_reason_exit"] == "stop_loss") & (comparison["exit_pnl_expiration"] > 0)
    )

    comparison["target_would_have_lost"] = (
        (comparison["close_reason_exit"] == "profit_target")
        & (comparison["exit_pnl_exit"] > 0)
        & (comparison["exit_pnl_expiration"] < 0)
    )
    return comparison.drop(columns="_merge")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path, help="Path to baseline trades CSV")
    parser.add_argument("variant", type=Path, help="Path to variant trades CSV")
    parser.add_argument("output", type=Path, help="Path to save the comparison CSV")
    args = parser.parse_args()

    comparison = compare_to_expiration(args.baseline, args.variant)
    comparison.to_csv(args.output, index=False)

    print(f"Saved {len(comparison)} early-exit comparisons to {args.output}")


if __name__ == "__main__":
    main()