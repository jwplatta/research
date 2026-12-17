import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[3] / ".env")
os.environ["MINIO_ENDPOINT"] = os.environ["MINIO_ENDPOINT"].removeprefix("http://")

import argparse
import baseline
import profit_target
import stop_loss
from datetime import date, timedelta
from backtest import ChainConfig, BacktestEngine, ChainMarkProvider


BACKTESTS = {
    "baseline": baseline.create_strategy,
    "stop-2": lambda: stop_loss.create_strategy(2),
    "stop-4": lambda: stop_loss.create_strategy(4),
    "stop-6": lambda: stop_loss.create_strategy(6),
    "profit-25": lambda: profit_target.create_strategy(0.25),
    "profit-50": lambda: profit_target.create_strategy(0.50),
    "profit-75": lambda: profit_target.create_strategy(0.75),
}

def settlement_price(instrument, data_slice, timestamp):
    candles = data_slice["spx_1min"]
    final_bar = candles[candles.index == timestamp - timedelta(minutes=1)]

    if final_bar.empty:
        return None

    return float(final_bar.iloc[-1]["close"])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backtest", choices=[*BACKTESTS, "all"])
    parser.add_argument("--start-date", type=date.fromisoformat, default=date(2023, 9, 26))
    parser.add_argument("--end-date", type=date.fromisoformat, default=date(2025, 10, 11))
    args = parser.parse_args()

    chain_config = ChainConfig(
        option_dataset="options",
        underlying_dataset="spx_1min",
        provider="massive",
        method="direct_price",
        dtes=(0,),
    )

    names = BACKTESTS if args.backtest == "all" else [args.backtest]
    for name in names:
        strategy = BACKTESTS[name]()
        print(f"### {name}-{strategy.name} ###")
        engine = BacktestEngine(
            strategy,
            start_date=args.start_date,
            end_date=args.end_date,
            out_dir="./out/backtests/0dte-stop-loss-vs-prof-target",
            bar_size="5min",
            option_chain=chain_config,
            price_provider=ChainMarkProvider("options"),
            settlement_provider=settlement_price,
        )
        engine.run()


if __name__ == "__main__":
    main()