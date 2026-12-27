#!/usr/bin/env python3
"""Simulate a biased coin with asymmetric, option-like payoffs.

Examples:
  python src/sims/kelly_coin_sim.py --heads 95 --win 100 --loss 1000 --seed 42
  python src/sims/kelly_coin_sim.py --heads 55 --win 100 --loss 100 \
      --mode fixed --bet-size 100 --trades-per-day 10

In Kelly mode fractional units are allowed. In fixed mode bet-size is the
maximum dollars lost on a trade, capped at the remaining bankroll.
"""

import argparse
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt

TARGET = 1_000_000_000_000.0


def simulate(start, probability, win, loss, mode, bet_size, scalar, target,
             ruin, trades_per_day, seed, report_every=100):
    """Return per-trade balances and the reason the simulation stopped."""
    rng = random.Random(seed)
    payoff_ratio = win / loss
    full_kelly = max(0.0, (probability * payoff_ratio - (1 - probability)) / payoff_ratio)
    risk_fraction = full_kelly * scalar
    if mode == "kelly" and risk_fraction <= 0:
        raise ValueError("Kelly sizing is zero: these inputs have no positive expected edge")
    if mode == "kelly" and risk_fraction > 1:
        raise ValueError("Kelly fraction times scalar cannot exceed 100% of bankroll")
    if mode == "kelly" and risk_fraction < 1 and ruin == 0:
        raise ValueError("fractional Kelly requires a positive ruin threshold")
    balances = [start]
    wins = 0
    while ruin < balances[-1] < target:
        balance = balances[-1]
        risk = balance * risk_fraction if mode == "kelly" else min(bet_size, balance)
        if rng.random() < probability:
            balance += risk * payoff_ratio
            wins += 1
        else:
            balance -= risk
        balances.append(balance)
        trade = len(balances) - 1
        if trade % report_every == 0:
            print(f"Trade {trade:,} | Day {math.ceil(trade / trades_per_day):,} | Balance ${balance:,.2f}", flush=True)
    reason = "target reached" if balances[-1] >= target else "ruin threshold reached"
    return balances, wins, full_kelly, risk_fraction, reason


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--heads", type=float, default=95, help="Heads/win probability as a percent (default: 95)")
    parser.add_argument("--win", type=float, default=100, help="Profit on heads per payoff unit (default: 100)")
    parser.add_argument("--loss", type=float, default=1000, help="Loss on tails per payoff unit (default: 1000)")
    parser.add_argument("--starting-balance", type=float, default=10000)
    parser.add_argument("--trades-per-day", type=int, default=1)
    parser.add_argument("--mode", choices=["kelly", "fixed"], default="kelly")
    parser.add_argument("--bet-size", type=float, default=1000, help="Dollars risked per trade in fixed mode")
    parser.add_argument("--kelly-scalar", type=float, default=0.5, help="Multiplier on full Kelly (default: 0.5)")
    parser.add_argument("--target", type=float, default=TARGET, help="Target balance (default: 1 trillion)")
    parser.add_argument("--ruin", type=float, default=0.01, help="Balance at or below which to stop (default: $0.01)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output", type=Path, default=Path("out/simulations/kelly_coin_pnl.png"))
    parser.add_argument("--no-show", action="store_true", help="Save the plot without opening a window")
    args = parser.parse_args()
    numbers = [args.heads, args.win, args.loss, args.starting_balance, args.bet_size,
               args.kelly_scalar, args.target, args.ruin]
    if not all(math.isfinite(x) for x in numbers):
        parser.error("all numeric inputs must be finite")
    if not 0 <= args.heads <= 100:
        parser.error("heads must be between 0 and 100 percent")
    if min(args.win, args.loss, args.starting_balance, args.bet_size, args.target) <= 0:
        parser.error("win, loss, starting balance, bet size and target must be positive")
    if args.kelly_scalar < 0 or args.trades_per_day < 1 or not 0 <= args.ruin < args.starting_balance < args.target:
        parser.error("require nonnegative Kelly scalar, positive trades/day, and 0 <= ruin < starting balance < target")
    try:
        balances, wins, full, actual, reason = simulate(
            args.starting_balance, args.heads / 100, args.win, args.loss, args.mode,
            args.bet_size, args.kelly_scalar, args.target, args.ruin,
            args.trades_per_day, args.seed,
        )
    except ValueError as exc:
        parser.error(str(exc))
    count = len(balances) - 1
    print(f"\n{reason}: {count:,} trades, {math.ceil(count / args.trades_per_day):,} days")
    print(f"Final balance: ${balances[-1]:,.2f}; P&L: ${balances[-1] - args.starting_balance:,.2f}; wins: {wins:,}")
    print(f"Full Kelly: {full:.2%}; " + (f"fraction risked: {actual:.2%}" if args.mode == "kelly" else f"fixed risk: ${args.bet_size:,.2f}"))
    print(f"Ruin threshold: ${args.ruin:,.2f}; fractional payoff units are allowed.")
    fig, ax = plt.subplots(figsize=(10, 5))
    days = [i / args.trades_per_day for i in range(len(balances))]
    ax.plot(days, [value - args.starting_balance for value in balances], color="seagreen", linewidth=1.2)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set(title="Coin-flip simulation: cumulative P&L", xlabel="Trading days", ylabel="P&L ($)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150)
    print(f"Plot saved: {args.output}")
    if not args.no_show:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
