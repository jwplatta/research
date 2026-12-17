---
created_at: 2026-12-17
tags: [backtest, spxw, options]
description: Compare stop losses and profit targets for 0DTE SPXW iron condors.
---

# 0DTE SPX Stoploss vs. Profit Target

The primary risk in a 0DTE trade is the gamma risk. Gamma is amplied during 0DTE because of how close to expiration the options are. So small changes in the underlying can lead to massive swings in delta and price of the options.

We want to compare the effects of a stop-loss and aggressive profit targets to see which of if any protect against the gamma risk of 0DTE iron condors.

We'll use option chain samples from 2023 to 2025 to conduct these experiments.

We'll run these backtests and compare the results:
- baseline: Iron condor with shorts strikes at the 15 deltas and 20 point wings. Enter the condor between 9:00 and 9:30 AM CT.
- Stop-loss:
  1. x2 credit received
  2. x4 credit received
  3. x6 credit received
- Profit target:
  1. 25% of credit received
  2. 50% of credit received
  3. 75% of credit received

We want to trakc the following:
- Overall portfolio PnL
- Sharpe ratio
- Max drawdown
- Max drawdon duration
- And specifically for stop-loss, we want to know how many trades would've been winners without the stop-loss, assuming the winners are held to expiration
- And for the profit-target, we want to know how many winners would've been losers without the profit target, assuming a loser is one that is held to expiration