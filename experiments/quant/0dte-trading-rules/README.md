---
created_at: 2026-12-03
tags: [spxw, options, 0dte]
description: Partial replication of Vilkov (2026) 0DTE trading rules for risk-defined strategies
---

# 0DTE Trading Rules — Partial Replication

Partial replication of Vilkov (2026): [*0DTE Trading Rules*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4641356) (SSRN 4641356).

---

## Implementation

Single entry point: `run.py`. Logs all results to MLflow experiment `quant/0dte-trading-rules`, one run per strategy.

## Data

- **Option snapshots:** Schwab intraday SPXW option chain snapshots (~1/min), sourced from tractatus-lakehouse. Filtered to same-day expiry contracts only. The entry snapshot is the last available quote in the [08:30, 09:30 CT] window each day. See `src/datasets/spxw_0dte_snapshots/dataset.py`.
- **SPX candles:** 1-minute SPX bars converted to CT, used for realized moment construction and settlement pricing. See `src/datasets/candles/dataset.py`.

Training period: 2026-01-02 → 2026-09-30.
Test period: 2026-10-01 → 2026-11-28.

## Strategy Definitions

Strikes selected by delta, not moneyness. Legs defined as `(target_delta, contract_type, sign)`:

| Strategy | Legs |
|---|---|
| bull_call_spread | L call (d=+0.50), S call (d=+0.25) |
| bear_put_spread | L put (d=-0.50), S put (d=-0.25) |
| short_call_spread | S call (d=+0.25), L call (d=+0.10) |
| short_put_spread | S put (d=-0.25), L put (d=-0.10) |
| iron_condor | L put (d=-0.10), S put (d=-0.25), S call (d=+0.25), L call (d=+0.10) |
| iron_butterfly | L put (d=-0.10), S put (d=-0.50), S call (d=+0.50), L call (d=+0.10) |

**Entry:** last snapshot in [08:30, 09:30 CT].
**Exit:** intrinsic value at the 14:59 CT SPX candle close (last bar before market close).
**PNL:** `(exit_intrinsic - entry_mid) × sign`, summed across legs, as % of spot. Fee: $1.25/leg.

## Features

All features are lagged — each day uses prior-day values.

| Feature | Description |
|---|---|
| `SPX_lrv` | Realized variance: sum of squared 1-min log returns, prior session |
| `SPX_lrv_skew` | Realized skewness: sum(r^3) / lrv^1.5, prior session |
| `SPX_lret` | Realized log return: sum(r), prior session |
| `iv` | ATM implied variance: ((call_iv + put_iv) / 2 / 100)^2 at entry snapshot |
| `isk` | IV skew: (put_iv at 0.99x spot - call_iv at 1.01x spot) / ATM IV |
| `slope_up` | Linear slope of call IV vs. moneyness in [1.00, 1.02] band |
| `slope_dn` | Linear slope of put IV vs. moneyness in [0.98, 1.00] band |
| `gex` | Net dealer gamma exposure: sum(sign * gamma * OI * 100 * spot) / spot^2, calls +1, puts -1 |
| `flow` | OI-weighted bid/ask size imbalance: sum((ask_size - bid_size) / (ask_size + bid_size) * OI) / sum(OI) |
| `liq` | OI-weighted relative bid/ask spread: sum((ask - bid) / mid * OI) / sum(OI) |
| `pnl_l1` | Net PNL, prior day |
| `pnl_mean5_l1` | Rolling 5-day mean net PNL, lagged 1 day |
| `pnl_std5_l1` | Rolling 5-day std net PNL, lagged 1 day |

## Experiment Stages

### 1. Unconditional PNL baseline

Distributional statistics over the full training period per strategy. MLflow metrics: `uncond_win_rate`, `uncond_sharpe`, `uncond_worst_day`, `uncond_edge`, `uncond_n_trades`.

### 2. Factor regressions

OLS of daily net PNL on four nested feature panels (cluster-robust SEs, monthly clusters):

- Panel A: `SPX_lrv`
- Panel B: `SPX_lrv`, `SPX_lrv_skew`
- Panel C: Panel B + `iv`
- Panel D: Panel C + `isk`, `slope_up`, `slope_dn`, `gex`, `flow`, `liq`

MLflow metrics: `reg_{panel}_{feature}_coef`, `_tstat`, `_pval`, `_sig` (0/1/2/3 = none/*/\*\*/\*\*\*).

### 3. Walk-forward conditional rules

Expanding-window L2 logistic regression (60-day minimum burn-in) predicting daily PNL sign. Trade when model predicts profit. MLflow metrics: `cond_win_rate`, `cond_sharpe`, `cond_worst_day`, `cond_edge`, `cond_n_trades`, `uncond_wf_sharpe`, `uncond_wf_win_rate`.

## Results Summary

Conditional model trained on Jan–Sep 2026 (170 days), evaluated on Oct–Nov 2026 (38 days). Test conditional model trained on the full training set and applied to each test day (no walk-forward).

| Strategy | Train uncond Sharpe | Train cond Sharpe | Test uncond Sharpe | Test cond Sharpe | Test cond win rate | Test cond n |
|---|---|---|---|---|---|---|
| short_call_spread | -4.57 | -3.96 | -3.52 | +2.74 | 0.87 | 23 |
| bear_put_spread | -2.05 | -3.21 | +0.09 | +2.85 | 0.44 | 9 |
| bull_call_spread | -6.17 | -0.40 | -4.55 | — | 1.00 | 1 |
| short_put_spread | -3.09 | -2.83 | -4.67 | -5.25 | 0.63 | 24 |
| iron_condor | -5.90 | -5.49 | -6.66 | -5.76 | 0.52 | 21 |
| iron_butterfly | -2.72 | -3.96 | -4.78 | -0.40 | 0.46 | 11 |

Sharpe annualized. Train cond uses expanding walk-forward (60-day burn-in); test cond uses a single model trained on the full training period. Bull_call_spread had one test trade predicted — Sharpe not reported.

The conditional model added no in-sample value (train cond Sharpe <= train uncond for all strategies). Short_call_spread is the standout OOS result: +2.74 cond Sharpe and 87% win rate on 23 test trades, driven primarily by the GEX signal. Bear_put_spread cond Sharpe of +2.85 on test is encouraging but thin (9 trades). Short_put_spread and the two condors show no filtering benefit from the model.

## Key Differences from Paper

| | Vilkov (2026) | This replication |
|---|---|---|
| Sample | Sep 2016 – Feb 2026 (~2,300 days) | Jan 2026 – Sep 2026 (~170 days with data) |
| Data | Cboe 30-min NBBO bars | Schwab ~1-min snapshots via tractatus-lakehouse |
| Entry time | 10:00 ET | Last snapshot 08:30–09:30 CT |
| Strike selection | Moneyness grid 0.98–1.02, Akima spline | Nearest strike by delta |
| Settlement | Cboe official | 14:59 CT SPX 1-min candle close |
| OOS burn-in | 252 trading days | 60 trading days (data constraint) |
| Features | Full set incl. GEX, flow, liquidity | IV, ISK, slope, GEX, flow, liquidity, realized variance/skewness, lagged PNL |
| BH correction | Applied | Not applied |
