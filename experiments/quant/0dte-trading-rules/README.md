---
created_at: 2026-12-03
updated_at: 2026-12-07
tags: [spxw, options, 0dte]
description: Partial replication of Vilkov (2026) 0DTE trading rules for risk-defined strategies
---

# 0DTE Trading Rules — Partial Replication

Partial replication of Vilkov (2026): [*0DTE Trading Rules*](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4641356) (SSRN 4641356).

---

## Implementation

Train dataset runs implemented in the `run.py` script. Testing dataset runs are in `eval_test.py`. Scripts log all results to MLflow experiment `quant/0dte-trading-rules`.

## Data

- **Option snapshots:** Schwab intraday SPXW option chain snapshots (~1/min), sourced from tractatus-lakehouse. Filtered to same-day expiry contracts only. The entry snapshot is the last available quote in the [08:30, 09:30 CT] window each day. See `src/datasets/spxw_0dte_snapshots/dataset.py`.
- **SPX candles:** 1-minute SPX bars converted to CT, used for realized moment construction and settlement pricing. See `src/datasets/candles/dataset.py`.

Training period: 2026-01-02 → 2026-09-30.
Test period: 2026-10-01 → 2026-11-28.

## Strategy Definitions

Each strategy is defined once as a base structure. The conditional model signal `sign(p̂ − 0.5)` determines direction each day: `+1` → trade as defined, `−1` → trade the mirror (e.g. call_spread flips to a short_call_spread). Strikes selected by delta, not moneyness. Legs defined as `(target_delta, contract_type, sign)`:

| Strategy | Legs | Mirror (pred=−1) |
|---|---|---|
| call_spread | L call (d=+0.50), S call (d=+0.25) | short_call_spread |
| put_spread | L put (d=−0.50), S put (d=−0.25) | short_put_spread |
| iron_condor | L put (d=−0.10), S put (d=−0.25), S call (d=+0.25), L call (d=+0.10) | long iron condor |
| iron_butterfly | L put (d=−0.10), S put (d=−0.50), S call (d=+0.50), L call (d=+0.10) | long iron butterfly |

**Entry:** last snapshot in [08:30, 09:30 CT].
**Exit:** intrinsic value at the 14:59 CT SPX candle close (last bar before market close).
**PNL:** `(exit_intrinsic - entry_mid) × sign`, summed across legs, as % of spot. Fee: $1.25/leg.

## Features

All features are lagged — each day uses prior-day values.

| Feature | Description |
|---|---|
| `SPX_lrv` | Realized variance: sum of squared 1-min log returns, prior session |
| `SPX_lrv_skew` | Realized skewness: sum(r^3) / lrv^1.5, prior session |
| `iv` | ATM implied variance: ((call_iv + put_iv) / 2 / 100)^2 at entry snapshot |
| `isk` | IV skew: (put_iv at 0.99x spot - call_iv at 1.01x spot) / ATM IV |
| `slope_up` | Linear slope of call IV vs. moneyness in [1.00, 1.02] band |
| `slope_dn` | Linear slope of put IV vs. moneyness in [0.98, 1.00] band |
| `gex_mkt` | Chain-wide net dealer GEX: sum(sign * gamma * OI * 100 * spot) / spot^2, calls +1, puts -1. Market regime signal, same value for all strategies on a given day. |
| `gex_B` | Leg-level normalized GEX balance: sum(q * OI * gamma * 100 * S^2) / (abs_sum + 1), summed over strategy legs only. Strategy-specific. |
| `flow_R` | Leg-level delta-notional flow scaled by GEX: sum(|q| * vol * |delta| * 100 * S) / (abs_gex + 1). Uses cumulative total_volume at entry snapshot. Strategy-specific. |
| `liq_T` | Leg-level tightness: sum(|q| * half_spread) / (sum(|q| * depth) + 1) at strategy leg strikes. Strategy-specific. |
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
- Panel D: Panel C + `isk`, `slope_up`, `slope_dn`, `gex_B`, `gex_mkt`, `flow_R`, `liq_T`

MLflow metrics: `reg_{panel}_{feature}_coef`, `_tstat`, `_pval`, `_sig` (0/1/2/3 = none/*/\*\*/\*\*\*), `_qval`, `_bh_sig`. BH correction applied across all 64 tests at q<0.10.

### 3. Walk-forward conditional rules

Expanding-window L2 logistic regression (60-day minimum burn-in) predicting daily PNL sign. Signal `sign(p̂ − 0.5)` applied to every post-burn-**in** day — positive prediction → trade as defined, negative prediction → trade the mirror structure. MLflow metrics: `cond_win_rate`, **`cond_sharpe`**, `cond_worst_day`, `cond_edge`, `cond_n_trades`, `long_share`, `uncond_wf_sharpe`, `uncond_wf_win_rate`.

### 4. Equal-weight basket

All four strategies combined into one equal-weight basket. Tests whether combining strategies under a shared classifier improves risk-adjusted performance through diversification. Each day's basket PNL = average of signed PNL across all four strategies on days all members have a valid signal.

MLflow metrics: `cond_sharpe`, `cond_win_rate`, `cond_worst_day`, `cond_edge`, `cond_n_trades`.

## Results Summary

Train: Jan–Sep 2026 (170 days), expanding walk-forward, 60-day burn-in, 108 post-burn-in days. Test: Oct–Nov 2026, model trained on full training set, 36 scored days. Conditional model uses `sign(p̂ − 0.5) × net_pnl` on every post-burn-in/scored day. Long share = fraction of days with pred=+1.

call_spread and put_spread: classifier decides long or short each day. iron_condor and iron_butterfly: classifier decides trade (short only) or skip.

| Strategy | Train uncond SR | Train cond SR | Train cond n | Test uncond SR | Test cond SR | Test cond n |
|---|---|---|---|---|---|---|
| call_spread | -2.43 | +0.57 | 108 | -1.92 | +3.46 | 36 |
| put_spread | +1.11 | +1.55 | 108 | +2.34 | +2.25 | 36 |
| iron_condor | +2.19 | +1.53 | 96 | -2.39 | +1.70 | 32 |
| iron_butterfly | +1.89 | +0.86 | 66 | -2.01 | -1.31 | 17 |

Max DD in % of spot. See `results_note.md` for full table.

### Equal-Weight Basket

| Basket | Train days | Train SR | Train max DD | Test days | Test SR | Test max DD |
|---|---|---|---|---|---|---|
| equal_weight | 65 | +1.54 | -0.51 | 17 | -2.20 | -0.48 |

## Key Differences from Paper

| | Vilkov (2026) | This replication |
|---|---|---|
| Sample | Sep 2016 – Feb 2026 (~2,300 days) | Jan 2026 – Sep 2026 (~170 days with data) |
| Data | Cboe 30-min NBBO bars | Schwab ~1-min snapshots via tractatus-lakehouse |
| Entry time | 10:00 ET | Last snapshot 08:30–09:30 CT |
| Strategy set | Spreads, condors, straddles, risk reversals, ratio spreads | Spreads and condors only (no straddle, risk reversal, or ratio spreads) |
| Strike selection | Moneyness grid 0.98–1.02, Akima spline | Nearest strike by delta |
| Settlement | Cboe official 16:00 ET close | 14:59 CT SPX 1-min candle close |
| IV / IS construction | VIX-style integral over full OTM strip; semivariance difference | ATM mid-IV squared; two-point skew proxy (put_iv_0.99 - call_iv_1.01) / ATM_IV |
| GEX / flow / liq | Leg-level, strategy-specific aggregation | Both: leg-level (gex_B, flow_R, liq_T) per Vilkov equations 10-20, plus chain-wide gex_mkt as a market regime signal |
| Conditional signal | sign(p̂ − 0.5): long or short each day | Same |
| Regression design | Pooled across moneyness configs with combo fixed effects | Single config per strategy, no fixed effects |
| OOS burn-in | 252 trading days | 60 trading days (data constraint) |
| OOS window type | Rolling 252-day | Expanding (data constraint) |
| BH correction | Applied | Applied (q<0.10 across 64 tests) |
