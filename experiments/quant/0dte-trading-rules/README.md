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

Train dataset runs implemented in the `run.py` script. Testing dataset runs are in `eval_test.py`.

## Data

- **Option snapshots:** Schwab intraday SPXW option chain snapshots (~1/min). Filtered to same-day expiry contracts only. The entry snapshot is the last available quote in the [08:30, 09:30 CT] window each day.
- **SPX candles:** 1-minute SPX bars converted to CT, used for realized moment construction and settlement pricing.

Training period: 2026-01-02 → 2026-09-30.
Test period: 2026-10-01 → 2026-11-28.

## Strategy Definitions

Each strategy is defined once as a base structure. The conditional model signal `sign(p̂ − 0.5)` determines direction each day: `+1` → trade as defined, `−1` → trade the mirror (e.g. call_spread flips to a short_call_spread). Strikes selected by delta, not moneyness. Legs defined as `(target_delta, contract_type, sign)`:

| Strategy | Legs | Mirror (pred=−1) |
|---|---|---|
| call_spread | L call (d=+0.50), S call (d=+0.25) | short_call_spread |
| put_spread | L put (d=−0.50), S put (d=−0.25) | short_put_spread |
| iron_condor | L put (d=−0.10), S put (d=−0.25), S call (d=+0.25), L call (d=+0.10) | no trade |
| iron_butterfly | L put (d=−0.10), S put (d=−0.50), S call (d=+0.50), L call (d=+0.10) | no trade |

**Entry:** last snapshot in [08:30, 09:30 CT].
**Exit:** intrinsic value at the 14:59 CT SPX candle close (last bar before market close).
**PNL:** `(exit_intrinsic - entry_mid) × sign`, summed across legs, as % of spot. Fee: $1.25/leg.

## Features

All features are lagged — each day uses prior-day values.

| Feature | Description |
|---|---|
| `SPX_lrv` | Realized variance: $\sum_\tau r_\tau^2$, prior session 1-min log returns |
| `SPX_lrv_skew` | Realized skewness: $\sum_\tau r_\tau^3 / RV^{3/2}$, prior session |
| `iv` | ATM implied variance: $\left(\frac{\sigma_{\text{call}} + \sigma_{\text{put}}}{2 \times 100}\right)^2$ at entry snapshot |
| `isk` | IV skew: $\frac{IV^{\text{put}}\_{0.99S} - IV^{\text{call}}\_{1.01S}}{\overline{IV}\_{\text{ATM}}}$ |
| `slope_up` | Linear slope of call IV vs. moneyness over $[1.00, 1.02]$ band |
| `slope_dn` | Linear slope of put IV vs. moneyness over $[0.98, 1.00]$ band |
| `gex_mkt` | Chain-wide net dealer GEX: $\frac{1}{S^2}\sum_i \text{sign}_i \cdot \Gamma_i \cdot OI_i \cdot 100 \cdot S$, calls $+1$, puts $-1$. Market regime signal, same for all strategies on a given day. |
| `gex_B` | Leg-level GEX balance: $\frac{\sum_{l} q_l \cdot OI_l \cdot \Gamma_l \cdot 100 \cdot S^2}{\left\lvert\sum_{l} \lvert q_l\rvert \cdot OI_l \cdot \Gamma_l \cdot 100 \cdot S^2\right\rvert + 1}$, strategy legs only. Strategy-specific. |
| `flow_R` | Leg-level delta-notional flow: $\frac{\sum_{l} \lvert q_l\rvert \cdot Vol_l \cdot \lvert\delta_l\rvert \cdot 100 \cdot S}{\left\lvert\sum_{l} \lvert q_l\rvert \cdot OI_l \cdot \Gamma_l \cdot 100 \cdot S^2\right\rvert + 1}$. Strategy-specific. |
| `liq_T` | Leg-level tightness: $\frac{\sum_{l} \lvert q_l\rvert \cdot \frac{Ask_l - Bid_l}{2}}{\sum_{l} \lvert q_l\rvert \cdot (BidSz_l + AskSz_l) + 1}$. Strategy-specific. |
| `pnl_l1` | Net PNL, prior day |
| `pnl_mean5_l1` | Rolling 5-day mean net PNL, lagged 1 day |
| `pnl_std5_l1` | Rolling 5-day std net PNL, lagged 1 day |

## Experiment Stages

### 1. Unconditional PNL baseline

Distributional statistics over the full training period per strategy.

### 2. Factor regressions

OLS of daily net PNL on four nested feature panels (cluster-robust SEs, monthly clusters):

- Panel A: `SPX_lrv`
- Panel B: `SPX_lrv`, `SPX_lrv_skew`
- Panel C: Panel B + `iv`
- Panel D: Panel C + `isk`, `slope_up`, `slope_dn`, `gex_B`, `gex_mkt`, `flow_R`, `liq_T`

BH correction applied across all 64 tests at q<0.10.

### 3. Walk-forward conditional rules

Expanding-window L2 logistic regression (60-day minimum burn-in) predicting daily PNL sign. The classifier signal is applied differently by strategy type:

- **call_spread, put_spread:** `sign(p̂ − 0.5)` every post-burn-in day. Positive prediction → trade as defined (long spread). Negative prediction → trade the mirror (short spread).
- **iron_condor, iron_butterfly:** classifier used as a filter only. Positive prediction → trade (short condor/butterfly, collect premium). Negative prediction → skip the day entirely.

### 4. Equal-weight basket

All four strategies combined into one equal-weight basket. Basket PNL each day = mean of the four strategies' signed PNL, with non-trading strategies (classifier skips) contributing 0.

## Results Summary

Train: Jan–Sep 2026 (170 days), expanding walk-forward, 60-day burn-in, 108 post-burn-in days. Test: Oct–Nov 2026, model trained on full training set, 36 scored days.

| Strategy | Train uncond SR | Train uncond n | Train cond SR | Train cond n | Test uncond SR | Test uncond n | Test cond SR | Test cond n |
|---|---|---|---|---|---|---|---|---|
| call_spread | -1.37 | 108 | +0.57 | 108 | -2.96 | 38 | +3.46 | 36 |
| put_spread | +1.62 | 108 | +1.55 | 108 | +2.80 | 38 | +2.25 | 36 |
| iron_condor | +1.36 | 108 | +1.53 | 96 | +1.70 | 38 | +1.70 | 32 |
| iron_butterfly | +0.45 | 108 | +0.86 | 66 | -1.31 | 38 | -1.31 | 17 |

Long share = fraction of days going long the spread (call_spread, put_spread only). Max DD in % of spot. See `results_note.md` for full table.

### Equal-Weight Basket

| Basket | Train days | Train SR | Train max DD | Test days | Test SR | Test max DD |
|---|---|---|---|---|---|---|
| equal_weight | 108 | +1.87 | -0.74 | 36 | +2.84 | -0.50 |

## Key Differences from Paper

| | Vilkov (2026) | This replication |
|---|---|---|
| Sample | Sep 2016 – Feb 2026 (~2,300 days) | Jan 2026 – Sep 2026 (~170 days with data) |
| Data | Cboe 30-min NBBO bars | Schwab ~1-min snapshots |
| Entry time | 10:00 ET | Last snapshot 08:30–09:30 CT |
| Strategy set | Spreads, condors, straddles, risk reversals, ratio spreads | Spreads and condors only (no straddle, risk reversal, or ratio spreads) |
| Strike selection | Moneyness grid 0.98–1.02, Akima spline | Nearest strike by delta |
| Settlement | Cboe official 16:00 ET close | 14:59 CT SPX 1-min candle close |
| IV / IS construction | VIX-style integral over full OTM strip; semivariance difference | ATM mid-IV squared; two-point skew proxy (put_iv_0.99 - call_iv_1.01) / ATM_IV |
| GEX / flow / liq | Leg-level, strategy-specific aggregation | Same, plus chain-wide gex_mkt as an additional market regime signal |
| Conditional signal | sign(p̂ − 0.5): long or short each day | Same |
| Regression design | Pooled across moneyness configs with combo fixed effects | Single config per strategy, no fixed effects |
| OOS burn-in | 252 trading days | 60 trading days (data constraint) |
| OOS window type | Rolling 252-day | Expanding (data constraint) |
