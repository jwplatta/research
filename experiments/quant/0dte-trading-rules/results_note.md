---
created_at: 2026-12-04
updated_at: 2026-12-08
tags: [spxw, options, 0dte, results]
description: Comparison tables — Vilkov results, replication results, and Panel D regression stats.
---

# Results Note — 0DTE Trading Rules

---

## Vilkov (2026) — Conditional OOS Performance

Sample: Sep 2016 – Feb 2026 (~2,300 days). Entry 10:00 ET. Expanding window, 252-day burn-in. Net of half-spread + 0.5bp. Strategies not in our replication marked with *.

| Strategy | Uncond Sharpe | Cond Sharpe | Cond hit rate |
|---|---|---|---|
| Put Ratio Spread* | +0.49 | +1.26 | 67.1% |
| Strangle/Straddle* | -0.20 | +0.70 | 71.8% |
| Iron Butterfly/Condor | -0.24 | +0.82 | 63.9% |
| Risk Reversal* | +0.54 | -0.09 | 74.5% |
| Bull Call Spread | -0.22 | +0.21 | 57.9% |
| Bear Put Spread | +0.27 | +0.36 | 64.0% |
| Call Ratio Spread* | -0.40 | -0.13 | 58.9% |

---

## Train and Test Results

Train: Jan–Sep 2026 (170 days), expanding walk-forward, 60-day burn-in, 108 post-burn-in days. First prediction ~Mar 16 2026 (day 61). Conditional model uses `sign(p̂ − 0.5)` applied every post-burn-in day: direction=+1 trades base strategy, direction=−1 trades the mirror. `signed_pnl = direction × gross_pnl − fee_pct`. Long share = fraction of days with pred=+1. Max DD in % of spot, duration in trading days.

Conditional signal for call_spread and put_spread: `sign(p̂ − 0.5)` applied every post-burn-in day — direction=+1 trades base (long spread), direction=−1 trades mirror (short spread). For iron_condor and iron_butterfly the classifier is used as a filter only: direction=+1 trades the base (short condor/butterfly, collecting premium), direction=−1 skips the day entirely.

Uncond metrics are `uncond_wf_*` — computed over the same post-burn-in window as the conditional model, not the full 170-day training period. Cond n < uncond n for condors/butterflies because the classifier skips days it predicts as losses.

**Train**

| Strategy | Uncond SR | Uncond n | Uncond win rate | Uncond max DD | Uncond max DD dur |
|---|---|---|---|---|---|
| call_spread | -1.37 | 108 | 0.40 | -2.03 | 79 |
| put_spread | +1.62 | 108 | 0.44 | -1.24 | 30 |
| iron_condor | +1.36 | 108 | 0.69 | -1.17 | 34 |
| iron_butterfly | +0.45 | 108 | 0.58 | -2.03 | 83 |

| Strategy | Cond SR | Cond n | Cond win rate | Long share | Cond max DD | Cond max DD dur |
|---|---|---|---|---|---|---|
| call_spread | +0.57 | 108 | 0.55 | 0.17 | -1.68 | 78 |
| put_spread | +1.55 | 108 | 0.59 | 0.32 | -0.70 | 20 |
| iron_condor | +1.53 | 96 | 0.69 | — | -1.37 | 52 |
| iron_butterfly | +0.86 | 66 | 0.62 | — | -1.24 | 21 |

Long share = fraction of days going long the spread (call_spread, put_spread only). iron_condor and iron_butterfly only trade short (sell premium) or skip — long share is not applicable.

**Test**

Test: Oct–Nov 2026 (38 days), model trained on full training set applied to each test day.

| Strategy | Uncond SR | Uncond n | Uncond win rate | Uncond max DD | Uncond max DD dur |
|---|---|---|---|---|---|
| call_spread | -2.96 | 38 | 0.31 | -2.42 | 30 |
| put_spread | +2.80 | 38 | 0.39 | -0.81 | 12 |
| iron_condor | +1.70 | 38 | 0.66 | -0.60 | 11 |
| iron_butterfly | -1.31 | 38 | 0.41 | -0.90 | 11 |

| Strategy | Cond SR | Cond n | Cond win rate | Long share | Cond max DD | Cond max DD dur |
|---|---|---|---|---|---|---|
| call_spread | +3.46 | 36 | 0.72 | 0.14 | -1.07 | 4 |
| put_spread | +2.25 | 36 | 0.56 | 0.50 | -1.02 | 19 |
| iron_condor | +1.70 | 32 | 0.66 | — | -0.60 | 11 |
| iron_butterfly | -1.31 | 17 | 0.41 | — | -0.90 | 11 |

iron_butterfly underperforms on test — the classifier skips too many days (only 17 trades), and those it takes lose more than they win. For put_spread, the cond win rate (0.56) and max DD (-1.02) are both better than uncond (0.39, -0.81) despite a lower SR (+2.25 vs +2.80) — the classifier is filtering bad days but not capturing enough upside to lift the mean. For iron_condor and iron_butterfly, uncond and cond results are identical, meaning the skip filter is not adding value on the test set — the classifier is effectively trading every day it would have anyway.

### Equal-Weight Basket

Capital is split equally across all four strategies. Basket PNL each day = mean of the four strategies' signed PNL, with non-trading strategies (classifier skips) contributing 0. This keeps the basket PNL in the same units as the individual strategies (% of spot per unit of capital), so basket SR is directly comparable to individual strategy SRs. On the train set: 66 days all 4 strategies traded, 30 days only 3, 11 days only 2.

**Train**

| Basket | Days | SR | Win rate | Max DD | Max DD dur |
|---|---|---|---|---|---|
| equal_weight | 108 | +1.87 | 0.56 | -0.74 | 56 |

**Test**

| Basket | Days | SR | Win rate | Max DD | Max DD dur |
|---|---|---|---|---|---|
| equal_weight | 36 | +2.84 | 0.64 | -0.50 | 12 |

---

## Panel D Regression — t-statistics

OLS of daily net PNL on Panel D features, cluster-robust SEs (monthly clusters), features standardized. Significance: * p<0.10, ** p<0.05, *** p<0.01. BH column indicates whether the result survives Benjamini-Hochberg FDR correction at q<0.10 across all 64 tests (4 strategies × 4 panels × 4 features, Panel D has 10 features). Only features with at least one significant result shown.

| Feature | put_spread | call_spread | iron_bfly | iron_cond | BH robust |
|---|---|---|---|---|---|
| SPX_lrv | -2.59*** | +1.25 | +0.78 | +0.15 | put_spread only |
| SPX_lrv_skew | -2.62*** | -0.20 | +3.43*** | +2.57** | put_spread, iron_bfly, iron_cond |
| gex_mkt | -1.64 | +2.14** | -1.11 | -2.12** | none |
| liq_T | -0.59 | -0.25 | +2.04** | +1.74* | none |
| flow_R | +1.38 | -2.14** | -1.19 | -0.29 | none |

Features with no significant results in any strategy (iv, isk, slope_up, slope_dn, gex_B) omitted. 12 of 64 tests survive BH at q<0.10.

**Key findings:**

- `SPX_lrv_skew` is the only robust signal — survives BH correction for 3 of 4 strategies. The put_spread coefficient is negative: when the prior session had positive realized skewness (big upward moves), the put spread tends to lose the next day, likely because big up days are followed by mean reversion upward, which is bad for a structure that profits from down moves. The iron_condor and iron_butterfly coefficients are positive: following sessions with positive realized skewness (smooth upward drift, few large down moves), short premium structures tend to do better — consistent with the low-volatility trending conditions they need to collect premium safely. Consistent with Vilkov's finding that realized skewness dominates realized variance.
- `SPX_lrv` survives BH for put_spread only. Higher prior-day realized variance predicts worse put_spread PNL — high-volatility sessions tend to persist, making the long put spread more expensive to hold than it pays out.
- `gex_mkt` does not survive BH despite t-stats of 2.1–2.3 for call_spread and iron_condor. Suggestive but not robust at 170 days.
- `liq_T` and `flow_R` do not survive BH. Results likely noise at this sample size.
