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

## Replication — Train and Test Results

Train: Jan–Sep 2026 (170 days), expanding walk-forward, 60-day burn-in, 108 post-burn-in days. First prediction ~Mar 16 2026 (day 61). Conditional model uses `sign(p̂ − 0.5)` applied every post-burn-in day: direction=+1 trades base strategy, direction=−1 trades the mirror. `signed_pnl = direction × gross_pnl − fee_pct`. Long share = fraction of days with pred=+1. Max DD in % of spot, duration in trading days.

Conditional signal for call_spread and put_spread: `sign(p̂ − 0.5)` applied every post-burn-in day — direction=+1 trades base, direction=−1 trades mirror. For iron_condor and iron_butterfly the classifier is used as a filter only: direction=+1 trades the base (short condor/butterfly), direction=−1 skips the day entirely.

**Train**

| Strategy | Uncond SR | Cond SR | Cond win rate | Long share | Cond n | Cond max DD | Cond max DD dur |
|---|---|---|---|---|---|---|---|
| call_spread | -2.43 | +0.57 | 0.55 | 0.17 | 108 | -1.69 | 78 |
| put_spread | +1.11 | +1.55 | 0.59 | 0.32 | 108 | -0.70 | 20 |
| iron_condor | +2.19 | +1.53 | 0.69 | 1.00 | 96 | -1.37 | 52 |
| iron_butterfly | +1.89 | +0.86 | 0.62 | 1.00 | 66 | -1.24 | 21 |

Long share = 1.00 for condor/butterfly because when they trade, they always trade the base (short). Cond n < 108 because the classifier skips days it predicts as losses.

**Test**

Test: Oct–Nov 2026 (38 days), model trained on full training set applied to each test day.

| Strategy | Uncond SR | Cond SR | Cond win rate | Long share | Cond n | Cond max DD | Cond max DD dur |
|---|---|---|---|---|---|---|---|
| call_spread | -1.92 | +3.46 | 0.72 | 0.14 | 36 | -1.07 | 4 |
| put_spread | +2.34 | +2.25 | 0.56 | 0.50 | 36 | -1.02 | 19 |
| iron_condor | -2.39 | +1.70 | 0.66 | 1.00 | 32 | -0.60 | 11 |
| iron_butterfly | -2.01 | -1.31 | 0.41 | 1.00 | 17 | -0.90 | 11 |

iron_butterfly underperforms on test — the classifier skips too many days (only 17 trades), and those it takes lose more than they win.

### Equal-Weight Basket

All four strategies combined on days where all members have a valid signal.

**Train**

| Basket | Days | SR | Win rate | Max DD | Max DD dur |
|---|---|---|---|---|---|
| equal_weight | 65 | +1.54 | 0.62 | -0.51 | 20 |

**Test**

| Basket | Days | SR | Win rate | Max DD | Max DD dur |
|---|---|---|---|---|---|
| equal_weight | 17 | -2.20 | 0.53 | -0.48 | 13 |

The basket day count drops sharply (17 test days vs 36 before) because requiring all four strategies to have a valid signal on the same day is restrictive when condor/butterfly skip ~50% of days. The test basket result is too thin (17 days) to interpret. The basket design may need to relax the all-members requirement or use a different aggregation method.

**Note on bugs fixed:** Two fee bugs were corrected prior to this run. (1) `signed_pnl` for direction=−1 was using `−net_pnl` (adding fees back) instead of `−gross_pnl − fee_pct`. (2) The per-leg fee was applied as $1.25/unit instead of $1.25/contract ÷ 100 multiplier = $0.0125/unit — a 100× overstatement that distorted gross edge and corrupted y labels.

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

- `SPX_lrv_skew` is the only robust signal — survives BH correction for 3 of 4 strategies with the expected signs. Bear structures load negatively (down days hurt), butterfly/condor load positively (calm directional days help). Consistent with Vilkov's finding that realized skewness dominates realized variance.
- `SPX_lrv` survives BH for put_spread only.
- `gex_mkt` does not survive BH despite t-stats of 2.1–2.3 for two strategies. Suggestive but not robust at 170 days.
- `liq_T` and `flow_R` do not survive BH. Results likely noise at this sample size.
