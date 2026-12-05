---
created_at: 2026-12-04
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

Train: Jan–Sep 2026 (170 days), expanding walk-forward, 60-day burn-in. Test: Oct–Nov 2026 (38 days), model trained on full training set applied to each test day.

| Strategy | Train uncond Sharpe | Train cond Sharpe | Train cond win rate | Train n (uncond/cond) | Test uncond Sharpe | Test cond Sharpe | Test cond win rate | Test cond n |
|---|---|---|---|---|---|---|---|---|
| short_call_spread | -4.57 | -4.17 | 0.67 | 170/45 | -3.52 | +2.74 | 0.87 | 23 |
| bear_put_spread | -2.04 | -4.21 | 0.32 | 170/28 | +0.09 | +2.85 | 0.44 | 9 |
| bull_call_spread | -6.17 | -87.5 | 0.00 | 170/8 | -4.55 | — | 1.00 | 1 |
| short_put_spread | -3.09 | -2.74 | 0.76 | 170/83 | -4.67 | -5.25 | 0.63 | 24 |
| iron_condor | -5.90 | -5.97 | 0.58 | 170/36 | -6.66 | -5.76 | 0.52 | 21 |
| iron_butterfly | -2.72 | -4.54 | 0.42 | 170/38 | -4.78 | -0.40 | 0.46 | 11 |

Bull_call_spread train cond Sharpe is driven by 6 predicted trades all losing — too thin to interpret. Test cond n=1 for bull_call_spread — not reported.

---

## Panel D Regression — t-statistics

OLS of daily net PNL on Panel D features, cluster-robust SEs (monthly clusters), features standardized. Significance: * p<0.10, ** p<0.05, *** p<0.01. BH column indicates whether the result survives Benjamini-Hochberg FDR correction at q<0.10 across all 96 tests. Only features with at least one significant result shown.

| Feature | bear_put | bull_call | iron_bfly | iron_cond | short_call | short_put | BH robust |
|---|---|---|---|---|---|---|---|
| SPX_lrv | -2.59*** | +1.25 | +0.78 | +0.15 | +0.37 | -0.17 | bear_put only |
| SPX_lrv_skew | -2.62*** | -0.20 | +3.43*** | +2.57** | +0.57 | +2.31** | bear_put, iron_bfly, iron_cond, short_put |
| gex_mkt | -1.64 | +2.14** | -1.11 | -2.12** | -2.32** | +1.63 | none |
| liq_T | -0.59 | -0.25 | +2.04** | +1.74* | -0.41 | +3.16*** | short_put only |
| flow_R | +1.38 | -2.14** | -1.19 | -0.29 | +0.05 | -0.09 | none |

Features with no significant results in any strategy (iv, isk, slope_up, slope_dn, gex_B) omitted.

**Key findings:**

- `SPX_lrv_skew` is the only robust signal — survives BH correction for 4 of 6 strategies with the expected signs. Bear structures load negatively (down days hurt), butterfly/condor/short_put load positively (calm directional days help). Consistent with Vilkov's finding that realized skewness dominates realized variance.
- `liq_T` survives BH for short_put_spread only (t=+3.16, q<0.10). Tighter markets at the put spread leg strikes predict better outcomes.
- `SPX_lrv` survives BH for bear_put_spread. Down days correlate with high realized variance, hurting bear put spreads.
- `gex_mkt` does not survive BH despite t-stats of 2.1–2.3 for three strategies. Suggestive but not robust at 170 days.
- `flow_R` does not survive BH. The bull_call_spread result (t=-2.14) is likely noise at this sample size.
