---
created_at: 2026-12-04
tags: [spxw, options, 0dte, reference]
description: Key empirical results from Vilkov (2026) relevant to comparing against this replication.
---

# Vilkov (2026) — Key Results for Comparison

Source: Vilkov (2026), "0DTE Trading Rules," SSRN 4641356. Sample: Sep 2016 – Feb 2026 (~2,300 trading days). Entry: 10:00 ET. Exit: 16:00 ET official SPX close. Strike selection: Akima-interpolated moneyness grid 0.98–1.02 in steps of 0.001. Net PNL: half-spread + 0.5bp slippage/fee per leg.

## 1. Unconditional PNL (Table 3)

Mid-quote and implementable (half-spread + 0.5bp) strategy means and Sharpe ratios, annualized. Near-ATM moneyness aggregated equally across configurations.

| Strategy | Mean (mid, % spot) | Mean (net, % spot) | SR (mid) | SR (net) |
|---|---|---|---|---|
| Strangle/Straddle | -0.0046 | -0.0097 | -0.20 | -0.42 |
| Iron Butterfly/Condor | -0.0030 | -0.0082 | -0.24 | -0.65 |
| Risk Reversal | +0.0141 | +0.0090 | +0.54 | +0.35 |
| Bull Call Spread | -0.0062 | -0.0115 | -0.22 | -0.41 |
| Call Ratio Spread | -0.0105 | -0.0158 | -0.40 | -0.60 |
| Bear Put Spread | +0.0074 | +0.0022 | +0.27 | +0.08 |
| Put Ratio Spread | +0.0168 | +0.0115 | +0.72 | +0.49 |

**Key point:** Even before costs, most strategies lose money. After costs, only Risk Reversal and Put Ratio Spread hold positive net Sharpe. Bear Put Spread nearly breaks even at +0.08. These are full-sample means and mask substantial regime variation.

## 2. Tail Risk (Table 4)

Net of half-spread + 0.5bp. All in % of underlying per day.

| Strategy | Skewness | ES 1% | Worst Day | Max DD | Loss Prob (%) |
|---|---|---|---|---|---|
| Strangle/Straddle | +4.62 | 1.28 | -2.51 | -23.47 | 70.4 |
| Iron Butterfly/Condor | -0.47 | 0.59 | -0.71 | -15.52 | 45.0 |
| Risk Reversal | +5.55 | 1.82 | -3.64 | -8.21 | 36.5 |
| Bull Call Spread | +0.35 | 0.90 | -0.98 | -21.47 | 54.8 |
| Call Ratio Spread | -2.05 | 1.44 | -5.75 | -26.45 | 53.5 |
| Bear Put Spread | +0.70 | 0.83 | -0.86 | -13.29 | 61.5 |
| Put Ratio Spread | +0.47 | 0.82 | -2.19 | -9.06 | 59.1 |

**Key point:** Loss probability exceeds 50% for most strategies. ES1% (1% expected shortfall) is 0.6–1.8% of spot per day, dwarfing mean daily PNL. Vilkov's takeaway: mean PNL is an inadequate summary statistic — tail risk dominates.

## 3. Factor Regressions (Table 5 / Table 6)

OLS of daily strategy PNL on realized and implied moments, pooled across moneyness with combo fixed effects, date-clustered SEs. Coefficients are raw (not standardized). BH-adjusted q-values in parentheses where relevant.

**Panel A (RV only):** Realized variance alone explains almost nothing. Adj. R^2 peaks at 4.8% (Put Ratio Spread). RV sign is negative for call structures (more variance = more down moves = worse for bull spreads) and positive for put structures.

**Panel B (RV + RS):** Adding realized skewness (RS) materially improves fit for directional strategies. Risk Reversal adj. R^2 jumps to 33.5%; Bull Call Spread to 18.0%; Bear Put Spread to 18.7%. RS is the dominant channel for asymmetric structures.

**Panel D (IV + IS + RV + RS):** Full model. Selected coefficients after BH adjustment:

| Strategy | Key variable | Coef | t (clustered) | q-value (BH) |
|---|---|---|---|---|
| Risk Reversal | RS | +0.157 | +7.38 | 0.000 |
| Bull Call Spread | RS | +0.155 | +8.83 | 0.000 |
| Bear Put Spread | RS | -0.157 | -8.91 | 0.000 |
| Put Ratio Spread | RS | -0.090 | -6.40 | 0.000 |
| Iron Condor | IV | +0.005 | +2.04 | 0.019 |
| Call Ratio Spread | RS | +0.065 | +2.94 | 0.007 |

**Key point:** Realized skewness (direction of the index move) is the most significant and BH-robust predictor across strategies. Realized variance alone is weak. Implied variance (IV) adds modest incremental fit for vol-focused structures.

## 4. Conditional OOS Performance (Table 10)

Strict expanding-window logistic regression (252-day minimum burn-in). Features: contemporaneous IV, IS, slope proxies, lagged realized SPX moments, lagged strategy PNL. One representative near-ATM moneyness per strategy. OOS period: Apr 2019 – Feb 2026 (~1,061 days). Net of half-spread + 0.5bp.

| Strategy | Hit Rate (%) | Brier | Mean Net (bps) | SR Net |
|---|---|---|---|---|
| Put Ratio Spread | 67.1 | 0.225 | +2.58 | +1.26 |
| Strangle/Straddle | 71.8 | 0.197 | +2.17 | +0.70 |
| Iron Butterfly/Condor | 63.9 | 0.227 | +0.45 | +0.82 |
| Risk Reversal | 74.5 | 0.183 | -0.37 | -0.09 |
| Bull Call Spread | 57.9 | 0.245 | +0.28 | +0.21 |
| Bear Put Spread | 64.0 | 0.233 | +0.47 | +0.36 |
| Call Ratio Spread | 58.9 | 0.245 | -0.32 | -0.13 |

Conditional rules help selectively. Put Ratio Spread is the strongest at SR +1.26. Iron Butterfly/Condor at +0.82. Risk Reversal and Call Ratio Spread are unattractive after conditioning. The logistic binary classifier (hard mapping) dominates direct return prediction across all model families tested.

## 5. Portfolio OOS Performance (Table 11)

Rolling 252-day window, same benchmark logistic model. Equal-weight baskets.

| Basket | Mean Net (bps) | SR Net | Hit Rate (%) |
|---|---|---|---|
| Top 3 by Mean Net PNL | +1.95 | +1.17 | 69.4 |
| Top 3 by SR Net | +1.59 | +1.27 | 61.3 |
| All strategies | +0.92 | +1.01 | 59.8 |

Diversification across strategies meaningfully improves Sharpe. Even the all-strategies basket reaches SR +1.01. The top-3-by-SR basket (Put Ratio Spread, Iron Butterfly/Condor, Strangle/Straddle) reaches +1.27.

## 6. Comparison

| Vilkov feature | Status in replication |
|---|---|
| Put Ratio Spread, Strangle, Risk Reversal, Call Ratio Spread strategies | Not implemented: replication covers call_spread, put_spread, iron_condor, iron_butterfly only |
| Entry time 10:00 ET | Replaced by last snapshot in [08:30, 09:30 CT] (~09:30–10:30 ET) |
| Moneyness grid 0.98–1.02 with Akima interpolation | Replaced by delta-based strike selection |
| Official 16:00 ET SPX close for settlement | Replaced by 14:59 CT SPX 1-min candle close |
| 252-day OOS burn-in | Replaced by 60-day burn-in (data constraint) |
| Rolling window conditional model | Replaced by expanding window only (data constraint) |
| VIX-style IV integral | Replaced by ATM mid-IV approximation |
| Semivariance-based IS | Replaced by (put_iv_0.99 - call_iv_1.01) / ATM_IV |
| Combo fixed effects in regressions | Not used: single delta-based config per strategy, no fixed effects |
| Equal-weight strategy baskets | Implemented: all four strategies, non-trading days contribute 0 |
