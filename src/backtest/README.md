---
created_at: 2026-12-14
tags: [backtest, execution]
description: Backtest harness development notes and planned improvements.
---

# Backtest Harness

## TODO

- Add order handling for market, limit, and stop orders, including pending
  orders and explicit fill conditions.
- Model slippage when orders fill, with assumptions configurable by strategy
  or execution model.

## Walk-forward backtests

Build rolling folds in exchange sessions, then supply two callbacks. The final
validation window uses the remaining sessions if it is shorter than requested.
All end dates are exclusive.

```python
from datetime import date

from backtest import BacktestEngine
from backtest.walk_forward import build_walk_forward_folds, run_walk_forward

# Supply MyStrategy and estimate_cutoff in your experiment.
def fit(start_date, end_date):
    return {"cutoff": float(estimate_cutoff(start_date, end_date))}


def make_engine(*, start_date, end_date, params, out_dir):
    return BacktestEngine(
        MyStrategy(**params),
        start_date=start_date,
        end_date=end_date,
        out_dir=out_dir,
        bar_size="5min",
    )


folds = build_walk_forward_folds(
    date(2024, 1, 1), date(2025, 1, 1), train_sessions=120, validation_sessions=20
)
run_walk_forward(folds, fit, make_engine, out_dir="out/backtests/my-experiment/walk-forward")
```

`fit` runs once per fold and returns JSON-compatible parameters using the
training window. For a fixed strategy it can return `{}`. `make_engine`
constructs a fresh strategy and engine for each of the two backtests, using
the same fitted parameters. Add any pricing and settlement configuration
your strategy requires when constructing the engine.

Each fold has `train/` and `validation/` directories with the usual backtest
outputs. The top-level `manifest.json` records the fold dates, fitted
parameters, and run directories.

## Generating option chains

`ChainConfig` enables automatic generation for one configured option dataset.
Both the option and underlying datasets must be present in `strategy.datasets`.
The provider identifies the option source; if the dataset exposes a `provider`
attribute, it must match the configuration. Providers are specified as values,
not built into the generator.

```python
from backtest import BacktestEngine, ChainConfig, ChainMarkProvider

chain = ChainConfig(
    option_dataset="options",
    underlying_dataset="spx_1min",
    provider="my_provider",
    method="direct_price",  # or "iv_curve"
    dtes=(0, 7),            # exact calendar days to expiration
)

engine = BacktestEngine(
    strategy,
    start_date=start_date,
    end_date=end_date,
    bar_size="5min",
    option_chain=chain,
    price_provider=ChainMarkProvider("options", fallback=my_equity_price_provider),
)
```

The strategy receives the generated chain as `data_slice["options"]`. The
mark provider reads option marks from that chain and delegates other
instruments to the optional fallback. The portfolio continues to own positions
and accounting. Without `option_chain`, datasets pass through unchanged.
A custom generator can instead be injected using `chain_generator`.

The option dataset requires `sampled_at`, `expiration_date`, `contract_type`,
`strike`, and trade-bar `open`, `high`, `low`, and `close`. The underlying
dataset requires a timezone-aware minute-bar index and `close`. Bar timestamps
represent bar starts: only completed minute bars are used at each step. The
latest trade per contract is selected from the last minute for 0DTE or the last
10 minutes for other expirations. DTEs are exact calendar-day offsets; held
cash-settled options for the configured `symbol` are included as well. At
expiration, the engine settles positions before generating a new chain.

The configured provider, decision time, expiry, observed prices, underlying,
fit settings, and strike nodes identify a curve in SQLite. The default cache is
`~/.research/backtest/option_curves.sqlite`; use `cache_path` to change it. The
cache stores fitted call-price nodes, not raw bars or derived Greeks and quotes.
A cache miss fits and saves a curve; a matching later run reuses it. Fitted
nodes remain subject to no-arbitrage checks when read from the cache.

Defaults are a 150-point range around spot, five-point spacing, a 4% annual
rate, and a forward estimated from up to five matched call/put pairs nearest
spot. `width`, `step`, `rate`, and `symbol` are configurable. Additional held
strikes extend the grid. The direct-price method uses the research fit's
8-15 delta weighting and IV-curve anchor; the `iv_curve` method interpolates
observed IVs first. Both use European cash-settled option pricing and generate
`mark`, `iv`, `delta`, `gamma`, `vega`, `theta`, and `rho`. Vega and rho are
per one percentage point; theta is per calendar day. When an individual modeled
price has no solvable IV, its IV and Greeks are missing; a held strike with no
solvable IV raises an error. Observations that cannot produce an IV are marked
`rejected` and excluded from fitting; original fields use the `observed_`
prefix. This includes original OHLC and timestamps where available.

`bid` and `ask` are **estimates**, not recovered historical quotes. Their full
spread is the median high-low range of the five nearest usable observations on
the same option side and expiration, with a default minimum of 0.05 index
points. `neighbors` and `minimum_spread` are configurable. The spread is
centered on the mark and narrowed if needed to keep the bid nonnegative. The
OHLC range measures trade-price movement and does not identify the actual
bid/ask spread. No execution or fill model is implied.

Missing data, unsupported exercise or settlement settings, insufficient valid
observations, fitting failures, and arbitrage violations raise contextual
errors rather than silently switching models. Only European, cash-settled
options are supported by this generator.
