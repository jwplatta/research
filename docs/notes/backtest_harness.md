---
created_at: 2026-12-14
tags: [backtest, options]
description: Current backtest harness API, timing semantics, limitations, and experiment usage.
---

# Backtest harness

The harness in `src/backtest/` drives strategies over datasets and writes trade,
summary, and chart artifacts. It does not perform option pricing or infer implied
volatility. The implementation is the authority if older examples or repository
instructions disagree with this document.

## Components and lifecycle

- `Strategy`: subclass it, set `name`, `start_portfolio_amt`, and `datasets`,
  and implement `_step(data_slice, timestamp)`. `step()` calls `_step()` and
  then records equity. Do not override `step()`.
- `BacktestEngine`: constructs the portfolio, opens datasets, calls
  `load_day(date)` for each calendar day in `[start_date, end_date)`, skips a
  day if any dataset returns `None`, and closes datasets after iteration.
- `Portfolio`: records cash, reserved risk, open positions, closed trades, and
  equity snapshots. Strategies are responsible for entries and exits.
- `BacktestResult`: aggregates equity to the last recorded value per day and
  writes charts, trade CSV, and summary CSV. `run()` returns `None`;
  `BacktestResult(strategy, out_dir, logger).summary_as_dict()` can read the
  resulting portfolio. No output is produced when equity history is empty.
- `logger` and `charts/`: provide logging and plots. Each run creates a
  timestamped directory inside `out_dir` for its log and artifacts.

Datasets implement `open(start, end)`, `load_day(trade_date)`, and `close()`;
see `src/data/Dataset.py` and `src/datasets/`. Streaming datasets can load only
the needed day and columns. The engine does not infer a calendar from data.
Dataset opening happens before the cleanup `try` block: an error during `open`
can leave an earlier dataset open. Day and bucket skips are logged at DEBUG.

## Timing and lookahead

Supported bar sizes are `1min`, `5min`, `30min`, and `1d`. The engine's
`timezone` argument defaults to `America/Chicago` and accepts an
IANA timezone such as `America/New_York` or `UTC`. Strategy steps, price and
settlement providers, and equity snapshots receive timestamps in that timezone.
The underlying US regular session remains 09:30-16:00 New York time (08:30-15:00
Central), regardless of the selected display timezone. Intraday steps are labeled
with the bucket **end** and receive cumulative rows with `sampled_at` or a
timezone-aware index at or before that time. The first 5-minute step is at
08:35 Central (09:35 Eastern). Frames without a recognized timestamp form are rejected.
Empty bucket slices are skipped. Dataset timestamps and the availability of
completed candle bars need to be checked independently.

Daily mode passes observations through the US session close. The engine does
not model holidays or early closes itself.

## Portfolio accounting and position IDs

For instrument-level accounting, construct `Instrument` and `Leg` objects and
open a group with `portfolio.open_position(legs, prices, fees, max_risk,
timestamp)`. Quantities are positive for long holdings and negative for short
holdings; set the contract multiplier explicitly (normally 100 for US equity
options). The price mapping contains per-unit fill prices. The returned position
ID identifies its immutable legs and entry prices via `get_position(id)`.
Option legs within a position must have the same expiration; positions with
multiple option expiration dates are not yet supported.
`close_position(id, prices, fees, timestamp)` closes the entire group at the
supplied per-leg fill prices. The portfolio records cash flows and net P&L.

Pass `price_provider` to `BacktestEngine`. It is a callable taking
`(instrument, data_slice, timestamp)` and returning a current per-unit mark or
`None`. It must use only observations available at the timestamp and should
apply the intended freshness rules. The strategy sees marks before its step;
positions are marked again after the step and then equity is recorded. Marks
and execution fills are independent.

For cash-settled options, set `settlement="cash"` on each option instrument
and provide `settlement_provider(instrument, data_slice, timestamp)` to the
engine. At 16:00 ET on expiration day, the engine invokes
`backtest.expiration.settle_expired_options` before the strategy step. The
provider returns the underlying's settlement value (or `None` if unavailable);
the module calculates leg intrinsic values and closes the position with zero
settlement fees. Missing values, missed expiration, physical or
unspecified settlement, and positions mixing options with equities raise an
error. Early-close sessions and options with other settlement times are not
modeled. Expired positions left open at the end of the run also raise an error.

Equity is cash plus the signed market value of all instrument-level legs. A
missing mark makes that step's equity NaN, without silently carrying an old
price. If any step has unavailable equity, trade output is saved, but the
summary and equity charts are omitted. The per-step equity CSV includes missing
values. The provider determines mark conventions;
last trades, midpoints, and executable prices have different meanings.

The previous `enter_position` / `exit_position` cash-flow API remains available
for existing strategies, but those positions carry entry value rather than
current marks. `open_positions` and `get_position` describe the new
instrument-level positions only. Existing strategies must migrate to the new
API and use a price provider before their open positions are marked to market.

The summary uses daily dollar equity changes for its annualized Sharpe-like
ratio, rather than percentage returns. Drawdown begins at the first recorded
daily equity, not necessarily starting capital. `days_not_traded` counts unique
entry timestamps for closed trades rather than unique calendar dates, so it can
be incorrect with multiple entries on one day.
