# AGENTS

This repository is for researching trading ideas.

## Markdown Front Matter

**Every markdown file written in this repo must include the following front matter at the top**, especially files in `docs/notes/`:

```markdown
---
created_at: YYYY-MM-DD
tags:
description:
---
```

Fill in `created_at` with the current date, `tags` with relevant topic tags (e.g. `backtest`, `spxw`, `options`) with a 3 tag max for any one note, and `description` with a one-line summary of the file's purpose.


## Code Style

- **No unicode characters in source code.** Use ASCII equivalents (e.g. `Jan-Nov` not `Jan–Nov`, `08:30-09:30` not `08:30–09:30`).

## Backtesting

### Harness Overview

Backtests use the custom harness in `src/backtest/`. See [`docs/notes/backtest_harness.md`](docs/notes/backtest_harness.md) for full module documentation, strategy API, portfolio API, and data source configuration.

Key modules:
- `BacktestEngine` — loads data, iterates bars, calls `strategy.step()`
- `Strategy` (ABC) — subclass and implement `_step(data_slice, timestamp)`
- `Portfolio` — tracks cash, positions, P&L; available as `self.portfolio` in `_step`
- `BacktestResult` — writes equity curve, drawdown chart, trades CSV, summary CSV

### File Organization

- **All backtest scripts go in a subfolder of `backtests/`**, not at the root of `backtests/`.
- Each subfolder represents a core research focus (e.g. `gex_wall_ic/`, `rv_iv_entry_ic/`).
- Multiple related scripts (e.g. parameter variants) can share one subfolder.
- Name subfolders to describe the research question, not the instrument alone.

```
backtests/
  gex_wall_ic/          ← iron condor entry near GEX walls
    ic_gex_wall_15pt.py
    ic_gex_wall_20pt.py
  rv_iv_entry_ic/       ← IV/RV ratio as IC entry filter
    rv_iv_entry_ic.py
```

### Output Directory

All backtest output (charts, CSVs, logs) must go to:

```
out/backtests/{subfolder-name}/
```

where `{subfolder-name}` matches the script's parent folder under `backtests/`. Set `out_dir` in the `BacktestEngine` call accordingly:

```python
engine = BacktestEngine(
    MyStrategy(),
    start_date=date(2025, 12, 15),
    end_date=date(2026, 8, 30),
    out_dir="./out/backtests/gex_wall_ic",   # matches backtests/gex_wall_ic/
    bar_size="30min",
)
```

### Writing a Strategy

1. Add `sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))` at the top (adjust depth to reach repo root from the subfolder).
2. Subclass `Strategy`, set `self.name`, `self.start_portfolio_amt`, and `self.data_sources`.
3. Implement `_step(self, data_slice, timestamp)` — do not override `step()`.
4. `self.portfolio` and `self.log` are injected by the engine before `run()` starts.

Minimal skeleton:

```python
import sys
from datetime import date, time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from backtest import BacktestEngine, Strategy


class MyStrategy(Strategy):
    def __init__(self):
        super().__init__()
        self.name = "my_strategy"
        self.start_portfolio_amt = 10_000.0
        self.data_sources = {
            "spxw_options": {"type": "minio", "root": "SPXW", "provider": "schwab"},
            "spx_1min":     {"type": "local", "loader": "spx_1min"},
        }

    def _step(self, data_slice: dict, timestamp) -> None:
        opts = data_slice["spxw_options"]
        candles = data_slice["spx_1min"]
        # ... strategy logic using self.portfolio and self.log ...


if __name__ == "__main__":
    BacktestEngine(
        MyStrategy(),
        start_date=date(2025, 12, 15),
        end_date=date(2026, 8, 30),
        out_dir="./out/backtests/my_research_focus",
        bar_size="30min",
    ).run()
```

### Data Sources

```python
# MinIO — SPXW options snapshots from tractatus-lakehouse
{"type": "minio", "root": "SPXW", "provider": "schwab"}

# MinIO with time filter and column projection (reduces I/O)
{"type": "minio", "root": "SPXW", "provider": "schwab",
 "before_time": time(12, 30),
 "columns": ["sampled_at", "expiration_date", "contract_type", "strike", "mark", "delta"]}

# Local — SPX/VIX intraday candles from tickrake ibkr-paper parquets
{"type": "local", "loader": "spx_1min"}   # options: spx_1min, spx_5min, vix_5min, vix9d_1min

# Local — arbitrary parquet
{"type": "local", "path": "/absolute/path/to/file.parquet"}
```

### Portfolio API

```python
self.portfolio.enter_position(key, premium, fees, max_risk, timestamp)
self.portfolio.exit_position(key, structure_pnl, fees, timestamp)
# self.portfolio.record_equity() is called automatically — do not call manually
```

- `premium`: credit received (positive) or debit paid (negative), in dollars
- `fees`: use `$1.25 × legs` for Schwab
- `max_risk`: `SPREAD_WIDTH * MULTIPLIER` (gross max loss, before credit)
- `structure_pnl`: spread outcome only, before fees

### Notes and Examples

- Full harness reference: [`docs/notes/backtest_harness.md`](docs/notes/backtest_harness.md)
- Working examples: `backtests/orb_backtest.py`, `backtests/iron_condor_verify.py`, `backtests/gex_wall_ic/`

If you encounter a technique that isn't obvious from these examples (e.g. multi-leg exit logic, intraday Greeks interpolation), write a short note in `docs/notes/` with a clear description and minimal code example. Keep example notes focused — one concept per file.


## Research Data

### Option Chain Snapshots

Option chain samples are stored in the **tractatus-lakehouse** MinIO bucket. Use
`src/util/minio.py` helpers (`get_duckdb_conn`, `option_parquet_uris`) to read them.

Path pattern inside the bucket:
```
s3://tractatus-lakehouse/options/schwab/YYYY/MM/DD/{root}_samples_YYYY-MM-DD.parquet
```

**Timestamps in these files are UTC.** Convert to Central Time (America/Chicago) after
loading before any time-of-day logic or display.
**Never read from the local tickrake collector directory
(`~/.tickrake/data/options/`) unless the user explicitly asks you to.** The
lakehouse is the authoritative source for option chain data.

### SPX / Equity Candle Data (IBKR)

Candle data lives in the **tractatus-iceberg** Iceberg lakehouse (`tractatus.candles` table),
partitioned by `interval`. Dataset classes in `datasets/candles/` read from this table.

**Before running any backtest that uses candle data, verify the date range is populated.**
If data is missing, `CandleDataset.open()` will raise `DataNotAvailableError` with the exact
command to run. Fetch missing data explicitly using the **tractatus CLI**:

```bash
# Fetch 5-minute SPX candles for a date range
tractatus fetch candles --symbol SPX --freq 5min --start-date 2026-01-01 --end-date 2026-03-31

# Fetch 1-minute candles with verbose output
tractatus fetch candles --symbol AAPL --freq 1min --start-date 2026-11-01 --verbose
```

| Option | Description | Examples |
|--------|-------------|----------|
| `--symbol` | Ticker or index symbol | `SPX`, `VIX`, `SPY`, `AAPL` |
| `--freq` | Bar frequency | `1min`, `5min`, `1h`, `daily` |
| `--start-date` | Start date (YYYY-MM-DD) | `2026-01-01` |
| `--end-date` | End date (YYYY-MM-DD, defaults to today) | `2026-03-31` |
| `--verbose` / `-v` | Show progress | |

The command is **idempotent** -- it skips chunks that already exist in the Iceberg table. Data lands in the `candles` Iceberg table partitioned by `interval`. Requires a running IBKR TWS/Gateway connection (port 4002 for paper, 4001 for live).

---

## Datasets

Reusable data pipelines live in `datasets/`. Each dataset is a subfolder containing a `dataset.py` file with a class that subclasses `src/data/Dataset.py`.

### When to Create a Dataset

Create a dataset whenever an experiment or backtest needs data from MinIO. Datasets make data loading reproducible, log provenance to MLflow, and can be shared across experiments.

### Data Source Conventions

- **Options data** -- query from `tractatus-lakehouse` (the human-readable cache bucket) via DuckDB + MinIO:
  ```python
  FROM read_parquet('s3://tractatus-lakehouse/options/schwab/2026/*/*/SPXW_samples_*.parquet')
  ```
- **Candle data** -- query from `tractatus-iceberg` (the Iceberg lakehouse) via DuckDB + Iceberg catalog, or use local parquets at `~/.tickrake/data/candles/`

### File Organization

```
datasets/
  spxw-schwab-2026/
    dataset.py          # SpxwSchwab2026(Dataset)
  spx-5min-candles/
    dataset.py          # Spx5MinCandles(Dataset)
  es-daily/
    dataset.py          # EsDaily(Dataset)
```

### Writing a Dataset

Subclass `Dataset`, define the query, and implement `load()`:

```python
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from data.Dataset import Dataset
from util.minio import get_duckdb_conn

QUERY = """\
SELECT strike, delta, gamma, open_interest, sampled_at
FROM read_parquet('s3://tractatus-lakehouse/options/schwab/2026/*/*/SPXW_samples_*.parquet')
WHERE ...
"""

class MyDataset(Dataset):
    def __init__(self):
        super().__init__(
            query=QUERY,
            source="duckdb+minio (tractatus-lakehouse/schwab)",
            description="One-line description of what this dataset contains",
        )

    def load(self) -> pd.DataFrame:
        conn = get_duckdb_conn()
        try:
            self.df = conn.execute(QUERY).df()
        finally:
            conn.close()
        return self.df
```

Use `dataset.log_to_mlflow("name")` inside an MLflow run to log provenance.

---

## Experiments and MLflow

### MLflow Server

MLflow runs locally in Docker on **port 5005** (`http://127.0.0.1:5005`).

### Experiment Organization

Experiments live in `experiments/` with a category prefix that maps to the MLflow experiment name:

```
experiments/
  quant/                  ← quantitative finance research
    gamma-fragility/
      run.py              # EXPERIMENT = "quant/gamma-fragility"
  backtest/               ← backtest-focused experiments
  ml/                     ← machine learning experiments
```

The `EXPERIMENT` string (e.g. `"quant/gamma-fragility"`) becomes the MLflow experiment name, so the prefix organizes results in the MLflow UI.

### Tracking Utilities (`src/experiment/`)

The `src/experiment/` module provides:

- **Context managers** -- wrap runs with the right experiment type:
  ```python
  from experiment.contexts import regression_run, backtest_run, training_run

  with regression_run("quant/gamma-fragility", run_name="autocorr-1dte"):
      # log metrics, datasets, artifacts inside here
  ```
- **Metric loggers** -- type-specific helpers:
  - `log_regression_results(model)` -- logs R-squared, coefficients, p-values, OLS summary artifact
  - `log_backtest_metrics(summary)` -- logs sharpe, drawdown, win rate, etc.
  - `log_classification_metrics(y_true, y_pred)` -- logs accuracy, precision, recall, confusion matrix
- **Artifact helpers** (`experiment.artifacts`):
  - `log_figure(fig, name)` -- matplotlib figure as PNG
  - `log_dataframe(df, name)` -- DataFrame as CSV or parquet
  - `log_json(data, name)` -- dict/list as JSON
- **Safe logging** -- `log_metric_safe(key, value)` handles None/NaN/Inf gracefully
- **CLI** -- query runs from the terminal:
  ```bash
  python -m experiment list-experiments
  python -m experiment list-runs quant/gamma-fragility
  python -m experiment get-run <run-id>
  python -m experiment compare <run-id-1> <run-id-2>
  ```

### Writing an Experiment

1. Create `experiments/{prefix}/{name}/run.py`
2. Define datasets in `datasets/` (or reuse existing ones)
3. Use a context manager for each run, log datasets and results inside it
4. **Call `dataset.log_to_mlflow("name")` inside each run context** so the dataset appears in the MLflow UI Dataset column. If the backtest engine loads data internally, instantiate the relevant `Dataset` class, call `load()`, and log it explicitly -- do not skip this step.
5. Add a `README.md` in the experiment folder (see below)

See `experiments/quant/gamma-fragility/run.py` for a complete example.

### Experiment README

Every experiment folder must include a `README.md` with the following sections:

```markdown
---
created_at: YYYY-MM-DD
tags: [...]
description: one-line summary
---

# Title

## Hypothesis

Short description of the goal of the experiment.

## Data

Description of the data used, including source paths.

## Experiments

Description of which runs are executed in `run.py` (or other scripts) and what each tests.

## Outputs

Description of the expected MLflow artifacts (charts, CSVs, metrics, regression summaries).
```

### Backtests and MLflow

The backtest harness (`src/backtest/`) and MLflow tracking (`src/experiment/`) are separate modules. To report backtest results to MLflow:

```python
from experiment.contexts import backtest_run
from experiment.contexts import log_backtest_metrics

with backtest_run("backtest/my-strategy", run_name="baseline", params={...}):
    result = engine.run()
    log_backtest_metrics(result.summary)
    # optionally log charts/artifacts from out/ directory
```

### Reference Papers

PDFs of papers being reproduced or referenced are in `papers/`. When implementing an experiment based on a paper, note which paper it reproduces in the experiment's docstring.

---

## Agent Workflow

When tackling experimental tasks (building datasets, running experiments, analyzing results), the orchestrator agent should **delegate to worker subagents** for parallelizable subtasks such as:

- Building or updating dataset classes
- Writing experiment scripts
- Running experiments and collecting results
- Analyzing MLflow output and comparing runs

Keep the orchestrator focused on planning and sequencing; let workers handle implementation.

---

## Skills

Use `skillex` for skill management.

- Find available skills with `skillex list`.
- Install skills with `skillex pull <skill-name> --agent codex`.
- Update skills with `skillex update <skill-name> --agent codex`.

Use `skillex` first when the task is to install, update, or discover shared skills.

This repo also vendors Python workflow skills locally under `skills/`. Prefer these local copies for Python project setup, testing, and code-quality work in this repository:

- `skills/python-project-setup`
- `skills/python-testing`
- `skills/python-code-quality`

Use the `quant-studies` skill for designing, running, and iterating on cross-sectional equity backtests and related study workflows in this repository.
