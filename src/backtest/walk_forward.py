"""Walk-forward evaluation for backtests."""

from dataclasses import dataclass
from datetime import date, timedelta
from .market_calendar import is_session
from pathlib import Path
import json

@dataclass(frozen=True)
class WalkForwardFold:
    """Training and validation date ranges with exclusive end dates."""

    train_start: date
    train_end: date
    validation_start: date
    validation_end: date


def build_walk_forward_folds(
    start_date: date,
    end_date: date,
    train_sessions: int,
    validation_sessions: int,
) -> list[WalkForwardFold]:
    """Build rolling folds with a potentially shorter final validation window."""
    if end_date <= start_date:
        raise ValueError("end_date must be after start_date")
    if train_sessions < 1 or validation_sessions < 1:
        raise ValueError("Training and validation sizes must be positive")

    sessions = []
    day = start_date
    while day < end_date:
        if is_session(day):
            sessions.append(day)
        day += timedelta(days=1)

    folds = []
    for split in range(train_sessions, len(sessions), validation_sessions):
        stop = split + validation_sessions
        folds.append(
            WalkForwardFold(
                train_start=sessions[split - train_sessions],
                train_end=sessions[split],
                validation_start=sessions[split],
                validation_end=sessions[stop] if stop < len(sessions) else end_date,
            )
        )

    return folds


def run_walk_forward_fold(fold, fit, make_engine, fold_dir: Path):
    """Fit on the training dates and run both backtests with the fitted parameters."""
    params = fit(fold.train_start, fold.train_end)

    train_run_dir = make_engine(
        start_date=fold.train_start,
        end_date=fold.train_end,
        params=params,
        out_dir=fold_dir / "train",
    ).run()

    validation_run_dir = make_engine(
        start_date=fold.validation_start,
        end_date=fold.validation_end,
        params=params,
        out_dir=fold_dir / "validation",
    ).run()

    return params, train_run_dir, validation_run_dir


def run_walk_forward(folds, fit, make_engine, out_dir: str | Path):
    """Run the folds and collect their fitted parameters and output paths."""
    experiment_dir = Path(out_dir)
    results = []

    for fold_number, fold in enumerate(folds, start=1):
        params, train_run_dir, validation_run_dir = run_walk_forward_fold(
            fold,
            fit,
            make_engine,
            experiment_dir / f"fold_{fold_number:03d}",
        )
        results.append(
            {
                "fold_number": fold_number,
                "fold": fold,
                "params": params,
                "train_run_dir": train_run_dir,
                "validation_run_dir": validation_run_dir,
            }
        )

    manifest = []
    for result in results:
        fold = result["fold"]
        manifest.append(
            {
                "fold_number": result["fold_number"],
                "train_start": fold.train_start.isoformat(),
                "train_end_exclusive": fold.train_end.isoformat(),
                "validation_start": fold.validation_start.isoformat(),
                "validation_end_exclusive": fold.validation_end.isoformat(),
                "params": result["params"],
                "train_run_dir": str(result["train_run_dir"]),
                "validation_run_dir": str(result["validation_run_dir"]),
            }
        )

    experiment_dir.mkdir(parents=True, exist_ok=True)
    (experiment_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    return results
