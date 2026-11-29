"""Experiment context managers and type-specific metric loggers."""

from __future__ import annotations

import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generator

import mlflow

from experiment.tracking import (
    TRACKING_URI,
    get_git_commit,
    log_metric_safe,
    log_params_dict,
    setup_tracking,
)

if TYPE_CHECKING:
    import numpy as np


# ---------------------------------------------------------------------------
# Context managers
# ---------------------------------------------------------------------------

@contextmanager
def _experiment_run(
    experiment_name: str,
    experiment_type: str,
    run_name: str | None = None,
    params: dict | None = None,
    tracking_uri: str = TRACKING_URI,
    nested: bool = False,
) -> Generator[mlflow.ActiveRun, None, None]:
    setup_tracking(experiment_name, tracking_uri)
    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        mlflow.set_tag("experiment_type", experiment_type)
        commit = get_git_commit()
        if commit:
            mlflow.set_tag("git_commit", commit)
        if params:
            log_params_dict(params)
        yield run


def backtest_run(
    experiment_name: str,
    run_name: str | None = None,
    params: dict | None = None,
    tracking_uri: str = TRACKING_URI,
    nested: bool = False,
):
    return _experiment_run(
        experiment_name, "backtest", run_name, params, tracking_uri, nested,
    )


def regression_run(
    experiment_name: str,
    run_name: str | None = None,
    params: dict | None = None,
    tracking_uri: str = TRACKING_URI,
    nested: bool = False,
):
    return _experiment_run(
        experiment_name, "regression", run_name, params, tracking_uri, nested,
    )


def training_run(
    experiment_name: str,
    run_name: str | None = None,
    params: dict | None = None,
    tracking_uri: str = TRACKING_URI,
    nested: bool = False,
):
    return _experiment_run(
        experiment_name, "ml_training", run_name, params, tracking_uri, nested,
    )


# ---------------------------------------------------------------------------
# Metric loggers — call inside an active run
# ---------------------------------------------------------------------------

def log_backtest_metrics(summary: dict) -> None:
    """Log standard backtest summary metrics."""
    for key in [
        "sharpe_ratio", "max_drawdown_pct", "max_drawdown_amt",
        "max_drawdown_duration_days", "win_rate", "edge",
        "trade_count", "avg_winning_trade", "avg_losing_trade",
        "ending_portfolio_profit", "days_not_traded",
    ]:
        if key in summary:
            log_metric_safe(key, summary[key])


def log_regression_results(result: Any) -> None:
    """Log metrics from a statsmodels OLS result.

    Logs model-level metrics (R², F-stat, etc.) and per-coefficient
    estimates, p-values, and confidence intervals.  The full ``.summary()``
    text is saved as an artifact.
    """
    log_metric_safe("r_squared", result.rsquared)
    log_metric_safe("adj_r_squared", result.rsquared_adj)
    log_metric_safe("f_statistic", result.fvalue)
    log_metric_safe("f_pvalue", result.f_pvalue)
    log_metric_safe("nobs", result.nobs)
    log_metric_safe("df_model", result.df_model)

    conf = result.conf_int()
    for name in result.params.index:
        safe = name.replace(" ", "_")
        log_metric_safe(f"coef.{safe}", result.params[name])
        log_metric_safe(f"pvalue.{safe}", result.pvalues[name])
        log_metric_safe(f"ci_lower.{safe}", conf.loc[name, 0])
        log_metric_safe(f"ci_upper.{safe}", conf.loc[name, 1])

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "ols_summary.txt"
        path.write_text(str(result.summary()))
        mlflow.log_artifact(str(path))


def log_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> None:
    """Log classification metrics and confusion matrix artifact."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    log_metric_safe("accuracy", accuracy_score(y_true, y_pred))
    log_metric_safe("precision", precision_score(y_true, y_pred, zero_division=0))
    log_metric_safe("recall", recall_score(y_true, y_pred, zero_division=0))
    log_metric_safe("f1_score", f1_score(y_true, y_pred, zero_division=0))

    import matplotlib.pyplot as plt
    from experiment.artifacts import log_figure

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.matshow(cm, cmap="Blues")
    for (i, j), val in zip(
        ((i, j) for i in range(cm.shape[0]) for j in range(cm.shape[1])),
        cm.flatten(),
    ):
        ax.text(j, i, str(val), ha="center", va="center")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    log_figure(fig, "confusion_matrix")
    plt.close(fig)
