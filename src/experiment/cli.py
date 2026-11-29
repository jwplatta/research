"""CLI for querying MLflow experiments and runs."""

from __future__ import annotations

import argparse
import sys

import mlflow
from rich.console import Console
from rich.table import Table

from experiment.tracking import TRACKING_URI

console = Console()


def _setup(uri: str) -> None:
    mlflow.set_tracking_uri(uri)


def cmd_list_experiments(args: argparse.Namespace) -> None:
    _setup(args.tracking_uri)
    experiments = mlflow.search_experiments()
    table = Table(title="Experiments")
    table.add_column("ID", style="dim")
    table.add_column("Name")
    table.add_column("Runs", justify="right")
    for exp in sorted(experiments, key=lambda e: e.name):
        if exp.name == "Default":
            continue
        runs = mlflow.search_runs(
            experiment_ids=[exp.experiment_id], max_results=1
        )
        run_count = len(
            mlflow.search_runs(experiment_ids=[exp.experiment_id])
        )
        table.add_row(exp.experiment_id, exp.name, str(run_count))
    console.print(table)


def cmd_list_runs(args: argparse.Namespace) -> None:
    _setup(args.tracking_uri)
    exp = mlflow.get_experiment_by_name(args.experiment)
    if exp is None:
        console.print(f"[red]Experiment '{args.experiment}' not found[/red]")
        sys.exit(1)

    runs_df = mlflow.search_runs(
        experiment_ids=[exp.experiment_id],
        max_results=args.limit,
        order_by=["start_time DESC"],
    )
    if runs_df.empty:
        console.print("[dim]No runs found[/dim]")
        return

    table = Table(title=f"Runs: {args.experiment}")
    table.add_column("Run ID", style="dim", max_width=12)
    table.add_column("Name")
    table.add_column("Status")
    table.add_column("Start Time", style="dim")

    metric_cols = [c for c in runs_df.columns if c.startswith("metrics.")]
    for col in sorted(metric_cols)[:8]:
        table.add_column(col.removeprefix("metrics."), justify="right")

    for _, row in runs_df.iterrows():
        values = [
            row["run_id"][:12],
            str(row.get("tags.mlflow.runName", "")),
            row["status"],
            str(row["start_time"])[:19] if "start_time" in row else "",
        ]
        for col in sorted(metric_cols)[:8]:
            val = row.get(col)
            values.append(f"{val:.4f}" if isinstance(val, float) else str(val or ""))
        table.add_row(*values)

    console.print(table)


def cmd_get_run(args: argparse.Namespace) -> None:
    _setup(args.tracking_uri)
    client = mlflow.tracking.MlflowClient()

    # Support partial run IDs
    if len(args.run_id) < 32:
        runs = mlflow.search_runs(search_all_experiments=True)
        matches = runs[runs["run_id"].str.startswith(args.run_id)]
        if matches.empty:
            console.print(f"[red]No run matching '{args.run_id}'[/red]")
            sys.exit(1)
        run_id = matches.iloc[0]["run_id"]
    else:
        run_id = args.run_id

    run = client.get_run(run_id)

    console.print(f"\n[bold]Run:[/bold] {run.info.run_id}")
    console.print(f"[bold]Name:[/bold] {run.data.tags.get('mlflow.runName', '')}")
    console.print(f"[bold]Status:[/bold] {run.info.status}")
    console.print(f"[bold]Experiment:[/bold] {client.get_experiment(run.info.experiment_id).name}")

    if run.data.params:
        console.print("\n[bold]Parameters:[/bold]")
        param_table = Table(show_header=False, box=None, padding=(0, 2))
        param_table.add_column("Key", style="cyan")
        param_table.add_column("Value")
        for k, v in sorted(run.data.params.items()):
            display_v = v if len(v) <= 80 else v[:77] + "..."
            param_table.add_row(k, display_v)
        console.print(param_table)

    if run.data.metrics:
        console.print("\n[bold]Metrics:[/bold]")
        metric_table = Table(show_header=False, box=None, padding=(0, 2))
        metric_table.add_column("Key", style="green")
        metric_table.add_column("Value", justify="right")
        for k, v in sorted(run.data.metrics.items()):
            metric_table.add_row(k, f"{v:.6f}")
        console.print(metric_table)

    artifacts = client.list_artifacts(run_id)
    if artifacts:
        console.print("\n[bold]Artifacts:[/bold]")
        for art in artifacts:
            console.print(f"  {art.path} ({art.file_size or '?'} bytes)")


def cmd_compare(args: argparse.Namespace) -> None:
    _setup(args.tracking_uri)
    client = mlflow.tracking.MlflowClient()

    runs = []
    for rid in [args.run_id_1, args.run_id_2]:
        if len(rid) < 32:
            all_runs = mlflow.search_runs(search_all_experiments=True)
            matches = all_runs[all_runs["run_id"].str.startswith(rid)]
            if matches.empty:
                console.print(f"[red]No run matching '{rid}'[/red]")
                sys.exit(1)
            rid = matches.iloc[0]["run_id"]
        runs.append(client.get_run(rid))

    all_metrics = sorted(set(runs[0].data.metrics) | set(runs[1].data.metrics))
    table = Table(title="Run Comparison")
    table.add_column("Metric")
    name0 = runs[0].data.tags.get("mlflow.runName", runs[0].info.run_id[:12])
    name1 = runs[1].data.tags.get("mlflow.runName", runs[1].info.run_id[:12])
    table.add_column(name0, justify="right")
    table.add_column(name1, justify="right")
    table.add_column("Δ", justify="right")

    for m in all_metrics:
        v0 = runs[0].data.metrics.get(m)
        v1 = runs[1].data.metrics.get(m)
        s0 = f"{v0:.6f}" if v0 is not None else "-"
        s1 = f"{v1:.6f}" if v1 is not None else "-"
        delta = ""
        if v0 is not None and v1 is not None:
            d = v1 - v0
            delta = f"{d:+.6f}"
        table.add_row(m, s0, s1, delta)

    console.print(table)


def cmd_search(args: argparse.Namespace) -> None:
    _setup(args.tracking_uri)
    kwargs = {"filter_string": args.filter, "max_results": args.limit}
    if args.experiment:
        exp = mlflow.get_experiment_by_name(args.experiment)
        if exp is None:
            console.print(f"[red]Experiment '{args.experiment}' not found[/red]")
            sys.exit(1)
        kwargs["experiment_ids"] = [exp.experiment_id]
    else:
        kwargs["search_all_experiments"] = True

    runs_df = mlflow.search_runs(**kwargs)
    if runs_df.empty:
        console.print("[dim]No runs match the filter[/dim]")
        return

    table = Table(title=f"Search: {args.filter}")
    table.add_column("Run ID", style="dim", max_width=12)
    table.add_column("Experiment")
    table.add_column("Name")

    metric_cols = [c for c in runs_df.columns if c.startswith("metrics.")]
    for col in sorted(metric_cols)[:6]:
        table.add_column(col.removeprefix("metrics."), justify="right")

    client = mlflow.tracking.MlflowClient()
    for _, row in runs_df.iterrows():
        exp_name = client.get_experiment(row["experiment_id"]).name
        values = [
            row["run_id"][:12],
            exp_name,
            str(row.get("tags.mlflow.runName", "")),
        ]
        for col in sorted(metric_cols)[:6]:
            val = row.get(col)
            values.append(f"{val:.4f}" if isinstance(val, float) else str(val or ""))
        table.add_row(*values)

    console.print(table)


def main():
    parser = argparse.ArgumentParser(
        prog="experiment",
        description="Query MLflow experiments and runs",
    )
    parser.add_argument(
        "--tracking-uri",
        default=TRACKING_URI,
        help=f"MLflow tracking URI (default: {TRACKING_URI})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list-experiments", help="List all experiments")

    p_runs = sub.add_parser("list-runs", help="List runs for an experiment")
    p_runs.add_argument("experiment", help="Experiment name")
    p_runs.add_argument("--limit", type=int, default=20)

    p_get = sub.add_parser("get-run", help="Show details for a run")
    p_get.add_argument("run_id", help="Run ID (or prefix)")

    p_cmp = sub.add_parser("compare", help="Compare two runs")
    p_cmp.add_argument("run_id_1")
    p_cmp.add_argument("run_id_2")

    p_search = sub.add_parser("search", help="Search runs by filter")
    p_search.add_argument("--filter", required=True, help="MLflow filter string")
    p_search.add_argument("--experiment", default=None)
    p_search.add_argument("--limit", type=int, default=20)

    args = parser.parse_args()
    cmd = {
        "list-experiments": cmd_list_experiments,
        "list-runs": cmd_list_runs,
        "get-run": cmd_get_run,
        "compare": cmd_compare,
        "search": cmd_search,
    }
    cmd[args.command](args)


if __name__ == "__main__":
    main()
