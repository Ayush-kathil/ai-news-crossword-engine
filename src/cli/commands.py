"""Typer CLI commands: train, evaluate, report, validate."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from src.core.config import load_config
from src.core.exceptions import CrosswordEngineError
from src.core.llm_client import build_llm_client
from src.core.logging import configure_logging
from src.core.schemas import CreatorPuzzleRecord
from src.crossword.constraint_solver import ConstraintSolver
from src.crossword.grid_builder import CrosswordGridBuilder
from src.crossword.puzzle_validator import validate_puzzle
from src.evaluation.analytics import ExperimentSummary
from src.news.article_extractor import ArticleExtractor
from src.news.cache import NewsCache
from src.news.collector import NewsCollector
from src.news.source_registry import RSSNewsProvider
from src.pipeline.evaluation_runner import EvaluationRunner
from src.pipeline.training_runner import TrainingRunner
from src.storage.artifact_manager import ArtifactManager

app = typer.Typer(
    name="crossword-engine",
    help="AI News Crossword Engine — Self-Improving Agentic Crossword Generation System.",
    no_args_is_help=True,
)
console = Console()


def _parse_dates(raw: Optional[str], count: int, offset_days: int = 0) -> list[date]:
    if raw:
        parsed = [date.fromisoformat(part.strip()) for part in raw.split(",") if part.strip()]
        if len(parsed) != count:
            raise typer.BadParameter(f"Expected {count} comma-separated YYYY-MM-DD dates, got {len(parsed)}.")
        return parsed
    today = date.today()
    return [today - timedelta(days=offset_days + (count - i)) for i in range(count)]


def _build_runtime():
    cfg = load_config()
    configure_logging(
        level=cfg.log_level,
        log_file=cfg.logs_dir / "engine.log",
        secrets=cfg.secret_values(),
    )
    llm = build_llm_client(cfg)
    collector = NewsCollector(
        provider=RSSNewsProvider(timeout_seconds=cfg.request_timeout_seconds),
        extractor=ArticleExtractor(timeout_seconds=cfg.request_timeout_seconds),
        cache=NewsCache(cfg.news_cache_dir),
    )
    builder = CrosswordGridBuilder(ConstraintSolver(seed=cfg.random_seed))
    artifacts = ArtifactManager(cfg.outputs_dir)
    return cfg, llm, collector, builder, artifacts


@app.command()
def train(
    rounds: int = typer.Option(5, "--rounds", min=1, max=30, help="Number of sequential training rounds."),
    dates: Optional[str] = typer.Option(None, "--dates", help="Comma-separated YYYY-MM-DD dates."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Allow overwriting existing training artifacts."),
) -> None:
    """Run automated multi-round self-improving training."""
    try:
        train_dates = _parse_dates(dates, rounds, offset_days=4)
        cfg, llm, collector, builder, artifacts = _build_runtime()
        runner = TrainingRunner(
            config=cfg,
            news_collector=collector,
            creator_llm=llm,
            player_llm=llm,
            grid_builder=builder,
            artifact_manager=artifacts,
        )
        console.print(f"[bold]Starting {rounds}-round training[/bold] across {[d.isoformat() for d in train_dates]}")
        result = runner.run(train_dates=train_dates, overwrite=overwrite)
        console.print(
            f"[green]Training complete.[/green] Mean solved: {result.summary.overall_mean_solved:.2f} | "
            f"Assessment: {result.summary.honest_assessment}"
        )
    except CrosswordEngineError as exc:
        console.print(f"[red]Training failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def evaluate(
    days: int = typer.Option(3, "--days", min=1, max=10, help="Number of unseen evaluation days."),
    dates: Optional[str] = typer.Option(None, "--dates", help="Comma-separated YYYY-MM-DD dates."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Allow overwriting existing evaluation artifacts."),
) -> None:
    """Evaluate the frozen trained CreatorStrategy on unseen news dates."""
    try:
        eval_dates = _parse_dates(dates, days, offset_days=0)
        cfg, llm, collector, builder, artifacts = _build_runtime()
        strategy = artifacts.load_final_strategy()
        train_date_strs = artifacts.load_training_dates()
        train_dates = [date.fromisoformat(d) for d in train_date_strs]

        runner = EvaluationRunner(
            config=cfg,
            news_collector=collector,
            creator_llm=llm,
            player_llm=llm,
            grid_builder=builder,
            artifact_manager=artifacts,
        )
        console.print(f"[bold]Evaluating frozen strategy[/bold] on {[d.isoformat() for d in eval_dates]}")
        result = runner.run(
            eval_dates=eval_dates,
            trained_strategy=strategy,
            training_dates=train_dates,
            overwrite=overwrite,
        )
        for r in result.rounds:
            console.print(f"  Day {r.round_number} ({r.puzzle_date}): avg_solved={r.average_solved:.2f}")
        console.print("[yellow]Note:[/yellow] External final-{1,2,3}.json export remains blocked until sample_puzzle.json and check_puzzle.py are supplied.")
    except CrosswordEngineError as exc:
        console.print(f"[red]Evaluation failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def run(
    training_rounds: int = typer.Option(5, "--training-rounds", min=1, max=30, help="Number of sequential training rounds."),
    evaluation_days: int = typer.Option(3, "--evaluation-days", min=1, max=10, help="Number of unseen evaluation days."),
    train_dates: Optional[str] = typer.Option(None, "--train-dates", help="Comma-separated YYYY-MM-DD training dates."),
    eval_dates: Optional[str] = typer.Option(None, "--eval-dates", help="Comma-separated YYYY-MM-DD evaluation dates."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Allow overwriting existing artifacts."),
) -> None:
    """Execute full end-to-end training followed by frozen unseen-date evaluation."""
    try:
        parsed_train = _parse_dates(train_dates, training_rounds, offset_days=evaluation_days)
        parsed_eval = _parse_dates(eval_dates, evaluation_days, offset_days=0)
        cfg, llm, collector, builder, artifacts = _build_runtime()

        trainer = TrainingRunner(
            config=cfg,
            news_collector=collector,
            creator_llm=llm,
            player_llm=llm,
            grid_builder=builder,
            artifact_manager=artifacts,
        )
        console.print(
            f"[bold]Running {training_rounds}-round training[/bold] on {[d.isoformat() for d in parsed_train]}"
        )
        train_result = trainer.run(train_dates=parsed_train, overwrite=overwrite)

        evaluator = EvaluationRunner(
            config=cfg,
            news_collector=collector,
            creator_llm=llm,
            player_llm=llm,
            grid_builder=builder,
            artifact_manager=artifacts,
        )
        console.print(
            f"[bold]Running {evaluation_days}-day frozen evaluation[/bold] on {[d.isoformat() for d in parsed_eval]}"
        )
        eval_result = evaluator.run(
            eval_dates=parsed_eval,
            trained_strategy=train_result.final_strategy,
            training_dates=parsed_train,
            overwrite=overwrite,
        )
        console.print(
            f"[green]Pipeline complete.[/green] Training mean solved: "
            f"{train_result.summary.overall_mean_solved:.2f} | "
            f"Eval days: {len(eval_result.rounds)}"
        )
    except CrosswordEngineError as exc:
        console.print(f"[red]Run failed:[/red] {exc}")
        raise typer.Exit(code=1) from exc


@app.command()
def report() -> None:
    """Display experiment analytics from outputs/reports/experiment_summary.json."""
    cfg = load_config()
    summary_path = cfg.outputs_dir / "reports" / "experiment_summary.json"
    if not summary_path.exists():
        console.print(f"[red]No experiment summary found at {summary_path}. Run 'train' first.[/red]")
        raise typer.Exit(code=1)

    summary = ExperimentSummary.model_validate_json(summary_path.read_text(encoding="utf-8"))
    table = Table(title="Training Experiment Summary")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Total Rounds", str(summary.total_rounds))
    table.add_row("Round Averages", ", ".join(f"{a:.2f}" for a in summary.round_averages))
    table.add_row("Overall Mean Solved", f"{summary.overall_mean_solved:.2f}")
    table.add_row("Target Attainment (%)", f"{summary.overall_target_attainment_pct:.1f}%")
    table.add_row("First -> Last Avg", f"{summary.first_round_avg:.2f} -> {summary.last_round_avg:.2f}")
    table.add_row("Measurable Improvement", str(summary.measurable_improvement))
    table.add_row("Performance Declined", str(summary.performance_declined))
    table.add_row("Assessment", summary.honest_assessment)
    console.print(table)


@app.command()
def validate() -> None:
    """Validate generated internal puzzles and training improvement log."""
    cfg = load_config()
    artifacts = ArtifactManager(cfg.outputs_dir)
    checked = 0

    for path in sorted(artifacts.training_dir.glob("round_*/puzzle_creator.json")):
        puzzle = CreatorPuzzleRecord.model_validate_json(path.read_text(encoding="utf-8"))
        validate_puzzle(puzzle)
        checked += 1

    for path in sorted(artifacts.final_dir.glob("eval_*_internal.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        puzzle = CreatorPuzzleRecord.model_validate(raw["puzzle"])
        validate_puzzle(puzzle)
        checked += 1

    log_path = artifacts.training_dir / "improvement_log.json"
    if log_path.exists():
        entries = json.loads(log_path.read_text(encoding="utf-8"))
        console.print(f"Improvement log entries: {len(entries)}")

    console.print(f"[green]Validated {checked} internal puzzle(s) successfully.[/green]")
    if not Path("check_puzzle.py").exists():
        console.print("[yellow]External check_puzzle.py not present; external submission validation is blocked.[/yellow]")
