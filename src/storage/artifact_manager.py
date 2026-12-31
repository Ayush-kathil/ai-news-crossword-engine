"""Manages training, evaluation, and report artifacts with overwrite protection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from src.core.exceptions import ConfigurationError
from src.core.schemas import CreatorPuzzleRecord, CreatorStrategy, PersonaPlayResult
from src.evaluation.analytics import ExperimentSummary
from src.evaluation.difficulty_analyzer import DifficultyReport
from src.evaluation.performance_tracker import RoundPerformanceReport
from src.learning.adaptive_optimizer import OptimizationDecision


class ArtifactManager:
    """Persists audit-ready training, evaluation, and analytics artifacts."""

    def __init__(self, outputs_dir: Path = Path("outputs")) -> None:
        self.outputs_dir = outputs_dir
        self.training_dir = outputs_dir / "training"
        self.final_dir = outputs_dir / "final"
        self.reports_dir = outputs_dir / "reports"

    def write_json(self, path: Path, payload: Any, overwrite: bool = False) -> Path:
        """Write JSON *payload* to *path*, preventing accidental overwrites."""
        if path.exists() and not overwrite:
            raise ConfigurationError(
                f"Artifact already exists at {path}. Pass overwrite=True to replace it."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(payload, BaseModel):
            text = payload.model_dump_json(indent=2)
        else:
            text = json.dumps(payload, indent=2, default=str)
        path.write_text(text, encoding="utf-8")
        return path

    def save_training_round(
        self,
        round_number: int,
        puzzle: CreatorPuzzleRecord,
        persona_results: list[PersonaPlayResult],
        performance: RoundPerformanceReport,
        difficulty: DifficultyReport,
        decision: OptimizationDecision,
        overwrite: bool = False,
    ) -> Path:
        """Persist all artifacts for a single training round."""
        round_dir = self.training_dir / f"round_{round_number}"
        self.write_json(round_dir / "puzzle_creator.json", puzzle, overwrite=overwrite)
        self.write_json(
            round_dir / "persona_results.json",
            [r.model_dump(mode="json") for r in persona_results],
            overwrite=overwrite,
        )
        self.write_json(round_dir / "performance_report.json", performance, overwrite=overwrite)
        self.write_json(round_dir / "difficulty_report.json", difficulty, overwrite=overwrite)
        self.write_json(round_dir / "optimization_decision.json", decision, overwrite=overwrite)
        return round_dir

    def save_final_strategy(self, strategy: CreatorStrategy, overwrite: bool = True) -> Path:
        """Persist the latest learned CreatorStrategy to creator_policy.json (and final_strategy.json)."""
        policy_path = self.write_json(
            self.training_dir / "creator_policy.json", strategy, overwrite=overwrite
        )
        self.write_json(
            self.training_dir / "final_strategy.json", strategy, overwrite=overwrite
        )
        return policy_path

    def load_final_strategy(self) -> CreatorStrategy:
        """Load the trained CreatorStrategy from creator_policy.json or final_strategy.json."""
        policy_path = self.training_dir / "creator_policy.json"
        legacy_path = self.training_dir / "final_strategy.json"
        path = policy_path if policy_path.exists() else legacy_path
        if not path.exists():
            raise ConfigurationError(
                f"No trained creator policy found at {policy_path}. Run 'train' or 'run' first."
            )
        return CreatorStrategy.model_validate_json(path.read_text(encoding="utf-8"))

    def save_training_manifest(self, training_dates: list[str], overwrite: bool = True) -> Path:
        """Record the exact dates used during training."""
        return self.write_json(
            self.training_dir / "training_manifest.json",
            {"training_dates": training_dates},
            overwrite=overwrite,
        )

    def load_training_dates(self) -> list[str]:
        """Load recorded training dates from training_manifest.json."""
        path = self.training_dir / "training_manifest.json"
        if not path.exists():
            return []
        raw = json.loads(path.read_text(encoding="utf-8"))
        return list(raw.get("training_dates", []))

    def save_evaluation_day(
        self,
        day_index: int,
        puzzle: CreatorPuzzleRecord,
        persona_results: list[PersonaPlayResult],
        performance: RoundPerformanceReport,
        overwrite: bool = False,
    ) -> Path:
        """Persist internal evaluation puzzle and persona results for an unseen day."""
        payload = {
            "day_index": day_index,
            "puzzle": puzzle.model_dump(mode="json"),
            "persona_results": [r.model_dump(mode="json") for r in persona_results],
            "performance_report": performance.model_dump(mode="json"),
        }
        return self.write_json(
            self.final_dir / f"eval_{day_index}_internal.json",
            payload,
            overwrite=overwrite,
        )

    def export_external_submission_json(self, *_args: Any, **_kwargs: Any) -> Path:
        """Blocked until sample_puzzle.json and check_puzzle.py are provided."""
        raise ConfigurationError(
            "External submission JSON export (outputs/final/final-{1,2,3}.json) is blocked "
            "until sample_puzzle.json and check_puzzle.py are provided."
        )

    def save_experiment_summary(
        self, summary: ExperimentSummary, overwrite: bool = True
    ) -> Path:
        """Persist ExperimentSummary JSON to outputs/reports/experiment_summary.json."""
        return self.write_json(
            self.reports_dir / "experiment_summary.json", summary, overwrite=overwrite
        )
