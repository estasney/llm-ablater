from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
from optuna.trial import BaseTrial
from pydantic import BaseModel, ValidationError
from torch import Tensor

from llm_ablater.config import Direction, ModelConfig, StudyConfig
from llm_ablater.evaluation import Evaluation, OutputSource
from llm_ablater.method import EditableModel, EditSite
from llm_ablater.methods.abliteration import AbliterationConfig
from llm_ablater.prompts import Prompt, TextPromptSet
from llm_ablater.run_config import RunConfig
from llm_ablater.scorers.kl_divergence import KLDivergenceConfig
from llm_ablater.study import ExistingStudy, StudyModel, run_study


class Shift(BaseModel):
    amount: float


@dataclass
class ShiftedOutputs:
    amount: float = 0.0

    def generate_responses(self, prompts: Sequence[Prompt]) -> list[str]:
        return [str(self.amount)] * len(prompts)

    def compute_logits(self, prompts: Sequence[Prompt]) -> Tensor:
        return torch.full((len(prompts), 1), self.amount)


@dataclass
class ShiftModel:
    """A model whose only state is one number that the method sets and reset clears."""

    state: ShiftedOutputs

    @property
    def outputs(self) -> OutputSource:
        return self.state

    @property
    def lora_rank(self) -> int:
        return 1

    @property
    def layer_count(self) -> int:
        return 0

    @property
    def components(self) -> list[str]:
        return []

    @property
    def targets(self) -> Sequence[Mapping[str, Sequence[EditSite]]]:
        return []

    def reset_adapters(self) -> None:
        self.state.amount = 0.0


@dataclass
class ShiftMethod:
    model: ShiftModel

    @property
    def lora_rank(self) -> int:
        return 1

    @property
    def parameters_type(self) -> type[Shift]:
        return Shift

    def suggest_parameters(self, trial: BaseTrial, model: EditableModel) -> Shift:
        return Shift(amount=trial.suggest_float("amount", 0.0, 1.0))

    def apply_parameters(self, model: EditableModel, parameters: Shift) -> None:
        self.model.state.amount = parameters.amount


class DistanceScorer:
    """Scores the distance of the shift from 0.3, so lower is better."""

    @property
    def name(self) -> str:
        return "distance"

    @property
    def objective(self) -> Direction | None:
        return Direction.minimize

    def compute_score(self, evaluation: Evaluation) -> float:
        return abs(evaluation.compute_logits((Prompt("", "x"),)).item() - 0.3)


class ReportedScorer:
    @property
    def name(self) -> str:
        return "reported"

    @property
    def objective(self) -> Direction | None:
        return None

    def compute_score(self, evaluation: Evaluation) -> float:
        return 1.0


def config(checkpoints: Path, n_trials: int, objective: Direction | None = Direction.minimize) -> RunConfig:
    """A run config whose prompt files are never read: the study gets its model, method and scorers directly."""
    prompts = TextPromptSet(source=Path("prompts.txt"))
    return RunConfig(
        model=ModelConfig(id="owner/model"),
        study=StudyConfig(n_trials=n_trials, n_startup_trials=1, checkpoint_dir=checkpoints),
        method=AbliterationConfig(good_prompts=prompts, bad_prompts=prompts),
        scorers=[KLDivergenceConfig(prompts=prompts, objective=objective)],
    )


def study(checkpoints: Path, n_trials: int, existing: ExistingStudy = ExistingStudy.resume) -> list[tuple[int, float]]:
    model = ShiftModel(ShiftedOutputs())
    result = run_study(
        config(checkpoints, n_trials), model, ShiftMethod(model), [DistanceScorer(), ReportedScorer()], existing
    )
    assert result.baseline == {"distance": pytest.approx(0.3), "reported": 1.0}, f"Got baseline {result.baseline}."
    assert model.state.amount == 0.0, "Expected the model reset after the study."
    return [(trial.number, trial.parameters.amount) for trial in result.trials]


def test_study_records_each_trial_with_its_parameters_and_scores(tmp_path: Path) -> None:
    """
    Arrange: a fake model, method and two scorers, one of them only reported.
    Act: run three trials.
    Assert: three trials are recorded, each with parameters of the method type and both scores.
    """
    model = ShiftModel(ShiftedOutputs())

    result = run_study(
        config(tmp_path, 3), model, ShiftMethod(model), [DistanceScorer(), ReportedScorer()], ExistingStudy.resume
    )

    assert [trial.number for trial in result.trials] == [0, 1, 2], f"Got trials {result.trials}."
    assert all(isinstance(trial.parameters, Shift) for trial in result.trials), "Expected Shift parameters."
    assert all(
        trial.scores["distance"] == pytest.approx(abs(trial.parameters.amount - 0.3), abs=1e-6)
        for trial in result.trials
    )
    assert [trial.number for trial in result.best] == [
        min(result.trials, key=lambda trial: trial.scores["distance"]).number
    ]
    assert config(tmp_path, 3).checkpoint_path == tmp_path / "owner--model.jsonl"


def test_resume_runs_only_the_missing_trials(tmp_path: Path) -> None:
    """
    Arrange: a checkpoint with two trials.
    Act: resume with the same config, which asks for two trials.
    Assert: no new trial runs, and the recorded trials come back.
    """
    first = study(tmp_path, 2)

    resumed = study(tmp_path, 2)

    assert resumed == first, f"Expected the recorded trials, got {resumed}."


def test_resume_with_another_config_fails_and_restart_replaces_the_study(tmp_path: Path) -> None:
    """
    Arrange: a checkpoint with one trial.
    Act: resume with a config of two trials, then restart with it.
    Assert: the resume fails on the different config, and the restart records two new trials.
    """
    study(tmp_path, 1)

    with pytest.raises(ValueError, match="different config"):
        study(tmp_path, 2)
    restarted = study(tmp_path, 2, ExistingStudy.restart)

    assert [number for number, _ in restarted] == [0, 1], f"Got trials {restarted}."


def test_config_needs_an_objective() -> None:
    """
    Arrange: a scorer that is only reported.
    Act: build a run config with it as the only scorer.
    Assert: validation fails.
    """
    with pytest.raises(ValidationError, match="objective"):
        config(Path("checkpoints"), 1, objective=None)


def test_shift_model_is_a_study_model() -> None:
    """
    Arrange: the fake model.
    Act: use it where the study expects its model type.
    Assert: it has no layers and no components.
    """
    model: StudyModel = ShiftModel(ShiftedOutputs())

    assert (model.layer_count, model.components, list(model.targets)) == (0, [], [])
