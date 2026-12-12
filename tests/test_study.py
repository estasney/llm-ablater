import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import optuna
import pytest
import torch
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import BaseTrial
from pydantic import BaseModel
from torch import Tensor

from llm_ablater.config import Direction, ModelConfig, StudyConfig
from llm_ablater.evaluation import Evaluation, OutputSource, Score
from llm_ablater.method import EditableModel, EditSite
from llm_ablater.methods.abliteration import AbliterationConfig
from llm_ablater.probe import RunState
from llm_ablater.prompts import Prompt, TextPromptSet
from llm_ablater.run_config import RunConfig
from llm_ablater.scorers.keyword_rate import KeywordRateConfig
from llm_ablater.scorers.kl_divergence import KLDivergenceConfig
from llm_ablater.study import (
    CheckpointStatus,
    ExistingStudy,
    read_checkpoint_status,
    read_run_state,
    run_study,
)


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
    """State is one number. The method sets it, reset clears it."""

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
    """Distance of the shift from 0.3. Lower is better."""

    @property
    def name(self) -> str:
        return "distance"

    @property
    def objective(self) -> Direction | None:
        return Direction.minimize

    def compute_score(self, evaluation: Evaluation) -> Score:
        distance = abs(evaluation.compute_logits((Prompt("", "x"),)).item() - 0.3)
        return Score(value=distance, text=f"{distance:.2f}")


class ReportedScorer:
    @property
    def name(self) -> str:
        return "reported"

    @property
    def objective(self) -> Direction | None:
        return None

    def compute_score(self, evaluation: Evaluation) -> Score:
        return Score(value=1.0, text="one")


def config(
    checkpoints: Path,
    n_trials: int,
    objective: Direction | None = Direction.minimize,
    seed: int = 0,
    *,
    print_responses: bool = False,
) -> RunConfig:
    """Prompt files are never read. The study gets model, method and scorers directly."""
    prompts = TextPromptSet(source=Path("prompts.txt"))
    return RunConfig(
        model=ModelConfig(id="owner/model"),
        study=StudyConfig(n_trials=n_trials, n_startup_trials=1, seed=seed, checkpoint_dir=checkpoints),
        method=AbliterationConfig(good_prompts=prompts, bad_prompts=prompts),
        scorers=[
            KLDivergenceConfig(prompts=prompts, objective=objective),
            KeywordRateConfig(prompts=prompts, print_responses=print_responses, objective=None),
        ],
    )


def study(
    checkpoints: Path,
    n_trials: int,
    existing: ExistingStudy = ExistingStudy.resume,
    seed: int = 0,
    *,
    print_responses: bool = False,
) -> list[tuple[int, float]]:
    model = ShiftModel(ShiftedOutputs())
    result = run_study(
        config(checkpoints, n_trials, seed=seed, print_responses=print_responses),
        model,
        ShiftMethod(model),
        [DistanceScorer(), ReportedScorer()],
        RunState(batch_size=4, response_prefix="P"),
        existing,
    )
    baseline = {name: score.value for name, score in result.baseline.items()}
    assert baseline == {"distance": pytest.approx(0.3), "reported": 1.0}, f"Got baseline {result.baseline}."
    assert model.state.amount == 0.0, "Expected the model reset after the study."
    return [(trial.number, trial.parameters.amount) for trial in result.trials]


def test_study_records_each_trial_with_its_parameters_and_scores(tmp_path: Path) -> None:
    """
    Arrange: fake model, method, two scorers, one report only.
    Act: three trials.
    Assert: three recorded, each with method parameters and both scores.
    """
    model = ShiftModel(ShiftedOutputs())

    result = run_study(
        config(tmp_path, 3),
        model,
        ShiftMethod(model),
        [DistanceScorer(), ReportedScorer()],
        RunState(batch_size=4, response_prefix="P"),
        ExistingStudy.resume,
    )

    assert [trial.number for trial in result.trials] == [0, 1, 2], f"Got trials {result.trials}."
    assert all(isinstance(trial.parameters, Shift) for trial in result.trials), "Expected Shift parameters."
    assert all(
        trial.scores["distance"].value == pytest.approx(abs(trial.parameters.amount - 0.3), abs=1e-6)
        for trial in result.trials
    )
    assert [trial.number for trial in result.best] == [
        min(result.trials, key=lambda trial: trial.scores["distance"].value).number
    ]
    assert config(tmp_path, 3).checkpoint_path == tmp_path / "owner--model.jsonl"


def test_resume_runs_only_the_missing_trials(tmp_path: Path) -> None:
    """
    Arrange: checkpoint, two trials.
    Act: resume with the same two-trial config.
    Assert: no new trial. Recorded trials return.
    """
    first = study(tmp_path, 2)

    resumed = study(tmp_path, 2)

    assert resumed == first, f"Expected the recorded trials, got {resumed}."


def test_resume_with_another_config_fails_and_restart_replaces_the_study(tmp_path: Path) -> None:
    """
    Arrange: checkpoint, one trial.
    Act: resume with another seed and two trials, then restart.
    Assert: resume fails on the config. Restart records two.
    """
    study(tmp_path, 1)

    with pytest.raises(ValueError, match="different config"):
        study(tmp_path, 2, seed=1)
    restarted = study(tmp_path, 2, ExistingStudy.restart, seed=1)

    assert [number for number, _ in restarted] == [0, 1], f"Got trials {restarted}."


def test_resume_reads_the_stored_run_state(tmp_path: Path) -> None:
    """
    Arrange: no checkpoint. Then checkpoint with run state.
    Act: read for resume with the same config, more trials, another seed, and restart.
    Assert: only a same-config resume, up to the trial count, gives the stored state.
    """
    no_checkpoint = read_run_state(config(tmp_path, 1), ExistingStudy.resume)
    study(tmp_path, 1)

    resumed = read_run_state(config(tmp_path, 1), ExistingStudy.resume)
    more_trials = read_run_state(config(tmp_path, 3), ExistingStudy.resume)
    other_config = read_run_state(config(tmp_path, 1, seed=1), ExistingStudy.resume)
    restarted = read_run_state(config(tmp_path, 1), ExistingStudy.restart)

    assert resumed == more_trials == RunState(batch_size=4, response_prefix="P"), f"Got {resumed}, {more_trials}."
    assert (no_checkpoint, other_config, restarted) == (None, None, None)


def test_resume_with_more_trials_runs_only_the_added_trials(tmp_path: Path) -> None:
    """
    Arrange: checkpoint, two trials.
    Act: resume with three trials.
    Assert: three trials. First two unchanged.
    """
    first = study(tmp_path, 2)

    resumed = study(tmp_path, 3)

    assert resumed[:2] == first, f"Got {resumed}, first run {first}."
    assert [number for number, _ in resumed] == [0, 1, 2], f"Got trials {resumed}."


def test_checkpoint_status_tells_finished_from_interrupted(tmp_path: Path) -> None:
    """
    Arrange: no checkpoint. Then finished one-trial study.
    Act: read status before, after, and after marking unfinished.
    Assert: None, finished, interrupted.
    """
    path = config(tmp_path, 1).checkpoint_path
    absent = read_checkpoint_status(config(tmp_path, 1))
    study(tmp_path, 1)
    finished = read_checkpoint_status(config(tmp_path, 1))
    storage = JournalStorage(JournalFileBackend(str(path), lock_obj=JournalFileOpenLock(str(path))))
    optuna.load_study(study_name="llm-ablater", storage=storage).set_user_attr("finished", value=False)
    interrupted = read_checkpoint_status(config(tmp_path, 1))

    assert (absent, finished, interrupted) == (None, CheckpointStatus.finished, CheckpointStatus.interrupted)


def test_resume_accepts_changed_adjustable_fields(tmp_path: Path) -> None:
    """
    Arrange: checkpoint, one trial, responses not printed.
    Act: resume with two trials and printed responses.
    Assert: two trials. First unchanged.
    """
    first = study(tmp_path, 1)

    resumed = study(tmp_path, 2, print_responses=True)

    assert resumed[:1] == first, f"Got {resumed}, first run {first}."
    assert [number for number, _ in resumed] == [0, 1], f"Got trials {resumed}."


def test_resume_accepts_a_stored_config_that_holds_adjustable_fields(tmp_path: Path) -> None:
    """
    Arrange: checkpoint whose stored config holds `print_responses`, as older versions stored it.
    Act: read for resume with responses printed.
    Assert: gives the stored state.
    """
    study(tmp_path, 1)
    path = config(tmp_path, 1).checkpoint_path
    storage = JournalStorage(JournalFileBackend(str(path), lock_obj=JournalFileOpenLock(str(path))))
    stored = config(tmp_path, 1).model_dump_json(exclude={"study": {"n_trials"}})
    storage.set_study_user_attr(storage.get_study_id_from_name("llm-ablater"), "config", stored)

    resumed = read_run_state(config(tmp_path, 1, print_responses=True), ExistingStudy.resume)

    assert resumed == RunState(batch_size=4, response_prefix="P"), f"Got {resumed}."


def test_study_logs_and_records_each_trial_with_its_baseline(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """
    Arrange: fake model, method, two scorers with their own text.
    Act: one trial.
    Assert: summary shows each score text with its baseline text. Baseline and trial lines are logged.
    """
    model = ShiftModel(ShiftedOutputs())

    with caplog.at_level(logging.INFO, logger="llm_ablater.study"):
        result = run_study(
            config(tmp_path, 1),
            model,
            ShiftMethod(model),
            [DistanceScorer(), ReportedScorer()],
            RunState(batch_size=4, response_prefix="P"),
            ExistingStudy.resume,
        )
    trial = result.trials[0]
    distance = trial.scores["distance"].text

    assert trial.summary == f"distance: {distance} (baseline 0.30), reported: one (baseline one)", trial.summary
    assert "Baseline scores: distance: 0.30, reported: one" in caplog.text, f"Got log {caplog.text}."
    assert f"Trial 1 of 1: {trial.summary}" in caplog.text, f"Got log {caplog.text}."


def test_resume_of_a_checkpoint_with_float_scores_asks_for_a_restart(tmp_path: Path) -> None:
    """
    Arrange: checkpoint, one trial. Add a trial with float scores, as an older version stored them.
    Act: resume.
    Assert: raises and asks for a restart.
    """
    study(tmp_path, 1)
    path = config(tmp_path, 1).checkpoint_path
    storage = JournalStorage(JournalFileBackend(str(path), lock_obj=JournalFileOpenLock(str(path))))
    optuna.load_study(study_name="llm-ablater", storage=storage).add_trial(
        optuna.trial.create_trial(
            params={"amount": 0.5},
            distributions={"amount": optuna.distributions.FloatDistribution(0.0, 1.0)},
            value=0.2,
            user_attrs={"parameters": {"amount": 0.5}, "scores": {"distance": 0.2, "reported": 1.0}},
        )
    )

    with pytest.raises(ValueError, match="older version"):
        study(tmp_path, 2)
