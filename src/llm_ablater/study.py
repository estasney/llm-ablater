"""The parameter search: one trial edits the model, scores it, and records the result."""

import logging
from enum import Enum
from pathlib import Path
from typing import Protocol

import optuna
from optuna import Trial
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial, TrialState
from pydantic import BaseModel, ConfigDict

from llm_ablater.config import Direction
from llm_ablater.evaluation import Evaluation, OutputSource, Scorer
from llm_ablater.method import EditableModel, Method
from llm_ablater.run_config import RunConfig


class StudyModel(EditableModel, Protocol):
    @property
    def outputs(self) -> OutputSource: ...

    def reset(self) -> None:
        """Zero every edit."""
        ...


class ExistingStudy(Enum):
    """What to do when the checkpoint already holds a study for this model."""

    resume = "resume"
    restart = "restart"


class TrialRecord[P: BaseModel](BaseModel):
    model_config = ConfigDict(frozen=True)

    number: int
    parameters: P
    scores: dict[str, float]


class StudyResult[P: BaseModel](BaseModel):
    model_config = ConfigDict(frozen=True)

    baseline: dict[str, float]
    trials: list[TrialRecord[P]]
    best: list[TrialRecord[P]]


def checkpoint_path(config: RunConfig) -> Path:
    name = "".join(character if character.isalnum() or character in "_-" else "--" for character in config.model.id)
    return config.study.checkpoint_dir / f"{name}.jsonl"


def open_storage(path: Path, existing: ExistingStudy, config: RunConfig) -> JournalStorage:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = JournalFileOpenLock(str(path))
    storage = JournalStorage(JournalFileBackend(str(path), lock_obj=lock))
    studies = storage.get_all_studies()
    if not studies:
        return storage
    match existing:
        case ExistingStudy.resume:
            if studies[0].user_attrs["config"] != config.model_dump_json():
                raise ValueError(f"{path} holds a study with a different config. Restart it, or use its config.")
            return storage
        case ExistingStudy.restart:
            path.unlink()
            return JournalStorage(JournalFileBackend(str(path), lock_obj=lock))


def optuna_direction(direction: Direction) -> StudyDirection:
    match direction:
        case Direction.minimize:
            return StudyDirection.MINIMIZE
        case Direction.maximize:
            return StudyDirection.MAXIMIZE


def score_all(scorers: list[Scorer], model: StudyModel) -> dict[str, float]:
    evaluation = Evaluation(model.outputs)
    return {scorer.name: scorer.score(evaluation) for scorer in scorers}


def run_study[P: BaseModel](
    config: RunConfig,
    model: StudyModel,
    method: Method[P],
    scorers: list[Scorer],
    existing: ExistingStudy,
) -> StudyResult[P]:
    logger = logging.getLogger(__name__)
    objectives = [scorer for scorer in scorers if scorer.objective is not None]
    model.reset()
    baseline = score_all(scorers, model)
    logger.info("Baseline scores: %s", baseline)

    def objective(trial: Trial) -> tuple[float, ...]:
        model.reset()
        parameters = method.suggest(trial, model)
        method.apply(model, parameters)
        scores = score_all(scorers, model)
        trial.set_user_attr("parameters", parameters.model_dump(mode="json"))
        trial.set_user_attr("scores", scores)
        logger.info("Trial %d of %d: %s", trial.number + 1, config.study.n_trials, scores)
        return tuple(scores[scorer.name] for scorer in objectives)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        storage=open_storage(checkpoint_path(config), existing, config),
        study_name="llm-ablater",
        load_if_exists=True,
        directions=[optuna_direction(scorer.objective) for scorer in objectives if scorer.objective is not None],
        sampler=TPESampler(
            n_startup_trials=config.study.n_startup_trials,
            n_ei_candidates=128,
            multivariate=True,
            seed=config.study.seed,
        ),
    )
    study.set_user_attr("config", config.model_dump_json())
    completed = len(study.get_trials(states=(TrialState.COMPLETE,)))
    study.optimize(objective, n_trials=max(config.study.n_trials - completed, 0))

    def record(trial: FrozenTrial) -> TrialRecord[P]:
        return TrialRecord[P](
            number=trial.number,
            parameters=method.parameters_type.model_validate(trial.user_attrs["parameters"]),
            scores=trial.user_attrs["scores"],
        )

    model.reset()
    return StudyResult[P](
        baseline=baseline,
        trials=[record(trial) for trial in study.get_trials(states=(TrialState.COMPLETE,))],
        best=[record(trial) for trial in study.best_trials],
    )
