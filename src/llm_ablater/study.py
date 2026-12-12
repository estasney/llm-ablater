"""Parameter search. Each trial edits, scores and records."""

import logging
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import Protocol, assert_never

import optuna
from optuna import Trial
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial, TrialState
from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic.main import IncEx

from llm_ablater.config import Adjustable, Direction
from llm_ablater.evaluation import Evaluation, OutputSource, Scorer
from llm_ablater.method import EditableModel, Method
from llm_ablater.probe import RunState
from llm_ablater.run_config import RunConfig


class StudyModel(EditableModel, Protocol):
    @property
    def outputs(self) -> OutputSource: ...

    def reset_adapters(self) -> None: ...


class ExistingStudy(Enum):
    """The checkpoint already holds a study for this model."""

    resume = "resume"
    restart = "restart"


class CheckpointStatus(Enum):
    """Checkpoint states, as Heretic tells them apart."""

    finished = "finished"
    interrupted = "interrupted"


def find_adjustable_fields(model: BaseModel) -> dict[str, IncEx | bool]:
    """Paths to the fields marked `Adjustable`, in the form `exclude` takes."""
    found: dict[str, IncEx | bool] = {}
    for name, value in model:
        if any(isinstance(item, Adjustable) for item in type(model).model_fields[name].metadata):
            found[name] = True
            continue
        inner: IncEx
        match value:
            case BaseModel() as nested:
                inner = find_adjustable_fields(nested)
            case [*items]:
                inner = {
                    index: fields
                    for index, item in enumerate(items)
                    if isinstance(item, BaseModel) and (fields := find_adjustable_fields(item))
                }
            case _:
                inner = {}
        if inner:
            found[name] = inner
    return found


def dump_resumable_config(config: RunConfig) -> str:
    """A resume must match this."""
    return config.model_dump_json(exclude=find_adjustable_fields(config))


def matches_stored_config(stored: str, config: RunConfig) -> bool:
    """Parses the stored config, so adjustable fields an older version stored do not count.
    A stored config that does not parse is a different config.
    """
    try:
        stored_config = RunConfig.model_validate_json(stored)
    except ValidationError:
        return False
    return dump_resumable_config(stored_config) == dump_resumable_config(config)


def read_checkpoint_status(config: RunConfig) -> CheckpointStatus | None:
    """None if there is no study."""
    path = config.checkpoint_path
    if not path.exists():
        return None
    storage = JournalStorage(JournalFileBackend(str(path), lock_obj=JournalFileOpenLock(str(path))))
    match [study.user_attrs for study in storage.get_all_studies()]:
        case []:
            return None
        case [{"finished": True}, *_]:
            return CheckpointStatus.finished
        case _:
            return CheckpointStatus.interrupted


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


def open_storage(path: Path, existing: ExistingStudy, config: RunConfig) -> JournalStorage:
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = JournalFileOpenLock(str(path))
    storage = JournalStorage(JournalFileBackend(str(path), lock_obj=lock))
    studies = storage.get_all_studies()
    if not studies:
        return storage
    match existing:
        case ExistingStudy.resume:
            if not matches_stored_config(studies[0].user_attrs["config"], config):
                raise ValueError(f"{path} holds a study with a different config. Restart it, or use its config.")
            return storage
        case ExistingStudy.restart:
            path.unlink()
            return JournalStorage(JournalFileBackend(str(path), lock_obj=lock))


def read_run_state(config: RunConfig, existing: ExistingStudy) -> RunState | None:
    """None means probe again."""
    path = config.checkpoint_path
    match existing:
        case ExistingStudy.restart:
            return None
        case ExistingStudy.resume if not path.exists():
            return None
        case ExistingStudy.resume:
            storage = JournalStorage(JournalFileBackend(str(path), lock_obj=JournalFileOpenLock(str(path))))
        case unknown:
            assert_never(unknown)
    match [study.user_attrs for study in storage.get_all_studies()]:
        case [
            {
                "config": str() as stored_config,
                "run_state": {"batch_size": int() as batch_size, "response_prefix": str() as response_prefix},
            },
            *_,
        ] if matches_stored_config(stored_config, config):
            logging.getLogger(__name__).info(
                "Reusing the stored batch size %d and response prefix %r", batch_size, response_prefix
            )
            return RunState(batch_size=batch_size, response_prefix=response_prefix)
        case _:
            return None


def map_optuna_direction(direction: Direction) -> StudyDirection:
    match direction:
        case Direction.minimize:
            return StudyDirection.MINIMIZE
        case Direction.maximize:
            return StudyDirection.MAXIMIZE


def compute_scores(scorers: list[Scorer], model: StudyModel) -> dict[str, float]:
    evaluation = Evaluation(model.outputs)
    return {scorer.name: scorer.compute_score(evaluation) for scorer in scorers}


def run_study[P: BaseModel](
    config: RunConfig,
    model: StudyModel,
    method: Method[P],
    scorers: list[Scorer],
    state: RunState,
    existing: ExistingStudy,
) -> StudyResult[P]:
    logger = logging.getLogger(__name__)
    objectives = [scorer for scorer in scorers if scorer.objective is not None]
    model.reset_adapters()
    baseline = compute_scores(scorers, model)
    logger.info("Baseline scores: %s", baseline)

    def score_trial(trial: Trial) -> tuple[float, ...]:
        model.reset_adapters()
        parameters = method.suggest_parameters(trial, model)
        method.apply_parameters(model, parameters)
        scores = compute_scores(scorers, model)
        trial.set_user_attr("parameters", parameters.model_dump(mode="json"))
        trial.set_user_attr("scores", scores)
        logger.info("Trial %d of %d: %s", trial.number + 1, config.study.n_trials, scores)
        return tuple(scores[scorer.name] for scorer in objectives)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        storage=open_storage(config.checkpoint_path, existing, config),
        study_name="llm-ablater",
        load_if_exists=True,
        directions=[map_optuna_direction(scorer.objective) for scorer in objectives if scorer.objective is not None],
        sampler=TPESampler(
            n_startup_trials=config.study.n_startup_trials,
            n_ei_candidates=128,
            multivariate=True,
            seed=config.study.seed,
        ),
    )
    study.set_user_attr("config", dump_resumable_config(config))
    study.set_user_attr("run_state", asdict(state))
    study.set_user_attr("finished", value=False)
    completed = len(study.get_trials(states=(TrialState.COMPLETE,)))
    study.optimize(score_trial, n_trials=max(config.study.n_trials - completed, 0))
    if len(study.get_trials(states=(TrialState.COMPLETE,))) >= config.study.n_trials:
        study.set_user_attr("finished", value=True)

    def build_record(trial: FrozenTrial) -> TrialRecord[P]:
        return TrialRecord[P](
            number=trial.number,
            parameters=method.parameters_type.model_validate(trial.user_attrs["parameters"]),
            scores=trial.user_attrs["scores"],
        )

    model.reset_adapters()
    return StudyResult[P](
        baseline=baseline,
        trials=[build_record(trial) for trial in study.get_trials(states=(TrialState.COMPLETE,))],
        best=[build_record(trial) for trial in study.best_trials],
    )
