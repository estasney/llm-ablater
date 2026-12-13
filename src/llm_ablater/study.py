"""Parameter search. Each trial edits, scores and records."""

import logging
from collections.abc import Callable
from dataclasses import asdict
from enum import Enum
from pathlib import Path
from typing import Protocol, assert_never, cast

import optuna
from optuna import Trial, TrialPruned
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.study import StudyDirection
from optuna.trial import FrozenTrial, TrialState
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from llm_ablater.config import Direction, ResumeCheck
from llm_ablater.evaluation import Evaluation, OutputSource, Score, Scorer, ScorerResult
from llm_ablater.method import EditableModel, Method
from llm_ablater.probe import RunState
from llm_ablater.progress import MemoryUsage, describe_memory, format_duration
from llm_ablater.response_store import ResponseStore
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


def matches_stored_config(stored: str, config: RunConfig) -> bool:
    try:
        stored_config = RunConfig.model_validate_json(stored)
    except ValidationError:
        return False
    return stored_config.model_dump_json(context=ResumeCheck()) == config.model_dump_json(context=ResumeCheck())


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
    scores: dict[str, Score]
    summary: str


class StudyResult[P: BaseModel](BaseModel):
    model_config = ConfigDict(frozen=True)

    baseline: dict[str, Score]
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


def run_scorers(scorers: list[Scorer], outputs: OutputSource) -> dict[str, ScorerResult]:
    evaluation = Evaluation(outputs)
    return {scorer.name: scorer.compute_score(evaluation) for scorer in scorers}


def read_stored_scores(trial: FrozenTrial) -> dict[str, Score]:
    try:
        return TypeAdapter(dict[str, Score]).validate_python(trial.user_attrs["scores"])
    except ValidationError as error:
        raise ValueError(f"trial {trial.number} holds scores from an older version. Restart the study.") from error


def flatten_parameters(values: dict[str, object], prefix: str = "") -> dict[str, str]:
    """Nested names join with `.`. Floats show four decimals."""
    rows: dict[str, str] = {}
    for name, value in values.items():
        match value:
            case dict():
                rows.update(flatten_parameters(cast(dict[str, object], value), f"{prefix}{name}."))
            case float():
                rows[f"{prefix}{name}"] = f"{value:.4f}"
            case _:
                rows[f"{prefix}{name}"] = f"{value}"
    return rows


def describe_scores(scores: dict[str, Score], baseline: dict[str, Score]) -> str:
    return ", ".join(f"{name}: {score.text} (baseline {baseline[name].text})" for name, score in scores.items())


def run_study[P: BaseModel](
    config: RunConfig,
    model: StudyModel,
    method: Method[P],
    scorers: list[Scorer],
    state: RunState,
    existing: ExistingStudy,
    clock: Callable[[], float],
    read_memory: Callable[[], MemoryUsage],
    store: ResponseStore,
) -> StudyResult[P]:
    logger = logging.getLogger(__name__)
    objectives = [scorer for scorer in scorers if scorer.objective is not None]
    model.reset_adapters()
    baseline_results = run_scorers(scorers, model.outputs)
    baseline = {name: Score(result.value, result.text) for name, result in baseline_results.items()}
    logger.info("Baseline scores: %s", ", ".join(f"{name}: {score.text}" for name, score in baseline.items()))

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
    study.set_user_attr("config", config.model_dump_json())
    study.set_user_attr("run_state", asdict(state))
    study.set_user_attr("finished", value=False)
    store.append(None, baseline_results)
    completed = len(study.get_trials(states=(TrialState.COMPLETE,)))
    first_trial_number = len(study.trials)
    start = clock()

    def score_trial(trial: Trial) -> tuple[float, ...]:
        logger.info("Running trial %d of %d...", trial.number + 1, config.study.n_trials)
        parameters = method.suggest_parameters(trial, model)
        logger.info("* Parameters:")
        for name, value in flatten_parameters(parameters.model_dump(mode="json")).items():
            logger.info("  * %s = %s", name, value)
        logger.info("* Resetting model...")
        model.reset_adapters()
        logger.info("* Modifying model using %s...", method.name)
        method.apply_parameters(model, parameters)
        logger.info("* Evaluating...")
        results = run_scorers(scorers, model.outputs)
        scores = {name: Score(result.value, result.text) for name, result in results.items()}
        trial.set_user_attr("parameters", parameters.model_dump(mode="json"))
        trial.set_user_attr("scores", {name: asdict(score) for name, score in scores.items()})
        for name, score in scores.items():
            logger.info("  * %s: %s (baseline %s)", name, score.text, baseline[name].text)
        elapsed = clock() - start
        finished = trial.number + 1 - first_trial_number
        remaining = config.study.n_trials - completed - finished
        logger.info("Elapsed time: %s", format_duration(elapsed))
        if remaining > 0:
            logger.info("Estimated remaining time: %s", format_duration(elapsed / finished * remaining))
        for line in describe_memory(read_memory()):
            logger.info("%s", line)
        store.append(trial.number, results)
        return tuple(scores[scorer.name].value for scorer in objectives)

    def stop_on_interrupt(trial: Trial) -> tuple[float, ...]:
        """Ctrl+C stops the study. Trial is pruned, as in Heretic. No traceback."""
        try:
            return score_trial(trial)
        except KeyboardInterrupt:
            logger.info("Study interrupted.")
            trial.study.stop()
            raise TrialPruned from None

    try:
        study.optimize(stop_on_interrupt, n_trials=max(config.study.n_trials - completed, 0))
    except KeyboardInterrupt:
        # Ctrl+C between trials.
        logger.info("Study interrupted.")
    if len(study.get_trials(states=(TrialState.COMPLETE,))) >= config.study.n_trials:
        study.set_user_attr("finished", value=True)

    def build_record(trial: FrozenTrial) -> TrialRecord[P]:
        scores = read_stored_scores(trial)
        return TrialRecord[P](
            number=trial.number,
            parameters=method.parameters_type.model_validate(trial.user_attrs["parameters"]),
            scores=scores,
            summary=describe_scores(scores, baseline),
        )

    model.reset_adapters()
    return StudyResult[P](
        baseline=baseline,
        trials=[build_record(trial) for trial in study.get_trials(states=(TrialState.COMPLETE,))],
        best=[build_record(trial) for trial in study.best_trials],
    )
