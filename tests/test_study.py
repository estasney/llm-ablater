import logging
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import accumulate, count
from pathlib import Path

import optuna
import pytest
import torch
from optuna.storages import RDBStorage
from optuna.trial import BaseTrial
from pydantic import BaseModel
from torch import Tensor

from llm_ablater.config import Direction, ModelConfig, StudyConfig
from llm_ablater.evaluation import Evaluation, OutputSource, ScoredResponse, ScorerResult
from llm_ablater.method import EditableModel, EditSite
from llm_ablater.methods.abliteration import AbliterationConfig
from llm_ablater.probe import RunState
from llm_ablater.progress import GpuMemory, MemoryUsage, describe_memory, format_duration
from llm_ablater.prompts import Prompt, TextPromptSet
from llm_ablater.response_store import JsonlResponseStore, NoResponseStore, StoredResponse, build_response_store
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
    name: str = "shift"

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


@dataclass(frozen=True)
class DistanceScorer:
    """Distance of the shift from the target. Lower is better. Text shows `precision` decimals."""

    target: float = 0.3
    precision: int = 2

    @property
    def name(self) -> str:
        return "distance"

    @property
    def objective(self) -> Direction | None:
        return Direction.minimize

    def compute_score(self, evaluation: Evaluation) -> ScorerResult:
        distance = abs(evaluation.compute_logits((Prompt("", "x"),)).item() - self.target)
        return ScorerResult(value=distance, text=f"{distance:.{self.precision}f}")


@dataclass(frozen=True)
class ReportedScorer:
    value: float = 1.0
    text: str = "one"
    standard_error: float | None = None

    @property
    def name(self) -> str:
        return "reported"

    @property
    def objective(self) -> Direction | None:
        return None

    def compute_score(self, evaluation: Evaluation) -> ScorerResult:
        return ScorerResult(value=self.value, text=self.text, standard_error=self.standard_error)


@dataclass(frozen=True)
class EchoScorer:
    """Scores the response to each prompt. Fails once the model is edited, if `fail_edited`."""

    prompts: tuple[Prompt, ...] = (Prompt("s", "x"), Prompt("s", "y"))
    fail_edited: bool = False

    @property
    def name(self) -> str:
        return "echo"

    @property
    def objective(self) -> Direction | None:
        return None

    def compute_score(self, evaluation: Evaluation) -> ScorerResult:
        responses = evaluation.generate_responses(self.prompts)
        if self.fail_edited and responses != ["0.0"] * len(self.prompts):
            raise RuntimeError("scorer failed")
        scored = tuple(
            ScoredResponse(prompt, response, None, None)
            for prompt, response in zip(self.prompts, responses, strict=True)
        )
        return ScorerResult(value=0.0, text="0", responses=scored)


def config(
    checkpoints: Path,
    n_trials: int,
    objective: Direction | None = Direction.minimize,
    seed: int = 0,
    *,
    print_responses: bool = False,
    responses_dir: Path | None = None,
    study_name: str | None = None,
) -> RunConfig:
    """Prompt files are never read. The study gets model, method and scorers directly."""
    prompts = TextPromptSet(source=Path("prompts.txt"))
    return RunConfig(
        model=ModelConfig(id="owner/model"),
        study=StudyConfig(
            n_trials=n_trials,
            n_startup_trials=1,
            seed=seed,
            checkpoint_dir=checkpoints,
            responses_dir=responses_dir,
            study_name=study_name,
        ),
        method=AbliterationConfig(good_prompts=prompts, bad_prompts=prompts),
        scorers=[
            KLDivergenceConfig(prompts=prompts, objective=objective),
            KeywordRateConfig(prompts=prompts, print_responses=print_responses, objective=None),
        ],
    )


@contextmanager
def storage(checkpoints: Path) -> Generator[RDBStorage]:
    rdb = RDBStorage(f"sqlite:///{checkpoints / 'studies.db'}")
    try:
        yield rdb
    finally:
        rdb.remove_session()
        rdb.engine.dispose()


def study(
    checkpoints: Path,
    n_trials: int,
    existing: ExistingStudy = ExistingStudy.resume,
    seed: int = 0,
    *,
    print_responses: bool = False,
    responses_dir: Path | None = None,
    echo: EchoScorer | None = None,
    study_name: str | None = None,
) -> list[tuple[int, float]]:
    """Responses are stored as the config sets. `echo` adds a scorer with responses."""
    model = ShiftModel(ShiftedOutputs())
    run_config = config(
        checkpoints,
        n_trials,
        seed=seed,
        print_responses=print_responses,
        responses_dir=responses_dir,
        study_name=study_name,
    )
    result = run_study(
        run_config,
        model,
        ShiftMethod(model),
        [DistanceScorer(), ReportedScorer(), *([] if echo is None else [echo])],
        RunState(batch_size=4, response_prefix="P"),
        existing,
        count().__next__,
        partial(MemoryUsage, resident=0, gpu=None),
        build_response_store(run_config),
    )
    baseline = {name: score.value for name, score in result.baseline.items() if name != "echo"}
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
        count().__next__,
        partial(MemoryUsage, resident=0, gpu=None),
        NoResponseStore(),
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
    assert config(tmp_path, 3).storage_path == tmp_path / "studies.db"


def test_study_stores_a_standard_error_only_for_a_score_that_has_one(tmp_path: Path) -> None:
    """
    Arrange: one scorer with no standard error, one with 0.25.
    Act: two trials.
    Assert: each trial records the standard error with its score, and holds it as its own attribute. The other
    score has none.
    """
    model = ShiftModel(ShiftedOutputs())

    result = run_study(
        config(tmp_path, 2),
        model,
        ShiftMethod(model),
        [DistanceScorer(), ReportedScorer(standard_error=0.25)],
        RunState(batch_size=4, response_prefix="P"),
        ExistingStudy.resume,
        count().__next__,
        partial(MemoryUsage, resident=0, gpu=None),
        NoResponseStore(),
    )

    assert result.baseline["reported"].standard_error == 0.25
    assert [trial.scores["reported"].standard_error for trial in result.trials] == [0.25, 0.25]
    assert [trial.scores["distance"].standard_error for trial in result.trials] == [None, None]
    with storage(tmp_path) as rdb:
        stored = optuna.load_study(study_name=config(tmp_path, 2).study_name, storage=rdb).trials
    assert [trial.user_attrs["reported standard error"] for trial in stored] == [0.25, 0.25]
    assert all("distance standard error" not in trial.user_attrs for trial in stored)


def test_resume_runs_only_the_missing_trials(tmp_path: Path) -> None:
    """
    Arrange: checkpoint, two trials.
    Act: resume with the same two-trial config.
    Assert: no new trial. Recorded trials return.
    """
    first = study(tmp_path, 2)

    resumed = study(tmp_path, 2)

    assert resumed == first, f"Expected the recorded trials, got {resumed}."


def test_another_config_gets_its_own_study_in_the_same_database(tmp_path: Path) -> None:
    """
    Arrange: one-trial study.
    Act: two trials with another seed.
    Assert: two studies, named by model and config hash. The first keeps its one trial.
    """
    study(tmp_path, 1)

    other = study(tmp_path, 2, seed=1)

    with storage(tmp_path) as rdb:
        names = sorted(summary.study_name for summary in rdb.get_all_studies())
    assert names == sorted([config(tmp_path, 1).study_name, config(tmp_path, 2, seed=1).study_name]), f"Got {names}."
    assert all(name.startswith("owner--model-") and len(name) == len("owner--model-") + 6 for name in names), names
    assert [number for number, _ in other] == [0, 1], f"Got trials {other}."
    assert len(study(tmp_path, 1)) == 1, "Expected the first study untouched."


def test_named_study_with_another_config_fails_and_restart_replaces_it(tmp_path: Path) -> None:
    """
    Arrange: named study, one trial.
    Act: resume under the same name with another seed and two trials, then restart.
    Assert: resume fails on the config. Restart records two. Only that study is in the database.
    """
    study(tmp_path, 1, study_name="fixed")

    with pytest.raises(ValueError, match="'fixed' with a different config"):
        study(tmp_path, 2, seed=1, study_name="fixed")
    restarted = study(tmp_path, 2, ExistingStudy.restart, seed=1, study_name="fixed")

    with storage(tmp_path) as rdb:
        names = [summary.study_name for summary in rdb.get_all_studies()]
    assert names == ["fixed"], f"Got {names}."
    assert [number for number, _ in restarted] == [0, 1], f"Got trials {restarted}."


def test_study_name_ignores_adjustable_fields_and_follows_the_rest(tmp_path: Path) -> None:
    """
    Arrange: configs that differ in trial count, printed responses, and seed.
    Act: read study names.
    Assert: adjustable fields keep the name. The seed changes it.
    """
    base = config(tmp_path, 1).study_name

    assert config(tmp_path, 5, print_responses=True).study_name == base
    assert config(tmp_path, 1, seed=1).study_name != base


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
    absent = read_checkpoint_status(config(tmp_path, 1))
    study(tmp_path, 1)
    finished = read_checkpoint_status(config(tmp_path, 1))
    with storage(tmp_path) as rdb:
        optuna.load_study(study_name=config(tmp_path, 1).study_name, storage=rdb).set_user_attr("finished", value=False)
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
    stored = config(tmp_path, 1).model_dump_json(exclude={"study": {"n_trials"}})
    with storage(tmp_path) as rdb:
        rdb.set_study_user_attr(rdb.get_study_id_from_name(config(tmp_path, 1).study_name), "config", stored)

    resumed = read_run_state(config(tmp_path, 1, print_responses=True), ExistingStudy.resume)

    assert resumed == RunState(batch_size=4, response_prefix="P"), f"Got {resumed}."


@pytest.mark.parametrize(("reported_value", "reported_text"), [(1.0, "one"), (2.5, "fixed")])
@pytest.mark.parametrize("precision", [2, 4])
@pytest.mark.parametrize("target", [0.3, 0.7])
@pytest.mark.parametrize("n_trials", [1, 3])
def test_study_logs_and_records_each_trial_with_its_baseline(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    *,
    n_trials: int,
    target: float,
    precision: int,
    reported_value: float,
    reported_text: str,
) -> None:
    """
    Arrange: fake model, method, two scorers with their own text.
    Act: run the trials.
    Assert: each summary shows each score text with its baseline text. Baseline line and each score line are logged.
    """
    model = ShiftModel(ShiftedOutputs())
    distance_baseline = f"{target:.{precision}f}"

    with caplog.at_level(logging.INFO, logger="llm_ablater.study"):
        result = run_study(
            config(tmp_path, n_trials),
            model,
            ShiftMethod(model),
            [DistanceScorer(target, precision), ReportedScorer(reported_value, reported_text)],
            RunState(batch_size=4, response_prefix="P"),
            ExistingStudy.resume,
            count().__next__,
            partial(MemoryUsage, resident=0, gpu=None),
            NoResponseStore(),
        )
    summaries = [
        f"distance: {trial.scores['distance'].text} (baseline {distance_baseline}), "
        f"reported: {reported_text} (baseline {reported_text})"
        for trial in result.trials
    ]

    assert [trial.summary for trial in result.trials] == summaries, f"Got {result.trials}."
    assert f"Baseline scores: distance: {distance_baseline}, reported: {reported_text}" in caplog.text, caplog.text
    assert all(
        f"  * distance: {trial.scores['distance'].text} (baseline {distance_baseline})" in caplog.messages
        and f"  * reported: {reported_text} (baseline {reported_text})" in caplog.messages
        for trial in result.trials
    ), f"Got log {caplog.messages}."


@pytest.mark.parametrize(
    "memory",
    [
        MemoryUsage(resident=2**30, gpu=None),
        MemoryUsage(resident=3 * 2**30, gpu=GpuMemory(allocated=2**31, reserved=5 * 2**30)),
    ],
)
@pytest.mark.parametrize("trial_seconds", [5.0, 90.0])
@pytest.mark.parametrize("method_name", ["shift", "Arbitrary-Rank Ablation (ARA)"])
@pytest.mark.parametrize("earlier_runs", [[], [2]])
@pytest.mark.parametrize("new_trials", [1, 3])
def test_study_logs_the_progress_of_each_trial(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    *,
    new_trials: int,
    earlier_runs: list[int],
    method_name: str,
    trial_seconds: float,
    memory: MemoryUsage,
) -> None:
    """
    Arrange: checkpoint after the earlier runs. Clock where each new trial takes the same time. Fixed memory usage.
    Act: run the new trials.
    Assert: each trial logs its header, parameters, steps, scores, elapsed time, remaining time unless last, and memory.
    """
    for trials in earlier_runs:
        study(tmp_path, trials)
    caplog.clear()
    completed = sum(earlier_runs)
    n_trials = completed + new_trials
    model = ShiftModel(ShiftedOutputs())

    with caplog.at_level(logging.INFO, logger="llm_ablater.study"):
        result = run_study(
            config(tmp_path, n_trials),
            model,
            ShiftMethod(model, method_name),
            [DistanceScorer(), ReportedScorer()],
            RunState(batch_size=4, response_prefix="P"),
            ExistingStudy.resume,
            iter(accumulate([0.0] + [trial_seconds] * new_trials)).__next__,
            lambda: memory,
            NoResponseStore(),
        )
    new_records = result.trials[completed:]
    expected = [
        message
        for finished, record in enumerate(new_records, start=1)
        for message in [
            f"Running trial {record.number + 1} of {n_trials}...",
            "* Parameters:",
            f"  * amount = {record.parameters.amount:.4f}",
            "* Resetting model...",
            f"* Modifying model using {method_name}...",
            "* Evaluating...",
            *[
                f"  * {name}: {score.text} (baseline {result.baseline[name].text})"
                for name, score in record.scores.items()
            ],
            f"Elapsed time: {format_duration(trial_seconds * finished)}",
            *(
                [f"Estimated remaining time: {format_duration(trial_seconds * (new_trials - finished))}"]
                if finished < new_trials
                else []
            ),
            *describe_memory(memory),
        ]
    ]

    assert len(new_records) == new_trials, f"Got trials {result.trials}."
    assert caplog.messages[1:] == expected, f"Got log {caplog.messages}."


@pytest.mark.parametrize("completed_trials", [1, 2])
@pytest.mark.parametrize(("stored_distance", "stored_reported"), [(0.2, 1.0), (0.6, 3.0)])
@pytest.mark.parametrize("amount", [0.5, 0.9])
def test_resume_of_a_checkpoint_with_float_scores_asks_for_a_restart(
    tmp_path: Path, *, amount: float, stored_distance: float, stored_reported: float, completed_trials: int
) -> None:
    """
    Arrange: checkpoint with trials. Add a trial with float scores, as an older version stored them.
    Act: resume with a trial count that includes the added trial.
    Assert: raises and asks for a restart.
    """
    study(tmp_path, completed_trials)
    with storage(tmp_path) as rdb:
        optuna.load_study(study_name=config(tmp_path, completed_trials).study_name, storage=rdb).add_trial(
            optuna.trial.create_trial(
                params={"amount": amount},
                distributions={"amount": optuna.distributions.FloatDistribution(0.0, 1.0)},
                value=stored_distance,
                user_attrs={
                    "parameters": {"amount": amount},
                    "scores": {"distance": stored_distance, "reported": stored_reported},
                },
            )
        )

    with pytest.raises(ValueError, match="older version"):
        study(tmp_path, completed_trials + 1)


def read_rows(path: Path) -> list[StoredResponse]:
    return [StoredResponse.model_validate_json(line) for line in path.read_text().splitlines()]


def test_study_without_a_responses_folder_stores_no_responses(tmp_path: Path) -> None:
    """
    Arrange: no responses folder. Scorer with responses.
    Act: two trials.
    Assert: the checkpoint is the only file. No folder.
    """
    study(tmp_path, 2, echo=EchoScorer())

    assert [path.name for path in tmp_path.iterdir()] == ["studies.db"], f"Got {list(tmp_path.iterdir())}."


def test_study_stores_baseline_and_trial_responses_by_scorer_and_prompt(tmp_path: Path) -> None:
    """
    Arrange: responses folder. Scorers with and without responses.
    Act: two trials.
    Assert: rows for the baseline, then each trial, one per prompt of the scorer with responses. File named as the checkpoint.
    """
    responses_dir = tmp_path / "responses"
    trials = study(tmp_path / "checkpoints", 2, responses_dir=responses_dir, echo=EchoScorer())

    rows = read_rows(responses_dir / "owner--model.jsonl")

    expected = [
        (trial, "echo", "s", user, response)
        for trial, response in [(None, "0.0"), *((number, str(amount)) for number, amount in trials)]
        for user in ["x", "y"]
    ]
    assert [(row.trial, row.scorer, row.system_prompt, row.prompt, row.response) for row in rows] == expected
    assert {row.model for row in rows} == {"owner/model"}


def test_resume_with_a_new_responses_folder_stores_the_rest_and_restart_keeps_them(tmp_path: Path) -> None:
    """
    Arrange: checkpoint, one trial, no responses folder.
    Act: resume with two trials and a responses folder. Then restart with one trial.
    Assert: resume stores the baseline and the added trial. Restart appends its baseline and trial to them.
    """
    responses_dir = tmp_path / "responses"
    study(tmp_path / "checkpoints", 1, echo=EchoScorer())

    study(tmp_path / "checkpoints", 2, responses_dir=responses_dir, echo=EchoScorer())
    resumed = [row.trial for row in read_rows(responses_dir / "owner--model.jsonl")]
    study(tmp_path / "checkpoints", 1, ExistingStudy.restart, responses_dir=responses_dir, echo=EchoScorer())
    restarted = [row.trial for row in read_rows(responses_dir / "owner--model.jsonl")]

    assert resumed == [None, None, 1, 1], f"Got {resumed}."
    assert restarted == [*resumed, None, None, 0, 0], f"Got {restarted}."


def test_failed_trial_stores_no_responses(tmp_path: Path) -> None:
    """
    Arrange: responses folder. Scorer that fails once the model is edited.
    Act: one trial.
    Assert: trial raises. Only the baseline rows are stored.
    """
    responses_dir = tmp_path / "responses"

    with pytest.raises(RuntimeError, match="scorer failed"):
        study(tmp_path / "checkpoints", 1, responses_dir=responses_dir, echo=EchoScorer(fail_edited=True))

    assert [row.trial for row in read_rows(responses_dir / "owner--model.jsonl")] == [None, None]


@pytest.mark.parametrize("responses_dir", ["checkpoints", "./checkpoints", "other/../checkpoints"])
def test_responses_folder_cannot_be_the_checkpoint_folder(responses_dir: str) -> None:
    """
    Arrange: responses folder that names the checkpoint folder.
    Act: build the study config.
    Assert: fails.
    """
    with pytest.raises(ValueError, match="responses_dir must differ from checkpoint_dir"):
        StudyConfig(checkpoint_dir=Path("checkpoints"), responses_dir=Path(responses_dir))


@pytest.mark.parametrize(("responses_file", "expected"), [(None, "owner--model.jsonl"), ("run.jsonl", "run.jsonl")])
def test_responses_file_name_is_set_or_model_name(tmp_path: Path, responses_file: str | None, expected: str) -> None:
    """
    Arrange: responses folder, file name set or not.
    Act: build store.
    Assert: set name wins. Else model name.
    """
    base = config(tmp_path / "checkpoints", 1, responses_dir=tmp_path / "responses")
    run_config = base.model_copy(update={"study": base.study.model_copy(update={"responses_file": responses_file})})

    store = build_response_store(run_config)

    assert isinstance(store, JsonlResponseStore)
    assert store.path == tmp_path / "responses" / expected


@pytest.mark.parametrize("responses_file", ["sub/run.jsonl", "../run.jsonl", "/tmp/run.jsonl"])
def test_responses_file_cannot_be_a_path(responses_file: str) -> None:
    """
    Arrange: file name with folders.
    Act: build the study config.
    Assert: fails.
    """
    with pytest.raises(ValueError, match="responses_file must be a file name"):
        StudyConfig(responses_file=responses_file)


def test_ctrl_c_during_a_trial_raises_without_traceback_log(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """
    Arrange: clock raises Ctrl+C in second trial.
    Act: run three trials.
    Assert: Ctrl+C raises. No traceback log. Checkpoint reads interrupted.
    """
    ticks = count()

    def clock() -> float:
        tick = next(ticks)
        if tick == 2:
            raise KeyboardInterrupt
        return float(tick)

    model = ShiftModel(ShiftedOutputs())

    with caplog.at_level(logging.INFO), pytest.raises(KeyboardInterrupt):
        run_study(
            config(tmp_path, 3),
            model,
            ShiftMethod(model),
            [DistanceScorer(), ReportedScorer()],
            RunState(batch_size=4, response_prefix="P"),
            ExistingStudy.resume,
            clock,
            partial(MemoryUsage, resident=0, gpu=None),
            NoResponseStore(),
        )

    assert not [record for record in caplog.records if record.exc_info], caplog.text
    assert read_checkpoint_status(config(tmp_path, 3)) == CheckpointStatus.interrupted
