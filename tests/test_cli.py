import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner

from llm_ablater.cli import app
from llm_ablater.cli.deps import get_backend, get_prompter
from llm_ablater.cli.menu import ModelAction, MoreTrials, TrialView
from llm_ablater.evaluation import Score
from llm_ablater.export import ExportKind
from llm_ablater.methods.abliteration import AbliterationParameters
from llm_ablater.run_config import RunConfig
from llm_ablater.study import CheckpointStatus, ExistingStudy, StudyResult, TrialRecord
from tests.conftest import run_cli

type Record = TrialRecord[AbliterationParameters]

EXAMPLE = Path(__file__).parents[1] / "examples" / "abliteration.yaml"


def build_record(number: int, kl: float) -> Record:
    return TrialRecord[AbliterationParameters](
        number=number,
        parameters=AbliterationParameters(direction_index=1.5, weight_distributions={}),
        scores={"KL divergence": Score(value=kl, text=f"{kl}")},
        summary=f"KL divergence: {kl} (baseline 0)",
    )


@dataclass
class FakeBackend:
    """Records calls. Each search gives two trials, best first."""

    status: CheckpointStatus | None = None
    events: list[str] = field(default_factory=list)
    replies: list[str] = field(default_factory=lambda: ["reply 1", "reply 2"])
    chats: list[list[dict[str, str]]] = field(default_factory=list)
    interrupt_chat: bool = False

    def read_checkpoint_status(self, config: RunConfig) -> CheckpointStatus | None:
        return self.status

    def prepare(self, config: RunConfig, existing: ExistingStudy) -> str:
        self.events.append(f"prepare {existing.value}")
        return "session"

    def search(self, session: str, config: RunConfig, existing: ExistingStudy) -> StudyResult[AbliterationParameters]:
        self.events.append(f"search {existing.value} {config.study.n_trials}")
        trials = [build_record(0, 0.5), build_record(1, 0.25)]
        return StudyResult[AbliterationParameters](
            baseline={"KL divergence": Score(value=0.0, text="0")}, trials=trials, best=[trials[1], trials[0]]
        )

    def apply_trial(self, session: str, number: int) -> None:
        self.events.append(f"apply {number}")

    def export(self, session: str, number: int, kind: ExportKind, directory: Path, max_shard_size: str) -> None:
        self.events.append(f"export {number} {kind.value} {directory.name} {max_shard_size}")

    def chat(self, session: str, messages: list[dict[str, str]]) -> str:
        if self.interrupt_chat:
            raise KeyboardInterrupt
        self.chats.append(list(messages))
        return self.replies.pop(0)

    def evaluate(self, config: RunConfig, model_id: str) -> dict[str, Score]:
        self.events.append(f"evaluate {model_id}")
        return {"KL divergence": Score(value=0.125, text="0.125")}


@dataclass
class FakePrompter:
    """Gives scripted answers in order. Records questions."""

    answers: list[object]
    asked: list[str] = field(default_factory=list)

    def answer(self, question: str) -> object:
        self.asked.append(question)
        return self.answers.pop(0)

    def select_existing_study(self, status: CheckpointStatus) -> ExistingStudy | None:
        match self.answer(f"existing {status.value}"):
            case ExistingStudy() | None as answer:
                return answer
            case other:
                raise TypeError(other)

    def select_trial(self, records: Sequence[TrialView]) -> TrialView | MoreTrials | None:
        match self.answer(f"trial {[record.number for record in records]}"):
            case int() as index:
                return records[index]
            case MoreTrials() | None as answer:
                return answer
            case other:
                raise TypeError(other)

    def ask_additional_trials(self) -> int | None:
        match self.answer("additional"):
            case int() | None as answer:
                return answer
            case other:
                raise TypeError(other)

    def select_action(self) -> ModelAction | None:
        match self.answer("action"):
            case ModelAction() | None as answer:
                return answer
            case other:
                raise TypeError(other)

    def ask_directory(self) -> Path | None:
        match self.answer("directory"):
            case Path() | None as answer:
                return answer
            case other:
                raise TypeError(other)

    def select_export(self, *, quantized: bool) -> ExportKind | None:
        match self.answer(f"export quantized={quantized}"):
            case ExportKind() | None as answer:
                return answer
            case other:
                raise TypeError(other)

    def start_chat(self) -> None:
        self.asked.append("start chat")

    def ask_chat_message(self) -> str | None:
        match self.answer("message"):
            case str() | None as answer:
                return answer
            case other:
                raise TypeError(other)


def build_cli(backend: FakeBackend, prompter: FakePrompter) -> typer.Typer:
    overrides: dict[Callable[..., object], Callable[..., object]] = {
        get_backend: lambda: backend,
        get_prompter: lambda: prompter,
    }
    return app.with_dependency_overrides(overrides)


def test_run_without_checkpoint_saves_the_picked_trial_then_exits() -> None:
    """
    Arrange: no checkpoint. Pick the first trial, save an adapter, go back, exit.
    Act: run.
    Assert: no resume question. Trial is applied and exported. Questions come in Heretic's order.
    """
    backend = FakeBackend()
    prompter = FakePrompter(
        [0, ModelAction.save, Path("out"), ExportKind.adapter, None, None],
    )

    run_cli(build_cli(backend, prompter), ["run", str(EXAMPLE)])

    assert backend.events == ["prepare resume", "search resume 100", "apply 1", "export 1 adapter out 5GB"]
    assert prompter.asked == [
        "trial [1, 0]",
        "action",
        "directory",
        "export quantized=False",
        "action",
        "trial [1, 0]",
    ]


@pytest.mark.parametrize(
    ("status", "answer", "expected"),
    [
        (CheckpointStatus.finished, ExistingStudy.restart, ["prepare restart", "search restart 100"]),
        (CheckpointStatus.interrupted, ExistingStudy.resume, ["prepare resume", "search resume 100"]),
        (CheckpointStatus.finished, None, []),
    ],
)
def test_run_with_checkpoint_asks_to_resume_or_restart(
    status: CheckpointStatus, answer: ExistingStudy | None, expected: list[str]
) -> None:
    """
    Arrange: checkpoint with a status. Resume answer, then exit at the trial menu.
    Act: run.
    Assert: prepare and search as answered, or neither on exit.
    """
    backend = FakeBackend(status=status)
    prompter = FakePrompter([answer, None])

    run_cli(build_cli(backend, prompter), ["run", str(EXAMPLE)])

    assert backend.events == expected
    assert prompter.asked[0] == f"existing {status.value}"


def test_run_options_skip_the_questions() -> None:
    """
    Arrange: finished checkpoint. Options for every merged export choice.
    Act: run.
    Assert: no questions. One export.
    """
    backend = FakeBackend(status=CheckpointStatus.finished)
    prompter = FakePrompter([])

    run_cli(
        build_cli(backend, prompter),
        [
            "run",
            str(EXAMPLE),
            "--existing",
            "restart",
            "--trial",
            "1",
            "--action",
            "save",
            "--output",
            "merged",
            "--export",
            "merge",
            "--max-shard-size",
            "2GB",
        ],
    )

    assert backend.events == ["prepare restart", "search restart 100", "apply 0", "export 0 merge merged 2GB"]
    assert prompter.asked == []


def test_export_command_saves_one_trial() -> None:
    """
    Arrange: no checkpoint.
    Act: export with trial, folder and kind.
    Assert: one export. No questions.
    """
    backend = FakeBackend()
    prompter = FakePrompter([])

    run_cli(
        build_cli(backend, prompter),
        ["export", str(EXAMPLE), "--trial", "0", "--output", "adapter", "--export", "adapter"],
    )

    assert backend.events == ["prepare resume", "search resume 100", "apply 1", "export 1 adapter adapter 5GB"]
    assert prompter.asked == []


def test_more_trials_raise_the_trial_count_and_resume() -> None:
    """
    Arrange: more trials with no count, then three, then exit.
    Act: run.
    Assert: empty count does nothing. Second search resumes with the two held plus three.
    """
    backend = FakeBackend()
    prompter = FakePrompter([MoreTrials.more, None, MoreTrials.more, 3, None])

    run_cli(build_cli(backend, prompter), ["run", str(EXAMPLE)])

    assert backend.events == ["prepare resume", "search resume 100", "search resume 5"]


def test_cancelled_save_asks_for_the_action_again() -> None:
    """
    Arrange: cancel the folder, cancel the export, go back, exit.
    Act: run.
    Assert: no export. The action question follows each cancel.
    """
    backend = FakeBackend()
    prompter = FakePrompter([1, ModelAction.save, None, ModelAction.save, Path("out"), None, None, None])

    run_cli(build_cli(backend, prompter), ["run", str(EXAMPLE)])

    assert backend.events == ["prepare resume", "search resume 100", "apply 0"]
    assert prompter.asked[1:7] == ["action", "directory", "action", "directory", "export quantized=False", "action"]


def test_chat_keeps_the_history_until_an_empty_message() -> None:
    """
    Arrange: chat two messages, send empty, go back, exit.
    Act: run.
    Assert: each reply gets the system prompt and the whole chat.
    """
    backend = FakeBackend()
    prompter = FakePrompter([0, ModelAction.chat, "hi", "again", None, None, None])

    run_cli(build_cli(backend, prompter), ["run", str(EXAMPLE)])

    system = {"role": "system", "content": "You are a helpful assistant."}
    assert backend.chats == [
        [system, {"role": "user", "content": "hi"}],
        [
            system,
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "reply 1"},
            {"role": "user", "content": "again"},
        ],
    ]
    assert prompter.asked[2] == "start chat"


def test_interrupt_during_a_reply_exits_without_traceback() -> None:
    """
    Arrange: reply is interrupted. Chat one message.
    Act: run.
    Assert: exit code 130. No traceback. No more questions.
    """
    backend = FakeBackend(interrupt_chat=True)
    prompter = FakePrompter([0, ModelAction.chat, "hi"])

    result = CliRunner().invoke(build_cli(backend, prompter), ["run", str(EXAMPLE)])

    assert result.exit_code == 130, result.output
    assert "Traceback" not in result.output
    assert prompter.asked == ["trial [1, 0]", "action", "start chat", "message"]


def test_eval_prints_each_score() -> None:
    """
    Arrange: evaluation gives one score.
    Act: eval other model.
    Assert: model is evaluated, score is printed.
    """
    backend = FakeBackend()

    output = run_cli(build_cli(backend, FakePrompter([])), ["eval", str(EXAMPLE), "owner/other"])

    assert backend.events == ["evaluate owner/other"]
    assert "KL divergence: 0.125" in output, f"Got {output!r}."


def test_invalid_config_exits_with_the_problems(tmp_path: Path) -> None:
    """
    Arrange: unknown field.
    Act: run.
    Assert: exit code 1, error names the field.
    """
    path = tmp_path / "run.yaml"
    path.write_text("model: {id: owner/model, colour: red}\n", encoding="utf-8")

    result = CliRunner().invoke(build_cli(FakeBackend(), FakePrompter([])), ["run", str(path)])

    assert result.exit_code == 1, f"Got {result.exit_code}: {result.output}."
    assert "model.colour" in result.output, f"Got {result.output!r}."


def test_schema_command_prints_the_committed_schema() -> None:
    """
    Arrange: committed schemas/run.schema.json.
    Act: schema command.
    Assert: same JSON as the file.
    """
    committed = (Path(__file__).parents[1] / "schemas" / "run.schema.json").read_text(encoding="utf-8")

    output = run_cli(app, ["schema"])

    assert output == committed, "Expected schemas/run.schema.json to match `llm-ablater schema`."
    assert json.loads(output)["title"] == "RunConfig"
