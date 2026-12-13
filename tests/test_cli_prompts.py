from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import pytest
import questionary
from questionary import Choice
from rich.console import Console

from llm_ablater.cli.menu import ModelAction, MoreTrials
from llm_ablater.cli.prompts import QuestionaryPrompter
from llm_ablater.evaluation import Score
from llm_ablater.export import ExportKind
from llm_ablater.methods.abliteration import AbliterationParameters
from llm_ablater.study import CheckpointStatus, ExistingStudy, TrialRecord


@dataclass
class FakeQuestion:
    answer: object
    raised: type[BaseException] | None = None

    def unsafe_ask(self) -> object:
        if self.raised is not None:
            raise self.raised
        return self.answer


@dataclass
class FakeQuestionary:
    """Fake questionary. Records questions and choice titles."""

    answers: list[FakeQuestion]
    asked: list[tuple[str, list[str]]]

    def ask(self, message: str, choices: list[Choice] | None = None, **options: object) -> FakeQuestion:
        self.asked.append((message, [str(choice.title) for choice in choices or []]))
        return self.answers.pop(0)


def build_prompter(
    monkeypatch: pytest.MonkeyPatch, answers: list[FakeQuestion]
) -> tuple[QuestionaryPrompter, FakeQuestionary, Console]:
    fake = FakeQuestionary(answers, [])
    for name in ["select", "text", "path"]:
        monkeypatch.setattr(questionary, name, fake.ask)
    console = Console(record=True, width=200)
    return QuestionaryPrompter(console), fake, console


@pytest.mark.parametrize(
    ("status", "title", "explanation"),
    [
        (CheckpointStatus.finished, "Show the results from the previous run", "already processed this model."),
        (CheckpointStatus.interrupted, "Continue the previous run", "but the run was interrupted."),
    ],
)
def test_existing_study_question_names_the_checkpoint_status(
    monkeypatch: pytest.MonkeyPatch, status: CheckpointStatus, title: str, explanation: str
) -> None:
    """
    Arrange: answer restart.
    Act: ask about checkpoint of status.
    Assert: answer returns. First choice fits the status. Explanation is printed.
    """
    prompter, fake, console = build_prompter(monkeypatch, [FakeQuestion(ExistingStudy.restart)])

    actual = prompter.select_existing_study(status)

    assert actual == ExistingStudy.restart
    assert fake.asked[0][1][0] == title
    assert explanation in console.export_text()


def test_trial_question_lists_the_trials_then_more_and_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Arrange: one trial. Answer more trials.
    Act: ask for a trial.
    Assert: choices are trial title, more trials, exit.
    """
    record = TrialRecord[AbliterationParameters](
        number=6,
        parameters=AbliterationParameters(direction_index=None, weight_distributions={}),
        scores={"KL divergence": Score(value=0.5, text="0.5")},
        summary="KL divergence: 0.5 (baseline 0)",
    )
    prompter, fake, _ = build_prompter(monkeypatch, [FakeQuestion(MoreTrials.more)])

    actual = prompter.select_trial([record])

    assert actual == MoreTrials.more
    assert fake.asked[0][1] == ["[Trial   7] KL divergence: 0.5 (baseline 0)", "Run additional trials", "Exit program"]


def test_additional_trials_question_asks_again_until_a_positive_number(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Arrange: word, zero, four, empty.
    Act: ask twice.
    Assert: four after two complaints. Empty gives None.
    """
    answers = [FakeQuestion("many"), FakeQuestion("0"), FakeQuestion("4"), FakeQuestion("")]
    prompter, _, console = build_prompter(monkeypatch, answers)

    actual = [prompter.ask_additional_trials(), prompter.ask_additional_trials()]

    assert actual == [4, None]
    printed = console.export_text()
    assert "Please enter a number." in printed
    assert "Please enter a number greater than 0." in printed


def test_action_and_folder_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Arrange: chat, folder, empty folder.
    Act: ask for action, then folder twice.
    Assert: chat, folder path, None.
    """
    answers = [FakeQuestion(ModelAction.chat), FakeQuestion("out/model"), FakeQuestion("")]
    prompter, fake, _ = build_prompter(monkeypatch, answers)

    actual = (prompter.select_action(), prompter.ask_directory(), prompter.ask_directory())

    assert actual == (ModelAction.chat, Path("out/model"), None)
    assert fake.asked[0][1][-1] == "Return to the trial selection menu"


@pytest.mark.parametrize(("quantized", "warned"), [(True, True), (False, False)])
def test_export_question_warns_about_ram_only_for_a_quantized_model(
    monkeypatch: pytest.MonkeyPatch, *, quantized: bool, warned: bool
) -> None:
    """
    Arrange: answer merge.
    Act: ask export kind, quantized and not.
    Assert: RAM warning and merge note show only when quantized.
    """
    prompter, fake, console = build_prompter(monkeypatch, [FakeQuestion(ExportKind.merge)])

    actual = prompter.select_export(quantized=quantized)

    assert actual == ExportKind.merge
    assert ("WARNING" in console.export_text()) == warned
    assert fake.asked[0][1][0].endswith("(requires sufficient RAM)") == warned


def test_chat_message_ends_on_empty_text_or_eof(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Arrange: message, empty, Ctrl+D.
    Act: ask three.
    Assert: the message, then None for each.
    """
    answers = [FakeQuestion("hi"), FakeQuestion(""), FakeQuestion(None, EOFError)]
    prompter, _, console = build_prompter(monkeypatch, answers)
    prompter.start_chat()

    actual = [prompter.ask_chat_message() for _ in range(3)]

    assert actual == ["hi", None, None]
    assert "Send an empty message" in console.export_text()


@pytest.mark.parametrize(
    "ask",
    [QuestionaryPrompter.select_action, QuestionaryPrompter.ask_directory, QuestionaryPrompter.ask_chat_message],
    ids=["select", "path", "chat"],
)
def test_ctrl_c_in_a_question_raises(
    monkeypatch: pytest.MonkeyPatch, ask: Callable[[QuestionaryPrompter], object]
) -> None:
    """
    Arrange: question raises Ctrl+C.
    Act: ask.
    Assert: Ctrl+C raises. Program exits.
    """
    prompter, _, _ = build_prompter(monkeypatch, [FakeQuestion(None, KeyboardInterrupt)])

    with pytest.raises(KeyboardInterrupt):
        ask(prompter)


@pytest.mark.parametrize(
    "ask",
    [
        partial(QuestionaryPrompter.select_existing_study, status=CheckpointStatus.finished),
        partial(QuestionaryPrompter.select_trial, records=[]),
        QuestionaryPrompter.select_action,
    ],
    ids=["existing", "trial", "action"],
)
def test_exit_or_back_choice_gives_none(
    monkeypatch: pytest.MonkeyPatch, ask: Callable[[QuestionaryPrompter], object]
) -> None:
    """
    Arrange: real questionary choices. Pick last one, exit or back.
    Act: ask.
    Assert: None, not the title.
    """

    def pick_last(message: str, choices: list[Choice], **options: object) -> FakeQuestion:
        return FakeQuestion(choices[-1].value)

    monkeypatch.setattr(questionary, "select", pick_last)

    actual = ask(QuestionaryPrompter(Console(record=True)))

    assert actual is None, f"Got {actual!r}."
