"""Menu flow, as in Heretic. Resume or restart, pick a trial, then save or chat.

Each choice comes from the command line if set, else from the prompter.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol, assert_never

from pydantic import BaseModel

from llm_ablater.export import ExportKind, flatten_parameters
from llm_ablater.quantization import NoQuantization
from llm_ablater.run_config import RunConfig
from llm_ablater.study import CheckpointStatus, ExistingStudy


class ModelAction(Enum):
    save = "save"
    chat = "chat"


class MoreTrials(Enum):
    more = "more"


@dataclass(frozen=True)
class MenuChoices:
    """From the command line. None means ask."""

    existing: ExistingStudy | None = None
    trial: int | None = None
    additional_trials: int | None = None
    action: ModelAction | None = None
    directory: Path | None = None
    export: ExportKind | None = None
    max_shard_size: str = "5GB"


class TrialView(Protocol):
    """Parameters may be of any method type."""

    @property
    def number(self) -> int: ...

    @property
    def parameters(self) -> BaseModel: ...

    @property
    def scores(self) -> dict[str, float]: ...


class StudyView(Protocol):
    @property
    def trials(self) -> Sequence[TrialView]: ...

    @property
    def best(self) -> Sequence[TrialView]:
        """Pareto front, in menu order."""
        ...


class Backend[S](Protocol):
    """`S` holds the loaded model between calls."""

    def read_checkpoint_status(self, config: RunConfig) -> CheckpointStatus | None: ...

    def prepare(self, config: RunConfig, existing: ExistingStudy) -> S: ...

    def search(self, session: S, config: RunConfig, existing: ExistingStudy) -> StudyView: ...

    def apply_trial(self, session: S, number: int) -> None: ...

    def export(self, session: S, number: int, kind: ExportKind, directory: Path, max_shard_size: str) -> None: ...

    def chat(self, session: S, messages: list[dict[str, str]]) -> str:
        """Next assistant message, shown as it streams."""
        ...

    def evaluate(self, config: RunConfig, model_id: str) -> dict[str, float]:
        """Scores of another model against the configured baselines."""
        ...


class Prompter(Protocol):
    """None means cancel or exit."""

    def select_existing_study(self, status: CheckpointStatus) -> ExistingStudy | None: ...

    def select_trial(self, records: Sequence[TrialView]) -> TrialView | MoreTrials | None: ...

    def ask_additional_trials(self) -> int | None: ...

    def select_action(self) -> ModelAction | None: ...

    def ask_directory(self) -> Path | None: ...

    def select_export(self, *, quantized: bool) -> ExportKind | None: ...

    def start_chat(self) -> None: ...

    def ask_chat_message(self) -> str | None:
        """An empty message, Ctrl+C or Ctrl+D ends the chat."""
        ...


def format_trial_title(record: TrialView) -> str:
    scores = ", ".join(f"{name}: {value:.4f}" for name, value in record.scores.items())
    return f"[Trial {record.number + 1:>3}] {scores}"


def chat_with_model[S](backend: Backend[S], prompter: Prompter, session: S, system_prompt: str) -> None:
    """Ctrl+C during a response also ends the chat, as in Heretic."""
    prompter.start_chat()
    messages = [{"role": "system", "content": system_prompt}]
    while message := prompter.ask_chat_message():
        messages.append({"role": "user", "content": message})
        try:
            response = backend.chat(session, messages)
        except KeyboardInterrupt:
            return
        messages.append({"role": "assistant", "content": response})


def run_model_actions[S](
    backend: Backend[S], prompter: Prompter, session: S, config: RunConfig, choices: MenuChoices, number: int
) -> None:
    """Loop until the user goes back. A command line action runs once."""
    action_loop_active = True
    while action_loop_active:
        if choices.action is not None:
            action_loop_active = False
        match choices.action or prompter.select_action():
            case None:
                return
            case ModelAction.save:
                directory = choices.directory or prompter.ask_directory()
                if directory is None:
                    continue
                quantized = not isinstance(config.quantization, NoQuantization)
                kind = choices.export or prompter.select_export(quantized=quantized)
                if kind is None:
                    continue
                backend.export(session, number, kind, directory, choices.max_shard_size)
            case ModelAction.chat:
                chat_with_model(backend, prompter, session, config.generation.system_prompt)
            case unknown:
                assert_never(unknown)


def run_menu[S](backend: Backend[S], prompter: Prompter, config: RunConfig, choices: MenuChoices) -> None:
    logger = logging.getLogger(__name__)
    match backend.read_checkpoint_status(config):
        case None:
            existing = ExistingStudy.resume
        case status:
            match choices.existing or prompter.select_existing_study(status):
                case None:
                    return
                case chosen:
                    existing = chosen
    session = backend.prepare(config, existing)
    result = backend.search(session, config, existing)
    trial_loop_active = True
    while trial_loop_active:
        records = result.best
        logger.info("Optimization finished!")
        while trial_loop_active:
            # A command line trial is used once.
            if choices.trial is not None:
                trial_loop_active = False
            match records[choices.trial] if choices.trial is not None else prompter.select_trial(records):
                case None:
                    return
                case MoreTrials.more:
                    additional = choices.additional_trials or prompter.ask_additional_trials()
                    if not additional:
                        continue
                    study = config.study.model_copy(update={"n_trials": len(result.trials) + additional})
                    config = config.model_copy(update={"study": study})
                    result = backend.search(session, config, ExistingStudy.resume)
                    break
                case record:
                    logger.info("Restoring model from trial %d...", record.number + 1)
                    logger.info("Parameters:")
                    for name, value in flatten_parameters(record.parameters.model_dump(mode="json")).items():
                        logger.info("  %s = %s", name, value)
                    backend.apply_trial(session, record.number)
                    run_model_actions(backend, prompter, session, config, choices, record.number)
