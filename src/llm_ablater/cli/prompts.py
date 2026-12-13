"""Questionary prompts for the menu. Question text is from Heretic."""

from collections.abc import Sequence
from enum import Enum
from pathlib import Path
from typing import assert_never

import questionary
from questionary import Choice, Style
from rich.console import Console

from llm_ablater.cli.menu import ModelAction, MoreTrials, TrialView, format_trial_title
from llm_ablater.export import ExportKind
from llm_ablater.study import CheckpointStatus, ExistingStudy


class Leave(Enum):
    """Exit or back choice. questionary gives the title for a None value."""

    leave = "leave"


class QuestionaryPrompter:
    def __init__(self, console: Console) -> None:
        self.console = console
        self.style = Style([("highlighted", "reverse")])

    def select_or_leave[T](self, message: str, options: Sequence[tuple[str, T]], leave_title: str) -> T | None:
        """Options are title and value. Leave choice, last, or Ctrl+C gives None."""
        choices = [
            *(Choice(title=title, value=value) for title, value in options),
            Choice(title=leave_title, value=Leave.leave),
        ]
        match questionary.select(message, choices=choices, style=self.style).ask():
            case Leave.leave | None:
                return None
            case answer:
                return answer

    def select_existing_study(self, status: CheckpointStatus) -> ExistingStudy | None:
        match status:
            case CheckpointStatus.finished:
                self.console.print(
                    "\n[green]You have already processed this model.[/] "
                    "You can show the results from the previous run, allowing you to export models or to run "
                    "additional trials. Alternatively, you can ignore the previous run and start from scratch. "
                    "This will delete the checkpoint file and all results from the previous run.\n"
                )
                resume_title = "Show the results from the previous run"
            case CheckpointStatus.interrupted:
                self.console.print(
                    "\n[yellow]You have already processed this model, but the run was interrupted.[/] "
                    "You can continue the previous run from where it stopped. "
                    "Alternatively, you can ignore the previous run and start from scratch. "
                    "This will delete the checkpoint file and all results from the previous run.\n"
                )
                resume_title = "Continue the previous run"
            case unknown:
                assert_never(unknown)
        return self.select_or_leave(
            "How would you like to proceed?",
            options=[
                (resume_title, ExistingStudy.resume),
                ("Ignore the previous run and start from scratch", ExistingStudy.restart),
            ],
            leave_title="Exit program",
        )

    def select_trial(self, records: Sequence[TrialView]) -> TrialView | MoreTrials | None:
        self.console.print(
            "\nThe following trials resulted in Pareto optimal combinations of the optimization objectives. "
            "After selecting a trial, you will be able to save the model or chat with it to test how well it works. "
            "You can return to this menu later to select a different trial.\n"
        )
        return self.select_or_leave(
            "Which trial do you want to use?",
            options=[
                *((format_trial_title(record), record) for record in records),
                ("Run additional trials", MoreTrials.more),
            ],
            leave_title="Exit program",
        )

    def ask_additional_trials(self) -> int | None:
        while True:
            match questionary.text("How many additional trials do you want to run?").ask():
                case None | "":
                    return None
                case text if text.isdigit() and int(text) > 0:
                    return int(text)
                case text if text.isdigit():
                    self.console.print("[red]Please enter a number greater than 0.[/]")
                case _:
                    self.console.print("[red]Please enter a number.[/]")

    def select_action(self) -> ModelAction | None:
        self.console.print()
        return self.select_or_leave(
            "What do you want to do with the decensored model?",
            options=[
                ("Save the model to a local folder", ModelAction.save),
                ("Chat with the model", ModelAction.chat),
            ],
            leave_title="Return to the trial selection menu",
        )

    def ask_directory(self) -> Path | None:
        match questionary.path("Path to the folder:", only_directories=True).ask():
            case None | "":
                return None
            case text:
                return Path(text)

    def select_export(self, *, quantized: bool) -> ExportKind | None:
        if quantized:
            self.console.print(
                "\nThe model was loaded with quantization. Merging requires reloading the base model.\n"
                "[yellow]WARNING: CPU merging requires dequantizing the entire model to system RAM.[/]\n"
                "[yellow]This can lead to system freezes if you run out of memory.[/]\n"
                "[yellow]Rule of thumb: You need approximately 3x the parameter count in GB RAM.[/]\n"
                "[yellow]Example: A 27B model requires ~80GB RAM. A 70B model requires ~200GB RAM.[/]\n"
            )
        return questionary.select(
            "How do you want to export the model?",
            choices=[
                Choice(
                    title="Merge the LoRA and export the full model"
                    + (" (requires sufficient RAM)" if quantized else ""),
                    value=ExportKind.merge,
                ),
                Choice(title="Export the LoRA only (can be merged later)", value=ExportKind.adapter),
            ],
            style=self.style,
        ).ask()

    def start_chat(self) -> None:
        self.console.print("\n[cyan]Press Ctrl+C at any time to return to the menu.[/]")

    def ask_chat_message(self) -> str | None:
        try:
            message = questionary.text("User:", qmark=">").unsafe_ask()
        except (KeyboardInterrupt, EOFError):
            return None
        if message:
            self.console.print("[bold]Assistant:[/] ", end="")
        return message or None
