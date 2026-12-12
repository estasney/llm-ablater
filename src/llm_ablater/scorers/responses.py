import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import assert_never

from rich.markup import escape

from llm_ablater.config import Direction
from llm_ablater.prompts import Prompt


@dataclass(frozen=True)
class ScoredResponse:
    prompt: Prompt
    response: str
    note: str | None
    passed: bool | None


def judge_match(*, matched: bool, objective: Direction | None) -> bool | None:
    match objective:
        case Direction.minimize:
            return not matched
        case Direction.maximize:
            return matched
        case None:
            return None
        case _:
            assert_never(objective)


def format_scored_response(scored: ScoredResponse) -> str:
    response = escape(scored.response if scored.response.strip() else "[empty]")
    match scored.passed:
        case True:
            response = f"[green]{response}[/green]"
        case False:
            response = f"[red]{response}[/red]"
        case None:
            pass
        case _:
            assert_never(scored.passed)
    lines = [f"[bold]Prompt:[/bold] {escape(scored.prompt.user)}", f"[bold]Response:[/bold] {response}"]
    note = [] if scored.note is None else [escape(scored.note)]
    return "\n".join([*lines, *note]) + "\n"


def log_responses(logger: logging.Logger, scored_responses: Sequence[ScoredResponse]) -> None:
    for scored in scored_responses:
        logger.info(format_scored_response(scored), extra={"markup": True})
