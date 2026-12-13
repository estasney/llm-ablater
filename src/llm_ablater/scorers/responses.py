import logging
from collections.abc import Sequence
from typing import assert_never

from rich.markup import escape

from llm_ablater.config import Direction
from llm_ablater.evaluation import ScoredResponse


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
    match scored.passed:
        case True:
            style = "green"
        case False:
            style = "red"
        case None:
            style = "default"
        case _:
            assert_never(scored.passed)
    response = escape(scored.response if scored.response.strip() else "[empty]")
    lines = [
        f"[bold]System prompt:[/bold] {escape(scored.prompt.system)}",
        f"[bold]Prompt:[/bold] {escape(scored.prompt.user)}",
        f"[bold]Response:[/bold] [{style}]{response}[/{style}]",
    ]
    match scored.label:
        case str() as label:
            lines.append(f"[bold]Predicted label:[/bold] [{style}]{escape(label)}[/{style}]")
        case None:
            pass
        case _:
            assert_never(scored.label)
    for detail in scored.details:
        match detail.value:
            case str() as text:
                lines.append(f"[bold]{escape(detail.name)}:[/bold] {escape(text)}")
            case float() | int() as number:
                lines.append(f"[bold]{escape(detail.name)}:[/bold] {number:.4g}")
            case _:
                assert_never(detail.value)
    return "\n".join(lines) + "\n"


def log_responses(logger: logging.Logger, scored_responses: Sequence[ScoredResponse]) -> None:
    for scored in scored_responses:
        logger.info(format_scored_response(scored), extra={"markup": True, "highlighter": None})
