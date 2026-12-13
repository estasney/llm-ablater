import logging
from collections.abc import Sequence
from typing import assert_never

from rich.markup import escape

from llm_ablater.config import Direction
from llm_ablater.evaluation import Detail, ScoredResponse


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


def format_detail_value(value: float | str) -> str:
    match value:
        case str() as text:
            return escape(text)
        case float() | int() as number:
            return f"{number:.4g}"
        case _:
            assert_never(value)


def format_confidence(details: tuple[Detail, ...]) -> str:
    """Confidence goes beside label. Two decimals."""
    match next((detail.value for detail in details if detail.name == "Confidence"), None):
        case float() | int() as number:
            return f" ({number:.2f})"
        case str() as text:
            return f" ({escape(text)})"
        case None:
            return ""
        case unknown:
            assert_never(unknown)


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
            confidence = format_confidence(scored.details)
            lines.append(f"[bold]Predicted label:[/bold] [{style}]{escape(label)}[/{style}]{confidence}")
        case None:
            pass
        case _:
            assert_never(scored.label)
    shown = (detail for detail in scored.details if scored.label is None or detail.name != "Confidence")
    lines.extend(f"[bold]{escape(detail.name)}:[/bold] {format_detail_value(detail.value)}" for detail in shown)
    return "\n".join(lines) + "\n"


def log_responses(logger: logging.Logger, scored_responses: Sequence[ScoredResponse]) -> None:
    for scored in scored_responses:
        logger.info(format_scored_response(scored), extra={"markup": True, "highlighter": None})
