import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import assert_never

from rich.markup import escape

from llm_ablater.config import Direction


@dataclass(frozen=True)
class ScoredResponse:
    response: str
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
    return f"[{style}]{response}[/{style}]\n"


def log_responses(logger: logging.Logger, scored_responses: Sequence[ScoredResponse]) -> None:
    for scored in scored_responses:
        logger.info(format_scored_response(scored), extra={"markup": True, "highlighter": None})
