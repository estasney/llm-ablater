"""Response scorer interface, and the score every label scorer gives."""

import logging
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Protocol

from llm_ablater.config import Direction
from llm_ablater.evaluation import Detail, ScoredResponse, ScorerResult
from llm_ablater.prompts import Prompt
from llm_ablater.scorers.responses import judge_match, log_responses


@dataclass(frozen=True)
class ResponseScore:
    """None label means no label."""

    label: str | None
    details: tuple[Detail, ...] = ()


class ResponseScorer(Protocol):
    @property
    def labels(self) -> frozenset[str]:
        """Every label it can give."""
        ...

    def score_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> Sequence[ResponseScore]:
        """One per response."""
        ...


def reject_unknown_match_labels(match_labels: Collection[str], known: frozenset[str]) -> None:
    unknown = set(match_labels) - known
    if unknown:
        raise ValueError(f"Unknown match_labels: {sorted(unknown)}. Valid labels: {sorted(known)}")


def score_labels(
    prompts: Sequence[Prompt],
    responses: Sequence[str],
    scores: Sequence[ResponseScore],
    match_labels: Collection[str],
    objective: Direction | None,
    *,
    print_responses: bool,
) -> ScorerResult:
    """Share of responses with a match label. Each response is judged by the objective."""
    scored = tuple(
        ScoredResponse(
            prompt,
            response,
            score.label,
            judge_match(matched=score.label in match_labels, objective=objective),
            score.details,
        )
        for prompt, response, score in zip(prompts, responses, scores, strict=True)
    )
    if print_responses:
        log_responses(logging.getLogger(__name__), scored)
    matched = sum(score.label in match_labels for score in scores)
    return ScorerResult(value=matched / len(prompts), text=f"{matched}/{len(prompts)}", responses=scored)
