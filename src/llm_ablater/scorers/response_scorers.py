"""Response scorer interface, and the score every label scorer gives."""

import logging
from collections.abc import Collection, Sequence
from typing import Protocol

from llm_ablater.config import Direction
from llm_ablater.evaluation import ScoredResponse, ScorerResult
from llm_ablater.prompts import Prompt
from llm_ablater.scorers.responses import judge_match, log_responses


class ResponseScorer(Protocol):
    @property
    def labels(self) -> frozenset[str]:
        """Every label it can give."""
        ...

    def score_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> Sequence[str | None]:
        """One per response. None means no label."""
        ...


def reject_unknown_match_labels(match_labels: Collection[str], known: frozenset[str]) -> None:
    unknown = set(match_labels) - known
    if unknown:
        raise ValueError(f"Unknown match_labels: {sorted(unknown)}. Valid labels: {sorted(known)}")


def score_labels(
    prompts: Sequence[Prompt],
    responses: Sequence[str],
    labels: Sequence[str | None],
    match_labels: Collection[str],
    objective: Direction | None,
    *,
    print_responses: bool,
) -> ScorerResult:
    """Share of responses with a match label. Each response is judged by the objective."""
    scored = tuple(
        ScoredResponse(prompt, response, label, judge_match(matched=label in match_labels, objective=objective))
        for prompt, response, label in zip(prompts, responses, labels, strict=True)
    )
    if print_responses:
        log_responses(logging.getLogger(__name__), scored)
    matched = sum(label in match_labels for label in labels)
    return ScorerResult(value=matched / len(prompts), text=f"{matched}/{len(prompts)}", responses=scored)
