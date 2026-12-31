"""Response scorer interface, and the score every label scorer gives."""

import logging
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Literal, Protocol, assert_never

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat

from llm_ablater.config import Direction
from llm_ablater.evaluation import Detail, ScoredResponse, ScorerResult
from llm_ablater.prompts import Prompt
from llm_ablater.scorers.kinds import ScoringKind
from llm_ablater.scorers.responses import judge_match, log_responses


class LabelScoring(BaseModel):
    """Share of responses with a match label."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ScoringKind.label] = ScoringKind.label


class ConfidenceScoring(BaseModel):
    """Mean probability of a match label, with a penalty for uncertainty."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ScoringKind.confidence] = ScoringKind.confidence
    uncertainty_penalty: NonNegativeFloat = Field(
        default=1.0, description="Standard errors counted against the objective."
    )


type Scoring = Annotated[LabelScoring | ConfidenceScoring, Field(discriminator="kind")]


@dataclass(frozen=True)
class ResponseScore:
    probabilities: Mapping[str, float] | None
    """Probability of each label. A threshold gives its label 1. None means no label."""
    details: tuple[Detail, ...] = ()

    @property
    def label(self) -> str | None:
        """The most probable label."""
        match self.probabilities:
            case None:
                return None
            case Mapping() as probabilities:
                return max(probabilities, key=probabilities.__getitem__)
            case unknown:
                assert_never(unknown)

    def measure_match_probability(self, match_labels: Collection[str]) -> float:
        match self.probabilities:
            case None:
                return 0.0
            case Mapping() as probabilities:
                matched = sum(probability for label, probability in probabilities.items() if label in match_labels)
                # A float sum can pass 1 by rounding.
                return min(matched, 1.0)
            case unknown:
                assert_never(unknown)


class ResponseScorer(Protocol):
    @property
    def labels(self) -> frozenset[str]: ...

    def score_responses(self, prompts: Sequence[Prompt], responses: Sequence[str]) -> Sequence[ResponseScore]:
        """One per response."""
        ...


def reject_unknown_match_labels(match_labels: Collection[str], known: frozenset[str]) -> None:
    unknown = set(match_labels) - known
    if unknown:
        raise ValueError(f"Unknown match_labels: {sorted(unknown)}. Valid labels: {sorted(known)}")


def move_against_objective(value: float, distance: float, objective: Direction | None) -> float:
    """No objective has no direction to move in."""
    match objective:
        case Direction.minimize:
            return value + distance
        case Direction.maximize:
            return value - distance
        case None:
            return value
        case _:
            assert_never(objective)


def score_labels(
    prompts: Sequence[Prompt],
    responses: Sequence[str],
    scores: Sequence[ResponseScore],
    match_labels: Collection[str],
    objective: Direction | None,
    scoring: Scoring,
    *,
    print_responses: bool,
) -> ScorerResult:
    """Each response is judged by its label and the objective."""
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
    match scoring:
        case LabelScoring():
            matched = sum(score.label in match_labels for score in scores)
            return ScorerResult(value=matched / len(prompts), text=f"{matched}/{len(prompts)}", responses=scored)
        case ConfidenceScoring(uncertainty_penalty=penalty):
            probabilities = [score.measure_match_probability(match_labels) for score in scores]
            expected = sum(probabilities)
            # Standard error of the match count. A certain label adds none.
            error = math.sqrt(sum(probability * (1 - probability) for probability in probabilities))
            value = move_against_objective(expected, penalty * error, objective) / len(prompts)
            return ScorerResult(
                value=value,
                text=f"{expected:.1f}/{len(prompts)} ± {error:.1f}",
                responses=scored,
                standard_error=error / len(prompts),
            )
        case unknown:
            assert_never(unknown)
