"""Trial outputs. Each is made once and shared by all scorers."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from torch import Tensor

from llm_ablater.config import Direction
from llm_ablater.prompts import Prompt


class OutputSource(Protocol):
    def generate_responses(self, prompts: Sequence[Prompt]) -> list[str]: ...

    def compute_logits(self, prompts: Sequence[Prompt]) -> Tensor: ...


class Evaluation:
    def __init__(self, model: OutputSource) -> None:
        self.model = model
        self.cached_responses: dict[tuple[Prompt, ...], list[str]] = {}
        self.cached_logits: dict[tuple[Prompt, ...], Tensor] = {}

    def generate_responses(self, prompts: tuple[Prompt, ...]) -> list[str]:
        if prompts not in self.cached_responses:
            self.cached_responses[prompts] = self.model.generate_responses(prompts)
        return self.cached_responses[prompts]

    def compute_logits(self, prompts: tuple[Prompt, ...]) -> Tensor:
        if prompts not in self.cached_logits:
            self.cached_logits[prompts] = self.model.compute_logits(prompts)
        return self.cached_logits[prompts]


@dataclass(frozen=True)
class Score:
    value: float
    text: str
    standard_error: float | None = None
    """In the unit of the value. None for a score with no known spread."""


@dataclass(frozen=True)
class Detail:
    name: str
    value: float | str


@dataclass(frozen=True)
class ScoredResponse:
    prompt: Prompt
    response: str
    label: str | None
    passed: bool | None
    details: tuple[Detail, ...] = ()


@dataclass(frozen=True)
class ScorerResult:
    value: float
    text: str
    responses: tuple[ScoredResponse, ...] = ()
    standard_error: float | None = None


class Scorer(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def objective(self) -> Direction | None:
        """None means report only."""
        ...

    def compute_score(self, evaluation: Evaluation) -> ScorerResult: ...
