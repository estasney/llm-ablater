"""Ported from Heretic (https://github.com/p-e-w/heretic), Copyright (C) 2025-2026 Philipp Emanuel Weidmann + contributors."""

import logging
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt

from llm_ablater.config import Adjustable, Direction, InstanceName, name_instance
from llm_ablater.evaluation import Evaluation, ScoredResponse, ScorerResult
from llm_ablater.prompts import Prompt, PromptSet, load_prompts
from llm_ablater.scorers.kinds import ScorerKind
from llm_ablater.scorers.responses import log_responses


class ResponseLengthConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[ScorerKind.response_length] = ScorerKind.response_length
    instance_name: InstanceName | None = None
    prompts: PromptSet = Field(description="Prompts to score.")
    strip_responses: bool = Field(default=True, description="Strip whitespace before measuring.")
    short_response_threshold: NonNegativeInt = Field(
        # "No" is the shortest common valid response.
        default=2,
        description="Short response threshold, in characters.",
    )
    short_response_score_length: float = Field(
        default=500,
        description="Length scored for short responses.",
    )
    print_responses: Adjustable[bool] = Field(default=False, description="Log pairs.")
    objective: Direction | None = Direction.minimize


def measure_response(response: str, settings: ResponseLengthConfig) -> float:
    length = len(response.strip() if settings.strip_responses else response)
    if length < settings.short_response_threshold:
        return settings.short_response_score_length
    return length


class ResponseLength:
    def __init__(self, settings: ResponseLengthConfig, prompts: tuple[Prompt, ...]) -> None:
        self.settings = settings
        self.prompts = prompts

    @property
    def name(self) -> str:
        return name_instance("Mean response length", self.settings.instance_name)

    @property
    def objective(self) -> Direction | None:
        return self.settings.objective

    def compute_score(self, evaluation: Evaluation) -> ScorerResult:
        responses = evaluation.generate_responses(self.prompts)
        lengths = [measure_response(response, self.settings) for response in responses]
        scored = tuple(
            ScoredResponse(prompt, response, None, None)
            for prompt, response in zip(self.prompts, responses, strict=True)
        )
        if self.settings.print_responses:
            log_responses(logging.getLogger(__name__), scored)
        mean = sum(lengths) / len(self.prompts)
        return ScorerResult(value=mean, text=f"{mean:.1f}", responses=scored)


def prepare_response_length(settings: ResponseLengthConfig, system_prompt: str) -> ResponseLength:
    return ResponseLength(settings, tuple(load_prompts(settings.prompts, system_prompt)))
