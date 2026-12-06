"""The root configuration of a run."""

from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_ablater.config import GenerationConfig, ModelConfig, StudyConfig
from llm_ablater.methods.abliteration import AbliterationConfig
from llm_ablater.quantization import NoQuantization, QuantizationConfig
from llm_ablater.scorers.kl_divergence import KLDivergenceConfig

type MethodConfig = AbliterationConfig
type ScorerConfig = KLDivergenceConfig


class RunConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: ModelConfig
    generation: GenerationConfig = GenerationConfig()
    study: StudyConfig = StudyConfig()
    quantization: QuantizationConfig = Field(default=NoQuantization(), discriminator="kind")
    method: MethodConfig
    scorers: list[ScorerConfig] = Field(min_length=1)

    @property
    def checkpoint_path(self) -> Path:
        """The study journal of this model. Characters other than letters, digits, `_` and `-` become `--`."""
        name = "".join(character if character.isalnum() or character in "_-" else "--" for character in self.model.id)
        return self.study.checkpoint_dir / f"{name}.jsonl"

    @model_validator(mode="after")
    def require_objective(self) -> Self:
        if all(scorer.objective is None for scorer in self.scorers):
            raise ValueError("at least one scorer needs an objective")
        return self
