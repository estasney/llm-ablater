import hashlib
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from llm_ablater.config import GenerationConfig, ModelConfig, ResumeCheck, StudyConfig
from llm_ablater.methods.abliteration import AbliterationConfig
from llm_ablater.methods.ara import AraConfig
from llm_ablater.probe import ProbeConfig
from llm_ablater.quantization import NoQuantization, QuantizationConfig
from llm_ablater.scorers.benchmark_score import BenchmarkScoreConfig
from llm_ablater.scorers.bert_classifier import BertClassifierConfig
from llm_ablater.scorers.keyword_rate import KeywordRateConfig
from llm_ablater.scorers.kl_divergence import KLDivergenceConfig
from llm_ablater.scorers.label_pipeline import LabelPipelineConfig
from llm_ablater.scorers.perplexity import PerplexityConfig
from llm_ablater.scorers.response_length import ResponseLengthConfig

type MethodConfig = Annotated[AbliterationConfig | AraConfig, Field(discriminator="kind")]
type ScorerConfig = Annotated[
    KLDivergenceConfig
    | KeywordRateConfig
    | BertClassifierConfig
    | PerplexityConfig
    | LabelPipelineConfig
    | ResponseLengthConfig
    | BenchmarkScoreConfig,
    Field(discriminator="kind"),
]


class RunConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: ModelConfig
    generation: GenerationConfig = GenerationConfig()
    probe: ProbeConfig = ProbeConfig()
    study: StudyConfig = StudyConfig()
    quantization: QuantizationConfig = Field(default=NoQuantization(), discriminator="kind")
    method: MethodConfig
    scorers: list[ScorerConfig] = Field(min_length=1)

    @property
    def model_name(self) -> str:
        """Characters other than letters, digits, `_` and `-` become `--`."""
        return "".join(character if character.isalnum() or character in "_-" else "--" for character in self.model.id)

    @property
    def model_file_name(self) -> str:
        return f"{self.model_name}.jsonl"

    @property
    def storage_path(self) -> Path:
        """One SQLite database holds every study."""
        return self.study.checkpoint_dir / "studies.db"

    @property
    def study_name(self) -> str:
        """The configured name, or the model name and six hex characters of the resume-check config hash."""
        if self.study.study_name is not None:
            return self.study.study_name
        digest = hashlib.sha256(self.model_dump_json(context=ResumeCheck()).encode()).hexdigest()
        return f"{self.model_name}-{digest[:6]}"

    @model_validator(mode="after")
    def require_unique_instances(self) -> Self:
        keys = [(scorer.kind.value, scorer.instance_name) for scorer in self.scorers]
        duplicates = sorted({key for key in keys if keys.count(key) > 1}, key=str)
        if duplicates:
            raise ValueError(f"duplicate scorer instances {duplicates}. Give each one a unique instance_name.")
        return self

    @model_validator(mode="after")
    def require_objective(self) -> Self:
        if all(scorer.objective is None for scorer in self.scorers):
            raise ValueError("at least one scorer needs an objective")
        return self
