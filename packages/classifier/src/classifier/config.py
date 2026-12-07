from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveFloat, PositiveInt, model_validator


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(
        default="answerdotai/ModernBERT-base",
        description="Hugging Face model ID or local path.",
    )
    commit: str | None = Field(default=None, description="Hub commit.")
    max_length: PositiveInt = Field(default=8192, description="Max tokens per pair.")


class HubPairSet(BaseModel):
    """Hugging Face dataset of form `hf:<owner>/<name>`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Annotated[str, Field(pattern=r"^hf:\S+$")]
    split: str = Field(description="Split, such as `train[:90%]`.")
    subset: str | None = Field(default=None, description="Dataset configuration name.")
    commit: str | None = Field(default=None, description="Dataset commit.")
    prompt_column: str = "prompt"
    response_column: str = "response"
    label_column: str = "label"


class JsonlPairSet(BaseModel):
    """Local `.jsonl` file, one object per line."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Annotated[Path, Field(json_schema_extra={"pattern": r"\.jsonl$"})]
    prompt_column: str = "prompt"
    response_column: str = "response"
    label_column: str = "label"


type PairSet = HubPairSet | JsonlPairSet


class TrainingConfig(BaseModel):
    """Passed to `transformers.TrainingArguments`, with its defaults."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    learning_rate: PositiveFloat = 5e-5
    num_train_epochs: PositiveFloat = 3.0
    per_device_train_batch_size: PositiveInt = 8
    per_device_eval_batch_size: PositiveInt = 8
    gradient_accumulation_steps: PositiveInt = 1
    weight_decay: NonNegativeFloat = 0.0
    warmup_steps: NonNegativeFloat = Field(default=0, description="Warmup steps, or a fraction below 1.")
    lr_scheduler_type: str = "linear"
    bf16: bool = False
    seed: int = 42
    metric_for_best_model: Literal["accuracy", "f1"] = Field(default="f1", description="Best checkpoint metric.")


class TrainConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: ModelConfig = ModelConfig()
    labels: list[str] = Field(
        min_length=2,
        description="Label names, in id order.",
    )
    train: PairSet
    eval: PairSet
    training: TrainingConfig = TrainingConfig()
    output_dir: Path = Field(description="Output folder.")

    @model_validator(mode="after")
    def require_unique_labels(self) -> Self:
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("labels must be unique")
        return self
