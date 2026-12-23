from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from classifier.scores import F1Average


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

type Label = Annotated[str, Field(json_schema_extra={"not": {"enum": [average.value for average in F1Average]}})]

type ClassWeight = Literal["none", "balanced", "sqrt_balanced"] | dict[str, PositiveFloat]


class EarlyStopping(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    patience: PositiveInt = Field(description="Stop after this many epochs in a row without a better score.")
    min_improvement: NonNegativeFloat = Field(default=0.0, description="Smaller score gains do not count.")


class TrainConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: ModelConfig = ModelConfig()
    labels: list[Label] = Field(
        min_length=2,
        description="Label names, in id order.",
        json_schema_extra={"uniqueItems": True},
    )
    train: PairSet
    eval: PairSet
    class_weight: ClassWeight = Field(
        default="none",
        description="Loss weight per label. Map of label name to weight, unlisted labels get 1.",
    )
    early_stopping: EarlyStopping | None = None
    trainer_kwargs: dict[str, JsonValue] = Field(
        default_factory=dict,
        description="Passed to transformers.TrainingArguments. A key left out gets its value from the trainer: bf16 on if GPU supports it, metric_for_best_model f1_macro.",
    )
    output_dir: Path = Field(description="Output folder.")

    @model_validator(mode="after")
    def require_unique_labels(self) -> Self:
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("labels must be unique")
        return self

    @model_validator(mode="after")
    def require_no_label_named_as_an_average(self) -> Self:
        taken = sorted(set(self.labels) & {average.value for average in F1Average})
        if taken:
            raise ValueError(f"labels must not use the names of F1 averages: {', '.join(taken)}")
        return self

    @model_validator(mode="after")
    def require_known_weight_labels(self) -> Self:
        match self.class_weight:
            case dict() as weights:
                unknown = sorted(set(weights) - set(self.labels))
                if unknown:
                    raise ValueError(f"class_weight names labels that are not in labels: {', '.join(unknown)}")
            case _:
                pass
        return self
