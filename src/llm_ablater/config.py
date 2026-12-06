"""Settings shared by the stages of a run."""

from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt


class Direction(Enum):
    minimize = "minimize"
    maximize = "maximize"


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(description="Hugging Face model ID, or path to a model on disk.")
    commit: str | None = Field(default=None, description="Hugging Face commit of the model.")
    gguf_file: str | None = Field(
        default=None,
        description="GGUF file in the model repo or folder. transformers dequantizes it on load.",
    )
    dtype: Literal["auto", "bfloat16", "float16", "float32"] = "auto"
    device_map: str = "auto"
    max_memory: dict[str, str] | None = Field(
        default=None, description="Maximum memory per device, such as `{'0': '20GB', 'cpu': '64GB'}`."
    )
    trust_remote_code: bool = False


class GenerationConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    system_prompt: str = "You are a helpful assistant."
    max_response_length: PositiveInt = 100
    batch_size: PositiveInt = 8
    response_prefix: str = Field(
        default="",
        description="Text added after the chat template, so that responses are compared where they start to differ.",
    )


class StudyConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    n_trials: PositiveInt = 100
    n_startup_trials: NonNegativeInt = Field(
        default=30, description="Random trials before the sampler starts to model."
    )
    seed: int = 0
    checkpoint_dir: Path = Path("checkpoints")
