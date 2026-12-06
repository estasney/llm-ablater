"""Settings shared by run stages."""

from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt


class Direction(Enum):
    minimize = "minimize"
    maximize = "maximize"


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(description="Hugging Face model ID or local path.")
    commit: str | None = Field(default=None, description="Hugging Face commit.")
    gguf_file: str | None = Field(
        default=None,
        description="GGUF file in repo or folder. Dequantized on load.",
    )
    dtype: Literal["auto", "bfloat16", "float16", "float32"] = "auto"
    device_map: str = "auto"
    max_memory: dict[str, str] | None = Field(
        default=None, description="Max memory per device. Example `{'0': '20GB', 'cpu': '64GB'}`."
    )
    trust_remote_code: bool = False


class GenerationConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    system_prompt: str = "You are a helpful assistant."
    max_response_length: PositiveInt = 100
    batch_size: PositiveInt = 8
    response_prefix: str = Field(
        default="",
        description="Text after chat template. Compare responses where they differ.",
    )


class StudyConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    n_trials: PositiveInt = 100
    n_startup_trials: NonNegativeInt = Field(default=30, description="Random trials before sampler models.")
    seed: int = 0
    checkpoint_dir: Path = Path("checkpoints")
