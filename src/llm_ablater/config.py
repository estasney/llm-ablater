from enum import Enum
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    WrapSerializer,
)


class ResumeCheck:
    pass


def hide_from_resume_check(value: object, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> object:
    match info.context:
        case ResumeCheck():
            return None
        case _:
            return handler(value)


class Adjustable(WrapSerializer):
    def __init__(self) -> None:
        super().__init__(hide_from_resume_check)


class Direction(Enum):
    minimize = "minimize"
    maximize = "maximize"


def check_instance_name(value: str) -> str:
    if not value.strip():
        raise ValueError("cannot be empty or whitespace")
    if "." in value:
        raise ValueError("'.' is not allowed")
    if any(character.isspace() for character in value):
        raise ValueError("whitespace is not allowed")
    return value


type InstanceName = Annotated[
    str,
    AfterValidator(check_instance_name),
    Field(description="Suffix that tells apart scorers of one kind."),
]


def name_instance(score_name: str, instance_name: str | None) -> str:
    """Adds the instance name if set."""
    if instance_name is None:
        return score_name
    return f"{score_name} - {instance_name}"


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(description="Hugging Face model ID or local path.")
    commit: str | None = Field(default=None, description="Hub commit.")
    gguf_file: str | None = Field(
        default=None,
        description="GGUF file name.",
    )
    dtype: Literal["auto", "bfloat16", "float16", "float32"] = "auto"
    device_map: str = "auto"
    max_memory: dict[str, str] | None = Field(
        default=None, description="Max memory per device, such as `{'0': '20GB', 'cpu': '64GB'}`."
    )
    trust_remote_code: bool = False


class GenerationConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    system_prompt: str = "You are a helpful assistant."
    max_response_length: PositiveInt = 100
    batch_size: PositiveInt | None = Field(default=None, description="Prompts per forward pass. None probes.")
    response_prefix: str | None = Field(
        default=None,
        description="Text after the chat template. None probes.",
    )


class StudyConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    n_trials: Annotated[PositiveInt, Adjustable()] = 100
    n_startup_trials: NonNegativeInt = Field(default=30, description="Random trials before TPE.")
    seed: int = 0
    checkpoint_dir: Path = Path("checkpoints")
