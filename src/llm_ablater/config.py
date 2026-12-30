from enum import Enum
from pathlib import Path
from typing import Annotated, Literal, Self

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
    model_validator,
)
from pydantic.json_schema import GenerateJsonSchema, JsonSchemaValue
from pydantic_core.core_schema import ComputedField, CoreSchema, DataclassField, ModelField, TypedDictField


class ResumeCheck:
    pass


def hide_from_resume_check(value: object, handler: SerializerFunctionWrapHandler, info: SerializationInfo) -> object:
    match info.context:
        case ResumeCheck():
            return None
        case _:
            return handler(value)


type Adjustable[T] = Annotated[T, WrapSerializer(hide_from_resume_check)]


type CoreSchemaOrField = CoreSchema | ModelField | DataclassField | TypedDictField | ComputedField


def drop_adjustable_ref(schema: CoreSchemaOrField) -> CoreSchemaOrField:
    match schema:
        case {"ref": str(), "serialization": {"function": function}} if function is hide_from_resume_check:
            inlined = schema.copy()
            del inlined["ref"]
            return inlined
        case _:
            return schema


class InlineAdjustable(GenerateJsonSchema):
    def generate_inner(self, schema: CoreSchemaOrField) -> JsonSchemaValue:
        return super().generate_inner(drop_adjustable_ref(schema))

    def field_title_should_be_set(self, schema: CoreSchemaOrField) -> bool:
        return super().field_title_should_be_set(drop_adjustable_ref(schema))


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

    n_trials: Adjustable[PositiveInt] = 100
    n_startup_trials: NonNegativeInt = Field(default=30, description="Random trials before TPE.")
    seed: int = 0
    checkpoint_dir: Path = Path("checkpoints")
    study_name: str | None = Field(
        default=None, min_length=1, description="Study name in the database. None uses model and config hash."
    )
    responses_dir: Adjustable[Path | None] = Field(
        default=None,
        description="Folder for scored responses, JSONL file per model.",
    )
    responses_file: Adjustable[str | None] = Field(
        default=None,
        description="File name in responses_dir. None uses model name.",
        examples=["refusals.jsonl"],
    )

    @model_validator(mode="after")
    def require_separate_responses_dir(self) -> Self:
        if self.responses_dir is not None and self.responses_dir.resolve() == self.checkpoint_dir.resolve():
            raise ValueError("responses_dir must differ from checkpoint_dir")
        return self

    @model_validator(mode="after")
    def require_plain_responses_file(self) -> Self:
        if self.responses_file is not None and Path(self.responses_file).name != self.responses_file:
            raise ValueError("responses_file must be a file name, not a path")
        return self
