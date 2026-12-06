"""Prompt sets: where prompts come from and how they are read."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, cast

import datasets
from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, TypeAdapter


@dataclass(frozen=True)
class Prompt:
    system: str
    user: str


class HubPromptSet(BaseModel):
    """Prompts from a Hugging Face dataset. The source has the form `hf:<owner>/<name>`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Annotated[str, Field(pattern=r"^hf:\S+$")]
    split: str = Field(description="Dataset split, with optional slice, such as `train[:400]`.")
    column: str = "text"
    subset: str | None = Field(default=None, description="Dataset configuration name.")
    commit: str | None = Field(default=None, description="Dataset commit to read.")

    def read_texts(self) -> list[str]:
        dataset = datasets.load_dataset(
            self.source.removeprefix("hf:"),
            name=self.subset,
            revision=self.commit,
            split=self.split,
        )
        # datasets leaves columns untyped. The adapter checks that each value is a string.
        return TypeAdapter(list[str]).validate_python(list(cast(Iterable[object], dataset[self.column])))


class TextPromptSet(BaseModel):
    """Prompts from a local `.txt` file, one prompt per line. Blank lines are skipped."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Annotated[Path, Field(json_schema_extra={"pattern": r"\.txt$"})]

    def read_texts(self) -> list[str]:
        lines = (line.strip() for line in self.source.read_text(encoding="utf-8").splitlines())
        return [line for line in lines if line]


class JsonlPromptSet(BaseModel):
    """Prompts from a local `.jsonl` file, one object per line. Blank lines are skipped."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Annotated[Path, Field(json_schema_extra={"pattern": r"\.jsonl$"})]
    column: str = Field(default="text", description="Key that holds the prompt in each object.")

    def read_texts(self) -> list[str]:
        dataset = datasets.load_dataset("json", data_files=str(self.source), split="train")
        # datasets leaves columns untyped. The adapter checks that each value is a string.
        return TypeAdapter(list[str]).validate_python(list(cast(Iterable[object], dataset[self.column])))


def classify_prompt_set(value: object) -> Literal["hub", "text", "jsonl"] | None:
    """Pick the prompt set by its source: `hf:` is a hub dataset, otherwise the file suffix names the format."""
    match value:
        case HubPromptSet():
            return "hub"
        case TextPromptSet():
            return "text"
        case JsonlPromptSet():
            return "jsonl"
        case {"source": str() as source} if source.startswith("hf:"):
            return "hub"
        case {"source": str() | Path() as source}:
            return classify_suffix(Path(source).suffix)
        case _:
            return None


def classify_suffix(suffix: str) -> Literal["text", "jsonl"] | None:
    match suffix:
        case ".txt":
            return "text"
        case ".jsonl":
            return "jsonl"
        case _:
            return None


type PromptSet = Annotated[
    Annotated[HubPromptSet, Tag("hub")]
    | Annotated[TextPromptSet, Tag("text")]
    | Annotated[JsonlPromptSet, Tag("jsonl")],
    Discriminator(
        classify_prompt_set,
        custom_error_type="prompt_source",
        custom_error_message="source must start with `hf:`, or be a path that ends in .txt or .jsonl",
    ),
]


def load_prompts(prompt_set: PromptSet, system_prompt: str) -> list[Prompt]:
    return [Prompt(system=system_prompt, user=text) for text in prompt_set.read_texts()]
