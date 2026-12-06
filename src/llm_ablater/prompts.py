"""Prompt sets: where prompts come from and how they are read."""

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

    def read(self) -> list[str]:
        dataset = datasets.load_dataset(
            self.source.removeprefix("hf:"),
            name=self.subset,
            revision=self.commit,
            split=self.split,
        )
        # datasets leaves to_list untyped. The adapter checks each row.
        rows = TypeAdapter(list[dict[str, object]]).validate_python(cast(object, dataset.to_list()))
        return [column_text(row, self.column) for row in rows]


class TextPromptSet(BaseModel):
    """Prompts from a local `.txt` file, one prompt per line. Blank lines are skipped."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Annotated[Path, Field(json_schema_extra={"pattern": r"\.txt$"})]

    def read(self) -> list[str]:
        return file_lines(self.source)


class JsonlPromptSet(BaseModel):
    """Prompts from a local `.jsonl` file, one object per line. Blank lines are skipped."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Annotated[Path, Field(json_schema_extra={"pattern": r"\.jsonl$"})]
    column: str = Field(default="text", description="Key that holds the prompt in each object.")

    def read(self) -> list[str]:
        adapter = TypeAdapter(dict[str, object])
        return [column_text(adapter.validate_json(line), self.column) for line in file_lines(self.source)]


def file_lines(source: Path) -> list[str]:
    lines = (line.strip() for line in source.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line]


def column_text(row: dict[str, object], column: str) -> str:
    match row.get(column):
        case str() as text:
            return text
        case _:
            raise ValueError(f"row has no string {column!r}: {row}")


def prompt_set_kind(value: object) -> Literal["hub", "text", "jsonl"] | None:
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
            return suffix_kind(Path(source).suffix)
        case _:
            return None


def suffix_kind(suffix: str) -> Literal["text", "jsonl"] | None:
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
        prompt_set_kind,
        custom_error_type="prompt_source",
        custom_error_message="source must start with `hf:`, or be a path that ends in .txt or .jsonl",
    ),
]


def load_prompts(prompt_set: PromptSet, system_prompt: str) -> list[Prompt]:
    return [Prompt(system=system_prompt, user=text) for text in prompt_set.read()]
