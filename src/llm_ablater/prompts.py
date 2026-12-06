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


class LocalPromptSet(BaseModel):
    """Prompts from a local file: `.txt` holds one prompt per line, `.jsonl` holds one object per line."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source: Path
    column: str = Field(default="text", description="Key that holds the prompt in each `.jsonl` object.")

    def read(self) -> list[str]:
        lines = [line.strip() for line in self.source.read_text(encoding="utf-8").splitlines()]
        rows = [line for line in lines if line]
        match self.source.suffix:
            case ".txt":
                return rows
            case ".jsonl":
                return [column_text(TypeAdapter(dict[str, object]).validate_json(row), self.column) for row in rows]
            case suffix:
                raise ValueError(f"{self.source} has suffix {suffix!r}; use .txt or .jsonl")


def column_text(row: dict[str, object], column: str) -> str:
    match row.get(column):
        case str() as text:
            return text
        case _:
            raise ValueError(f"row has no string {column!r}: {row}")


def prompt_set_kind(value: object) -> Literal["hub", "local"] | None:
    match value:
        case HubPromptSet():
            return "hub"
        case LocalPromptSet():
            return "local"
        case {"source": str() as source} if source.startswith("hf:"):
            return "hub"
        case {"source": str() | Path()}:
            return "local"
        case _:
            return None


type PromptSet = Annotated[
    Annotated[HubPromptSet, Tag("hub")] | Annotated[LocalPromptSet, Tag("local")],
    Discriminator(prompt_set_kind),
]


def load_prompts(prompt_set: PromptSet, system_prompt: str) -> list[Prompt]:
    return [Prompt(system=system_prompt, user=text) for text in prompt_set.read()]
