from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, assert_never
from uuid import UUID, uuid5

from pydantic import BaseModel, ConfigDict

from llm_ablater.evaluation import ScorerResult
from llm_ablater.run_config import RunConfig


def compute_content_id(prompt: str, response: str) -> UUID:
    return uuid5(UUID("f6b3c791-3c82-4dd2-ab0d-47cc30f3fb8b"), f"{len(prompt.encode())}:{prompt}{response}")


class StoredResponse(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID
    prompt: str
    response: str
    system_prompt: str
    predicted_label: str | None
    passed: bool | None
    scorer: str
    trial: int | None
    model: str


def build_stored_responses(results: Mapping[str, ScorerResult], trial: int | None, model: str) -> list[StoredResponse]:
    return [
        StoredResponse(
            id=compute_content_id(scored.prompt.user, scored.response),
            prompt=scored.prompt.user,
            response=scored.response,
            system_prompt=scored.prompt.system,
            predicted_label=scored.label,
            passed=scored.passed,
            scorer=scorer,
            trial=trial,
            model=model,
        )
        for scorer, result in results.items()
        for scored in result.responses
    ]


class ResponseStore(Protocol):
    def append(self, trial: int | None, results: Mapping[str, ScorerResult]) -> None: ...


class JsonlResponseStore:
    def __init__(self, path: Path, model: str) -> None:
        self.path = path
        self.model = model

    def append(self, trial: int | None, results: Mapping[str, ScorerResult]) -> None:
        rows = build_stored_responses(results, trial, self.model)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as file:
            file.write("".join(row.model_dump_json() + "\n" for row in rows).encode())


class NoResponseStore:
    def append(self, trial: int | None, results: Mapping[str, ScorerResult]) -> None:
        pass


def build_response_store(config: RunConfig) -> ResponseStore:
    match config.study.responses_dir:
        case Path() as directory:
            return JsonlResponseStore(directory / config.model_file_name, config.model.id)
        case None:
            return NoResponseStore()
        case unknown:
            assert_never(unknown)
