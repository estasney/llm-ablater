from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, assert_never
from uuid import UUID, uuid5

from pydantic import BaseModel, ConfigDict

from llm_ablater.evaluation import ScorerResult
from llm_ablater.run_config import RunConfig


def compute_response_id(prompt: str, response: str) -> UUID:
    namespace = UUID("f6b3c791-3c82-4dd2-ab0d-47cc30f3fb8b")
    return uuid5(namespace, f"{len(prompt.encode())}:{prompt}{response}")


class ResponseRow(BaseModel):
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


def build_response_rows(results: Mapping[str, ScorerResult], trial: int | None, model: str) -> list[ResponseRow]:
    return [
        ResponseRow(
            id=compute_response_id(scored.prompt.user, scored.response),
            prompt=scored.prompt.user,
            response=scored.response,
            system_prompt=scored.prompt.system,
            predicted_label=scored.label,
            passed=scored.passed,
            scorer=name,
            trial=trial,
            model=model,
        )
        for name, result in results.items()
        for scored in result.responses
    ]


class ResponseWriter(Protocol):
    def write_responses(self, trial: int | None, results: Mapping[str, ScorerResult]) -> None: ...


class JsonlResponseWriter:
    def __init__(self, path: Path, model: str) -> None:
        self.path = path
        self.model = model

    def write_responses(self, trial: int | None, results: Mapping[str, ScorerResult]) -> None:
        text = "".join(row.model_dump_json() + "\n" for row in build_response_rows(results, trial, self.model))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as file:
            file.write(text.encode())


class DiscardedResponses:
    def write_responses(self, trial: int | None, results: Mapping[str, ScorerResult]) -> None:
        pass


def open_response_writer(config: RunConfig) -> ResponseWriter:
    match config.responses_path:
        case Path() as path:
            return JsonlResponseWriter(path, config.model.id)
        case None:
            return DiscardedResponses()
        case unknown:
            assert_never(unknown)
