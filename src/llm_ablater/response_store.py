from collections.abc import Mapping
from pathlib import Path
from typing import Protocol, assert_never
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import BaseModel, ConfigDict

from llm_ablater.evaluation import Detail, ScorerResult
from llm_ablater.run_config import RunConfig

CONTENT_ID_NAMESPACE = uuid5(NAMESPACE_URL, "https://github.com/estasney/llm-ablater")


def compute_content_id(prompt: str, response: str) -> UUID:
    return uuid5(CONTENT_ID_NAMESPACE, f"{len(prompt.encode())}:{prompt}{response}")


class StoredResponse(BaseModel):
    # Infinite perplexity is stored as a string, since JSON has no infinity.
    model_config = ConfigDict(frozen=True, extra="forbid", ser_json_inf_nan="strings")

    id: UUID
    prompt: str
    response: str
    system_prompt: str
    predicted_label: str | None
    passed: bool | None
    details: tuple[Detail, ...] = ()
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
            details=scored.details,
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
            return JsonlResponseStore(
                directory / (config.study.responses_file or config.model_file_name), config.model.id
            )
        case None:
            return NoResponseStore()
        case unknown:
            assert_never(unknown)
