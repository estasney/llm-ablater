from pathlib import Path
from typing import Annotated

from rich.console import Console

from llm_ablater import api
from llm_ablater.api import Ablation
from llm_ablater.cli.menu import Backend, Prompter, StudyView
from llm_ablater.cli.prompts import QuestionaryPrompter
from llm_ablater.dependencies import Depends
from llm_ablater.evaluation import Score
from llm_ablater.export import ExportKind
from llm_ablater.methods.abliteration import AbliterationParameters
from llm_ablater.methods.ara import AraParameters
from llm_ablater.run_config import RunConfig
from llm_ablater.study import CheckpointStatus, ExistingStudy, read_checkpoint_status

type Session = Ablation[AbliterationParameters] | Ablation[AraParameters]


class ApiBackend:
    def read_checkpoint_status(self, config: RunConfig) -> CheckpointStatus | None:
        return read_checkpoint_status(config)

    def prepare(self, config: RunConfig, existing: ExistingStudy) -> Session:
        return api.prepare_ablation(config, existing)

    def search(self, session: Session, config: RunConfig, existing: ExistingStudy) -> StudyView:
        return session.search(config, existing)

    def apply_trial(self, session: Session, number: int) -> None:
        session.apply_trial(number)

    def export(self, session: Session, number: int, kind: ExportKind, directory: Path, max_shard_size: str) -> None:
        session.export_trial(number, kind, directory, max_shard_size)

    def chat(self, session: Session, messages: list[dict[str, str]]) -> str:
        return session.stream_chat_response(messages)

    def evaluate(self, config: RunConfig, model_id: str) -> dict[str, Score]:
        return api.evaluate_model(config, model_id)


def get_console() -> Console:
    return Console()


type ConsoleDep = Annotated[Console, Depends(get_console)]


def get_backend() -> Backend[Session]:
    return ApiBackend()


type BackendDep = Annotated[Backend[Session], Depends(get_backend)]


def get_prompter(console: ConsoleDep) -> Prompter:
    return QuestionaryPrompter(console)


type PrompterDep = Annotated[Prompter, Depends(get_prompter)]
