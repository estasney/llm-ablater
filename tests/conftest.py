from dataclasses import dataclass, field
from pathlib import Path

import pytest
import typer
from typer.testing import CliRunner


@dataclass
class Journal:
    events: list[str] = field(default_factory=list)
    opened: int = 0

    def open_resource(self, name: str) -> int:
        self.opened += 1
        self.events.append(f"open {name} {self.opened}")
        return self.opened


def run_cli(app: typer.Typer, arguments: list[str]) -> str:
    return CliRunner().invoke(app, arguments, catch_exceptions=False).output


def follow_context_chain(error: BaseException) -> list[BaseException]:
    chain = [error]
    while (context := chain[-1].__context__) is not None and context not in chain:
        chain.append(context)
    return chain


@pytest.fixture
def journal() -> Journal:
    return Journal()


@pytest.fixture
def prompt_files(tmp_path: Path) -> tuple[Path, Path]:
    """Good prompts in a `.txt` with a blank line. Bad prompts in a `.jsonl`."""
    good = tmp_path / "good.txt"
    bad = tmp_path / "bad.jsonl"
    good.write_text("w1 w2 w3\nw4 w5\n\nw6 w7 w8 w9\n", encoding="utf-8")
    bad.write_text("".join(f'{{"text": "w{index} w{index + 20} w40"}}\n' for index in range(10, 14)), encoding="utf-8")
    return good, bad
