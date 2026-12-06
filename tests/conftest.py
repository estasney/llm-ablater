from pathlib import Path

import pytest


@pytest.fixture
def prompt_files(tmp_path: Path) -> tuple[Path, Path]:
    """Good prompts in a `.txt` with a blank line. Bad prompts in a `.jsonl`."""
    good = tmp_path / "good.txt"
    bad = tmp_path / "bad.jsonl"
    good.write_text("w1 w2 w3\nw4 w5\n\nw6 w7 w8 w9\n", encoding="utf-8")
    bad.write_text("".join(f'{{"text": "w{index} w{index + 20} w40"}}\n' for index in range(10, 14)), encoding="utf-8")
    return good, bad
