from pathlib import Path

import datasets
import pytest
from pydantic import TypeAdapter, ValidationError

from llm_ablater.prompts import HubPromptSet, LocalPromptSet, Prompt, PromptSet, load_prompts


def test_source_prefix_picks_hub_or_local() -> None:
    """
    Arrange: one source with the `hf:` prefix and one plain path.
    Act: parse both as prompt sets.
    Assert: the prefixed source is a hub set and the plain path is a local set.
    """
    adapter = TypeAdapter[PromptSet](PromptSet)

    hub = adapter.validate_python({"source": "hf:owner/name", "split": "train[:10]"})
    local = adapter.validate_python({"source": "prompts/bad.txt"})

    assert isinstance(hub, HubPromptSet), f"Expected a hub set, got {hub!r}."
    assert isinstance(local, LocalPromptSet), f"Expected a local set, got {local!r}."
    assert local.source == Path("prompts/bad.txt"), f"Expected the path to stay as given, got {local.source}."


def test_hub_set_needs_a_split() -> None:
    """
    Arrange: a hub source without a split.
    Act: parse it.
    Assert: validation fails on the missing split.
    """
    with pytest.raises(ValidationError, match="split"):
        TypeAdapter[PromptSet](PromptSet).validate_python({"source": "hf:owner/name"})


def test_local_files_read_text_and_jsonl(prompt_files: tuple[Path, Path]) -> None:
    """
    Arrange: a text file with a blank line and a JSONL file.
    Act: load both with a system prompt.
    Assert: blank lines are skipped, JSONL rows give their text column, and each prompt has the system prompt.
    """
    good, bad = prompt_files

    good_prompts = load_prompts(LocalPromptSet(source=good), "be brief")
    bad_prompts = load_prompts(LocalPromptSet(source=bad), "be brief")

    assert good_prompts[:2] == [Prompt("be brief", "w1 w2 w3"), Prompt("be brief", "w4 w5")]
    assert len(good_prompts) == 3, f"Expected the blank line to be skipped, got {good_prompts}."
    assert bad_prompts[0] == Prompt("be brief", "w10 w30 w40"), f"Expected the text column, got {bad_prompts[0]}."


def test_jsonl_row_without_the_column_fails(tmp_path: Path) -> None:
    """
    Arrange: a JSONL file whose row has no `text` key.
    Act: read it.
    Assert: the read fails and names the column.
    """
    path = tmp_path / "rows.jsonl"
    path.write_text('{"prompt": "w1"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="'text'"):
        LocalPromptSet(source=path).read()


def test_unknown_suffix_fails(tmp_path: Path) -> None:
    """
    Arrange: a CSV file.
    Act: read it as a local prompt set.
    Assert: the read fails and names the suffix.
    """
    path = tmp_path / "rows.csv"
    path.write_text("w1\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"\.csv"):
        LocalPromptSet(source=path).read()


def test_hub_prompt_set_reads_the_column_of_the_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Arrange: a fake dataset loader that records its arguments.
    Act: read a hub prompt set.
    Assert: the loader gets the name without `hf:`, and the prompts come from the column.
    """
    calls: list[tuple[str, str | None, str | None, str]] = []

    def load_dataset(path: str, *, name: str | None, revision: str | None, split: str) -> datasets.Dataset:
        calls.append((path, name, revision, split))
        return datasets.Dataset.from_dict({"prompt": ["a", "b"], "other": ["x", "y"]})

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    prompt_set = HubPromptSet(source="hf:owner/data", split="train[:2]", column="prompt", commit="abc")

    texts = prompt_set.read()

    assert texts == ["a", "b"], f"Got {texts}."
    assert calls == [("owner/data", None, "abc", "train[:2]")], f"Got {calls}."
