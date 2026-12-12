from pathlib import Path

import datasets
import pytest
from pydantic import TypeAdapter, ValidationError

from llm_ablater.prompts import HubPromptSet, JsonlPromptSet, Prompt, PromptSet, TextPromptSet, load_prompts


def test_source_picks_hub_text_or_jsonl() -> None:
    """
    Arrange: `hf:`, `.txt`, `.jsonl` sources.
    Act: parse.
    Assert: each parses to its kind. Paths unchanged.
    """
    adapter = TypeAdapter[PromptSet](PromptSet)

    hub = adapter.validate_python({"source": "hf:owner/name", "split": "train[:10]"})
    text = adapter.validate_python({"source": "prompts/bad.txt"})
    jsonl = adapter.validate_python({"source": Path("prompts/bad.jsonl"), "column": "prompt"})

    assert isinstance(hub, HubPromptSet), f"Expected a hub set, got {hub!r}."
    assert isinstance(text, TextPromptSet), f"Expected a text set, got {text!r}."
    assert isinstance(jsonl, JsonlPromptSet), f"Expected a JSONL set, got {jsonl!r}."
    assert text.source == Path("prompts/bad.txt"), f"Expected the path to stay as given, got {text.source}."
    assert adapter.validate_python(text) is text, "Expected a parsed set to pass through."


def test_hub_set_needs_a_split() -> None:
    """
    Arrange: hub source, no split.
    Act: parse.
    Assert: fails on the split.
    """
    with pytest.raises(ValidationError, match="split"):
        TypeAdapter[PromptSet](PromptSet).validate_python({"source": "hf:owner/name"})


def test_local_files_read_text_and_jsonl(prompt_files: tuple[Path, Path]) -> None:
    """
    Arrange: `.txt` with blank line, `.jsonl` with its own system prompt.
    Act: load with system prompt.
    Assert: blanks skipped. JSONL gives the text column. The set's own system prompt wins over the global one.
    """
    good, bad = prompt_files

    good_prompts = load_prompts(TextPromptSet(source=good), "be brief")
    bad_prompts = load_prompts(JsonlPromptSet(source=bad, system_prompt="be long"), "be brief")

    assert good_prompts[:2] == [Prompt("be brief", "w1 w2 w3"), Prompt("be brief", "w4 w5")]
    assert len(good_prompts) == 3, f"Expected the blank line to be skipped, got {good_prompts}."
    assert bad_prompts[0] == Prompt("be long", "w10 w30 w40"), f"Expected the text column, got {bad_prompts[0]}."


def test_jsonl_row_without_the_column_fails(tmp_path: Path) -> None:
    """
    Arrange: JSONL row, no `text` key.
    Act: read.
    Assert: fails, names the column.
    """
    path = tmp_path / "rows.jsonl"
    path.write_text('{"prompt": "w1"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="'text'"):
        JsonlPromptSet(source=path).read_texts()


@pytest.mark.parametrize("source", ["rows.csv", "rows", "owner/name"])
def test_source_without_a_known_suffix_fails_to_parse(source: str) -> None:
    """
    Arrange: source that is not `hf:`, `.txt` or `.jsonl`.
    Act: parse.
    Assert: fails before any read. Error names the accepted forms.
    """
    with pytest.raises(ValidationError, match=r"\.txt or \.jsonl"):
        TypeAdapter[PromptSet](PromptSet).validate_python({"source": source})


def test_schema_states_the_source_patterns() -> None:
    """
    Arrange: prompt set type.
    Act: JSON schema.
    Assert: each source has a pattern, so a YAML linter flags bad sources.
    """
    schema = str(TypeAdapter[PromptSet](PromptSet).json_schema())

    for pattern in (r"^hf:\\S+$", r"\\.txt$", r"\\.jsonl$"):
        assert pattern in schema, f"Expected {pattern} in the schema."


def test_hub_prompt_set_reads_the_column_of_the_split(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Arrange: fake loader that records arguments.
    Act: read hub set.
    Assert: name without `hf:`. Prompts come from the column.
    """
    calls: list[tuple[str, str | None, str | None, str]] = []

    def load_dataset(path: str, *, name: str | None, revision: str | None, split: str) -> datasets.Dataset:
        calls.append((path, name, revision, split))
        return datasets.Dataset.from_dict({"prompt": ["a", "b"], "other": ["x", "y"]})

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    prompt_set = HubPromptSet(source="hf:owner/data", split="train[:2]", column="prompt", commit="abc")

    texts = prompt_set.read_texts()

    assert texts == ["a", "b"], f"Got {texts}."
    assert calls == [("owner/data", None, "abc", "train[:2]")], f"Got {calls}."
