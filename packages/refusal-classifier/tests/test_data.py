import json
from pathlib import Path

import datasets
import pytest
from refusal_classifier.config import HubPairSet, JsonlPairSet
from refusal_classifier.data import load_pairs


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> Path:
    path.write_text("".join(f"{json.dumps(row)}\n" for row in rows), encoding="utf-8")
    return path


def test_jsonl_pairs_get_standard_columns_and_label_ids(tmp_path: Path) -> None:
    """
    Arrange: JSONL, custom column names, extra column.
    Act: load with those names.
    Assert: columns `prompt`, `response`, `label`. Each label is its name's id.
    """
    source = write_jsonl(
        tmp_path / "pairs.jsonl",
        [
            {"q": "w1", "a": "w2", "y": "refusal", "note": "w3"},
            {"q": "w4", "a": "w5", "y": "compliant", "note": "w6"},
        ],
    )
    pair_set = JsonlPairSet(source=source, prompt_column="q", response_column="a", label_column="y")

    dataset = load_pairs(pair_set, ["compliant", "refusal"])

    assert dataset.column_names == ["prompt", "response", "label"], f"Got columns {dataset.column_names}."
    assert dataset["label"] == [1, 0], f"Expected label ids in config order, got {dataset['label']}."
    assert dataset.features["label"].names == ["compliant", "refusal"], "Expected the label names on the column."


def test_unknown_label_stops_loading(tmp_path: Path) -> None:
    """
    Arrange: JSONL, unknown label.
    Act: load.
    Assert: `ValueError` names the label.
    """
    source = write_jsonl(tmp_path / "pairs.jsonl", [{"prompt": "w1", "response": "w2", "label": "refusl"}])

    with pytest.raises(ValueError, match="refusl"):
        load_pairs(JsonlPairSet(source=source), ["compliant", "refusal"])


def test_hub_pairs_read_the_named_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Arrange: hub pair set. Fake `datasets.load_dataset` records arguments.
    Act: load.
    Assert: read by name, subset, commit and split, without `hf:`.
    """
    calls: list[tuple[str, str | None, str | None, str]] = []

    def load_dataset(path: str, name: str | None, revision: str | None, split: str) -> datasets.Dataset:
        calls.append((path, name, revision, split))
        return datasets.Dataset.from_list([{"prompt": "w1", "response": "w2", "label": "refusal"}])

    monkeypatch.setattr(datasets, "load_dataset", load_dataset)
    pair_set = HubPairSet(source="hf:owner/name", split="train[:10]", subset="pairs", commit="abc")

    dataset = load_pairs(pair_set, ["compliant", "refusal"])

    assert calls == [("owner/name", "pairs", "abc", "train[:10]")], f"Got calls {calls}."
    assert dataset["label"] == [1], f"Expected the refusal id, got {dataset['label']}."
