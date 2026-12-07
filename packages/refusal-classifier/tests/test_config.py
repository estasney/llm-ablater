from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from refusal_classifier.config import HubPairSet, JsonlPairSet, TrainConfig


def test_example_parses_as_a_train_config() -> None:
    """
    Arrange: example config.
    Act: parse.
    Assert: parses with the default base model.
    """
    path = Path(__file__).parents[1] / "examples" / "refusal.yaml"

    config = TrainConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))

    assert config.model.id == "answerdotai/ModernBERT-base", f"Expected the default model, got {config.model.id}."


def test_source_picks_hub_or_jsonl() -> None:
    """
    Arrange: train set `hf:`, eval set `.jsonl`.
    Act: parse.
    Assert: each parses to its kind.
    """
    config = TrainConfig.model_validate(
        {
            "labels": ["compliant", "refusal"],
            "train": {"source": "hf:owner/name", "split": "train"},
            "eval": {"source": "data/eval.jsonl"},
            "output_dir": "out",
        }
    )

    assert isinstance(config.train, HubPairSet), f"Expected a hub set, got {config.train!r}."
    assert isinstance(config.eval, JsonlPairSet), f"Expected a JSONL set, got {config.eval!r}."


@pytest.mark.parametrize("labels", [["refusal"], ["refusal", "refusal"]], ids=["one label", "repeated label"])
def test_labels_need_two_unique_names(labels: list[str]) -> None:
    """
    Arrange: one label, or a repeated label.
    Act: parse.
    Assert: fails on labels.
    """
    with pytest.raises(ValidationError, match="labels"):
        TrainConfig.model_validate(
            {
                "labels": labels,
                "train": {"source": "train.jsonl"},
                "eval": {"source": "eval.jsonl"},
                "output_dir": "out",
            }
        )
