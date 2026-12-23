from pathlib import Path

import pytest
import yaml
from classifier.config import HubPairSet, JsonlPairSet, TrainConfig
from pydantic import ValidationError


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


@pytest.mark.parametrize("class_weight", [{"refusal": 6.0}])
def test_class_weight_defaults_to_none_and_takes_a_map(class_weight: dict[str, float]) -> None:
    """
    Arrange: configs with no class weight and with a map.
    Act: parse.
    Assert: default `none`. Map keeps its numbers.
    """
    base = {
        "labels": ["compliant", "refusal"],
        "train": {"source": "data/train.jsonl"},
        "eval": {"source": "data/eval.jsonl"},
        "output_dir": "out",
    }

    default = TrainConfig.model_validate(base)
    mapped = TrainConfig.model_validate(base | {"class_weight": class_weight})

    assert default.class_weight == "none", f"Got {default.class_weight!r}."
    assert mapped.class_weight == class_weight, f"Got {mapped.class_weight!r}."


@pytest.mark.parametrize(
    ("class_weight", "message"),
    [({"refusl": 6.0}, "refusl"), ({"refusal": 0.0}, "greater than 0"), ("heavy", "class_weight")],
    ids=["unknown label", "zero weight", "unknown name"],
)
def test_bad_class_weight_is_rejected(class_weight: object, message: str) -> None:
    """
    Arrange: map with an unknown label, a zero weight, and an unknown setting name.
    Act: parse.
    Assert: `ValidationError` that names the problem.
    """
    with pytest.raises(ValidationError, match=message):
        TrainConfig.model_validate(
            {
                "labels": ["compliant", "refusal"],
                "train": {"source": "data/train.jsonl"},
                "eval": {"source": "data/eval.jsonl"},
                "output_dir": "out",
                "class_weight": class_weight,
            }
        )


@pytest.mark.parametrize(
    ("early_stopping", "message"),
    [({"patience": 0}, "patience"), ({}, "patience"), ({"patience": 1, "min_improvement": -0.1}, "min_improvement")],
    ids=["zero patience", "no patience", "negative improvement"],
)
def test_bad_early_stopping_is_rejected(early_stopping: dict[str, float], message: str) -> None:
    """
    Arrange: early stopping with a missing or out of range number.
    Act: parse.
    Assert: `ValidationError` that names the field.
    """
    with pytest.raises(ValidationError, match=message):
        TrainConfig.model_validate(
            {
                "labels": ["compliant", "refusal"],
                "train": {"source": "data/train.jsonl"},
                "eval": {"source": "data/eval.jsonl"},
                "output_dir": "out",
                "early_stopping": early_stopping,
            }
        )


@pytest.mark.parametrize("label", ["macro", "micro", "weighted"])
def test_label_named_as_an_average_is_rejected(label: str) -> None:
    """
    Arrange: a label with the name of an F1 average.
    Act: parse.
    Assert: `ValidationError` that names the label. Its `f1_<label>` score would replace the average.
    """
    with pytest.raises(ValidationError, match=label):
        TrainConfig.model_validate(
            {
                "labels": ["compliant", label],
                "train": {"source": "data/train.jsonl"},
                "eval": {"source": "data/eval.jsonl"},
                "output_dir": "out",
            }
        )
