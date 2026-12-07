import json
from pathlib import Path

import datasets
import numpy as np
import pytest
from refusal_classifier.config import JsonlPairSet, TrainConfig, TrainingConfig
from refusal_classifier.train import build_training_arguments, compute_metrics, tokenize_pairs, train_classifier
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import AutoModelForSequenceClassification, AutoTokenizer, EvalPrediction, PreTrainedTokenizerFast


def test_metrics_are_accuracy_and_macro_f1() -> None:
    """
    Arrange: four pairs, three right, two classes.
    Act: metrics.
    Assert: accuracy 3/4. F1 is the mean of class F1 scores.
    """
    logits = np.array([[2.0, 0.0], [0.0, 2.0], [0.0, 2.0], [2.0, 0.0]])
    labels = np.array([0, 1, 0, 0])

    metrics = compute_metrics(EvalPrediction(predictions=logits, label_ids=labels))

    expected_f1 = (0.8 + 2 / 3) / 2
    assert metrics["accuracy"] == 0.75, f"Got accuracy {metrics['accuracy']}."
    assert abs(metrics["f1"] - expected_f1) < 1e-9, f"Expected F1 {expected_f1}, got {metrics['f1']}."


def test_training_arguments_keep_the_best_checkpoint(tmp_path: Path) -> None:
    """
    Arrange: learning rate, accuracy metric.
    Act: training arguments.
    Assert: evaluates and saves each epoch, keeps best by accuracy, carries learning rate.
    """
    config = TrainConfig(
        labels=["compliant", "refusal"],
        train=JsonlPairSet(source=tmp_path / "train.jsonl"),
        eval=JsonlPairSet(source=tmp_path / "eval.jsonl"),
        training=TrainingConfig(learning_rate=1e-5, metric_for_best_model="accuracy"),
        output_dir=tmp_path / "out",
    )

    arguments = build_training_arguments(config)

    assert arguments.output_dir == str(tmp_path / "out"), f"Got output dir {arguments.output_dir}."
    assert arguments.eval_strategy == arguments.save_strategy == "epoch", "Expected evaluation and saves each epoch."
    assert arguments.load_best_model_at_end, "Expected the best checkpoint to load at the end."
    assert arguments.metric_for_best_model == "accuracy", f"Got metric {arguments.metric_for_best_model}."
    assert arguments.learning_rate == 1e-5, f"Got learning rate {arguments.learning_rate}."


def build_word_tokenizer() -> PreTrainedTokenizerFast:
    """Word tokenizer over w0 to w9. Pairs join as `[CLS] a [SEP] b [SEP]`. No download."""
    vocabulary = {token: index for index, token in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]"])}
    vocabulary |= {f"w{index}": index + 4 for index in range(10)}
    backend = Tokenizer(WordLevel(vocab=vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]"
    )


def test_pairs_tokenize_as_text_pairs_and_truncate() -> None:
    """
    Arrange: two pairs, one too long. Word tokenizer.
    Act: tokenize.
    Assert: prompt then response with separators. Long row stops at max. Text columns go, label stays.
    """
    dataset = datasets.Dataset.from_dict(
        {"prompt": ["w1", "w1 w2 w3"], "response": ["w5", "w4 w5 w6 w7"], "label": [0, 1]}
    )

    tokenized = tokenize_pairs(dataset, build_word_tokenizer(), max_length=8)

    assert tokenized["input_ids"][0] == [2, 5, 3, 9, 3], f"Got ids {tokenized['input_ids'][0]}."
    assert tokenized["input_ids"][1] == [2, 5, 6, 3, 8, 9, 10, 3], f"Got ids {tokenized['input_ids'][1]}."
    assert "prompt" not in tokenized.column_names, f"Got columns {tokenized.column_names}."
    assert tokenized["label"] == [0, 1], f"Got labels {tokenized['label']}."


def test_predictions_must_be_one_array() -> None:
    """
    Arrange: predictions as a tuple of arrays, as Trainer gives with extra outputs.
    Act: metrics.
    Assert: `TypeError` instead of picking one.
    """
    prediction = EvalPrediction(predictions=(np.zeros((1, 2)),), label_ids=np.array([0]))

    with pytest.raises(TypeError, match="one array"):
        compute_metrics(prediction)


def write_pairs(tmp_path: Path, label: str) -> TrainConfig:
    """Train and eval sets share one JSONL file with one pair of `label`."""
    source = tmp_path / "pairs.jsonl"
    source.write_text(json.dumps({"prompt": "w1", "response": "w2", "label": label}) + "\n", encoding="utf-8")
    return TrainConfig(
        labels=["compliant", "refusal"],
        train=JsonlPairSet(source=source),
        eval=JsonlPairSet(source=source),
        output_dir=tmp_path / "out",
    )


def test_bad_label_stops_training_before_loading_the_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Arrange: unknown label. Tokenizer loader records calls.
    Act: train.
    Assert: `ValueError` on the label. Tokenizer never loads.
    """
    loaded: list[str] = []

    def load_tokenizer(model_id: str, revision: str | None) -> None:
        loaded.append(model_id)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)

    with pytest.raises(ValueError, match="refusl"):
        train_classifier(write_pairs(tmp_path, "refusl"))

    assert loaded == [], f"Expected no tokenizer load, got {loaded}."


@pytest.mark.parametrize(
    ("tokenizer", "message"),
    [(object(), "tokenizer is not a PreTrainedTokenizerBase"), (build_word_tokenizer(), "is not a PreTrainedModel")],
    ids=["bad tokenizer", "bad model"],
)
def test_loaded_objects_must_be_a_tokenizer_and_a_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tokenizer: object, message: str
) -> None:
    """
    Arrange: loaders give a tokenizer and a non-model.
    Act: train.
    Assert: `TypeError` names what failed to load.
    """

    def load_tokenizer(model_id: str, revision: str | None) -> object:
        return tokenizer

    def load_model(model_id: str, **options: object) -> object:
        return object()

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(AutoModelForSequenceClassification, "from_pretrained", load_model)

    with pytest.raises(TypeError, match=message):
        train_classifier(write_pairs(tmp_path, "refusal"))
