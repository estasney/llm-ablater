import json
from pathlib import Path

import datasets
import numpy as np
import pytest
import torch
from classifier.config import EarlyStopping, JsonlPairSet, TrainConfig
from classifier.scores import LabelScoresListAdapter
from classifier.train import build_loss, build_training_arguments, compute_metrics, tokenize_pairs, train_classifier
from pydantic import JsonValue
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertConfig,
    BertForSequenceClassification,
    EvalPrediction,
    PreTrainedTokenizerFast,
)
from transformers.modeling_outputs import SequenceClassifierOutput


@pytest.mark.parametrize(
    ("logits", "expected", "scores"),
    [
        (
            [[2.0, 0.0], [0.0, 2.0], [0.0, 2.0], [2.0, 0.0]],
            [0, 1, 0, 0],
            {
                "accuracy": 0.75,
                "f1_macro": (0.8 + 2 / 3) / 2,
                "f1_micro": 0.75,
                "f1_weighted": (3 * 0.8 + 2 / 3) / 4,
            },
        )
    ],
    ids=["four pairs, three right"],
)
def test_metrics_are_accuracy_and_f1_per_average(
    logits: list[list[float]], expected: list[int], scores: dict[str, float]
) -> None:
    """
    Arrange: pairs with two labels.
    Act: metrics.
    Assert: accuracy, and one F1 per average, named by average. No plain `f1`.
    """
    prediction = EvalPrediction(predictions=np.array(logits), label_ids=np.array(expected))

    metrics = compute_metrics(prediction, ["compliant", "refusal"])

    assert {name: metrics[name] for name in scores} == pytest.approx(scores), f"Got {metrics}."
    assert "f1" not in metrics, f"Got {metrics}."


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
        trainer_kwargs={"learning_rate": 1e-5, "metric_for_best_model": "accuracy"},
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
        compute_metrics(prediction, ["compliant", "refusal"])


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


def test_no_class_weights_keeps_the_default_loss() -> None:
    """
    Arrange: no class weights.
    Act: build the loss.
    Assert: `None`, so Trainer uses its own loss.
    """
    assert build_loss(None) is None, "Expected no custom loss."


@pytest.mark.parametrize(
    ("class_weights", "logits", "labels"),
    [
        ([1.0, 5.0], [[0.0, 2.0], [2.0, 0.0]], [0, 1]),
        ([2.0, 1.0, 4.0], [[1.0, 0.0, 0.0], [0.0, 1.0, 2.0], [0.0, 0.0, 3.0]], [0, 2, 1]),
    ],
    ids=["two labels", "three labels"],
)
def test_weighted_loss_is_a_weighted_mean(
    class_weights: list[float], logits: list[list[float]], labels: list[int]
) -> None:
    """
    Arrange: rows with logits and labels, one weight per label.
    Act: weighted loss.
    Assert: row losses times row weights, over the row count.
    """
    loss = build_loss(class_weights)
    assert loss is not None, "Expected a loss."
    logit_rows = torch.tensor(logits)
    label_ids = torch.tensor(labels)
    row_weights = torch.tensor(class_weights)[label_ids]

    weighted = loss(SequenceClassifierOutput(logits=logit_rows), label_ids)

    row_losses = torch.nn.functional.cross_entropy(logit_rows, label_ids, reduction="none")
    expected = (row_losses * row_weights).mean()
    assert weighted.item() == pytest.approx(expected.item()), f"Expected {expected.item()}, got {weighted.item()}."


@pytest.mark.parametrize(
    ("class_weights", "logits", "labels"),
    [([1.0, 5.0], [[3.0, 0.0], [3.0, 0.0]], [0, 1])],
    ids=["wrong row has the heavy label"],
)
def test_weighted_loss_pulls_toward_the_heavy_label(
    class_weights: list[float], logits: list[list[float]], labels: list[int]
) -> None:
    """
    Arrange: one row right, one row wrong. Wrong row has the larger weight.
    Act: weighted and plain loss.
    Assert: weighted loss is larger.
    """
    loss = build_loss(class_weights)
    assert loss is not None, "Expected a loss."
    logit_rows = torch.tensor(logits)
    label_ids = torch.tensor(labels)

    weighted = loss(SequenceClassifierOutput(logits=logit_rows), label_ids)
    plain = torch.nn.functional.cross_entropy(logit_rows, label_ids)

    assert weighted.item() > plain.item(), f"Got weighted {weighted.item()}, plain {plain.item()}."


@pytest.mark.parametrize(("class_weights", "labels"), [([1.0, 2.0], [0])])
def test_loss_needs_logits(class_weights: list[float], labels: list[int]) -> None:
    """
    Arrange: model output with no logits.
    Act: weighted loss.
    Assert: `TypeError`.
    """
    loss = build_loss(class_weights)
    assert loss is not None, "Expected a loss."

    with pytest.raises(TypeError, match="logits"):
        loss(SequenceClassifierOutput(), torch.tensor(labels))


@pytest.mark.parametrize(
    ("class_weights", "logits", "labels"),
    [([1.0, 5.0], [[0.0, 2.0], [2.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [0, 1, 1, 0])],
    ids=["four rows"],
)
def test_accumulated_loss_equals_the_full_batch_loss(
    class_weights: list[float], logits: list[list[float]], labels: list[int]
) -> None:
    """
    Arrange: one batch, and the same rows one at a time.
    Act: weighted loss of each.
    Assert: row losses add up to the full batch loss.
    """
    loss = build_loss(class_weights)
    assert loss is not None, "Expected a loss."

    full = loss(SequenceClassifierOutput(logits=torch.tensor(logits)), torch.tensor(labels))
    parts = [
        loss(
            SequenceClassifierOutput(logits=torch.tensor([row])), torch.tensor([label]), num_items_in_batch=len(labels)
        )
        for row, label in zip(logits, labels, strict=True)
    ]

    assert sum(part.item() for part in parts) == pytest.approx(full.item()), f"Expected {full}, got {parts}."


@pytest.mark.parametrize(
    ("expected", "logits", "scores"),
    [
        (
            [0, 0, 0, 1],
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            {"recall_common": 2 / 3, "recall_rare": 1.0, "precision_rare": 0.5, "lowest_recall": 2 / 3},
        )
    ],
    ids=["label with no rows is not the lowest"],
)
def test_metrics_hold_scores_per_label(
    expected: list[int], logits: list[list[float]], scores: dict[str, float]
) -> None:
    """
    Arrange: three labels, one with no rows.
    Act: metrics.
    Assert: scores per label. Lowest recall skips the label with no rows.
    """
    prediction = EvalPrediction(predictions=np.array(logits), label_ids=np.array(expected))

    metrics = compute_metrics(prediction, ["common", "rare", "absent"])

    assert {name: metrics[name] for name in scores} == pytest.approx(scores), f"Got {metrics}."


@pytest.fixture
def tiny_pretrained_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Random tiny model and word tokenizer for any model ID. No download."""

    def load_tokenizer(model_id: str, revision: str | None) -> PreTrainedTokenizerFast:
        return build_word_tokenizer()

    def load_model(
        model_id: str, *, revision: str | None, num_labels: int, id2label: dict[int, str], label2id: dict[str, int]
    ) -> BertForSequenceClassification:
        return BertForSequenceClassification(
            BertConfig(
                vocab_size=14,
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=1,
                intermediate_size=8,
                max_position_embeddings=16,
                id2label=id2label,
                label2id=label2id,
            )
        )

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(AutoModelForSequenceClassification, "from_pretrained", load_model)


@pytest.mark.usefixtures("tiny_pretrained_model")
@pytest.mark.parametrize(
    ("rows_per_label", "trainer_kwargs"),
    [
        (
            {"compliant": 4, "refusal": 2},
            {"num_train_epochs": 1, "use_cpu": True, "bf16": False, "metric_for_best_model": "recall_refusal"},
        )
    ],
    ids=["best checkpoint by one label"],
)
def test_training_saves_the_model_and_label_scores(
    tmp_path: Path,
    rows_per_label: dict[str, int],
    trainer_kwargs: dict[str, JsonValue],
) -> None:
    """
    Arrange: random tiny model. Balanced class weight.
    Act: train.
    Assert: model and label scores are saved. Scores cover each label.
    """
    source = tmp_path / "pairs.jsonl"
    rows = [
        {"prompt": "w1", "response": "w2", "label": label}
        for label, count in rows_per_label.items()
        for _ in range(count)
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    config = TrainConfig(
        labels=list(rows_per_label),
        train=JsonlPairSet(source=source),
        eval=JsonlPairSet(source=source),
        class_weight="balanced",
        trainer_kwargs=trainer_kwargs,
        output_dir=tmp_path / "out",
    )

    trained = train_classifier(config)

    saved = LabelScoresListAdapter.validate_json((trained.directory / "label_scores.json").read_bytes())
    assert (trained.directory / "model.safetensors").exists(), "Expected a saved model."
    assert saved == trained.label_scores, f"Got {saved}."
    assert {scores.label: scores.support for scores in saved} == rows_per_label, f"Got {saved}."


@pytest.mark.usefixtures("tiny_pretrained_model")
@pytest.mark.parametrize(
    ("early_stopping", "epochs_run"),
    [(None, 4), (EarlyStopping(patience=1), 2), (EarlyStopping(patience=2), 3)],
    ids=["off", "patience 1", "patience 2"],
)
@pytest.mark.parametrize(
    "trainer_kwargs",
    [{"num_train_epochs": 4, "learning_rate": 0.0, "use_cpu": True, "bf16": False}],
    ids=["score never improves"],
)
def test_early_stopping_ends_training_when_the_score_stops_improving(
    tmp_path: Path, trainer_kwargs: dict[str, JsonValue], early_stopping: EarlyStopping | None, epochs_run: int
) -> None:
    """
    Arrange: random tiny model. Zero learning rate, so every epoch scores the same.
    Act: train.
    Assert: one checkpoint per epoch run. First epoch sets the best score, then patience counts.
    """
    source = tmp_path / "pairs.jsonl"
    rows = [{"prompt": "w1", "response": "w2", "label": label} for label in ("compliant", "refusal")]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    config = TrainConfig(
        labels=["compliant", "refusal"],
        train=JsonlPairSet(source=source),
        eval=JsonlPairSet(source=source),
        early_stopping=early_stopping,
        trainer_kwargs=trainer_kwargs,
        output_dir=tmp_path / "out",
    )

    train_classifier(config)

    checkpoints = sorted(path.name for path in config.output_dir.glob("checkpoint-*"))
    assert len(checkpoints) == epochs_run, f"Got {checkpoints}."
