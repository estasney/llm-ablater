"""Fine-tune a sequence classifier on labeled pairs with the transformers Trainer."""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import assert_never, cast

import datasets
import numpy as np
import torch
from sklearn import metrics
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BatchEncoding,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    EvalPrediction,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)
from transformers.modeling_outputs import SequenceClassifierOutput

from classifier.config import EarlyStopping, TrainConfig
from classifier.data import load_pairs
from classifier.scores import F1Average, LabelScores, LabelScoresListAdapter, score_labels
from classifier.weights import compute_class_weights


@dataclass(frozen=True)
class TrainedClassifier:
    directory: Path
    label_scores: list[LabelScores]


def read_label_ids(predictions: object, label_ids: object) -> tuple[np.ndarray, np.ndarray]:
    match predictions, label_ids:
        case np.ndarray() as logits, np.ndarray() as expected:
            return expected, np.argmax(logits, axis=-1)
        case _:
            raise TypeError("expected the predictions to be one array of logits")


def compute_metrics(prediction: EvalPrediction, labels: Sequence[str]) -> dict[str, float]:
    """Accuracy, F1 per average, scores per label."""
    expected, predicted = read_label_ids(prediction.predictions, prediction.label_ids)
    label_scores = score_labels(expected, predicted, labels)
    # scikit-learn is untyped.
    accuracy = cast(Callable[..., float], metrics.accuracy_score)
    f1 = cast(Callable[..., float], metrics.f1_score)
    return {
        "accuracy": float(accuracy(expected, predicted)),
        **{f"f1_{average}": float(f1(expected, predicted, average=average.value)) for average in F1Average},
        "lowest_recall": min(scores.recall for scores in label_scores if scores.support),
        **{f"precision_{scores.label}": scores.precision for scores in label_scores},
        **{f"recall_{scores.label}": scores.recall for scores in label_scores},
        **{f"f1_{scores.label}": scores.f1 for scores in label_scores},
    }


def build_loss(class_weights: Sequence[float] | None) -> Callable[..., torch.Tensor] | None:
    if class_weights is None:
        return None
    weights = torch.tensor(class_weights, dtype=torch.float)

    def weighted_cross_entropy(
        outputs: SequenceClassifierOutput, labels: torch.Tensor, num_items_in_batch: torch.Tensor | int | None = None
    ) -> torch.Tensor:
        match outputs.logits:
            case torch.Tensor() as logits:
                total = torch.nn.functional.cross_entropy(
                    logits, labels, weight=weights.to(logits.device), reduction="sum"
                )
                return total / (len(labels) if num_items_in_batch is None else num_items_in_batch)
            case _:
                raise TypeError("expected the model outputs to hold logits")

    return weighted_cross_entropy


def build_training_arguments(config: TrainConfig) -> TrainingArguments:
    """Evaluate and save each epoch. Keep the best checkpoint by metric."""
    defaults = {
        "bf16": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "metric_for_best_model": "f1_macro",
    }
    fixed = {
        "output_dir": str(config.output_dir),
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "greater_is_better": True,
        "report_to": "none",
    }
    # Keys come from the config file, so they are not type checked.
    build = cast(Callable[..., TrainingArguments], TrainingArguments)
    return build(**(defaults | config.trainer_kwargs | fixed))


def tokenize_pairs(dataset: datasets.Dataset, tokenizer: PreTrainedTokenizerBase, max_length: int) -> datasets.Dataset:
    """Text pairs, the same input the scorer gives the classifier."""

    def tokenize_batch(batch: dict[str, list[str]]) -> BatchEncoding:
        return tokenizer(batch["prompt"], batch["response"], truncation=True, max_length=max_length)

    return dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["prompt", "response"],
    )


def train_classifier(config: TrainConfig) -> TrainedClassifier:
    """Save the best model and tokenizer to the output folder."""
    logger = logging.getLogger(__name__)
    # Read pairs first, so a bad label fails before any download.
    train_pairs = load_pairs(config.train, config.labels)
    eval_pairs = load_pairs(config.eval, config.labels)
    # Auto class from_pretrained is untyped.
    match cast(object, AutoTokenizer.from_pretrained(config.model.id, revision=config.model.commit)):
        case PreTrainedTokenizerBase() as tokenizer:
            pass
        case _:
            raise TypeError(f"{config.model.id} tokenizer is not a PreTrainedTokenizerBase")
    match cast(
        object,
        AutoModelForSequenceClassification.from_pretrained(
            config.model.id,
            revision=config.model.commit,
            num_labels=len(config.labels),
            id2label=dict(enumerate(config.labels)),
            label2id={label: index for index, label in enumerate(config.labels)},
        ),
    ):
        case PreTrainedModel() as model:
            pass
        case _:
            raise TypeError(f"{config.model.id} is not a PreTrainedModel")
    train_dataset = tokenize_pairs(train_pairs, tokenizer, config.model.max_length)
    eval_dataset = tokenize_pairs(eval_pairs, tokenizer, config.model.max_length)
    logger.info("Training on %d pairs, evaluating on %d pairs", len(train_dataset), len(eval_dataset))
    class_weights = compute_class_weights(config.class_weight, cast(list[int], train_pairs["label"]), config.labels)
    callbacks: list[TrainerCallback]
    match config.early_stopping:
        case None:
            callbacks = []
        case EarlyStopping(patience=patience, min_improvement=min_improvement):
            callbacks = [EarlyStoppingCallback(patience, min_improvement)]
        case _:
            assert_never(config.early_stopping)
    trainer = Trainer(
        compute_loss_func=build_loss(class_weights),
        model=model,
        args=build_training_arguments(config),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=partial(compute_metrics, labels=config.labels),
        callbacks=callbacks,
    )
    trainer.train()
    final_dir = config.output_dir / "final"
    trainer.save_model(str(final_dir))
    prediction = trainer.predict(cast(torch.utils.data.Dataset[object], eval_dataset))
    expected, predicted = read_label_ids(prediction.predictions, prediction.label_ids)
    label_scores = score_labels(expected, predicted, config.labels)
    (final_dir / "label_scores.json").write_bytes(LabelScoresListAdapter.dump_json(label_scores, indent=2))
    logger.info("Saved the best model to %s", final_dir)
    return TrainedClassifier(directory=final_dir, label_scores=label_scores)
