"""Fine-tune a sequence classifier on labeled pairs with the transformers Trainer."""

import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import cast

import datasets
import numpy as np
import torch
from sklearn import metrics
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BatchEncoding,
    DataCollatorWithPadding,
    EvalPrediction,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)
from transformers.modeling_outputs import SequenceClassifierOutput

from classifier.config import TrainConfig
from classifier.data import load_pairs
from classifier.weights import compute_class_weights


def compute_metrics(prediction: EvalPrediction) -> dict[str, float]:
    """Accuracy, macro F1."""
    match prediction.predictions:
        case np.ndarray() as logits:
            pass
        case _:
            raise TypeError("expected the predictions to be one array of logits")
    predicted = np.argmax(logits, axis=-1)
    expected = prediction.label_ids
    # scikit-learn is untyped.
    accuracy = cast(Callable[..., float], metrics.accuracy_score)
    f1 = cast(Callable[..., float], metrics.f1_score)
    return {
        "accuracy": float(accuracy(expected, predicted)),
        "f1": float(f1(expected, predicted, average="macro")),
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
                return torch.nn.functional.cross_entropy(logits, labels, weight=weights.to(logits.device))
            case _:
                raise TypeError("expected the model outputs to hold logits")

    return weighted_cross_entropy


def build_training_arguments(config: TrainConfig) -> TrainingArguments:
    """Evaluate and save each epoch. Keep the best checkpoint by metric."""
    defaults = {
        "bf16": torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "metric_for_best_model": "f1",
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


def train_classifier(config: TrainConfig) -> Path:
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
    trainer = Trainer(
        compute_loss_func=build_loss(class_weights),
        model=model,
        args=build_training_arguments(config),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()
    final_dir = config.output_dir / "final"
    trainer.save_model(str(final_dir))
    logger.info("Saved the best model to %s", final_dir)
    return final_dir
