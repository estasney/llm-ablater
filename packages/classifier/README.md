# classifier

Fine-tune a BERT text-pair classifier on labeled prompt/response pairs. The saved model is a `text-classification` model for the llm-ablater classifier scorer: set the scorer's model to the output folder and its `match_labels` to the labels to count.

The default base model is `answerdotai/ModernBERT-base`. Training uses the transformers `Trainer`. It evaluates each epoch and keeps the checkpoint with the best macro F1 score.

## Data

Each row is one prompt, one response and one label. Read rows from a Hugging Face dataset (`source: hf:<owner>/<name>` with a `split`) or a local `.jsonl` file (`source: path/to/file.jsonl`). Column names default to `prompt`, `response` and `label`. The config lists the label names in the order of their ids. A row with a label outside the list stops the run.

## Run

```
uv run classifier train examples/refusal.yaml
```

The best model and its tokenizer go to `<output_dir>/final`. The run prints precision, recall, F1 and row count per label, lowest recall first, and saves them to `<output_dir>/final/label_scores.json`.

`metric_for_best_model` in `trainer_kwargs` picks the best checkpoint. It can be `f1_macro` (the default), `f1_micro`, `f1_weighted`, `accuracy`, `lowest_recall`, or one label's score, such as `recall_refusal`.

Each `f1_<average>` score combines the labels as in scikit-learn.

- `f1_macro`: mean over labels, each label counts the same.
- `f1_weighted`: mean over labels, labels with more rows count more.
- `f1_micro`: counts all rows together.

A label cannot be named `macro`, `micro` or `weighted`.

## Early stopping

Training runs 3 epochs by default. `num_train_epochs` in `trainer_kwargs` changes that. `early_stopping` ends training sooner when the `metric_for_best_model` score stops improving. It is off when not set.

```yaml
early_stopping:
  patience: 2
trainer_kwargs:
  num_train_epochs: 20
```

- `patience`: stop after this many epochs in a row without a better score.
- `min_improvement`: a gain of this size or smaller does not count. The default is 0.

## Rare labels

`class_weight` makes mistakes on rare labels cost more in training.

- `none`: every row counts the same. The default.
- `balanced`: weight is rows / (labels * label rows), as in scikit-learn.
- `sqrt_balanced`: square root of `balanced`. Use it when a label is so rare that `balanced` makes training unstable.
- A map of label name to weight, such as `{refusal: 5}`. Other labels get 1.

`schemas/train.schema.json` is the JSON schema of a config. After you change the config model, run `uv run classifier schema > schemas/train.schema.json`. A test fails when the file is out of date.
