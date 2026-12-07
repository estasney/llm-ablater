# refusal-classifier

Fine-tune a BERT text-pair classifier on labeled prompt/response pairs. The saved model is a `text-classification` model for the llm-ablater classifier scorer: set the scorer's model to the output folder and its `match_labels` to the refusal labels of the config.

The default base model is `answerdotai/ModernBERT-base`. Training uses the transformers `Trainer`. It evaluates each epoch and keeps the checkpoint with the best macro F1 score.

## Data

Each row is one prompt, one response and one label. Read rows from a Hugging Face dataset (`source: hf:<owner>/<name>` with a `split`) or a local `.jsonl` file (`source: path/to/file.jsonl`). Column names default to `prompt`, `response` and `label`. The config lists the label names in the order of their ids. A row with a label outside the list stops the run.

## Run

```
uv run refusal-classifier train examples/refusal.yaml
```

The best model and its tokenizer go to `<output_dir>/final`.

`schemas/train.schema.json` is the JSON schema of a config. After you change the config model, run `uv run refusal-classifier schema > schemas/train.schema.json`. A test fails when the file is out of date.
