# llm-ablater

Remove refusals and other behaviors from language models by weight ablation.

Python 3.12+. CUDA.

## Install

```bash
uv add llm-ablater
```

## Config

IDE validation: put this line at the top of the config.

```yaml
# yaml-language-server: $schema=https://raw.githubusercontent.com/estasney/llm-ablater/main/schemas/run.schema.json
```

`llm-ablater schema > schemas/run.schema.json` writes the schema. Run it after a config model changes. A test checks it. `uv run pre-commit install` adds a git hook that regenerates both schema files and fails the commit when they change.

## Run

```bash
llm-ablater run run.yaml
```

A menu asks what to do: resume or restart a study, pick a trial, save it or chat with it. Options answer the questions ahead of time. See `llm-ablater run --help`.

```bash
llm-ablater export run.yaml --trial 0 --export merge --output model/
llm-ablater eval run.yaml owner/other-model
```

`export` writes one folder: weights, tokenizer, processor of a vision model, and `README.md` model card. `--export adapter` writes the LoRA adapter only. To publish, run `hf upload` on the folder.

## Stored responses

`study.responses_dir` stores scored responses as JSONL. `study.responses_file` sets the file name. Default is model name.

## Credit

Port of [Heretic](https://github.com/p-e-w/heretic) by Philipp Emanuel Weidmann and contributors.

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE).
