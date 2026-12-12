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

`llm-ablater schema > schemas/run.schema.json` writes the schema. Run it after a config model changes. A test checks it.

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

Set `study.responses_dir` to store each scored response for classifier training. Unset stores nothing.

```yaml
study:
  responses_dir: responses
```

The study appends to one JSONL file per model in that folder. The file has the checkpoint's name. The folder must differ from `checkpoint_dir`. A change to the option does not block a resume. A restart keeps the file.

Each scorer that generates responses writes one row per prompt, after each completed trial and after the baseline. KL divergence and benchmark scorers write none. Each row holds `id`, `prompt`, `response`, `system_prompt`, `predicted_label`, `passed`, `scorer`, `trial` and `model`. `trial` is null for the baseline. Rows have no `label` key. Add one after review, then train with the file as a `jsonl` pair set.

`id` is a UUID 5 of the user prompt and the response, so equal pairs share an ID across trials, runs and machines. Rows repeat. Deduplicate by `id`.

## Credit

Port of [Heretic](https://github.com/p-e-w/heretic) by Philipp Emanuel Weidmann and contributors.

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE).
