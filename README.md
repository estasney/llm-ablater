# llm-ablater

Remove refusals and other behaviors from language models by weight ablation.

Python 3.12+. CUDA.

## Install

```bash
uv add llm-ablater
```

## Config

A run reads one YAML file. See `examples/` for a start.

`schemas/run.schema.json` is the JSON schema of a run config. To let your IDE validate a config, put `# yaml-language-server: $schema=https://raw.githubusercontent.com/estasney/llm-ablater/main/schemas/run.schema.json` on the first line of the config. After you change the config models, write the output of `llm_ablater.cli.yaml_files.render_run_config_schema()` to `schemas/run.schema.json`. A test fails when the file is out of date.

## Credit

Port of [Heretic](https://github.com/p-e-w/heretic) by Philipp Emanuel Weidmann and contributors.

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE).
