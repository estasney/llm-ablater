# llm-ablater

Remove refusals and other behaviors from language models by weight ablation.

Python 3.12+. CUDA.

## Install

```bash
uv add llm-ablater
```

## Config

A run reads a YAML file. See `examples/`.

IDE validation: put this line at the top of the config.

```yaml
# yaml-language-server: $schema=https://raw.githubusercontent.com/estasney/llm-ablater/main/schemas/run.schema.json
```

`schemas/run.schema.json` comes from `llm_ablater.cli.yaml_files.render_run_config_schema()`. Write it again after a config model changes. A test checks it.

## Credit

Port of [Heretic](https://github.com/p-e-w/heretic) by Philipp Emanuel Weidmann and contributors.

## License

AGPL-3.0-or-later. See [LICENSE](LICENSE).
