import json
import logging
from pathlib import Path
from typing import Annotated

import typer
import yaml
from pydantic import ValidationError
from pydantic.json_schema import GenerateJsonSchema

from classifier.config import TrainConfig
from classifier.train import train_classifier

app = typer.Typer(name="classifier", no_args_is_help=True)


@app.callback()
def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("classifier").setLevel(logging.INFO)


def read_config(path: Path) -> TrainConfig:
    """On a parse error, exit with code 1 and list each problem."""
    try:
        return TrainConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    except yaml.YAMLError as error:
        typer.echo(f"Error: {path} is not valid YAML: {error}", err=True)
        raise typer.Exit(1) from error
    except ValidationError as error:
        problems = [f"  {'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in error.errors()]
        typer.echo("\n".join([f"Error: {path} is not a valid train config:", *problems]), err=True)
        raise typer.Exit(1) from error


@app.command("train", help="Fine-tune a classifier from a YAML config file.")
def train_command(config: Annotated[Path, typer.Argument(exists=True, dir_okay=False)]) -> None:
    train_classifier(read_config(config))


@app.command("schema", help="Print the JSON schema of train config files.")
def print_config_schema() -> None:
    schema = {"$schema": GenerateJsonSchema.schema_dialect, **TrainConfig.model_json_schema()}
    typer.echo(json.dumps(schema, indent=2))
