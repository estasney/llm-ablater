import json
import logging
import os
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Annotated

import datasets
import huggingface_hub.utils
import optuna
import transformers
import typer
import yaml
from optuna.exceptions import ExperimentalWarning
from rich.logging import RichHandler

from llm_ablater.cli.dependent_typer import DependentTyper
from llm_ablater.cli.deps import BackendDep, ConsoleDep, PrompterDep
from llm_ablater.cli.menu import MenuChoices, ModelAction, run_menu
from llm_ablater.cli.yaml_files import reading_yaml_file
from llm_ablater.config import InlineAdjustable
from llm_ablater.dashboard import serving_dashboard
from llm_ablater.export import ExportKind
from llm_ablater.run_config import RunConfig
from llm_ablater.study import ExistingStudy

app = DependentTyper(name="llm-ablater", no_args_is_help=True)


@app.callback()
def main() -> None:
    """Route logs through rich. Show INFO from this package and WARNING from libraries. Hide download progress bars. Silence the warnings Heretic silences."""
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    logging.basicConfig(
        level=logging.WARNING,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(show_level=False, show_path=False, rich_tracebacks=True)],
    )
    logging.getLogger("llm_ablater").setLevel(logging.INFO)
    transformers.logging.set_verbosity_error()
    huggingface_hub.utils.disable_progress_bars()
    datasets.disable_progress_bars()
    logging.getLogger("lm_eval").setLevel(logging.ERROR)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=ExperimentalWarning)


def read_run_config(path: Path) -> RunConfig:
    with reading_yaml_file(path, "run config"):
        return RunConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


type ConfigArgument = Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Run config file.")]
type ExistingOption = Annotated[
    ExistingStudy | None,
    typer.Option("--existing", help="When the checkpoint holds a study: resume or restart it. Unset: ask."),
]
type TrialOption = Annotated[
    int | None,
    typer.Option("--trial", min=0, help="Index of the trial in the sorted Pareto front. Unset: ask."),
]
type OutputOption = Annotated[
    Path | None, typer.Option("--output", file_okay=False, help="Folder to save the model to. Unset: ask.")
]
type ExportOption = Annotated[
    ExportKind | None, typer.Option("--export", help="Merged model or LoRA adapter. Unset: ask.")
]
type MaxShardSizeOption = Annotated[
    str, typer.Option("--max-shard-size", help="Largest safetensors file of a merged model.")
]


@app.command("run", help="Search for the best edits, then pick a trial to save or chat with.")
def run_command(
    config: ConfigArgument,
    backend: BackendDep,
    prompter: PrompterDep,
    *,
    existing: ExistingOption = None,
    trial: TrialOption = None,
    additional_trials: Annotated[
        int | None, typer.Option("--additional-trials", min=1, help="Trials to add from the menu. Unset: ask.")
    ] = None,
    action: Annotated[
        ModelAction | None, typer.Option("--action", help="What to do with the trial's model. Unset: ask.")
    ] = None,
    output: OutputOption = None,
    export: ExportOption = None,
    max_shard_size: MaxShardSizeOption = "5GB",
    dashboard_port: Annotated[
        int | None,
        typer.Option(
            "--dashboard-port", min=1024, max=65535, help="Serve the Optuna dashboard on this port during the run."
        ),
    ] = None,
    dashboard_host: Annotated[str, typer.Option("--dashboard-host", help="Dashboard bind address.")] = "localhost",
) -> None:
    choices = MenuChoices(existing, trial, additional_trials, action, output, export, max_shard_size)
    run_config = read_run_config(config)
    dashboard = (
        nullcontext()
        if dashboard_port is None
        else serving_dashboard(run_config.storage_path, dashboard_host, dashboard_port)
    )
    with dashboard:
        run_menu(backend, prompter, run_config, choices)


@app.command("export", help="Save the model of one trial. Runs any trials the study still needs first.")
def export_command(
    config: ConfigArgument,
    backend: BackendDep,
    prompter: PrompterDep,
    *,
    trial: Annotated[int, typer.Option("--trial", min=0, help="Index of the trial in the sorted Pareto front.")],
    output: Annotated[Path, typer.Option("--output", file_okay=False, help="Folder to save the model to.")],
    export: Annotated[ExportKind, typer.Option("--export", help="Merged model or LoRA adapter.")],
    existing: ExistingOption = None,
    max_shard_size: MaxShardSizeOption = "5GB",
) -> None:
    choices = MenuChoices(existing, trial, None, ModelAction.save, output, export, max_shard_size)
    run_menu(backend, prompter, read_run_config(config), choices)


@app.command("eval", help="Score another model against the baselines of the configured model.")
def eval_command(
    config: ConfigArgument,
    model: Annotated[str, typer.Argument(help="Hugging Face model ID, or path to a model on disk.")],
    backend: BackendDep,
    console: ConsoleDep,
) -> None:
    console.print(f"Evaluating [bold]{model}[/]...")
    for name, score in backend.evaluate(read_run_config(config), model).items():
        console.print(f"  * [bold]{name}:[/] [green]{score.text}[/]")


@app.command("schema", help="Print the JSON schema of run config files.")
def print_config_schema() -> None:
    schema = {
        "$schema": InlineAdjustable.schema_dialect,
        **RunConfig.model_json_schema(schema_generator=InlineAdjustable),
    }
    typer.echo(json.dumps(schema, indent=2))
