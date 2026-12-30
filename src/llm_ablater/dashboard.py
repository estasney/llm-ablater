import logging
import subprocess
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from llm_ablater.study import connect_storage


@contextmanager
def serving_dashboard(storage_path: Path, host: str, port: int | None) -> Generator[None]:
    if port is None:
        yield
        return
    command = Path(sys.executable).with_name("optuna-dashboard")
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    with connect_storage(storage_path):
        pass  # The dashboard skips table creation. Connecting creates the tables.
    arguments = [command, f"sqlite:///{storage_path}", "--host", host, "--port", str(port), "--server", "wsgiref"]
    with subprocess.Popen(arguments, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as dashboard:
        logging.getLogger(__name__).info("Dashboard at http://%s:%d", host, port)
        try:
            yield
        finally:
            dashboard.terminate()
