"""Optuna dashboard beside a run. The server logs nothing."""

import logging
import threading
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from wsgiref.simple_server import WSGIRequestHandler, make_server

import optuna_dashboard

from llm_ablater.study import connect_storage


class SilentRequestHandler(WSGIRequestHandler):
    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        """Nothing. Request lines would mix with the run log."""


@contextmanager
def serving_dashboard(storage_path: Path, host: str, port: int | None) -> Generator[None]:
    """None port: no dashboard. A busy port raises before the run starts. Port 0 picks a free one."""
    if port is None:
        yield
        return
    storage_path.parent.mkdir(parents=True, exist_ok=True)
    with connect_storage(storage_path) as storage:
        server = make_server(host, port, optuna_dashboard.wsgi(storage), handler_class=SilentRequestHandler)
        thread = threading.Thread(target=server.serve_forever, name="optuna-dashboard", daemon=True)
        thread.start()
        logging.getLogger(__name__).info("Dashboard at http://%s:%d", host, server.server_port)
        try:
            yield
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
