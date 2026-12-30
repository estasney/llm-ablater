import logging
import socket
import time
from http.client import HTTPConnection
from pathlib import Path

import pytest

from llm_ablater.dashboard import serving_dashboard


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def request_status(port: int, deadline: float) -> int:
    """Retries until the server answers or the deadline passes."""
    while True:
        try:
            connection = HTTPConnection("127.0.0.1", port, timeout=5)
            connection.request("GET", "/dashboard/")
            return connection.getresponse().status
        except ConnectionRefusedError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.1)


def test_dashboard_serves_the_database_and_stops_on_exit(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """
    Arrange: missing checkpoint folder. A free port.
    Act: serve, request the front page, leave the context.
    Assert: the database exists. The page is served. The URL is logged. The port is closed afterwards.
    """
    storage_path = tmp_path / "checkpoints" / "studies.db"
    port = free_port()

    with caplog.at_level(logging.INFO), serving_dashboard(storage_path, "127.0.0.1", port):
        status = request_status(port, time.monotonic() + 30)

    assert storage_path.exists(), f"Expected the database created, got {list(tmp_path.iterdir())}."
    assert status == 200, f"Got status {status}."
    assert caplog.messages == [f"Dashboard at http://127.0.0.1:{port}"], caplog.text
    with pytest.raises(ConnectionRefusedError):
        HTTPConnection("127.0.0.1", port, timeout=5).request("GET", "/dashboard/")


def test_no_port_means_no_dashboard(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """
    Arrange: no port.
    Act: serve.
    Assert: nothing is created or logged.
    """
    with caplog.at_level(logging.INFO), serving_dashboard(tmp_path / "studies.db", "127.0.0.1", None):
        pass

    assert not list(tmp_path.iterdir()), f"Got {list(tmp_path.iterdir())}."
    assert not caplog.records, caplog.text
