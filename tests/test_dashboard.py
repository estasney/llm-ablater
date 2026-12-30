import logging
from http.client import HTTPConnection
from pathlib import Path

import pytest

from llm_ablater.dashboard import serving_dashboard


def test_dashboard_serves_the_database_on_a_free_port_and_stops_on_exit(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Arrange: missing checkpoint folder. Port 0.
    Act: serve, request the front page, leave the context.
    Assert: the folder and database exist. The page is served. The URL is logged. The port is closed afterwards.
    """
    storage_path = tmp_path / "checkpoints" / "studies.db"

    with caplog.at_level(logging.INFO), serving_dashboard(storage_path, "127.0.0.1", 0):
        port = int(caplog.records[-1].getMessage().rsplit(":", 1)[1])
        connection = HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("GET", "/dashboard/")
        status = connection.getresponse().status
        connection.close()

    assert storage_path.exists(), f"Expected the database created, got {list(tmp_path.iterdir())}."
    assert status == 200, f"Got status {status}."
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
