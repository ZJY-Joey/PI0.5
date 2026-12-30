import io
from unittest.mock import MagicMock
from unittest.mock import call
from unittest.mock import patch

import pytest
from ur_capture import stop_dashboard

BANNER = b"Connected: Universal Robots Dashboard Server\n"


@pytest.fixture
def dashboard():
    with patch.object(stop_dashboard.socket, "create_connection") as connect:
        sock = MagicMock()
        connect.return_value.__enter__.return_value = sock
        yield sock


def test_waits_for_stopped_state(dashboard):
    dashboard.makefile.return_value = io.BytesIO(
        BANNER + b"Stopping program\nProgram running: true\nProgram running: false\n"
    )
    stop_dashboard.stop_program("ur.test")
    assert dashboard.sendall.call_args_list == [call(b"stop\n"), call(b"running\n"), call(b"running\n")]


def test_idle_controller(dashboard):
    dashboard.makefile.return_value = io.BytesIO(BANNER + b"Failed to execute: stop\nProgram running: false\n")
    stop_dashboard.stop_program("ur.test")
    assert dashboard.sendall.call_args_list == [call(b"stop\n"), call(b"running\n")]


@pytest.mark.parametrize("state", [b"", b"error: false\n", b"unknown\n"])
def test_rejects_missing_or_unexpected_status(dashboard, state):
    dashboard.makefile.return_value = io.BytesIO(BANNER + b"Stopping program\n" + state)
    with pytest.raises(RuntimeError, match="无法确认程序状态"):
        stop_dashboard.stop_program("ur.test")


def test_timeout_if_program_keeps_running(dashboard):
    dashboard.makefile.return_value = io.BytesIO(BANNER + b"Stopping program\nProgram running: true\n")
    with patch.object(stop_dashboard.time, "monotonic", side_effect=[0, 0, 4]), pytest.raises(TimeoutError):
        stop_dashboard.stop_program("ur.test")


def test_does_not_send_stop_to_unknown_server(dashboard):
    dashboard.makefile.return_value = io.BytesIO(b"unknown service\n")
    with pytest.raises(RuntimeError, match="欢迎信息"):
        stop_dashboard.stop_program("ur.test")
    dashboard.sendall.assert_not_called()
