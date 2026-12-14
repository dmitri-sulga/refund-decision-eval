"""Shared guard of the Favourites tests: no network, no keys, no real sleeping, clean runner state."""
import socket
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiment as R   # noqa: E402


@pytest.fixture(autouse=True)
def no_network_and_clean_state(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network used in a test")
    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(socket.socket, "connect", boom)
    slept = []
    monkeypatch.setattr(R.time, "sleep", lambda s: slept.append(s))
    monkeypatch.setattr(R, "setup_transports", lambda: (_ for _ in ()).throw(AssertionError("keys read in a test")))
    R.fresh_state()
    yield slept
    R.fresh_state()
