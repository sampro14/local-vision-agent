"""Starts real processes: a fake llama-server on a free port, then the CLI."""
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from lva.backends import ModelManager
from lva.config import load_config

HERE = Path(__file__).parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def live(tmp_path):
    launcher = tmp_path / "llama-server"
    launcher.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'fake_llama_server.py'} \"$@\"\n")
    launcher.chmod(0o755)
    port = free_port()
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(f"llama_server: {launcher}\nmodels:\n  tiny: {{backend: llamacpp, gguf: t.gguf, port: {port}, start_timeout: 20}}\n")
    cfg = load_config(cfg_path)
    yield cfg, cfg_path
    ModelManager(cfg).stop(cfg.model("tiny"))


def test_manager_starts_reuses_and_stops(live):
    cfg, _ = live
    mgr = ModelManager(cfg)
    spec = cfg.model("tiny")
    assert mgr.ensure(spec, log=lambda m: None) is True      # started
    assert mgr.ensure(spec, log=lambda m: None) is False     # reused
    assert mgr.status()[0].ready and mgr.status()[0].managed
    assert mgr.stop(spec)


def test_cli_one_shot(live, tmp_path):
    _, cfg_path = live
    env = {**os.environ, "NO_COLOR": "1"}
    r = subprocess.run([sys.executable, "-m", "lva", "-c", str(cfg_path), "chat", "-w", str(tmp_path), "-p", "hi"],
                       capture_output=True, text=True, timeout=60, env=env)
    assert r.returncode == 0, r.stderr
    assert "hello from tiny" in r.stdout
    assert "thinking..." not in r.stdout and "(thought for" in r.stdout
