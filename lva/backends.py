"""Starting, probing and stopping model servers.

Each local model owns a port. ``ensure()`` reuses a server that already answers
there, and otherwise launches one, writing ``<log_dir>/<id>.log`` and a pidfile
so a later CLI run (or ``lva stop``) can find it again. Servers outlive the
CLI on purpose: loading a large GGUF takes minutes, so it should happen once.
"""
from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass

import httpx

from .config import Config, ModelSpec


def launch_command(cfg: Config, spec: ModelSpec) -> list[str]:
    """The argv that serves ``spec`` on its port."""
    if spec.backend == "llamacpp":
        # -hf downloads the GGUF and, for vision repos, its mmproj as well
        source = ["-m", cfg.resolve(spec.gguf)] if spec.gguf else ["-hf", spec.hf]
        cmd = [
            cfg.llama_server,
            *source,
            "--host", spec.host,
            "--port", str(spec.port),
            "--alias", spec.request_model,
            "-c", str(spec.ctx),
            "--jinja",
            # reasoning arrives in delta.reasoning_content, not in the content
            "--reasoning-format", "deepseek",
        ]
        if spec.mmproj:
            cmd += ["--mmproj", cfg.resolve(spec.mmproj)]
        if not spec.thinking:
            cmd += ["--reasoning-budget", "0"]
        return cmd + list(spec.extra_args)
    if spec.backend == "colibri":
        coli = os.path.join(cfg.resolve(cfg.colibri_dir), "c", "coli")
        cmd = [
            cfg.python, coli, "serve",
            "--model", cfg.resolve(spec.model_dir),
            "--host", spec.host,
            "--port", str(spec.port),
            "--model-id", spec.request_model,
            "--ctx", str(spec.ctx),
        ]
        if not spec.thinking:
            cmd.append("--no-think")
        return cmd + list(spec.extra_args)
    raise ValueError(f"'{spec.id}' ({spec.backend}) is not started locally")


@dataclass
class Status:
    id: str
    backend: str
    url: str
    ready: bool
    managed: bool
    detail: str = ""


class ModelManager:
    def __init__(self, cfg: Config, transport: httpx.BaseTransport | None = None):
        self.cfg = cfg
        self.transport = transport
        cfg.log_dir.mkdir(parents=True, exist_ok=True)

    # -- pidfiles ---------------------------------------------------------
    def _pidfile(self, spec: ModelSpec):
        return self.cfg.log_dir / f"{spec.id}.pid"

    def _pid(self, spec: ModelSpec) -> int | None:
        try:
            pid = int(self._pidfile(spec).read_text().strip())
            os.kill(pid, 0)
            return pid
        except (OSError, ValueError):
            return None

    # -- probing ----------------------------------------------------------
    def probe(self, spec: ModelSpec, timeout: float = 1.5) -> tuple[bool, str]:
        """(ready, detail). A port that serves a *different* model is not ready."""
        if not spec.managed:
            return True, "external"
        try:
            with httpx.Client(transport=self.transport, timeout=timeout) as client:
                r = client.get(f"{spec.url}/models", headers={"Authorization": f"Bearer {spec.key}"})
        except httpx.ConnectError:
            return False, "down"
        except httpx.HTTPError as e:
            return False, type(e).__name__
        if r.status_code == 503:
            return False, "loading"
        if r.status_code != 200:
            return False, f"HTTP {r.status_code}"
        ids = [m.get("id") for m in (r.json().get("data") or [])]
        if ids and spec.request_model not in ids:
            return False, f"port {spec.port} serves {ids}, not {spec.request_model}"
        return True, "ready"

    def status(self) -> list[Status]:
        out = []
        for spec in self.cfg.models.values():
            ready, detail = self.probe(spec)
            out.append(Status(spec.id, spec.backend, spec.url, ready, bool(self._pid(spec)), detail))
        return out

    # -- lifecycle --------------------------------------------------------
    def ensure(self, spec: ModelSpec, log=print) -> bool:
        """Make ``spec`` answer. Returns True if this call started it."""
        ready, detail = self.probe(spec)
        if ready:
            return False
        if detail.startswith("port "):
            raise RuntimeError(detail)
        if not self._pid(spec):
            self._evict(keep=spec)
            cmd = launch_command(self.cfg, spec)
            logfile = open(self.cfg.log_dir / f"{spec.id}.log", "ab")
            log(f"starting {spec.id}: {' '.join(cmd)}")
            proc = subprocess.Popen(cmd, stdout=logfile, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True)
            self._pidfile(spec).write_text(str(proc.pid))
        deadline = time.monotonic() + spec.start_timeout
        while time.monotonic() < deadline:
            if not self._pid(spec):
                raise RuntimeError(f"{spec.id} exited while starting; see {self.cfg.log_dir / (spec.id + '.log')}")
            if self.probe(spec)[0]:
                return True
            time.sleep(1.0)
        raise TimeoutError(f"{spec.id} not ready after {spec.start_timeout}s")

    def stop(self, spec: ModelSpec) -> bool:
        pid = self._pid(spec)
        self._pidfile(spec).unlink(missing_ok=True)
        if not pid:
            return False
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            return False
        return True

    def _evict(self, keep: ModelSpec) -> None:
        """Stop the oldest servers this tool started, so at most keep_running stay up."""
        running = [s for s in self.cfg.models.values() if s.id != keep.id and self._pid(s)]
        running.sort(key=lambda s: self._pidfile(s).stat().st_mtime)
        while running and len(running) >= max(self.cfg.keep_running, 1):
            self.stop(running.pop(0))
