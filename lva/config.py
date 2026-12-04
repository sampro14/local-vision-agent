"""Configuration: one YAML file describing the models and how to run them.

Every model is a ``ModelSpec``. A spec names a *backend* (how the server is
started) and a *port* (where it answers an OpenAI-compatible API). Roles map
jobs such as ``vision`` or ``reasoner`` to a model id, so tools can delegate
without knowing which model is behind them.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

BACKENDS = ("llamacpp", "colibri", "openai")
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand_env(value: Any) -> Any:
    """Expand ``${VAR}`` and ``${VAR:-default}`` in every string of a YAML tree."""
    if isinstance(value, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), value)
    if isinstance(value, list):
        return [expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: expand_env(v) for k, v in value.items()}
    return value


@dataclass
class ModelSpec:
    id: str
    backend: str
    port: int | None = None
    host: str = "127.0.0.1"
    model_id: str | None = None      # the "model" field sent to the server
    gguf: str | None = None          # llamacpp: weights file
    hf: str | None = None            # llamacpp: "org/repo:QUANT", downloaded by llama-server
    mmproj: str | None = None        # llamacpp: vision projector
    model_dir: str | None = None     # colibri: imported model directory
    base_url: str | None = None      # openai: hosted endpoint
    api_key: str = "local"
    ctx: int = 8192
    temperature: float = 0.2
    max_tokens: int | None = None
    vision: bool = False             # accepts image_url content
    thinking: bool = False           # allowed to think; reasoning is never kept in history
    native_tools: bool = False       # send the OpenAI `tools` array instead of the XML contract
    start_timeout: int = 600
    extra_args: list[str] = field(default_factory=list)

    @property
    def local(self) -> bool:
        return self.backend != "openai"

    @property
    def url(self) -> str:
        if self.base_url:
            return self.base_url.rstrip("/")
        return f"http://{self.host}:{self.port}/v1"

    @property
    def request_model(self) -> str:
        return self.model_id or self.id


@dataclass
class Config:
    models: dict[str, ModelSpec]
    default_model: str
    roles: dict[str, str] = field(default_factory=dict)
    keep_running: int = 2
    max_steps: int = 40
    llama_server: str = "llama-server"
    colibri_dir: str = "colibri"
    python: str = "python3"
    log_dir: Path = Path("logs")
    root: Path = Path(".")

    def model(self, model_id: str) -> ModelSpec:
        if model_id not in self.models:
            raise KeyError(f"unknown model '{model_id}' (known: {', '.join(self.models)})")
        return self.models[model_id]

    def role(self, role: str) -> ModelSpec | None:
        target = self.roles.get(role)
        return self.models.get(target) if target else None

    def resolve(self, path: str | None) -> str | None:
        """Paths in the config are relative to the config file."""
        if not path:
            return path
        p = Path(path).expanduser()
        return str(p if p.is_absolute() else (self.root / p).resolve())


def _spec(model_id: str, raw: dict[str, Any]) -> ModelSpec:
    raw = dict(raw)
    backend = raw.pop("backend", None)
    if backend not in BACKENDS:
        raise ValueError(f"model '{model_id}': backend must be one of {BACKENDS}, got {backend!r}")
    known = set(ModelSpec.__dataclass_fields__) - {"id", "backend"}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"model '{model_id}': unknown keys {sorted(unknown)}")
    spec = ModelSpec(id=model_id, backend=backend, **raw)
    if spec.local and not spec.port:
        raise ValueError(f"model '{model_id}': a local backend needs a port")
    if backend == "llamacpp" and not (spec.gguf or spec.hf):
        raise ValueError(f"model '{model_id}': llamacpp needs 'gguf' (a file) or 'hf' (org/repo:QUANT)")
    if backend == "colibri" and not spec.model_dir:
        raise ValueError(f"model '{model_id}': colibri needs 'model_dir'")
    if backend == "openai" and not spec.base_url:
        raise ValueError(f"model '{model_id}': openai needs 'base_url'")
    return spec


def load_config(path: str | os.PathLike = "config.yaml") -> Config:
    path = Path(path).resolve()
    raw = expand_env(yaml.safe_load(path.read_text()) or {})
    models = {mid: _spec(mid, m or {}) for mid, m in (raw.get("models") or {}).items()}
    if not models:
        raise ValueError(f"{path}: no models configured")
    default = raw.get("default_model") or next(iter(models))
    if default not in models:
        raise ValueError(f"default_model '{default}' is not a configured model")
    roles = raw.get("roles") or {}
    for role, target in roles.items():
        if target not in models:
            raise ValueError(f"role '{role}' points at unknown model '{target}'")
    cfg = Config(
        models=models,
        default_model=default,
        roles=roles,
        keep_running=int(raw.get("keep_running", 2)),
        max_steps=int(raw.get("max_steps", 40)),
        llama_server=os.environ.get("LVA_LLAMA_SERVER") or raw.get("llama_server", "llama-server"),
        colibri_dir=raw.get("colibri_dir", "colibri"),
        python=raw.get("python", "python3"),
        root=path.parent,
    )
    cfg.log_dir = Path(cfg.resolve(raw.get("log_dir", "logs")))
    return cfg
