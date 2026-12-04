"""Configuration: which models exist, how to reach them, and who does what.

A model can come from three places:

* an entry under ``models:`` in config.yaml (full control);
* a ``provider:model`` reference such as ``openrouter:qwen/qwen3-vl-8b-instruct``
  or ``ollama:qwen3-vl:8b``, made on the fly from a preset; this works with
  no config file at all;
* a provider of your own under ``providers:`` (any OpenAI-compatible URL) or a
  plugin adapter, then referenced the same way.

Each model is a ``ModelSpec``. ``backend`` says how it is reached:
``llamacpp`` and ``colibri`` are servers lva starts on a port; ``openai`` and
``anthropic`` are adapters for servers that already run somewhere; plugins
can add more adapters.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from .presets import BUILTIN, Preset, base_url_for, guess_thinking, guess_vision, load_dotenv

MANAGED = ("llamacpp", "colibri")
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
    provider: str | None = None      # the preset this entry was built from
    port: int | None = None
    host: str = "127.0.0.1"
    model_id: str | None = None      # the "model" field sent to the server
    gguf: str | None = None          # llamacpp: weights file
    hf: str | None = None            # llamacpp: "org/repo:QUANT", downloaded by llama-server
    mmproj: str | None = None        # llamacpp: vision projector
    model_dir: str | None = None     # colibri: imported model directory
    base_url: str | None = None
    api_key: str | None = None       # prefer api_key_env: keeps the secret out of the file
    api_key_env: str | None = None
    key_required: bool = False
    ctx: int = 8192
    temperature: float | None = 0.2  # null: don't send one (some reasoning APIs reject it)
    max_tokens: int | None = None
    vision: bool | None = None       # None: guessed from the model name
    thinking: bool | None = None     # None: guessed from the model name
    thinking_budget: int = 4096      # anthropic: extended-thinking token budget
    native_tools: bool = False       # send the OpenAI `tools` array instead of the XML contract
    extra_headers: dict = field(default_factory=dict)
    extra_body: dict = field(default_factory=dict)
    extra_query: dict = field(default_factory=dict)
    start_timeout: int = 600
    extra_args: list[str] = field(default_factory=list)

    @property
    def managed(self) -> bool:
        """lva starts and stops this server itself."""
        return self.backend in MANAGED

    @property
    def url(self) -> str:
        if self.base_url:
            return self.base_url.rstrip("/")
        return f"http://{self.host}:{self.port}/v1"

    @property
    def request_model(self) -> str:
        return self.model_id or self.id

    @property
    def key(self) -> str:
        if self.api_key:
            return self.api_key
        if self.api_key_env and os.environ.get(self.api_key_env):
            return os.environ[self.api_key_env]
        if self.key_required:
            raise RuntimeError(f"{self.id} needs an API key: set {self.api_key_env or 'api_key'} "
                               "(export it, or put it in a .env file next to config.yaml)")
        return "local"


SPEC_KEYS = {f.name for f in fields(ModelSpec)} - {"id"}
PRESET_KEYS = {f.name for f in fields(Preset)} - {"name"}


@dataclass
class Config:
    models: dict[str, ModelSpec] = field(default_factory=dict)
    default_model: str | None = None
    roles: dict[str, str] = field(default_factory=dict)
    providers: dict[str, Preset] = field(default_factory=lambda: dict(BUILTIN))
    keep_running: int = 2
    max_steps: int = 40
    llama_server: str = "llama-server"
    colibri_dir: str = "colibri"
    python: str = "python3"
    log_dir: Path = Path("logs")
    root: Path = field(default_factory=Path.cwd)
    path: Path | None = None

    def model(self, ref: str) -> ModelSpec:
        """A configured model id, or a ``provider:model`` reference."""
        if ref in self.models:
            return self.models[ref]
        provider, sep, model = ref.partition(":")
        if sep and provider in self.providers and model:
            spec = self.from_preset(ref, self.providers[provider], {"model_id": model})
            self.models[ref] = spec
            return spec
        known = ", ".join(self.models) or "none"
        raise KeyError(f"unknown model '{ref}'. Configured: {known}. "
                       f"Or use PROVIDER:MODEL with one of: {', '.join(self.providers)}")

    def role(self, role: str) -> ModelSpec | None:
        target = self.roles.get(role)
        return self.model(target) if target else None

    def resolve(self, path: str | None) -> str | None:
        """Paths in the config are relative to the config file."""
        if not path:
            return path
        p = Path(path).expanduser()
        return str(p if p.is_absolute() else (self.root / p).resolve())

    def from_preset(self, model_id: str, preset: Preset, raw: dict[str, Any]) -> ModelSpec:
        base = {
            "backend": preset.backend, "provider": preset.name, "base_url": base_url_for(preset),
            "api_key_env": preset.api_key_env, "key_required": preset.key_required,
            "native_tools": preset.native_tools, "extra_headers": dict(preset.extra_headers),
            "extra_body": dict(preset.extra_body), "extra_query": dict(preset.extra_query), "ctx": 32768,
        }
        return build_spec(model_id, {**base, **raw})


def build_spec(model_id: str, raw: dict[str, Any]) -> ModelSpec:
    from .providers import known_backends

    raw = dict(raw)
    unknown = set(raw) - SPEC_KEYS
    if unknown:
        raise ValueError(f"model '{model_id}': unknown keys {sorted(unknown)}")
    backend = raw.get("backend")
    if backend not in known_backends():
        raise ValueError(f"model '{model_id}': backend must be one of {sorted(known_backends())}, got {backend!r}")
    spec = ModelSpec(id=model_id, **raw)
    name = spec.model_id or spec.hf or spec.gguf or model_id
    if spec.vision is None:
        spec.vision = bool(spec.mmproj) or guess_vision(name)
    if spec.thinking is None:
        spec.thinking = guess_thinking(name)
    if spec.managed and not spec.port:
        raise ValueError(f"model '{model_id}': {backend} needs a port")
    if backend == "llamacpp" and not (spec.gguf or spec.hf):
        raise ValueError(f"model '{model_id}': llamacpp needs 'gguf' (a file) or 'hf' (org/repo:QUANT)")
    if backend == "colibri" and not spec.model_dir:
        raise ValueError(f"model '{model_id}': colibri needs 'model_dir'")
    if not spec.managed and not spec.base_url:
        raise ValueError(f"model '{model_id}': {backend} needs 'base_url' (or 'provider')")
    return spec


def _preset(name: str, raw: dict[str, Any]) -> Preset:
    unknown = set(raw) - PRESET_KEYS
    if unknown:
        raise ValueError(f"provider '{name}': unknown keys {sorted(unknown)}")
    if not raw.get("base_url"):
        raise ValueError(f"provider '{name}': needs base_url")
    raw.setdefault("key_required", bool(raw.get("api_key_env")))
    return Preset(name=name, **raw)


def load_config(path: str | os.PathLike | None = "config.yaml") -> Config:
    """Load config.yaml. With no file, return an empty config: models then come
    from ``provider:model`` references alone."""
    p = Path(path).resolve() if path else None
    if not p or not p.is_file():
        load_dotenv(Path.cwd())
        cfg = Config()
        cfg.log_dir = Path.home() / ".cache" / "lva" / "logs"
        return cfg
    load_dotenv(p.parent, Path.cwd())
    raw = expand_env(yaml.safe_load(p.read_text()) or {})
    cfg = Config(root=p.parent, path=p)
    for name, preset in (raw.get("providers") or {}).items():
        cfg.providers[name] = _preset(name, dict(preset or {}))
    for mid, m in (raw.get("models") or {}).items():
        m = dict(m or {})
        provider = m.pop("provider", None)
        if provider:
            if provider not in cfg.providers:
                raise ValueError(f"model '{mid}': unknown provider '{provider}'")
            cfg.models[mid] = cfg.from_preset(mid, cfg.providers[provider], m)
        else:
            cfg.models[mid] = build_spec(mid, m)
    cfg.default_model = raw.get("default_model") or next(iter(cfg.models), None)
    cfg.roles = dict(raw.get("roles") or {})
    for ref in [cfg.default_model, *cfg.roles.values()]:
        if ref:
            try:
                cfg.model(ref)
            except KeyError as e:
                raise ValueError(f"{p.name}: {e.args[0]}") from None
    cfg.keep_running = int(raw.get("keep_running", 2))
    cfg.max_steps = int(raw.get("max_steps", 40))
    cfg.llama_server = os.environ.get("LVA_LLAMA_SERVER") or raw.get("llama_server", "llama-server")
    cfg.colibri_dir = raw.get("colibri_dir", "colibri")
    cfg.python = raw.get("python", "python3")
    cfg.log_dir = Path(cfg.resolve(raw.get("log_dir", "logs")))
    return cfg
