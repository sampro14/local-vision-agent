"""Provider adapters and their registry.

Built in: ``openai`` (any OpenAI-compatible endpoint, also used for the
llama.cpp and Colibri servers lva starts) and ``anthropic``. More adapters
come from:

* code: ``register_provider("myapi", MyProvider)`` before loading the config;
* installed packages: an entry point in the ``lva.providers`` group, e.g. in
  the plugin's pyproject.toml::

      [project.entry-points."lva.providers"]
      myapi = "my_package.adapter:MyProvider"

A model then uses it with ``backend: myapi``.
"""
from __future__ import annotations

from importlib.metadata import entry_points

from .anthropic import AnthropicProvider
from .base import ChatResult, Provider, image_part, user_message
from .openai_compat import OpenAICompatible

MANAGED_ADAPTER = "openai"  # llamacpp and colibri servers speak the OpenAI API

_REGISTRY: dict[str, type[Provider]] = {"openai": OpenAICompatible, "anthropic": AnthropicProvider}
_plugins_loaded = False


def register_provider(name: str, cls: type[Provider]) -> None:
    if not (isinstance(cls, type) and issubclass(cls, Provider)):
        raise TypeError(f"{cls!r} is not a lva.providers.Provider subclass")
    _REGISTRY[name] = cls


def _load_plugins() -> None:
    global _plugins_loaded
    if _plugins_loaded:
        return
    _plugins_loaded = True
    for ep in entry_points(group="lva.providers"):
        try:
            register_provider(ep.name, ep.load())
        except Exception as e:  # a broken plugin must not break lva
            print(f"lva: plugin '{ep.name}' failed to load: {e}")


def known_backends() -> set[str]:
    _load_plugins()
    return {"llamacpp", "colibri", *_REGISTRY}


def provider_class(backend: str) -> type[Provider]:
    _load_plugins()
    name = MANAGED_ADAPTER if backend in ("llamacpp", "colibri") else backend
    if name not in _REGISTRY:
        raise KeyError(f"no adapter for backend '{backend}' (have: {', '.join(sorted(_REGISTRY))})")
    return _REGISTRY[name]


__all__ = ["ChatResult", "Provider", "AnthropicProvider", "OpenAICompatible", "register_provider",
           "known_backends", "provider_class", "image_part", "user_message"]
