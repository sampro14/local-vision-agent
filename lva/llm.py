"""One entry point for talking to any model: picks the adapter from the
model's backend and keeps one adapter instance per backend."""
from __future__ import annotations

import httpx

from .config import ModelSpec
from .providers import ChatResult, Provider, image_part, provider_class, user_message
from .providers.base import OnEvent

__all__ = ["LLMClient", "ChatResult", "image_part", "user_message"]


class LLMClient:
    def __init__(self, transport: httpx.BaseTransport | None = None, timeout: float = 1800):
        self.transport = transport
        self.timeout = timeout
        self._adapters: dict[type, Provider] = {}

    def adapter(self, spec: ModelSpec) -> Provider:
        cls = provider_class(spec.backend)
        if cls not in self._adapters:
            self._adapters[cls] = cls(transport=self.transport, timeout=self.timeout)
        return self._adapters[cls]

    def chat(self, spec: ModelSpec, messages: list[dict], on_event: OnEvent | None = None,
             tools: list[dict] | None = None) -> ChatResult:
        return self.adapter(spec).chat(spec, messages, on_event or (lambda e: None), tools)

    def complete(self, spec: ModelSpec, prompt: str, images: list | None = None, system: str | None = None) -> ChatResult:
        """One-shot question, used by delegation tools."""
        messages = ([{"role": "system", "content": system}] if system else []) + [user_message(prompt, images)]
        return self.chat(spec, messages)

    def list_models(self, spec: ModelSpec) -> list[str]:
        return self.adapter(spec).list_models(spec)
