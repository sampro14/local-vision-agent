"""What a provider adapter is.

Inside lva every conversation is kept in the OpenAI chat format: messages with
``role`` and ``content`` (a string, or text and ``image_url`` parts),
assistant ``tool_calls`` and ``tool`` results. An adapter turns that into
its API's request, streams the reply, and hands back a ``ChatResult``.

To add an API that is not OpenAI-compatible, subclass ``Provider`` and
register it (see ``lva.providers.register_provider`` and
examples/custom_provider.py).
"""
from __future__ import annotations

import base64
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx

from ..config import ModelSpec
from ..protocol import ToolCall

Event = dict
OnEvent = Callable[[Event], None]


@dataclass
class ChatResult:
    content: str                     # the answer, reasoning removed
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)  # native tools only
    usage: dict = field(default_factory=dict)
    finish_reason: str | None = None
    # Provider-specific form of this assistant turn, kept on the history
    # message as "_raw" and given back to the same adapter on the next
    # request (Anthropic needs its signed thinking blocks during tool use).
    # Adapters must drop "_raw" keys that are not theirs.
    raw: dict | None = None


class Provider:
    """Base class for adapters. ``name`` is what ``backend:`` refers to."""

    name = "base"

    def __init__(self, transport: httpx.BaseTransport | None = None, timeout: float = 1800):
        self.transport = transport
        self.timeout = timeout

    def client(self) -> httpx.Client:
        return httpx.Client(transport=self.transport, timeout=self.timeout)

    def chat(self, spec: ModelSpec, messages: list[dict], emit: OnEvent,
             tools: list[dict] | None = None) -> ChatResult:
        raise NotImplementedError

    def list_models(self, spec: ModelSpec) -> list[str]:
        """Model ids the endpoint offers, for `lva models PROVIDER`. Optional."""
        return []


def image_part(path: str | Path) -> dict:
    """An image file as an OpenAI image_url content part (data URL)."""
    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def user_message(text: str, images: list[str | Path] | None = None) -> dict:
    if not images:
        return {"role": "user", "content": text}
    return {"role": "user", "content": [{"type": "text", "text": text}, *[image_part(p) for p in images]]}


def sse_lines(response: httpx.Response):
    """(event, data) pairs of a server-sent-events stream."""
    event = None
    for line in response.iter_lines():
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            yield event, line[5:].strip()
        elif not line:
            event = None
