import json
from pathlib import Path

import httpx
import pytest

from lva.config import load_config

CONFIG = """
default_model: coder
roles: {vision: vl, reasoner: r1}
models:
  coder: {backend: llamacpp, gguf: coder.gguf, port: 9101}
  vl: {backend: llamacpp, gguf: vl.gguf, mmproj: mm.gguf, port: 9102, vision: true}
  r1: {backend: llamacpp, hf: "org/r1:Q4_K_M", port: 9103, thinking: true}
  cloud: {backend: openai, base_url: "https://api.example.com/v1", api_key: k, native_tools: true}
"""


def sse(*chunks, reasoning=None):
    """A streamed /chat/completions reply made of content deltas."""
    lines = []
    for r in reasoning or []:
        lines.append({"choices": [{"delta": {"reasoning_content": r}}]})
    for c in chunks:
        lines.append({"choices": [{"delta": {"content": c}}]})
    lines.append({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"total_tokens": 5}})
    return "".join(f"data: {json.dumps(x)}\n\n" for x in lines) + "data: [DONE]\n\n"


class FakeServers:
    """Scripted OpenAI-compatible servers, keyed by port (or host for hosted APIs)."""

    def __init__(self):
        self.replies: dict[str, list[str]] = {}
        self.requests: list[tuple[str, dict]] = []
        self.served = {"9101": "coder", "9102": "vl", "9103": "r1"}  # port -> model id

    def script(self, key, *bodies):
        self.replies.setdefault(str(key), []).extend(bodies)

    def handler(self, request: httpx.Request) -> httpx.Response:
        key = str(request.url.port or request.url.host)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": self.served.get(key, "any")}]})
        body = json.loads(request.content)
        self.requests.append((key, body))
        queue = self.replies.get(key) or []
        if not queue:
            return httpx.Response(500, text=f"no scripted reply for {key}")
        return httpx.Response(200, text=queue.pop(0), headers={"content-type": "text/event-stream"})

    @property
    def transport(self):
        return httpx.MockTransport(self.handler)


@pytest.fixture
def cfg(tmp_path: Path):
    p = tmp_path / "config.yaml"
    p.write_text(CONFIG)
    return load_config(p)


@pytest.fixture
def fake():
    return FakeServers()


@pytest.fixture
def ws(tmp_path: Path):
    d = tmp_path / "ws"
    d.mkdir()
    (d / "app.py").write_text("def add(a, b):\n    return a - b\n")
    # a 1x1 PNG
    (d / "shot.png").write_bytes(bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
        "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"))
    return d
