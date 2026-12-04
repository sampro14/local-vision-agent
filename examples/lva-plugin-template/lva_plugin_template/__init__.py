"""Template for an lva provider plugin, for an API that is not OpenAI-compatible.

(For an OpenAI-compatible API you need no code: add it under `providers:` in
config.yaml.)

This adapter talks to a made-up JSON API:

    POST {base_url}/generate   {"model": ..., "messages": [...]}
    ->  {"text": "...", "thinking": "..."}

Replace `chat` with your API's request and response. After
`pip install -e examples/lva-plugin-template`, a model can use it with
`backend: myapi` in config.yaml.
"""
from __future__ import annotations

from lva.providers import ChatResult, Provider
from lva.thinking import split_thinking


class MyAPIProvider(Provider):
    name = "myapi"

    def chat(self, spec, messages, emit, tools=None) -> ChatResult:
        # `messages` are OpenAI-style. Drop lva's private keys and flatten
        # image parts if your API takes text only.
        plain = [{"role": m["role"], "content": m["content"] if isinstance(m.get("content"), str)
                  else " ".join(p.get("text", "") for p in m.get("content") or [])} for m in messages]
        with self.client() as client:
            r = client.post(f"{spec.url}/generate",
                            json={"model": spec.request_model, "messages": plain, **spec.extra_body},
                            headers={"Authorization": f"Bearer {spec.key}", **spec.extra_headers})
            r.raise_for_status()
            data = r.json()
        # Not streaming: emit the whole answer at once so the CLI shows it.
        inline, text = split_thinking(data.get("text", ""))
        reasoning = data.get("thinking") or inline
        if reasoning:
            emit({"type": "reasoning", "delta": reasoning})
        emit({"type": "content", "delta": text})
        # Tool calls: lva parses the XML contract from `text` itself, so a
        # text-only API needs nothing more (keep native_tools: false).
        return ChatResult(content=text, reasoning=reasoning)
