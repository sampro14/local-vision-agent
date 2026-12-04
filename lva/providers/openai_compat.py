"""Adapter for OpenAI-compatible /chat/completions.

This one adapter covers llama-server, Colibri, vLLM, Ollama, LM Studio and
most hosted APIs (OpenAI, OpenRouter, Groq, Gemini's compatible endpoint,
DeepSeek, DashScope...). They differ in where reasoning arrives
(``reasoning_content``, ``reasoning``, or inline ``<think>`` tags) and in
which extra request fields they accept.
"""
from __future__ import annotations

import json

import httpx

from ..config import ModelSpec
from ..protocol import ToolCall
from ..thinking import ThinkStream, split_thinking
from .base import ChatResult, Provider, sse_lines


def clean(messages: list[dict]) -> list[dict]:
    """Messages without lva's private keys (``_raw``)."""
    return [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]


class OpenAICompatible(Provider):
    name = "openai"

    def headers(self, spec: ModelSpec) -> dict:
        return {"Authorization": f"Bearer {spec.key}", "Content-Type": "application/json", **spec.extra_headers}

    def build_body(self, spec: ModelSpec, messages: list[dict], tools: list[dict] | None) -> dict:
        body: dict = {"model": spec.request_model, "messages": clean(messages), "stream": True}
        if spec.temperature is not None:
            body["temperature"] = spec.temperature
        if spec.max_tokens:
            body["max_tokens"] = spec.max_tokens
        if spec.managed:
            # servers lva runs: ask for usage in the stream and set thinking
            # explicitly. Other endpoints may reject unknown fields, so they
            # get only what extra_body adds.
            body["stream_options"] = {"include_usage": True}
            body["chat_template_kwargs"] = {"enable_thinking": bool(spec.thinking)}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        body.update(spec.extra_body)
        return body

    def chat(self, spec, messages, emit, tools=None) -> ChatResult:
        body = self.build_body(spec, messages, tools)
        raw_content: list[str] = []
        raw_reasoning: list[str] = []
        native: dict[int, dict] = {}
        usage: dict = {}
        finish = None
        display = ThinkStream()
        url = f"{spec.url}/chat/completions"
        with self.client() as client:
            try:
                with client.stream("POST", url, json=body, headers=self.headers(spec), params=spec.extra_query) as r:
                    if r.status_code != 200:
                        r.read()
                        raise RuntimeError(f"{spec.id}: HTTP {r.status_code}: {r.text[:500]}")
                    for _, data in sse_lines(r):
                        if data == "[DONE]":
                            break
                        chunk = json.loads(data)
                        if chunk.get("error"):
                            raise RuntimeError(f"{spec.id}: {chunk['error']}")
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        for choice in chunk.get("choices") or []:
                            delta = choice.get("delta") or {}
                            finish = choice.get("finish_reason") or finish
                            r_text = delta.get("reasoning_content") or delta.get("reasoning")
                            if isinstance(r_text, str) and r_text:
                                raw_reasoning.append(r_text)
                                emit({"type": "reasoning", "delta": r_text})
                            if delta.get("content"):
                                raw_content.append(delta["content"])
                                for kind, text in display.feed(delta["content"]):
                                    emit({"type": kind, "delta": text})
                            for tc in delta.get("tool_calls") or []:
                                slot = native.setdefault(tc.get("index", 0), {"id": None, "name": "", "args": ""})
                                slot["id"] = tc.get("id") or slot["id"]
                                fn = tc.get("function") or {}
                                slot["name"] += fn.get("name") or ""
                                slot["args"] += fn.get("arguments") or ""
            except httpx.ConnectError:
                hint = f"try: lva start {spec.id}" if spec.managed else "is that server running?"
                raise RuntimeError(f"cannot reach {spec.id} at {spec.url} ({hint})") from None
        for kind, text in display.flush():
            emit({"type": kind, "delta": text})

        inline_reasoning, content = split_thinking("".join(raw_content))
        reasoning = "\n".join(x for x in ("".join(raw_reasoning).strip(), inline_reasoning) if x)
        calls = []
        for slot in native.values():
            try:
                args = json.loads(slot["args"] or "{}")
            except json.JSONDecodeError:
                args = {"_raw": slot["args"]}
            calls.append(ToolCall(slot["name"], {k: v if isinstance(v, str) else json.dumps(v) for k, v in args.items()}, slot["id"]))
        return ChatResult(content, reasoning, calls, usage, finish)

    def list_models(self, spec: ModelSpec) -> list[str]:
        with self.client() as client:
            r = client.get(f"{spec.url}/models", headers=self.headers(spec), params=spec.extra_query)
            r.raise_for_status()
            return sorted(m["id"] for m in r.json().get("data") or [] if m.get("id"))
