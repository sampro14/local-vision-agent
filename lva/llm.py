"""A small streaming client for OpenAI-compatible /chat/completions.

llama-server, Colibri, vLLM, Ollama and hosted APIs all speak this protocol;
they differ in where reasoning arrives (``reasoning_content``, ``reasoning``,
or inline ``<think>`` tags) and in which extra request fields they accept.
"""
from __future__ import annotations

import base64
import json
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx

from .config import ModelSpec
from .protocol import ToolCall
from .thinking import ThinkStream, split_thinking

Event = dict
OnEvent = Callable[[Event], None]


@dataclass
class ChatResult:
    content: str                     # the answer, reasoning removed
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)  # native tools only
    usage: dict = field(default_factory=dict)
    finish_reason: str | None = None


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


class LLMClient:
    def __init__(self, transport: httpx.BaseTransport | None = None, timeout: float = 1800):
        self.transport = transport
        self.timeout = timeout

    def build_body(self, spec: ModelSpec, messages: list[dict], tools: list[dict] | None) -> dict:
        body: dict = {
            "model": spec.request_model,
            "messages": messages,
            "stream": True,
            "temperature": spec.temperature,
        }
        if spec.max_tokens:
            body["max_tokens"] = spec.max_tokens
        if spec.local:
            # local servers: ask for usage in the stream and set thinking explicitly.
            # Hosted APIs may reject unknown fields, so they get none of this.
            body["stream_options"] = {"include_usage": True}
            body["chat_template_kwargs"] = {"enable_thinking": spec.thinking}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        return body

    def chat(self, spec: ModelSpec, messages: list[dict], on_event: OnEvent | None = None,
             tools: list[dict] | None = None) -> ChatResult:
        emit = on_event or (lambda e: None)
        body = self.build_body(spec, messages, tools)
        headers = {"Authorization": f"Bearer {spec.api_key}", "Content-Type": "application/json"}
        raw_content: list[str] = []
        raw_reasoning: list[str] = []
        native: dict[int, dict] = {}
        usage: dict = {}
        finish = None
        display = ThinkStream()

        with httpx.Client(transport=self.transport, timeout=self.timeout) as client:
            try:
                with client.stream("POST", f"{spec.url}/chat/completions", json=body, headers=headers) as r:
                    if r.status_code != 200:
                        r.read()
                        raise RuntimeError(f"{spec.id}: HTTP {r.status_code}: {r.text[:500]}")
                    for line in r.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        chunk = json.loads(data)
                        if chunk.get("usage"):
                            usage = chunk["usage"]
                        for choice in chunk.get("choices") or []:
                            delta = choice.get("delta") or {}
                            finish = choice.get("finish_reason") or finish
                            r_text = delta.get("reasoning_content") or delta.get("reasoning")
                            if r_text:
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
            except httpx.ConnectError as e:
                raise RuntimeError(f"cannot reach {spec.id} at {spec.url} ({e}). Is it running? Try: lva start {spec.id}") from None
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

    def complete(self, spec: ModelSpec, prompt: str, images: list | None = None, system: str | None = None) -> ChatResult:
        """One-shot question, used by delegation tools."""
        messages = ([{"role": "system", "content": system}] if system else []) + [user_message(prompt, images)]
        return self.chat(spec, messages)
