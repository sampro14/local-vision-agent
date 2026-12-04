"""Adapter for Anthropic's Messages API (Claude), with tools, images and
extended thinking.

The history is converted from lva's OpenAI form on every request:
system messages become ``system``, ``image_url`` parts become image blocks,
assistant ``tool_calls`` become ``tool_use`` blocks and ``tool`` results
become ``tool_result`` blocks in a user turn. Consecutive turns of one role
are merged, since the API wants them to alternate.

With thinking on, a tool-using turn must be sent back with its signed
thinking blocks, so the adapter returns the turn's blocks in
``ChatResult.raw`` and reuses them when they come back as ``_raw``.
"""
from __future__ import annotations

import json

import httpx

from ..config import ModelSpec
from ..protocol import ToolCall
from ..thinking import split_thinking
from .base import ChatResult, Provider, sse_lines

API_VERSION = "2023-06-01"


def _image_block(url: str) -> dict:
    if url.startswith("data:"):
        meta, _, data = url.partition(",")
        media = meta[5:].split(";")[0] or "image/png"
        return {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}
    return {"type": "image", "source": {"type": "url", "url": url}}


def _blocks(content) -> list[dict]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content.strip() else []
    out = []
    for part in content:
        if part.get("type") == "text" and part.get("text", "").strip():
            out.append({"type": "text", "text": part["text"]})
        elif part.get("type") == "image_url":
            out.append(_image_block(part["image_url"]["url"]))
    return out


def to_anthropic(messages: list[dict]) -> tuple[str, list[dict]]:
    """(system, messages) in the Messages API form."""
    system: list[str] = []
    turns: list[dict] = []
    for m in messages:
        role = m["role"]
        if role == "system":
            system.append(m["content"] if isinstance(m["content"], str) else "")
            continue
        if role == "tool":
            role, blocks = "user", [{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m.get("content") or ""}]
        elif role == "assistant":
            raw = (m.get("_raw") or {}).get("anthropic")
            if raw:
                blocks = raw
            else:
                blocks = _blocks(m.get("content"))
                for tc in m.get("tool_calls") or []:
                    blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"],
                                   "input": json.loads(tc["function"]["arguments"] or "{}")})
        else:
            blocks = _blocks(m.get("content"))
        if not blocks:
            continue
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"].extend(blocks)
        else:
            turns.append({"role": role, "content": list(blocks)})
    return "\n\n".join(s for s in system if s), turns


def to_anthropic_tools(tools: list[dict]) -> list[dict]:
    return [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
             "input_schema": t["function"]["parameters"]} for t in tools]


def _api(spec: ModelSpec) -> str:
    # accept both ".../v1" and the SDK's ANTHROPIC_BASE_URL form without it
    return spec.url if spec.url.endswith("/v1") else spec.url + "/v1"


class AnthropicProvider(Provider):
    name = "anthropic"

    def headers(self, spec: ModelSpec) -> dict:
        return {"x-api-key": spec.key, "anthropic-version": API_VERSION,
                "content-type": "application/json", **spec.extra_headers}

    def build_body(self, spec: ModelSpec, messages: list[dict], tools: list[dict] | None) -> dict:
        system, turns = to_anthropic(messages)
        body: dict = {"model": spec.request_model, "messages": turns, "stream": True,
                      "max_tokens": spec.max_tokens or 8192}
        if system:
            body["system"] = system
        if spec.thinking:
            body["thinking"] = {"type": "enabled", "budget_tokens": spec.thinking_budget}
            body["max_tokens"] = max(body["max_tokens"], spec.thinking_budget + 2048)
        elif spec.temperature is not None:
            body["temperature"] = spec.temperature  # not allowed together with thinking
        if tools:
            body["tools"] = to_anthropic_tools(tools)
        body.update(spec.extra_body)
        return body

    def chat(self, spec, messages, emit, tools=None) -> ChatResult:
        body = self.build_body(spec, messages, tools)
        blocks: dict[int, dict] = {}
        usage: dict = {}
        finish = None
        with self.client() as client:
            try:
                with client.stream("POST", f"{_api(spec)}/messages", json=body, headers=self.headers(spec),
                                   params=spec.extra_query) as r:
                    if r.status_code != 200:
                        r.read()
                        raise RuntimeError(f"{spec.id}: HTTP {r.status_code}: {r.text[:500]}")
                    for _, data in sse_lines(r):
                        ev = json.loads(data)
                        kind = ev.get("type")
                        if kind == "error":
                            raise RuntimeError(f"{spec.id}: {ev.get('error')}")
                        if kind == "message_start":
                            usage.update(ev["message"].get("usage") or {})
                        elif kind == "content_block_start":
                            block = dict(ev["content_block"])
                            if block["type"] == "tool_use":
                                block["_json"] = ""
                            blocks[ev["index"]] = block
                        elif kind == "content_block_delta":
                            block, d = blocks[ev["index"]], ev["delta"]
                            if d["type"] == "text_delta":
                                block["text"] = block.get("text", "") + d["text"]
                                emit({"type": "content", "delta": d["text"]})
                            elif d["type"] == "thinking_delta":
                                block["thinking"] = block.get("thinking", "") + d["thinking"]
                                emit({"type": "reasoning", "delta": d["thinking"]})
                            elif d["type"] == "signature_delta":
                                block["signature"] = block.get("signature", "") + d["signature"]
                            elif d["type"] == "input_json_delta":
                                block["_json"] += d["partial_json"]
                        elif kind == "message_delta":
                            finish = (ev.get("delta") or {}).get("stop_reason") or finish
                            usage.update(ev.get("usage") or {})
            except httpx.ConnectError:
                raise RuntimeError(f"cannot reach {spec.id} at {spec.url}") from None

        ordered = [blocks[i] for i in sorted(blocks)]
        calls, reasoning, text = [], [], []
        for b in ordered:
            if b["type"] == "tool_use":
                b["input"] = json.loads(b.pop("_json") or "{}") if "_json" in b else b.get("input", {})
                calls.append(ToolCall(b["name"], {k: v if isinstance(v, str) else json.dumps(v)
                                                  for k, v in b["input"].items()}, b["id"]))
            elif b["type"] == "thinking":
                reasoning.append(b.get("thinking", ""))
            elif b["type"] == "text":
                text.append(b.get("text", ""))
        inline, content = split_thinking("".join(text))
        return ChatResult(content, "\n".join(x for x in [*reasoning, inline] if x), calls, usage, finish,
                          raw={"anthropic": ordered} if spec.thinking and calls else None)

    def list_models(self, spec: ModelSpec) -> list[str]:
        with self.client() as client:
            r = client.get(f"{_api(spec)}/models", headers=self.headers(spec), params={"limit": 100})
            r.raise_for_status()
            return sorted(m["id"] for m in r.json().get("data") or [])
