"""The agent loop: ask the model, run the tools it calls, repeat until it answers.

Two tools are what this project adds on top of the usual file tools:

* ``view_image`` lets any model look at a picture. A vision model (Qwen3-VL)
  gets the image attached to the next message; a text-only model gets a
  description from the model in the ``vision`` role.
* ``ask_model`` hands a question to another model, by default the one in the
  ``reasoner`` role (an RL-distilled model). Only its answer comes back; its
  reasoning stays out of the coder's context.
"""
from __future__ import annotations

import json
from typing import Callable

from .backends import ModelManager
from .config import Config, ModelSpec
from .llm import ChatResult, LLMClient, user_message
from .protocol import ParseError, ToolCall, format_call, parse_tool_calls, system_prompt
from .tools import Tool, ToolError, ToolOutput, Workspace, base_tools

Approver = Callable[[ToolCall], bool]
IMAGE_TOKENS = 800  # rough cost of one image in the context estimate


def _tokens(message: dict) -> int:
    content = message.get("content") or ""
    if isinstance(content, list):
        text = sum(len(p.get("text", "")) for p in content if p.get("type") == "text")
        return text // 3 + IMAGE_TOKENS * sum(p.get("type") == "image_url" for p in content)
    return (len(content) + len(json.dumps(message.get("tool_calls", "")))) // 3


class Agent:
    def __init__(self, cfg: Config, workspace: str, model: str | None = None, *,
                 llm: LLMClient | None = None, manager: ModelManager | None = None,
                 approve: Approver | None = None, on_event: Callable[[dict], None] | None = None,
                 auto_start: bool = True):
        self.cfg = cfg
        self.ws = Workspace(workspace)
        self.llm = llm or LLMClient()
        self.manager = manager or ModelManager(cfg)
        self.approve = approve or (lambda call: False)
        self.emit = on_event or (lambda e: None)
        self.auto_start = auto_start
        self.history: list[dict] = []
        self.cancelled = False
        self.tools: dict[str, Tool] = {t.name: t for t in base_tools(self.ws)}
        self.tools["view_image"] = Tool("view_image", {"path": "image file", "question?": "what to look for"},
                                        "look at an image (screenshot, render, diagram)", False, self._view_image)
        self.tools["ask_model"] = Tool("ask_model", {"prompt": "self-contained question", "model?": "role or model id, default reasoner"},
                                       "ask another model, e.g. the reasoner for a hard plan or bug", False, self._ask_model)
        model = model or cfg.default_model
        if not model:
            raise KeyError("no model: pass one (a configured id or PROVIDER:MODEL) or set default_model")
        self.spec = cfg.model(model)

    # -- models -----------------------------------------------------------
    def ready(self, spec: ModelSpec) -> ModelSpec:
        if self.auto_start and spec.managed:
            if self.manager.ensure(spec, log=lambda m: self.emit({"type": "status", "text": m})):
                self.emit({"type": "status", "text": f"{spec.id} is up"})
        return spec

    def switch(self, model: str) -> ModelSpec:
        self.spec = self.ready(self.cfg.model(model))
        return self.spec

    def clear(self) -> None:
        self.history.clear()

    # -- delegation tools ---------------------------------------------------
    def _view_image(self, path: str, question: str = "Describe this image in detail.") -> ToolOutput | str:
        image = self.ws.image(path)
        if self.spec.vision:
            return ToolOutput(f"{path} is attached below. {question}", images=[image])
        vision = self.cfg.role("vision")
        if not vision:
            raise ToolError("no vision model: set roles.vision in config.yaml")
        answer = self.llm.complete(self.ready(vision), question, images=[image])
        return f"[{vision.id} looked at {path}]\n{answer.content}"

    def _ask_model(self, prompt: str, model: str = "reasoner") -> str:
        spec = self.cfg.role(model) or self.cfg.models.get(model)
        if not spec:
            raise ToolError(f"no model or role named '{model}'")
        self.emit({"type": "status", "text": f"asking {spec.id}..."})
        answer = self.llm.complete(self.ready(spec), prompt)
        return self.ws.cap(f"[{spec.id}]\n{answer.content}")

    # -- the loop -----------------------------------------------------------
    def system(self) -> str:
        lines = [t.line() for t in self.tools.values()]
        note = "Approval is required for write_file, edit_file and run_command."
        return system_prompt(str(self.ws.root), lines, note)

    def messages(self) -> list[dict]:
        self._trim()
        return [{"role": "system", "content": self.system()}, *self.history]

    def run(self, prompt: str, images: list[str] | None = None) -> str:
        self.cancelled = False
        self.ready(self.spec)
        paths = [self.ws.image(p) for p in images or []]
        if paths and not self.spec.vision:
            names = ", ".join(self.ws.rel(p) for p in paths)
            prompt += f"\n(Images attached: {names}. Use view_image to look at them.)"
            paths = []
        self.history.append(user_message(prompt, paths))
        bad_calls = 0
        steps = 0
        while not self.cancelled:
            steps += 1
            if self.cfg.max_steps and steps > self.cfg.max_steps:
                return self._finish(f"(stopped after {self.cfg.max_steps} steps)")
            native = self.spec.native_tools
            schema = [t.openai_schema() for t in self.tools.values()] if native else None
            result: ChatResult = self.llm.chat(self.spec, self.messages(), self.emit, tools=schema)
            if result.reasoning:
                self.emit({"type": "reasoning_done", "chars": len(result.reasoning)})
            try:
                calls = result.tool_calls if native else parse_tool_calls(result.content)
            except ParseError as e:
                bad_calls += 1
                self.history.append({"role": "assistant", "content": result.content})
                if bad_calls > 2:
                    return self._finish(result.content)
                self.history.append({"role": "user", "content": f"That tool call was malformed ({e}). Use the exact <tool_call> format from the system prompt."})
                continue
            bad_calls = 0
            if not calls:
                self.history.append({"role": "assistant", "content": result.content})
                return self._finish(result.content)
            self._record_calls(result.content, calls, native, result.raw)
            for call in calls:
                if self.cancelled:
                    break
                self._respond(call, self._execute(call), native)
        return self._finish("(cancelled)")

    def _finish(self, text: str) -> str:
        self.emit({"type": "answer", "text": text})
        return text

    def _record_calls(self, content: str, calls: list[ToolCall], native: bool, raw: dict | None = None) -> None:
        if native:
            message = {"role": "assistant", "content": content or None, "tool_calls": [
                {"id": c.id or f"call_{i}", "type": "function",
                 "function": {"name": c.name, "arguments": json.dumps(c.args)}} for i, c in enumerate(calls)]}
            if raw:
                message["_raw"] = raw  # the adapter's own form of this turn
            self.history.append(message)
            for i, c in enumerate(calls):
                c.id = c.id or f"call_{i}"
        else:
            # keep the history in the exact XML form, with file bodies shortened
            prose = content.split("<tool_call>")[0].strip()
            body = "\n".join(format_call(c) for c in calls)
            self.history.append({"role": "assistant", "content": f"{prose}\n{body}".strip()})

    def _execute(self, call: ToolCall) -> ToolOutput:
        self.emit({"type": "tool_call", "name": call.name, "args": call.args})
        tool = self.tools.get(call.name)
        if not tool:
            out = ToolOutput(f"error: unknown tool '{call.name}'. Tools: {', '.join(self.tools)}")
        elif tool.gated and not self.approve(call):
            out = ToolOutput(f"denied: the user did not approve {call.name}")
        else:
            try:
                res = tool.fn(**call.args)
                out = res if isinstance(res, ToolOutput) else ToolOutput(str(res))
            except TypeError as e:
                out = ToolOutput(f"error: bad arguments for {call.name}: {e}. Expected {list(tool.params)}")
            except (ToolError, OSError, ValueError) as e:
                out = ToolOutput(f"error: {e}")
            except RuntimeError as e:  # a delegated model failed
                out = ToolOutput(f"error: {e}")
        self.emit({"type": "tool_result", "name": call.name, "text": out.text})
        return out

    def _respond(self, call: ToolCall, out: ToolOutput, native: bool) -> None:
        images = out.images if self.spec.vision else None
        if native:
            self.history.append({"role": "tool", "tool_call_id": call.id, "content": out.text})
            if images:
                self.history.append(user_message(f"Image from {call.name}:", images))
        else:
            text = f"<tool_response name={call.name}>\n{out.text}\n</tool_response>"
            self.history.append(user_message(text, images))

    # -- context budget -----------------------------------------------------
    def _trim(self) -> None:
        """Keep the request within ~70% of the context window."""
        budget = int(self.spec.ctx * 0.7) - len(self.system()) // 3
        # images only matter for the latest look; older ones become a note
        last_image = max((i for i, m in enumerate(self.history) if isinstance(m.get("content"), list)), default=-1)
        for i, m in enumerate(self.history):
            if i != last_image and isinstance(m.get("content"), list):
                text = " ".join(p.get("text", "") for p in m["content"] if p.get("type") == "text")
                m["content"] = text + " [image omitted]"
        total = sum(_tokens(m) for m in self.history)
        # 1) shorten old tool responses
        for m in self.history[:-4]:
            if total <= budget:
                return
            c = m.get("content")
            if isinstance(c, str) and m["role"] in ("user", "tool") and len(c) > 600 and ("<tool_response" in c or m["role"] == "tool"):
                before = _tokens(m)
                m["content"] = c[:300] + "\n...[trimmed]...\n" + c[-200:]
                total -= before - _tokens(m)
        # 2) drop the oldest turns, never splitting a tool call from its result
        while total > budget and len(self.history) > 2:
            dropped = self.history.pop(0)
            total -= _tokens(dropped)
            while self.history and self.history[0]["role"] == "tool":
                total -= _tokens(self.history.pop(0))
