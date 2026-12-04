"""The tool-call contract between the agent and a model.

Local models on slow hardware pay for every prompt token, so tools are
described in one line each and the model answers with Qwen's XML form:

    <tool_call>
    <function=read_file>
    <parameter=path>src/app.py</parameter>
    </function>
    </tool_call>

The parser also accepts the JSON form that Hermes-style and R1-distilled
models tend to produce: ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    name: str
    args: dict[str, str] = field(default_factory=dict)
    id: str | None = None  # set for native OpenAI tool calls


class ParseError(ValueError):
    pass


_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_FUNC = re.compile(r"<function=([\w.-]+)>(.*?)(?:</function>|$)", re.S)
_PARAM = re.compile(r"<parameter=([\w.-]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", re.S)


def _trim(value: str) -> str:
    # one newline after the opening tag and before the closing tag is layout
    if value.startswith("\n"):
        value = value[1:]
    if value.endswith("\n"):
        value = value[:-1]
    return value


def parse_tool_calls(text: str) -> list[ToolCall]:
    """Tool calls in an answer (reasoning already removed). Raises ParseError
    when the text clearly tries to call a tool but the call is unreadable."""
    calls: list[ToolCall] = []
    blocks = [m.group(1) for m in _BLOCK.finditer(text)]
    if not blocks and "<function=" in text:
        blocks = [text]  # some models drop the <tool_call> wrapper
    for block in blocks:
        body = block.strip()
        if body.startswith("{"):
            try:
                obj = json.loads(body)
            except json.JSONDecodeError as e:
                raise ParseError(f"tool_call JSON is invalid: {e}") from None
            args = obj.get("arguments") or obj.get("parameters") or {}
            if isinstance(args, str):
                args = json.loads(args)
            if not obj.get("name"):
                raise ParseError("tool_call JSON has no 'name'")
            calls.append(ToolCall(obj["name"], {k: _stringify(v) for k, v in args.items()}))
            continue
        funcs = list(_FUNC.finditer(body))
        if not funcs:
            raise ParseError("<tool_call> without <function=NAME>")
        for f in funcs:
            params = {m.group(1): _trim(m.group(2)) for m in _PARAM.finditer(f.group(2))}
            calls.append(ToolCall(f.group(1), params))
    return calls


def _stringify(v) -> str:
    return v if isinstance(v, str) else json.dumps(v)


def strip_tool_calls(text: str) -> str:
    return _BLOCK.sub("", text).strip()


def format_call(call: ToolCall, max_value: int = 400) -> str:
    """A call as XML for the history; long values (file bodies) are shortened."""
    parts = []
    for k, v in call.args.items():
        if len(v) > max_value:
            v = v[:max_value] + f"\n...[{len(v) - max_value} more chars]"
        parts.append(f"<parameter={k}>\n{v}\n</parameter>")
    return f"<tool_call>\n<function={call.name}>\n" + "\n".join(parts) + "\n</function>\n</tool_call>"


SYSTEM_TEMPLATE = """You are a coding agent working in the folder {workspace}. All paths are relative to it.
Use tools to inspect and change files; never guess file contents.

TOOLS (name(params): purpose)
{tools}

To call a tool, reply with exactly:
<tool_call>
<function=NAME>
<parameter=PARAM>
VALUE
</parameter>
</function>
</tool_call>
You may make several calls in one reply. Results come back as <tool_response>.
When the task is done, reply with a short answer and no tool call. Be brief."""


def system_prompt(workspace: str, tool_lines: list[str], extra: str = "") -> str:
    text = SYSTEM_TEMPLATE.format(workspace=workspace, tools="\n".join(tool_lines))
    return text + ("\n" + extra if extra else "")
