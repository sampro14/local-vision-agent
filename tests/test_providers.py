import json

import httpx
import pytest

from conftest import sse
from lva.agent import Agent
from lva.backends import ModelManager
from lva.config import load_config
from lva.llm import LLMClient
from lva.presets import guess_thinking, guess_vision
from lva.providers import ChatResult, Provider, register_provider
from lva.providers.anthropic import to_anthropic


class Recorder:
    """A mock transport that records requests and replays scripted bodies."""

    def __init__(self, *bodies):
        self.bodies = list(bodies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, text=self.bodies.pop(0), headers={"content-type": "text/event-stream"})

    def json(self, i: int) -> dict:
        return json.loads(self.requests[i].content)


def agent_for(cfg, ws, model, rec, **kw):
    t = httpx.MockTransport(rec)
    return Agent(cfg, str(ws), model, llm=LLMClient(transport=t), manager=ModelManager(cfg, transport=t),
                 approve=lambda c: True, **kw)


# -- presets and references ---------------------------------------------------
def test_provider_reference_without_config(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cfg = load_config(None)
    spec = cfg.model("openrouter:qwen/qwen3-vl-8b-instruct")
    assert spec.url == "https://openrouter.ai/api/v1" and spec.request_model == "qwen/qwen3-vl-8b-instruct"
    assert spec.vision and not spec.thinking and spec.native_tools and not spec.managed
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        spec.key
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test")
    assert spec.key == "sk-test"


def test_ollama_model_names_keep_their_colon(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://gpu-box:11434/v1")
    spec = load_config(None).model("ollama:qwen3-vl:8b")
    assert spec.request_model == "qwen3-vl:8b" and spec.url == "http://gpu-box:11434/v1"
    assert spec.key == "local" and not spec.native_tools


def test_unknown_reference_lists_providers():
    with pytest.raises(KeyError, match="openrouter"):
        load_config(None).model("nope:model")


@pytest.mark.parametrize("name,vision,thinking", [
    ("qwen/qwen3-vl-8b-instruct", True, False),
    ("qwen3-vl-8b-thinking", True, True),
    ("deepseek-reasoner", False, True),
    ("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", False, True),
    ("o4-mini", False, True),
    ("gpt-4o-mini", True, False),
    ("qwen3-coder-30b-a3b", False, False),
    ("claude-sonnet-4-5", True, False),
])
def test_capability_guesses(name, vision, thinking):
    assert (guess_vision(name), guess_thinking(name)) == (vision, thinking)


def test_dotenv_and_custom_provider(tmp_path, monkeypatch):
    monkeypatch.delenv("CORP_KEY", raising=False)
    (tmp_path / ".env").write_text("CORP_KEY='secret'\n")
    (tmp_path / "config.yaml").write_text("""
providers:
  corp:
    base_url: https://llm.corp.example/v1
    api_key_env: CORP_KEY
    extra_headers: {X-Team: games}
models:
  main: {provider: corp, model_id: corp-vl, temperature: null, extra_body: {top_k: 20}, extra_query: {api-version: "2025-01"}}
""")
    cfg = load_config(tmp_path / "config.yaml")
    rec = Recorder(sse("hello"))
    assert agent_for(cfg, tmp_path, None, rec).run("hi") == "hello"
    req = rec.requests[0]
    body = rec.json(0)
    assert str(req.url) == "https://llm.corp.example/v1/chat/completions?api-version=2025-01"
    assert req.headers["authorization"] == "Bearer secret" and req.headers["x-team"] == "games"
    assert "temperature" not in body and body["top_k"] == 20
    assert "chat_template_kwargs" not in body  # not a server lva runs


def test_config_role_can_be_a_reference(tmp_path):
    (tmp_path / "config.yaml").write_text(
        "roles: {vision: 'dashscope:qwen3-vl-plus'}\nmodels:\n  main: {provider: ollama, model_id: qwen3:8b}\n")
    cfg = load_config(tmp_path / "config.yaml")
    assert cfg.role("vision").url.startswith("https://dashscope") and cfg.role("vision").vision


def test_private_keys_never_reach_openai_compatible_servers(cfg, fake, ws):
    fake.script(9101, sse("ok"))
    agent = Agent(cfg, str(ws), llm=LLMClient(transport=fake.transport),
                  manager=ModelManager(cfg, transport=fake.transport))
    agent.history.append({"role": "assistant", "content": "x", "_raw": {"anthropic": []}})
    agent.run("hi")
    assert all("_raw" not in m for m in fake.requests[0][1]["messages"])


# -- anthropic ----------------------------------------------------------------
def anthropic_stream(*events):
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)


def a_start():
    return {"type": "message_start", "message": {"usage": {"input_tokens": 10}}}


def a_block(i, block, *deltas):
    out = [{"type": "content_block_start", "index": i, "content_block": block}]
    out += [{"type": "content_block_delta", "index": i, "delta": d} for d in deltas]
    return out + [{"type": "content_block_stop", "index": i}]


def a_end(reason):
    return [{"type": "message_delta", "delta": {"stop_reason": reason}, "usage": {"output_tokens": 5}},
            {"type": "message_stop"}]


def test_to_anthropic_conversion():
    system, turns = to_anthropic([
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": [{"type": "text", "text": "look"},
                                     {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}},
            {"id": "t2", "type": "function", "function": {"name": "grep", "arguments": '{"pattern": "x"}'}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "one"},
        {"role": "tool", "tool_call_id": "t2", "content": "two"},
        {"role": "user", "content": "and the image?"},
    ])
    assert system == "be brief"
    assert [t["role"] for t in turns] == ["user", "assistant", "user"]
    assert turns[0]["content"][1]["source"] == {"type": "base64", "media_type": "image/png", "data": "QUJD"}
    assert turns[1]["content"][0] == {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a.py"}}
    assert [b["type"] for b in turns[2]["content"]] == ["tool_result", "tool_result", "text"]


def test_anthropic_tool_loop_with_thinking(tmp_path, monkeypatch, ws):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ak")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    first = anthropic_stream(a_start(),
                             *a_block(0, {"type": "thinking", "thinking": ""},
                                      {"type": "thinking_delta", "thinking": "need the file"},
                                      {"type": "signature_delta", "signature": "SIG"}),
                             *a_block(1, {"type": "tool_use", "id": "tu1", "name": "read_file", "input": {}},
                                      {"type": "input_json_delta", "partial_json": '{"path": '},
                                      {"type": "input_json_delta", "partial_json": '"app.py"}'}),
                             *a_end("tool_use"))
    second = anthropic_stream(a_start(), *a_block(0, {"type": "text", "text": ""},
                                                  {"type": "text_delta", "text": "add() subtracts."}), *a_end("end_turn"))
    rec = Recorder(first, second)
    (tmp_path / "config.yaml").write_text(
        "models:\n  claude: {provider: anthropic, model_id: claude-test, thinking: true, thinking_budget: 2000}\n")
    cfg = load_config(tmp_path / "config.yaml")
    events = []
    agent = agent_for(cfg, ws, None, rec, on_event=events.append)
    assert agent.run("what is wrong with add?") == "add() subtracts."

    req = rec.requests[0]
    assert str(req.url) == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == "ak" and req.headers["anthropic-version"]
    body = rec.json(0)
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 2000} and "temperature" not in body
    assert body["tools"][0]["input_schema"]["type"] == "object" and body["system"]
    # the signed thinking block goes back with the tool call; the result follows
    turns = rec.json(1)["messages"]
    assert turns[1]["content"][0] == {"type": "thinking", "thinking": "need the file", "signature": "SIG"}
    assert turns[1]["content"][1] == {"type": "tool_use", "id": "tu1", "name": "read_file", "input": {"path": "app.py"}}
    assert turns[2]["content"][0]["type"] == "tool_result" and "def add" in turns[2]["content"][0]["content"]
    assert "".join(e["delta"] for e in events if e["type"] == "reasoning") == "need the file"


# -- plugins ------------------------------------------------------------------
class EchoProvider(Provider):
    name = "echo"

    def chat(self, spec, messages, emit, tools=None):
        text = f"echo: {messages[-1]['content']}"
        emit({"type": "content", "delta": text})
        return ChatResult(text)


def test_plugin_adapter(tmp_path, ws):
    register_provider("echo", EchoProvider)
    (tmp_path / "config.yaml").write_text("models:\n  e: {backend: echo, base_url: 'memory://'}\n")
    cfg = load_config(tmp_path / "config.yaml")
    assert Agent(cfg, str(ws)).run("hi") == "echo: hi"
    with pytest.raises(TypeError):
        register_provider("bad", object)


def test_init_writes_a_loadable_config(tmp_path, monkeypatch):
    from lva.cli import main
    monkeypatch.chdir(tmp_path)
    main(["-c", "config.yaml", "init", "-m", "groq:qwen/qwen3-32b", "--vision-model", "gemini:gemini-flash-latest",
          "--reasoner", "deepseek:deepseek-reasoner"])
    cfg = load_config(tmp_path / "config.yaml")
    assert cfg.default_model == "main" and cfg.model("main").provider == "groq"
    assert cfg.role("vision").vision and cfg.role("reasoner").thinking
