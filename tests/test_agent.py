import json

from fastapi.testclient import TestClient

from conftest import sse
from lva.agent import Agent
from lva.backends import ModelManager
from lva.llm import LLMClient
from lva.server import create_app


def make_agent(cfg, fake, ws, model=None, approve=True, events=None):
    return Agent(cfg, str(ws), model, llm=LLMClient(transport=fake.transport),
                 manager=ModelManager(cfg, transport=fake.transport),
                 approve=lambda call: approve, on_event=(events.append if events is not None else None))


EDIT = ("<tool_call>\n<function=edit_file>\n<parameter=path>app.py</parameter>\n"
        "<parameter=old>a - b</parameter>\n<parameter=new>a + b</parameter>\n</function>\n</tool_call>")


def test_tool_loop_edits_file(cfg, fake, ws):
    fake.script(9101, sse("I'll fix it.\n", EDIT), sse("Fixed: add now returns a + b."))
    agent = make_agent(cfg, fake, ws)
    assert agent.run("fix add()") == "Fixed: add now returns a + b."
    assert "a + b" in (ws / "app.py").read_text()
    second = fake.requests[1][1]["messages"]
    assert second[-1]["content"].startswith("<tool_response name=edit_file>\nedited app.py")
    # local servers get thinking switched off explicitly
    assert fake.requests[0][1]["chat_template_kwargs"] == {"enable_thinking": False}


def test_denied_without_approval(cfg, fake, ws):
    fake.script(9101, sse(EDIT), sse("ok"))
    make_agent(cfg, fake, ws, approve=False).run("fix")
    assert "a - b" in (ws / "app.py").read_text()
    assert "denied" in fake.requests[1][1]["messages"][-1]["content"]


def test_reasoning_model_thinking_never_reaches_history(cfg, fake, ws):
    # the call inside <think> must not run; the answer after it is final
    fake.script(9103, sse("Hmm, maybe <tool_call><function=run_command><parameter=command>rm -rf x"
                          "</parameter></function></tool_call>\n</think>\n\nUse a + b."))
    events = []
    agent = make_agent(cfg, fake, ws, model="r1", events=events)
    assert agent.run("how to fix add?") == "Use a + b."
    assert agent.history[-1] == {"role": "assistant", "content": "Use a + b."}
    assert not any(e["type"] == "tool_call" for e in events)
    assert fake.requests[0][1]["chat_template_kwargs"] == {"enable_thinking": True}


def test_separate_reasoning_channel(cfg, fake, ws):
    fake.script(9103, sse("Answer.", reasoning=["step 1 ", "step 2"]))
    events = []
    make_agent(cfg, fake, ws, model="r1", events=events).run("q")
    assert "".join(e["delta"] for e in events if e["type"] == "reasoning") == "step 1 step 2"


def test_view_image_delegates_to_vision_model(cfg, fake, ws):
    fake.script(9101, sse("<tool_call><function=view_image><parameter=path>shot.png</parameter></function></tool_call>"),
                sse("The screenshot shows a red error."))
    fake.script(9102, sse("A red error banner."))
    agent = make_agent(cfg, fake, ws)
    agent.run("what does shot.png show?")
    port, body = fake.requests[1]
    assert port == "9102"
    parts = body["messages"][-1]["content"]
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "A red error banner." in fake.requests[2][1]["messages"][-1]["content"]


def test_vision_model_sees_image_directly(cfg, fake, ws):
    fake.script(9102, sse("<tool_call><function=view_image><parameter=path>shot.png</parameter></function></tool_call>"),
                sse("It is a single pixel."))
    agent = make_agent(cfg, fake, ws, model="vl")
    agent.run("look at shot.png")
    last = fake.requests[1][1]["messages"][-1]["content"]
    assert isinstance(last, list) and last[1]["type"] == "image_url"
    assert len(fake.requests) == 2  # no delegation


def test_user_image_on_text_model_is_redirected(cfg, fake, ws):
    fake.script(9101, sse("ok"))
    make_agent(cfg, fake, ws).run("check this", images=["shot.png"])
    assert "Use view_image" in fake.requests[0][1]["messages"][-1]["content"]


def test_ask_model_returns_answer_only(cfg, fake, ws):
    fake.script(9101, sse("<tool_call><function=ask_model><parameter=prompt>plan?</parameter></function></tool_call>"),
                sse("Following the plan."))
    fake.script(9103, sse("long private reasoning</think>Do X then Y."))
    agent = make_agent(cfg, fake, ws)
    agent.run("make a plan")
    result = fake.requests[2][1]["messages"][-1]["content"]
    assert "Do X then Y." in result and "private reasoning" not in result


def test_malformed_call_gets_a_retry(cfg, fake, ws):
    fake.script(9101, sse("<tool_call>please read</tool_call>"), sse("done"))
    assert make_agent(cfg, fake, ws).run("x") == "done"
    assert "malformed" in fake.requests[1][1]["messages"][-1]["content"]


def test_native_tools_for_hosted_api(cfg, fake, ws):
    call = {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function":
            {"name": "list_files", "arguments": json.dumps({"path": "."})}}]}}]}
    fake.script("api.example.com", f"data: {json.dumps(call)}\n\ndata: [DONE]\n\n", sse("Two files."))
    agent = make_agent(cfg, fake, ws, model="cloud")
    assert agent.run("list") == "Two files."
    first = fake.requests[0][1]
    assert first["tools"] and "chat_template_kwargs" not in first   # hosted: no local-only fields
    tool_msg = fake.requests[1][1]["messages"][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "c1" and "app.py" in tool_msg["content"]


def test_trim_keeps_context_bounded(cfg, fake, ws):
    agent = make_agent(cfg, fake, ws)
    agent.spec.ctx = 2000
    for i in range(40):
        agent.history.append({"role": "user", "content": f"<tool_response name=read_file>\n{'x' * 2000}\n</tool_response>"})
        agent.history.append({"role": "assistant", "content": "next"})
    agent.messages()
    assert sum(len(m["content"]) for m in agent.history) < 2000 * 3


def test_http_api_streams_events(cfg, fake, ws):
    fake.script(9101, sse("Hello from the agent."))
    app = create_app(cfg, llm=LLMClient(transport=fake.transport),
                     manager=ModelManager(cfg, transport=fake.transport))
    client = TestClient(app)
    sid = client.post("/sessions", json={"workspace": str(ws)}).json()["session"]
    lines = client.post(f"/sessions/{sid}/chat", json={"message": "hi"}).text.strip().splitlines()
    events = [json.loads(l) for l in lines]
    assert events[-1] == {"type": "answer", "text": "Hello from the agent."}
    assert client.get("/models").status_code == 200


def test_port_serving_another_model_is_an_error(cfg, fake, ws):
    import pytest
    fake.served["9101"] = "something-else"
    with pytest.raises(RuntimeError, match="serves"):
        make_agent(cfg, fake, ws).run("hi")
