import pytest

from lva.backends import launch_command
from lva.config import expand_env
from lva.protocol import ParseError, parse_tool_calls
from lva.thinking import ThinkStream, split_thinking
from lva.tools import ToolError, Workspace


# -- thinking -------------------------------------------------------------
def test_split_full_block():
    assert split_thinking("<think>plan</think>\nanswer") == ("plan", "answer")


def test_split_prefilled_template_only_closing_tag():
    # R1 distills: the template opened <think> in the prompt
    assert split_thinking("let me see...\n</think>\n\nThe answer is 4.") == ("let me see...", "The answer is 4.")


def test_split_cut_off_while_thinking():
    assert split_thinking("ok <think>still going") == ("still going", "ok")


def test_tool_call_inside_thinking_is_not_answer():
    reasoning, answer = split_thinking("<think><tool_call><function=run_command></function></tool_call></think>done")
    assert answer == "done" and parse_tool_calls(answer) == []


def test_think_stream_handles_split_tags():
    s = ThinkStream()
    out = []
    for chunk in ["hi <th", "ink>secret</th", "ink> bye"]:
        out += s.feed(chunk)
    out += s.flush()
    joined = {}
    for kind, text in out:
        joined[kind] = joined.get(kind, "") + text
    assert joined == {"content": "hi  bye", "reasoning": "secret"}


# -- tool-call parsing ------------------------------------------------------
def test_parse_xml_multiline_values():
    text = ("Fixing it.\n<tool_call>\n<function=write_file>\n<parameter=path>\na.py\n</parameter>\n"
            "<parameter=content>\nx = 1\n\ny = 2\n</parameter>\n</function>\n</tool_call>")
    [call] = parse_tool_calls(text)
    assert call.name == "write_file" and call.args == {"path": "a.py", "content": "x = 1\n\ny = 2"}


def test_parse_json_form_and_several_calls():
    text = ('<tool_call>{"name": "read_file", "arguments": {"path": "a.py", "start": 3}}</tool_call>'
            '<tool_call><function=grep><parameter=pattern>def</parameter></function></tool_call>')
    calls = parse_tool_calls(text)
    assert [c.name for c in calls] == ["read_file", "grep"]
    assert calls[0].args == {"path": "a.py", "start": "3"}


def test_parse_unclosed_and_unwrapped():
    assert parse_tool_calls("<function=list_files><parameter=path>.</parameter>")[0].args == {"path": "."}
    assert parse_tool_calls("<tool_call>\n<function=list_files>\n")[0].name == "list_files"


def test_parse_malformed_raises():
    with pytest.raises(ParseError):
        parse_tool_calls("<tool_call>{not json}</tool_call>")
    with pytest.raises(ParseError):
        parse_tool_calls("<tool_call>read the file please</tool_call>")


# -- workspace ----------------------------------------------------------------
def test_workspace_confinement(ws):
    w = Workspace(ws)
    with pytest.raises(ToolError):
        w.read_file("../secret.txt")
    with pytest.raises(ToolError):
        w.write_file("/etc/passwd", "x")
    assert "app.py" in w.list_files()


def test_edit_requires_unique_match(ws):
    w = Workspace(ws)
    with pytest.raises(ToolError):
        w.edit_file("app.py", "nothing like this", "x")
    w.edit_file("app.py", "a - b", "a + b")
    assert "a + b" in (ws / "app.py").read_text()


def test_read_grep_run(ws):
    w = Workspace(ws)
    assert "    1 def add" in w.read_file("app.py")
    assert "app.py:2:" in w.grep(r"return")
    assert w.run_command("echo hi").startswith("exit 0\nhi")


# -- config and launch ----------------------------------------------------------
def test_env_expansion(monkeypatch):
    monkeypatch.setenv("KEY", "abc")
    monkeypatch.delenv("MISSING", raising=False)
    assert expand_env({"a": "${KEY}", "b": ["${MISSING:-dflt}"]}) == {"a": "abc", "b": ["dflt"]}


def test_launch_commands(cfg):
    vl = launch_command(cfg, cfg.model("vl"))
    assert "--mmproj" in vl and "--jinja" in vl and vl[vl.index("--port") + 1] == "9102"
    assert vl[vl.index("--reasoning-budget") + 1] == "0"          # thinking off
    r1 = launch_command(cfg, cfg.model("r1"))
    assert r1[1:3] == ["-hf", "org/r1:Q4_K_M"] and "--reasoning-budget" not in r1
    with pytest.raises(ValueError):
        launch_command(cfg, cfg.model("cloud"))


def test_bad_config_is_rejected(tmp_path):
    from lva.config import load_config
    p = tmp_path / "c.yaml"
    p.write_text("models:\n  x: {backend: llamacpp, port: 1}\n")
    with pytest.raises(ValueError, match="gguf"):
        load_config(p)
    p.write_text("roles: {vision: nope}\nmodels:\n  x: {backend: openai, base_url: http://a}\n")
    with pytest.raises(ValueError, match="unknown model"):
        load_config(p)
