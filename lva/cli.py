"""Command line: ``lva chat``, ``lva models``, ``lva start``, ``lva stop``, ``lva serve``."""
from __future__ import annotations

import argparse
import os
import sys

from .agent import Agent
from .backends import ModelManager
from .config import load_config
from .protocol import ToolCall

DIM, BOLD, CYAN, YELLOW, RESET = "\033[2m", "\033[1m", "\033[36m", "\033[33m", "\033[0m"
if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
    DIM = BOLD = CYAN = YELLOW = RESET = ""

HELP = """commands:
  /models             list models and whether they are up
  /model ID           switch model (starts it if needed)
  /image PATH [TEXT]  send an image with a question
  /approve on|off     allow writes and commands without asking
  /clear              forget the conversation
  /exit               quit"""


class Printer:
    """Streams events to the terminal; reasoning is dimmed and can be hidden."""

    def __init__(self, show_reasoning: bool):
        self.show_reasoning = show_reasoning
        self.mode = None

    def __call__(self, e: dict) -> None:
        t = e["type"]
        if t == "reasoning":
            if self.show_reasoning:
                self._switch("reasoning", f"{DIM}[thinking] ")
                print(f"{DIM}{e['delta']}{RESET}", end="", flush=True)
        elif t == "content":
            self._switch("content", "")
            print(e["delta"], end="", flush=True)
        elif t == "reasoning_done" and not self.show_reasoning:
            self._switch(None, "")
            print(f"{DIM}(thought for {e['chars']} chars){RESET}")
        elif t == "tool_call":
            self._switch(None, "")
            args = ", ".join(f"{k}={_short(v)}" for k, v in e["args"].items())
            print(f"{CYAN}> {e['name']}({args}){RESET}")
        elif t == "tool_result":
            print(f"{DIM}{_short(e['text'], 300)}{RESET}")
        elif t == "status":
            self._switch(None, "")
            print(f"{YELLOW}{e['text']}{RESET}")
        elif t == "answer":
            self._switch(None, "")

    def _switch(self, mode, prefix: str) -> None:
        if mode != self.mode:
            if self.mode is not None:
                print(RESET)
            if prefix:
                print(prefix, end="")
            self.mode = mode


def _short(v: str, n: int = 80) -> str:
    v = str(v).replace("\n", "\\n")
    return v if len(v) <= n else v[:n] + "..."


def cmd_models(cfg) -> None:
    mgr = ModelManager(cfg)
    roles = {v: k for k, v in cfg.roles.items()}
    for s in mgr.status():
        spec = cfg.models[s.id]
        tags = [t for t, on in (("vision", spec.vision), ("thinking", spec.thinking), (f"role:{roles.get(s.id)}", s.id in roles)) if on]
        state = "up" if s.ready else s.detail
        mark = "*" if s.id == cfg.default_model else " "
        print(f"{mark} {s.id:<14} {s.backend:<9} {s.url:<32} {state:<14} {' '.join(tags)}")


def chat(cfg, args) -> None:
    printer = Printer(args.show_reasoning)
    state = {"auto": args.yes}

    def approve(call: ToolCall) -> bool:
        if state["auto"]:
            return True
        detail = call.args.get("command") or call.args.get("path", "")
        answer = input(f"{YELLOW}allow {call.name} {detail}? [y/N/a=always] {RESET}").strip().lower()
        if answer == "a":
            state["auto"] = True
        return answer in ("y", "yes", "a")

    agent = Agent(cfg, args.workspace, args.model, approve=approve, on_event=printer)
    if args.prompt:
        agent.run(args.prompt, args.image or None)
        print()
        return
    print(f"{BOLD}lva{RESET} model={agent.spec.id} workspace={agent.ws.root}  (/help for commands)")
    while True:
        try:
            line = input(f"\n{BOLD}you>{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, rest = line.partition(" ")
            try:
                if cmd in ("/exit", "/quit"):
                    return
                elif cmd == "/help":
                    print(HELP)
                elif cmd == "/models":
                    cmd_models(cfg)
                elif cmd == "/model":
                    print(f"now using {agent.switch(rest.strip()).id}")
                elif cmd == "/clear":
                    agent.clear()
                    print("cleared")
                elif cmd == "/approve":
                    state["auto"] = rest.strip() == "on"
                    print(f"auto-approve {'on' if state['auto'] else 'off'}")
                elif cmd == "/image":
                    path, _, question = rest.partition(" ")
                    agent.run(question or "What is in this image?", [path])
                    print()
                else:
                    print(HELP)
            except Exception as e:  # keep the REPL alive
                print(f"error: {e}")
            continue
        try:
            agent.run(line)
            print()
        except KeyboardInterrupt:
            agent.cancelled = True
            print("\n(interrupted)")
        except Exception as e:
            print(f"error: {e}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="lva", description="Local coding agent for vision and reasoning models")
    p.add_argument("-c", "--config", default=os.environ.get("LVA_CONFIG", "config.yaml"))
    sub = p.add_subparsers(dest="cmd")
    c = sub.add_parser("chat", help="interactive agent (default)")
    c.add_argument("-m", "--model")
    c.add_argument("-w", "--workspace", default=".")
    c.add_argument("-p", "--prompt", help="run one task and exit")
    c.add_argument("-i", "--image", action="append", help="image to send with --prompt (repeatable)")
    c.add_argument("-y", "--yes", action="store_true", help="approve writes and commands")
    c.add_argument("--show-reasoning", action="store_true", help="stream the model's thinking")
    sub.add_parser("models", help="list models and their state")
    s = sub.add_parser("start", help="start a model server")
    s.add_argument("model")
    st = sub.add_parser("stop", help="stop model servers this tool started")
    st.add_argument("model", nargs="?")
    sv = sub.add_parser("serve", help="HTTP API")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=7070)
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.cmd in (None, "chat"):
        if args.cmd is None:
            args = c.parse_args([], namespace=args)
        chat(cfg, args)
    elif args.cmd == "models":
        cmd_models(cfg)
    elif args.cmd == "start":
        ModelManager(cfg).ensure(cfg.model(args.model))
        print(f"{args.model} is up at {cfg.model(args.model).url}")
    elif args.cmd == "stop":
        mgr = ModelManager(cfg)
        for spec in [cfg.model(args.model)] if args.model else cfg.models.values():
            if mgr.stop(spec):
                print(f"stopped {spec.id}")
    elif args.cmd == "serve":
        import uvicorn
        from .server import create_app
        uvicorn.run(create_app(cfg), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
