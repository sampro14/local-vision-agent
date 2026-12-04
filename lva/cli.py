"""Command line: ``lva chat``, ``models``, ``providers``, ``init``, ``start``, ``stop``, ``serve``."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

from .agent import Agent
from .backends import ModelManager
from .config import load_config
from .llm import LLMClient
from .presets import base_url_for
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


def _key_state(spec) -> str:
    try:
        spec.key
    except RuntimeError:
        return f"no key ({spec.api_key_env})"
    return "ready"


def cmd_models(cfg, provider: str | None = None) -> None:
    if provider:
        if provider not in cfg.providers:
            sys.exit(f"unknown provider '{provider}'. See: lva providers")
        spec = cfg.from_preset(provider, cfg.providers[provider], {"model_id": "-"})
        try:
            ids = LLMClient().list_models(spec)
        except Exception as e:
            sys.exit(f"could not list {provider} models: {e}")
        for mid in ids:
            print(f"{provider}:{mid}")
        return
    if not cfg.models:
        print("No models configured. Use -m PROVIDER:MODEL (see `lva providers`) or run `lva init`.")
        return
    mgr = ModelManager(cfg)
    roles = {v: k for k, v in cfg.roles.items()}
    for s in mgr.status():
        spec = cfg.models[s.id]
        tags = [t for t, on in (("vision", spec.vision), ("thinking", spec.thinking),
                                (f"role:{roles.get(s.id)}", s.id in roles)) if on]
        state = ("up" if s.ready else s.detail) if spec.managed else _key_state(spec)
        mark = "*" if s.id == cfg.default_model else " "
        print(f"{mark} {s.id:<16} {spec.provider or s.backend:<12} {spec.request_model[:34]:<34} {state:<18} {' '.join(tags)}")


def cmd_providers(cfg) -> None:
    print(f"{'provider':<13} {'key':<28} {'url':<56} notes")
    for p in cfg.providers.values():
        if not p.key_required and not p.api_key_env:
            key = "not needed"
        else:
            key = ("set " if p.key_set else "missing ") + (p.api_key_env or "")
        print(f"{p.name:<13} {key:<28} {base_url_for(p):<56} {p.title}")
    print("\nUse one with: lva chat -m PROVIDER:MODEL   (list models: lva models PROVIDER)")


def cmd_init(cfg, args) -> None:
    target = Path(args.config)
    if target.exists() and not args.force:
        sys.exit(f"{target} exists; use --force to overwrite")
    main, vision, reasoner = args.model, args.vision_model, args.reasoner
    if not main:
        names = list(cfg.providers)
        cmd_providers(cfg)
        choice = input(f"\nprovider for the main model [{names[0]}]: ").strip() or names[0]
        if choice not in cfg.providers:
            sys.exit(f"unknown provider '{choice}'")
        spec = cfg.from_preset(choice, cfg.providers[choice], {"model_id": "-"})
        try:
            ids = LLMClient().list_models(spec)
            if ids:
                print("available: " + ", ".join(ids[:25]) + (" ..." if len(ids) > 25 else ""))
        except Exception:
            pass
        model = input("model id: ").strip()
        if not model:
            sys.exit("a model id is needed")
        main = f"{choice}:{model}"
        vision = input("vision model for screenshots (PROVIDER:MODEL, blank = none/same): ").strip() or None
        reasoner = input("reasoning model for ask_model (PROVIDER:MODEL, blank = none): ").strip() or None
    entries, roles = {}, {}
    for name, ref in (("main", main), ("vision", vision), ("reasoner", reasoner)):
        if not ref:
            continue
        spec = cfg.model(ref)  # validates the reference
        entries[name] = {"provider": spec.provider, "model_id": spec.request_model,
                         "vision": spec.vision, "thinking": spec.thinking}
        if name != "main":
            roles[name] = name
    doc = {"default_model": "main", **({"roles": roles} if roles else {}), "models": entries}
    target.write_text("# written by `lva init`; see config.example.yaml for every option\n"
                      + yaml.safe_dump(doc, sort_keys=False))
    print(f"wrote {target}")
    missing = {cfg.model(r).api_key_env for r in (main, vision, reasoner) if r and _key_state(cfg.model(r)) != "ready"}
    for env in sorted(m for m in missing if m):
        print(f"set your key: export {env}=...   (or add it to .env)")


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

    if args.vision_model:
        cfg.roles["vision"] = args.vision_model
    if args.reasoner:
        cfg.roles["reasoner"] = args.reasoner
    model = args.model or cfg.default_model
    if not model:
        sys.exit("No model. Try: lva chat -m ollama:qwen3-vl:8b   or   lva chat -m openrouter:MODEL\n"
                 "(`lva providers` lists providers, `lva init` writes a config)")
    spec = cfg.model(model)
    if args.vision:
        spec.vision = True
    if args.thinking:
        spec.thinking = True
    agent = Agent(cfg, args.workspace, model, approve=approve, on_event=printer)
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


def _config_path(given: str) -> str | None:
    """config.yaml here, else ~/.config/lva/config.yaml, else none (PROVIDER:MODEL only)."""
    for candidate in (Path(given), Path.home() / ".config" / "lva" / "config.yaml"):
        if candidate.is_file():
            return str(candidate)
    return None


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="lva", description="Local coding agent for vision and reasoning models")
    p.add_argument("-c", "--config", default=os.environ.get("LVA_CONFIG", "config.yaml"))
    sub = p.add_subparsers(dest="cmd")
    c = sub.add_parser("chat", help="interactive agent (default)")
    c.add_argument("-m", "--model", help="configured id or PROVIDER:MODEL, e.g. openrouter:qwen/qwen3-vl-8b-instruct")
    c.add_argument("--vision-model", help="model for view_image when the main one can't see")
    c.add_argument("--reasoner", help="model for ask_model")
    c.add_argument("--vision", action="store_true", help="treat the model as vision-capable")
    c.add_argument("--thinking", action="store_true", help="treat the model as a thinking model")
    c.add_argument("-w", "--workspace", default=".")
    c.add_argument("-p", "--prompt", help="run one task and exit")
    c.add_argument("-i", "--image", action="append", help="image to send with --prompt (repeatable)")
    c.add_argument("-y", "--yes", action="store_true", help="approve writes and commands")
    c.add_argument("--show-reasoning", action="store_true", help="stream the model's thinking")
    ms = sub.add_parser("models", help="configured models, or a provider's models")
    ms.add_argument("provider", nargs="?")
    sub.add_parser("providers", help="known providers and whether their keys are set")
    it = sub.add_parser("init", help="write a config.yaml")
    it.add_argument("-m", "--model", help="main model, PROVIDER:MODEL (skips the questions)")
    it.add_argument("--vision-model")
    it.add_argument("--reasoner")
    it.add_argument("--force", action="store_true")
    s = sub.add_parser("start", help="start a model server")
    s.add_argument("model")
    st = sub.add_parser("stop", help="stop model servers this tool started")
    st.add_argument("model", nargs="?")
    sv = sub.add_parser("serve", help="HTTP API")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=7070)
    args = p.parse_args(argv)

    cfg = load_config(_config_path(args.config))
    if args.cmd in (None, "chat"):
        if args.cmd is None:
            args = c.parse_args([], namespace=args)
        chat(cfg, args)
    elif args.cmd == "models":
        cmd_models(cfg, args.provider)
    elif args.cmd == "providers":
        cmd_providers(cfg)
    elif args.cmd == "init":
        cmd_init(cfg, args)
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
