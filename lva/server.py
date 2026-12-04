"""HTTP API around the agent. Responses to /chat stream as NDJSON events.

    POST /sessions                    {"workspace": ".", "model": "coder", "auto_approve": false}
    POST /sessions/{id}/chat          {"message": "...", "images": ["shot.png"]}
    POST /sessions/{id}/model         {"model": "qwen3vl"}
    POST /sessions/{id}/cancel
    DELETE /sessions/{id}
    GET  /models   POST /models/{id}/start   GET /health

Without auto_approve, gated tools are denied: the HTTP API has no one to ask.
"""
from __future__ import annotations

import json
import queue
import threading
import uuid

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .agent import Agent
from .backends import ModelManager
from .config import Config
from .llm import LLMClient


class NewSession(BaseModel):
    workspace: str = "."
    model: str | None = None
    auto_approve: bool = False


class ChatIn(BaseModel):
    message: str
    images: list[str] = []


class ModelIn(BaseModel):
    model: str


def create_app(cfg: Config, llm: LLMClient | None = None, manager: ModelManager | None = None,
               auto_start: bool = True) -> FastAPI:
    app = FastAPI(title="local-vision-agent")
    manager = manager or ModelManager(cfg)
    sessions: dict[str, Agent] = {}
    busy: dict[str, threading.Lock] = {}

    def get(sid: str) -> Agent:
        if sid not in sessions:
            raise HTTPException(404, "no such session")
        return sessions[sid]

    @app.get("/health")
    def health():
        return {"ok": True, "default_model": cfg.default_model, "sessions": len(sessions)}

    @app.get("/models")
    def models():
        return [{**s.__dict__, "vision": cfg.models[s.id].vision, "thinking": cfg.models[s.id].thinking}
                for s in manager.status()]

    @app.post("/models/{model_id}/start")
    def start(model_id: str):
        try:
            started = manager.ensure(cfg.model(model_id))
        except KeyError as e:
            raise HTTPException(404, str(e))
        return {"model": model_id, "started": started}

    @app.post("/sessions")
    def new_session(body: NewSession):
        sid = uuid.uuid4().hex[:12]
        try:
            sessions[sid] = Agent(cfg, body.workspace, body.model, llm=llm, manager=manager,
                                  approve=lambda call: body.auto_approve, auto_start=auto_start)
        except Exception as e:
            raise HTTPException(400, str(e))
        busy[sid] = threading.Lock()
        return {"session": sid, "model": sessions[sid].spec.id, "workspace": str(sessions[sid].ws.root)}

    @app.post("/sessions/{sid}/model")
    def switch(sid: str, body: ModelIn):
        try:
            return {"model": get(sid).switch(body.model).id}
        except KeyError as e:
            raise HTTPException(404, str(e))

    @app.post("/sessions/{sid}/cancel")
    def cancel(sid: str):
        get(sid).cancelled = True
        return {"ok": True}

    @app.delete("/sessions/{sid}")
    def delete(sid: str):
        get(sid).cancelled = True
        sessions.pop(sid, None)
        busy.pop(sid, None)
        return {"ok": True}

    @app.post("/sessions/{sid}/chat")
    def chat(sid: str, body: ChatIn):
        agent = get(sid)
        lock = busy[sid]
        if not lock.acquire(blocking=False):
            raise HTTPException(409, "this session is already running a task")
        events: queue.Queue = queue.Queue()
        agent.emit = events.put

        def work():
            try:
                agent.run(body.message, body.images or None)
            except Exception as e:
                events.put({"type": "error", "text": str(e)})
            finally:
                events.put(None)
                lock.release()

        threading.Thread(target=work, daemon=True).start()

        def stream():
            while (event := events.get()) is not None:
                yield json.dumps(event) + "\n"

        return StreamingResponse(stream(), media_type="application/x-ndjson")

    return app
