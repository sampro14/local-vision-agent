"""Workspace tools. Every path is confined to the workspace folder.

Tools that change things (``gated=True``) run only after approval. Output is
capped, because on a local engine every returned token is prefilled again.
"""
from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build", ".mypy_cache", ".pytest_cache"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}


class ToolError(Exception):
    pass


@dataclass
class Tool:
    name: str
    params: dict[str, str]          # name -> description; a trailing '?' marks optional
    purpose: str
    gated: bool
    fn: Callable[..., "str | ToolOutput"]

    def line(self) -> str:
        return f"{self.name}({', '.join(self.params)}): {self.purpose}"

    def openai_schema(self) -> dict:
        props = {p.rstrip("?"): {"type": "string", "description": d} for p, d in self.params.items()}
        required = [p for p in self.params if not p.endswith("?")]
        return {"type": "function", "function": {"name": self.name, "description": self.purpose,
                                                 "parameters": {"type": "object", "properties": props, "required": required}}}


@dataclass
class ToolOutput:
    text: str
    images: list[Path] | None = None   # attached to the next message when the model can see


class Workspace:
    def __init__(self, root: str | os.PathLike, max_output: int = 6000):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise ToolError(f"workspace {self.root} is not a folder")
        self.max_output = max_output

    def path(self, rel: str, must_exist: bool = False) -> Path:
        p = (self.root / (rel or ".")).resolve()
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"{rel}: outside the workspace")
        if must_exist and not p.exists():
            raise ToolError(f"{rel}: no such file")
        return p

    def rel(self, p: Path) -> str:
        return str(p.relative_to(self.root)) or "."

    def cap(self, text: str) -> str:
        if len(text) <= self.max_output:
            return text
        half = self.max_output // 2
        return f"{text[:half]}\n...[{len(text) - self.max_output} chars cut]...\n{text[-half:]}"

    def walk(self, base: Path):
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            for f in sorted(filenames):
                yield Path(dirpath) / f

    # -- tools ------------------------------------------------------------
    def list_files(self, path: str = ".", pattern: str = "*") -> str:
        base = self.path(path, must_exist=True)
        hits = [self.rel(p) for p in self.walk(base) if fnmatch.fnmatch(p.name, pattern)]
        more = f"\n...[{len(hits) - 200} more]" if len(hits) > 200 else ""
        return "\n".join(hits[:200]) + more if hits else "(no files)"

    def read_file(self, path: str, start: str = "1", lines: str = "200") -> str:
        p = self.path(path, must_exist=True)
        if p.suffix.lower() in IMAGE_EXT:
            return f"{path} is an image; use view_image."
        text = p.read_text(errors="replace").splitlines()
        s, n = max(int(start), 1), min(int(lines), 400)
        chunk = text[s - 1: s - 1 + n]
        body = "\n".join(f"{i:>5} {line}" for i, line in enumerate(chunk, s))
        tail = f"\n[lines {s}-{s + len(chunk) - 1} of {len(text)}]"
        return self.cap(body) + tail

    def write_file(self, path: str, content: str) -> str:
        p = self.path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return f"wrote {self.rel(p)} ({len(content)} chars)"

    def edit_file(self, path: str, old: str, new: str) -> str:
        p = self.path(path, must_exist=True)
        text = p.read_text()
        count = text.count(old)
        if count != 1:
            raise ToolError(f"'old' must match exactly once in {path}; it matched {count} times. Read the file and copy the block exactly.")
        p.write_text(text.replace(old, new, 1))
        return f"edited {self.rel(p)}"

    def grep(self, pattern: str, path: str = ".") -> str:
        try:
            rx = re.compile(pattern)
        except re.error as e:
            raise ToolError(f"bad regex: {e}") from None
        hits = []
        for p in self.walk(self.path(path, must_exist=True)):
            if p.suffix.lower() in IMAGE_EXT:
                continue
            try:
                for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{self.rel(p)}:{i}: {line.strip()[:200]}")
                        if len(hits) >= 50:
                            return "\n".join(hits) + "\n[50 hits shown]"
            except OSError:
                continue
        return "\n".join(hits) or "(no matches)"

    def run_command(self, command: str, timeout: str = "120") -> str:
        try:
            r = subprocess.run(command, shell=True, cwd=self.root, capture_output=True, text=True, timeout=int(timeout))
        except subprocess.TimeoutExpired:
            return f"timed out after {timeout}s"
        out = (r.stdout + ("\n" + r.stderr if r.stderr else "")).strip()
        return f"exit {r.returncode}\n{self.cap(out)}"

    def image(self, path: str) -> Path:
        p = self.path(path, must_exist=True)
        if p.suffix.lower() not in IMAGE_EXT:
            raise ToolError(f"{path} is not an image ({', '.join(sorted(IMAGE_EXT))})")
        return p


def base_tools(ws: Workspace) -> list[Tool]:
    return [
        Tool("list_files", {"path?": "folder", "pattern?": "glob on file names"}, "list files", False, ws.list_files),
        Tool("read_file", {"path": "file", "start?": "first line", "lines?": "how many (max 400)"}, "read a file with line numbers", False, ws.read_file),
        Tool("grep", {"pattern": "regex", "path?": "folder"}, "search file contents", False, ws.grep),
        Tool("write_file", {"path": "file", "content": "full text"}, "create or overwrite a file", True, ws.write_file),
        Tool("edit_file", {"path": "file", "old": "exact block to replace", "new": "replacement"}, "replace one exact block", True, ws.edit_file),
        Tool("run_command", {"command": "shell command", "timeout?": "seconds"}, "run a command in the workspace", True, ws.run_command),
    ]
