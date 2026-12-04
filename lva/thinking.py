"""Separating a model's reasoning from its answer.

RL-distilled models (DeepSeek-R1 distills, QwQ, Qwen3 in thinking mode) write
``<think>...</think>`` before the answer, and ignore requests not to. Two
things must never happen with that text: a ``<tool_call>`` drafted while
thinking must not run, and the reasoning must not go back into the history
(it wastes context and breaks prompt-prefix reuse in the engine).

Chat templates of R1 distills put ``<think>`` in the *prompt*, so the output
often starts mid-thought and only contains the closing tag. ``split_thinking``
handles that: text before an unmatched ``</think>`` is reasoning.
"""
from __future__ import annotations

OPEN, CLOSE = "<think>", "</think>"


def split_thinking(text: str) -> tuple[str, str]:
    """Return (reasoning, answer) for a complete reply."""
    reasoning: list[str] = []
    answer: list[str] = []
    rest = text
    # a reply that opens mid-thought: only a closing tag, before any opening one
    close = rest.find(CLOSE)
    if close != -1 and OPEN not in rest[:close]:
        reasoning.append(rest[:close])
        rest = rest[close + len(CLOSE):]
    while True:
        start = rest.find(OPEN)
        if start == -1:
            answer.append(rest)
            break
        answer.append(rest[:start])
        end = rest.find(CLOSE, start + len(OPEN))
        if end == -1:  # cut off while thinking: everything after is reasoning
            reasoning.append(rest[start + len(OPEN):])
            break
        reasoning.append(rest[start + len(OPEN):end])
        rest = rest[end + len(CLOSE):]
    return "\n".join(r.strip() for r in reasoning if r.strip()), "".join(answer).strip()


class ThinkStream:
    """Label streamed text as 'reasoning' or 'content' for live display.

    Display only: the final split is always ``split_thinking`` on the whole
    reply, so a wrong guess here never reaches the history. ``start_in_think``
    is for models whose template opens the think block in the prompt.
    """

    def __init__(self, start_in_think: bool = False):
        self.in_think = start_in_think
        self.buf = ""
        self.seen_any = False

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        self.buf += chunk
        out: list[tuple[str, str]] = []
        while self.buf:
            tag = CLOSE if self.in_think else OPEN
            idx = self.buf.find(tag)
            if idx != -1:
                self._emit(out, self.buf[:idx])
                self.buf = self.buf[idx + len(tag):]
                self.in_think = not self.in_think
                continue
            # hold back a suffix that could be the start of the tag
            keep = 0
            for n in range(min(len(tag) - 1, len(self.buf)), 0, -1):
                if tag.startswith(self.buf[-n:]):
                    keep = n
                    break
            self._emit(out, self.buf[: len(self.buf) - keep])
            self.buf = self.buf[len(self.buf) - keep:]
            break
        return out

    def flush(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        self._emit(out, self.buf)
        self.buf = ""
        return out

    def _emit(self, out, text: str) -> None:
        if text:
            out.append(("reasoning" if self.in_think else "content", text))
