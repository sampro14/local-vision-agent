"""Known model providers, so ``-m openrouter:some/model`` works with no config.

A preset fills in the fields of a model entry that are the same for every
model of a provider: which adapter speaks its API, where it lives, and which
environment variable holds the key. Anything set in config.yaml wins, and a
``providers:`` section there adds presets of your own.

Capabilities (vision, thinking) depend on the model, not the provider; when
an entry doesn't say, they are guessed from the model name. Set them
explicitly if the guess is wrong.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Preset:
    name: str
    base_url: str
    backend: str = "openai"            # the adapter: openai (compatible) or anthropic
    api_key_env: str | None = None
    key_required: bool = True
    native_tools: bool = True
    title: str = ""
    extra_headers: dict = field(default_factory=dict)
    extra_body: dict = field(default_factory=dict)
    extra_query: dict = field(default_factory=dict)

    @property
    def key_set(self) -> bool:
        return bool(self.api_key_env and os.environ.get(self.api_key_env))


def _p(name, base_url, env=None, title="", **kw) -> Preset:
    return Preset(name, base_url, api_key_env=env, title=title, **kw)


BUILTIN: dict[str, Preset] = {p.name: p for p in [
    # hosted
    _p("openai", "https://api.openai.com/v1", "OPENAI_API_KEY", "OpenAI"),
    _p("anthropic", "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY", "Anthropic (native Messages API)", backend="anthropic"),
    _p("gemini", "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "Google Gemini (OpenAI-compatible endpoint)"),
    _p("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "OpenRouter (hundreds of models, one key)"),
    _p("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "Groq"),
    _p("together", "https://api.together.xyz/v1", "TOGETHER_API_KEY", "Together AI"),
    _p("fireworks", "https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY", "Fireworks AI"),
    _p("deepseek", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", "DeepSeek"),
    _p("mistral", "https://api.mistral.ai/v1", "MISTRAL_API_KEY", "Mistral"),
    _p("xai", "https://api.x.ai/v1", "XAI_API_KEY", "xAI"),
    _p("moonshot", "https://api.moonshot.ai/v1", "MOONSHOT_API_KEY", "Moonshot / Kimi"),
    _p("dashscope", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY",
       "Alibaba Model Studio (hosted Qwen, incl. Qwen3-VL)"),
    # servers you run yourself (already started; lva does not manage them)
    _p("ollama", "http://127.0.0.1:11434/v1", None, "Ollama", key_required=False, native_tools=False),
    _p("lmstudio", "http://127.0.0.1:1234/v1", None, "LM Studio", key_required=False, native_tools=False),
    _p("vllm", "http://127.0.0.1:8000/v1", "VLLM_API_KEY", "vLLM", key_required=False, native_tools=False),
    _p("llama-server", "http://127.0.0.1:8080/v1", None, "a llama-server you started", key_required=False, native_tools=False),
]}

def base_url_for(preset: Preset) -> str:
    """The preset's URL, unless e.g. OLLAMA_BASE_URL=http://gpu-box:11434/v1 moves it."""
    env = re.sub(r"\W", "_", preset.name.upper()) + "_BASE_URL"
    return os.environ.get(env) or preset.base_url


_VISION = re.compile(r"(^|[^a-z])(vl|vision|qvq|omni|pixtral|llava|gpt-4o|gpt-4\.1|gpt-5|claude|gemini|gemma-?3|llama-?4|grok-[2-9])", re.I)
_THINKING = re.compile(r"(^|[^a-z0-9])(r1|qwq|qvq|reasoner|reasoning|thinking|o[134](-mini)?)($|[^a-z0-9])", re.I)


def guess_vision(model: str) -> bool:
    return bool(_VISION.search(model))


def guess_thinking(model: str) -> bool:
    return bool(_THINKING.search(model))


def load_dotenv(*folders: Path) -> list[Path]:
    """Read KEY=VALUE lines from .env files without overriding the environment."""
    loaded = []
    for folder in folders:
        path = Path(folder) / ".env"
        if not path.is_file():
            continue
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.removeprefix("export ").partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))
        loaded.append(path)
    return loaded
