# local-vision-agent

[![CI](https://github.com/sampro14/local-vision-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/sampro14/local-vision-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20to%203.13-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-slategray)](LICENSE)

A coding agent that works with **vision models** (Qwen3-VL) and
**RL-distilled reasoning models** (DeepSeek-R1 distills, QwQ, Qwen3 thinking),
with **any model provider**: models on your own machine (llama.cpp, Colibri,
Ollama, LM Studio, vLLM) or hosted APIs (OpenAI, Anthropic, Gemini,
OpenRouter, Groq, DeepSeek, DashScope and more). It reads and edits files,
runs commands after you approve them, looks at screenshots, and asks a
reasoning model for help on hard problems. It runs as a CLI or an HTTP API.

```sh
pip install -e .
lva chat -m ollama:qwen3-vl:8b                                    # local, no config file
lva chat -m openrouter:qwen/qwen3-vl-8b-instruct --reasoner deepseek:deepseek-reasoner
```

```
            ┌────────────── lva (CLI / HTTP API) ──────────────┐
            │  agent loop · tools · approvals · context budget  │
            └──────┬──────────────────┬──────────────────┬──────┘
                   │ chat             │ view_image       │ ask_model
             coder :8001        qwen3vl :8002         r1 :8003
          (llama.cpp/Colibri)   (llama.cpp + mmproj)   (llama.cpp, thinking)
```

A model is either a server `lva` runs for you (llama.cpp or Colibri, one per
port, started when first needed and kept for the next run) or an endpoint
that already exists, reached through a provider adapter. Both look the same
to the agent, so you can mix them: a local coder, a hosted vision model, a
local reasoner.

## Why

Small local agents usually assume one text model with thinking off. Two
kinds of model break that assumption:

- **Vision models** need images in the conversation. Here, `view_image` gives
  any model eyes. If the active model can see, the image is attached to the
  next message. If it can't, the model in the `vision` role describes it.
  This lets a coding model check its own UI or three.js render from a
  screenshot.
- **RL-distilled models** always think, and often emit `<think>` even when
  asked not to. Their templates open the think block in the prompt, so the
  output may contain only `</think>`. `lva` separates reasoning from the
  answer in every form (`reasoning_content`, `<think>…</think>`, or a lone
  `</think>`). Reasoning is shown live, but it is **never executed** (a tool
  call drafted while thinking doesn't run) and **never kept in the history**.

The reasoner can also be a helper instead of the driver. `ask_model` lets the
coder hand it a self-contained question and get back only the conclusion.

## Install

```sh
git clone https://github.com/sampro14/local-vision-agent.git
cd local-vision-agent
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
```

Then pick one of these:

- **No config at all:** `lva chat -m PROVIDER:MODEL`. `lva providers` lists
  the providers and whether their key is set. `lva models PROVIDER` lists the
  provider's models.
- **A short config:** `lva init` asks for a provider and model (plus optional
  vision and reasoning models) and writes `config.yaml`.
- **Full control:** `cp config.example.yaml config.yaml` and edit it.

Keys come from environment variables (`OPENROUTER_API_KEY`,
`ANTHROPIC_API_KEY`, ...) or a `.env` file next to `config.yaml`. They never
need to be in the config itself.

To run models on your own machine you need a model server:

- **llama.cpp** (recommended): `brew install llama.cpp` on macOS, or build it
  from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) with CUDA
  or Metal. With an `hf:` entry, `llama-server` downloads the GGUF and the
  vision projector by itself on first start.
- **[Colibri](https://github.com/JustVugg/colibri)**, for very large models
  on small RAM. Clone it into `./colibri`, import a GGUF and use
  `backend: colibri`. Colibri doesn't run Qwen3-VL as a chat model, so use
  llama.cpp for that one.
- **Ollama, LM Studio or vLLM**, already running: use `ollama:MODEL`,
  `lmstudio:MODEL` or `vllm:MODEL`. `lva` doesn't start these.

## Use

```sh
lva models                                   # what is configured, what is up
lva chat                                     # interactive, in the current folder
lva chat -w ~/code/my-game -m qwen3vl        # another folder, start on Qwen3-VL
lva chat -p "why does test_add fail? fix it" -y
lva chat -p "does this render match the brief?" -i render.png -m qwen3vl
lva chat -m r1 --show-reasoning              # watch the distilled model think
lva chat -m groq:qwen/qwen3-32b --vision-model gemini:gemini-flash-latest
lva providers / lva models openrouter        # what you can plug in
lva start r1 / lva stop                      # manage servers yourself
lva serve --port 7070                        # HTTP API
```

REPL commands: `/models`, `/model ID` (or `/model PROVIDER:MODEL`), `/image PATH [question]`,
`/approve on|off`, `/clear`, `/exit`.

`write_file`, `edit_file` and `run_command` ask before running. Use `-y`
or `/approve on` to allow them all. Every path is confined to the workspace.

## Providers

| provider | key env var | notes |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | |
| `anthropic` | `ANTHROPIC_API_KEY` | native Messages API: tools, images, extended thinking |
| `gemini` | `GEMINI_API_KEY` | Gemini's OpenAI-compatible endpoint |
| `openrouter` | `OPENROUTER_API_KEY` | many models with one key |
| `groq`, `together`, `fireworks`, `deepseek`, `mistral`, `xai`, `moonshot` | `<NAME>_API_KEY` | |
| `dashscope` | `DASHSCOPE_API_KEY` | Alibaba Model Studio, hosted Qwen incl. Qwen3-VL (international endpoint) |
| `ollama`, `lmstudio`, `vllm`, `llama-server` | none | servers you started yourself |

`<NAME>_BASE_URL` moves a provider without editing anything, e.g.
`OLLAMA_BASE_URL=http://gpu-box:11434/v1` or `DASHSCOPE_BASE_URL=...` for
another region.

Whether a model can see or thinks is guessed from its name (`vl`, `vision`,
`gpt-4o`, `claude`, `gemini` → vision; `r1`, `qwq`, `reasoner`, `thinking`,
`o3` → thinking). Override the guess with `--vision` / `--thinking` or
`vision:` / `thinking:` in the config.

**Any other OpenAI-compatible endpoint** needs no code. Add it to the config
and use it like a built-in:

```yaml
providers:
  corp:
    base_url: https://llm.corp.example/v1
    api_key_env: CORP_LLM_KEY
    native_tools: true            # it supports the OpenAI `tools` field
    extra_headers: {X-Team: games}
    extra_query: {api-version: "2024-10-21"}   # e.g. Azure
```

`lva chat -m corp:some-model`, or `provider: corp` in a model entry.

**An API that isn't OpenAI-compatible** needs a small adapter: subclass
`lva.providers.Provider`, implement `chat()`, and expose it as a plugin. The
plugin is a Python package with an entry point in the `lva.providers` group.
`examples/lva-plugin-template/` is a working one:

```toml
[project.entry-points."lva.providers"]
myapi = "my_package:MyAPIProvider"
```

After `pip install` it, use `backend: myapi` in a model entry. Adapters
receive the conversation in OpenAI chat format and return a `ChatResult`.
Every other part of the agent stays the same: tools, approvals, image
delegation and reasoning separation.

## Configuration

`config.example.yaml` is commented. The parts that matter:

```yaml
roles:
  vision: qwen3vl      # used by view_image when the active model can't see
  reasoner: r1         # default target of ask_model

models:
  qwen3vl:
    backend: llamacpp
    hf: unsloth/Qwen3-VL-8B-Instruct-GGUF:Q4_K_M
    port: 8002
    vision: true
  r1:
    backend: llamacpp
    hf: unsloth/DeepSeek-R1-0528-Qwen3-8B-GGUF:Q4_K_M
    port: 8003
    thinking: true     # allowed to think; reasoning is still kept out of history
```

| key | meaning |
|---|---|
| `provider` | a preset (`openrouter`, `anthropic`, `ollama`, ... or your own); fills in the fields below |
| `backend` | `llamacpp`, `colibri` (servers lva starts), `openai`, `anthropic`, or a plugin |
| `gguf` / `mmproj` / `hf` | llama.cpp weights: local files, or `org/repo:QUANT` |
| `model_dir` | Colibri: the imported model folder |
| `base_url`, `model_id` | where and as what to call the model |
| `api_key_env` / `api_key` | the variable that holds the key (preferred), or the key itself |
| `extra_headers`, `extra_body`, `extra_query` | anything else the endpoint wants on each request |
| `temperature` | `null` to send none (some reasoning APIs reject it) |
| `thinking_budget` | Anthropic extended-thinking tokens when `thinking: true` |
| `vision` | the model accepts images |
| `thinking` | `false` asks the server to switch thinking off (`--reasoning-budget 0`, `enable_thinking: false`); stray `<think>` is still stripped |
| `native_tools` | send the OpenAI `tools` array instead of the compact XML contract (use for hosted APIs) |
| `ctx` | context window; history is trimmed to ~70% of it |
| `extra_args` | appended to the server command, e.g. `["-ngl", "99"]` |

### Choosing models

| Machine | Coder | Vision | Reasoner |
|---|---|---|---|
| 16 GB Mac | Qwen3-Coder-30B-A3B Q2–Q3 or a 7–8B coder | Qwen3-VL-4B or 8B Q4 | R1-0528-Qwen3-8B Q4 |
| 12–16 GB NVIDIA | Qwen3-Coder-30B-A3B Q4 (`-ngl 99`, partial offload) | Qwen3-VL-8B Q4/Q5 | R1-0528-Qwen3-8B Q5 |
| 24 GB+ NVIDIA | Qwen3-Coder-30B-A3B Q5+ | Qwen3-VL-8B Q8 or 30B-A3B | QwQ-32B / R1-Distill-Qwen-32B Q4 |

Older R1 distills (R1-Distill-Qwen-7B/14B/32B, R1-Distill-Llama) use the
`qwen2` and `llama` architectures. llama.cpp runs them; Colibri doesn't.

## HTTP API

Responses stream as newline-delimited JSON events (`content`, `reasoning`,
`tool_call`, `tool_result`, `status`, `answer`, `error`).

```sh
curl -s localhost:7070/sessions -d '{"workspace": ".", "model": "coder", "auto_approve": false}' -H 'content-type: application/json'
curl -sN localhost:7070/sessions/SID/chat -d '{"message": "list the python files"}' -H 'content-type: application/json'
```

`model` can be a configured id or a `PROVIDER:MODEL` reference.

Endpoints: `GET /health`, `GET /models`, `POST /models/{id}/start`,
`POST /sessions`, `POST /sessions/{id}/chat`, `POST /sessions/{id}/model`,
`POST /sessions/{id}/cancel`, `DELETE /sessions/{id}`. The API has no one
to ask for approval, so gated tools are denied unless the session was created
with `auto_approve: true`.

## How it works

| file | job |
|---|---|
| `lva/config.py` | YAML → `ModelSpec`s, `provider:model` references, roles, `${ENV}` expansion, validation |
| `lva/presets.py` | the built-in providers, capability guesses, `.env` loading |
| `lva/providers/` | adapters: `openai_compat.py`, `anthropic.py`; the plugin registry in `__init__.py` |
| `lva/backends.py` | builds the `llama-server` / `coli serve` command; probes, starts, evicts and stops servers (pidfiles in `logs/`) |
| `lva/llm.py` | picks the adapter for a model |
| `lva/thinking.py` | `split_thinking` for complete replies, `ThinkStream` for live display |
| `lva/protocol.py` | the compact tool contract and a tolerant parser (XML, JSON, unclosed tags) |
| `lva/tools.py` | workspace-confined file, search and shell tools with capped output |
| `lva/agent.py` | the loop, `view_image` / `ask_model`, approvals, context trimming |
| `lva/cli.py`, `lva/server.py` | the two front ends |

Design notes:

- **The tool prompt is short.** Tools are one line each and calls use Qwen's
  XML format. On CPU, prompt processing is often the slowest step, so a
  ~300-token fixed prompt matters.
- **History is stable.** Calls are stored in their canonical XML form with
  long file bodies shortened, and reasoning is never stored. Old images
  become a note. This keeps requests small and the prompt prefix reusable.
- **Servers outlive the CLI.** Loading a 20 GB GGUF should happen once.
  `keep_running` bounds how many stay up, and `lva stop` ends them.

## Tests

```sh
pytest
```

The tests use scripted fake servers. They cover reasoning separation, tool
calls inside thinking that must not run, image delegation, native tool calls,
trimming, the HTTP API, the presets and `provider:model` references, custom
providers, the Anthropic adapter (including signed thinking blocks during tool
use) and plugins. They also start a fake `llama-server` process to
test the start/reuse/stop cycle and the CLI.

## Roadmap

- Web UI on top of the HTTP API
- Screenshot tool: render an HTML/three.js file headlessly, then `view_image` it
- `ask_model` with an image (vision + reasoning in one hand-off)
- Approval requests over the API instead of all-or-nothing
- Eval set: fixed tasks scored per model, to compare coder / VL / distill setups

## Credits

The idea of a small local agent over per-port model servers came from
[Shibu-Patil/localagentwithcolibri](https://github.com/Shibu-Patil/localagentwithcolibri).
This project is a separate implementation. It can run models through
[llama.cpp](https://github.com/ggml-org/llama.cpp) and
[Colibri](https://github.com/JustVugg/colibri).

## Licence

[MIT](LICENSE)
