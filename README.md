# local-vision-agent

A local coding agent that works with **vision models** (Qwen3-VL) and
**RL-distilled reasoning models** (DeepSeek-R1 distills, QwQ, Qwen3 thinking),
on your own machine. It reads and edits files, runs commands after you
approve them, looks at screenshots, and asks a reasoning model for help on
hard problems. It runs as a CLI or an HTTP API.

```
            ┌────────────── lva (CLI / HTTP API) ──────────────┐
            │  agent loop · tools · approvals · context budget  │
            └──────┬──────────────────┬──────────────────┬──────┘
                   │ chat             │ view_image       │ ask_model
             coder :8001        qwen3vl :8002         r1 :8003
          (llama.cpp/Colibri)   (llama.cpp + mmproj)   (llama.cpp, thinking)
```

Every model is an OpenAI-compatible server on its own port. `lva` starts a
model when it is first needed and keeps it running for the next run.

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
cp config.example.yaml config.yaml
```

You also need a model server:

- **llama.cpp** (recommended): `brew install llama.cpp` on macOS, or build it
  from [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) with CUDA
  or Metal. With an `hf:` entry, `llama-server` downloads the GGUF and the
  vision projector by itself on first start.
- **[Colibri](https://github.com/JustVugg/colibri)**, for very large models
  on small RAM. Clone it into `./colibri`, import a GGUF and use
  `backend: colibri`. Colibri doesn't run Qwen3-VL as a chat model, so use
  llama.cpp for that one.
- **Any OpenAI-compatible API** (OpenAI, OpenRouter, vLLM, Ollama) with
  `backend: openai`.

## Use

```sh
lva models                                   # what is configured, what is up
lva chat                                     # interactive, in the current folder
lva chat -w ~/code/my-game -m qwen3vl        # another folder, start on Qwen3-VL
lva chat -p "why does test_add fail? fix it" -y
lva chat -p "does this render match the brief?" -i render.png -m qwen3vl
lva chat -m r1 --show-reasoning              # watch the distilled model think
lva start r1 / lva stop                      # manage servers yourself
lva serve --port 7070                        # HTTP API
```

REPL commands: `/models`, `/model ID`, `/image PATH [question]`,
`/approve on|off`, `/clear`, `/exit`.

`write_file`, `edit_file` and `run_command` ask before running. Use `-y`
or `/approve on` to allow them all. Every path is confined to the workspace.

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
| `backend` | `llamacpp`, `colibri` or `openai` |
| `gguf` / `mmproj` / `hf` | llama.cpp weights: local files, or `org/repo:QUANT` |
| `model_dir` | Colibri: the imported model folder |
| `base_url`, `api_key`, `model_id` | where and as what to call the model |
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

Endpoints: `GET /health`, `GET /models`, `POST /models/{id}/start`,
`POST /sessions`, `POST /sessions/{id}/chat`, `POST /sessions/{id}/model`,
`POST /sessions/{id}/cancel`, `DELETE /sessions/{id}`. The API has no one
to ask for approval, so gated tools are denied unless the session was created
with `auto_approve: true`.

## How it works

| file | job |
|---|---|
| `lva/config.py` | YAML → `ModelSpec`s, roles, `${ENV}` expansion, validation |
| `lva/backends.py` | builds the `llama-server` / `coli serve` command; probes, starts, evicts and stops servers (pidfiles in `logs/`) |
| `lva/llm.py` | streaming `/chat/completions` client; reasoning from every channel; native tool-call deltas |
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
trimming and the HTTP API. They also start a fake `llama-server` process to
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
This project is a separate implementation. It also uses
[llama.cpp](https://github.com/ggml-org/llama.cpp) and
[Colibri](https://github.com/JustVugg/colibri).

MIT licence.
