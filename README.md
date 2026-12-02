<p align="center">
  <img src="vaayu_logo.svg" alt="Vaayu Logo" width="200"/>
</p>

# 🌪️ Vaayu: run large language models on a single consumer GPU

Vaayu is a local-first LLM inference engine for models that **do not fit in your GPU's
memory**. It keeps what it can in VRAM and RAM and streams the rest from an NVMe SSD while
it generates. You use it through an **OpenAI-compatible HTTP server**.

> [!IMPORTANT]
> ### ⚡ This repository is no longer a formal script; it is a weaponized, local-first engine ready to power the next generation of AI coding assistants.

**Get started:** [Install and set up](documentation/setup_and_speed_guide.md) ·
[Use the server](documentation/server.md) ·
[Tune it](documentation/TUNING.md) ·
[All documentation](documentation/README.md)

---

## What is Vaayu?

Most inference engines need the whole model in GPU memory, so the size of your GPU limits
the size of your model. Vaayu removes that hard limit by treating the SSD as a working
part of inference. A 70B-class dense model, or a large Mixture-of-Experts (MoE) model,
can run on a **16 GB GPU with 32 GB of system RAM**.

The trade-off is speed. A model that has to be streamed is far slower than one that fits
in VRAM (see [what speed to expect](#what-speed-to-expect)).

Vaayu is built to serve an **autonomous coding agent**: long prompts, the same context
sent again on every step, and output that often repeats code already in the prompt. Its
main optimisations target that pattern.

## What it does

- **Serves the OpenAI API.** Chat completions, streaming, tool calls. OpenAI-compatible
  clients (coding agents, Cline, Aider, LiteLLM, the `openai` SDK) work without code
  changes, provided each request names a session: OpenAI's `user` field counts, or you can
  turn the requirement off ([details](#using-the-server-the-essentials)).
- **Runs many kinds of model.** Dense or MoE. Whether a model is dense or MoE, how its
  experts are stored and which weight format it uses are detected from the checkpoint
  itself ([what is tested](#tested-models)).
- **Sizes itself to your machine.** At load it derives the context window, how many
  layers stay in VRAM and how large its caches are.
- **Reuses context between turns.** When a request repeats the previous prompt, only the
  new part is processed.
- **Tells you what happened.** Truncated output is reported as such, and every run writes
  logs you can attach to a bug report.

## How it works

```
  NVMe SSD  ──read──►  host RAM  ──PCIe──►  GPU VRAM  ──►  next token
  (the whole model)    (caches)             (pinned layers + KV cache)
```

A model is a stack of layers. For each token, the GPU runs them in order. Vaayu loads the
layers that are not already in memory just before they are needed, and frees them after.
Reading from disk is the slow part, so most of the engine is about reading less, or
reading while the GPU is busy:

| technique | what it does |
|---|---|
| **Prefetching** | reads the next layer from disk while the GPU computes the current one |
| **`io_uring` direct reads** | the native `vaayu_rust` extension reads weights without going through the OS page cache |
| **Layer pinning** | keeps as many layers as fit permanently in VRAM, so they are never re-read |
| **Expert-aware streaming** (MoE) | reads only the experts the router picked for this token, and caches the popular ones |
| **RAM caching** | holds weights that do not fit in VRAM in host memory |
| **Quantization** (EXL3) | smaller weights, so fewer bytes per token |
| **Prefix caching** | reuses the KV cache of the previous turn |
| **Speculative decoding** | guesses several tokens and checks them all in one pass |

The details are in the [architecture guide](documentation/architecture.md) and the
[MoE streaming guide](documentation/moe_expert_aware_streaming.md).

## Must know before you start

### Requirements

| | |
|---|---|
| OS | Linux, x86-64 |
| GPU | NVIDIA with CUDA. Developed and measured on 16 GB |
| RAM | measured on 32 GB |
| Disk | NVMe SSD. Its read speed sets your token speed for streamed models |
| Software | Python 3.12, CUDA Toolkit 12.x or 13.x, gcc/g++ |

### Vaayu needs the machine to itself

Vaayu decides **once, at load,** how much to keep in memory, based on what is free at that
moment. Anything another process holds is weight Vaayu must re-read from disk on every
token. The cost of keeping nothing resident was measured at **1.27× to 13× slower**,
depending on the model.

- Stop other model servers, notebooks, training jobs and GPU containers first.
- Freeing memory after Vaayu has started does nothing until you restart it.
- By default, if another process holds GPU memory, the server waits up to two minutes for
  it to be released, then **refuses to start** and prints the commands that free it.

[How to check and clear the machine](documentation/setup_and_speed_guide.md#before-you-start-give-vaayu-the-machine)

### Disk space and your downloaded files

On first load, Vaayu writes a per-layer copy of the checkpoint (`splitted_model/`), so
**allow room for a second copy** of the model. Your original files are kept unless you set
`DELETE_ORIGINAL = True`, which is irreversible.

### Security

The server has **no authentication, TLS or rate limiting**. It listens on `127.0.0.1` by
default. Do not expose it to a network you do not control. For remote access, see
[remote access](documentation/remote-access.md).

### Tested models

Recorded on the reference machine (16 GB VRAM, 32 GB RAM, NVMe). Ranges cover different
runs and settings.

| model (all EXL3-quantized except the first) | size on disk | recorded decode speed |
|---|---|---|
| 1B dense, unquantized, fits entirely in VRAM | 12 GB | about 80–110 tok/s |
| 35B MoE (3B active) | 52 GB | about 15 tok/s |
| 70B dense | 39 GB | about 0.17–0.28 tok/s; about 0.86 with a small draft model |
| large MoE (256 experts) | 135 GB | about 1.5–1.8 tok/s |

Other formats (unquantized MoE, int4, MXFP4) have run on Vaayu before but are not tested
at the moment. If one misbehaves, please [report it](#reporting-a-problem).

### What speed to expect

The table above gives reference points, not promises: your model, SSD, GPU slot and
context length all change them. The first request also takes longer than later ones. If your model can fit in VRAM, that is the fastest option by far. See
[making it faster](documentation/server.md#7-making-it-faster).

## Quick start

```bash
git clone https://github.com/archish9/Vaayu.git
cd Vaayu

uv venv venv --python 3.12 --seed    # --seed is required
source venv/bin/activate
bash install.sh                      # compiles CUDA kernels; takes a while
```

Create `vaayu/server/config_local.py` and point it at a downloaded model:

```python
MODEL_PATH = "/path/to/your-model"
```

Start the server (it takes no command-line arguments):

```bash
python -m vaayu.server
```

Send a request once it reports that it is listening. Large models take minutes to load.

```bash
curl -sN localhost:9999/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "vaayu",
  "session_id": "agent-1",
  "messages": [{"role": "user", "content": "write a binary search in Python"}]
}'
```

**Full instructions:** [setup and hardware guide](documentation/setup_and_speed_guide.md),
including the GPU slot and SSD settings that affect speed.

## Using the server: the essentials

Vaayu differs from the OpenAI API in a few deliberate ways:

1. **Send a `session_id`** (or OpenAI's `user`). It is required by default; a request
   without one gets `400`. Give each independent agent its own. If your client cannot send
   either, set `REQUIRE_SESSION_ID = False`.
2. **Responses stream by default.** Without streaming, nothing arrives until the last
   token, which can take a very long time.
3. **Omit `max_tokens`.** The model then runs until it is done. Check `finish_reason`:
   `length` means the output was cut off.
4. **Resend the full history every turn.** That is what lets the prefix cache work.
5. **Thinking is off by default.** Send `"enable_thinking": true` to turn it on.

Endpoints: `POST /v1/chat/completions`, `GET /v1/models` (shows the real context size),
`GET /health`.

All settings live in [`vaayu/server/config.py`](vaayu/server/config.py). Put your own
values in `config_local.py`, which git ignores. Every request field, setting and example is
in the [server reference](documentation/server.md).

## Limits

- One model per process. Changing model means restarting.
- One generation runs at a time by default; other requests queue, then get `503`.
- No `/v1/completions`, no MCP client (MCP belongs in your agent).
- Text only: no image or audio input.
- Tool calling works only if the model's chat template supports it. Some models' tool calls
  only come back as structured `tool_calls` with streaming off ([details](documentation/server.md#66-tool-support-depends-on-the-model)).
- Context size depends on the model and your free memory.

## Documentation

| I want to… | read |
|---|---|
| install Vaayu and tune the hardware | [Setup and hardware guide](documentation/setup_and_speed_guide.md) |
| run the server and connect an agent | [Server reference](documentation/server.md) |
| decide which settings to change | [Tuning guide](documentation/TUNING.md) |
| call Vaayu from Python | [Parameter reference](documentation/parameters.md) |
| quantize a model to EXL3 | [Quantization guide](documentation/quantization_and_strategies.md) |
| reach the server from another device | [Remote access](documentation/remote-access.md) |
| understand the internals | [Architecture](documentation/architecture.md) |
| see everything else | [Documentation index](documentation/README.md) |

## Reporting a problem

Zip the newest run directory and attach it (`logs/latest` points to it):

```bash
zip -r vaayu-report.zip logs/run-<timestamp>/
```

It holds the machine and configuration snapshot (`env.json`), the server output
(`server.log`), one row per request (`requests.jsonl`) and per-session logs.

**What is redacted.** The folder is designed to hold no prompt or completion text, and
model paths in `env.json` are replaced by a name and a hash. It is not fully anonymous: an
`error` row in `requests.jsonl` carries the exception message and full traceback, which can
name absolute paths on your machine. Look through the files before sending them.

**If the server will not start,** there is no run directory. Run this and paste the output:

```bash
python -m vaayu.server.diagnose
```
