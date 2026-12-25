# Server reference

Vaayu runs as a long-lived, OpenAI-compatible HTTP server. Install it first with the
[setup guide](setup_and_speed_guide.md).

## Contents

1. [Starting the server](#1-starting-the-server)
2. [Endpoints](#2-endpoints)
3. [Configuration reference](#3-configuration-reference)
4. [Request body reference](#4-request-body-reference)
5. [Examples](#5-examples)
6. [Using it from a coding agent](#6-using-it-from-a-coding-agent)
7. [Making it faster](#7-making-it-faster)
8. [Limits](#8-limits)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Starting the server

The server takes **no command-line arguments**. Put your settings in
`vaayu/server/config_local.py` (ignored by git; it overrides
[`config.py`](../vaayu/server/config.py)):

```python
MODEL_PATH = "/path/to/your-model"
```

Then, from the repository root:

```bash
source venv/bin/activate
python -m vaayu.server
```

Loading takes seconds for a small model and minutes for a large one. The server is ready
when it prints lines like these:

```
[Vaayu-Server] loaded in 15.8s; derived max_seq_len=8192
INFO:     Uvicorn running on http://127.0.0.1:9999
```

- **Stop it** with `Ctrl-C` or `SIGTERM`.
- **One model per process.** To change model, restart.
- **Desktop Linux:** for long runs use the [systemd service](remote-access.md#recommended-run-vaayu-as-a-systemd-service).
  A server started in a terminal can be killed by `systemd-oomd` under memory pressure.

## 2. Endpoints

| method | path | purpose |
|---|---|---|
| `POST` | `/v1/chat/completions` | generation, streaming or not |
| `GET` | `/v1/models` | the loaded model, its context size (`max_seq_len`), its re-servable chain length (`safe_prefix_chain`) and speculative decoding status |
| `GET` | `/health` | readiness, VRAM, queue depth, prefix cache and batching statistics |

In `/health`, `prefix_cache` reads like
`1hit/1miss/0evict hit_rate=50% saved=52/104 tok (50%)`. `saved` is the share of prompt
tokens that did not have to be processed again. Some counters appear only when they are
not zero: `borrow=N` (a session reused another session's prefix), `recurrent_partial=N`
(a partial match the model's architecture cannot reuse), `declined=N` (a cached prefix
was found but there was not enough free VRAM to restore it, so the whole prompt was
processed again) and `cap_evict=N` (pooled sessions dropped because the memory cap the
server runs under left the pool less room than it was holding — those sessions pay a
full prompt again on their next turn; raise the cap or lower `MAX_SEQ_LEN`).

### `safe_prefix_chain`: how long a context can be re-served

Both `GET /health` (`safe_prefix_chain.tokens`) and `GET /v1/models`
(`data[0].safe_prefix_chain.tokens`) carry it. It publishes **two different facts**, and
they behave differently:

- **`tokens` — the capability, and it is BOOT-STABLE.** How long a context this server
  can serve, cold and then repeatedly. No per-request quantity enters it, so **a client
  may read it once at startup and hold it for the whole run.**
- **`pooled_concurrency` — live, and it must NOT be latched.** How many such chains the
  prefix pool can hold *right now*. It moves with host-RAM pressure and refreshes only
  when a request runs.

```json
"safe_prefix_chain": {
  "tokens": 8192,
  "binding_constraint": "max_seq_len",
  "derived_from": {"max_seq_len": 8192, "prefix_sessions": 3,
                   "pool_budget_bytes": 2800000000,
                   "pooled_kv_bytes_per_token": 253952.0,
                   "compress_bits": 9, "packing_ratio": 0.6053,
                   "ratio_source": "measured", "fixed_bytes_per_entry": null},
  "pooled_concurrency": {"chains_at_full_length": 1, "prefix_sessions": 3,
                         "tokens_per_session": 6071, "state": "derived"}
}
```

**Those figures are illustrative — the budget is invented and the per-token cost and
ratio are not a result for your model.**

**`tokens` is `max_seq_len`: the window Vaayu derived is also its cold-first-request
limit.** The VRAM plan reserves the peak of a full-length prefill and refuses at load
any `MAX_SEQ_LEN` above what that reserve covers, so a cold first request at the
advertised length is *planned for*, not hoped for. Verified on device (MiniMax-M2.7
EXL3, `MAX_SEQ_LEN=32768`, 2026-12-19): a **32,607-token cold first request served** —
HTTP 200, 176.68 s to first token — and the same prompt was re-served from the pool in
**2.66 s**. Two conditions on that: it held the GPU alone (**54 MiB** of VRAM were free
at the peak, so a foreign process on the card can take it over the edge — see
`EXCLUSIVE_GPU_MIN_MIB`), and a long cold request is **slow, not fast**.

**Its unit is one pooled chain of tokens, not a window** — compact when your chain
reaches it; do not multiply it by a fraction. Above it the request is refused with an
HTTP 400 (`max_seq_len` is the same number).

**`pooled_concurrency` is the pool's side of it, and a different limit entirely.**
`tokens_per_session` is `(pool budget / PREFIX_SESSIONS - fixed bytes per entry) /
packed bytes per token` — the chain length at which all `PREFIX_SESSIONS` sessions keep
their reuse at once — and `chains_at_full_length` is how many `tokens`-long chains the
live budget holds (`0` is a real answer). The pool budget is *the memory available to
the pool right now — live free memory plus what the pool itself already holds — minus
the host reserve*. **That budget is re-sized against live free memory on every request
Vaayu serves, so these figures move within a run as well as from boot to boot** — they
fall when the box (or the memory cap Vaayu runs under) has less room to give, and rise
again when the room comes back.

**Exceeding the two limits costs different things.** Exceeding `tokens` is an HTTP 400.
Exceeding what the pool can hold is **not** refused and does not shorten anything: the
pool never truncates a chain and keeps at least one entry at any budget, so the cost is
that a displaced session loses its cross-turn reuse and pays a full prefill again. So
read `pooled_concurrency` to predict *reuse*, and `tokens` to size *requests*.

`state` says whether the pool figures could be derived at all: `derived`, or
`prefix_cache_disabled`, `prefix_pool_below_one_session`, `pooled_kv_cost_unknown`,
`underived` — in which cases both of its token figures are `null`. `tokens` is
unaffected; a server with the prefix cache off still serves its full window.

The packed bytes per token start from an
analytic estimate and switch to the pool's measured value once an entry exists, but
only on a compressed pool (`compress_bits` set); `ratio_source` then reads `analytic`
or `measured`. If the packing ratio cannot be computed at all it falls back to 1.0, the
uncompressed worst case, and `ratio_source` reads `analytic_unpacked`. The whole object
is recomputed on every GET, so nothing in it is stale.

**With KV spill on** (`KV_SPILL`) a pooled entry keeps most of its spilled layers' KV in the
spill file on the SSD, so the pool figures price one entry by spill's upper bound on its host
RAM, uncompressed even under `PREFIX_COMPRESS`: `packing_ratio` is 1.0 and `ratio_source`
reads `analytic` (`analytic_unpacked` on a compressed pool). `tokens_per_session` is the whole
window when that bound fits one session's share of the pool, and otherwise the share divided by
all layers' bytes per token; `chains_at_full_length` is the budget divided by the bound at the
full window.

`fixed_bytes_per_entry` is what a pooled entry costs *on top of* its per-token KV. On a
hybrid model (linear-attention layers) that is the conv/recurrent state the cache
carries, which does not grow with context and which the per-token figure leaves out;
the pool is what charged it, so the pool is what reports it. It is `0` on an ordinary
cache — measured, a compacted entry is its KV to the byte — and `null` when the pool is
still empty on a model that *does* carry such a term, i.e. the one case where
`pooled_concurrency.tokens_per_session` is above what the pool can hold. It settles on the next GET after the first turn is
stored. On a compressed pool it is `null` and nothing is charged: the measured
bytes/token already folds it in, and compression is dropped on every cache that carries
one. **Measured on Qwen3.6-35B-A3B-EXL3: 33,423,360 bytes, i.e. 1,632 tokens of that
model's KV, per entry.** **There is no knob** — it is derived, exactly like
`max_seq_len`'s own advertisement.

`binding_constraint` says why `tokens` has the value it has:

| value | meaning | is `tokens` a derived bound? |
|---|---|---|
| `prefix_pool_capacity` | the pool, split across `PREFIX_SESSIONS`, holds fewer tokens per session than `max_seq_len` | **yes** — the number to use |
| `max_seq_len` | the pool could hold the full window per session; the window is the limit | yes (equals `max_seq_len`) |
| `prefix_pool_below_one_session` | the budget is under one token's worth per session | `tokens` = the window; deliberate, because the pool keeps one entry regardless of budget, so single-session reuse still works while concurrent reuse does not |
| `prefix_cache_disabled` | no prefix pool, so there is no pooled-chain constraint | `tokens` = the window, which is correct here |
| `pooled_kv_cost_unknown` | the per-token KV cost could not be read | **no** — `tokens` is the hard window, meaning "no advice available" |
| `underived` | something else was unreadable, or `PREFIX_SESSIONS` is 0 on a live pool | **no** — `tokens` is the hard window, meaning "no advice available" |

`derived_from` always carries the same eight keys (`max_seq_len`, `prefix_sessions`,
`pool_budget_bytes`, `pooled_kv_bytes_per_token`, `compress_bits`, `packing_ratio`,
`ratio_source`, `fixed_bytes_per_entry`), `null` where unknown or not applicable.

## 3. Configuration reference

Every setting is a constant in [`config.py`](../vaayu/server/config.py). Override it in
`config_local.py` and restart. The defaults are meant to be right; most users set only
`MODEL_PATH`. Measurements behind each default are in
[`vaayu/server/README.md`](../vaayu/server/README.md).

### Serving

| constant | default | what it does |
|---|---|---|
| `MODEL_PATH` | `""` | model directory. **Required** |
| `SERVED_MODEL_NAME` | `None` | the model `id` clients see. `None` uses the model path |
| `HOST` | `"127.0.0.1"` | bind address. See [remote access](remote-access.md) before changing it |
| `PORT` | `9999` | port |
| `DEVICE` | `"cuda:0"` | GPU to use |
| `QUEUE_DEPTH` | `8` | requests that may wait before the server answers `503` |
| `REQUIRE_SESSION_ID` | `True` | reject requests that name neither `session_id` nor `user` |
| `REQUIRE_EXCLUSIVE_GPU` | `True` | refuse to start while another process holds GPU memory on `DEVICE` (after waiting `EXCLUSIVE_GPU_WAIT_S`). `False` only warns |
| `EXCLUSIVE_GPU_MIN_MIB` | `256` | smaller GPU holders are reported but do not block the start |
| `EXCLUSIVE_GPU_WAIT_S` | `120` | how long to wait for a GPU holder to let go before refusing. `0` refuses at once |
| `DELETE_ORIGINAL` | `False` | `True` deletes your downloaded weight files after Vaayu has made its per-layer copy. **Irreversible**, and it follows symlinks into the Hugging Face cache. Turn on only after the model has loaded and served |
| `ENABLE_THINKING` | `False` | let the model produce a reasoning block before answering |
| `DEFAULT_STREAM` | `True` | stream when a request does not say |
| `SSE_KEEPALIVE_S` | `10` | seconds of silence before a heartbeat is sent on a stream. `0` disables it |
| `LOG_DIR` | `"logs"` | where run directories are written |
| `CAPTURE_STDIO` | `True` | also write console output to `server.log` |
| `LOG_ROTATE_MB` | `50` | log file size before rotation |

### Speed

| constant | default | what it does |
|---|---|---|
| `MAX_PINNED_LAYERS` | `-1` | layers kept in VRAM. `-1` fills the free space; `0` keeps no transformer layers and is up to 13× slower |
| `ENABLE_PREFIX_CACHE` | `True` | reuse the previous turn's work. Leave on |
| `AUTO_PREFIX_MATCH` | `True` | when a request's session has nothing cached yet (or it names no session), reuse the longest matching prompt start from another session, such as a shared system prompt |
| `PREFIX_SESSIONS` | `3` | sessions to reserve prefix-cache memory for ([tuning](TUNING.md#3b-prefix_sessions)) |
| `PREFIX_COMPRESS` | `None` | `9` fits about 1.6× more sessions in the cache ([tuning](TUNING.md#2-prefix_compress)) |
| `ENABLE_KV_PERSIST` | `False` | keep the prefix cache on disk across restarts |
| `KV_PERSIST_DIR` | `None` | where; `None` means `~/.cache/vaayu/kv`. May use up to half that disk's free space |
| `KV_PERSIST_SYNC` | `False` | flush each entry to disk at once (safer on power loss, slower) |
| `MAX_SEQ_LEN` | `None` | context size. `None` picks the largest that fits ([tuning](TUNING.md#3c-max_seq_len)) |
| `PREFILL_CHUNK_SIZE` | `512` | prompt tokens processed per step |
| `KV_SPILL` | `"auto"` | dense models on CUDA only: keep part of the KV cache on the SSD so more layers stay in VRAM or the context grows. `False` turns it off ([tuning](TUNING.md#3d-kv_spill)) |
| `KV_SPILL_DIR` | `None` | where the spill file goes; `None` means `~/.cache/vaayu/kv-spill`. Must be on an SSD, not tmpfs |
| `KV_CACHE_MODE` | `"auto"` | leave as is. `"fp16"` turns the prefix cache off |
| `ATTN_IMPLEMENTATION` | `None` | `None` prefers `flash_attention_2`, then `sdpa`, then `eager` |
| `DRAFTER_MODEL_PATH` | `None` | small draft model for speculative decoding |
| `USE_PROMPT_LOOKUP` | `"auto"` | speculative decoding from the prompt itself. `"auto"`: on for dense, off for MoE |
| `DRAFT_TOKENS` | `5` | tokens guessed per speculative step |
| `DECODE_TOP_K` | `None` | MoE only, **changes output**. `"auto"` measures a faster expert count ([tuning](TUNING.md#5c-decode_top_k)) |
| `DECODE_TOP_K_BUDGET` | `0.035` | quality cost `"auto"` may spend |
| `RAM_CACHE_BUDGET_GB` | `None` | RAM for layers that do not fit in VRAM (dense only). `None` derives it |
| `KEEP_AWAKE` | `"auto"` | keep the CPU responsive during generation ([tuning](TUNING.md#5b-keep_awake-and-pin_engine_threads)) |
| `PIN_ENGINE_THREADS` | `True` | run engine threads on performance cores |
| `MAX_BATCH_SIZE` | `1` | requests run together. Only works when attention resolves to `sdpa` (set `ATTN_IMPLEMENTATION = "sdpa"`). Keep `1`, see [6.3](#63-concurrency) |
| `BATCH_WAIT_MS` | `50` | how long a batch waits for more requests |
| `ENABLE_EXPERT_USAGE` | `False` | MoE diagnostics. Speed cost not measured |
| `NVME_MAX_SQES_PER_ENTER` | `2` | **Not a speed setting.** Workaround for a Linux kernel bug (CVE-2026-64017) that can hang the machine. **The real fix is a patched kernel** (`linux-hwe-7.0` 7.0.0-28 or later); after that set `0`. Measured caveat (2026-11-17): the kernel function `nvme_queue_rqs` is still entered with the workaround on, so do not use that to check it |
| `NVME_MAX_CHUNKS_PER_WAVE` | `0` | limits how many pieces one disk read is split into. Leave at `0` |

## 4. Request body reference

`POST /v1/chat/completions`. Unknown fields are ignored, not rejected.

| field | default | notes |
|---|---|---|
| `model` | required | any string; the server has one model |
| `messages` | required | standard `role` / `content`, plus `tool_calls` and `tool_call_id`. Text only |
| `session_id` | required* | names the conversation for the prefix cache. *OpenAI's `user` is accepted instead |
| `user` | | used as the session when `session_id` is absent |
| `max_tokens` | none | **leave it out** (below) |
| `stream` | `true` | server default, unlike OpenAI |
| `stream_options.include_usage` | `false` | adds token counts to the last chunk. A streaming client must send it to receive `usage` at all, `prompt_tokens_details.cached_tokens` included |
| `temperature` | `0.0` | `0.0` is greedy |
| `top_p`, `top_k` | `1.0`, `0` | used only when `temperature` is above 0 |
| `stop` | `[]` | string or list |
| `tools` | none | OpenAI function definitions |
| `enable_thinking` | server setting | turn reasoning on or off for this request |
| `n` | `1` | only `1` is accepted; another integer is refused with a `400`, a value that cannot be read as an integer with a `422` |
| `seed` | none | makes sampling reproducible (below) |
| `tool_choice` | none | `"auto"` or `"none"`; see below |

**`seed`** seeds the random generator just before the model runs, so a given `seed`
always starts the same sequence of random draws. Two seeded requests give the same output
only when the model does the same work for both, and sending the same request twice
usually does not: the second reuses the first one's work (`ENABLE_PREFIX_CACHE`, which
reuses the previous turn's work), and the answer can differ. If you need the same
output from a repeated request, set `ENABLE_PREFIX_CACHE = False`; that gives up the reuse
that makes later turns fast. At
`temperature` `0.0` it changes nothing, since that is already deterministic. It must be an
integer from `-9223372036854775808` to `18446744073709551615` (`-2**63` to `2**64 - 1`),
or omitted. An integer outside that range is refused with a `400`; a value that cannot be read as an integer (`"abc"`, `1.5`, a list) is refused with a `422` and a `{"detail": [...]}` body instead of the usual error body. Two things to know. The generator is
shared by the whole server and is not restored afterwards, so a seeded request also
re-bases the draws of later requests that send no `seed`. And a seeded request always
runs alone, never in a batch, which matters only if you raised `MAX_BATCH_SIZE`.

**`tool_choice`** takes `"auto"`, `"none"` or nothing. The server cannot force or forbid a
tool call, so `"required"`, a named function (`{"type": "function", ...}`) or any other
value is refused with a `400`. `"none"` is accepted but **not enforced**: when `tools` is
also sent, the model may still call one, and the response carries a warning saying so.

**`kv_cache_mode`** and **`drafter_model_path`** are server settings, not per-request
fields. Sending them is not an error, but the request value is not used and the response
carries a warning. Set them in `config.py`.

A refused field gets the usual error body (`{"error": {...}}`, type
`invalid_request_error`). An ignored field is named in the warning, which is the
`warnings` field or the `: warning` comment line described under
[speculative decoding](#speculative-decoding). A request that sends only default values
gets no warning.

### `max_tokens`

Left out, the limit is whatever room remains in the context window, so the model stops
when it is done. A value you send can only lower that. A prompt that already fills the
window gets a `400` saying how many tokens to cut.

Leave it out **with streaming on**. Without streaming nothing is sent until the last
token, and your client may time out first.

Check `finish_reason`:

| value | meaning | what to do |
|---|---|---|
| `stop` | finished | use the output |
| `length` | **cut off** | do not treat as complete; continue the turn |
| `tool_calls` | the model called a tool | run it and send the result back |

## 5. Examples

### Streaming (default)

```bash
curl -sN localhost:9999/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "vaayu",
  "session_id": "agent-1",
  "messages": [{"role": "user", "content": "write a quicksort in Python"}]
}'
```

The stream starts with a comment line such as `: vaayu queue position 0`, then `data:`
chunks, then `data: [DONE]`.

### One JSON reply

```bash
curl -s localhost:9999/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "vaayu",
  "session_id": "agent-1",
  "stream": false,
  "max_tokens": 200,
  "messages": [{"role": "user", "content": "write a binary search in Python"}]
}'
```

### Tool calling

```bash
curl -s localhost:9999/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "vaayu",
  "session_id": "agent-1",
  "stream": false,
  "messages": [{"role": "user", "content": "what is in src/main.py?"}],
  "tools": [{"type": "function", "function": {
    "name": "read_file",
    "description": "Read a file",
    "parameters": {"type": "object",
                   "properties": {"path": {"type": "string"}},
                   "required": ["path"]}}}]
}'
```

If the reply has `finish_reason: "tool_calls"`, run the tool and send the history back with
the assistant's `tool_calls` message followed by
`{"role": "tool", "tool_call_id": "…", "content": "…"}`.

### `openai` Python SDK

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:9999/v1", api_key="not-used")
r = client.chat.completions.create(
    model="vaayu",
    user="agent-1",          # the session
    stream=False,
    messages=[{"role": "user", "content": "write a binary search"}],
)
print(r.choices[0].finish_reason)
print(r.choices[0].message.content)
```

## 6. Using it from a coding agent

### 6.1 Leave `max_tokens` out

Many agent frameworks set it to 1024 or 4096. Turn that off, and handle
`finish_reason: "length"`.

### 6.2 Resend the full history every turn

The prefix cache reuses the longest matching start of the prompt, so do not trim or
rewrite earlier messages. If you must trim, remove from the end.

Give each independent conversation its own `session_id` and keep it. The response header
`x-vaayu-session-id` shows what was used; `(auto)` means your id did not arrive.

You can see whether the prefix held without asking the server: every response that
carries `usage` has `prompt_tokens_details.cached_tokens`, how many prompt positions
the prefix cache served for THIS request. `prompt_tokens - cached_tokens` is what was
actually prefilled. A turn that sends 7,517 tokens and reads `cached_tokens: 44` has
lost its prefix (a changed system prompt, a re-ordered file), whatever the latency
looked like. It is a standard OpenAI field, always on, with no knob; on a streaming
request it arrives in the final chunk only if you send `stream_options:
{"include_usage": true}`. `langchain_openai` surfaces it as
`usage_metadata.input_token_details.cache_read` on both paths. On a full match it reads
`prompt_tokens - 1`, never `prompt_tokens`, because the engine always re-runs the last
prompt token. It is the number of positions the restored cache actually holds, asked of
the cache rather than taken from the match: until 2026-12-08 a turn whose prompt
contained the whole of the previous one, reply included, read 1 too high
(`CACHED-TOKENS-ONE-LENGTH-OVERREPORT` — every such turn on a recurrent /
linear-attention model, which can be served no other way). A real cold turn reports `0`, or a few dozen
for the shared chat-template header. When your request runs inside a multi-member batch
the underlying counter belongs to no single stream, so the `prompt_tokens_details`
block is absent rather than wrong. A lone request always gets it, whatever
`MAX_BATCH_SIZE` is.

Some architectures (models with linear-attention layers, and models that allocate their
whole cache up front) are stricter: reuse happens only when the new request contains the
previous prompt **and** reply unchanged. `/health` counts the refused partial matches as
`recurrent_partial=N`. On models with an up-front cache, reuse also needs thinking off.

### 6.3 Concurrency

One generation runs at a time; others wait in a queue of `QUEUE_DEPTH`, and beyond that get
`503` with `Retry-After`. Retry those.

`MAX_BATCH_SIZE` can run requests together, but it is off by default: it helped some models,
slowed others, can run out of VRAM, turns the prefix cache off for linear-attention models,
and has a known bug where a failed batched turn can leave a bad cache entry. Keep `1`
unless you have measured your own workload.

### 6.4 Context size

Read `max_seq_len` from `/v1/models` and budget against it. It depends on your model and
free memory. On a small value, keep tool schemas short and read files in pieces.

For a context you will re-send turn after turn, budget against
`data[0].safe_prefix_chain.tokens` — the length that can be served cold and then
repeatedly. It is **boot-stable**, so reading it once at startup is correct (§2). What
you must NOT latch is `safe_prefix_chain.pooled_concurrency`: that tracks live free
memory, falls during a run and rises again, and tells you how much cross-turn **reuse**
to expect — not how long a request may be (§2).

### 6.5 MCP

Vaayu has no MCP client. Your agent connects to MCP servers and passes their tools as
`tools`.

### 6.6 Tool support depends on the model

It is detected from the model's chat template. A model without tool support answers a
`tools` request with `400`.

Most templates wrap a tool call in marker tags. A few (Llama's, for example) write the call
as bare JSON with no marker. With those, a **streamed** tool call also arrives as ordinary
text in `content`, because there is nothing to recognise it by until the end. For such
models, send tool turns with `"stream": false`.

### 6.7 Tool calls and cancelling

For marked formats, a streamed tool call is held back and sent once, complete, never in
fragments. While the model writes it, the stream carries empty heartbeat chunks every
`SSE_KEEPALIVE_S`.

Closing the connection stops generation within about a second.

A request that is still in prefill when the server is told to stop is cancelled there, and
the server says so rather than reporting a fault of its own: `stream: false` gets **`503`
with `Retry-After` and `"type": "server_shutting_down"`** — retry it. `stream: true` cannot
be given a status (the headers are already sent), so it gets a final error event carrying
the same message, then `data: [DONE]`. The openai and langchain-openai clients raise on
both. **The message repeats the status in its text** — an SSE error event has no status of
its own, and a client that classifies one (to decide whether to retry) has only the text to
read. A request whose own client had already gone away gets `499` instead; nothing is
listening on that socket by then.

### 6.8 When a stream fails after it has started

A streamed response commits to `200` on its first byte, which leaves before the model is
asked for anything. So **every later failure arrives as an error event followed by
`data: [DONE]`, never as a status** — `"type": "server_busy"` for a full queue,
`"server_shutting_down"` for a stop, `"internal_error"` for a fault of the server's. The
status code the same failure would have had on `"stream": false` is repeated **in the
event's message text**, in brackets: `... (503)`, `... (500)`. An SSE event carries no
status of its own, so for a client that decides whether to retry, that text is the only
thing there is to read.

The openai and langchain-openai clients raise on any of these events, as `openai.APIError`.

One limit worth knowing: a failure in the *last* chunks of a stream — the usage block, or a
tool call the server could not serialise — is reported on the wire like any other, but the
request's row in `requests.jsonl` was already written by then and records the generation as
a success. The generation did finish; only delivery of its tail did not. The error event and
the server log are where that shows.

## 7. Making it faster

In order of effect:

1. **Use a model that fits in VRAM.** It never reads from disk (80–110 tok/s was recorded
   for a 1B dense model).
2. **Free the machine** before starting ([how](setup_and_speed_guide.md#before-you-start-give-vaayu-the-machine)).
3. **Keep `MAX_PINNED_LAYERS = -1`.** Recorded gain over `0`: 13× small dense, 2× streamed
   MoE, 1.27× 70B dense.
4. **Use EXL3-quantized weights** ([how](quantization_and_strategies.md)).
5. **Keep the prefix cache on and large enough** ([tuning](TUNING.md)).
6. **Use speculative decoding** where it pays (below).
7. **Check the hardware**: GPU slot and SSD ([setup guide](setup_and_speed_guide.md)).

### Speculative decoding

| model | option | recorded gain |
|---|---|---|
| dense | `DRAFTER_MODEL_PATH` with a small model of the same family (identical vocabulary) | 5.57× on a streamed 70B |
| dense | prompt lookup, on by default | 1.94× on the same |
| MoE | prompt lookup, off by default | 1.31× on one model; slower on another |

Requests that use `temperature` above 0, or `stop`, run without speculation. The server
says so in its log and in the response: a `warnings` field, or a `: warning` comment line
when streaming. Ignored request fields use the same two channels. Models with recurrent (linear-attention) layers cannot use speculation.

### Turning it on

For an MoE model:

```python
# vaayu/server/config_local.py
USE_PROMPT_LOOKUP = True
DRAFT_TOKENS = 3
```

A runtime gate tries it and switches it off if it does not pay; finding out costs a little
on the first requests. Keep thinking off. It helps mostly when output copies the prompt,
such as editing a file.

Check `GET /v1/models`: `speculative.active` says whether it is running, and
`speculative.calibration.decision` is `run`, `off_acceptance` (does not pay),
`off_union` (does not fit in memory) or `off_no_routing` (please report it).

A weighted drafter is refused on MoE models when it does not fit.

## 8. Limits

- One model per process; no hot swap.
- One generation at a time by default; `n=1` only; no continuous batching.
- No `/v1/completions`, no fill-in-the-middle, no Anthropic API format, no MCP client.
- **No authentication, TLS or rate limiting.** Keep it on `127.0.0.1` or put a proxy in front.
- Text only.

## 9. Troubleshooting

| symptom | fix |
|---|---|
| `refusing to load -- the GPU is not exclusive` | run the commands the message prints. Use `docker stop` for containers |
| `400` about a missing session | send `session_id` or `user` |
| `400` naming a token count | shorten the prompt by that amount |
| `400` about tools | the model's template does not support tools |
| `400` or a startup warning naming `encoding/encoding_dsv4.py` | download the model's full repository including `encoding/` |
| `422` on `n` | only `n=1` |
| `200` carrying an error event instead of content | the stream had already started, so the failure could not be a status; the event's message names the status it would have been (§6.8) |
| `503` with `"type": "server_busy"` | queue full; retry |
| `503` with `"type": "server_shutting_down"` | the server was stopped while this request was still in prefill; retry once it is back |
| `499` | your own client had already closed the connection |
| non-streaming request times out | use `stream: true` or set `max_tokens` |
| much slower than expected | check `MAX_PINNED_LAYERS = -1`, other GPU processes, and the [setup guide](setup_and_speed_guide.md) |
| `/health` says `"prefix_cache": "disabled"` | set `KV_CACHE_MODE = "auto"` |
| warning `prefix pool over capacity` | see [tuning](TUNING.md#2-prefix_compress) |
| load warning `prefix cache budget ... is below ONE full-length entry` | a second long session will evict the first and the machine may swap. Lower `MAX_SEQ_LEN`, free RAM, or set `PREFIX_COMPRESS = 9` |
| warning about persistent buffers with no tensor | see [missing buffers](missing_buffers.md) |
| drafter refused at load | it must have the same vocabulary size as the model |
| server will not start | run the diagnose command below |

### Diagnosing without starting the server

```bash
python -m vaayu.server.diagnose
```

It prints your environment without loading weights and flags common problems.

## Logs and reporting problems

Each run writes its own directory; `logs/latest` points to the newest. Old ones are not
deleted automatically.

| file | contents |
|---|---|
| `env.json` | machine, GPU, disk, settings, derived budgets, startup warnings |
| `server.log` | everything the server printed |
| `requests.jsonl` | one row per request, including failed and cancelled ones |
| `arrivals.jsonl` | one line per request the moment its id is minted, before any refusal check — `ts`, `id`, `session`, `stream`, a null `prompt_tokens` and `sink_recoveries`, and nothing else. It is the other half of `requests.jsonl`, which is written when a request **ends**: an `id` here with no `requests.jsonl` row is a request that never ended. Read it after the server has stopped or been idle, or a request still running looks the same |
| `stalls.log` | one `stallwatch armed request_id=… prefill_gap_s=… decode_gap_s=…` line per request — that is the **normal** content, so a healthy run has a line per request and nothing else — plus an all-threads Python traceback whenever a request stops producing tokens for longer than its own measured pace explains. A traceback **body** is the abnormal thing to look for. Two kinds: the primary one is a bare `Timeout (H:MM:SS)!` followed by `Thread 0x…` blocks and **no** request id and no gap (it is written from a C thread, which is what lets it fire while a native call holds the GIL) — the `stallwatch armed` line above it is what names its request, and that works because only one request is watched at a time; the secondary one is headed by `stallwatch python-arm request_id=… no token for …s (limit …s)` and contains a `Current thread 0x…` line. Absent entirely when the detector is off. Controlled by `STALL_DUMP` in `vaayu/server/config.py` and on by default |
| `sessions/<id>.log` | the log split by session |

To report a problem, zip `logs/run-<timestamp>/` and attach it. The folder is designed to
hold no prompt or completion text, and model paths in `env.json` are redacted. Two files
hold tracebacks, which can name paths on your machine: an `error` row in `requests.jsonl`,
and every block in `stalls.log` — a stall dump is a snapshot of what each thread was
executing, so it carries file paths and function names from Vaayu, your Python install and
your machine's own directory layout. It does **not** carry prompt or completion text. Look
before sending.

Reading `server.log`:

- `gb_tok=` is the amount of data requested from the NVMe disk for one token.
- `rss=` is sampled on the first pass and every 32nd after that.
- `[Vaayu-Server] deferred hygiene: <N> ms` is memory cleanup run after a response.
- `vaayu_telemetry.json` is no longer written; library users can call
  `model.telemetry.dump_json(path)`.

Every field is described in the [log field reference](log_reference.md).
