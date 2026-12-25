# Vaayu Server — configuration reference

The server takes **no command-line arguments**. Every value lives in
[`config.py`](config.py); edit it and start:

```bash
./venv/bin/python -m vaayu.server
```

`MODEL_PATH` is the only required value. With it empty the server exits and tells you
which file to edit.

**Full HTTP reference** — endpoints, request fields, curl examples, agent-integration
checklist: [`documentation/server.md`](../../documentation/server.md).

---

## Where to put your values

| file | tracked by git | purpose |
|---|---|---|
| `config.py` | yes | the documented defaults, shared by everyone |
| `config_local.py` | **no** (gitignored) | your machine's values — anything defined here shadows `config.py` |

`config.py` imports `config_local.py` last, so a local file only needs the lines it
changes:

```python
# vaayu/server/config_local.py
MODEL_PATH = "/path/to/your-model"
PORT = 8001
```

Keeping `MODEL_PATH` there means your checkpoint paths never land in a diff.

---

## Serving

| constant | default | what it does |
|---|---|---|
| `MODEL_PATH` | `""` | checkpoint directory. **Required.** |
| `SERVED_MODEL_NAME` | `None` | the `id` reported by `/v1/models` and echoed in responses. `None` uses the checkpoint path — set something short and stable so clients can hardcode it |
| `HOST` | `"127.0.0.1"` | bind address. `"0.0.0.0"` to expose on the LAN |
| `PORT` | `9999` | |
| `DEVICE` | `"cuda:0"` | |
| `QUEUE_DEPTH` | `8` | waiting requests allowed before `503`. **One runs at a time regardless** |
| `LOG_DIR` | `"logs"` | each server process writes `<LOG_DIR>/run-<UTC time>/`, and `<LOG_DIR>/latest` points to the newest. In it, `server.log` gets **everything** the process emits — Python prints, uvicorn, and the `[vaayu_rust]` io_uring lines (captured at fd level, since Rust writes them straight to fd 2) — and `sessions/<session_id>.log` gets that session's share of the stream |
| `CAPTURE_STDIO` | `True` | `False` leaves the console untouched and writes only the per-session files |
| `LOG_ROTATE_MB` | `50` | `server.log` rolls to `server.log.1` past this. The io_uring trace is verbose — 230 MB in 30 minutes was measured on a MoE run |
| `DELETE_ORIGINAL` | **`False`** | after Vaayu's split copy of a checkpoint is verified complete (every layer has its `.safetensors` **and** its `.done` marker), delete the source shards it was split from — **39–66 GB per checkpoint** on the reference box. **OFF by default (S55-B)**: "complete" is not "loadable" — a split whose `.done` markers are all present can still fail to load (unsupported quant or architecture), and the delete fired regardless, destroying a fresh 111 GB download on first boot. **Irreversible** when on: recovery is a re-download, and the removal follows symlinks, so a shard linked into the shared HuggingFace cache takes the cached blob with it. Set `True` once a checkpoint loads and serves, to reclaim the duplicate. The server prints a line naming it before every load when on |
| `REQUIRE_SESSION_ID` | **`True`** | refuse a request naming neither `session_id` nor `user`. An unnamed request still gets reuse, but it keys on a hash of the prompt's first 64 tokens — so two agents sharing a system prompt land on one pool entry and evict each other, and reuse collapses to **zero**, not gradually. `False` allows unnamed requests |
| `REQUIRE_EXCLUSIVE_GPU` | **`True`** | refuse to start while another process holds GPU memory **on `DEVICE`**, naming each holder and the command that frees it. Budgets are derived once at load, so sharing is a permanent per-token tax — up to **13×** and invisible in the output. `False` warns and loads anyway. Compute processes only; your desktop is never listed |
| `EXCLUSIVE_GPU_MIN_MIB` | **`256`** | how much a holder must hold before it is worth refusing over. A bare CUDA context is 128 MiB, so `0` refuses the boot over any process that merely imports torch. Smaller holders are still reported |
| `EXCLUSIVE_GPU_WAIT_S` | **`120`** | how long to wait for a blocking holder to drain before refusing. The holder is usually a **prior Vaayu still releasing its VRAM**, so refusing is a permanent verdict on a transient condition — and under `vaayu.service`'s `Restart=always` that verdict became an invisible respawn loop: **2547 failed starts over two days, ~6.5 h of endpoint-down**, each a cold process paying the torch import to re-discover the same holder. Polls every 2 s, prints once on entry and once on clear, then refuses with a fresh report. Getting it wrong: too **low** and the loop returns; too **high** and a boot sits waiting while the GPU is genuinely busy with other work — and it must stay under the unit's `TimeoutStartSec` (600) or systemd calls the wait a failed start. `0` = refuse immediately (the pre-fix contract). Pairs with `RestartPreventExitStatus=3` in the unit, so a real refusal fails **once** instead of spinning |
| `DEFAULT_STREAM` | **`True`** | what `stream` means when a request omits it. **Not** OpenAI's `false`: a non-streaming response sends nothing until the last token, and an uncapped one on a slow checkpoint outlives every client. An explicit `"stream": false` still wins |
| `SSE_KEEPALIVE_S` | **`10`** | seconds of stream silence before the server breaks it with a heartbeat. The heartbeat is an empty-content data chunk (clients counting no-chunk timeouts see it) in both windows. Under heavy decode the real cadence can stretch to ~15 s. **Two windows are silent.** (1) the prefill/queue window, broken with an empty-content chunk. It is silent — nothing reaches the client between the opening role chunk and the first generated token: **26 s on a cold MiniMax-M2.7 load, minutes on a large agentic prompt** (prefill scales with prompt length). A reverse proxy or tunnel with an idle timeout (ngrok free, most load balancers: 30–60 s) drops the connection during that silence, so the client sees the stream die before any token. The chunk is legal SSE with no text and no `finish_reason`, resets both the proxy idle timer and the client's chunk timer, costs ~200 bytes per interval, and fires **only while output is stalled** — once tokens flow (every ~0.5 s even on the slowest target) none is sent. Getting it wrong: too **high** or `0` (off) re-exposes the drop on any prefill longer than the proxy's idle timeout, wasting minutes of compute on a retried request; too **low** is nearly free. (2) a **buffered tool call**: from the tool-call open marker to the end of the answer every delta is held back (partial tool-call JSON breaks clients that parse each delta), so the wire is silent for as long as the model generates inside the call — measured on a Rudra agent run (2026-11-08): 9 tokens of prose, then 620 tokens of call body at 1.91 tok/s = **300 s of silence with the engine healthy** (`io_wait 0.0 s`), and the client gave up. That window is broken the same way, with an **empty-content chunk**, not a comment, because a client that times out on "no chunk for N seconds" does not count comments; it carries no text and cannot end the stream. It does **not** save a stream dropped by a TOTAL-duration limit (bytes are flowing then) — only model choice or a shorter answer does |
| `ENABLE_THINKING` | **`False`** | let the model emit a reasoning block before the answer. Off: the trace costs the same tok/s as the answer. Templates with their own flag are told; one that hard-codes an open `<think>` (MiniMax-M2.7) gets the block closed for it — detected from the rendered generation prompt, never from a model name. Per-request override: `"enable_thinking": true` |

**Prompt format.** Every model is prompted through its tokenizer's own `chat_template`, except a
checkpoint that ships none on purpose: **DeepSeek-V4** is prompted by DeepSeek's own
`encoding/encoding_dsv4.py`, read in place from the checkpoint — download the **full** repository,
`encoding/` included, or every chat request is refused with a message naming the missing file.
Nothing is written into the model directory for this. A request carrying `tools` is refused for
DeepSeek-V4 (its tool-call format is not parsed yet).

**Tool calls.** The model's native tool-call tokens are translated into the OpenAI `tool_calls`
array (with `finish_reason: "tool_calls"`) before responding — there is no knob, and no model-name
table. The format is discovered at load by rendering a sentinel call through the checkpoint's OWN
chat template and reading the delimiters back (`derive_tool_format`). This handles any native shape:
JSON in a marker (Qwen2.5), bare JSON (Llama), and nested XML in either dialect — `name="x"`
attributes (MiniMax) or `<function=x>` equals (Qwen3.6). XML parameter values are coerced to the
types the request's `tools` schema declares. Marked formats also stream (`delta.tool_calls`); a
markerless bare-JSON format (Llama) is clean non-streamed but, when streamed, a call also appears as
`content` since there is no marker to buffer from — stream such models' tool turns at your own risk,
or call them non-streamed. A template that cannot render a tool call at all has its `tools` refused
rather than silently dropped.

## Stall dumps (`stalls.log`)

**A request that stops producing tokens writes a traceback.** Every failure of this shape so
far was diagnosed from *outside* the process — the systemd journal, `oomd`, a client's own
timeout — because the engine itself wrote nothing while it was stuck. These four knobs are
the fix: the next occurrence leaves a frame in `<run dir>/stalls.log` saying what every thread
was doing. (`stalls.log` also gets one `stallwatch armed request_id=… prefill_gap_s=…
decode_gap_s=…` line per request, which is its normal content; a traceback **body** is the
abnormal thing. The primary arm dumps from a C thread, so its body is a bare
`Timeout (H:MM:SS)!` with no request id and no gap — the `stallwatch armed` line above it is
what names its request, which works because only one request is watched at a time.)

It is a **progress-gap** detector, never a whole-request budget: the limit is the longest a
request may go **without a new token** — a prefill gap before the first token, a decode gap
after it — so a legitimately long generation is never dumped on. Both gaps are derived from
the EMAs (alpha 0.3) this server keeps over **completed** requests' own `requests.jsonl`
numbers, so they adapt to the loaded checkpoint and the box: no model literal is involved.

```
prefill gap = max(STALL_DUMP_PREFILL_FLOOR_S, STALL_DUMP_MARGIN x new_positions x s/position)
decode  gap = max(STALL_DUMP_DECODE_FLOOR_S,  STALL_DUMP_MARGIN x s/token)
```

The two floors are **separate knobs on purpose.** They answer different questions — how long a
*prefill* may be silent (minutes) against how long *decode* may be (a minute) — and one value
for both cannot serve either: at the prefill floor's 600 s nothing dumps until **ten minutes**
of token silence, which is after the client has already disconnected and stopped caring.

Two arms fire at the gap, deliberately asymmetric. The **C arm** is faulthandler's own timer
thread, which does not need the GIL — so it still dumps while a native call holds it
(measured: a 7.71 s GIL-holding call, 15/15 fires, while a Python poll thread got 1 of ~39
polls). It is re-armed per token, at most once per `gap/4`, so the alarm lands **0.75 × gap …
gap** after the last token — never late, with a ~25 % early-fire risk after a burst. The
**python arm** is a ~1 Hz daemon thread, at most one dump per request; it can be starved by
exactly the native call the C arm survives, and is kept because its dump carries a `Current
thread 0x…` line the C arm's does not — that is how you tell the two apart in the file. No
profiler is involved by design: a ptrace profiler corrupts Vaayu's native io_uring ring.

| constant | default | what it does |
|---|---|---|
| `STALL_DUMP` | **`True`** | arm the detector. **On by default** — the whole value of this row is that the *next* hang leaves a frame behind, and the engine has historically left none. Cost of leaving it on: the per-token hook is **55.9 ns** armed (20.1 ns when off), and it rides the stopping criteria — which already run once per generated token — so there is no new per-token call at all; the whole criteria call goes **989 → 1067 ns (+78 ns)**, against a token that costs 40–600 ms here. *(Both figures measured in-process on the reference box when this wiring landed, 2026-12-03 — 2M and 200k iterations, min of 5 reps; the module's own review measured the same hook at 65–71 ns under a fake and a real faulthandler.)* Plus **~12.9 µs** per actual C-timer re-arm *(the module's review measurement, not re-taken with the wiring)*, at most one per `decode gap / 4` — so at the shipped 60 s decode floor, at most one per **15 s of decode** whatever the token rate — one daemon thread per request, and an appended `stalls.log`. Nothing on the wire, and no change to any output. Cost of `False`: the next hang is undiagnosable from inside the process — the state this was written out of |
| `STALL_DUMP_MARGIN` | **`2.0`** | how many times its own measured pace a request may miss before it counts as stalled. **The only lever that LOWERS a gap** — a floor can only raise one. **What it actually governs at the shipped defaults — read this before tuning it: only the large-prefill case, above roughly 16k–51k new positions.** Both floors dominate everywhere else, in *both* phases: the 600 s prefill floor wins below that crossover (intended — a small prefill has no business producing a dump), and the 60 s **decode** floor always wins in practice, because `MARGIN × s/token` would need **s/token > 30 s** at this margin, about **46×** the slowest *mean* token measured on this box (~0.65 s; the worst *individual* token is unmeasured — see `STALL_DUMP_DECODE_FLOOR_S`). Splitting the floors fixed the ten-minute decode blind spot; it did **not** make this knob relevant to decode — tune decode detection with `STALL_DUMP_DECODE_FLOOR_S`. **Why 2.0 and not 3.0:** replayed over the 235 qualifying rows of this box's `logs/run-*/requests.jsonl`, the per-position EMA holds **0.00591–0.01886 s** (median 0.00900). At margin 3 a 30,000-position prefill tolerates **532–1698 s** (median 810 s) — *above* the 369–602 s window of the silent-answer symptom on **86.4 %** of that trajectory, i.e. it would not have fired on the thing it was built for. At 2.0 the median 30k gap is **~540 s**, inside the window. Cost of getting it wrong: too **low** dumps on healthy long prefills — legitimate prefill silence reaches **~220 s** on this box at `MAX_SEQ_LEN=32768` — which costs log volume and a false alarm, never a request; too **high** is the feature not firing at all, indistinguishable from not having it |
| `STALL_DUMP_PREFILL_FLOOR_S` | **`600.0`** | the floor under the **prefill** gap — the silence *before* the first token, so also the whole gap on the first request of a run, when nothing is measured yet. An operator/hardware-scale constant (how long you will wait before you want a traceback), never a model number. **Must be > 0:** a non-positive gap is *refused* (faulthandler rejects it), once per process, with the warning rate-limited to one line per 5 s — so `0` does not disable this loudly, it ships an instrument that is **silently off**. Cost of getting it wrong: too **low** and the first request of every run dumps on a prefill that was merely long (the ~220 s above); too **high** and nothing fires until it elapses however much the estimate has learned. **At this default the floor dominates the derived prefill gap below roughly 16k–51k new positions** (600 / (2 × the per-position EMA range above)), and that is **intended**: a small prefill has no business producing a dump, and `STALL_DUMP_MARGIN` governs the large-prefill case the arm exists for |
| `STALL_DUMP_DECODE_FLOOR_S` | **`60.0`** | the floor under the **decode** gap — the silence *between* tokens. **Separate from the prefill floor on purpose:** pinned to its 600 s, nothing dumped until ten minutes of token silence, after the client had already given up. **This knob *is* the decode gap in practice** — see the margin row above: `MARGIN × s/token` cannot exceed it on this hardware, so the decode gap is a flat 60 s and the margin does not move it. **Must be > 0**, same reason as above. **Why 60 — and what is NOT measured, which matters more than the bracket: the quantity this floor governs, the worst SINGLE-TOKEN decode gap, is UNMEASURED.** What is measured here is the **mean** token — **0.5297 s cold / 0.4851 s warm** (MiniMax-M2.7, 150 and 50 streamed tokens, recomputed as `(wall_s − ttft_s)/(tokens − 1)` from `logs/run-2026-12-03T13-32-34Z/requests.jsonl`) — so 60 s is **~113× the mean token**. Settling the worst case needs **per-token gap instrumentation that does not exist** (token summaries resolve to 100 ms), and the ruling was not to spend an on-device run on it: one token would have to take over 60 s for a false fire, and the cost of being wrong is one spurious traceback appended to a file. So read the bracket for what it is: too **low** — the nearest measured span, **17.66 s**, is a **wire** silence (the gap between SSE chunks, which spans prefill-to-first-chunk and is bounded by the keepalive), **not** a decode inter-token gap; it comes from this row's design doc (`docs/superpowers/specs/2026-11-25-D3-signal-stop-and-orphan-hang-design.md:72`), was **not re-measured** in this work, and its run folder is gone, so where in the request it fell is not re-checkable. Of the 304 surviving `requests.jsonl` rows carrying `wire.max_silence_s` the worst is **13.80 s**, and this row's own largest, **10.71 s**, began at 60.03 s inside a 67.8 s **prefill** with 5 tokens held — that class of figure is heartbeat-bounded prefill time, not token silence. Set the floor under it and a legitimately slow turn costs a spurious traceback. Too **high** — 60 s is **5× under Rudra's default inter-chunk timeout (300 s)**, which lives at `src/rudra/config/schema.py:345` in the **separate RudraAnvil repo** (not a path in this one) and is wired there as `stream_chunk_timeout`; it was 600 s in the measured runs. So the dump exists *before* the client disconnects; at or above that timeout the evidence arrives after the client has gone |

**Reachable through the server at N=1** — its only mode — on both generate callables
(`/v1/chat/completions` streamed and non-streamed) and on the batched path. The library
default (`EngineHandle`) is **off**, the same split `log_dir=None` is: a library caller did
not ask for a process-global faulthandler timer or for tracebacks on its own stderr.

## Speed

Defaults are already the fast ones, and they differ deliberately from `vaayu_base`'s
library defaults: a server holds one model for its whole life and should fill the box.

| constant | default | what it does |
|---|---|---|
| `MAX_PINNED_LAYERS` | **`-1`** | `-1` auto-fills the VRAM budget with transformer layers. `0` pins the shared layers only, so **every transformer layer streams from NVMe on every token** while the pinning budget sits idle. Measured cost of getting this wrong: **13× on Llama-3.2-1B, 2.0× on MiniMax-M2.7, 1.27× on Llama-3.3-70B**. `N` pins the first `N` |
| `ENABLE_PREFIX_CACHE` | **`True`** | cross-turn KV reuse. Leave it on for an agent workload — it is the largest measured lever here (**136–377× TTFT**). A model whose KV cache cannot be cropped (hybrid / linear-attention models, DeepSeek-V4) reuses only a turn that **appends** to the previous one — see documentation/server.md §6.2. On DeepSeek-V4, reuse needs thinking off (`ENABLE_THINKING = False`, the default, and no per-request `"enable_thinking": true`): with thinking on, the checkpoint's own prompt encoder re-renders the previous assistant turn without its reasoning, so the new prompt no longer contains the stored entry and every turn prefills in full; `ENABLE_PREFIX_CACHE = False` then avoids parking a session for nothing. |
| `PREFILL_CHUNK_SIZE` | `512` | tokens per prefill chunk. 512 is measured best; smaller costs TTFT (**+24.7 % MoE, +213 % dense at 128**) and buys nothing. On a hybrid (linear-attention) model the recurrent layers carry their state across chunks (gated-delta-net families such as `qwen3_next`; before 2026-09-18 they restarted at every chunk). A hybrid whose mixer Vaayu cannot continue refuses a multi-chunk prefill with an error; set this to `0` for such a model. `0` also makes a model with windowed layers (gpt-oss-20b) store them at full length (no window-length saving). |
| `PREFIX_COMPRESS` | `None` | pack pooled KV at N bits (**9**, which is both the recommended setting and the quantizer's ceiling) so the same RAM budget holds ~1.6× the sessions. 9 bits *uniformly* fails the quality bar on the fused-EXL3 forward, so the engine keeps each layer's 8 highest-variance channels exact — 1.211 B/elem, both models under the bar, no knob (`documentation/TUNING.md` §2). Worth it when serving several agent sessions: reuse collapses to **zero, not proportionally**, once the pool is over capacity. Ignored, with a line at load saying so, on a model whose KV cache is servable at one length only (hybrid / linear-attention models, DeepSeek-V4) and on a model with windowed attention layers (gpt-oss-20b), whose live cache keeps those layers at window length. |
| `PREFIX_SESSIONS` | `3` | concurrent sessions the prefix pool must hold before the MoE expert cache claims the rest. Lower = faster decode, fewer cached sessions. Measured at 1: **+5.7 %** for one session at 2.7k context, **−8.9 %** for two sessions at 7.4k (row 31) — see `documentation/TUNING.md` §3b. Reserves the same way on a hybrid model (e.g. Qwen3-Next) since 42-B — the pool holds the recurrent state alongside the KV, ~4.83 GB reserved at this setting, not nothing |
| `KV_CACHE_MODE` | `"auto"` | `auto` picks bf16 on every checkpoint (the ring buffer, in the model's own dtype). `"fp16"` disables the prefix cache but skips the ring buffer's doubling, which can cost up to ~2× derived context (Llama-3.2-1B on flash: 65536 under `auto`, 91106 under `"fp16"`). `"fp8"` is **1.5× larger**, not smaller — it keeps a dequantized mirror |
| `ATTN_IMPLEMENTATION` | `None` | `None` **prefers `flash_attention_2`** when `flash_attn` imports, then **sdpa**, then eager — it does **not** mean sdpa. Every shipped `max_seq_len` figure was verified on sdpa; `"flash_attention_2"` derives a larger context at the same reserve but is **slower**: re-measured 2026-11-17 on MiniMax, sdpa 493.42 vs flash 504.26 ms/token (**+2.2 %**), confirming the −2.3 % on record. Batching (`MAX_BATCH_SIZE` below) needs `"sdpa"` |
| `MAX_BATCH_SIZE` | `1` | Requests served together as one batch. A **ceiling, never a target** — max width is model- and context-dependent and is **not 3**. Measured 2026-09-08 at ~4.15k-token prompts, **engine-level (`batched_generate` called directly, not through the server) and with the prefix cache OFF** — no server-level A/B has been run, and the server defaults `ENABLE_PREFIX_CACHE = True`: `2` is **+1.606x** on MiniMax-M2.7 (TTFT 317.2 → 223.3 s, peak VRAM *lower* batched); `3` OOMs MiniMax and is **slower** than 2 on Qwen3-235B. Qwen admits N=1 only today, so this buys it nothing. **Inert unless `ATTN_IMPLEMENTATION = "sdpa"`** |
| `BATCH_WAIT_MS` | `50` | milliseconds a forming batch waits for company before running what it has. **Without it `MAX_BATCH_SIZE` never batches two concurrent clients at all** — a request wakes the dispatcher the instant it is queued, so the first of two simultaneous clients runs alone while the second is still being tokenized (measured on Llama-3.2-1B through the real server: 2 clients, warm, `batch=None` on both requests, 3 runs of 3). It also un-sticks two **steady** clients, which otherwise alternate one-at-a-time forever and never meet in the queue. Cost of getting it wrong is one-sided and bounded: a lone request at an idle server is delayed by this much, once — 0.02 % of MiniMax-M2.7's ~220 s TTFT at 4.15k tokens, ~4 % of a Llama-3.2-1B request. A batch that fills stops waiting immediately. `0` restores the pre-2026-09-09 behaviour. **Inert at `MAX_BATCH_SIZE = 1`.** Does **not** help a client whose turnaround exceeds the window — joining a *running* batch is continuous batching, which Vaayu does not do |
| `RAM_CACHE_BUDGET_GB` | `None` *(derived from total RAM)* | GB of **pageable** RAM for the dense layer cache. `None` derives it from TOTAL RAM so throughput is reproducible across restarts — keying off momentary free RAM swung Llama-3.3-70B decode **38 %** run to run. `0` disables it. **No effect on MoE**, whose experts live in the pinned expert RAM cache. On a dense model it also decides buffered vs O_DIRECT reads: the load charges this cache against free RAM before asking whether the page cache can hold 40 % of the checkpoint. Uncharged (before 2026-10-07), Llama-3.3-70B went buffered and decoded **21 %** slower (2.48 vs 1.96 s/token); `0` brings that old choice back |
| `ENABLE_KV_PERSIST` | `False` | persist prefix KV to disk so reuse survives a restart. Ignored, with a line at load saying so, on a model whose KV cache is servable at one length only (hybrid / linear-attention models, DeepSeek-V4) and on a model with windowed attention layers (gpt-oss-20b), whose live cache keeps those layers at window length. |
| `KV_PERSIST_DIR` | `None` *(`~/.cache/vaayu/kv`)* | where those entries are written. Until 2026-09-10 the feature above could be turned **on but not aimed**. The write budget is **derived as half the free space of whatever filesystem this names**, so this choice sets the cache's *size* as well as its location — a small or shared partition silently caps how much reuse survives a restart |
| `KV_PERSIST_SYNC` | `False` | `fsync` each persisted entry before returning. `False` leaves the write in the page cache: a clean shutdown keeps it, a power loss or panic can leave a **torn entry** read back at the next boot. `True` costs a disk flush on the prefix-store path. Inert while `ENABLE_KV_PERSIST` is `False` |
| `KV_SPILL` | `"auto"` | dense KV spill: the KV of the unpinned transformer layers lives on the NVMe, so more layers stay pinned or the context grows. `"auto"` (and `True`) lets the load-time gate decide; `False` turns it off. Always off for MoE, a non-CUDA load, `MAX_BATCH_SIZE > 1` (spill is N=1 only), a weighted `DRAFTER_MODEL_PATH`, `ENABLE_KV_PERSIST`, or `PREFILL_CHUNK_SIZE = 0`. **Cost of getting it wrong**, measured through this server on Llama-3.3-70B EXL3 under a 28 GiB memory cap, spill ON against OFF on the same build (`docs/2026-12-23-KV-SPILL-ACCEPTANCE-RESULTS.md`; negative = ON is faster): at `MAX_SEQ_LEN=32768` decode time per token **−29.7 % / −28.9 %** for a ~1k-token request (two runs), **−19.3 % / −18.9 %** at 16k, and **no gain at 32k** (+1.9 % / −1.2 %: a boot's disk read rate settles at one of two levels, a ~2.5 % swing either way; pooled +0.35 % cold, −0.03 % warm); cold TTFT −12 % at 1k, −8 % at 16k, ~0 at 32k; next-turn TTFT on a prefix HIT −22 to −24 % at 16k and −62 to −63 % at 32k (−25.8 % at 16k with `PREFIX_COMPRESS=9`). With `MAX_SEQ_LEN` unset spill pins the same 20 layers as `False` at the same speed (~1k decode −0.05 %) and grows the window from 8,192 to 28,160 tokens (a 27,968-token request served where `False` refuses anything over 8,192). Spill writes to the SSD: ~21 GiB/hour at the 32k setting (15.5 GiB/hour with `PREFIX_COMPRESS=9`). Every load prints one `[Vaayu-Spill] ON` / `OFF: <why>` line (two with `MAX_BATCH_SIZE > 1`: the server's `OFF: MAX_BATCH_SIZE > 1 …`, then the engine's `OFF: KV_SPILL is False`); a value other than `False`, `True` or `"auto"` fails the load at every batch width. `env.json` records it under `kv_spill`, and each `requests.jsonl` row has `kv_spill` (`read_gb`, `write_gb`, `stall_s`, `write_wait_s`, `spilled_layers`; `null` with spill off). Spill's host ring (the `host ring` in the `ON` line) is locked in RAM only while a request spills: its RAM comes out of the RAM layer cache then (the cached layer used last goes first) and goes back at the first request that does not spill, which the cache refills from disk; a request that never spills leaves the cache whole. `[Vaayu-Spill] host ring held` / `released` lines mark each change |
| `KV_SPILL_DIR` | `None` *(`~/.cache/vaayu/kv-spill`)* | where the spill file goes. **Must be on an SSD, not tmpfs** — a RAM filesystem, a rotational disk or too little free space leaves spill off, saying why; a disk whose rotational flag sysfs does not give is accepted with a `WARNING`. The spill disk budget is measured at load: a request that would outgrow it is refused, with an error naming `KV_SPILL_DIR`, after cached prefixes' spill files are dropped (`[Vaayu-Spill]` lines in the log). Removed while the server runs, the directory is re-created at the next spill file |
| `AUTO_PREFIX_MATCH` | `True` | when a request names **no session**, or names one with no entry in the pool yet, still find a prefix entry by matching the longest shared prompt prefix instead of an exact key (`prefix_cache.py` `lookup()`: the fallback is not gated on the id being absent). This is the behaviour `REQUIRE_SESSION_ID` above describes; the server could not turn it off before 2026-09-10. `False` gives such a request **no reuse at all** rather than approximate reuse — on this workload the larger loss. A request whose session already has an entry is keyed exactly either way |
| `MAX_SEQ_LEN` | `None` *(derived)* | context to plan VRAM for. `None` derives the largest context whose predicted peak fits the reserve floor — the shipped path, and the one every measured figure here was taken at. The one reason to set it: a **shorter** context hands the difference back to the expert cache, the decode bottleneck on both MoE targets. Both failure directions are loud, not silent — above the box's `S_max` the load **refuses** (`VramPlanError`, naming `S_max`); between the derived point and `S_max` it loads while the larger KV reserve eats the pinning budget, and at `0` the engine warns that every layer now streams from disk on every token. On a model with windowed attention layers (gpt-oss-20b) that runs an elastic expert tier, `None` derives a LARGE context (since S50, 2026-10-13: the full-length-parity pricing is dropped so the context grows instead of protecting a static tier) — `None` → **~39,420 tokens** (+19 % over the pre-S50 33,213) with a small static base (~27 experts) and the elastic tier lending the rest up for shorter requests (8k decode ~45 ms/token, logits bit-identical to stock). The derived context carries a 0.30 GiB admission margin below the raw planner maximum so the full window is serviceable, not just advertised. Since 2026-10-10 the VRAM tier on such a model is sized to the request that is running — **no knob**, with `max_tokens` set or omitted — so those tier sizes are what the tier holds while a request runs at the full window, not at 8k: with `None`, 8k decode is 44.4 ms/token (56.9 with the tier held static in the same runs), and with `40442` it is 45.0 (84.0 static) — a longer plan now costs only the requests that run near its full window (two at 40,374 + 68 tokens: 120 ms/token on both arms, with 30–70 MB of the card left). A request that needs more of the reserve than the last one empties the tier before its prefill (see `documentation/TUNING.md` §3c) |
| `NVME_MAX_SQES_PER_ENTER` | **`2`** *(0 = unlimited)* | **Not a tuning knob — a workaround for a KERNEL bug that hard-hung this box.** On 2026-11-08 a blk-mq race (**CVE-2026-64017**) oopsed inside `nvme_queue_rqs`, in one of Vaayu's io_uring reader threads, inside an RCU read-side critical section: the grace period never ended, the dead task held the io_uring context mutex forever, and the machine had to be power-cycled. **The real fix is a patched kernel** (`dc278e9bf2b9`; `linux-hwe-7.0` ≥ 7.0.0-28) — turn this back to `0` once yours has moved. Vaayu is the trigger because both of the race's preconditions are ours, hundreds of times per token: io_uring starts a block plug only when one `io_uring_enter` submits **more than 2** SQEs (`io_submit_state_start`: `need_plug = max_ios > 2`), and the plug's cached-request list is what the race corrupts; the crashing frame had `to_submit = 32`. **`2` removes the plug**, so the cached-request list the race needs is never populated. **Measured caveat (2026-11-17):** this does NOT stop the process entering `nvme_queue_rqs` — that is driven by the plug's DISPATCH list, which fills under any plug, including the `nr_ios == 1` plug the direct-IO path starts, so its hit count is flat at every `to_submit` (238k in 5 s at both 32 and 1). Being in that function is not the hazard; being handed a request with `mq_hctx == NULL` is. **Proved 2026-11-17:** `nr_ios > 1` and the batch request allocation that fills `cached_rqs` are both present at `to_submit` 32 and 3 and both **absent** at 2 and 1, tracking each other 1:1 — so at `2` nothing allocates a batch, the list the race corrupts is never populated, and its peek finds nothing. The `> 2` threshold is empirical, not read off kernel source: 3 plugs, 2 does not. **This ships ON** because the cost is nothing: MiniMax-M2.7 **+0.14 %** decode, dense **−0.16 %**, output bit-identical in all 20 arms. **Set it back to `0` once your kernel is patched (≥ 7.0.0-28)** — past that it is 16 extra syscalls per expert read for no benefit. The wave is unchanged — every chunk of an expert is still in flight together and the device still sees the same reads, just across more enters. Cost on its own: `ceil(N/2)` enters per read instead of 1 (**16 at N=32**), which is why you normally set `NVME_MAX_CHUNKS_PER_WAVE` with it |
| `NVME_MAX_CHUNKS_PER_WAVE` | `0` *(fill the ring, 32)* | how many chunks one read is cut into, i.e. how many SQEs its wave needs at all. **This is what makes the cap above cheap:** with `2`, one expert read is **2 enters instead of 16** (real segment layouts: Qwen3-Next 31 chunks/16 enters → 3/2; MiniMax-M2.7 32/17 → 3/2; DeepSeek-V4 31/16 → 2/2; gpt-oss-20b 31/16 → 6/4). Floored at the read's segment count — a chunk may never cross a segment — and capped at the ring depth. It makes reads **bigger**, not more numerous, which is the direction this drive prefers: measured straight through the expert read path (O_DIRECT, one ring, 8 MiB reads, ABBA, warm block), 2 chunks vs 32 is **5.61/5.60 vs 5.62/5.62 GiB/s — Δ −0.3 %, inside noise**. Same bytes, same destinations, bit-identical output. Inert unless the cap above is set, and pointless without it |
| `KEEP_AWAKE` | `"auto"` | hold the CPU package out of deep idle while a generation runs: a `SCHED_IDLE` busy loop on each detected **E-core**, up for the whole generation (prefill included) and down when it returns. This box idles in `C2_ACPI` (127 µs declared exit latency) with the CPU ~7.5 % busy, and Qwen's fused-EXL3 forward *sleeps* on ~800 read completions per token — it pays that wake latency on nearly every one. Measured **in-process** (row 26 arms, Qwen3-235B, greedy ids identical): off **1.147–1.190 s/token**, one spinner **0.970 (−15.5 %)**, all eight **0.901 (−21.5 %, = +27 % tok/s)**. MiniMax-M2.7 gains **−2.6 %** — its synchronous copies already spin-wait inside `cudaMemcpy`. `"auto"` = every detected E-core, an int = that many, `False` = off. Cost of leaving it on: one E-core's power per spinner (~1 MB RSS each), never engine time — `SCHED_IDLE` runs only when the CPU would otherwise idle. **A non-hybrid CPU gets no spinner and a printed warning**: every core a spinner could take there is an SMT sibling of one the engine wants, and that arrangement SLOWED MiniMax **27 %**. **Measured through the server (row 27): +23.1 % decode tok/s on Qwen3-235B** (0.9229 → 1.1363 tok/s, n=3, greedy ids identical), TTFT −22.3 %; MiniMax-M2.7 +1.3 %, Llama-3.3-70B +2.9 %, Llama-3.2-1B unchanged. The figures above are in-process |
| `PIN_ENGINE_THREADS` | `True` | pin the engine's threads to the **P-cores** for the duration of a generation, and restore their masks after. Composes with `KEEP_AWAKE`: **−7.6 %** on its own, **−21.5 %** together. Threads started inside a generation inherit the mask, which is how it reaches the Rust io_uring readers. A thread the kernel refuses to move is printed by name — **0 of 66 were refused here**. Skipped automatically on a CPU with no P/E split |
| `DECODE_TOP_K` | `None` | route this many experts per token at **decode** instead of the checkpoint's own `num_experts_per_tok`. Prefill is never truncated (it routes ~every expert anyway — 224.23/layer measured). **This is the only LOSSY knob in this file: it changes the model's output by design, so greedy ids diverge and that is not a bug.** `None` = the checkpoint's value; **`"auto"` measures this checkpoint once at first load (a fixed k if one fits the budget, otherwise a per-token routing-mass cutoff), applies the fastest setting within `DECODE_TOP_K_BUDGET` and caches it per checkpoint** — the first load of each checkpoint is slower (≈6.5 min Qwen3-Next, ≈21 min Qwen3-235B, ≈26 min MiniMax) and no endpoint answers meanwhile; `/health`'s `decode_top_k` shows the active pick and its measured cost; a value above the checkpoint's own top_k is clamped down with a warning, and an active clamp WARNS at load that output is degraded by design — it is the only knob here whose wrong value fails silently. **MEASURED COST OF GETTING IT WRONG — and the right value is per-MODEL, so measure your own checkpoint with `scripts/decode_top_k_ppl.py` before setting it.** Qwen3-Next-80B int4 (top-10 of 512): `9` → **+17.0 % tok/s for +1.47 % perplexity** (the measured sweet spot), `8` → +29.5 % for +3.43 %, `6` → +67.3 % for +8.97 %. Qwen3-235B EXL3 (top-8 of 128): `7` → **+3.40 %** perplexity, `6` → +5.33 % (tolerance only; throughput not measured). MiniMax-M2.7 (top-8 of 256): as a fixed int, leave it off — its mildest step `7` costs **+6.34 %** perplexity, and `6` costs **+19.30 %** for only +26.0 % tok/s; **`"auto"`** picks the routing-mass cutoff p=0.90 instead (**+8.4 %** tok/s for +2.25 %). Perplexity leads visible damage by a wide margin: at k=4 Qwen3-Next still wrote a correct Dijkstra while MiniMax emitted degenerate repetition, so do not certify a value by reading one generation |
| `DECODE_TOP_K_BUDGET` | `0.035` | the perplexity cost `DECODE_TOP_K="auto"` may spend, as a fraction (0.035 = 3.5 %). **Measured picks at 3.5 %:** Qwen3-Next-80B int4 → fixed k=8, **+23.1 % tok/s** for +3.43 %; MiniMax-M2.7 → routing-mass cutoff p=0.90, **+8.4 %** for +2.25 % (no fixed k fits its budget). At 2 %: Qwen3-Next → k=9, +17.0 % for +1.47 %. The budget is a PERPLEXITY budget: perplexity leads visible damage by a wide margin. Changing it re-measures on the next load (the cache is keyed on it). Ignored, with a note, for an explicit int |
| `ENABLE_EXPERT_USAGE` | `False` | record which experts are routed and which are evicted, for a triage bundle. **MoE-only by construction** — on a dense checkpoint the engine warns that no tracker will be built and does nothing (there are no experts to count, not a dense second-class default). Off because its cost is **unmeasured**: it puts `track_evicted_keys` on the expert-cache path, which decode hits on every layer visit. Measure your own decode both ways before leaving it on |

> **Not every engine parameter is a server knob, and that is a decision, not an
> oversight.** Nine of `VaayuBaseModel.__init__`'s parameters are deliberately not
> exposed — `dtype`, `prefetching`, `layer_names_dict`, `tokenizer_class`,
> `layer_shards_saving_path`, `profiling_mode`, `compression`, `use_torch_compile`,
> `hf_token`. They are loader plumbing, dev overrides for a checkpoint the loader
> misreads (detection is the supported path), dev instrumentation, a lossy option
> that only works on an unquantized dense checkpoint (`compression`: `__init__`
> refuses it with a warning on a quantized, MoE or originals-deleted one, which is
> every production model this server is tested with; only the small unquantized
> Llama-3.2-1B smoke checkpoint keeps it), a flag `__init__` refuses
> with a warning because it crashes on CUDA (`use_torch_compile`: its cudagraphs
> are replayed once per layer with no step boundary; without them it measured
> 24–35 % slower on Qwen3-Next), and HF auth, which belongs in the environment. The list is
> enforced: `tests/test_engine_param_reachability.py` fails the suite when a new
> engine parameter appears with **neither** a knob **nor** a written-down decline.


## Speculative decoding

Opt-in. A **weighted drafter** is still refused at load on a MoE model whose verify
pass cannot fit the expert cache — it has VRAM and load time to lose. **Prompt lookup
has neither and is not refused**: it is admitted at load and decided at runtime by the
adaptive gate, from that model's own routing and acceptance.

| constant | default | what it does |
|---|---|---|
| `DRAFTER_MODEL_PATH` | `None` | small drafter model. Measured **5.57×** on streamed dense. **Refused, with a WARNING naming the reason, on a model whose layers keep recurrent state** (hybrid / linear-attention families such as `qwen3_next`): a rejected draft cannot be rolled back out of a recurrent state, and before this refusal Qwen3-Next emitted garbage from the first drafting round. `VAAYU_SPEC_FORCE` does not lift it. |
| `USE_PROMPT_LOOKUP` | `"auto"` | n-gram speculative decoding, **zero VRAM**. `"auto"` resolves at load, where MoE-ness is known: **ON for dense** (measured **1.94×** streamed, strongest on code, where identifiers and boilerplate repeat), **OFF for MoE**. `True`/`False` always win. **Refused, with a WARNING naming the reason, on a model whose layers keep recurrent state** (hybrid / linear-attention families such as `qwen3_next`): a rejected draft cannot be rolled back out of a recurrent state, and before this refusal Qwen3-Next emitted garbage from the first drafting round. `VAAYU_SPEC_FORCE` does not lift it. |
| `DRAFT_TOKENS` | `5` | candidates per speculative round. `5–8` with a drafter, `10–15` with prompt lookup |

> **Measure before opting a MoE model in — it is workload-dependent, not a property
> of the model.** Qwen3-235B's gate **refuses to draft at all** (`off_union`: observed
> verify union 19.31 GB against a ~17 GB budget, 0 drafting rounds), so the switch buys
> it nothing. MiniMax-M2.7 was measured both ways on one 128-token code prompt
> (2026-09-07): at **server defaults** (`ENABLE_THINKING = False`) acceptance is **0.14**
> against a 0.6259 break-even, so the gate latches `off_acceptance` after roughly one
> call — costing ~10 % on that call and nothing after it; with **thinking on** acceptance
> is 0.6875 and the gate says `run`, yet it still **loses 12.9 % total / 16.0 % decode**.
> An earlier arm on a different prompt measured **1.307×**.
>
> **A `run` decision is not a promise of a speedup.** The gate's break-even is
> denominated in *expert bytes*, so it can admit a configuration that loses wall-clock.
> Time your own workload both ways before leaving it on.
>
> Watch which one you got in `logs/latest/server.log`:
> `[Vaayu-Spec] ... DISABLING speculative decoding for this MoE model on measured
> evidence: {...}` is a refusal, and `/v1/models` reports the same under
> `speculative.calibration`.

> **`DRAFTER_MODEL_PATH` requires a vocabulary match.** Drafter and target must have
> identical vocab sizes; the server refuses the pairing at load otherwise, before any
> weights are read. Llama-3.2-1B drafts for Llama-3.3-70B (both 128256). It does **not**
> draft for MiniMax (200064) — that mismatch used to surface as a CUDA
> `CUBLAS_STATUS_INTERNAL_ERROR` several frames away.

---

## Client fan-out hint (`/v1/models`, `/health`)

The server alone knows the loaded model, so it tells a client whether fanning out
concurrent requests into an N>1 batch is worth it. **Not a knob — an OUTPUT field**, on
both endpoints: `/v1/models` → `data[0].batching`, `/health` → `batching_hint`.

```json
{"helps": true, "recommended_client_concurrency": 2,
 "reason": "dense: all lanes share identical streamed weights"}
```

`helps` is a static model property derived once at load (the 2026-10 batching sweep's
SHARE-vs-DIVERGE rule): **true for dense** (all batch lanes stream identical weights, one
read serves the batch — measured +25 % on Llama-3.3-70B EXL3), **false for streamed MoE**
(lanes route to different experts, so the batch streams the per-chunk routing UNION off
disk — measured a net loss), and **false for a recurrent / windowed / one-length cache**
(batched decode drops the cross-turn prefix cache there, the dominant lever for an agent
workload). A MoE whose experts all fit VRAM would share, but that is unmeasured today, so
it reports `false`. **A load with KV spill on** (`KV_SPILL`) reports `false` too, with the
reason `KV spill is on, and spill is N=1 only`: spill serves one stream at a time.

`recommended_client_concurrency` folds in whether THIS server is configured to batch at
all (`MAX_BATCH_SIZE >= 2` **and** `ATTN_IMPLEMENTATION = "sdpa"`): **1 means send requests
serially** — fanning out would only queue behind the one-at-a-time engine. A client reads
it once at startup and sets its parallel-dispatch width to the number; absent (older
server) ⇒ assume 1. The server still auto-serializes any batch that cannot admit, so
over-fanning is capped but pays `sdpa`'s ~2–4 % tax for nothing. The `helps`/admission
check is a best case taken at the post-load VRAM snapshot; under live concurrent load the
width-2 reserve can be tighter.

## Safe pooled-chain length (`/v1/models`, `/health`)

**Not a knob — an OUTPUT field**, recomputed per GET so nothing in it is stale.
`/v1/models` → `data[0].safe_prefix_chain`, `/health` → `safe_prefix_chain`. It carries
two facts that behave differently:

- **`tokens` — the capability, BOOT-STABLE, latchable.** It is `max_seq_len`: the VRAM
  plan derived that window as the largest context this box can serve and reserves a
  full-length prefill's peak for it, so it is also the cold-first-request limit. MEASURED
  2026-12-19 (MiniMax-M2.7 EXL3, `MAX_SEQ_LEN=32768`): a 32,607-token **cold first**
  request served, ttft 176.68 s, and re-served from the pool in 2.66 s — with **54 MiB**
  of VRAM free at the peak, holding the card alone, so a foreign GPU tenant (see
  `EXCLUSIVE_GPU_MIN_MIB`) can take the top of the window over the edge.
- **`pooled_concurrency` — LIVE, must not be latched.** `tokens_per_session` = `(pool
  budget / PREFIX_SESSIONS - fixed bytes per entry) / packed bytes per token`, the chain
  length at which all sessions keep reuse at once; `chains_at_full_length` = how many
  `tokens`-long chains the live budget holds (`0` is a real answer); `state` is
  `derived` or one of `prefix_cache_disabled` / `prefix_pool_below_one_session` /
  `pooled_kv_cost_unknown` / `underived`, where both token figures are `null`. The
  budget is re-sized against live memory on **every request**, so these move within a
  run.

Illustrative sample (invented budget; not a measurement for any model):

```json
{"tokens": 8192, "binding_constraint": "max_seq_len",
 "derived_from": {"max_seq_len": 8192, "prefix_sessions": 3,
                  "pool_budget_bytes": 2800000000, "pooled_kv_bytes_per_token": 253952.0,
                  "compress_bits": 9, "packing_ratio": 0.6053, "ratio_source": "measured",
                  "fixed_bytes_per_entry": null},
 "pooled_concurrency": {"chains_at_full_length": 1, "prefix_sessions": 3,
                        "tokens_per_session": 6071, "state": "derived"}}
```

**The unit is the length of ONE pooled chain, not a window**: the client compacts when
its chain reaches `tokens`, and does not multiply it by a fraction. **The two limits
cost different things:** above `tokens` the request is refused (HTTP 400, same number as
`max_seq_len`); above what the pool can hold nothing is refused and no chain is
shortened — the pool keeps at least one entry at any budget — a displaced session simply
loses its cross-turn reuse and pays a full prefill. The packed bytes per token start
analytic and switch to the pool's measured value once an entry exists, **only on a
compressed pool** (`ratio_source`: `analytic` / `measured`, or `analytic_unpacked` when
the packing ratio could not be computed and 1.0, the uncompressed worst case, is used).
**With KV spill on** a pooled entry keeps most of its spilled layers' KV in the spill file,
so the pool figures price one entry by spill's upper bound on its host RAM (uncompressed,
under `PREFIX_COMPRESS` too): `packing_ratio` is 1.0, `ratio_source` reads `analytic`
(`analytic_unpacked` on a compressed pool), `tokens_per_session` is the whole window when
that bound fits one session's share of the pool and otherwise the share over all layers'
bytes per token, and `chains_at_full_length` is the budget over the bound at the full
window.

Until 2026-12-19 `tokens` published the per-session pool figure, which moved 27,127 →
19,990 inside one boot as the elastic pool re-budgeted — a concurrency number under a
capability label. Clients that latch it (they do, once at run start) now latch the
right thing.

`fixed_bytes_per_entry` is what a pooled entry costs *beyond* its per-token KV — on a
hybrid model, the conv/recurrent state its cache carries, which does not grow with
context and which `pooled_kv_bytes_per_token` leaves out. The pool charged it, so the
pool reports it. `0` on an ordinary cache (measured: a compacted entry is its KV to the
byte); `null` when the pool is empty on a model that does carry one — the single case
where `tokens_per_session` sits above what the pool can hold — and it settles on the next GET once
a turn is stored. `null` and uncharged on a compressed pool: the measured bytes/token
folds it in already, and compression is dropped on every cache that carries one.
Measured on Qwen3.6-35B-A3B-EXL3: **33,423,360 B = 1,632 tokens of its KV, per entry**. No knob: derived, like `max_seq_len`'s own advertisement.

`binding_constraint`: `prefix_pool_capacity` (the pool is the limit; `tokens` is the
derived bound), `max_seq_len` (the window is the limit), `prefix_cache_disabled`
(no pool: `tokens` is the window), `prefix_pool_below_one_session` (`tokens` is the
window; deliberate, because the pool keeps one entry regardless of budget, so
single-session reuse still works while concurrent reuse does not),
`pooled_kv_cost_unknown` and `underived` (including `PREFIX_SESSIONS=0` on a live pool) (**`tokens` is NOT a derived bound** — it is the hard window, meaning
"no advice available"). `derived_from` always has the same eight keys, `null` where
unknown or not applicable.

## Reading the logs

```
logs/
  latest -> run-<UTC time>/
  run-<UTC time>/
    env.json                  # machine, effective config, derived budgets
    server.log                # everything, rotated at LOG_ROTATE_MB
    requests.jsonl            # one row per request
    stalls.log                # tracebacks from requests that stopped producing (STALL_DUMP)
    sessions/agent-7.log      # that session's share of the stream
    sessions/_unnamed.log     # requests that sent no session_id
```

```
2026-11-08T16:57:11.204Z REQ    id=chatcmpl-9f1c0b2e74a5d3806b1f2c40 prompt=3 cap=16 stream=False thinking=on
2026-11-08T16:57:11.418Z DONE   id=chatcmpl-9f1c0b2e74a5d3806b1f2c40 tokens=4 finish=stop prefix_hit=False wall=0.2s decode=14.800tok/s
```

Streaming requests add a `TTFT at=…` line between the two. `prefix_hit` is the one to
watch across turns of the same session: `False` on turn 2 means the prefix cache is not
being reused and TTFT is paying full prefill.

`id=` is the `chatcmpl-…` the client was given, and it is on this request's `REQ`/`TTFT`/
`DONE` lines above and on its `requests.jsonl` row — which is what lets a reporter quoting
their own client's id join to the right request. The same file also carries the stdout
pump's lines (the `total=… io_wait=…` token summaries), which have no `id=` and join on
`session=` plus the stamp as before. These stamps are UTC to the millisecond; before
2026-11-08 these particular lines were written in local time with no `Z`, so an older run
directory mixes two clocks (`env.json` carries `host.tz`/`host.tz_offset_s` to rebase it).

Each row in `requests.jsonl` also carries a `wire` object — what the SOCKET did, as opposed
to what the engine did: chunks and comments sent, and the longest run with no data chunk
(`max_silence_s`). It is what diagnoses a stream the client stopped receiving while
generation stayed healthy. **These fields need no knob and have none:** they are always on
and cost integer counters plus one clock read per frame written. The only setting they read
is `SSE_KEEPALIVE_S`, which the live `no data chunk for … s` warning derives its threshold
from (`max(3 × SSE_KEEPALIVE_S, 45 s)`). Full field list, time origins and the
`cancel_reason`/`client` vocabularies:
[documentation/log_reference.md](../../documentation/log_reference.md).

`True` is not enough on its own: it is true for a one-token match. `requests.jsonl`
carries `prefix_match_tokens` beside `prompt_tokens` — a turn that matched 44 of
7,517 tokens is paying nearly a full prefill and still logs `prefix_hit=True`.

The client-side half of the same point is on the wire:
`usage.prompt_tokens_details.cached_tokens` (non-streaming, and streaming when the
request sends `stream_options.include_usage`). It is **always on, no knob**. It is
`prefix_match_tokens` on a partial match and exactly 1 lower on a full match (the
engine always re-runs the last prompt token, `vaayu_base.py:7653`), so
`prompt_tokens - cached_tokens` is the number of positions actually prefilled.
Both figures are the length the adopted cache HOLDS, asked of it rather than
assumed: a match that consumes a whole pooled entry asks for one position more
than the entry's cache has, and until 2026-12-08 that was reported
(`CACHED-TOKENS-ONE-LENGTH-OVERREPORT` — always on a recurrent /
linear-attention model, which is served by nothing else).
**In a genuine multi-member batch it is absent** (the block is omitted, not zeroed): the
prefix-cache counter is process-wide, so the figure belongs to no single stream.
Every batch of one is served serially, so a lone request has it at any
`MAX_BATCH_SIZE`; a genuine cold turn sends `0`.

At boot, `[Vaayu] WARNING: N persistent buffer(s) have no tensor in this checkpoint` means the
checkpoint dropped part of the model — MiniMax-M2.7's EXL3 build ships no MoE routing bias, so it
routes with zeros. There is no knob: fetch the missing tensors with
`scripts/fetch_missing_buffers.py --repo <original repo> --checkpoint <model dir>` and restart; the
file it writes is applied on load (`Loaded N missing buffer(s)`), and deleting it undoes it. Why it
matters and what it measured: [documentation/missing_buffers.md](../../documentation/missing_buffers.md).

Filenames are sanitized — `session_id` arrives in an HTTP body, so it is untrusted input
that becomes a path. A hostile id lands inside `sessions/` with a hash suffix
(`../../etc/pwned` → `____etc_pwned-bf73a33346.log`), never outside it.

---

## One model per process

There is no hot-swap endpoint and there will not be one: a load costs minutes (pinning,
slab arena, NVMe warmup, expert-cache sizing), so swapping a model is a **restart**, not
a request. Run one server per model and route in front of them if you need several.

The server is ready when it prints:

```
[Vaayu-Server] loaded in 15.8s; derived max_seq_len=8192
INFO:     Uvicorn running on http://127.0.0.1:9999
```

---

## Offline loads

Every on-device model loads with the network cut, **including gpt-oss-20b**. gpt-oss
needs the MXFP4 `triton_kernels`, which stock transformers fetches from the HF Hub on
first load; Vaayu ships a vendored copy (`vaayu/vendor/gpt_oss_triton_kernels`) and
points the loader at it automatically, so a first load — or any load after the HF cache
is cleared — needs no network. **No knob.** The other models (Qwen3-Next, MiniMax-M2.7,
DeepSeek-V4, dense Llama) never touched this kernel and are unaffected.

## Which knob for which workload

[`documentation/TUNING.md`](../../documentation/TUNING.md) says what to turn on for
which workload — and which knobs do nothing today, so you don't waste time on them.
`tune_advisor.py` derives the settings for your model and box and prints them to copy.
