# Log field reference

Detail for debugging, covering every field in a run directory. You do not need it to use
Vaayu; start with [server.md, Logs and reporting problems](server.md#logs-and-reporting-problems).
Some paragraphs describe how behaviour changed on a given date.

---

### MoE prefill lines

**`[Vaayu-MoE] Prefill stager reserve: R x S MB slabs (G GB) withheld from the
expert RAM cache so the stager stays on pinned slabs (depth d, E experts/layer,
B resident/layer at full budget)`** prints once at load, on fused-EXL3 models
whose prompt reads stage experts ahead of the layers. `R` slabs of `S` MB each
(`G` GB in all) are taken out of the expert RAM cache's budget so the stager
always has pinned buffers to read into; `d` is the stager's look-ahead depth in
layers, `E` the experts per layer, and `B` how many experts per layer the cache
would hold at its full budget. It is absent when no reserve is needed.

**`[Vaayu-MoE] prefill stager: skipped_cached=a staged=b pageable=c adopted=d
resident/layer min=x max=y`** prints once per prompt read on which the stager ran
(and not at all otherwise). `skipped_cached`: experts the stager did not read
because the RAM cache already held them. `staged`: experts it read from disk
into pinned slabs. `pageable`: experts it had to read into ordinary (pageable)
memory because no pinned slab was free. `adopted`: staged experts the RAM cache
kept, instead of discarding, once the layer had used them. `min`/`max`: the fewest
and most experts of any one layer that the RAM cache already held when the stager
reached that layer; both read `None` if the stager stopped before reaching any
layer.
`pageable` above 0 is correct but slower: a layer far below the even share of
the cache can need more slabs than the reserve provides.

**`[Vaayu-MoE] prefill RAM admission: admitted=n declined=m cache=U/BGB`**
prints once per prompt read on a model whose RAM expert cache is slab-arena
backed (a pinned RAM expert cache), next to that forward's `[VAAYU-IO] token
summary`. `admitted`: experts the cache kept during this forward. `declined`:
offers the cache refused under its lock, counting both a reservation for an
expert about to be read that found no room and a staged expert offered to the
cache that it did not take. Visits that saw a full cache and skipped the attempt
without asking are not counted. `cache=U/B`: GB held and the GB budget after the
forward. On a model whose experts far exceed RAM and that has no prefill stager,
once the cache is full nothing is offered, so the line reads
`admitted=0 declined=0`; with the stager every staged expert is still offered
when its layer is done, so a full cache reads `admitted=0 declined=<staged
count>`. Nothing is ever evicted to admit an expert during a prompt read, and no
prompt text appears in either line.

### KV spill lines

The KV spill lines in `server.log` start with `[Vaayu-Spill]`. Every load prints one line
saying whether spill runs (a CPU load, or one where CUDA is unavailable, prints `OFF: not a
CUDA load` or `OFF: KV_SPILL is False`); `env.json`'s `kv_spill` records the same:

- **`ON: dir=…, pinned=N/M transformer layers, max_seq_len=S, reserve=… (KV cap …,
  staging …), host ring …, disk budget …`**
- **`OFF: <why>`**, one of: `KV_SPILL is False`; `MoE model …`; `not a CUDA load`;
  `KV cache is not the plain bf16 ring (…)`; `attention is not uniform across layers`;
  `KV layout not derivable from config`; `PREFILL_CHUNK_SIZE=0 …`; `ENABLE_KV_PERSIST is
  on`; `a weighted drafter is configured`; `the KV reserve is already at the floor …`;
  `spill dir unusable: …`; `every transformer layer is pinned …`; `spill would not
  enlarge the default window …`; `spill would not pin more layers than today …`;
  `spill I/O setup failed (…)`; `MAX_BATCH_SIZE > 1 (spill is N=1 only)`.

With `MAX_BATCH_SIZE > 1` there are two `OFF` lines: the server's, naming the batch
width, then the engine's `KV_SPILL is False`, because the server hands it `False`. The
first is the cause; `env.json`'s `kv_spill` records that one. The server names the batch
width before it knows the model, so a MoE, CPU or weighted-drafter load names it too,
though spill would be off there anyway. An invalid `KV_SPILL` value fails the load at
every batch width, with the same `kv_spill must be False, True or "auto"` error.

With spill `ON`, the load's `[Vaayu-Cache] RAM layer cache budget …` line ends with
`; KV spill host ring X GB comes out of it only while a request spills`: the host ring
(the RAM buffer spill reads and writes through) is mapped at load but locked in RAM only
while a request spills, so the RAM layer cache starts with its whole budget. Each change
prints one line:

- **`host ring held: X GB pinned in T ms (RAM layer cache lend L ms); RAM layer cache gave
  back N layer(s) (Y GB), budget A -> B GB`**: the first forward that spills or reads
  spilled KV locked the ring. Before that, the RAM layer cache lowered its budget by `X`
  and dropped the cached layers the forward uses last until it fit (`N` layers, `Y` GB;
  `N` is 0 when the cache had room). `T` is the page-locking alone; `L` is the cache's
  part before it (waiting for queued layer copies, dropping layers, returning their
  memory to the OS). The request pays both. Requests that keep spilling keep the ring.
  `B` is negative when the ring is larger than the RAM layer cache's whole budget: the
  cache is then emptied and stores nothing until the ring is released.
- **`host ring released in T ms; RAM layer cache budget back to B GB`**: the first
  forward with nothing spilled unlocked the ring and dropped its pages (`T`), after every
  queued spill write had finished; the RAM layer cache reads the dropped layers back from
  disk on later forwards.

If locking the ring fails, that request fails with `KV spill: page-locking the N-byte host
ring failed (…)`, naming `KV_SPILL`; the RAM layer cache gets its budget back, and spill
stays on for later requests.

If the spill directory was removed while the server ran, the next spill file re-creates it.
If it cannot be re-created, that request fails with `KV spill: the spill directory … is gone
and could not be re-created and opened (…)`, naming `KV_SPILL_DIR` and `KV_SPILL`.

`WARNING` lines:

- `setting up the spill I/O in <dir> failed (…)`: the load falls back to spill off.
- `could not tell whether <dir> is on a rotational disk (…); accepting it`: sysfs gives no
  rotational flag for the spill directory's device. Spill runs; on a rotational disk it is
  much slower, so point `KV_SPILL_DIR` at an SSD if it is one.
- `cudaHostUnregister of the N-byte host ring failed (…, code C)`: releasing the ring
  failed, so it stays page-locked and keeps its RAM until a later release succeeds. Usually
  a broken CUDA context: restart the server.
- `a decode flush of the N spilled layers (…) is larger than the …-position write
  area`: a decode token can wait for the disk writer.
- `this request's resident KV needs … against a …-byte cap`: every unpinned layer is
  already spilled, so the request runs over the VRAM cap. Once per KV cache.
- `a write to this cache's KV spill file failed (…)`: a cached prefix's spill file was
  dropped unread, so no output used the bad write. Check the spill disk.

`spill disk budget: evicted pooled entries' spill files (… bytes) …` says cached
prefixes were dropped to make disk room for a request. The cached prefix that request will
be served is dropped last (never, when it takes that prefix's spill file over), and a request
that takes a file over is not charged again for the bytes the file already holds.

`admission refused N tokens: the KV_SPILL spill disk budget in KV_SPILL_DIR is short; gc.collect()
freed … bytes of spill files; re-checking once.` says a request did not fit the spill disk
budget, measured when the model loaded, even after cached prefixes were dropped. Vaayu
collects garbage once (a request that died can leave a spill file behind) and checks again.
If it still does not fit, the request fails with an error naming `KV_SPILL_DIR` and
`KV_SPILL = False`. This is a disk refusal, not a VRAM one: free space in `KV_SPILL_DIR` and
restart, point it at a larger drive, or shorten the context.

### Per-request logs

**`requests.jsonl`** is the per-request companion to `server.log`: one JSON
object, appended when the request ends — whether it completed, was refused
before generation, raised, or was abandoned mid-stream by the client. A
request never ends without a row, which is the point of the file — a `server.log`
traceback used to be the only trace of a failed request, with nothing that said
which request it belonged to.

Each row carries the prompt and completion token counts (`prompt_tokens` and
`tokens`), wall time and tok/s, the prefix-cache outcome, the resolved `finish`
value, and a `decode` object with the request's own disk traffic and cache
telemetry. `finish` is one of:

| `finish` | when |
|---|---|
| `stop` | EOS or a stop string |
| `length` | the token cap was hit — **output is truncated** |
| `tool_calls` | the model called a tool |
| `cancelled` | the request was cancelled before it finished, for any cancel reason — a client disconnect or a server shutdown |
| `error` | the request raised |
| `refused` | rejected before generation started — an oversized prompt, a missing `session_id`, a full queue, a request the model cannot render (no chat template, or `tools` it cannot take) |

The dividing line between the last two is the **status code, not the moment**:
`refused` is a 400 or 503 the client — or, for a missing chat template, the operator — can fix (the cases named above);
anything that raised and answers 500 is `error`, including a failure inside the
chat template, which is rejected before generation starts but is not the
client's to fix. Both values are **path-independent** — the same failure gets
the same word whether the request was streaming or not.

`cancelled` is a `requests.jsonl`-only value: a client that has already
disconnected never receives an OpenAI-vocabulary `finish_reason` for the
request it abandoned, so this row is the only place the outcome is recorded.
For a **non-streaming** cancellation the row and `server.log` deliberately
disagree: the log's `DONE` line prints the wire `finish_reason`, which maps a
cancellation to `length` because the OpenAI vocabulary has no other word for it,
while the row says `cancelled`. The row is the richer record; when the two
files differ on a cancelled request, this is why.

An `error`/`refused` row also carries an `error` object (`type`, `message`,
`traceback`). A `refused` row has the **same keys** as every other row — the
fields that are unknowable before generation starts (`prompt_tokens`, `cap`,
`prefix_hit`, `prefix_match_tokens`, `kv_spill`, `ttft_s`, `decode_tok_s`, `decode`, and
`wire`, because a route-level refusal is answered before any stream exists) are
`null` rather than absent, so a script can index any field on any row without
checking which kind of row it is. `id` and `client` are **not** null on a
refusal that came through the server: both are derived in the route, before the
refusal is decided, which is what lets a reporter's quoted request id join to
the row that rejected it. `cancel_reason` is null too, unless the refusal was a
queued request whose client had already gone (`abandoned_queued`).

**`kv_spill`** is this request's KV spill traffic. It is `null` when spill is off, and
on a `refused` row.

| key | what it is |
|---|---|
| `read_gb` | decimal GB read from the spill file during this request |
| `write_gb` | decimal GB written to it during this request |
| `stall_s` | seconds forwards waited for a spill read, this request |
| `write_wait_s` | seconds the engine was blocked on a full write area, this request |
| `spilled_layers` | **not a difference**: how many layers' KV was on disk at the request's last forward; `0` if it ran no forward |

Every row also carries `batch`: `null` for a request run on its own, or
`{"n": <int>, "members": [<session_key>, ...]}` when the dispatcher
ran it together with `n - 1` other requests as one batch.

**`arrivals.jsonl`** is the file for the one state `requests.jsonl` cannot show. A
`requests.jsonl` row is written when a request **ends** — completed, refused,
raised (including an exception raised between the arrival and generation, which
answers a bare 500 but still gets an `error` row) or abandoned — so a request that
never ends, because it hung or because the process was SIGKILLed mid-flight, leaves
no row at all. `arrivals.jsonl` gets one line the moment the chat-completions route
mints the request's id, before any refusal check, so a refused request appears in
both files. The join key is `id` (the `chatcmpl-...` the client was given): **an
`id` in `arrivals.jsonl` with no `requests.jsonl` row is a request that never
ended.** A request still running when you look is in the same state, so read it
after the server has stopped or been idle. It is not the complete picture of
unfinished work: a request whose body fails validation (a 422) is answered before
the route body runs and appears in **neither** file. Each line carries `ts`, `id`, `session`,
`stream` (resolved), `prompt_tokens` (always `null` — the prompt is not rendered yet
when the arrival is written; the row has it) and `sink_recoveries` (how many times
`server.log`'s sink has been reopened in this process). Ids, counts, times and
booleans only: no prompt, completion, user-agent or IP.

**`id`** is the `chatcmpl-...` string the client was given — on the row, and on
this request's `REQ`/`TTFT`/`DONE` lines in `sessions/<id>.log`. That file also
receives the stdout pump's lines (the `total=… io_wait=…` token summaries the
incident below was diagnosed from), which carry no `id=` and join on
`session=` plus the stamp as they always have. Rows otherwise key on
`session` plus a second-resolution `ts`, which under fan-out joins concurrent
requests to each other; `id` is what a reporter quoting their own client's id
joins to. It is `null` only for a library caller, which has no route to mint
one.

**`wire` — what the SOCKET did, as distinct from what the engine did.** Every
other number on the row describes generation. This one describes delivery, and
it exists because the two can disagree completely: a stream once delivered
about ten chunks and then nothing for 300 s while the engine healthily produced
629 tokens at 1.911 tok/s with `io_wait 0.0 s` on every token summary. Every
engine-side field on that row read healthy. Nothing recorded that the client
had received nothing.

`wire` is `null` when there was **no stream at all** — a non-streaming request,
or a refusal answered before the SSE frame was entered. A zero-filled block
would instead claim "the socket sent nothing", which is a different statement
about a request that did have a frame.

One streaming case lands there too, and the row says `stream: true`: a client
that vanished while the frame was suspended on its **first** `yield`. The
queue-position comment did go out, but the recording call after that `yield`
never ran, so nothing was recorded. That row reads `{"stream": true, "finish":
"cancelled", "cancel_reason": "abandoned_queued", "wire": null}` — read it as
"the client was gone before the first byte was accounted for", not as "no
stream at all".

| key | what it is |
|---|---|
| `chunks_sent` | `data:` frames written, heartbeats included |
| `comments_sent` | `: ...` comment lines written (the queue position, and a speculation warning if any) |
| `heartbeats_sent` | the subset of `chunks_sent` that were empty-content keepalive chunks |
| `bytes_sent` | characters written, chunks and comments together |
| `first_byte_s` | the first byte of any kind — usually the queue-position comment |
| `first_chunk_s` | the first **data chunk**: the first thing a chunk-counting client sees |
| `last_chunk_s` | the last data chunk |
| `max_silence_s` | **the headline number**: the longest run with no data chunk |
| `max_silence_at_s` | when that span started |
| `tokens_held_at_max_silence` | tokens generated while that span was open |
| `buffering` | `null`, or `{opened_at_token, tokens_buffered, bytes_buffered}` for a buffered tool call |
| `engine_started_s` | request arrival → the engine's own `started` |

**Every count is as of ROW time, not end of response.** The engine writes the
row from its own `finally`, when *generation* ends — while the SSE frame still
has the final chunk, any `tool_calls` chunk and `data: [DONE]` to send. Those
are milliseconds and they are not counted here, so `chunks_sent` is typically a
few short of what the client received. The silence this block measures happens
during generation, which is why the row is written where it is.

**`max_silence_s` counts data CHUNKS, not bytes.** A comment line moves
`bytes_sent`, `comments_sent` and `first_byte_s`, and deliberately does **not**
end the span: a client's timeout counts chunks, so a stream carrying only
comments still looks dead to it. That is why both heartbeats (during prefill or
queueing, and inside a buffered tool call) are empty-content data chunks, not
comments.

**The wait before the first token counts as silence**, and that is not a defect:
the span starts at request arrival, because the wait for the first chunk is
client-visible silence exactly as a mid-answer stall is. With the heartbeat on,
each heartbeat chunk ends a span, so `max_silence_s` stays near
`SSE_KEEPALIVE_S`; with it off, a cold prefill can show tens of seconds or
minutes. Tell the two cases apart by where the span started. `max_silence_at_s` at or near `0` with
`tokens_held_at_max_silence: 0` is the prefill-or-queue case: the client was
waiting for the answer to begin. A span that starts at `last_chunk_s` with
tokens held is the mid-answer case: the client had begun receiving the answer
and then stopped, which is the one worth chasing.

**`max_silence_s` is `null`, never `0`, for a request whose socket never carried
a data chunk** — the most stranded a chunk-counting client can be. A `0` there
would be a measurement ("quiet for no time") and would read as a healthy wire on
exactly the rows most likely to be broken; `tokens_held_at_max_silence` is
`null` with it. The row still carries signal in that case: `first_byte_s` says
whether anything at all reached the socket, and `comments_sent` says how many
keepalives went out while the client got no chunk.

**Time origins — read this before comparing two fields on one row.** Every `_s`
inside `wire` is measured from request **arrival**. `ttft_s` and `wall_s` on the
row are measured from the engine's own `started`, which is *after* admission.
`wire.engine_started_s` is the offset between the two, and without adding it a
reader comparing `wire.first_chunk_s` against `ttft_s` is wrong by however long
the request sat in the queue.

`ttft_s` is the time from the engine's own `started` to the **first generated
token**, on streaming and non-streaming rows alike, though the two stamp it at
different points: a non-streaming row inside the generation thread at the token
itself, a streaming row when the first chunk reaches the consumer loop (after
detokenization and a queue hop), so a streaming `ttft_s` runs slightly later.
It is `null` only when the
request never produced a token: a raise or a refusal before the first token. The
inverse also holds: a raise AFTER the first token can leave a row with `tokens: 0`
and a real `ttft_s`, because a token genuinely existed. No prompt or
completion text is added.

**`tokens_held_at_max_silence` vs `buffering.tokens_buffered` — which one
answers "how many tokens sat in the buffer".** `buffering.tokens_buffered`
does: it counts from the tool-call open marker to the end of generation, and for
the incident above it is the field that reads 620. `tokens_held_at_max_silence`
belongs to the longest *silence span*, and with the heartbeat on (the default)
that span is broken every `SSE_KEEPALIVE_S` — so the field becomes the largest
**inter-heartbeat** token count. A smaller number, and the right one for "how
long was the client left with no chunk".

**Both are approximate, in both directions.** The count is the engine's running
token total as the SSE frame sees it, and generation, the streamer pump and the
async frame are three separate threads: the streamer enqueues decoded text
*before* the id sink is extended, so the total can lag the delta being written
as easily as it can lead it. Read them as "about this many", not as exact
boundaries.

**`bytes_sent` and `buffering.bytes_buffered` count characters, not bytes** —
`len()` on a `str` — so a non-ASCII answer under-reports.

**`cancel_reason`** says which cancellation ended a request, in one word,
alongside `cancel_detected_at_s` (arrival → the moment the cancel was ISSUED,
not when the generation noticed it), `cancel_honoured_at_s` (arrival → the moment
the generation worker actually exited; read the two together, as
`cancel_honoured_at_s - cancel_detected_at_s` is how long the cancel waited;
`cancel_honoured_at_s` is `null` when no worker had started, as on an
`abandoned_queued` row) and
`s_since_last_chunk` (how long the wire had been quiet at that moment: "it timed
out" and "someone pressed stop" differ by exactly this). First write wins, so
the teardown that a disconnect causes cannot relabel the real reason. All four
are `null` on a request nothing cancelled.

| `cancel_reason` | when |
|---|---|
| `client_disconnected` | the **non-streaming** disconnect watchdog saw the client go away |
| `stream_closed` | the SSE frame was closed — a streaming client that disconnected or timed out |
| `abandoned_queued` | a queued request was dropped because its client had already gone |
| `shutdown` | SIGINT/SIGTERM cancelled a **live** generation |

Two orderings surprise people. First, **a streaming client that times out
mid-answer — the class this whole block was built for — reports
`stream_closed`, not `client_disconnected`**: the disconnect watchdog is created
only on the non-streaming route, after the streaming branch has already returned
its response, so a streaming disconnect arrives as a closed generator instead.
Second, on a **non-streaming** queued drop the watchdog has usually already
written `client_disconnected` and first-write-wins keeps it — which makes
`abandoned_queued` in practice the streaming/ASGI-cancel label. For the same
reason a shutdown that cancels the ASGI task before the engine is reached reads
`stream_closed` or `abandoned_queued`; only a request that was actually
generating gets `shutdown`.

**`s_since_last_chunk` falls back to the time since ARRIVAL** when no data chunk
ever went out — the opposite of `max_silence_s`'s deliberate `null`, because the
question it answers ("how long had this client been waiting") always has one.

**`client` is a derived shape, never the client's own string:**
`{"family": ..., "version": ..., "forwarded": true|false}`. `family` is one of
`openai-python`, `openai-js`, `anthropic-sdk`, `curl`, `httpx`,
`python-requests`, `aiohttp`, `node-fetch`, `undici`, `axios`,
`go-http-client`, `browser` — or `unknown`, which is a normal value and not an
error. `version` is the **major** number only. `forwarded` is the **presence**
of a forwarding header (`x-forwarded-for`, `forwarded`, `x-real-ip`, `via`), so
it says "a proxy hop sat in front of this request" and never says where: those
header values are not read at all. **The raw user-agent is never stored**,
because it can carry a machine name or a build string and a mailed folder must
not. `client` is `null` only for a library caller.

Two accepted quirks: a version of five or more digits reports `null` rather than
a truncated number — that digit bound is the only channel through which
client-controlled characters could reach a log file, so it is deliberately
tight — and an `anthropic/v3`-style user-agent under-reports its version as
`null`.

**uvicorn's access log is scrubbed too, since 2026-11-09.** It used to record
the connecting peer's address, and `CAPTURE_STDIO` tees it into `server.log` —
over Tailscale that is a stable identifier for the sender's machine. The access
log stays **on**, because it is the only record of a request that never reached
a route; the address is replaced before the line is formatted, so it reaches no
file, formatter or handler:

```
remote - "POST /v1/chat/completions HTTP/1.1" 200
local - "GET /health HTTP/1.1" 200
```

`local` means loopback — which is what a request through a `tailscale serve`
front-end looks like — `remote` means anything else, and `-` means uvicorn
reported no peer at all. That distinction is the diagnostic part (front-end
versus a direct tailnet bind); the address itself is not. It is one logging
filter on `uvicorn.access` (`logs.ScrubPeerAddr`, wired through
`logs.uvicorn_log_config()`), **no knob** — a folder you can mail should not
depend on remembering to set one. Logs written before that date still contain
the addresses.

**A live warning in `server.log`, once per request.** While a stream is open the
server also checks the span that is quiet *now*, and prints a **pair** of lines:

```
[Vaayu-Server] WARNING: a stream has sent no data chunk for longer than the 45 s
threshold, max(3 × SSE_KEEPALIVE_S, 45 s). … Printed once per request; the line
below names the request and its numbers.
[Vaayu-Server] quiet stream chatcmpl-…: no data chunk for 47 s with 0 tokens
generated and held meanwhile (threshold 45 s).
```

The threshold is `max(3 × SSE_KEEPALIVE_S, 45 s)` — derived, with no knob of its
own. Only the **first** line is harvested into `env.json`'s `warnings` array, so
it reaches you even from a pasted tail, and because that line is the same text
every time it collapses to **one** entry however many requests stall. That is
why it carries no id and no seconds: that buffer dedupes on the exact message
and holds 200 entries, so a per-request warning would crowd out every other
warning for the rest of the run. The second line is where the id and the numbers
are, in `server.log`; the row carries them too, as `max_silence_s` and
`tokens_held_at_max_silence`. It is **best-effort, not a watchdog**: it is
evaluated only where the SSE frame happens to wake, which leaves two cases it
can really fire in:

- the **prefill/queue** window with keepalive on, but only if the server's own
  loop was held up past the threshold (the heartbeat chunk is written after the
  check);
- the **buffered tool-call** window with keepalive **off**: each arriving token
  wakes the check and nothing is writing chunks.

With keepalive on (the default), heartbeat chunks reset the span every
`SSE_KEEPALIVE_S` and the threshold is always above that, so in practice the
warning does not appear. That is correct rather than broken: the client is
getting a chunk that often. With `SSE_KEEPALIVE_S = 0` there is no wakeup at
all outside the token path, so a quiet queue has nothing to print from.

**No knob.** `id`, `wire`, `cancel_reason` and `client` are always on and free —
integer counters plus one monotonic clock read per frame written. Nothing was
added to `vaayu/server/config.py` for them, and the only setting they read is
`SSE_KEEPALIVE_S`, which the warning threshold above is derived from.

**Under a batch (`batch.n` > 1) `wire` is partial**, in the same way `decode` is.
The row still carries `id`, `client` and the socket's own chunk and byte counts,
but the batched path calls neither `note_engine_started` nor `note_tokens`, so
four fields read `null`: `engine_started_s` (no engine-start origin was ever
recorded) and the three derived from the per-stream token total —
`tokens_held_at_max_silence`, `buffering.opened_at_token` and
`buffering.tokens_buffered` — including on a stream that held tokens back. Those
three used to read `0` there, which claimed "the wire was quiet and nothing was
generated": the one false-healthy reading they exist to prevent.
`buffering.bytes_buffered` is counted by the socket's own frame and stays real.
N>1 accuracy was a stated
non-goal for these fields, and the server runs one request at a time by default
(`MAX_BATCH_SIZE = 1`), so this only appears once batching is turned on.

Inside `decode`: `bytes_read_gb` and `gb_per_token` are this request's own NVMe
traffic **when `batch` is `null`** — the difference between the persister's
read-byte counter at the end of the request and at its start (see the
`bytes=`/`gb_tok=` fields below for what that counter does and does not
count). `mean_expert_stall_s` is the same kind of diff over the engine's
expert-disk-stall total.

**Under a batch (`batch.n` > 1), `decode` is the WHOLE BATCH's counters, not
this row's own**, and is flagged `"shared": true` so nothing sums N rows into
a traffic figure that never happened on the wire. `tokens` and `ttft_s` stay
genuinely per-stream, but `wall_s` and `decode_tok_s` are also batch-wide: a
stream that retires early is still charged the batch's full wall time and its
own `decode_tok_s` understates. `prefix_hit` is batch-wide too — it reads
`true` on every row in the batch if any one member hit the prefix cache.

`prefix_match_tokens` is how many of the prompt's tokens the prefix cache already
held — read it against `prompt_tokens`. `prefix_hit` alone is `true` for a
one-token match, so a session whose reuse has collapsed (a changed system prompt,
a re-ordered file) still reads as a hit; `prefix_match_tokens: 44` beside
`prompt_tokens: 7517` is what shows it. It is `0` on a miss and on a model with no
prefix cache, and batch-wide in the same way `prefix_hit` is. Under a batch (`batch.n` > 1) each row
carries the SUM of every member's matched tokens, which can exceed that row's own
`prompt_tokens`, so rows must not be summed (the reason `decode` is flagged
`"shared": true`). The engine always
re-runs at least the last prompt token, so a full match reads `prompt_tokens`
while `prompt_tokens - 1` positions were actually reused. The same number is on
the wire as `usage.prompt_tokens_details.cached_tokens`
([server reference](server.md#62-resend-the-full-history-every-turn)), but clamped to
`prompt_tokens - 1`: the wire value EQUALS `prefix_match_tokens` on a partial match and
is exactly 1 lower on a full match, so `prompt_tokens - cached_tokens` is never 0.
`prefix_match_tokens` itself stays the raw counter.

`expert_misses`, `expert_ram_hit_rate` and `expert_vram_hit_rate` are **not**
diffs — they are the engine's counters read once, at the end of the request.
That is deliberate: the engine resets those specific counters at the
prefill→decode boundary, inside each request, so a decode pass's hit rate is
not polluted by prefill's near-100%-miss cost. The point-in-time reading is
therefore the correct per-request figure, not a shortcut. When a request never
reached a decode pass — it failed during prefill, or produced no tokens — that
reset never fired, and these three fields come back `null` rather than the
*previous* request's numbers dressed up as this one's.

`peak_rss_gb` and `peak_vram_gb_process` are high-water marks, not this
request's own peak. `peak_vram_gb_process` in particular is a **process**
figure: CUDA's peak-memory counter is process-global, and Vaayu deliberately
never resets it, because resetting it would corrupt the VRAM calibration
measurements that read the same counter elsewhere. Expect it to only ever hold
steady or climb across a run — a rising number here is not a leak, it is the
model's true ceiling being reached once and remembered.

**The `bytes=`/`gb_tok=` fields on `server.log`'s `[VAAYU-IO] token summary`
line.** These count bytes **requested of the NVMe drive** for that one token —
counted where the read is submitted, not where it completes, so the figure is
what was asked of the device rather than a confirmed-delivered byte count. The
length counted is whichever one the submitting call has to hand, and they are
not uniform: the O_DIRECT paths count the sector-aligned length they actually
ask the kernel for, the preadv fallback counts the unaligned request length, and
the non-pinned `safetensors` load counts the materialised tensor bytes. Read it
as an account of disk traffic, not a block-exact one. They are decimal GB (`gb_tok`), matching every
other GB figure this engine prints.

Anything a cache serves — the expert RAM cache, the expert VRAM cache, the
non-expert tensor cache — contributes zero to this pair, because the counting
happens inside the persister's own read functions, which a cache hit never
reaches. Do not confuse `gb_tok` with `expert_disk` on the same line:
`expert_disk` is a **stall duration** (seconds spent waiting on those reads),
not a byte count.

**The `rss=` field on the same line is sampled.** The engine reads the
process's resident size on its first forward pass and then on every 32nd; the
passes in between repeat the last value. A tool that needs the resident size
per token must read `/proc/<pid>/status` itself.

**Host-memory hygiene runs after the response, not between tokens.** Inside
the server the engine no longer runs its garbage collection and `malloc_trim`
every 32 forward passes in the middle of a request. It marks them due, and the
server runs them once the body of a successful (200) response has been sent,
holding the engine lock, and prints `[Vaayu-Server] deferred hygiene: <N> ms`
to `server.log`. After a refused or failed request they stay due until the next
successful one. A request that arrives during those N milliseconds waits for
them: 75–99 ms on a hybrid (linear-attention) MoE with a warm expert cache, under 40 ms on the
other checkpoints measured (2026-10-07). A library caller (`AutoModel` without
the server) keeps the every-32-pass cadence.

**`vaayu_telemetry.json` is no longer written.** The engine used to rewrite
that file in the working directory at the end of every request, which on
A hybrid (linear-attention) MoE cost about 0.29 ms per token held in its ring: about 1.2 s per
request once the 4,096-token ring is full (extrapolated). The per-layer timing
ring is still kept in memory, and a library caller can write it on demand with
`model.telemetry.dump_json(path)`; the server exposes no endpoint for it. On a
decode pass that is eligible for CUDA-graph replay (one token, one stream), a
layer that is resident in VRAM records no per-layer entry, whether or not that
layer was actually replayed; a streamed layer always does.
