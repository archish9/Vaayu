"""Vaayu server configuration -- edit this file, there are no CLI flags.

    ./venv/bin/python -m vaayu.server

Every value below is documented in `vaayu/server/README.md`, with the measured
cost of getting it wrong. The defaults are already the fast ones and differ from
`vaayu_base`'s library defaults on purpose: a server holds one model for its
whole life and should fill the box.

Machine-specific values (MODEL_PATH above all) belong in `config_local.py`,
which is gitignored and shadows anything set here -- see the tail of this file.
"""

# --------------------------------------------------------------------------
# Serving
# --------------------------------------------------------------------------

# Checkpoint directory. REQUIRED -- the server refuses to start without it.
MODEL_PATH = ""

# The `id` reported by /v1/models and echoed in responses. None uses the
# checkpoint path; set something short and stable so clients can hardcode it.
SERVED_MODEL_NAME = None

HOST = "127.0.0.1"          # "0.0.0.0" to expose on the LAN
PORT = 9999
DEVICE = "cuda:0"

# Waiting requests allowed before 503. ONE runs at a time regardless.
QUEUE_DEPTH = 8

# Refuse a request that names no session. An unnamed request still gets prefix
# reuse (the pool auto-matches), but its key is a hash of the prompt's first 64
# tokens -- so two agents sharing a system prompt land on ONE entry and evict
# each other, and reuse collapses to zero rather than degrading. OpenAI's `user`
# field counts as a session, so an OpenAI-native client is not locked out.
REQUIRE_SESSION_ID = True

# Refuse to start while another process holds GPU memory on DEVICE. Vaayu sizes
# its PINNED budgets (the expert arena, the staging buffers) ONCE, from what is
# free at load, so a forgotten container costs every token for the life of the
# run -- and the loss is invisible in the output. (The cross-turn prefix POOL is
# the exception since 2026-12-08: it is re-sized against a live basis on every
# served request, so it recovers room that comes back. Nothing pinned does.) See "Vaayu needs the machine to itself" in the
# top-level README.md. Set False for a box you deliberately share; it then only warns.
REQUIRE_EXCLUSIVE_GPU = True

# How much VRAM another process must hold before it is worth refusing over.
# A bare CUDA context is 128 MiB on this box, so at 0 a stray notebook -- or any
# process merely importing torch -- refuses the boot while costing nothing.
# Anything under this is still REPORTED, just not treated as a blocker. Only
# processes on DEVICE count at all; a job on another GPU is not Vaayu's problem.
EXCLUSIVE_GPU_MIN_MIB = 256

# How long to wait for a blocking holder to drain before refusing the boot. The
# holder is usually a prior Vaayu that has not finished releasing its VRAM, so a
# refusal is a permanent verdict on a transient condition -- and under the
# service's Restart=always it becomes an invisible respawn loop (measured on
# this box: 2547 failed starts, ~6.5 h of endpoint-down). Too low and the loop
# comes back; too high and a boot sits waiting while the GPU is genuinely busy
# with other work. Must stay under the unit's TimeoutStartSec (600), or systemd
# calls the wait a failed start. 0 = refuse immediately (the pre-fix behaviour).
EXCLUSIVE_GPU_WAIT_S = 120

# Delete the ORIGINAL downloaded shards once Vaayu's own split copy is verified
# complete (every layer has its .safetensors AND its .done marker), reclaiming
# 39-66 GB per checkpoint. A server holds one checkpoint for its whole life, so
# once the split is known good the duplicate is pure waste -- set True to reclaim
# it.
#
# OFF by default (2026-10-15, S55-B): "complete" is NOT "loadable". The check
# above passes for a split whose .done markers are all present yet which the
# engine cannot actually load (an unsupported quant or architecture), and the
# delete fires regardless -- so the first boot of a fresh download split it, then
# DELETED the 111 GB of originals, leaving only a split copy that would not load.
# Recovery was a re-download. Defaulting OFF means no first load ever deletes a
# download before it has proven it can serve the model.
#
# IRREVERSIBLE when True. Recovery is a re-download. The removal follows
# symlinks, so a shard linked into the shared HuggingFace cache takes the cached
# blob with it, which affects every other tool sharing that cache. Turn True
# once a checkpoint loads and serves, to reclaim the 39-66 GB duplicate.
DELETE_ORIGINAL = False

# Let the model emit a reasoning block before its answer. OFF by default: the
# trace costs the same tok/s as the answer and the caller did not ask for it.
# Templates that expose their own flag are told; one that hard-codes an open
# `<think>` (MiniMax-M2.7) gets the block closed for it. A request may override
# per call with `"enable_thinking": true`.
ENABLE_THINKING = False

# What `stream` means when a request omits it. True, NOT OpenAI's false: a
# non-streaming response sends nothing until the last token. An explicit
# `"stream": false` in the request still wins.
DEFAULT_STREAM = True

# Seconds of silence on a stream before the server breaks it with a heartbeat.
# TWO windows are silent, and the heartbeat differs because what listens does.
#
# 1. PREFILL/QUEUE -- nothing reaches the client between the opening role chunk
#    and the first generated token: 26 s on a cold
#    MiniMax-M2.7 load, and MINUTES on a large agentic prompt (prefill scales
#    with prompt length). A reverse proxy or tunnel with an idle timeout (ngrok
#    free, most load balancers: 30-60 s) drops the connection during that
#    silence, so the client sees the stream die before any token -- the failure
#    that motivated this knob. Heartbeat: an empty-content data CHUNK (since
#    SSE-PREFILL-HEARTBEAT; it was a `: keepalive` comment before, which
#    clients timing out on "no data chunk" ignored).
#
# 2. A BUFFERED TOOL CALL -- from the tool-call open marker to the end of the
#    answer, `_sse` holds every delta back (partial tool-call JSON breaks
#    clients that parse each delta), so the wire is silent for as long as the
#    model keeps generating inside the call. Measured on a Rudra agent run
#    (2026-11-08): 9 tokens of prose, then 620 tokens of tool-call body at 1.91
#    tok/s = 300 s of silence with the engine perfectly healthy (io_wait 0.0 s),
#    and the client gave up. Heartbeat: an empty-content CHUNK, because a client
#    that times out on "no chunk for N seconds" does not count comments. It
#    cannot end the stream (that shape is an empty delta plus a finish_reason)
#    or change the assembled answer.
#
# Both fire ONLY while the wire is silent: once content flows (every ~0.5 s even
# on the slowest target) nothing is sent.
#
# COST OF GETTING IT WRONG: too HIGH (or 0 = off) re-exposes the drop on any
# prefill longer than the proxy's idle timeout, AND leaves a long tool call
# indistinguishable from a hang to its client -- a dropped request, retried from
# scratch, is minutes of wasted compute on this hardware. Too LOW is nearly free
# (a few extra bytes). It does NOT help a stream dropped by a TOTAL-duration
# limit (bytes are flowing then); only model choice or a shorter answer does.
# Default 10 s clears a cold MiniMax prefill with a couple of frames and sits
# well under a 30-60 s idle cutoff and under every client chunk timeout seen.
# The heartbeat is an empty-content data CHUNK (not a comment), so clients that
# time out on "no data chunk for N s" count it.
SSE_KEEPALIVE_S = 10

# Where logs are written. One directory per process, `<LOG_DIR>/run-<UTC>/`,
# with `<LOG_DIR>/latest` always pointing at the newest. Within it,
# `server.log` receives EVERYTHING the process emits -- Python prints,
# uvicorn, and the vaayu_rust io_uring lines, which are captured at the
# file-descriptor level because Rust writes them straight to fd 2.
# `sessions/<session_id>.log` gets the whole process stream for that session
# (not just lifecycle events), which is the file to read when one session
# misbehaves.
LOG_DIR = "logs"
CAPTURE_STDIO = True        # False leaves the console alone; only session logs
LOG_ROTATE_MB = 50          # server.log rolls to server.log.1 past this

# --------------------------------------------------------------------------
# Stall dumps -- `<run dir>/stalls.log` (D3)
# --------------------------------------------------------------------------

# Leave a TRACEBACK behind when a request stops producing tokens for longer
# than it plausibly should. ON by default: the row's whole value is that the
# NEXT occurrence leaves a frame, and the failures this exists for were
# diagnosed only from outside the process (journal, oomd) because the engine
# itself wrote nothing. Two arms fire at the gap, both into `stalls.log`:
#
#   the C arm  faulthandler's own timer thread, which does NOT need the GIL, so
#              it still dumps while a native call holds it (measured during this
#              module's review: a 7.71 s GIL-holding call, 15/15 fires, while a
#              Python poll thread got 1 of ~39 polls). Re-armed per token: the
#              hook measured 55.9 ns armed / 20.1 ns off, and the whole
#              stopping-criteria call 989 -> 1067 ns (both measured in-process
#              on this box when the wiring landed, 2026-12-03 -- 2M and 200k
#              iterations, min of 5 reps; the module's own review measured the
#              same hook at 65-71 ns under a fake and a real faulthandler);
#              plus ~12.9 us per ACTUAL re-arm (that figure is the module's
#              review measurement, not re-taken here), at most one per
#              decode_gap/4, so at the 60 s decode floor below, at most one per
#              15 s of decode, whatever the token rate.
#              This is why no profiler is used: a ptrace profiler corrupts the
#              native io_uring ring.
#   the python arm  a ~1 Hz daemon thread, at most one dump per request. It can
#              be starved by exactly the native call the C arm survives, and is
#              kept because its dump carries a `Current thread` line the C
#              arm's does not.
#
# COST OF GETTING IT WRONG: `False` leaves the next hang undiagnosable from the
# inside -- the state this feature was written out of. `True` costs the per-token
# hook above (against a 40-600 ms token here), one daemon thread per request,
# and an appended `stalls.log`; nothing on the wire and no change to any output.
STALL_DUMP = True

# How many times its own measured pace a request may miss before it counts as
# stalled. The gap is `margin x new_positions x s/position` before the first
# token and `margin x s/token` after it, floored at the TWO knobs below -- one
# per phase; both paces are EMAs (alpha 0.3) over COMPLETED requests'
# requests.jsonl numbers, so this knob is the only lever that LOWERS a gap --
# a floor can only raise it.
#
# WHAT IT ACTUALLY GOVERNS AT THE SHIPPED DEFAULTS -- READ THIS BEFORE TUNING
# IT: only the LARGE-PREFILL case, above roughly 16k-51k new positions. Both
# floors dominate everywhere else, in BOTH phases:
#   prefill  the 600 s floor wins below ~16k-51k new positions (600 / (2 x the
#            0.01886-0.00591 s/position EMA range)). INTENDED: a small prefill
#            has no business producing a dump.
#   decode   the 60 s floor ALWAYS wins in practice -- `margin x s/token` would
#            need s/token > 30 s at this margin, ~46x the slowest token
#            measured on this box (~0.65 s, see app.py's DISCONNECT_POLL_S
#            note). So the decode gap is a flat 60 s and this knob does not
#            move it. Splitting the floors fixed the ten-minute decode blind
#            spot; it did NOT make the margin relevant to decode.
# Raising this knob therefore widens exactly one thing: the gap on a prefill
# already past that crossover. Lowering it narrows the same one thing, until it
# reaches a floor, and then nothing.
#
# WHY 2.0 AND NOT 3.0: replayed over the 235 qualifying rows of this box's
# `logs/run-*/requests.jsonl` (prefix match < 0.5 and >= PREFILL_CHUNK_SIZE new
# positions -- the filter the estimator applies), the per-position EMA holds
# 0.00591-0.01886 s (median 0.00900). At margin 3 a 30,000-position prefill
# therefore tolerates 532-1698 s (median 810 s), which is ABOVE the 369-602 s
# window of the silent-answer symptom on 86.4 % of that trajectory -- i.e. it
# would not have fired on the thing it was built for. At 2.0 the median 30k gap
# is ~540 s, inside that window.
#
# COST OF GETTING IT WRONG: too LOW dumps tracebacks on healthy long prefills
# (legitimate prefill silence reaches ~220 s on this box at MAX_SEQ_LEN=32768),
# which costs log volume and a false alarm, never a request; too HIGH is the
# feature not firing at all, which is indistinguishable from not having it.
STALL_DUMP_MARGIN = 2.0

# The floor under the PREFILL gap -- the silence BEFORE the first token, so also
# the whole gap on the first request after a restart, when nothing is measured
# yet. An operator/hardware-scale constant (how long you will wait before you
# want a traceback), never a model number.
#
# MUST BE > 0. A non-positive gap is refused outright (faulthandler rejects it),
# once per process, with the warning rate-limited to one line per 5 s -- so a 0
# here does not disable the feature loudly, it ships an instrument that is
# silently off.
#
# COST OF GETTING IT WRONG: too LOW and the first request of every run dumps on
# a prefill that was merely long (~220 s of legitimate silence at
# MAX_SEQ_LEN=32768 on this box); too HIGH and nothing fires until it elapses,
# however much the estimate has learned -- it is a floor, not just a bootstrap
# value. At this default it DOMINATES the derived prefill gap below roughly
# 16k-51k new positions (600 / (2 x the 0.01886-0.00591 s/position EMA range),
# and that is INTENDED: a small prefill has no business producing a dump, and
# STALL_DUMP_MARGIN governs the large-prefill case the arm exists for.
STALL_DUMP_PREFILL_FLOOR_S = 600.0

# The floor under the DECODE gap -- the silence BETWEEN tokens, once one has
# arrived. SEPARATE from the prefill floor on purpose: pinned to the 600 s above
# it, nothing dumped until TEN MINUTES of token silence -- i.e. after the client
# has already given up, which defeats the point of collecting the evidence.
#
# THIS KNOB *IS* THE DECODE GAP, in practice. `margin x s/token` would have to
# exceed it to matter, which needs s/token > 30 s at the shipped margin of 2 --
# ~46x the slowest MEAN token measured on this box (~0.65 s; the worst
# INDIVIDUAL token is unmeasured, see below). So do not read the
# split as having made STALL_DUMP_MARGIN relevant to decode: it did not. Tune
# decode detection HERE.
#
# MUST BE > 0, for the same reason as the prefill floor.
#
# WHY 60 -- AND WHAT IS NOT MEASURED, which matters more than the bracket:
#
# THE QUANTITY THIS FLOOR GOVERNS -- the worst SINGLE-TOKEN decode gap -- IS
# UNMEASURED on this box. What is measured is the MEAN token: 0.5297 s cold and
# 0.4851 s warm (MiniMax-M2.7, 150 and 50 streamed tokens, recomputed as
# (wall_s - ttft_s)/(tokens - 1) from
# logs/run-2026-12-03T13-32-34Z/requests.jsonl), so this floor is ~113x the mean
# token. Settling the worst case needs PER-TOKEN gap instrumentation that does
# not exist -- the token summaries resolve to 100 ms -- and the ruling was NOT to
# spend an on-device run on it: one token would have to take over 60 s for a
# false fire, and the cost of being wrong is one spurious traceback appended to a
# file. Treat the bracket below as what it is.
#   too LOW   -- the nearest measured span is 17.66 s, and it is a WIRE silence
#               (the gap between SSE chunks, which spans prefill-to-first-chunk
#               and is bounded by the keepalive), NOT a decode inter-token gap
#               (figure from this row's design doc,
#               `docs/superpowers/specs/2026-11-25-D3-signal-stop-and-orphan-hang-design.md:72`,
#               NOT re-measured in this work; its run folder is gone, so where in
#               the request it fell is not re-checkable). It brackets this floor
#               only as the largest silence any client has seen from this server.
#               Of the 304 surviving `requests.jsonl` rows carrying
#               `wire.max_silence_s` the worst is 13.80 s, and this row's own
#               largest, 10.71 s, began at 60.03 s inside a 67.8 s PREFILL with 5
#               tokens held -- i.e. that class of figure is heartbeat-bounded
#               prefill time, not token silence. Set the floor under it and a
#               legitimately slow turn costs a spurious traceback.
#   too HIGH  -- 60 s is 5x under Rudra's DEFAULT inter-chunk timeout (300 s;
#               `src/rudra/config/schema.py:345` in the SEPARATE RudraAnvil
#               repo -- not a path in this one -- wired as
#               `stream_chunk_timeout`; 600 s in the measured runs), so the dump
#               exists before the client disconnects. At or above that timeout
#               the evidence arrives after the client has gone.
STALL_DUMP_DECODE_FLOOR_S = 60.0

# --------------------------------------------------------------------------
# Speed
# --------------------------------------------------------------------------

# -1 auto-fills the VRAM budget with transformer layers. 0 pins the shared
# layers only, so every transformer layer streams from NVMe on every token
# while the pinning budget sits idle: measured 13x on Llama-3.2-1B, 2.0x on
# MiniMax-M2.7, 1.27x on Llama-3.3-70B. N pins the first N.
MAX_PINNED_LAYERS = -1

# Cross-turn KV prefix reuse -- the largest measured lever here (136-377x TTFT)
# and exactly the workload an agent resending its history every turn creates.
ENABLE_PREFIX_CACHE = True

# Let a request with NO session id still find a prefix entry, by matching the
# longest shared prompt prefix instead of an exact key. This is the behaviour
# REQUIRE_SESSION_ID's note above describes; until 2026-09-10 the server could
# not turn it off. Leave it True unless you have measured a reason: with it
# False an unnamed request gets NO reuse at all rather than approximate reuse,
# which on this workload is the larger loss. A request that names a session
# with an entry in the pool keys exactly; one whose session has NO entry yet
# still falls back to this auto-match (prefix_cache.lookup()).
AUTO_PREFIX_MATCH = True

# Context to plan VRAM for. None DERIVES the largest context whose predicted
# peak fits the reserve floor -- the shipped path, and the one every measured
# figure here was taken at.
#
# The only reason to set it: asking for a SHORTER context hands the difference
# back to the expert cache, which is the decode bottleneck on both MoE targets.
# On a FLASH load it buys no VRAM (row 31, 2026-09-12): the reserve is
# max(predicted peak, 3.5 GiB floor) and already sits ON the floor at the derived
# 8192 on both MoE models, so 4096 returns zero VRAM and does not lift the
# "Restricting VRAM cache to the first 65/94 MoE layers" warning. On a
# score-materializing load (sdpa, or eager: gpt-oss on the server default; dense
# too) the floor is the flash-parity reserve, and a requested value below flash
# parity lowers it (S15 L-b, 2026-10-01), returning VRAM to pinning and the expert
# cache. A MoE load whose floor the protected-weights guard already holds at the
# 3.5 GiB base (DeepSeek-V4 today) gets nothing back from a shorter context. On the RAM side it is the SAME knob as
# PREFIX_SESSIONS -- only the product `sessions x max_seq_len` is visible
# downstream, so 1 x 8192 and 2 x 4096 are literally one configuration.
# The cost of getting it wrong is two-sided and both sides are loud, not silent:
# above the box's S_max the load REFUSES (VramPlanError, naming S_max), and
# above the derived operating point but under S_max the load succeeds while the
# larger KV reserve eats the pinning budget -- at 0 the engine warns that every
# layer now streams from disk on every token. Neither degrades quietly.
MAX_SEQ_LEN = None

# Dense KV spill: the KV of the transformer layers that are not pinned lives on
# the NVMe and streams back each forward, so more layers stay pinned, or the
# context grows. "auto" lets the startup gate decide: dense, CUDA, a chunked
# prefill, no weighted drafter, no ENABLE_KV_PERSIST, something to free, and a
# usable spill directory. MoE is always off (measured no gain), and so is
# MAX_BATCH_SIZE > 1 (spill is N=1 only). True is the same as "auto"; False
# turns it off.
#
# Cost of getting it wrong, MEASURED through this server on Llama-3.3-70B EXL3
# under a 28 GiB memory cap, spill ON against OFF on the same build, ABBA order
# (docs/2026-12-23-KV-SPILL-ACCEPTANCE-RESULTS.md). Negative = ON is faster.
# At MAX_SEQ_LEN=32768, decode time per token: a ~1k-token request -29.7 % /
# -28.9 % (two runs), 16k -19.3 % / -18.9 %, 32k +1.9 % / -1.2 % -- no gain at
# 32k: a boot's disk read rate settles at one of two levels, which swings 32k
# by ~2.5 % either way (pooled +0.35 % cold, -0.03 % warm). Cold TTFT -12 % at
# 1k, -8 % at 16k, ~0 at 32k. Next-turn TTFT on a prefix HIT -22 to -24 % at
# 16k, -62 to -63 % at 32k (-25.8 % at 16k with PREFIX_COMPRESS=9). With
# MAX_SEQ_LEN unset, spill pins the same 20 layers as False at the same speed
# (~1k decode -0.05 %) and re-derives the window from 8,192 to 28,160 tokens:
# a 27,968-token request was served where False refuses anything over 8,192.
# Spill writes to the SSD: ~21 GiB/hour at the 32k setting (15.5 GiB/hour
# with PREFIX_COMPRESS=9).
KV_SPILL = "auto"

# Where the spill file goes. None is ~/.cache/vaayu/kv-spill (under
# $XDG_CACHE_HOME if set). Must be on an SSD, not tmpfs: the gate refuses a RAM
# filesystem or a rotational disk and leaves spill off, saying why (a disk it
# cannot classify is accepted with a WARNING). Removed while the server runs,
# it is re-created at the next spill file.
KV_SPILL_DIR = None

# Tokens per prefill chunk. 512 is measured best; smaller costs TTFT
# (+24.7% MoE, +213% dense at 128) and buys nothing.
PREFILL_CHUNK_SIZE = 512

# Requests served together as ONE batch. 1 is today's behaviour and the safe
# default. A CEILING, never a target: max width is model- and
# context-dependent and is NOT 3.
#
# What getting it wrong costs, measured 2026-09-08 at ~4.15k-token agentic
# prompts, 2 requests x 64 tokens, engine-level:
#   2  MiniMax-M2.7 454.80s -> 283.13s = +1.606x, TTFT 317.2 -> 223.3s, and
#      peak VRAM LOWER batched (12.355 vs 13.259 GB).
#   3  OOMs MiniMax at model.layers.22; on Qwen3-235B it is SLOWER than 2
#      (1.278 against 1.582 aggregate tok/s -- a bigger KV starves the expert
#      cache).
#   Qwen3-235B admits N=1 only today, so any value here buys it nothing.
#
# INERT unless ATTN_IMPLEMENTATION is "sdpa" below -- batched decode requires
# that kernel, and a non-sdpa load serializes with a warning at startup rather
# than failing a request.
MAX_BATCH_SIZE = 1

# Milliseconds a forming batch waits for company before running what it has.
# INERT at MAX_BATCH_SIZE = 1 (nothing to form) and on a non-sdpa load.
#
# Without it the server never batches two concurrent clients AT ALL, whatever
# MAX_BATCH_SIZE says: a request wakes the dispatcher the instant it is queued,
# so the first of two simultaneous clients runs alone while the second is still
# being tokenized in its own route -- measured on Llama-3.2-1B, 2 clients, warm
# server, batch=None on both requests in 3 runs of 3. It also un-sticks two
# STEADY clients, which otherwise alternate one-at-a-time forever and never
# meet in the queue.
#
# The cost of getting it wrong is bounded and one-sided: a lone request at an
# idle server is delayed by this much, once (0.02 % of MiniMax-M2.7's ~220 s
# time-to-first-token at a 4.15k-token prompt, ~4 % of a Llama-3.2-1B request).
# A batch that fills stops waiting immediately, so a genuinely concurrent load
# pays nothing. 0 restores the pre-2026-09-09 behaviour.
#
# It does NOT help a client whose turnaround is longer than the window -- an
# agent that runs a tool between turns comes back seconds later, and admitting
# a latecomer into a RUNNING batch is continuous batching, which Vaayu does not
# do.
BATCH_WAIT_MS = 50

# Pack pooled KV at N bits (9 is the tested floor and the quantizer's ceiling)
# so the same RAM budget holds ~1.6x the sessions (1.211 B/elem vs bf16's 2). Reuse collapses to ZERO, not proportionally, once the pool
# is over capacity -- so this matters when serving several agent sessions.
PREFIX_COMPRESS = None

# Concurrent agent sessions the prefix pool must hold before the MoE expert
# cache claims the rest. Lower = faster decode, fewer cached sessions.
#
# MEASURED COST OF GETTING IT WRONG (row 31, 2026-09-12, Qwen3-235B through this
# server, prefix cache on). `prefix_sessions=1` against this default:
#   one session, 2.7k context, two turns .... +5.7 % wall
#   four sessions, 2.7k context ............. +1.9 %
#   two sessions, 7.4k context .............. -8.9 %   <- the agentic case
# The last one is why 3 stays. Reuse does not degrade: one session past the pool's
# capacity it goes to ZERO (each re-store cascade-evicts the rest), and at 7.4k the
# turn-2 match fell 7422/7517 -> 44/7517, TTFT 25.0 s -> 51.3 s. The engine warns
# ("prefix pool over capacity") when that happens -- `prefix_hit` in requests.jsonl
# does NOT: it is True on a 1-token match. `prefix_match_tokens` beside `prompt_tokens`
# in requests.jsonl shows the match length (the same X). See documentation/TUNING.md
# section 3b.
PREFIX_SESSIONS = 3

# "auto" picks bf16 on every checkpoint (row 3, 2026-09-11: it was fp16 off EXL3,
# which switched the prefix cache off). "fp16" is the bare transformers cache and
# DISABLES the prefix cache, but it does not over-allocate: the ring buffer's
# doubling can cost up to ~2x derived context (Llama-3.2-1B on flash: 91106
# tokens under fp16, 65536 under auto). "fp8" is 1.5x LARGER, not smaller -- it keeps a
# dequantized mirror.
KV_CACHE_MODE = "auto"

# None PREFERS flash_attention_2 when flash_attn imports, then sdpa, then eager
# (vaayu_base.init_model). It does NOT mean sdpa -- this line said so until
# 2026-09-08 and it is load-bearing: MAX_BATCH_SIZE above is inert on flash.
# Every shipped max_seq_len figure was verified on sdpa; "flash_attention_2"
# derives a larger context at the same reserve, and costs -2.3 % MiniMax /
# -4.1 % Qwen end-to-end against sdpa.
#
# THE MiniMax HALF WAS RE-MEASURED 2026-11-17 AND HOLDS: sdpa 493.42 vs flash
# 504.26 ms/token, i.e. flash +2.2 % against the -2.3 % on record. Mirrored
# arms through the server, decode by difference, MAX_SEQ_LEN pinned equal, each
# arm's kernel proved from the load log; non-overlapping groups, per-name spread
# 0.16-0.50 %. Probe plans/probes/attn_ab.py, write-up
# docs/2026-11-17-attn-sdpa-vs-flash-RESULTS.md, numbers also in todo.md.
# The -4.1 % Qwen half CANNOT be re-measured -- that checkpoint is gone from
# disk (2026-11-17 audit) -- so read it as history, not as a live figure.
# Flash's 0 B/score-element (vram_plan.py:114, vs sdpa's 10.9) does hand back
# 4.08 GiB of reserve, which became 2.4x the expert VRAM cache and bought
# NOTHING on MiniMax (gb_tok moved 0.08 %). Its real advantage is the larger
# derived context, not speed.
ATTN_IMPLEMENTATION = None

# GB of PAGEABLE RAM for the dense layer cache. None derives it from TOTAL RAM
# so throughput is reproducible across restarts (keying off momentary free RAM
# swung Llama-3.3-70B decode 38% run to run). 0 disables it. No effect on MoE,
# whose experts live in the pinned expert RAM cache instead. On dense it also
# steers buffered vs O_DIRECT: the load charges this cache against free RAM
# before asking whether the page cache can hold 40 % of the checkpoint. Left
# uncharged, Llama-3.3-70B went buffered and decoded 21 % slower (S29,
# 2.48 vs 1.96 s/token); 0 brings that choice back.
RAM_CACHE_BUDGET_GB = None

# Persist prefix KV to disk so reuse survives a restart.
ENABLE_KV_PERSIST = False

# Where those entries are written. None is ~/.cache/vaayu/kv -- the system
# drive, which is the reason this is a knob: until 2026-09-10 the feature above
# could be turned ON but not AIMED.
#
# The cost of getting it wrong is a disk, not a token: the write budget is
# DERIVED as half the free space of whatever filesystem this lands on, so a
# small or shared partition silently caps how much reuse survives a restart,
# and a large one lets the cache grow to hundreds of GB. Point it at the drive
# you want to spend.
KV_PERSIST_DIR = None

# fsync each persisted entry before returning. False (the default) leaves the
# write in the page cache, so a clean shutdown keeps it and a power loss or
# kernel panic can leave a TORN entry that is read back at the next boot. True
# costs a disk flush on the prefix-store path. Inert while ENABLE_KV_PERSIST is
# False.
KV_PERSIST_SYNC = False

# Record which experts are routed and which are evicted, for a triage bundle.
# MoE-only BY CONSTRUCTION -- on a dense checkpoint the engine warns that no
# tracker will be built and does nothing; that is not dense being second-class,
# there are no experts to count.
#
# OFF by default because its cost is UNMEASURED: it puts track_evicted_keys on
# the expert-cache path, which decode hits on every layer visit. Measure your
# own decode both ways before leaving it on in front of users.
ENABLE_EXPERT_USAGE = False

# --------------------------------------------------------------------------
# NVMe submission caps -- the SQE-PLUG workaround for CVE-2026-64017
# --------------------------------------------------------------------------

# On 2026-11-08 this box HARD-HUNG mid-run: a kernel blk-mq race
# (CVE-2026-64017) oopsed inside `nvme_queue_rqs`, in one of Vaayu's io_uring
# reader threads, inside an RCU read-side critical section -- so the grace period
# never ended, the dead task held the io_uring context mutex forever, and the
# machine had to be power-cycled. The defect is the KERNEL's and is fixed
# upstream (`dc278e9bf2b9`, in linux-hwe-7.0 >= 7.0.0-28); booting a patched
# kernel is the REAL fix and these two knobs are a WORKAROUND. Turn them back off
# once the kernel moves.
#
# Vaayu is the trigger because both of the race's preconditions are ours, run
# hundreds of times per token:
#   A  a plug carrying a batch of cached requests. io_uring starts one only when
#      a single `io_uring_enter` submits MORE than 2 SQEs
#      (`io_submit_state_start`: `need_plug = max_ios > 2`). The crashing frame
#      had `to_submit = 32`.
#   B  a blocking `GFP_NOIO` allocation inside the submit. This drive's
#      `max_hw_sectors_kb` is 128 -- a HARDWARE limit that cannot be raised -- so
#      every chunk above that must split a bio. Unavoidable.
# Removing A closes the window: with <= 2 SQEs per enter io_uring starts no
# plug, the direct-IO path's own plug carries nr_ios == 1, so the batch
# allocation that fills `cached_rqs` is skipped and the race's peek finds
# nothing.
#
# MEASURED CAVEAT (2026-11-17, bpftrace): this does NOT stop us entering
# `nvme_queue_rqs`. That is reached via the plug's DISPATCH list (`rq_list`),
# which fills under ANY plug -- a ~1 MiB chunk splits into 8 x 128 KiB bios, so
# one read fills the direct-IO path's own plug -- and its hit count is FLAT at
# every `to_submit` (~238k in 5 s at both 32 and 1). Being in that function is
# not the hazard; being handed a request with `mq_hctx == NULL` is. Do not use
# "zero nvme_queue_rqs" as a check that these caps are working.
#
#   NVME_MAX_SQES_PER_ENTER   SQEs per `io_uring_enter`. 2 removes the plug.
#                             0 = unlimited = pre-workaround behaviour.
#   NVME_MAX_CHUNKS_PER_WAVE  chunks one read is cut into, i.e. how many SQEs the
#                             wave needs at all. Bounding it is what makes the
#                             first cap cheap: with it, one expert read is 2-6
#                             enters instead of 16. 0 = fill the ring (32).
#                             Floored at the read's segment count -- a chunk may
#                             never cross a segment.
# The wave itself is unchanged either way: every chunk of an expert is still in
# flight together, and the device still sees the same N reads.
#
# WHY THE FIRST ONE SHIPS ON (2026-11-17). Both halves were measured:
#
#   it works -- bpftrace, root, on the real O_DIRECT read path. `nr_ios > 1` and
#   the batch request allocation that fills `cached_rqs` are both PRESENT at
#   to_submit 32 and 3, and both ABSENT at 2 and 1, tracking each other 1:1
#   (3679:3679 and 36930:36930). So at <= 2 nothing allocates a batch, the list
#   the race corrupts is never populated, and its peek finds nothing. The `> 2`
#   threshold is empirical, not read off kernel source: 3 plugs, 2 does not.
#
#   it costs nothing -- measured through this server at N=1, mirrored arms,
#   decode by difference. MiniMax-M2.7 EXL3 518.86 -> 519.60 ms/token
#   (+0.14 %); Llama-3.3-70B dense -0.16 %, consistent across two disk-work
#   regimes. Output BIT-IDENTICAL in all 20 arms. Full numbers: todo.md's
#   SQE-PLUG row.
#
# The second one stays OFF: `2` on the first already removes the hazard
# completely, so the chunk cap's only remaining effect is fewer syscalls (one
# expert read = 2 enters instead of 16), which measured as nothing. It is kept
# reachable for a box where syscall overhead does bite.
#
# REVISIT THE FIRST ONE once this box boots a patched kernel (>= 7.0.0-28) --
# as a CHOICE, not a correctness requirement. Past that kernel the cap protects
# against nothing, and it is 17 `io_uring_enter` syscalls per expert read
# instead of 1. But it did not measure as a cost: `per_enter=2` alone was
# -0.82 % on fused-EXL3 (monotone across decode/cold/prefill), +0.14 % MiniMax
# and -0.16 % dense, the latter two inside noise. The syscall count argues for
# reverting and the stopwatch does not, so nothing is broken if it stays.
#
# If it stays, its JUSTIFICATION changes: it is then an ordinary perf setting,
# not a CVE-2026-64017 mitigation. Rewrite this comment and
# `test_the_shipped_defaults_are_the_measured_ones`'s failure message if that
# happens -- otherwise they claim the box mitigates a bug its kernel no longer
# has.
NVME_MAX_SQES_PER_ENTER = 2
NVME_MAX_CHUNKS_PER_WAVE = 0

# --------------------------------------------------------------------------
# Keep-awake (row 27)
# --------------------------------------------------------------------------

# Hold the CPU package out of deep idle while a generation runs.
#
# This box idles in C2_ACPI, whose declared exit latency is 127 us, and decode
# leaves the CPU ~7.5 % busy. Qwen's fused-EXL3 forward issues async copies and
# then SLEEPS on ~800 read completions per token, so it pays that wake latency
# on nearly every one of them. A SCHED_IDLE busy loop on an E-core keeps the
# package shallow; SCHED_IDLE means it runs only when the CPU would otherwise
# be idle, so it takes no time from the engine.
#
# MEASURED COST OF GETTING IT WRONG (row 26 arms, in-process, Qwen3-235B,
# 63 decode forwards, greedy ids identical in every arm):
#     off                     1.147-1.190 s/token   (baseline)
#     one E-core spinner      0.970          -15.5 %
#     all 8 E-core spinners   0.901          -21.5 %  (= +27 % tok/s)
# MiniMax-M2.7 gains less (-2.6 %): its synchronous copies block inside
# cudaMemcpy, which spin-waits and keeps a core awake already.
#
# COST OF LEAVING IT ON: one E-core per spinner runs a busy loop (~1 MB RSS
# each) for the duration of each generation -- package power, not throughput.
# "auto" = every detected E-core, an int = that many, False = off.
#
# A non-hybrid CPU gets NO spinner and prints a warning instead: row 27 was
# measured on a hybrid CPU, and on a uniform one every core a spinner could
# take is an SMT sibling of a core the engine wants -- row 26's `Uspin` arm
# SLOWED MiniMax 27 % that way.
KEEP_AWAKE = "auto"

# Pin every engine thread to the P-cores for the duration of a generation.
# Composes with the spinners (row 26: -7.6 % on its own, -21.5 % together).
# Threads created inside a generation inherit the mask, which is what carries
# it to the Rust io_uring readers. Threads the kernel refuses to move are
# reported by name, never counted silently -- 0 of 66 were refused here.
# Skipped automatically on a CPU with no P/E split.
PIN_ENGINE_THREADS = True

# Decode-time expert budget: route fewer experts per token than the checkpoint's
# own `num_experts_per_tok`. Prefill is never truncated -- it routes ~every
# expert anyway (224.23 per layer per chunk, measured).
#
#   None    off (the checkpoint's own value). Lossless.
#   <int>   a fixed clamp, applied as given.
#   "auto"  measure THIS checkpoint once at first load and apply the fastest
#           setting whose perplexity cost stays within DECODE_TOP_K_BUDGET:
#           a fixed k if one fits, otherwise a per-token routing-mass cutoff.
#           Cached per checkpoint; later loads apply it instantly. The first
#           load of each checkpoint is slower (~6.5 min Qwen3-Next-80B,
#           ~21 min Qwen3-235B, ~26 min MiniMax-M2.7) and no endpoint answers
#           while it measures.
#
# This is the one knob here that is LOSSY: every other default preserves the
# model's output exactly. Greedy ids diverge by construction.
#
# MEASURED COST OF GETTING IT WRONG: the safe value is per MODEL, not derivable
# from geometry -- a 10 % slot cut cost Qwen3-Next 1.47 % perplexity, a 12.5 %
# cut cost MiniMax 6.34 %. Guessing an int can badly degrade one model and help
# another; "auto" measures instead. See vaayu/server/README.md.
DECODE_TOP_K = None

# The perplexity cost DECODE_TOP_K="auto" may spend, as a fraction.
# Measured picks at 0.035: Qwen3-Next-80B int4 -> fixed k=8, +23.1 % tok/s for
# +3.43 %; MiniMax-M2.7 -> cutoff p=0.90, +8.4 % for +2.25 % (no fixed k fits).
# At 0.02: Qwen3-Next -> k=9, +17.0 % for +1.47 %. Changing it re-measures on
# the next load. Ignored, with a note, for an explicit int.
DECODE_TOP_K_BUDGET = 0.035

# --------------------------------------------------------------------------
# Engine parameters deliberately NOT exposed here (CLAUDE.md section 8 asks
# that "no knob" be a STATED decision, not a silence). The suite enforces this
# list: a new engine parameter fails tests/test_engine_param_reachability.py
# until it is either given a knob above or added to the decline list there.
#
#   dtype, prefetching             loader plumbing; no measured operator reason
#   layer_names_dict,              dev overrides for a checkpoint the loader
#   tokenizer_class                misreads -- detection is the supported path
#   layer_shards_saving_path       library-facing: where a one-off split goes
#   profiling_mode                 dev instrumentation
#   compression                    library-facing and lossy; works only on an
#                                  unquantized dense checkpoint -- `__init__`
#                                  refuses it with a warning on a quantized,
#                                  MoE or originals-deleted one -- every
#                                  production model here; only the small
#                                  unquantized smoke checkpoints (Llama-3.2-1B)
#                                  keep it (todo.md S10b)
#   use_torch_compile              crashes on CUDA (cudagraphs, row 48), so
#                                  `__init__` refuses it with a warning; the
#                                  no-cudagraph mode measured 24-35 % slower
#                                  on Qwen3-Next
#   hf_token                       HF auth belongs in the environment
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Speculative decoding (opt-in)
# --------------------------------------------------------------------------

# Small drafter model. Measured 5.57x on streamed dense. Vocab sizes must match
# the target exactly or the pairing is refused before any weights are read.
# A WEIGHTED drafter is still refused at load on a MoE model whose verify pass
# cannot fit the expert cache -- it has real VRAM and load time to lose, so that
# static pre-check stays. Prompt lookup below has neither and is not refused.
DRAFTER_MODEL_PATH = None

# n-gram speculative decoding, zero VRAM. Measured 1.94x on streamed dense.
# "auto" resolves at load, where is_moe is known: ON for dense, OFF for MoE.
#
# MoE is excluded by DEFAULT and MEASURE BEFORE OPTING IN -- whether it pays
# depends on what the model is emitting, not on which model it is:
#   Qwen3-235B    gate REFUSES to draft at all (off_union: observed verify
#                 union 19.31 GB against a ~17 GB budget, 0 drafting rounds).
#                 Turning it on buys nothing.
#   MiniMax-M2.7  measured BOTH ways on 2026-09-07, one 128-token code prompt:
#                 * server defaults (ENABLE_THINKING = False): acceptance 0.14
#                   against a 0.6259 break-even -> gate latches off_acceptance
#                   after ~1 call, which costs ~10% on THAT call and nothing
#                   after (self.speculator is dropped, later calls take the
#                   ordinary path).
#                 * thinking ON: acceptance 0.6875, gate said run -- and it
#                   still LOST 12.9% total / 16.0% decode wall-clock. That
#                   second case is the defect row 13 fixed (2026-09-10).
#                 An earlier arm on a different prompt measured 1.307x, so this
#                 is workload-dependent, not a property of the model.
# The gate runs its own A/B (row 13, 2026-09-11): its trial alternates 4
# drafting and 4 suppressed rounds for >= 4 pairs and >= 48 drafted tokens,
# and admits only if acceptance clears the expert-byte break-even AND the
# drafting rounds were cheaper per token than their suppressed partners, on
# average over the pairs. It reports `bar_used` ("pooled"; "wall" / "bytes"
# only when too few pairs were timed and the older single-window rule
# decided), `pooled_ratio`, `pairs_used`, `alpha`, `wall_breakeven` and
# `base_from` in /v1/models and env.json. Measured on MiniMax-M2.7: the arm
# the single-window gate admitted and lost -19.7% on is now refused, 3/3
# replicates (forcing it on: -18.6%); the winning arm is still admitted,
# +15.4%. READ THIS BEFORE TRUSTING A `run`: the whole trial still sits in
# the first ~40-60 rounds, the cheapest part of a call, and the refusal
# above rests on the wider window (its first four pairs alone averaged
# 0.99). `run` is a claim about the start of the call, not a promise about
# your whole generation -- TIME YOUR OWN WORKLOAD BOTH WAYS.
# The default stays "auto" because CLAUDE.md section 5 forbids defaulting into
# a one-model-wins asymmetry. Set True to opt one in; an explicit value wins.
USE_PROMPT_LOOKUP = "auto"

# Candidates per speculative round. 5-8 with a drafter, 10-15 with lookup.
# The MoE numbers above were measured at 3 (= a 4-position verify pass), which
# is also the width the VRAM expert-cache prefix is sized for once the gate
# latches run (P9, +4.16% on MiniMax-M2.7 on top of the 1.307x).
DRAFT_TOKENS = 5

# --------------------------------------------------------------------------
# Machine-local overrides. Keep this last: config_local.py is gitignored and
# anything it defines shadows the values above.
# --------------------------------------------------------------------------
try:
    from .config_local import *  # noqa: F401,F403
except ImportError:
    pass
