"""FastAPI surface. Routes, error mapping and SSE framing only -- no policy.

Everything decidable without a GPU lives in stopping.py / tools.py / schemas.py.
"""
import asyncio
import contextlib
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from .chat import NoChatTemplate, TemplateLacksToolSupport
from . import envinfo, reqlog
from .engine import (CancelToken, EngineHandle, QueueFull,
                     notice_if_fields_ignored)
from .logs import capture_stdio, collected_warnings, new_run_dir, sink_recoveries
from .scheduler import BatchScheduler, Job
from .schemas import (ChatCompletionChunk, ChatCompletionRequest,
                      ChatCompletionResponse, Choice, ChunkChoice, Delta,
                      PromptTokensDetails, ResponseMessage, Usage,
                      classify_tool_choice, make_completion_id)
from .stopping import ContextTooLong
from .wire import WireMeter, cancel_fields, client_field, client_shape, FORWARDING_HEADERS
from ..utils import freeze_after_load


@dataclass
class ServerConfig:
    model_path: str
    device: str = "cuda:0"
    queue_depth: int = 8
    max_batch_size: int = 1
    host: str = "127.0.0.1"
    port: int = 9999
    kv_cache_mode: str = "auto"
    drafter_model_path: str | None = None
    served_model_name: str | None = None
    # ON by default here although vaayu_base defaults it OFF. Cross-turn prefix
    # reuse is this engine's largest measured lever (136-377x TTFT) and an agent
    # resending its history every turn is exactly the workload it was built for.
    enable_prefix_cache: bool = True
    # -1 (auto-fill) here although vaayu_base defaults it to 0. At 0 the engine
    # pins the shared layers and NO transformer layers, so every transformer
    # layer streams from NVMe on every token while the whole pinning budget sits
    # unused -- measured 11.46 GiB idle on Llama-3.2-1B before this default was
    # set. A server holds one model for its whole life; not filling that budget
    # is pure waste.
    max_pinned_layers: int = -1
    prefill_chunk_size: int = 512
    # Milliseconds a forming batch waits for company. Without it the dispatcher
    # forms the instant the first job is queued, so two simultaneous clients
    # never batch -- the second is still being tokenized. Inert at
    # max_batch_size 1. See config.py's BATCH_WAIT_MS for the measured cost.
    batch_wait_ms: int = 50
    # "auto" (the shipped default): ON for dense, OFF for MoE, resolved at load
    # by `resolve_use_prompt_lookup` where `is_moe` is known. True/False opt a
    # specific model in or out and always win.
    use_prompt_lookup: bool | str = "auto"
    draft_tokens: int = 5
    prefix_compress: int | None = None
    enable_kv_persist: bool = False
    # Where persisted KV lands. None is ~/.cache/vaayu/kv. The write budget is
    # DERIVED as half the free space of whatever filesystem this names, so the
    # choice of directory sets the cache's size as well as its location.
    kv_persist_dir: str | None = None
    # fsync each persisted entry. False leaves it in the page cache, so a power
    # loss can leave a torn entry to be read back at the next boot.
    kv_persist_sync: bool = False
    # Match an unnamed request against the longest shared prompt prefix rather
    # than an exact key. False gives such a request NO reuse at all, which on
    # this workload is the larger loss; it changes nothing for a named session.
    auto_prefix_match: bool = True
    # None DERIVES the largest context whose predicted peak fits the reserve
    # floor -- the shipped path. A SHORTER value hands VRAM back to the expert
    # cache; above S_max the load refuses outright rather than degrading.
    max_seq_len: int | None = None
    # Dense KV spill (see config.py's KV_SPILL). "auto" here although vaayu_base
    # defaults it False; forced off when max_batch_size > 1.
    kv_spill: bool | str = "auto"
    # None is ~/.cache/vaayu/kv-spill. Must be on an SSD, not tmpfs.
    kv_spill_dir: str | None = None
    # SCHED_IDLE spinners that hold the CPU package out of deep idle while a
    # generation runs: "auto" (every detected E-core), an int, or False. Off
    # costs ~21 % of Qwen3-235B's decode (row 27); on costs one E-core's power
    # per spinner. Declines with a warning on a non-hybrid CPU.
    keep_awake: str | int | bool = "auto"
    # Pin the engine's threads to the P-cores for the generation. Composes with
    # keep_awake (-7.6 % on its own, -21.5 % together).
    pin_engine_threads: bool = True
    # Route this many experts per token at DECODE instead of the checkpoint's
    # own num_experts_per_tok. None = the checkpoint's value. The only lossy
    # knob here: it changes the model's output by design.
    decode_top_k: int | str | None = None
    # Perplexity cost DECODE_TOP_K="auto" may spend (0.035 = 3.5 %).
    decode_top_k_budget: float = 0.035
    # Expert routing/eviction telemetry for a triage bundle. MoE-only by
    # construction. Off because its decode cost is unmeasured.
    enable_expert_usage: bool = False
    attn_implementation: str | None = None
    # Bytes for the dense RAM layer cache. None derives it from TOTAL RAM (see
    # ram_cache.RAM_CACHE_RESERVE) so a server's throughput is reproducible
    # across restarts instead of depending on what was running at boot.
    ram_cache_budget: int | None = None
    # Concurrent agent sessions the prefix pool must hold before the MoE expert
    # cache may claim the remaining RAM. The expert arena is pinned first, so
    # without this reservation a large expert cache silently starves cross-turn
    # reuse -- which collapses to zero, not proportionally, once over capacity.
    prefix_sessions: int = 3
    # Delete the ORIGINAL downloaded shards once Vaayu's split copy is verified
    # complete, reclaiming 39-66 GB per checkpoint. IRREVERSIBLE: recovery is a
    # re-download, and the removal follows symlinks, so a shard linked into the
    # shared HF cache takes the cached blob with it. OFF by default (S55-B):
    # "complete" is not "loadable", so a split that passes the check yet will not
    # load still triggered the delete and destroyed a fresh download on first
    # boot. Set True once the checkpoint loads and serves, to reclaim the dup.
    # Where logs land. `server.log` gets EVERYTHING the process emits (fd-level,
    # so the vaayu_rust io_uring lines are in it too); sessions/<id>.log gets one
    # line per lifecycle event for that session.
    log_dir: str = "logs"
    capture_stdio: bool = True
    log_rotate_mb: int = 50
    delete_original: bool = False
    # Refuse a request that names no session. Without one the prefix pool keys
    # on a hash of the prompt's first 64 tokens, so two agents sharing a system
    # prompt collide on a single entry and evict each other -- and concurrent
    # calls on one id mutate the same cache object. OpenAI's `user` counts.
    require_session_id: bool = True
    # Refuse to load while another process holds GPU memory on `device`. Budgets
    # are derived ONCE at load, so a forgotten container is a permanent
    # per-token tax, not a transient one -- and it is invisible in the output.
    # Warn-and-degrade was rejected for exactly that reason (CLAUDE.md §5).
    require_exclusive_gpu: bool = True
    # How much a foreign process must hold to be worth refusing over. A bare
    # CUDA context is 128 MiB on this box, so at 0 anything that merely imports
    # torch blocks the boot while costing nothing. Under this it is reported,
    # not blocked.
    exclusive_gpu_min_mib: int = 256
    # How long to wait for a blocking holder to drain before refusing. The
    # holder is usually a prior Vaayu still releasing; with Restart=always, an
    # instant refusal becomes an endless respawn loop (measured: 2547 failed
    # starts, ~6.5 h down). 0 restores the old refuse-immediately contract.
    exclusive_gpu_wait_s: int = 120
    # Suppress the model's reasoning block. Off by default: a reasoning trace is
    # tokens the caller did not ask for, at the same tok/s as the answer.
    enable_thinking: bool = False
    # What `stream` means when the request omits it. True here, NOT OpenAI's
    # false: nothing is sent until the last token otherwise.
    default_stream: bool = True
    # Seconds of silence on a stream before an empty-content DATA CHUNK
    # (`delta={"content": ""}`, not a `: keepalive` comment) is sent.
    # Covers the prefill/queue window, where _sse waits on an empty job.out and
    # emits nothing -- 26 s on a cold MiniMax load, minutes on a large agentic
    # prompt. That silence trips an idle-timeout proxy/tunnel (e.g. ngrok) and
    # drops the connection before the first token. 0 disables it. See config.py.
    sse_keepalive_s: float = 10.0
    # SQE-PLUG: caps on io_uring submission granularity that keep the kernel from
    # starting a block plug, working around CVE-2026-64017 (see config.py). 0 =
    # unlimited = pre-workaround behaviour. Applied to the persister BEFORE the
    # load, because the rings are built once during it.
    #
    # 2 here, as in config.py, because the hazard is real on this kernel and the
    # measured cost is nothing (+0.14 % MiniMax, -0.16 % dense, ids identical).
    # A caller that builds a ServerConfig directly would otherwise be silently
    # unmitigated. The chunk cap stays 0: the first one removes the hazard alone.
    nvme_max_sqes_per_enter: int = 2
    nvme_max_chunks_per_wave: int = 0
    # Leave a traceback in `<run dir>/stalls.log` when a request stops producing
    # tokens for longer than its own measured pace explains. ON here as in
    # config.py: the value of this row is that the NEXT hang leaves a frame. The
    # library default (EngineHandle) is OFF -- a library caller did not ask for a
    # process-global faulthandler timer. See config.py for the measured costs.
    stall_dump: bool = True
    # Multiple of the measured pace a request may miss before it counts as
    # stalled. 2.0, not 3.0: at 3 a 30k-position prefill tolerates 532-1698 s,
    # above the 369-602 s symptom window on 86.4 % of the measured trajectory.
    stall_dump_margin: float = 2.0
    # Floor under the PREFILL gap -- and so the whole gap on the first request of
    # a run, when nothing is measured yet. MUST be > 0: a non-positive gap is
    # refused once per process, rate-limited, so a 0 ships an instrument that is
    # silently off.
    stall_dump_prefill_floor_s: float = 600.0
    # Floor under the DECODE gap, between tokens. SEPARATE from the prefill floor
    # on purpose: pinned to its 600 s, `margin x s/token` could never win and
    # nothing dumped until ten minutes of token silence -- after the client had
    # already given up. 60 s is ~113x the measured MEAN token (0.5297 s cold on
    # this box) and 5x under Rudra's 300 s default inter-chunk timeout (that
    # default lives in the separate RudraAnvil repo,
    # `src/rudra/config/schema.py:345`). The quantity it governs -- the worst
    # SINGLE-TOKEN gap -- is UNMEASURED, and the 17.66 s this comment used to
    # bracket it with is a WIRE silence, not a token gap; see config.py, which
    # carries the honest bracket. This floor IS the decode gap -- the margin
    # cannot exceed it.
    stall_dump_decode_floor_s: float = 60.0


# Seconds between disconnect polls on a non-streaming request. Server policy,
# not a model number: a token costs ~0.65 s on the slowest target here, so this
# adds nothing measurable and still frees the slot within a token or two.
DISCONNECT_POLL_S = 1.0


def _after_response(engine):
    """The engine's after-response work as a background task, or None.

    Starlette runs a response's background task once the body has been sent.
    An injected engine (tests, embedded use) may not have the hook.
    """
    hook = getattr(engine, "after_response", None)
    return BackgroundTask(hook) if hook is not None else None


async def _watch_disconnect(request, cancel, poll_s: float = DISCONNECT_POLL_S):
    """Cancel `cancel` when the client goes away. Returns when it does, or when
    the token is cancelled by whoever owns it (generation finished)."""
    while not cancel.cancelled:
        if await request.is_disconnected():
            cancel.cancel("client_disconnected")
            return
        await asyncio.sleep(poll_s)


def resolve_stream(req, config) -> bool:
    """Explicit `stream` wins; otherwise the server's default.

    With no ServerConfig (an injected engine -- embedded or test use) the OpenAI
    spec default applies: surprising such a caller with SSE is worse than being
    slow.
    """
    if req.stream is not None:
        return req.stream
    return bool(config.default_stream) if config is not None else False


EXCLUSIVE_GPU_POLL_S = 2.0


def _wait_for_exclusive_gpu(gpu_audit, device, min_mib, wait_s) -> str | None:
    """Poll until nothing blocking holds the GPU. None once clear, else the
    last report.

    The holder is usually a prior Vaayu that has not finished releasing -- a
    transient condition that used to get the permanent verdict below. Under
    `Restart=always` that cost 2547 failed starts and ~6.5 h of endpoint-down,
    where one process waiting would have cost one pause.

    `wait_s` bounds the SLEEPING (rounded down to whole polls); a slow `audit()`
    can push real wall time past it, which is why the default sits well under
    systemd's TimeoutStartSec.
    """
    interval = min(EXCLUSIVE_GPU_POLL_S, wait_s)
    # flush=True, not decoration: under the service `capture_stdio` makes fd 1 a
    # pipe, so print is BLOCK-buffered and this line would surface only once
    # something else filled 8 KB -- i.e. after the pause it exists to explain.
    print(f"[Vaayu-Server] the GPU is not exclusive yet -- waiting up to "
          f"{wait_s:g}s for it to free", flush=True)
    report = None
    for _ in range(max(1, int(wait_s / interval))):
        time.sleep(interval)
        users = gpu_audit.audit(device=device)
        if not gpu_audit.blocking_users(users, min_mib):
            print("[Vaayu-Server] the GPU is exclusive now -- loading", flush=True)
            return None
        report = gpu_audit.compose_report(users, min_mib=min_mib)
    return report


def _check_gpu_is_exclusive(config) -> None:
    """Wait out, then refuse, a GPU another process holds on our device.

    Raises SystemExit, which uvicorn reports as a failed startup. Warn-and-load
    was rejected: the penalty is a permanently smaller pinning budget, invisible
    in the output, and measured at up to 13x on the token rate. But the refusal
    is preceded by a bounded wait (`exclusive_gpu_wait_s`), because a holder
    that is draining is not a reason to fail the boot.

    Two things it does NOT refuse over, because neither costs this load
    anything: a holder on a different GPU, and one under
    `exclusive_gpu_min_mib` -- a bare CUDA context is 128 MiB. Both are still
    printed; only the refusal is narrowed (B11).
    """
    from .. import gpu_audit
    device = getattr(config, "device", None)
    min_mib = getattr(config, "exclusive_gpu_min_mib", 0)
    users = gpu_audit.audit(device=device)
    report = gpu_audit.compose_report(users, min_mib=min_mib)
    if not report:
        return
    if not gpu_audit.blocking_users(users, min_mib):
        print(f"[Vaayu-Server] {report}")
        return
    if config is not None and not config.require_exclusive_gpu:
        print(f"[Vaayu-Server] WARNING: {report}")
        return
    wait_s = getattr(config, "exclusive_gpu_wait_s", 0)
    if wait_s > 0:
        report = _wait_for_exclusive_gpu(gpu_audit, device, min_mib, wait_s)
        if report is None:
            return
    # Printed, not folded into the exception: uvicorn wraps a startup exception
    # in a traceback, and this report is the part worth reading.
    print(f"[Vaayu-Server] refusing to load -- the GPU is not exclusive:\n{report}",
          flush=True)
    raise SystemExit(f"[Vaayu-Server] refusing to load: {report}")


def _warn_stall_dump_batching(config) -> None:
    """Say so when the stall watch is on under a batching width it cannot follow.

    `StallWatch` tracks ONE request (stallwatch.py documents it), so with
    MAX_BATCH_SIZE > 1 its dumps and gaps are attributed to a single member of
    a real batch. A warning, not a refusal: batching is a legitimate setting and
    the watch is a diagnostic, not a correctness guard.
    """
    if config is None or not getattr(config, "stall_dump", False):
        return
    width = getattr(config, "max_batch_size", 1)
    if width > 1:
        print(f"[Vaayu-Server] WARNING: STALL_DUMP is on but MAX_BATCH_SIZE is "
              f"{width}. The stall watch tracks a single request, so under a "
              f"real batch its dumps and gaps are attributed to ONE member of "
              f"that batch. Set STALL_DUMP = False to silence this, or "
              f"MAX_BATCH_SIZE = 1 for a trustworthy watch. Ignore this if "
              f"batching is inert on your attention implementation "
              f"(MAX_BATCH_SIZE only takes effect under sdpa; the scheduler "
              f"prints its own WARNING when it does not).", flush=True)


def _warn_stall_dump_floors(config) -> None:
    """Say so when the stall watch is on under a floor it cannot arm with.

    `faulthandler` rejects a non-positive timeout, so `StallWatch.arm` refuses
    once per request (`stallwatch.py`, rate-limited to one line per 5 s) and
    the boot ships a detector that is silently off. The SHIPPED defaults are
    pinned positive by a test; an operator's own 0 was caught by nothing.

    A warning, not a refusal, for the same reason as the batching one above:
    the watch is a diagnostic, and an operator may have meant to disable it.
    """
    if config is None or not getattr(config, "stall_dump", False):
        return
    bad = [(name, value) for name, value in
           (("STALL_DUMP_PREFILL_FLOOR_S",
             getattr(config, "stall_dump_prefill_floor_s", 1.0)),
            ("STALL_DUMP_DECODE_FLOOR_S",
             getattr(config, "stall_dump_decode_floor_s", 1.0)))
           if value <= 0]
    if not bad:
        return
    named = ", ".join(f"{name} = {value}" for name, value in bad)
    print(f"[Vaayu-Server] WARNING: STALL_DUMP is on but {named} -- not > 0. "
          f"faulthandler rejects a non-positive timeout, so the stall watch "
          f"refuses to arm and this boot has NO stall detector: a hung request "
          f"will leave no traceback in stalls.log. Raise the floor above 0 in "
          f"vaayu/server/config.py, or set STALL_DUMP = False if you meant to "
          f"turn the watch off.", flush=True)


def _install_signal_cancel(engine):
    """Stop generating the moment SIGINT/SIGTERM arrives. Returns a restore fn.

    This cannot live in the lifespan shutdown. uvicorn's Server.shutdown()
    awaits _wait_tasks_to_complete() BEFORE sending the lifespan shutdown, and
    timeout_graceful_shutdown defaults to None -- so with a generation in flight
    it waits for the whole cap (measured: still alive 20 s after SIGTERM, with
    200 s of tokens left) and the teardown never gets to run. The signal handler
    is the only hook that fires early enough.

    uvicorn installs its own handlers with signal.signal, so chain to them
    rather than replacing them: ours stops the work, uvicorn's still drives the
    graceful shutdown.
    """
    import signal

    previous = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            prev = signal.getsignal(sig)

            def handler(signum, frame, _prev=prev):
                engine.cancel_all()
                if callable(_prev):
                    _prev(signum, frame)

            signal.signal(sig, handler)
            previous[sig] = prev
        except ValueError:
            # Not the main thread (TestClient, embedded use). Nothing to install
            # and nothing to restore.
            pass

    def restore():
        for sig, prev in previous.items():
            try:
                signal.signal(sig, prev)
            except ValueError:
                pass

    return restore


def _teardown(app) -> None:
    """Release everything the server holds. Runs on lifespan shutdown.

    Order matters: stop generating first, or the disk writer flushes underneath
    a live run and the model reference cannot be dropped. CUDA memory would be
    reclaimed by the OS on exit anyway -- what this buys is that the process
    CAN exit (nothing is still generating) and that the last KV appends are on
    disk rather than in a queue.
    """
    engine = getattr(app.state, "engine", None)
    if engine is None:
        return
    engine.cancel_all()

    writer = getattr(getattr(engine, "model", None), "_kv_writer", None)
    if writer is not None:
        try:
            writer.close()
        except Exception as ex:                       # noqa: BLE001
            print(f"[Vaayu-Server] KV writer close failed: "
                  f"{type(ex).__name__}: {ex}")

    # KV spill: finish queued spill writes, stop its threads, unpin its host ring.
    spill_io = getattr(getattr(engine, "model", None), "_kv_spill_io", None)
    if spill_io is not None:
        try:
            spill_io.close()
        except Exception as ex:                       # noqa: BLE001
            print(f"[Vaayu-Server] KV spill I/O close failed: "
                  f"{type(ex).__name__}: {ex}")

    app.state.engine = None
    try:
        import gc

        import torch
        gc.collect()
        if torch.cuda.is_available():
            before = torch.cuda.memory_reserved() / 1024 ** 3
            torch.cuda.empty_cache()
            after = torch.cuda.memory_reserved() / 1024 ** 3
            print(f"[Vaayu-Server] released VRAM: {before:.2f} -> {after:.2f} GiB reserved")
    except Exception:
        pass          # shutdown must never be the thing that fails


def _error(status: int, message: str, kind: str, headers=None):
    return JSONResponse(status_code=status, headers=headers,
                        content={"error": {"message": message, "type": kind}})


# The cancel reasons that can reach a RUNNING prefill: `shutdown` (cancel_all,
# from the signal handler), `client_disconnected` (`_watch_disconnect`) and
# `stream_closed` (`_sse`'s own teardown). Only `shutdown` still has somebody
# listening, so only its status is ever acted on -- but none of the three may
# be a 500: a prefill the server stopped is not a fault of the request's.
_CANCEL_CLIENT_GONE = ("client_disconnected", "stream_closed")


def _prefill_cancel_status(meter):
    """`(status, kind, message)` for a prefill the server stopped mid-forward.

    Read off the meter's `cancel_reason`, not the exception: the exception says
    WHERE the prefill stopped (which layer, how many positions -- the
    dispatcher's own WARNING logs that), the meter says WHY, and why is what
    decides the status. A reason of None has never been observed with a prefill
    in flight; it is grouped with `shutdown` because "the server stopped it" is
    the honest reading of a cancel nobody labelled.

    One mapping, called from both routes, so the status a client acts on cannot
    differ from the reason the SSE frame reports.

    THE STATUS IS IN THE MESSAGE TEXT ON PURPOSE, and it is load-bearing: an
    SSE error frame carries no HTTP status (the headers are long gone), and a
    client that sees only the frame has nothing else to classify by. Measured
    2026-12-07: `openai` 2.53.0 raises the frame as a bare `openai.APIError`
    with no `status_code` and `code=None` (it coerces the body's `code` to a
    string, which a status reader skips), so Rudra's own classifier
    (`rudra/llm/retry.py`: attributes first, then a scan of the exception's
    args for a known transient status) called a mid-stream shutdown
    NON-transient and would not have retried it -- where the truncated stream
    it replaced raised `httpx.RemoteProtocolError`, which that classifier
    retries by class name. With the status in the prose it reads 503 and
    retries. So do not "tidy" the digits out of these strings.
    """
    reason = getattr(meter, "cancel_reason", None) if meter is not None else None
    if reason in _CANCEL_CLIENT_GONE:
        # The code the dropped-job tail below already returns for a client
        # that left, and its wording plus the digits the docstring explains
        # (499 is nginx's convention; nobody reads this one).
        return (499, "client_closed_request",
                "client closed the connection (499); generation was stopped")
    return (503, "server_shutting_down",
            "the server is shutting down (503); this request was cancelled "
            "during prefill, before any output")


def _refusal_row(engine, req, exc_type, message, *, stream: bool,
                 finish: str = "refused", meter=None) -> None:
    """A row for a request that ended BEFORE generation.

    The engine writes rows from its own `finally`, but these never reach it:
    the session-id check and (for the streaming path) `prepare()` both run in
    the route, the latter deliberately so an oversized prompt is a 400 rather
    than an SSE internal_error (B8). Without this, a support bundle is silent
    about exactly the requests it most needs to explain.

    The whole body is wrapped in its own try/except, the same pattern as
    `EngineHandle._write_request_row`: `reqlog.write_row`'s own swallow covers
    only its file I/O, not `datetime.now().isoformat()`, the `getattr` calls,
    or the dict literal built here. This is called from a sibling `except`
    clause on the route's main try, not from a `finally` -- so an exception
    raised HERE would propagate unhandled and turn a clean 400/503 into an
    unhandled 500, which is exactly the failure this task exists to prevent.
    A lost log line is cheaper than a refusal that stops being a refusal.

    NOTE: `stream` is a plain bool the caller already computed -- for the
    session-id refusal that means evaluating `resolve_stream(req, cfg)`
    *before* this call, in `chat_completions`'s own frame. This try/except
    does not reach back to protect that call-site expression; only what runs
    inside this function's body.

    `finish` is a parameter because not every pre-generation ending is a
    refusal: a client that disconnects before generation starts is
    `cancelled`, which documentation/server.md defines as "the client
    disconnected before the stream finished". Pass `exc_type=None` with it --
    that doc says only `error`/`refused` rows carry an `error` object, and
    `EngineHandle.stream` already nulls the error on its own GeneratorExit.

    `meter` is this request's `WireMeter` when the route had already minted
    one -- which is every route-level refusal. It is what puts the id the
    client was given on a row the engine never wrote.
    """
    try:
        from datetime import datetime, timezone
        # A cancelled row written HERE is, by construction, a request the
        # engine never owned -- queued, or dropped before it ran. A reason
        # already on the meter (shutdown, a disconnect) is the truer one.
        # Guarded on its own: a raise here would drop the whole row, and this
        # may be the only row the request ever gets.
        if finish == "cancelled" and meter is not None:
            try:
                meter.note_cancel("abandoned_queued")
            except Exception:                   # noqa: BLE001 -- field, not row
                pass
        # `thinking` is the one generation-time field that IS resolvable here.
        # Guarded separately: a refusal row is worth more than one field, and
        # the wrapper below would drop the whole row rather than this value.
        thinking = None
        try:
            thinking = engine.resolve_thinking(req)
        except Exception:                       # noqa: BLE001 -- field, not row
            pass
        # The SAME key set as EngineHandle._write_request_row, with null where
        # the value is genuinely unknown at refusal time. Omitting keys instead
        # made `row["prefix_hit"]` a KeyError in a maintainer's script depending
        # on which kind of row it hit -- and documentation/server.md describes
        # only the engine row's shape.
        reqlog.write_row(getattr(engine, "log_dir", None), {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            # The id the client was given, when the route had already minted
            # one. Null for a caller with no meter -- the key is still here,
            # per the same-keys-on-every-row rule below.
            "id": meter.id if meter is not None else None,
            "session": getattr(req, "session_key", None),
            "batch": None,
            "prompt_tokens": None, "cap": None, "stream": stream,
            "thinking": thinking,
            "max_tokens": getattr(req, "max_tokens", None),
            "temperature": getattr(req, "temperature", None),
            "tools": len(getattr(req, "tools", None) or []),
            "prefix_hit": None, "prefix_match_tokens": None, "kv_spill": None,
            "ttft_s": None, "wall_s": 0.0,
            "tokens": 0, "finish": finish,
            "decode_tok_s": None,
            "decode": None,
            # `wire` is null unless an `_sse` frame recorded something the
            # socket did -- a route-level refusal is answered before one
            # exists, so there is no stream to report on.
            "wire": meter.row() if meter is not None else None,
            **cancel_fields(meter),
            "client": client_field(meter),
            "error": (None if exc_type is None else
                      {"type": exc_type, "message": message, "traceback": None}),
        })
    except Exception:                           # noqa: BLE001 -- never displaces
        pass


@contextlib.contextmanager
def _row_if_raised(engine, req, meter, stream):
    """Write an `error` row when the guarded statements raise, then re-raise.

    The route's statements between minting the id (where the arrival is
    written) and its protected `try` blocks are covered by no row writer, so an
    exception there answered a bare 500 with an arrival and NO row -- which
    `arrivals.jsonl` would read as a request that never ended, when it ended.
    `finish="error"`, not `refused`: this raised and answers 500
    (documentation/server.md keeps `refused` for client-fixable 400/503s). The
    500 is still correct, so the exception propagates untouched.
    """
    try:
        yield
    except Exception as ex:                       # noqa: BLE001 -- re-raised
        _refusal_row(engine, req, type(ex).__name__, str(ex), stream=stream,
                     finish="error", meter=meter)
        raise


def _prompt_tokens_details(cached_tokens):
    """None is a real outcome, not an error: the batched producer cannot
    attribute a cache hit to one request, and None makes exclude_none drop the
    whole block, while a genuine 0 (a cold miss) is kept and reaches the client.
    """
    return (PromptTokensDetails(cached_tokens=cached_tokens)
            if cached_tokens is not None else None)


def _session_header(req) -> dict:
    """Echo the session the prefix cache will actually key on.

    Unknown fields are ignored by the request model (extra="ignore", which
    off-the-shelf clients need), so a misspelled session field pins nothing and
    the client cannot tell. "(auto)" is deliberate rather than an absent header:
    absent is indistinguishable from a server too old to send it.
    """
    return {"X-Vaayu-Session-Id": req.session_key or "(auto)"}


def _served_name(app) -> str:
    cfg = getattr(app.state, "config", None)
    if cfg is not None and cfg.served_model_name:
        return cfg.served_model_name
    engine = app.state.engine
    return str(getattr(engine.model, "name_or_path", "vaayu"))


def batching_hint_payload(model, scheduler) -> dict:
    """The client-fan-out hint (S56): does an N>1 batch help this model, and how
    many concurrent requests the client should send.

    `helps` is the static model property (`batch.derive_batching_hint`, stored at
    load by EngineHandle). `recommended_client_concurrency` also folds in whether
    this server is configured to batch at all (`scheduler.batching_enabled` =
    MAX_BATCH_SIZE>=2 + sdpa): 1 means send requests serially -- fanning out would
    only queue behind the one-at-a-time engine. Total (never raises) so /health
    keeps its contract: every read defaults, so a model or scheduler missing an
    attribute yields the serial answer rather than a crash.
    """
    helps = bool(getattr(model, "_batching_helps", False))
    reason = str(getattr(model, "_batching_reason", ""))
    enabled = bool(getattr(scheduler, "batching_enabled", False))
    rec = int(getattr(scheduler, "max_batch_size", 1)) if (helps and enabled) else 1
    return {"helps": helps, "recommended_client_concurrency": rec, "reason": reason}


def streaming_payload(config) -> dict:
    """Should the client ask for a streamed response, and what cadence does it
    get if it does.

    A SERVER-CONFIGURATION fact, not a model property: `sse_keepalive_s > 0`
    means a stream is kept alive with an empty-content data CHUNK every
    `keepalive_s` through the queue and prefill windows, and `0` means that
    keepalive is OFF (the same reading the silence-warning block below applies
    to 0). So `recommended` is true exactly when the keepalive is on -- a
    server configured 0 never promises a heartbeat it cannot send.

    `reason` is derived, and says the part a client cannot see: a NON-streaming
    response is one JSON body, so it has nowhere to put a heartbeat and its
    whole wall time is wire-silent however long the generation takes.

    Total (never raises), like `batching_hint_payload`: every read defaults, so
    a missing or unreadable config yields the keepalive-OFF answer rather than a
    crash -- /health must never be the thing that fails. The key set never
    varies, for the same reason.

    The engine's measured PACE is deliberately absent: a client-visible latency
    promise is a separate decision with its own evidence bar.
    """
    try:
        keepalive_s = float(getattr(config, "sse_keepalive_s", 0.0) or 0.0)
    except Exception:
        keepalive_s = 0.0
    if keepalive_s > 0:
        reason = (f"streamed: a heartbeat chunk every {keepalive_s:g} s of "
                  f"silence, including through the queue and prefill windows. "
                  f"Non-streaming: the reply is one JSON body, which cannot "
                  f"carry a heartbeat, so the whole wall time is wire-silent.")
    else:
        reason = ("this server's stream keepalive is off, so a streamed reply "
                  "gets no heartbeat either. Non-streaming: the reply is one "
                  "JSON body, which cannot carry a heartbeat at all, so the "
                  "whole wall time is wire-silent.")
    return {"recommended": keepalive_s > 0, "keepalive_s": keepalive_s,
            "reason": reason}


def safe_prefix_chain_payload(model, max_seq_len: int) -> dict:
    """TWO facts, published separately (V-D): the chain length this model can
    serve, and how many such chains the live pool budget holds.

    `tokens` is the CAPABILITY and is BOOT-STABLE -- `max_seq_len`, which
    `plan_vram` already derived as the largest context this box can serve (it
    reserves `predict_peak_vram(shape, max_seq_len)` and refuses a request for
    more than `S_max`), so it is the cold-first-request limit, not an estimate
    of one. No per-request quantity enters it, so a client may latch it once at
    run start and be right for the whole run. `binding_constraint` says which
    term bound it.

    Until 2026-12-19 `tokens` published
    `budget // sessions // bytes_per_token` instead -- a CONCURRENCY figure
    ("the length at which all `prefix_sessions` chains fit at once") under a
    capability label. The pool never truncates and never refuses a chain:
    `store()` inserts at the REAL size with no budget check, `_evict_to_locked`
    evicts whole ENTRIES, and `set_budget` keeps one entry at any budget, 0
    included. So the budget decides HOW MANY sessions keep their reuse, never
    how long a chain may be -- and since `53e721a` re-sizes that budget every
    request, the old `tokens` moved 27,127 -> 19,990 inside one boot while the
    capability never changed. MEASURED 2026-12-19 on MiniMax-M2.7 at a pool
    advertising 27,127: a 32,607-token COLD first request served (HTTP 200, ttft
    176.68 s, 54 MiB of VRAM free at the peak) and the same prompt re-served
    from the pool in 2.66 s -- both halves of "served repeatedly", at the window.
    See docs/2026-12-19-V-D-step1-cold-limit-RESULTS.md.

    `pooled_concurrency` carries the old number as what it is, and is LIVE: it
    moves with host-RAM pressure and must NOT be latched. `state` is one of
    derived, prefix_pool_below_one_session, prefix_cache_disabled,
    pooled_kv_cost_unknown (the cost lookup failed), underived (anything else
    unreadable); outside `derived` its two token figures are None, because there
    is no derived number. Its key set never varies, like `derived_from`'s --
    /health is the support artifact users mail in.

    A CHAIN length, not a window: the client applies its own trigger fraction.
    Every figure is derived from the model/store, nothing is a model literal.
    `derived_from` always carries the same keys, None where unknown.

    The store's MEASURED bytes/token is trusted only on a compressed pool:
    `pooled_kv_bytes_per_token()` is exact PER TOKEN by construction for an
    uncompressed cache (measured: a compacted entry's KV is that figure to the
    byte), whereas the measured figure folds in fixed per-entry overhead that a
    short pool misweights. Per token is not per ENTRY, though -- an entry also
    costs whatever fixed-size state its cache carries -- so the uncompressed
    branch charges `fixed_bytes_per_entry` from the pool on top. If the packing ratio cannot be
    computed it falls back to 1.0 (uncompressed, the conservative worst case),
    reported as ratio_source "analytic_unpacked".

    With KV spill on, spilled layers live on disk, so a chain is priced by
    `SpillPlan.pooled_entry_bound` (uncompressed, also under PREFIX_COMPRESS)
    instead of bytes/token. Total (never raises), like
    `batching_hint_payload`: /health must never be the thing that fails.
    """
    window = int(max_seq_len)
    d = {"max_seq_len": window, "prefix_sessions": None, "pool_budget_bytes": None,
         "pooled_kv_bytes_per_token": None, "compress_bits": None,
         "packing_ratio": None, "ratio_source": None,
         "fixed_bytes_per_entry": None}
    conc = {"chains_at_full_length": None, "prefix_sessions": None,
            "tokens_per_session": None, "state": None}

    def _out(state, *, tokens_per_session=None, chains=None):
        conc["state"] = state
        conc["tokens_per_session"] = tokens_per_session
        conc["chains_at_full_length"] = chains
        return {"tokens": window, "binding_constraint": "max_seq_len",
                "derived_from": dict(d), "pooled_concurrency": dict(conc)}

    try:
        pc = getattr(model, "_prefix_cache", None)
        sessions = int(getattr(model, "prefix_sessions", 0) or 0)
        if pc is None:
            return _out("prefix_cache_disabled")
        if sessions <= 0:
            return _out("underived")
        bits = pc.compress_bits
        d["prefix_sessions"] = sessions
        d["compress_bits"] = bits
        budget = int(pc.budget_bytes)
        d["pool_budget_bytes"] = budget
        try:
            per_token_full = float(model.pooled_kv_bytes_per_token())
        except Exception:
            return _out("pooled_kv_cost_unknown")
        if not per_token_full > 0:
            return _out("pooled_kv_cost_unknown")
        d["pooled_kv_bytes_per_token"] = per_token_full
        plan = getattr(model, "_kv_spill_plan", None)
        if plan is not None:
            n_pinned = len(model._kv_spill_pinned)
            d["packing_ratio"] = 1.0
            d["ratio_source"] = "analytic" if bits is None else "analytic_unpacked"
            conc["prefix_sessions"] = sessions
            share = budget // sessions
            # The bound is min(n x all layers' rate, constant): if the whole
            # window does not fit the share, only the linear term can.
            if plan.pooled_entry_bound(n_pinned, window) <= share:
                pool_tokens = window
            else:
                pool_tokens = int(share // (plan.kv_layer_bytes_per_token
                                            * plan.n_kv_layers))
            if pool_tokens < 1:
                return _out("prefix_pool_below_one_session")
            chain_bytes = plan.pooled_entry_bound(n_pinned, window)
            return _out("derived", tokens_per_session=pool_tokens,
                        chains=int(budget // chain_bytes) if chain_bytes > 0 else None)
        ratio, source = 1.0, "analytic"
        if bits is not None:
            try:
                import torch
                from ..kv_compress import packed_bytes_per_element
                from ..vaayu_base import resolve_kv_cache_mode
                from ..vram_plan import kv_elem_bytes
                if model.dtype is None:
                    raise ValueError("model.dtype is None")
                cfg = model.config
                head_dim = getattr(cfg, "head_dim", None)
                if not isinstance(head_dim, int):
                    head_dim = cfg.hidden_size // cfg.num_attention_heads
                itemsize = model.dtype.itemsize
                ratio = (packed_bytes_per_element(head_dim=head_dim, bits_total=bits,
                                                  exact_itemsize=itemsize)
                         / kv_elem_bytes(resolve_kv_cache_mode(
                             model.kv_cache_mode, model.loader_strategy), head_dim))
            except Exception:
                ratio, source = 1.0, "analytic_unpacked"
        per_token = per_token_full * ratio
        if bits is not None:
            try:
                measured = pc.measured_bytes_per_token()
            except Exception:
                measured = None
            if measured is not None and measured > 0:
                per_token, source = float(measured), "measured"
                ratio = per_token / per_token_full
        d["packing_ratio"] = ratio
        d["ratio_source"] = source
        # An uncompressed entry costs the pool its KV PLUS any fixed per-entry
        # term the cache carries (a hybrid model's conv/recurrent state), which
        # `pooled_kv_bytes_per_token()` leaves out -- so ask the pool, which
        # charged it, rather than price the entry below what it holds. None =
        # the pool is empty and a term is expected but unmeasured: reported, not
        # silently treated as zero, and self-correcting because this payload is
        # recomputed per GET.
        fixed = None
        if bits is None:
            try:
                fixed = pc.fixed_bytes_per_entry(int(per_token))
            except Exception:
                fixed = 0
            if fixed is None and not getattr(model, "_cache_holds_recurrent_state",
                                             False):
                fixed = 0
        d["fixed_bytes_per_entry"] = fixed
        conc["prefix_sessions"] = sessions
        pool_tokens = int((budget // sessions - int(fixed or 0)) // per_token)
        if pool_tokens < 1:
            return _out("prefix_pool_below_one_session")
        # How many chains of the ADVERTISED length the live budget holds. 0 is a
        # real answer and the pressure signal users mail in: the pool still keeps
        # one entry (set_budget's floor), it just cannot hold a full-length one.
        chain_bytes = window * per_token + int(fixed or 0)
        chains = int(budget // chain_bytes) if chain_bytes > 0 else None
        return _out("derived", tokens_per_session=pool_tokens, chains=chains)
    except Exception:
        return _out("underived")


def create_app(config: ServerConfig | None = None, engine=None) -> FastAPI:
    """`engine` is for tests: pass one and no model is loaded."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        restore_stdio = None
        run_dir = None
        try:
            if config is not None:
                # One directory per process, created BEFORE the load so pinning
                # and NVMe warmup land in this run's file rather than the last
                # one's. `config.log_dir` stays the ROOT; runs live beneath it.
                run_dir = new_run_dir(config.log_dir)
                app.state.run_dir = run_dir
            if config is not None and config.capture_stdio and run_dir is not None:
                restore_stdio = capture_stdio(
                    run_dir / "server.log", rotate_mb=config.log_rotate_mb)
                print(f"[Vaayu-Server] logging to {run_dir}/ "
                      f"(server.log, sessions/<session_id>.log; "
                      f"logs/latest points here)")
            if engine is None:
                _check_gpu_is_exclusive(config)
                # Before the load: init_ring_pool() runs during it and is a
                # no-op afterwards, so a cap set later would be inert.
                from ..persist import safetensor_model_persister as _smp
                _smp.set_sqe_caps(config.nvme_max_sqes_per_enter,
                                  config.nvme_max_chunks_per_wave)
                from ..auto_model import AutoModel
                if config.delete_original:
                    print("[Vaayu-Server] DELETE_ORIGINAL is ON: the source shards "
                          "this checkpoint was split from will be removed once the "
                          "split is verified complete. This is irreversible -- "
                          "recovery is a re-download. Set DELETE_ORIGINAL = False "
                          "in vaayu/server/config.py to keep them.")
                print(f"[Vaayu-Server] loading {config.model_path} ...")
                if config.max_batch_size > 1:
                    # The engine is handed False below, so its gate never sees the
                    # value: refuse a bad one here, with the gate's own error, as
                    # the same config is refused at MAX_BATCH_SIZE = 1.
                    from ..kv_spill.gate import check_kv_spill_value
                    check_kv_spill_value(config.kv_spill)
                width_off = ("MAX_BATCH_SIZE > 1 (spill is N=1 only)"
                             if config.max_batch_size > 1 and config.kv_spill is not False
                             else None)
                if width_off:
                    print(f"[Vaayu-Spill] OFF: {width_off}")
                t0 = time.time()
                model = AutoModel.from_pretrained(
                    config.model_path,
                    delete_original=config.delete_original,
                    device=config.device,
                    kv_cache_mode=config.kv_cache_mode,
                    drafter_model_path=config.drafter_model_path or None,
                    enable_prefix_cache=config.enable_prefix_cache,
                    max_pinned_layers=config.max_pinned_layers,
                    prefill_chunk_size=config.prefill_chunk_size,
                    use_prompt_lookup=config.use_prompt_lookup,
                    draft_tokens=config.draft_tokens,
                    prefix_compress=config.prefix_compress,
                    enable_kv_persist=config.enable_kv_persist,
                    kv_persist_dir=config.kv_persist_dir,
                    kv_persist_sync=config.kv_persist_sync,
                    auto_prefix_match=config.auto_prefix_match,
                    max_seq_len=config.max_seq_len,
                    kv_spill=(False if config.max_batch_size > 1 else config.kv_spill),
                    kv_spill_dir=config.kv_spill_dir,
                    enable_expert_usage=config.enable_expert_usage,
                    attn_implementation=config.attn_implementation,
                    ram_cache_budget=config.ram_cache_budget,
                    prefix_sessions=config.prefix_sessions,
                    keep_awake=config.keep_awake,
                    pin_engine_threads=config.pin_engine_threads,
                    decode_top_k=config.decode_top_k,
                    decode_top_k_budget=config.decode_top_k_budget,
                )
                # The engine was handed False, so its status (env.json) would say
                # "KV_SPILL is False"; name what the config asked and why not.
                status = getattr(model, "kv_spill_status", None)
                if width_off and status is not None:
                    status.update(requested=config.kv_spill, reason=width_off)
                print(f"[Vaayu-Server] loaded in {time.time() - t0:.1f}s; "
                      f"derived max_seq_len={model.max_seq_len}")
                app.state.engine = EngineHandle(
                    model, queue_depth=config.queue_depth,
                    enable_thinking=config.enable_thinking,
                    log_dir=run_dir,
                    stall_dump=config.stall_dump,
                    stall_dump_margin=config.stall_dump_margin,
                    stall_dump_prefill_floor_s=config.stall_dump_prefill_floor_s,
                    stall_dump_decode_floor_s=config.stall_dump_decode_floor_s,
                    # Not a knob of its own: the stall estimator's per-position
                    # filter needs "what counts as a real prefill", and the
                    # prefill chunk size is exactly that.
                    prefill_chunk_size=config.prefill_chunk_size)
                # Only on the path that actually loaded: an injected engine
                # belongs to a caller that keeps using this process, and
                # freezing its objects would retain them for the process's life.
                freeze_after_load()
                # S33 E5: this process answers requests, so the every-32-token
                # host hygiene moves off the token path -- the routes run it
                # after each response (EngineHandle.after_response).
                model.defer_decode_hygiene = True
            else:
                app.state.engine = engine
            # An injected engine (tests, embedded use) may carry no ServerConfig
            # at all -- fall back to the engine's own queue_depth and today's
            # defaults (batching off) rather than crashing on `config.x`.
            _warn_stall_dump_batching(config)
            _warn_stall_dump_floors(config)
            app.state.scheduler = BatchScheduler(
                app.state.engine,
                queue_depth=(config.queue_depth if config is not None
                            else app.state.engine.queue_depth),
                max_batch_size=(config.max_batch_size if config is not None else 1),
                prefill_chunk_size=(config.prefill_chunk_size if config is not None
                                    else 512),
                batch_wait_s=(config.batch_wait_ms if config is not None
                              else 50) / 1000.0)
            await app.state.scheduler.start()
            if run_dir is not None:
                # AFTER the load: env.json's whole value is that its numbers are
                # DERIVED ones -- the geometry the loader found, the budgets the
                # VRAM plan solved, the forward the dispatch chose. Written
                # before serving so a request that hangs still leaves a
                # describable machine behind.
                envinfo.write(run_dir / "env.json",
                              envinfo.collect(app.state.engine.model, config,
                                              warnings=collected_warnings()))
            restore_signals = _install_signal_cancel(app.state.engine)
        except BaseException:                   # noqa: BLE001 -- re-raised
            # Startup failed BEFORE the `yield`, so the `finally` below never
            # runs and fds 1 and 2 would stay pointed at the log pipe. What is
            # printed next -- uvicorn's "Application startup failed", and the
            # GPU-audit refusal report that is the whole reason this path
            # exists -- would then reach the console only through a daemon pump
            # thread the interpreter is about to kill (B10). Restoring also
            # flushes the pump and closes the saved console fds, which this path
            # otherwise leaked. BaseException, not Exception:
            # _check_gpu_is_exclusive raises SystemExit, which is exactly the
            # case that has to work.
            if restore_stdio is not None:
                restore_stdio()
            raise
        try:
            yield
        finally:
            restore_signals()
            # NOTE on ordering: `_teardown` below calls `engine.cancel_all()`
            # as its own first action, and its docstring says stopping first
            # is why it is safe to run at all. On a REAL SIGINT/SIGTERM
            # shutdown that is still what happens first -- the signal handler
            # (`_install_signal_cancel`) calls `cancel_all()` immediately,
            # independent of this coroutine, so by the time this `finally`
            # runs any in-flight generation is already unwinding and `stop()`
            # below returns quickly. But on a PROGRAMMATIC shutdown with no
            # signal -- an embedded caller closing the app directly, or a
            # `with TestClient(...)` block exiting mid-generation -- nothing
            # has cancelled anything yet: `stop()` now waits for the current
            # run to finish NATURALLY (up to its full token cap) before
            # `_teardown`'s `cancel_all()` ever runs, where the old code
            # (pre-P10, no scheduler) reached `cancel_all()` immediately with
            # no wait in between. Not fixed here -- flagged, since fixing it
            # would mean deciding whether `stop()` itself should cancel first,
            # which is Task 7's contract to change, not this one's.
            await app.state.scheduler.stop()
            _teardown(app)
            if restore_stdio is not None:
                restore_stdio()

    app = FastAPI(title="Vaayu", lifespan=lifespan)
    app.state.config = config
    if engine is not None:
        # Bind straight away as well as in lifespan: an injected engine needs no
        # loading, and TestClient only runs lifespan inside a `with` block.
        app.state.engine = engine
        # Constructed here (no `await` available in this sync function) but not
        # started -- the routes start it lazily (BatchScheduler.start() is
        # idempotent) so a TestClient used without `with` still gets a live
        # dispatcher on its first request. When lifespan DOES run, its own
        # construction+start above supersedes this one.
        #
        # ONE REQUEST PER NON-LIFESPAN CLIENT. `start()` is called from
        # inside the first request that reaches it, binding the dispatch
        # task to WHATEVER event loop is driving that call. A bare TestClient
        # used without `with` (this file's own dominant pattern) does not
        # guarantee that loop survives between separate `.post()`/`.get()`
        # calls the way the `with` block's portal does -- a second request on
        # the SAME such client can find `self._task` non-`None` but tied to a
        # now-dead loop, and `submit()` reads that as `self._task.done()` ->
        # `QueueFull("the dispatcher is not running")`. That is a 503, not a
        # hang, so it fails honestly -- but it is real, and no test here
        # happens to exercise two requests on one bare client. A real server
        # never hits this: its ONE `app` always runs lifespan.
        app.state.scheduler = BatchScheduler(
            engine,
            queue_depth=(config.queue_depth if config is not None
                        else engine.queue_depth),
            max_batch_size=(config.max_batch_size if config is not None else 1),
            prefill_chunk_size=(config.prefill_chunk_size if config is not None
                                else 512),
            batch_wait_s=(config.batch_wait_ms if config is not None
                          else 50) / 1000.0)

    @app.get("/health")
    async def health():
        e = app.state.engine
        s = app.state.scheduler
        body = {
            "status": "ready",
            "model": _served_name(app),
            "max_seq_len": e.max_seq_len,
            # max_seq_len is what will be SERVED. safe_prefix_chain is what can
            # be POOLED repeatedly across PREFIX_SESSIONS sessions. Its unit is
            # a CHAIN, and the client applies its own trigger fraction.
            "safe_prefix_chain": safe_prefix_chain_payload(e.model, e.max_seq_len),
            "queue_depth": e.queue_depth,
            # scheduler.depth, not e.depth: routes admit through the
            # dispatcher now (P10), so e.depth/_inflight never moves.
            "queued": app.state.scheduler.depth,
            "prefix_cache": e.prefix_stats(),
            # The active decode expert budget, including DECODE_TOP_K="auto"'s
            # measured pick and its cost. hasattr: /health must never be the
            # thing that fails, and an injected engine may lack the accessor.
            "decode_top_k": (e.decode_top_k_status() if hasattr(e, "decode_top_k_status")
                             else {"mode": "off", "value": None, "cost": None,
                                   "source": "config"}),
            # Batch formation, split by WHICH gate refused. Gate 1 (the
            # scheduler's own plan_batch pre-check) narrows a would-be batch to
            # one silently -- it prints nothing -- so without these an operator,
            # or P10's on-device A/B, can see that no batch ever formed and not
            # say why. `formation_attempts` separates "never had two requests
            # in flight to try" from "tried and was refused".
            "batch": {
                "max_batch_size": s.max_batch_size,
                "batching_enabled": s.batching_enabled,
                "batches_run": s.batches_run,
                "gate1_refused": s.gate1_refused,
                "gate2_refused": s.gate2_refused,
                "formation_attempts": s._formation_attempts,
            },
            # S56: the static client-fan-out hint, next to the live counters a
            # client already polls. Distinct from "batch" (that is this server's
            # own batch formation; this is advice to the client on whether to
            # fan out at all). Total, so it never breaks /health's contract.
            "batching_hint": batching_hint_payload(e.model, s),
            # Whether to ask for a streamed response, and the heartbeat cadence
            # it gets. Keyed the same on both surfaces (safe_prefix_chain's
            # precedent, not batching's split spelling). Total.
            "streaming": streaming_payload(getattr(app.state, "config", None)),
        }
        try:
            import torch
            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                body["vram_free_gib"] = round(free / 1024 ** 3, 2)
                body["vram_total_gib"] = round(total / 1024 ** 3, 2)
        except Exception:
            pass          # /health must never be the thing that fails
        return body

    @app.get("/v1/models")
    async def models():
        e = app.state.engine
        # `speculative` is reported here because the refusal that produces it
        # happens once, at load, and scrolls out of a tailed log (S1b/D3). A
        # client asking what this server is running gets the answer with the
        # window it already asks for. Absent on a model this server did not
        # load: the honest shape is the one the model actually has.
        spec = getattr(e.model, "speculative_status", None)
        return {"object": "list",
                "data": [{"id": _served_name(app), "object": "model",
                          "owned_by": "vaayu", "max_seq_len": e.max_seq_len,
                          "safe_prefix_chain": safe_prefix_chain_payload(
                              e.model, e.max_seq_len),
                          "speculative": spec,
                          # S56: the static model property (does an N>1 batch
                          # help) plus the recommended client concurrency. A
                          # client asking "what is this server" gets its
                          # fan-out answer in the same window.
                          "batching": batching_hint_payload(
                              e.model, app.state.scheduler),
                          # Same block, same key as on /health: a client
                          # asking "what is this server" learns here whether a
                          # streamed request is kept alive, and a
                          # non-streaming one is silent for its whole duration.
                          "streaming": streaming_payload(
                              getattr(app.state, "config", None))}]}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest, request: Request):
        e = app.state.engine
        # ONE id for this request, minted HERE rather than at the response:
        # the row, this request's session-log lines and the `chatcmpl-...`
        # the client logs must all be the same string, or a reporter quoting
        # their client's id joins to nothing. This is the only frame that
        # holds both the `Request` and that id, so the meter is built here and
        # carried down -- it is also where the socket's own measurements will
        # be recorded.
        # Derived here, where the headers are, and the raw user-agent goes no
        # further: only the family and the PRESENCE of a forwarding header.
        shape = client_shape(
            request.headers.get("user-agent"),
            forwarded=any(h in request.headers for h in FORWARDING_HEADERS))
        meter = WireMeter(make_completion_id(), client=shape)
        # The ONE arrival record, written before any refusal branch below so
        # a refusal appears in both files and the invariant stays "an arrival
        # with no requests.jsonl row is a request that never ended" (rows are
        # written when a request ENDS; a hang or a SIGKILL writes none). Do not
        # add a second write site "where more is known": two writers is how a
        # field ends up null because one of them forgot an argument.
        # `prompt_tokens` is null by design -- the prompt is not rendered yet at
        # mint time, and the row that lands later (and the session log's REQ
        # line) carries it. Ids, counts, times and booleans only: no prompt, no
        # completion, no raw user-agent or IP. Guarded on its own so building
        # the record can never turn a request into a 500.
        streaming = resolve_stream(req, getattr(app.state, "config", None))
        try:
            reqlog.write_arrival(getattr(e, "log_dir", None), {
                "id": meter.id,
                "session": getattr(req, "session_key", None),
                "stream": streaming,
                "prompt_tokens": None,
                "sink_recoveries": sink_recoveries(),
            })
        except Exception:                       # noqa: BLE001 -- never on this path
            pass
        # Idempotent (BatchScheduler.start() no-ops once a dispatch task
        # exists): the lifespan already started it in real use. An engine
        # injected without ever running lifespan (TestClient used without
        # `with`) never gets that call, so this is what gives it a live
        # dispatcher on its first request instead of every submit() raising
        # QueueFull with "the dispatcher is not running".
        with _row_if_raised(e, req, meter, streaming):
            await app.state.scheduler.start()
        cfg = getattr(app.state, "config", None)
        if cfg is not None and cfg.require_session_id and not req.session_key:
            _refusal_row(e, req, "MissingSessionId",
                         "no session_id and REQUIRE_SESSION_ID is on",
                         stream=resolve_stream(req, cfg), meter=meter)
            return _error(400,
                          "this request names no session. Send `session_id` (or "
                          "OpenAI's `user`, which is used as one). Without it the "
                          "prefix cache keys on a hash of the prompt's first 64 "
                          "tokens, so two agents sharing a system prompt collide "
                          "on one entry and evict each other -- reuse then "
                          "collapses to zero rather than degrading. Set "
                          "REQUIRE_SESSION_ID = False to allow unnamed requests.",
                          "invalid_request_error")
        # Fields the server cannot honour are refused, not silently ignored.
        # Here and not as a pydantic validator: that answers 422, OpenAI 400.
        # Messages name the field and the accepted set, never the client's value.
        if req.n != 1:
            _refusal_row(e, req, "UnsupportedN",
                         "n != 1: one completion per request",
                         stream=streaming, meter=meter)
            return _error(400,
                          "this server generates one choice per request: `n` "
                          "must be 1 or omitted. Concurrency is 1 on this "
                          "hardware -- N>=2 at long context is a settled "
                          "refusal, not a missing feature.",
                          "invalid_request_error")
        # torch.manual_seed's accepted range (a C long long / unsigned long long
        # limit, not a model number); outside it the call raises ValueError,
        # which would otherwise surface as a 500 on a permanently-bad request.
        if req.seed is not None and not (-2**63 <= req.seed <= 2**64 - 1):
            _refusal_row(e, req, "UnsupportedSeed",
                         "seed outside the accepted range",
                         stream=streaming, meter=meter)
            return _error(400,
                          "`seed` must be an integer from -2**63 to 2**64 - 1 "
                          "(-9223372036854775808 to 18446744073709551615), "
                          "or omitted.",
                          "invalid_request_error")
        if classify_tool_choice(req.tool_choice) == "refuse":
            _refusal_row(e, req, "UnsupportedToolChoice",
                         "tool_choice is not one of the accepted values",
                         stream=streaming, meter=meter)
            return _error(400,
                          "this server cannot force or constrain a tool call. "
                          "`tool_choice` must be \"auto\", \"none\" or omitted.",
                          "invalid_request_error")
        # `warning` is the WIRE's word for it (SSE `: warning`, and the
        # non-streaming body's `warnings` array) -- kept, though nothing is
        # wrong here: the request gets exactly what it asked for.
        with _row_if_raised(e, req, meter, streaming):
            notices = [n for n in (e.notice_if_speculation_skipped(req),
                                   notice_if_fields_ignored(req)) if n]
        for n in notices:
            print(f"[Vaayu-Server] {n}")
        # `_sse` takes ONE string (one `: warning` per request, not per notice).
        warning = " | ".join(notices) or None

        if resolve_stream(req, getattr(app.state, "config", None)):
            # The slot is acquired INSIDE _sse, not here: a StreamingResponse's
            # body runs after this handler returns, so holding the slot across
            # the `return` would release it before a single token was generated
            # and leave the model unprotected for the whole stream. The eager
            # depth check keeps a full queue an honest 503 rather than an SSE
            # error event.
            with _row_if_raised(e, req, meter, True):
                full = app.state.scheduler.depth >= e.queue_depth
            if full:
                _refusal_row(e, req, "QueueFull",
                             f"{app.state.scheduler.depth} queued, depth "
                             f"{e.queue_depth}", stream=True, meter=meter)
                return _error(503, f"{app.state.scheduler.depth} requests are "
                                   f"already queued (depth {e.queue_depth}). "
                                   f"This engine runs one request at a time.",
                              "server_busy", headers={"Retry-After": "5"})
            try:
                # Build the prompt HERE rather than inside the generator. A
                # StreamingResponse's body runs after this handler returns, so
                # anything raised there can only be a 200 carrying an SSE error
                # event -- and DEFAULT_STREAM is True, so an oversized prompt
                # reported "internal_error" to every default client (B8). The
                # result is handed to _sse so it is not built twice.
                prepared = e.prepare(req)
            except (ContextTooLong, TemplateLacksToolSupport, NoChatTemplate) as ex:
                _refusal_row(e, req, type(ex).__name__, str(ex), stream=True,
                             meter=meter)
                return _error(400, str(ex), "invalid_request_error")
            except Exception as ex:                   # noqa: BLE001 -- re-raised
                # prepare() raises more than those three. render_prompt runs the
                # tokenizer's Jinja template over the messages, and a malformed
                # sequence raises whatever the template raises. Here that lands
                # BEFORE any StreamingResponse exists, so it propagates out of
                # the route as a bare 500 -- and the SSE generator that would
                # have written the row is never created. The row is this
                # handler's to write; the 500 is still correct, so re-raise.
                # finish="error", NOT _refusal_row's "refused" default: this
                # RAISED and answers 500, and documentation/server.md keeps
                # `refused` for a rejection before generation started -- the
                # 400/503 cases, all client-fixable. The handler above keeps
                # the default for exactly that reason, and generate() files
                # this same failure as "error" on the non-streaming path (V1).
                _refusal_row(e, req, type(ex).__name__, str(ex), stream=True,
                             finish="error", meter=meter)
                raise
            with _row_if_raised(e, req, meter, True):
                return StreamingResponse(
                    _sse(e, req, _served_name(app), warning, CancelToken(meter),
                         session_id=req.session_key, prepared=prepared,
                         scheduler=app.state.scheduler,
                         keepalive_s=getattr(cfg, "sse_keepalive_s", 0.0),
                         meter=meter),
                    media_type="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no",
                             **_session_header(req)},
                    background=_after_response(e))

        with _row_if_raised(e, req, meter, False):
            cancel = CancelToken(meter)
            watchdog = asyncio.create_task(_watch_disconnect(request, cancel))
        result, error = None, None
        # Set once a real ENGINE item arrives. prepare() now runs directly
        # here rather than inside generate()'s own try (B8's reason: an
        # oversized prompt must be a 400, not a 200 with an SSE-shaped
        # error), so a prepare() failure never reaches generate()'s
        # row-writing `finally` at all -- this flag is what tells the except
        # clauses below whether THEY owe the row or generate() (inside the
        # dispatcher) already wrote it.
        #
        # Submitting is NOT enough to hand ownership over, which is what this
        # flag used to key off: the dispatch loop can end a submitted job the
        # engine never entered, with a ("dispatch_error", exc) item and no row
        # behind it (scheduler.py's Job docstring). That read as "generate()
        # already logged it" and the request ended with no row at all.
        engine_owns_the_row = False
        try:
            prepared = e.prepare(req)
            job = Job(req=req, session_key=req.session_key,
                      prompt_ids=prepared[0], cap=prepared[1], cancel=cancel)
            job.prepared = prepared
            job.stream = False
            # How the id and the meter reach generate()'s row: the serial hop
            # passes `req`, `cancel` and `prepared`, not the Job itself.
            job.meter = meter
            await app.state.scheduler.submit(job)
            # Consume to completion: a second admission path could run a
            # generation concurrently with the dispatcher's, on an engine that
            # is not thread-safe across the KV cache, the expert VRAM cache and
            # the slab arena.
            #
            # A dropped job (its client already cancelled while queued --
            # scheduler.py's `_form`) writes ONLY the sentinel, no ("error",
            # ...) and no ("final", ...) -- `result` and `error` both stay
            # None below rather than assuming a terminal item always precedes
            # it.
            while True:
                item = await job.out.get()
                if item is None:
                    break
                kind, payload = item
                if kind == "dispatch_error":
                    # The engine never ran this job, so nothing wrote its
                    # row -- ownership stays here (see above).
                    error = payload
                    continue
                engine_owns_the_row = True
                if kind == "error":
                    error = payload
                elif kind == "final":
                    result = payload
            if error is not None:
                raise error
        except QueueFull as ex:
            # submit() raises this both for a genuinely full queue and when
            # no dispatcher is live to drain it (stopped, or its task died) --
            # either way the honest answer is the same 503 e.slot() used to
            # give for a full queue.
            _refusal_row(e, req, "QueueFull", str(ex), stream=False, meter=meter)
            return _error(503, str(ex), "server_busy", headers={"Retry-After": "5"})
        except (ContextTooLong, TemplateLacksToolSupport, NoChatTemplate) as ex:
            # Only prepare() raises these, and prepare() runs before submit() --
            # so `submitted` is always False here. This row is the only one
            # this request will ever get.
            _refusal_row(e, req, type(ex).__name__, str(ex), stream=False,
                         meter=meter)
            return _error(400, str(ex), "invalid_request_error")
        except Exception as ex:                       # noqa: BLE001
            # `engine_owns_the_row` tells the three remaining sources apart:
            # prepare() raising something other than the three typed errors
            # above (a malformed chat template) never reached generate()
            # either, and neither did a job the dispatch loop drained -- so
            # nothing else will log those, and the row is written here. Once
            # a real engine item arrived, generate() ran inside the
            # dispatcher with `prepared` passed through and its own `finally`
            # already wrote a row before `error` ever reached this frame; a
            # second one here would double-count.
            if not engine_owns_the_row:
                _refusal_row(e, req, type(ex).__name__, str(ex), stream=False,
                             finish="error", meter=meter)
            return _error(500, f"{type(ex).__name__}: {ex}", "internal_error")
        except BaseException as ex:                   # noqa: BLE001 -- re-raised
            from ..vaayu_base import PrefillCancelled
            if isinstance(ex, PrefillCancelled):
                # A prefill the server itself stopped. Letting it propagate
                # here served HTTP 500 with uvicorn's plain-text body
                # (MEASURED: starlette's ServerErrorMiddleware catches only
                # `Exception`, so a BaseException reaches uvicorn's
                # `except BaseException`, which 500s a response that has not
                # started) -- which told a client still waiting on
                # `stream: false` that its request faulted the server. The
                # exception is NOT re-raised: the dispatcher already handled
                # its own copy in another task (it logs a WARNING naming the
                # layer and keeps running), so this frame's copy is an error
                # payload off `job.out`, not a cancellation of this task.
                if not engine_owns_the_row:
                    # Only reachable as a ("dispatch_error", ...) fan-out from
                    # a batch the engine never entered -- no row behind it.
                    _refusal_row(e, req, None, None, stream=False,
                                 finish="cancelled", meter=meter)
                status, kind, message = _prefill_cancel_status(meter)
                return _error(status, message, kind,
                              headers={"Retry-After": "5"} if status == 503
                              else None)
            # `_sse` has had this clause all along; this route did not, so a
            # BaseException walked out with no row. Two ways in, both real:
            # this ASGI task cancelled while waiting on `job.out`, and the
            # dispatcher fanning out its own caught BaseException as a
            # ("dispatch_error", CancelledError) -- which is the USUAL shape
            # of that fan-out, since the app lifespan stops the dispatcher by
            # cancelling its task. Same finish mapping `_sse` uses; the
            # exception still propagates.
            if not engine_owns_the_row:
                cancelled = isinstance(ex, (GeneratorExit,
                                            asyncio.CancelledError))
                _refusal_row(e, req, None if cancelled else type(ex).__name__,
                             None if cancelled else str(ex), stream=False,
                             finish="cancelled" if cancelled else "error",
                             meter=meter)
            raise
        finally:
            watchdog.cancel()

        if result is None:
            # Contract: a job dropped by `_form` (client already cancelled
            # while queued) gets only a sentinel -- no error, no final. That
            # can only happen when `cancel` is already set (that is why it
            # was dropped), so this is the same "nobody is listening" case
            # the disconnect branch below handles, just with nothing to log a
            # token count for. Nothing else ever ran for this job -- no
            # generate() call, no row -- so it is this frame's to write, same
            # as the streaming route's `_sse` does for the identical drop.
            _refusal_row(e, req, None, None, stream=False, finish="cancelled",
                         meter=meter)
            print("[Vaayu-Server] client disconnected before this request ran")
            return _error(499, "client closed the connection; generation was "
                               "stopped", "client_closed_request")

        if cancel.cancelled:
            # Nobody is listening -- this response is discarded by the server.
            # It exists so the shape is honest and the log line has a reason.
            print(f"[Vaayu-Server] client disconnected; generation stopped after "
                  f"{result.completion_tokens} tokens")
            return _error(499, "client closed the connection; generation was "
                               "stopped", "client_closed_request")

        body = ChatCompletionResponse(
            # The id the row and the session log already carry -- minting a
            # second one here is what made the client's id join nothing.
            id=meter.id, created=int(time.time()),
            model=_served_name(app),
            choices=[Choice(
                index=0,
                message=ResponseMessage(
                    content=result.text or None,
                    tool_calls=result.tool_calls or None),
                finish_reason=result.finish_reason)],
            usage=Usage(prompt_tokens=result.prompt_tokens,
                        completion_tokens=result.completion_tokens,
                        total_tokens=result.prompt_tokens + result.completion_tokens,
                        # CACHED-TOKENS (D4): standard OpenAI field.
                        prompt_tokens_details=_prompt_tokens_details(result.cached_tokens)),
            session_id=req.session_key,
        ).model_dump(exclude_none=True)
        if warning:
            body["warnings"] = notices
        return JSONResponse(content=body, headers=_session_header(req),
                            background=_after_response(e))

    return app


def _chunk(cid, created, model_name, *, delta, finish=None, usage=None,
           session_id=None) -> str:
    body = ChatCompletionChunk(
        id=cid, created=created, model=model_name,
        choices=[ChunkChoice(index=0, delta=Delta(**delta), finish_reason=finish)],
        usage=usage, session_id=session_id,
    ).model_dump(exclude_none=True)
    return f"data: {json.dumps(body)}\n\n"


# The end-of-stream event, named because every exit yields it and each one
# also records it on the meter.
_DONE = "data: [DONE]\n\n"


def _message_event(message: str, kind: str) -> str:
    payload = {"error": {"message": message, "type": kind}}
    return f"data: {json.dumps(payload)}\n\n"


def _error_event(ex, kind: str = "internal_error",
                 status: int | None = None) -> str:
    """One SSE error frame. `status` is the code the NON-STREAMING route
    returns for this same exception, written into the MESSAGE TEXT because
    that is the only place an SSE frame can carry one -- the headers left
    with the queue-position comment long before any of `_sse`'s handlers run.

    Load-bearing, for the reason `_prefill_cancel_status` documents at
    length: measured 2026-12-07 against the client Vaayu serves, `openai`
    2.53.0 raises a mid-stream frame as a bare `openai.APIError` with
    `status_code` unset, so Rudra's classifier read the `server_busy` and
    `internal_error` frames as NON-transient and would have ended the run --
    while the SAME exception on the non-streaming route is a 503/500 it
    retries. The streaming route was turning a retryable failure into a
    fatal one. Do not tidy the digits out.

    Omitted on purpose where the status is NOT retryable (the 400 bridge
    below): a transient-looking number on a permanent failure is the inverse
    of that bug, and `status_of` scans the prose for exactly those codes.
    """
    reason = f"{type(ex).__name__}: {ex}"
    return _message_event(f"{reason} ({status})" if status is not None
                          else reason, kind)


async def _sse(engine, req, model_name, warning, cancel=None, session_id=None,
               prepared=None, scheduler=None, keepalive_s=0.0, meter=None):
    """OpenAI-shaped SSE. Content streams; a tool call is BUFFERED and emitted
    once, complete -- partial tool-call JSON breaks clients that parse each
    delta, and the gain from streaming it is nil."""
    # The id the ROUTE minted, so this request's chunks, its row and its
    # session-log lines all carry one string. A caller with no meter (another
    # caller of `_sse`, this file's own tests) still gets an id, but nothing
    # joins to it.
    cid = meter.id if meter is not None else make_completion_id()
    created = int(time.time())
    if cancel is None:
        cancel = CancelToken(meter)

    fmt = engine.tool_format if req.tools else None
    open_marker = fmt.open_marker if fmt is not None else None
    # `buffered` is everything from the open marker on. It is NOT dropped:
    # for GENERIC_JSON the marker is a plain ```json fence, which an ordinary
    # code answer opens too, and only the final event knows whether the parse
    # actually produced a call (B7). Held back rather than emitted so a real
    # call is never also delivered as prose.
    held, buffered, suppressing = "", "", False
    # When this frame last put BYTES on the wire. Read only by the buffered
    # tool-call heartbeat below, which is the one window where the engine is
    # producing normally and the wire is nonetheless silent.
    last_write = time.monotonic()

    def _wrote(s):
        """Record one data chunk on the meter, AFTER the `yield` wrote it.

        After, because a yield that never returns is a client that went away
        mid-write, and those bytes never left this frame. One helper because
        `meter=None` is legal -- `_sse` has callers with no socket -- and a
        guard forgotten at one of fifteen chunk sites is an AttributeError on
        the generation path. The comment and heartbeat sites guard inline:
        which of the three a write is decides whether it ends a silence span,
        so it is not a detail to hide behind a default.
        """
        if meter is not None:
            meter.note_chunk(len(s))

    # The live warning: ONE per request, not per span -- a per-span line would
    # become the flood it reports (`logs.session_event` warns once per process
    # for the same reason). A print, so the stdout pump timestamps it, keeps it
    # in server.log and `note_if_warning` harvests its headline into env.json
    # (see the two prints below for why only the headline). The floor
    # on the threshold exists because `keepalive_s == 0` means "off", and
    # `3 * 0` would warn on every span.
    #
    # BEST-EFFORT, NOT A WATCHDOG: it is only evaluated where this frame wakes,
    # and the silence it measures is the span since the last data CHUNK
    # (comments do not end it). That leaves two places it can really fire:
    #   (a) the prefill/queue window with keepalive ON -- the timeout branch
    #       wakes every `keepalive_s` and now writes a heartbeat CHUNK, but only
    #       AFTER the check runs, so it fires only when the loop itself was
    #       held up past the threshold;
    #   (b) the buffered tool-call window with keepalive OFF -- each arriving
    #       token wakes the check, and nothing writes a chunk.
    # With keepalive ON both windows write heartbeat chunks that reset the span
    # every `keepalive_s`, and the threshold `max(3*keepalive_s, 45)` is always
    # above that, so under the default config the check is dead code in
    # practice in either window.
    # With keepalive off `job.out.get()` has no timeout, so an empty-queue
    # silence has no wakeup to print from at all. That is a limit of the
    # design, not a bug (tests/test_server_app.py pins it).
    silence_warn_s = max(3 * (keepalive_s or 0.0), 45.0)
    silence_warned = False

    def _warn_if_silent():
        nonlocal silence_warned
        if silence_warned or meter is None:
            return
        try:
            quiet_s, held = meter.open_silence()
            if quiet_s >= silence_warn_s:
                silence_warned = True
                # TWO lines, and the split is not cosmetic. `logs.note_if_warning`
                # harvests every line containing "warning" into `env.json`,
                # dedupes on the EXACT message and drops the NEWEST past
                # `_WARNING_LIMIT` (200). A headline carrying `meter.id` and
                # the elapsed seconds can never dedupe, so ~200 stalled
                # requests would fill that buffer and no further warning of
                # any kind -- APST, foreign-GPU, anything -- would be recorded
                # for the rest of the run. So the harvested headline is
                # request-INDEPENDENT (one entry however many requests stall),
                # and the per-request numbers go on a second line that must
                # NOT contain the word "warning", or it is harvested too. The
                # id and the numbers are not lost: this line is stamped into
                # `server.log` by the stdout pump, and the row carries
                # `max_silence_s` and `tokens_held_at_max_silence`.
                print(f"[Vaayu-Server] WARNING: a stream has sent no data "
                      f"chunk for longer than the {silence_warn_s:.0f} s "
                      f"threshold, max(3 x SSE_KEEPALIVE_S, 45 s). Decode may "
                      f"be healthy; a client with a chunk timeout shorter "
                      f"than this will give up. Printed once per request; the "
                      f"line below names the request and its numbers.")
                print(f"[Vaayu-Server] quiet stream {meter.id}: no data chunk "
                      f"for {quiet_s:.0f} s with {held} tokens generated and "
                      f"held meanwhile (threshold {silence_warn_s:.0f} s).")
        except Exception:                       # noqa: BLE001 -- logging only
            pass

    # Everything already delivered as a content delta. The final event carries
    # the CLEANED text -- prose before the call plus whatever followed it -- and
    # the tail of that was never sent (B15), so the emitter needs to know where
    # it got to.
    sent = ""
    final = None
    # `engine.stream` writes this request's row from its own `finally`, but
    # only once the dispatcher actually RUNS the job -- a submitted job can
    # still be dropped by `_form` before that (its client already cancelled
    # while queued: only a sentinel then, no ("error"|"final", ...) item --
    # contract fact 2). So ownership transfers on the first REAL item out of
    # `job.out`, not at `submit()`. Everything before that point is unowned:
    # the three yields, the wait to be admitted, `scheduler.submit` itself,
    # AND the wait for the dispatcher to actually start running it. Only
    # QueueFull was ever plugged, by a typed `except`, so every OTHER way of
    # leaving that span ended the request with no row at all -- breaking the
    # "a request never ends without a row" contract README.md and
    # documentation/server.md both state. `owed` carries what this frame must
    # write; the flag below hands ownership to the dispatcher at the exact
    # statement where it takes it.
    owed = None
    engine_owns_the_row = False
    try:
        # A comment line: legal SSE, ignored by every client, and it lets a
        # queued caller tell "waiting behind N requests" from "hung". These
        # three yields are INSIDE the try because a disconnect suspended on
        # any of them is exactly the unowned window described above.
        pos = f": vaayu queue position {scheduler.depth}\n\n"
        yield pos
        # The FIRST write of the frame, and what gives this request a `wire`
        # block at all -- including a request that dies in the unowned window
        # below, whose row `_sse` itself writes.
        if meter is not None:
            meter.note_comment(len(pos))
        if warning:
            warn_line = f": warning {warning}\n\n"
            yield warn_line
            if meter is not None:
                meter.note_comment(len(warn_line))

        ev = _chunk(cid, created, model_name, session_id=session_id,
                    delta={"role": "assistant"})
        yield ev
        _wrote(ev)

        # Submitted HERE, not in the route: this generator body runs after the
        # handler returned, so a job submitted around that return would sit
        # queued with nobody draining it until the first token anyway --
        # submitting here is simply the earliest this generator can do it.
        job = Job(req=req, session_key=req.session_key,
                  prompt_ids=prepared[0], cap=prepared[1], cancel=cancel)
        job.prepared = prepared
        job.stream = True
        # Same hand-off as the non-streaming route's: the serial hop passes
        # `req`, `cancel` and `prepared`, so the Job is how the meter reaches
        # engine.stream() and the row it writes.
        job.meter = meter
        await scheduler.submit(job)
        while True:
            if keepalive_s and keepalive_s > 0:
                # The prefill/queue window is silent: job.out stays empty from
                # submit() until the first token (26 s on a cold MiniMax load,
                # minutes on a large prompt). An empty-content data chunk
                # refreshes a proxy/tunnel idle timer AND the client's own
                # chunk timer so the stream is not dropped before the answer
                # starts.
                # Once tokens flow they arrive well inside the interval, so the
                # timeout never fires during decode. A cancelled get() leaves no
                # item behind (asyncio.Queue), so nothing is lost on timeout.
                try:
                    item = await asyncio.wait_for(job.out.get(), keepalive_s)
                except asyncio.TimeoutError:
                    _warn_if_silent()
                    # A data CHUNK, not a `: keepalive` comment: clients that
                    # time out on "no data chunk for N s" ignore comments, so
                    # they gave up mid-queue. Empty content, no finish_reason:
                    # it cannot end the stream or change the answer.
                    beat = _chunk(cid, created, model_name,
                                  session_id=session_id,
                                  delta={"content": ""})
                    yield beat
                    last_write = time.monotonic()
                    if meter is not None:
                        meter.note_heartbeat(len(beat))
                    continue
            else:
                item = await job.out.get()
            if item is None:
                if not engine_owns_the_row:
                    # `_form` dropped this job before the dispatcher ever ran
                    # it (contract fact 2) -- ownership never transferred, so
                    # nothing else will ever write this request's row. The
                    # client is why: only a cancelled `job.cancel` gets a job
                    # dropped this way.
                    owed = (None, None, "cancelled")
                break
            # Ownership transfers on the FIRST real item -- an ENGINE item,
            # never a "dispatch_error" (below) -- and not at submit():
            # a successfully submitted job can still be dropped by `_form`
            # before the dispatcher runs it (see above). Once a real item
            # arrives here the dispatcher has actually started the
            # generation, and its own row-writing `finally` (engine.stream(),
            # or run_batch's per-job fan-out) is guaranteed to run even if
            # this generator bails out right after -- so from here on, a row
            # written in THIS frame's `finally` would double-count.
            kind, payload = item
            if kind == "dispatch_error":
                # The dispatcher ended this job WITHOUT the engine ever
                # running it (scheduler.py's Job docstring) -- stranded at
                # loop exit, or fanned out from its `except BaseException`.
                # No engine `finally` wrote a row, so ownership must NOT
                # transfer: the `except Exception` below is what writes it.
                raise payload
            engine_owns_the_row = True
            if kind == "error":
                raise payload
            if kind == "final":
                final = payload
                break
            if suppressing:
                buffered += payload
                if meter is not None:
                    meter.note_buffered_bytes(len(payload))
                # From the open marker to the final event nothing above is
                # yielded, so a tool call whose body takes minutes to generate
                # leaves the wire silent for minutes while decode is healthy --
                # run E: 629 tokens at 1.91 tok/s, io_wait 0.0 s, 10 chunks
                # delivered, then 300 s of nothing and a client timeout. The
                # keepalive above cannot cover it: it fires on an EMPTY
                # job.out, and here tokens keep arriving. A CHUNK, not a
                # comment -- a client that times out on "no chunk for N
                # seconds" does not count SSE comments. Empty content, so it
                # can neither end the stream (that shape is `delta == {}` plus
                # a finish_reason) nor change the assembled answer.
                # Before the heartbeat below: a heartbeat is a chunk and ends
                # the span this reads -- which is also why this call can only
                # fire with keepalive OFF (see the comment at `silence_warn_s`).
                _warn_if_silent()
                if keepalive_s and keepalive_s > 0 \
                        and time.monotonic() - last_write >= keepalive_s:
                    beat = _chunk(cid, created, model_name,
                                  session_id=session_id, delta={"content": ""})
                    yield beat
                    last_write = time.monotonic()
                    if meter is not None:
                        meter.note_heartbeat(len(beat))
                continue
            held += payload
            if open_marker and open_marker in held:
                # Everything from here MIGHT belong to a tool call. Emit
                # the prose that preceded it and buffer the rest until
                # the final event says which it was.
                cut = held.index(open_marker)
                if held[:cut]:
                    sent += held[:cut]
                    ev = _chunk(cid, created, model_name, session_id=session_id,
                                delta={"content": held[:cut]})
                    yield ev
                    last_write = time.monotonic()
                    _wrote(ev)
                held, buffered, suppressing = "", held[cut:], True
                if meter is not None:
                    meter.note_buffering_open()
                    meter.note_buffered_bytes(len(buffered))
                continue
            # Hold back a marker-length tail so an open marker split
            # across two chunks is still recognised.
            keep = (len(open_marker) - 1) if open_marker else 0
            if len(held) > keep:
                emit, held = held[:len(held) - keep], held[len(held) - keep:]
                sent += emit
                ev = _chunk(cid, created, model_name, session_id=session_id, delta={"content": emit})
                yield ev
                last_write = time.monotonic()
                _wrote(ev)
    except QueueFull as ex:
        # The route's eager depth check turns the ordinary full queue into a
        # real 503; this is the admission race it cannot see. The headers are
        # already sent, so the status cannot be corrected -- but the event type
        # can be honest, and "internal_error" tells a client to stop retrying
        # when retrying is exactly the right response.
        #
        # `submit` raises BEFORE the job ever reaches the dispatcher, so
        # engine.stream() is never entered and its row-writing `finally` never
        # runs. Without this row the request that lost the admission race is
        # the one kind of request that ends with no row at all.
        owed = ("QueueFull", str(ex), "refused")
        ev = _error_event(ex, "server_busy", status=503)
        yield ev
        _wrote(ev)
        yield _DONE
        _wrote(_DONE)
        return
    except (ContextTooLong, TemplateLacksToolSupport, NoChatTemplate) as ex:
        # Unreachable from the route, which now prepares before responding.
        # Kept for any other caller of _sse, and so this class of error is
        # never again reported as a fault of the server's.
        owed = (type(ex).__name__, str(ex), "refused")
        ev = _error_event(ex, "invalid_request_error")
        yield ev
        _wrote(ev)
        yield _DONE
        _wrote(_DONE)
        return
    except Exception as ex:                            # noqa: BLE001
        owed = (type(ex).__name__, str(ex), "error")
        ev = _error_event(ex, status=500)
        yield ev
        _wrote(ev)
        yield _DONE
        _wrote(_DONE)
        return
    except BaseException as ex:                        # noqa: BLE001 -- re-raised
        from ..vaayu_base import PrefillCancelled
        if isinstance(ex, PrefillCancelled):
            # The headers left long ago (the queue/prefill keepalive chunk
            # started the response), so HTTP cannot carry the status the
            # non-streaming route returns -- this stream is a 200 whatever
            # happens. What it CAN carry is the same reason, in a frame, and a
            # terminating [DONE] instead of a truncated stream and a closed
            # transport. Unlike GeneratorExit below, a yield here is sound:
            # `shutdown` is the reason that reaches a client still reading.
            # TRADE-OFF, accepted deliberately (user's call, 2026-12-07): a
            # client that ignores an `error` frame now sees a clean, empty 200
            # where it used to see a broken transfer. MEASURED against the
            # client Vaayu actually serves, and it does not ignore the frame:
            # openai 2.53.0 and langchain-openai 1.4.2 both raise
            # `openai.APIError` carrying this message -- where the old
            # transport close reached them as `httpx.RemoteProtocolError`,
            # outside the openai exception hierarchy entirely. `finish:
            # cancelled` on the engine's row is the other half of the answer,
            # and the open `MIDSTREAM-ERROR-SERVES-HTTP-200` row owns the
            # general case.
            owed = (None, None, "cancelled")
            _, kind, message = _prefill_cancel_status(meter)
            ev = _message_event(message, kind)
            yield ev
            _wrote(ev)
            yield _DONE
            _wrote(_DONE)
            return
        # GeneratorExit (Starlette closing an abandoned stream) and
        # CancelledError (the ASGI task cancelled while this request waited on
        # a slot) are BaseExceptions, so the clause above misses both -- and
        # neither may be answered with a yield, because there is no longer a
        # client to yield to. The row is the `finally`'s to write.
        owed = (None, None,
                "cancelled" if isinstance(ex, (GeneratorExit,
                                               asyncio.CancelledError))
                else "error")
        # Once the engine owns the row this frame will not write it, so the
        # reason is noted here for ITS row to read. Before the handover
        # `_refusal_row` notes `abandoned_queued` instead.
        # Guarded: a raise here would replace the propagating GeneratorExit.
        if owed[2] == "cancelled" and engine_owns_the_row and meter is not None:
            try:
                meter.note_cancel("stream_closed")
            except Exception:                   # noqa: BLE001 -- logging only
                pass
        raise
    finally:
        # Starlette closes this generator when the client goes away, so this is
        # where an abandoned SSE stream stops generating. Cancelling after a
        # normal finish is harmless -- the token is already spent.
        # A reason passed here would be observable only on rows written AFTER
        # this `finally`: an engine row for a run that finished is already on
        # disk by now. Reasons belong at the cancel site, not here.
        cancel.cancel()
        # Guarded on the handover, not on the exception type: once
        # engine.stream owns the row, writing one here would DOUBLE-count the
        # request. QueueFull can only be raised before the handover, so its
        # row is unaffected by moving it into this branch.
        if owed is not None and not engine_owns_the_row:
            _refusal_row(engine, req, owed[0], owed[1], stream=True,
                         finish=owed[2], meter=meter)

    # EVERYTHING BELOW IS OUTSIDE THE `try` ABOVE, and until 2026-12-07 it
    # had no handler of its own: the leftover-content chunk, the tool-call
    # chunk, the `Usage` construction and the final `finish_reason` chunk
    # all ran bare, so a raise in any of them propagated to uvicorn and the
    # client got content chunks and then nothing -- no error frame, no
    # [DONE], a truncated chunked body. MEASURED on a real socket that day
    # (TestClient cannot see it; the behaviour lives in uvicorn's
    # run_asgi): curl exit 18, and `httpx.RemoteProtocolError` at both the
    # openai SDK and langchain_openai -- an exception OUTSIDE the openai
    # hierarchy, so a client catching `openai.APIError` caught nothing.
    #
    # It stays outside the `try` rather than moving inside it: the `finally`
    # above owns `cancel.cancel()` and the row, and both must still run at
    # exactly the point they do now. So this is its own bridge, narrower
    # than the one above -- `Exception` only. A `BaseException` here is
    # GeneratorExit or CancelledError, i.e. the client is already gone, and
    # yielding to a closed stream is the one thing the clause above refuses
    # to do as well.
    #
    # The row is NOT amended: the engine wrote it from its own `finally`
    # (engine.py:1226) before this ran, and it reads as a clean success. A
    # tail failure is therefore visible on the WIRE and in the server log,
    # never in requests.jsonl -- stated in the row and in
    # documentation/server.md rather than papered over, because the engine's
    # row is a record of the GENERATION, which did finish.
    try:
        if held and not suppressing:
            ev = _chunk(cid, created, model_name, session_id=session_id, delta={"content": held})
            yield ev
            _wrote(ev)

        if suppressing and not (final is not None and final.tool_calls):
            # The marker did not open a tool call after all -- it was ordinary text
            # (a ```json code answer, or a marked block whose JSON did not parse,
            # which the non-streaming path also returns verbatim). Emitting it here
            # rather than dropping it is the whole point of buffering.
            ev = _chunk(cid, created, model_name, session_id=session_id,
                        delta={"content": buffered})
            yield ev
            _wrote(ev)

        if final is not None and final.tool_calls:
            # The prose that FOLLOWED the call. It is in `final.text` -- which the
            # non-streaming route returns -- but sat unsent in `buffered`, which
            # this branch discards along with the call itself (B15).
            #
            # `final.text` is the PARSER's output: the segments outside every call
            # span, joined and `.strip()`ed. `sent` is the raw prefix, so it is not
            # a literal prefix of `final.text` -- the strip ate its leading
            # whitespace. Aligning on `sent.lstrip()` puts the cut in the right
            # place. A prefix that does not match means the strip also took `sent`'s
            # TRAILING whitespace, which can only happen when nothing followed the
            # call: there is no remainder, and guessing one would duplicate prose.
            head = sent.lstrip()
            text = final.text or ""
            pending = text[len(head):] if text.startswith(head) else ""
            if pending:
                ev = _chunk(cid, created, model_name, session_id=session_id,
                            delta={"content": pending})
                yield ev
                _wrote(ev)
            ev = _chunk(cid, created, model_name, session_id=session_id, delta={"tool_calls": final.tool_calls})
            yield ev
            _wrote(ev)

        usage = None
        if final is not None and req.stream_options and req.stream_options.include_usage:
            usage = Usage(prompt_tokens=final.prompt_tokens,
                          completion_tokens=final.completion_tokens,
                          total_tokens=final.prompt_tokens + final.completion_tokens,
                          prompt_tokens_details=_prompt_tokens_details(final.cached_tokens))
        ev = _chunk(cid, created, model_name, session_id=session_id, delta={},
                    # No final event means the stream did not run to completion.
                    # "stop" there would tell the client its truncated answer is
                    # whole -- the same lie B5 fixed inside the engine.
                    finish=(final.finish_reason if final is not None else "length"),
                    usage=usage)
        yield ev
        _wrote(ev)
        yield _DONE
        _wrote(_DONE)
    except Exception as ex:                        # noqa: BLE001
        # Same status the generic bridge above reports, for the same
        # reason: this is a fault of the server's, and the non-streaming
        # route answers one with a 500.
        ev = _error_event(ex, status=500)
        yield ev
        _wrote(ev)
        yield _DONE
        _wrote(_DONE)
