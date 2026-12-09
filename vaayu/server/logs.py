"""Logs on disk: one rotating server log, one file per session.

Two kinds of output have to be captured, and they need different mechanisms:

* Python `print()` and uvicorn's logging go through `sys.stdout` / `sys.stderr`.
* `vaayu_rust` logs with `eprintln!` (vaayu_rust/src/lib.rs) straight to fd 2.
  Rebinding `sys.stderr` never sees those, and they are the io_uring lines the
  disk-streaming path is actually debugged with.

So the capture is at the file-descriptor level: fd 1 and 2 are redirected into a
pipe and a daemon thread writes every line to the log AND back to the real
terminal. Nothing that was visible before becomes invisible.

`session_id` arrives in an HTTP body and becomes a FILENAME here, so it is
sanitized rather than trusted -- `"../../etc/cron.d/x"` must not be a path.
"""
import hashlib
import logging
import os
import re
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

UNNAMED = "_unnamed"
_MAX_NAME = 120
_SAFE = re.compile(r"[^A-Za-z0-9._-]")
_write_lock = threading.Lock()

_marker_lock = threading.Lock()
_current_sessions: tuple = ()
_attribution_lost = False
_overlap_warned = False
_session_event_warned = False

# The sessions generating right now, or () when the engine is idle.
#
# A TUPLE, not one id, since P10 wired batched decode into the server: the
# dispatcher runs a batch of one OR N, and at N>1 several sessions share one
# forward and one output stream. print() from inside vaayu_base and eprintln!
# from vaayu_rust carry no session context, so a shared line cannot be
# attributed to one member -- it is tagged `session=*` and COPIED into every
# member's own log, which is issue-L1-triage-logging.md section 5's T4. At one
# member this is exactly what it always was.
#
# `_attribution_lost` is the other case: two generations in flight at once,
# which the dispatcher makes an invariant violation rather than a race (it is
# the only setter and it always clears before setting). It stays a WARNING and
# never a raise -- a logging fault must not become a 500 on the generation
# path -- and the line then belongs to nobody's session log rather than being
# guessed at one. The assertion issue L1 asked for is a test
# (tests/test_logs_multisession.py), not a raise here.


_pump_active = 0
# Count of capture_stdio pump threads currently reading fd 1/2 -- a counter,
# not a bool (I2). A nested capture_stdio() (an embedder like Jupyter wrapping
# this process, or a second create_app() in one process) is fine at the fd
# level, but a bool here meant the INNER restore()'s `= False` disabled
# drain() for the rest of the process's life even while the OUTER pump was
# still running -- no warning, no symptom until attribution was silently
# wrong in a bundle. drain() is a no-op only once the count reaches zero:
# with no pump installed at all (CAPTURE_STDIO=False, or any library caller
# of EngineHandle that never wired up capture_stdio) fd 1 is not our pipe --
# writing the drain token would print garbage straight to the real console
# and then block for the whole timeout on every marker change, on every
# request.
_drain_lock = threading.Lock()
_drain_event = threading.Event()
_DRAIN_TOKEN = "\x00__vaayu_drain__\x00"

# Bounded so a stuck or dead pump can never turn a marker change into a
# stalled request -- this runs on the generation path, at every set/clear of
# the session marker. 2s is generous next to how fast an uncontended pipe
# actually drains (microseconds, in practice) and small next to the
# multi-second-per-request scale this engine runs at.
_DRAIN_TIMEOUT = 2.0


def drain(timeout: float = _DRAIN_TIMEOUT) -> bool:
    """Block until every byte written to fd 1 so far has been read by the pump.

    `_emit` reads the session marker when a line is DRAINED from the pipe, not
    when it was WRITTEN -- the writers (print() inside vaayu_base, eprintln!
    in vaayu_rust) carry no session context at all, which is the entire
    reason the marker exists. Without this barrier the marker can move to the
    next session while the previous session's last lines are still sitting
    unread in the pipe, and they get attributed to whoever holds the marker
    when the pump is finally scheduled -- wrong, not just late.

    The pipe is FIFO: everything written before this sentinel is read before
    it, so writing one unique token and waiting for `_emit` to see it is a
    correct drain barrier with no new synchronisation between writer and
    reader required.

    A no-op when no pump is installed (see `_pump_active` above). Never
    raises; returns whether the drain was observed within `timeout`.
    """
    if not _pump_active:
        return True
    with _drain_lock:
        _drain_event.clear()
        try:
            # os.write(1, ...) rather than print(): print() goes through
            # sys.stdout, which an embedder (Jupyter/ipykernel,
            # contextlib.redirect_stdout, pytest's capsys) may have rebound
            # away from the real fd 1 the pump reads -- the token would then
            # never reach the pipe, and every call here would silently burn
            # the full timeout with the barrier gone. Flush first so nothing
            # buffered ahead of the token in Python's own stream objects
            # arrives at the pipe AFTER it.
            for stream in (sys.stdout, sys.stderr):
                try:
                    stream.flush()
                except (OSError, ValueError):
                    pass                        # already closed or detached
            os.write(1, (_DRAIN_TOKEN + "\n").encode())
        except OSError:
            return False
        return _drain_event.wait(timeout)


def set_current_session(session_id) -> None:
    """Mark the ONE session that owns the output stream from here until cleared."""
    set_current_sessions([session_id])


def set_current_sessions(session_ids) -> None:
    """Mark the sessions sharing the output stream until cleared (P10, N>1)."""
    global _current_sessions, _attribution_lost, _overlap_warned
    # BEFORE the lock, always: _emit() calls current_marker(), which takes
    # _marker_lock too, so draining while holding it would deadlock the pump
    # against this thread and hang the server on every request.
    drain()
    members = tuple(dict.fromkeys(
        (sanitize_session(s) if s else UNNAMED) for s in session_ids))
    with _marker_lock:
        if _current_sessions and set(_current_sessions) != set(members):
            # Two generations in flight. Do NOT raise: this runs on the
            # generation path, and a logging failure must never become a 500.
            # Do NOT guess either -- attribute to nobody.
            if not _overlap_warned:
                _overlap_warned = True
                try:
                    print(f"[Vaayu-Server] WARNING: sessions {members!r} started "
                          f"while {_current_sessions!r} was still generating. "
                          f"Per-session log attribution is no longer sound and "
                          f"lines are being tagged `session=*`. The dispatcher "
                          f"is meant to be the only setter (see "
                          f"vaayu/server/scheduler.py); this is a real "
                          f"invariant violation, not a batch.")
                except OSError:
                    pass  # same rule as everywhere else on this path: never raise
            _attribution_lost = True
            return
        _attribution_lost = False
        _current_sessions = members


def clear_current_session() -> None:
    global _current_sessions, _attribution_lost
    drain()  # same deadlock note as set_current_sessions -- before the lock
    with _marker_lock:
        _current_sessions = ()
        _attribution_lost = False


def current_marker():
    """(tag, members). `tag` is what a line is stamped with; `members` are the
    session logs it must be copied into.

    A shared line's tag is `*` and its members are every session in the batch.
    An UNATTRIBUTABLE line's tag is also `*`, but its members are empty -- it
    belongs to nobody, which is the difference between sharing and guessing.
    """
    with _marker_lock:
        if _attribution_lost:
            return "*", ()
        if not _current_sessions:
            return None, ()
        if len(_current_sessions) == 1:
            return _current_sessions[0], _current_sessions
        return "*", _current_sessions


def current_session() -> str | None:
    """The tag a line is stamped with. Kept for callers that only need that."""
    return current_marker()[0]

# CSI sequences: colour, cursor moves, erase-line. tqdm and rich emit these on
# every redraw; in a file they are noise that breaks grep and line counting.
_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def format_line(raw: str, session: str | None = None,
                stamp: str | None = None) -> str:
    """One captured line, ready for the log FILE. Returns "" to drop it.

    Pure apart from reading the clock when `stamp` is None, so the whole of the
    treatment is testable without rewiring a file descriptor.

    Three things happen, and all three are for the file only -- the console tee
    is written raw, upstream of this (spec 9.4):

      * `\\r`-framed redraws collapse to the final frame. A 512-token prefill
        emits hundreds of them; kept raw they become one unreadable megaline.
      * ANSI CSI sequences are stripped.
      * The line is prefixed `<ISO8601 UTC> session=<id|->`, which is what makes
        `server.log` alignable against a session file, and what makes a stall
        visible as a gap.
    """
    line = raw.rstrip("\r\n")
    if "\r" in line:
        frames = [f for f in line.split("\r") if f.strip()]
        line = frames[-1] if frames else ""
    line = _ANSI.sub("", line)
    if not line.strip():
        return ""
    if stamp is None:
        stamp = (datetime.now(timezone.utc)
                 .strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z")
    return f"{stamp} session={session or '-'} {line}\n"


def sanitize_session(session_id) -> str:
    """A session id turned into one safe filename stem.

    Unsafe characters are replaced rather than dropped, and anything that had to
    be changed keeps a short hash of the ORIGINAL: stripping alone would map
    `../a` and `..\\a` onto one file and silently interleave two sessions.
    """
    if not session_id:
        return UNNAMED
    cleaned = _SAFE.sub("_", session_id)
    # Collapse dot runs as well: "_.._.." carries no separator so it cannot
    # traverse, but a name containing ".." invites exactly one wrong assumption
    # from the next reader of this directory.
    cleaned = re.sub(r"\.{2,}", "_", cleaned).strip(".") or "_"
    if cleaned != session_id or len(cleaned) > _MAX_NAME:
        digest = hashlib.sha1(session_id.encode("utf-8", "replace")).hexdigest()[:10]
        cleaned = f"{cleaned[:_MAX_NAME - 11]}-{digest}"
    return cleaned


def session_log_path(log_dir, session_id) -> Path:
    return Path(log_dir) / "sessions" / f"{sanitize_session(session_id)}.log"


def session_event(log_dir, session_id, event: str, **fields) -> None:
    """Append one `TIME EVENT k=v ...` line for this session.

    Never raises: a read-only mount or a full disk must not become a 500 on the
    generation path. A lost log line is cheaper than a lost response.
    """
    path = session_log_path(log_dir, session_id)
    stamp = (datetime.now(timezone.utc)
             .strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z")
    body = " ".join(f"{k}={v}" for k, v in fields.items())
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _write_lock, open(path, "a") as f:
            f.write(f"{stamp} {event:<6} {body}\n")
    except OSError as e:
        # Audit item 12. The guard STAYS -- logging must never raise on the
        # generation path -- but a silent one meant a read-only logs/ produced
        # an empty sessions/ with no hint why, and the user reporting it had
        # nothing to send.
        #
        # ONCE per process, not per line: a read-only mount fails on every
        # request, and a per-line warning would itself become the flood it is
        # reporting. This goes through print(), so the pump timestamps it,
        # server.log keeps it, and note_if_warning harvests it into env.json's
        # `warnings` array -- which is the point: a user who pastes only a tail
        # still ships it.
        global _session_event_warned
        if not _session_event_warned:
            _session_event_warned = True
            try:
                print(f"[Vaayu-Server] WARNING: cannot write the session log at "
                      f"{path} (errno {e.errno}: {e.strerror}). Per-session logs "
                      f"are OFF for this run; server.log is unaffected and the "
                      f"server keeps serving. This warning prints once.")
            except OSError:
                pass        # same rule, one level down: never raise here


_session_sink: dict = {"key": None, "fh": None, "size": 0, "lines": 0}


def _session_close() -> None:
    """Close the cached session handle and forget it. Never raises."""
    fh = _session_sink["fh"]
    if fh is not None:
        try:
            fh.close()
        except (OSError, ValueError):
            pass
    _session_sink["fh"] = None


def _session_stolen(path) -> bool:
    """Whether the cached handle has stopped naming the file at `path`.

    The LIVE fd against the path, not a pair cached at open time: a closed and
    reused fd names another inode and raises nothing, which is exactly the
    failure the server.log sink's own `_stolen` exists for.
    """
    try:
        live = os.fstat(_session_sink["fh"].fileno())
        now = os.stat(path)
        return (live.st_dev, live.st_ino) != (now.st_dev, now.st_ino)
    except (OSError, ValueError):
        return True                       # path gone or handle dead


def _session_write(run_dir: Path, session: str, data: bytes, rotate_mb: int = 50) -> None:
    """Append one already-formatted line to `sessions/<session>.log`.

    One cached handle rather than open-append-close per line: a decode emits
    thousands of lines and the reopen cost lands on the generation path.

    Keyed on `(run_dir, session)`, not `session` alone: two runs in one
    process (two `capture_stdio()` calls -- `create_app()` invoked twice by
    an embedder, or by the test suite) can reuse the same session id, and
    keying on the id alone appended the second run's lines onto the FIRST
    run's file while the second run's own file was never created, silently
    breaking the promise that a run directory is self-contained.

    Rotates at the same `rotate_mb` boundary `server.log` does (I4): these
    files now carry the whole process stream, not just lifecycle events, so
    they are near-duplicates of `server.log` and an unbounded default would
    let one of them -- above all `sessions/_unnamed.log`, where every request
    from an OpenAI-shaped client sending neither `session_id` nor `user`
    lands -- grow without limit on this engine's fan-out workload.

    Never raises, for the same reason session_event does not -- and that now
    covers the two ways the SIBLING server.log sink was found to die silently,
    neither of which this writer handled: a `ValueError` from a write on a
    closed handle (not an `OSError`, so it escaped and left the dead handle
    cached under a still-matching key, killing the file for the life of the
    process), and an fd that has stopped naming this path while raising
    nothing at all, caught by the same amortised live-fd identity check the
    sink uses.
    """
    key = (run_dir, session)
    limit = rotate_mb * 1024 ** 2
    path = run_dir / "sessions" / f"{session}.log"
    try:
        if _session_sink["key"] != key:
            _session_close()
            path.parent.mkdir(parents=True, exist_ok=True)
            _session_sink["key"] = key
            _session_sink["fh"] = open(path, "ab", buffering=0)
            _session_sink["size"] = path.stat().st_size if path.exists() else 0
            _session_sink["lines"] = 0
        # Amortised identity check, on the sink's own LIVENESS_EVERY (defined
        # with it below): the same cost argument applies here, and one shared
        # constant is what keeps the two writers' blackout bounds equal.
        _session_sink["lines"] += 1
        if _session_sink["lines"] % LIVENESS_EVERY == 0 and _session_stolen(path):
            _session_close()
            _session_sink["fh"] = open(path, "ab", buffering=0)
            _session_sink["size"] = path.stat().st_size if path.exists() else 0
        if _session_sink["size"] + len(data) > limit:
            _session_sink["fh"].close()
            os.replace(path, path.with_suffix(".log.1"))
            _session_sink["fh"] = open(path, "ab", buffering=0)
            _session_sink["size"] = 0
        _session_sink["fh"].write(data)
        _session_sink["size"] += len(data)
    except (OSError, ValueError):     # ValueError: write on a closed handle
        # CLOSE, then forget: dropping a handle that is still open (the stolen
        # case, and any OSError that is not a closed fd) would leak one fd per
        # recovery. Clearing the key is what makes the NEXT line reopen.
        _session_close()
        _session_sink["key"] = None


# Startup warnings print ONCE, so a tailed log -- which is what users paste --
# shows none of them, including the APST and foreign-GPU-process warnings that
# are the two live hardware taxes on this box. env.json captures them
# structurally instead.
#
# Harvested here rather than plumbed from the print sites for two reasons: the
# sites are scattered through vaayu_base.py and moe_patch.py and editing a dozen
# of them to call into the server package is exactly the coupling CLAUDE.md 3
# forbids -- and it would STILL miss every vaayu_rust warning, which reaches
# fd 2 directly where no Python hook can see it. The pump sees all of it.
_WARNING_LIMIT = 200
_warnings: list = []


def note_if_warning(formatted: str) -> None:
    """Record `formatted` if it looks like a warning. Cheap, called per line."""
    # I7: case-insensitive. The all-caps "WARNING" match missed the buffer's
    # own headline case -- auto_model.py's APST warning (and five other
    # sites) print "[Vaayu Warning]" (title case), so they were invisible to
    # env.json regardless of the drain fix. Not reworded at the print sites
    # on purpose: this buffer harvests at the pump so new sites keep working
    # without anyone having to know it exists.
    if "warning" not in formatted.lower():
        return
    # Drop the `<stamp> session=<id> ` prefix format_line added: env.json wants
    # the message, and the timestamp is already in server.log.
    parts = formatted.rstrip("\n").split(" ", 2)
    message = parts[2] if len(parts) == 3 else formatted.rstrip("\n")
    if message in _warnings:
        return
    # Drop the NEWEST past the limit, not the oldest: startup warnings (APST,
    # foreign-GPU) are the oldest lines in the buffer and are exactly the
    # ones a maintainer needs, so evicting them under a noisy load hides the
    # warnings that matter most. Going case-insensitive raises volume, which
    # made this worth fixing now rather than leaving the FIFO as it was.
    if len(_warnings) < _WARNING_LIMIT:
        _warnings.append(message)


def collected_warnings() -> list:
    """Every distinct WARNING line seen so far, oldest first.

    Drains the pump first: a warning printed at the very end of the load is
    still asynchronously in flight through the pipe at the instant the load
    returns, and reading `_warnings` before the pump has caught up would
    silently miss it -- the same race `set_current_session`/
    `clear_current_session` solve for the session marker. `drain()` takes no
    lock `collected_warnings()` itself holds and is a no-op with no pump
    active, so this is safe for every caller, library or test alike.
    """
    drain()
    return list(_warnings)


# uvicorn logs every served request as
# `'%s - "%s %s HTTP/%s" %d' % (client_addr, method, path, http_version, status)`
# and `client_addr` is `"host:port"` -- the PEER's address. `capture_stdio`
# below tees fd 1/2 into `server.log`, and documentation/server.md tells a user
# to zip the run directory and mail it, so over Tailscale every access line
# carried the reporter's stable `100.x` tailnet address out of their machine.
# Found by the WIRE-TELEMETRY review (todo.md `LOG-FOLDER-PEER-IP`); the user
# chose to keep the access log and scrub the address, because the arrival
# record is the only trace of a request that never reached a route.
#
# A logger FILTER rather than a formatter: it is independent of which HTTP
# implementation uvicorn picked (h11 and httptools emit the identical record),
# and it rewrites the argument itself, so no later formatter or handler can see
# the address either.
_LOOPBACK = frozenset({"127.0.0.1", "::1", "localhost"})

# The one bit of the address worth keeping: a request arriving through the
# Tailscale front-end (`tailscale serve` -> 127.0.0.1) is loopback, a direct
# tailnet bind is not. That distinction is diagnostic; the address is not.
_PEER_LOCAL, _PEER_REMOTE, _PEER_UNKNOWN = "local", "remote", "-"


def peer_token(client_addr) -> str:
    """`"host:port"` -> `local` / `remote` / `-`. Never raises, never leaks."""
    try:
        addr = str(client_addr)
    except Exception:                   # noqa: BLE001 -- a token, not a path
        return _PEER_UNKNOWN
    if not addr:
        return _PEER_UNKNOWN
    # uvicorn builds this as `"%s:%d" % client`, so the port is after the LAST
    # colon -- an IPv6 host keeps its own colons and is not bracketed.
    host = addr.rsplit(":", 1)[0]
    if host in _LOOPBACK or host.startswith("127."):
        return _PEER_LOCAL
    return _PEER_REMOTE


class ScrubPeerAddr(logging.Filter):
    """Replace the peer address in a `uvicorn.access` record with a token.

    Returns True unconditionally: the access line is the arrival record, and
    dropping it would cost exactly what option 1 (`access_log=False`) would
    have cost. Only the one known five-argument shape is touched, so a future
    uvicorn line of a different shape passes through unmangled rather than
    being corrupted by a filter that assumed too much.
    """

    def filter(self, record) -> bool:
        try:
            args = record.args
            if isinstance(args, tuple) and len(args) == 5:
                record.args = (peer_token(args[0]),) + args[1:]
        except Exception:               # noqa: BLE001 -- never on this path
            pass
        return True


def uvicorn_log_config() -> dict:
    """uvicorn's own logging config with the peer-address scrub added.

    A copy, not a mutation of `uvicorn.config.LOGGING_CONFIG`: that dict is
    module-global and importing Vaayu must not change how an unrelated uvicorn
    app in the same process logs. Everything else -- handlers, formatters,
    levels -- is uvicorn's, because the goal is one filter, not our own
    logging stack.

    The filter is attached BY CONFIG rather than with
    `logging.getLogger("uvicorn.access").addFilter(...)`, because uvicorn runs
    `dictConfig` itself inside `run()`, after any filter we could have added by
    hand.
    """
    import copy

    import uvicorn.config

    cfg = copy.deepcopy(uvicorn.config.LOGGING_CONFIG)
    cfg.setdefault("filters", {})["scrub_peer_addr"] = {
        "()": f"{ScrubPeerAddr.__module__}.{ScrubPeerAddr.__qualname__}"}
    cfg["loggers"]["uvicorn.access"]["filters"] = ["scrub_peer_addr"]
    return cfg


# The server.log sink. It was a bare handle behind `except OSError: pass`, so
# one failed write (or an fd closed and reused elsewhere, which raises NOTHING)
# left the log dead for the life of the process while every other sink kept
# writing -- observed as server.log stopping 31 minutes before the run ended.

# COST constant, not a model number: how many emitted lines pass between
# identity checks (one `stat` + one `fstat`). Per-line would put two syscalls on
# the pump that the generation thread feeds; this bounds a stolen-fd blackout to
# this many lines.
LIVENESS_EVERY = 200

# Consecutive failures after which the sink stops reopening until the next
# liveness interval: a read-only logs/ must degrade to silence, not a reopen
# storm on every line.
_MAX_REOPEN_FAILURES = 3

_sink_recoveries = 0
_recovery_announced = False

# How many assembled lines the pump could not emit. Counted rather than merely
# swallowed: a line lost here is a line missing from server.log AND from every
# sessions/*.log, with no other trace. No accessor on purpose -- nothing in
# production reads it today, and the one-time console warning below is what an
# operator sees.
_emit_failures = 0


def sink_recoveries() -> int:
    """How many times server.log's sink has been reopened in this process."""
    return _sink_recoveries


class _ServerLogSink:
    """Append-only handle on `log_path` that heals itself. Never raises from
    `write` / `close`: logging must not become a request failure."""

    def __init__(self, log_path, limit: int):
        self.path = Path(log_path)
        self.limit = limit
        self.handle = None
        self.size = 0
        self.lines = 0
        self.failures = 0
        self._open()                      # raises OSError: caller declines to capture

    def _open(self) -> None:
        handle = open(self.path, "ab", buffering=0)
        self.handle, self.size = handle, os.fstat(handle.fileno()).st_size

    def _break(self) -> None:
        try:
            if self.handle is not None:
                self.handle.close()
        except (OSError, ValueError):
            pass
        self.handle = None
        self.failures += 1

    def _recovered(self) -> None:
        global _sink_recoveries, _recovery_announced
        _sink_recoveries += 1
        if not _recovery_announced:
            _recovery_announced = True
            # Once per process, to the console only (measured: print is
            # block-buffered on a pipe, so it does not reliably reach server.log,
            # and the session copy needs an active session marker). The durable
            # record is the counter, logs.sink_recoveries(). env.json is written
            # once at boot, so a mid-run warning could never reach it. A closed
            # or detached sys.stdout must not raise out of the pump.
            try:
                print(f"[vaayu logs] WARNING: server.log sink was lost and "
                      f"reopened (logs.sink_recoveries()={_sink_recoveries}); "
                      f"lines between the loss and this one may be missing "
                      f"from server.log")
            except (OSError, ValueError):
                pass                            # already closed or detached

    def _stolen(self) -> bool:
        # The LIVE fd against the path: a closed-and-reused fd names another
        # inode and raises nothing, so a pair cached at open time cannot see it.
        try:
            live = os.fstat(self.handle.fileno())
            now = os.stat(self.path)
            return (live.st_dev, live.st_ino) != (now.st_dev, now.st_ino)
        except (OSError, ValueError):
            return True                   # path gone or handle dead

    def write(self, data: bytes) -> None:
        self.lines += 1
        if self.lines % LIVENESS_EVERY == 0:
            self.failures = 0             # a bounded-out sink gets a fresh try
            if self.handle is not None and self._stolen():
                self._break()
                self.failures = 0
        if self.handle is None:
            if self.failures >= _MAX_REOPEN_FAILURES:
                return
            try:
                self._open()
            except OSError:
                self.failures += 1
                return
            self._recovered()
        try:
            if self.size + len(data) > self.limit:
                self.handle.close()
                os.replace(self.path, self.path.with_suffix(".log.1"))
                self._open()              # rotation replaces the inode; the live-fd
                self.size = 0             # check compares fresh, so it is not theft
            self.handle.write(data)
            self.size += len(data)
            self.failures = 0
        except (OSError, ValueError):     # ValueError: write on a closed handle
            self._break()

    def close(self) -> None:
        try:
            if self.handle is not None:
                self.handle.close()
        except (OSError, ValueError):
            pass


def capture_stdio(log_path, rotate_mb: int = 50):
    """Tee fd 1 and 2 into `log_path`. Returns a restore callable.

    Rotation is a size check on the pump thread rather than logging's
    RotatingFileHandler: the bytes arriving here were never logging records.
    """
    log_path = Path(log_path)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        sink = _ServerLogSink(log_path, rotate_mb * 1024 ** 2)
    except OSError:
        return lambda: None          # logging must never stop the server booting

    saved_out, saved_err = os.dup(1), os.dup(2)
    read_fd, write_fd = os.pipe()
    os.dup2(write_fd, 1)
    os.dup2(write_fd, 2)
    os.close(write_fd)

    run_dir = log_path.parent

    def _emit(raw: str) -> None:
        """One assembled line -> the log file, and the session file if any."""
        if _DRAIN_TOKEN in raw:
            # drain()'s barrier: the pipe is FIFO, so seeing this means every
            # byte written before drain() was called has now been read. Match
            # by substring, not equality: a writer that leaves a line without
            # a trailing newline (a tqdm \r-frame, a partial print) makes this
            # line the token PLUS that text, and equality would miss it --
            # burning the full timeout and letting the marker move anyway,
            # which is the exact bug this barrier exists to prevent. Strip the
            # token and still emit whatever real text shares the line with it.
            _drain_event.set()
            raw = raw.replace(_DRAIN_TOKEN, "")
            if not raw:
                return
        session, members = current_marker()
        text = format_line(raw, session=session)
        if not text:
            return
        note_if_warning(text)
        data = text.encode("utf-8", "replace")
        sink.write(data)
        # Every member, not "the" member: at N>1 a shared line is tagged `*`
        # and copied into each session in the batch, so reading ONE session's
        # log still shows the engine work its tokens came out of. `members` is
        # empty when attribution was lost, so an unattributable line reaches
        # server.log only.
        for member in members:
            _session_write(run_dir, member, data, rotate_mb)

    def _emit_guarded(raw: str) -> None:
        """`_emit`, with nothing able to reach the pump loop.

        THE REASON, and it is the hang class this instrument exists to end: if
        the pump thread dies, fd 1 and fd 2 still point at a pipe nobody
        drains, and the next writer is the GENERATION thread printing a token
        summary. It then either blocks on the full 64 KiB buffer, for as long as
        anything holds the read end, or dies with BrokenPipeError once that end
        is dropped. BOTH were measured with one `_emit` raise: the reviewer's
        subprocess left the writer unfinished with 495 B of a 1.3 MB write in
        server.log, and the regression test's subprocess exits rc=120 (stdout
        unflushable) having lost the rest. `_emit` calls five functions and only
        two are raise-proof on their own, so the guard goes HERE rather than one
        per callee -- it closes the class. Losing a log line is the cheaper
        failure by far.

        Reported ONCE, and through `saved_out` with `os.write`, never `print`:
        fd 1 on this thread IS the pipe the pump drains, so printing from here
        is the other half of the same hazard (a full pipe would block the
        reporter). `saved_out` is the console, already guarded the same way in
        the tee below.
        """
        global _emit_failures
        try:
            _emit(raw)
        except Exception as e:
            _emit_failures += 1
            if _emit_failures == 1:
                try:
                    os.write(saved_out, (
                        f"[vaayu logs] WARNING: a log line could not be emitted "
                        f"({e!r}). The log pump SURVIVED and keeps draining, so the "
                        f"server cannot hang on it, but lines may be missing from "
                        f"server.log and sessions/*.log. This warning prints once.\n"
                    ).encode("utf-8", "replace"))
                except Exception:
                    pass                     # console gone, or e's __repr__ raised

    drain_bytes = _DRAIN_TOKEN.encode()

    def pump():
        buf = b""
        with os.fdopen(read_fd, "rb", buffering=0) as pipe:
            while True:
                chunk = pipe.read(4096)
                if not chunk:
                    break
                console_chunk = chunk
                if b"\x00" in chunk:
                    # The drain sentinel (C2) travels through this same pipe.
                    # \x00 never appears in real console output, so this check
                    # is cheap on every ordinary chunk -- strip the token
                    # before the raw console tee so the operator does not see
                    # it flash on their terminal ~2x per request. Per-chunk,
                    # not line-buffered: the console tee must stay live for
                    # tqdm's \r-framed redraws, which _emit()'s line treatment
                    # deliberately does not apply to (spec 9.4).
                    console_chunk = chunk.replace(drain_bytes, b"")
                if console_chunk:
                    try:
                        os.write(saved_out, console_chunk)  # RAW: the console
                    except OSError:             # keeps its animation/colour
                        pass                     # console already gone
                buf += chunk
                *lines, buf = buf.split(b"\n")
                for raw in lines:
                    _emit_guarded(raw.decode("utf-8", "replace"))
        if buf:                                 # a last line with no newline
            _emit_guarded(buf.decode("utf-8", "replace"))
        sink.close()

    thread = threading.Thread(target=pump, daemon=True, name="vaayu-log-pump")
    thread.start()
    global _pump_active
    _pump_active += 1

    def restore():
        global _pump_active
        _pump_active -= 1
        # Order matters. Restoring fd 1/2 closes the pipe's write ends, which is
        # what lets the pump see EOF -- so JOIN before closing the saved console
        # fds. Closing them first raced the pump onto a dead descriptor and the
        # last lines were lost with an Errno 9 traceback.
        #
        # Flush FIRST, for the same reason in the other direction: `print()` to a
        # non-tty is block-buffered, so a message can still be in Python's buffer
        # here, and after the dup2 it would flush to the console rather than into
        # the log. That is exactly the case a failed startup hits.
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (OSError, ValueError):
                pass                            # already closed or detached
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        thread.join(timeout=5)
        os.close(saved_out)
        os.close(saved_err)
        # The session sink handle is never closed otherwise (I1): only close
        # THIS run's, if it is the one currently cached -- a concurrent
        # capture for a different run_dir must not have its open handle
        # yanked out from under it. Safe after the join above: the pump that
        # could still be writing through it has now stopped.
        if _session_sink["key"] is not None and _session_sink["key"][0] == run_dir:
            _session_close()
            _session_sink["key"] = None

    return restore


def new_run_dir(root) -> Path | None:
    """One directory per server process: `<root>/run-<UTC>/`, with `sessions/`.

    A run is never split across directories and two runs never share one, which
    is what makes "which byte range of server.log was that run?" -- the question
    that cost the 2026-09-03 diagnosis a `grep` and an `awk` -- stop existing.

    Returns None, with a printed warning, if the directory cannot be created --
    a read-only `logs/` root (a read-only container mount, a `logs/` left owned
    by root from an earlier sudo run, a full disk) must not prevent a boot.
    `capture_stdio` already returns a no-op restore on the same OSError for the
    same reason; this used to be the unguarded call in front of that guard.
    """
    root = Path(root)
    stamp = datetime.now(timezone.utc).strftime("run-%Y-%m-%dT%H-%M-%SZ")
    run, n = root / stamp, 0
    while run.exists():                 # two starts inside one second
        n += 1
        run = root / f"{stamp}-{n}"
    try:
        run.mkdir(parents=True)
        (run / "sessions").mkdir()
    except OSError as e:
        print(f"[Vaayu-Server] WARNING: could not create {run} "
              f"({type(e).__name__}: {e}). Logging is OFF for this run -- "
              f"the server still boots.")
        return None
    _point_latest(root, run)
    return run


def _point_latest(root: Path, run: Path) -> None:
    """Repoint `<root>/latest` at `run`, atomically, with a RELATIVE target.

    Relative because this directory gets zipped and mailed: an absolute target
    would point at the reporter's disk. Atomic because `tail -f logs/latest/...`
    must never observe the link missing.

    A failure here is not fatal -- the run directory is the artifact; the
    symlink is a convenience for the person watching the console.
    """
    link, tmp = root / "latest", root / ".latest.tmp"
    try:
        if tmp.is_symlink() or tmp.exists():
            tmp.unlink()
        os.symlink(run.name, tmp)
        os.replace(tmp, link)
    except OSError as e:
        print(f"[Vaayu-Server] WARNING: could not point {link} at {run.name} "
              f"({type(e).__name__}: {e}). The run directory itself is fine; "
              f"use it directly instead of logs/latest.")
