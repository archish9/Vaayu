"""Logs on disk: one rotating server log, one file per session.

Two capture problems, not one. Python `print()` goes through sys.stdout, but
vaayu_rust logs with `eprintln!` straight to fd 2 (vaayu_rust/src/lib.rs:72) --
replacing sys.stderr in Python never sees it, and the io_uring lines are exactly
what the disk-streaming path is debugged with. So the capture is at fd level.

`session_id` arrives from an HTTP body, so it is untrusted input that becomes a
FILENAME. That is the sharpest edge in this file.
"""
import re
import subprocess
from datetime import datetime, timezone
import sys
from pathlib import Path

import pytest

from vaayu.server.logs import (UNNAMED, format_line, sanitize_session,
                               session_event,
                               session_log_path)


# ── session_id -> filename ───────────────────────────────────────────────────

def test_an_ordinary_id_is_used_as_is():
    assert sanitize_session("agent-7-turn-3") == "agent-7-turn-3"


def test_an_unnamed_request_gets_one_shared_file():
    assert sanitize_session(None) == UNNAMED
    assert sanitize_session("") == UNNAMED


def test_path_traversal_cannot_escape_the_log_directory(tmp_path):
    evil = "../../../../etc/cron.d/pwned"
    safe = sanitize_session(evil)
    assert "/" not in safe and ".." not in safe
    path = session_log_path(tmp_path, evil)
    assert tmp_path in path.parents, f"{path} escaped {tmp_path}"


def test_separators_and_nul_are_stripped():
    for hostile in ("a/b", "a\\b", "a\x00b", "/etc/passwd", "."):
        safe = sanitize_session(hostile)
        assert "/" not in safe and "\\" not in safe and "\x00" not in safe
        assert safe not in (".", "..")


def test_two_different_hostile_ids_do_not_collide():
    # Stripping unsafe characters alone would map ../a and ..\a onto one file,
    # silently interleaving two sessions' logs.
    assert sanitize_session("../../a") != sanitize_session("..\\..\\a")


def test_a_very_long_id_is_bounded_but_still_distinct():
    a, b = sanitize_session("x" * 500), sanitize_session("x" * 499)
    assert len(a) <= 120 and a != b


def test_unicode_survives_without_becoming_a_path():
    safe = sanitize_session("agent-café-7")
    assert "/" not in safe and safe


# ── writing ──────────────────────────────────────────────────────────────────

def test_an_event_lands_in_that_session_file(tmp_path):
    session_event(tmp_path, "agent-7", "REQ", prompt=44, cap=8148)
    text = session_log_path(tmp_path, "agent-7").read_text()
    assert "REQ" in text and "prompt=44" in text and "cap=8148" in text


def test_events_append_rather_than_truncate(tmp_path):
    session_event(tmp_path, "agent-7", "REQ", prompt=44)
    session_event(tmp_path, "agent-7", "DONE", tokens=996)
    text = session_log_path(tmp_path, "agent-7").read_text()
    assert "REQ" in text and "DONE" in text


def test_two_sessions_do_not_share_a_file(tmp_path):
    session_event(tmp_path, "a", "REQ", prompt=1)
    session_event(tmp_path, "b", "REQ", prompt=2)
    assert "prompt=2" not in session_log_path(tmp_path, "a").read_text()


def test_every_line_is_timestamped(tmp_path):
    session_event(tmp_path, "a", "REQ", prompt=1)
    first = session_log_path(tmp_path, "a").read_text().splitlines()[0]
    assert first[:4].isdigit(), f"expected an ISO date, got {first!r}"


def test_logging_never_raises_into_the_request_path(tmp_path):
    # A full disk or a read-only mount must not turn into a 500 on generation.
    unwritable = tmp_path / "nope"
    unwritable.write_text("i am a file, not a directory")
    session_event(unwritable, "a", "REQ", prompt=1)      # must not raise


# ── fd-level capture (subprocess: it rewires fd 1 and 2) ─────────────────────

CAPTURE_SCRIPT = """
import os, sys
sys.path.insert(0, {repo!r})
from vaayu.server.logs import capture_stdio
restore = capture_stdio({path!r})
print("python-stdout-line")
os.write(2, b"[vaayu_rust] fd2-line\\n")      # what eprintln! does
sys.stdout.flush()
restore()
print("after-restore-goes-to-terminal")
"""


def test_fd_level_capture_gets_python_and_raw_fd_writes(tmp_path):
    log = tmp_path / "server.log"
    out = subprocess.run(
        [sys.executable, "-c", CAPTURE_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]), path=str(log))],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    written = log.read_text()
    assert "python-stdout-line" in written
    assert "[vaayu_rust] fd2-line" in written, (
        "a Python-level tee misses raw fd writes -- that is the whole point")
    assert "after-restore-goes-to-terminal" not in written, "restore() must detach"


def test_capture_still_reaches_the_terminal(tmp_path):
    log = tmp_path / "server.log"
    out = subprocess.run(
        [sys.executable, "-c", CAPTURE_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]), path=str(log))],
        capture_output=True, text=True, timeout=60)
    assert "python-stdout-line" in out.stdout, (
        "capturing must not blind the console you are watching")


# ── wiring ───────────────────────────────────────────────────────────────────

def test_the_defaults_are_a_logs_dir_with_capture_on():
    from vaayu.server.app import ServerConfig
    cfg = ServerConfig(model_path="/x")
    assert cfg.log_dir == "logs"
    assert cfg.capture_stdio is True


def test_a_request_writes_req_and_done_for_its_session(tmp_path):
    import asyncio

    import torch

    from vaayu.server.engine import EngineHandle
    from vaayu.server.schemas import ChatCompletionRequest
    from .test_server_engine import FakeModel

    class M(FakeModel):
        def __init__(self):
            super().__init__()
            self.tokenizer.decode = lambda ids, **k: "x" * len(ids)
            self.config = type("C", (), {"eos_token_id": 2})()

        def generate(self, **kw):
            return torch.cat([kw["input_ids"], torch.tensor([[7, 7, 7]])], dim=1)

    e = EngineHandle(M(), log_dir=tmp_path)
    req = ChatCompletionRequest(model="v", session_id="agent-7", max_tokens=16,
                                messages=[{"role": "user", "content": "hi"}])
    asyncio.run(e.generate(req))

    text = session_log_path(tmp_path, "agent-7").read_text()
    assert "REQ" in text and "DONE" in text
    assert "tokens=3" in text, text
    assert "finish=" in text and "wall=" in text


def test_an_unnamed_request_is_logged_under_the_shared_file(tmp_path):
    import asyncio

    import torch

    from vaayu.server.engine import EngineHandle
    from vaayu.server.schemas import ChatCompletionRequest
    from .test_server_engine import FakeModel

    class M(FakeModel):
        def __init__(self):
            super().__init__()
            self.tokenizer.decode = lambda ids, **k: "x"
            self.config = type("C", (), {"eos_token_id": 2})()

        def generate(self, **kw):
            return torch.cat([kw["input_ids"], torch.tensor([[7]])], dim=1)

    e = EngineHandle(M(), log_dir=tmp_path)
    asyncio.run(e.generate(ChatCompletionRequest(
        model="v", max_tokens=8, messages=[{"role": "user", "content": "hi"}])))
    assert session_log_path(tmp_path, None).exists()


def test_no_log_dir_means_no_files_and_no_errors(tmp_path):
    import asyncio

    import torch

    from vaayu.server.engine import EngineHandle
    from vaayu.server.schemas import ChatCompletionRequest
    from .test_server_engine import FakeModel

    class M(FakeModel):
        def __init__(self):
            super().__init__()
            self.tokenizer.decode = lambda ids, **k: "x"
            self.config = type("C", (), {"eos_token_id": 2})()

        def generate(self, **kw):
            return torch.cat([kw["input_ids"], torch.tensor([[7]])], dim=1)

    e = EngineHandle(M())                       # library default: no logging
    asyncio.run(e.generate(ChatCompletionRequest(
        model="v", max_tokens=8, messages=[{"role": "user", "content": "hi"}])))
    assert not list(tmp_path.iterdir())


# `print()` to a non-tty is block-buffered, so a message can still be sitting in
# Python's buffer when restore() detaches -- and then it flushes to the console
# the dup2 just restored, never reaching the log. That is the failure mode on a
# server started with its output redirected to a file, which is how this one is
# meant to be run (B10 Fix 2).
BUFFERED_SCRIPT = """
import os, sys
sys.path.insert(0, {repo!r})
from vaayu.server.logs import capture_stdio
restore = capture_stdio({path!r})
print("buffered-before-restore")          # deliberately NOT flushed
restore()
"""


def test_restore_flushes_python_buffered_output_into_the_log(tmp_path):
    log = tmp_path / "server.log"
    out = subprocess.run(
        [sys.executable, "-c", BUFFERED_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]), path=str(log))],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "buffered-before-restore" in log.read_text(), (
        "restore() detached before flushing, so the message went to the console "
        "instead of the log")


# ── run directories ──────────────────────────────────────────────────────────

def test_a_run_directory_is_created_with_a_sessions_subdir(tmp_path):
    from vaayu.server.logs import new_run_dir
    run = new_run_dir(tmp_path)
    assert run.is_dir() and run.name.startswith("run-")
    assert (run / "sessions").is_dir()
    assert run.parent == tmp_path


def test_two_starts_get_two_directories(tmp_path):
    from vaayu.server.logs import new_run_dir
    a, b = new_run_dir(tmp_path), new_run_dir(tmp_path)
    assert a != b, "a second start must not append to the first run's files"


def test_latest_points_at_the_newest_run(tmp_path):
    from vaayu.server.logs import new_run_dir
    new_run_dir(tmp_path)
    b = new_run_dir(tmp_path)
    link = tmp_path / "latest"
    assert link.is_symlink() and link.resolve() == b.resolve()


def test_latest_is_a_relative_link_so_the_bundle_survives_being_moved(tmp_path):
    # The whole point is that a user zips this directory and mails it. An
    # absolute target would resolve to the maintainer's disk, or to nothing.
    import os
    from vaayu.server.logs import new_run_dir
    run = new_run_dir(tmp_path)
    assert os.readlink(tmp_path / "latest") == run.name


def test_an_unwritable_root_returns_none_instead_of_raising(tmp_path, capsys):
    # C1: a read-only `logs/` root (a read-only container mount, a `logs/`
    # left owned by root from an earlier sudo run, a full disk) must not
    # prevent a boot -- `mkdir` used to be unguarded here, inverting the
    # capture_stdio no-op-on-OSError guarantee logging depends on elsewhere.
    from vaayu.server.logs import new_run_dir
    unwritable = tmp_path / "readonly"
    unwritable.mkdir()
    unwritable.chmod(0o555)
    try:
        run = new_run_dir(unwritable)             # must not raise
        assert run is None
        assert "WARNING" in capsys.readouterr().out
    finally:
        unwritable.chmod(0o755)                    # let tmp_path clean up


def test_a_readonly_log_root_still_boots_the_server(tmp_path):
    # Full boot path (C1): app.py must skip capture_stdio and env.json, not
    # just tolerate new_run_dir() returning None in isolation.
    from fastapi.testclient import TestClient

    from vaayu.server.app import ServerConfig, create_app

    from .test_server_app import FakeEngine

    unwritable = tmp_path / "readonly"
    unwritable.mkdir()
    unwritable.chmod(0o555)
    try:
        cfg = ServerConfig(model_path="/ckpt", log_dir=str(unwritable))
        app = create_app(cfg, engine=FakeEngine())
        with TestClient(app) as client:            # runs lifespan; must not raise
            assert app.state.run_dir is None
            assert client.get("/health").status_code == 200
    finally:
        unwritable.chmod(0o755)


def test_a_failed_symlink_does_not_stop_the_run(tmp_path, monkeypatch, capsys):
    import os
    from vaayu.server import logs
    monkeypatch.setattr(os, "symlink",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("nope")))
    run = logs.new_run_dir(tmp_path)             # must not raise
    assert run.is_dir()
    assert "WARNING" in capsys.readouterr().out


# ── line treatment ───────────────────────────────────────────────────────────

def test_every_line_gets_a_timestamp_and_a_session_field():
    from vaayu.server.logs import format_line
    out = format_line("hello", session=None, stamp="2026-09-03T17:03:11.000Z")
    assert out == "2026-09-03T17:03:11.000Z session=- hello\n"


def test_a_named_session_is_recorded_on_the_line():
    from vaayu.server.logs import format_line
    out = format_line("hello", session="agent-7", stamp="S")
    assert out == "S session=agent-7 hello\n"


def test_tqdm_redraws_collapse_to_the_final_frame():
    # A prefill emits hundreds of \r-framed progress redraws. Kept raw they
    # collapse into one unreadable megaline in any editor.
    from vaayu.server.logs import format_line
    raw = "layers  1%|  | 1/94\rlayers 50%|##| 47/94\rlayers 100%|####| 94/94"
    out = format_line(raw, stamp="S")
    assert "94/94" in out
    assert "1/94" not in out and "47/94" not in out
    assert out.count("\n") == 1


def test_ansi_colour_is_stripped():
    from vaayu.server.logs import format_line
    out = format_line("\x1b[31mred\x1b[0m", stamp="S")
    assert out == "S session=- red\n"
    assert "\x1b" not in out


def test_a_line_that_is_empty_after_treatment_is_dropped():
    from vaayu.server.logs import format_line
    assert format_line("\r", stamp="S") == ""
    assert format_line("   ", stamp="S") == ""


def test_a_real_timestamp_is_iso8601_utc():
    from vaayu.server.logs import format_line
    out = format_line("x")
    stamp = out.split(" ", 1)[0]
    assert stamp.endswith("Z") and stamp[4] == "-" and stamp[10] == "T"


CAPTURE_SCRIPT_TQDM = """
import os, sys
sys.path.insert(0, {repo!r})
from vaayu.server.logs import capture_stdio
restore = capture_stdio({path!r})
sys.stdout.write("frame 1/3\\rframe 2/3\\rframe 3/3\\n")
sys.stdout.flush()
restore()
"""


def test_the_file_is_treated_but_the_console_is_not(tmp_path):
    import subprocess, sys
    from pathlib import Path
    log = tmp_path / "server.log"
    out = subprocess.run(
        [sys.executable, "-c", CAPTURE_SCRIPT_TQDM.format(
            repo=str(Path(__file__).resolve().parents[1]), path=str(log))],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    written = log.read_text()
    assert "frame 3/3" in written and "frame 1/3" not in written, written
    assert written.splitlines()[0][:4].isdigit(), "file lines must be stamped"
    # The console keeps its live animation: a user watching the server must not
    # have their terminal degraded to buy a readable log file.
    assert "frame 1/3" in out.stdout, "the console tee must stay raw"


# ── the current-session marker ───────────────────────────────────────────────

def test_the_marker_starts_clear_and_round_trips():
    from vaayu.server import logs
    logs.clear_current_session()
    assert logs.current_session() is None
    logs.set_current_session("agent-7")
    assert logs.current_session() == "agent-7"
    logs.clear_current_session()
    assert logs.current_session() is None


def test_the_marker_sanitizes_like_a_filename_does():
    from vaayu.server import logs
    logs.clear_current_session()
    logs.set_current_session("../../etc/passwd")
    marker = logs.current_session()
    assert "/" not in marker and ".." not in marker
    logs.clear_current_session()


def test_a_second_overlapping_session_warns_and_degrades_but_never_raises(capsys):
    # This is the batched-decode (Feature B, N>1) tripwire. It must be visible
    # and it must NOT take a live request down: logging never raises on the
    # generation path.
    from vaayu.server import logs
    logs.clear_current_session()
    logs.set_current_session("a")
    logs.set_current_session("b")                 # must not raise
    assert logs.current_session() == "*", "ambiguous attribution must not guess"
    assert "WARNING" in capsys.readouterr().out
    logs.clear_current_session()


def test_the_overlap_warning_is_printed_once_not_per_line(capsys):
    from vaayu.server import logs
    logs.clear_current_session()
    logs._overlap_warned = False
    logs.set_current_session("a")
    logs.set_current_session("b")
    capsys.readouterr()
    logs.set_current_session("c")
    assert "WARNING" not in capsys.readouterr().out
    logs.clear_current_session()


DUAL_WRITE_SCRIPT = """
import sys
sys.path.insert(0, {repo!r})
from vaayu.server.logs import capture_stdio, set_current_session, clear_current_session
restore = capture_stdio({path!r})
print("startup-line")
set_current_session("agent-a")
print("line-for-a")
clear_current_session()
set_current_session("agent-b")
print("line-for-b")
clear_current_session()
print("teardown-line")
sys.stdout.flush()
restore()
"""


def test_each_session_file_holds_only_its_own_lines(tmp_path):
    import subprocess, sys
    from pathlib import Path
    from vaayu.server.logs import session_log_path
    run = tmp_path
    (run / "sessions").mkdir()
    out = subprocess.run(
        [sys.executable, "-c", DUAL_WRITE_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]),
            path=str(run / "server.log"))],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    a = session_log_path(run, "agent-a").read_text()
    b = session_log_path(run, "agent-b").read_text()
    assert "line-for-a" in a and "line-for-b" not in a, a
    assert "line-for-b" in b and "line-for-a" not in b, b


def test_idle_lines_go_to_the_server_log_only(tmp_path):
    import subprocess, sys
    from pathlib import Path
    from vaayu.server.logs import session_log_path
    run = tmp_path
    (run / "sessions").mkdir()
    subprocess.run(
        [sys.executable, "-c", DUAL_WRITE_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]),
            path=str(run / "server.log"))],
        capture_output=True, text=True, timeout=60)
    server = (run / "server.log").read_text()
    assert "startup-line" in server and "teardown-line" in server
    assert "session=-" in server
    a = session_log_path(run, "agent-a").read_text()
    assert "startup-line" not in a and "teardown-line" not in a


def test_the_session_line_carries_the_session_in_the_server_log_too(tmp_path):
    import subprocess, sys
    from pathlib import Path
    run = tmp_path
    (run / "sessions").mkdir()
    subprocess.run(
        [sys.executable, "-c", DUAL_WRITE_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]),
            path=str(run / "server.log"))],
        capture_output=True, text=True, timeout=60)
    for line in (run / "server.log").read_text().splitlines():
        if "line-for-a" in line:
            assert "session=agent-a" in line, line
            break
    else:
        raise AssertionError("line-for-a never reached server.log")


TWO_RUNS_SAME_SESSION_SCRIPT = """
import sys
sys.path.insert(0, {repo!r})
from vaayu.server.logs import capture_stdio, set_current_session, clear_current_session
restore1 = capture_stdio({path1!r})
set_current_session("agent-7")
print("line-for-run-a")
clear_current_session()
restore1()
restore2 = capture_stdio({path2!r})
set_current_session("agent-7")
print("line-for-run-b")
clear_current_session()
restore2()
"""


def test_two_runs_with_the_same_session_id_get_separate_files(tmp_path):
    # I1: _session_sink used to be keyed on session id alone, so a second
    # capture_stdio() in the SAME process (create_app() called twice, which
    # every TestClient test that reuses a session id does) appended run B's
    # lines onto run A's sessions/agent-7.log and never created run B's own
    # file -- breaking the promise that a run directory is self-contained.
    import subprocess, sys
    from pathlib import Path
    from vaayu.server.logs import session_log_path
    run_a, run_b = tmp_path / "run-a", tmp_path / "run-b"
    (run_a / "sessions").mkdir(parents=True)
    (run_b / "sessions").mkdir(parents=True)
    out = subprocess.run(
        [sys.executable, "-c", TWO_RUNS_SAME_SESSION_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]),
            path1=str(run_a / "server.log"), path2=str(run_b / "server.log"))],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    a_path = session_log_path(run_a, "agent-7")
    b_path = session_log_path(run_b, "agent-7")
    assert a_path.exists(), "run A's own session file must exist"
    assert b_path.exists(), "run B's own session file must be created, not skipped"
    a = a_path.read_text()
    b = b_path.read_text()
    assert "line-for-run-a" in a and "line-for-run-b" not in a, a
    assert "line-for-run-b" in b and "line-for-run-a" not in b, b


ROTATE_SESSION_SCRIPT = """
import sys
sys.path.insert(0, {repo!r})
from vaayu.server.logs import capture_stdio, set_current_session, clear_current_session
restore = capture_stdio({path!r}, rotate_mb=0)
set_current_session("agent-7")
print("first line")
print("second line")
clear_current_session()
sys.stdout.flush()
restore()
"""


def test_session_logs_rotate_at_the_configured_size(tmp_path):
    # I4: sessions/<id>.log had no cap at all, and since these files now
    # carry the whole process stream (not just lifecycle events) they are
    # near-duplicates of server.log -- apply the same rotate_mb boundary.
    import subprocess, sys
    from pathlib import Path
    from vaayu.server.logs import session_log_path
    run = tmp_path
    (run / "sessions").mkdir()
    out = subprocess.run(
        [sys.executable, "-c", ROTATE_SESSION_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]),
            path=str(run / "server.log"))],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    session_path = session_log_path(run, "agent-7")
    assert session_path.with_suffix(".log.1").exists(), (
        "session logs must rotate the same way server.log does")


# ── the drain barrier ────────────────────────────────────────────────────────

BOUNDARY_SCRIPT = """
import sys
sys.path.insert(0, {repo!r})
from vaayu.server.logs import capture_stdio, set_current_session, clear_current_session
restore = capture_stdio({path!r})
set_current_session("agent-a")
print("line-for-a")
clear_current_session()
set_current_session("agent-b")
print("line-for-b")
clear_current_session()
restore()
"""


def test_a_line_is_not_misattributed_across_a_marker_switch_with_no_pacing(tmp_path):
    # No sleeps, no explicit flush -- this is the exact boundary drain() exists
    # for. _emit() reads the marker when a line is DRAINED from the pipe, not
    # when it was written, so without a barrier inside set_current_session()
    # the pump is not guaranteed to have read "line-for-a" before the marker
    # moves to "agent-b". The failure mode is not merely losing the line --
    # it is landing in the WRONG session's file (see Finding 1, T3 review
    # round 1): a real request in the fan-out workload this engine exists for
    # would see session B's trailing lines poisoned with session A's output.
    import subprocess, sys
    from pathlib import Path
    from vaayu.server.logs import session_log_path
    run = tmp_path
    (run / "sessions").mkdir()
    out = subprocess.run(
        [sys.executable, "-c", BOUNDARY_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]),
            path=str(run / "server.log"))],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    a = session_log_path(run, "agent-a").read_text()
    b = session_log_path(run, "agent-b").read_text()
    assert "line-for-a" in a, a
    assert "line-for-a" not in b, b
    assert "line-for-b" not in a, a


PARTIAL_LINE_SCRIPT = """
import sys, time
sys.path.insert(0, {repo!r})
from vaayu.server.logs import capture_stdio, drain
restore = capture_stdio({path!r})
sys.stdout.write("progress 42%")      # deliberately no trailing newline
sys.stdout.flush()
t0 = time.monotonic()
ok = drain(timeout=1.5)
elapsed = time.monotonic() - t0
with open({result!r}, "w") as f:
    f.write(f"{{ok}} {{elapsed}}")
restore()
"""


def test_drain_fires_even_with_a_partial_line_ahead_of_it(tmp_path):
    # C2 (A): a writer with no trailing newline made `raw` equal
    # "progress 42%\\x00__vaayu_drain__\\x00", which the old equality check
    # against the bare token never matched: drain() burned the full timeout
    # AND the marker moved anyway -- the exact bug the barrier exists to
    # prevent. Substring matching must fire, and the real text must still
    # reach the log rather than being swallowed with the sentinel.
    log = tmp_path / "server.log"
    result_file = tmp_path / "result.txt"
    out = subprocess.run(
        [sys.executable, "-c", PARTIAL_LINE_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]),
            path=str(log), result=str(result_file))],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    ok, elapsed = result_file.read_text().split()
    assert ok == "True", "the sentinel must be recognised despite the partial line"
    assert float(elapsed) < 1.0, f"drain() burned the timeout: {elapsed}s"
    written = log.read_text()
    assert "progress 42%" in written, "real text sharing the line must still be logged"
    assert "__vaayu_drain__" not in written, "the sentinel must never land in server.log"


REDIRECT_STDOUT_SCRIPT = """
import io, sys, time
sys.path.insert(0, {repo!r})
from vaayu.server.logs import capture_stdio, drain
restore = capture_stdio({path!r})
sys.stdout = io.StringIO()   # Jupyter/ipykernel, redirect_stdout, capsys, ...
t0 = time.monotonic()
ok = drain(timeout=1.5)
elapsed = time.monotonic() - t0
with open({result!r}, "w") as f:
    f.write(f"{{ok}} {{elapsed}}")
sys.stdout = sys.__stdout__
restore()
"""


def test_drain_still_works_when_sys_stdout_is_rebound(tmp_path):
    # C2 (B): print()-based drain() went through sys.stdout, which any
    # embedder rebinding it (Jupyter/ipykernel, contextlib.redirect_stdout,
    # pytest's capsys) sends somewhere that is not fd 1 -- the token never
    # reached the pipe, burning ~4s per request with the barrier silently
    # gone. os.write(1, ...) talks to the real fd regardless of what sys.stdout
    # currently points at.
    log = tmp_path / "server.log"
    result_file = tmp_path / "result.txt"
    out = subprocess.run(
        [sys.executable, "-c", REDIRECT_STDOUT_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]),
            path=str(log), result=str(result_file))],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    ok, elapsed = result_file.read_text().split()
    assert ok == "True", "drain() must still see the sentinel via the real fd"
    assert float(elapsed) < 1.0, f"drain() burned the timeout: {elapsed}s"


DRAIN_ONLY_SCRIPT = """
import sys
sys.path.insert(0, {repo!r})
from vaayu.server.logs import capture_stdio, drain
restore = capture_stdio({path!r})
drain(timeout=1.5)
restore()
"""


def test_the_drain_sentinel_never_reaches_the_console(tmp_path):
    # Fold-in: the sentinel used to be teed raw to the operator's terminal
    # ~2x per request. pump() must strip it before the raw console tee.
    log = tmp_path / "server.log"
    out = subprocess.run(
        [sys.executable, "-c", DRAIN_ONLY_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]), path=str(log))],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "__vaayu_drain__" not in out.stdout, (
        "the sentinel must be stripped from the console tee, not flashed at "
        "the operator")


def test_a_nested_capture_does_not_disable_drain_for_the_outer_pump(tmp_path):
    # I2: _pump_active used to be a bool, so a nested capture_stdio() (an
    # embedder wrapping this process, or a second create_app() call while the
    # first is still live) had its INNER restore() set the single global to
    # False while the OUTER pump was still running -- drain() then returned
    # True immediately and silently for the rest of the process's life, with
    # no warning and no symptom until attribution went wrong in a bundle.
    from vaayu.server import logs
    outer_log = tmp_path / "outer.log"
    inner_log = tmp_path / "inner.log"
    restore_outer = logs.capture_stdio(outer_log)
    try:
        before = logs._pump_active
        restore_inner = logs.capture_stdio(inner_log)
        assert logs._pump_active == before + 1
        restore_inner()
        assert logs._pump_active == before, (
            "the counter must drop back to what it was before nesting, not to 0")
        # The outer pump is still running -- drain() must still see it, fast.
        import time
        t0 = time.monotonic()
        assert logs.drain(timeout=1.5) is True
        assert time.monotonic() - t0 < 1.0, "drain() should not have burned the timeout"
    finally:
        restore_outer()


def test_drain_returns_promptly_when_no_pump_is_active():
    # Every in-process test in this file (as opposed to the subprocess
    # scripts above) never calls capture_stdio, so _pump_active is False
    # here. Writing the drain token to fd 1 in that state would print
    # garbage to the real console and then block for the whole timeout --
    # drain() must recognise "no pump" and return immediately instead.
    import time
    from vaayu.server import logs
    logs._pump_active = False
    t0 = time.monotonic()
    assert logs.drain() is True
    assert time.monotonic() - t0 < 0.1, "drain() waited despite no pump being active"


def test_the_engine_marks_and_clears_the_session_around_a_generation(tmp_path):
    import asyncio

    import torch

    from vaayu.server import logs
    from vaayu.server.engine import EngineHandle
    from .test_server_engine import FakeModel

    seen = []

    class M(FakeModel):
        def __init__(self):
            super().__init__()
            self.tokenizer.decode = lambda ids, **k: "x"
            self.config = type("C", (), {"eos_token_id": 2})()

        def generate(self, **kw):
            seen.append(logs.current_session())
            return torch.cat([kw["input_ids"], torch.tensor([[7]])], dim=1)

    logs.clear_current_session()
    e = EngineHandle(M(), log_dir=tmp_path)

    async def run():
        from vaayu.server.schemas import ChatCompletionRequest
        req = ChatCompletionRequest(model="v", session_id="agent-9", max_tokens=4,
                                    messages=[{"role": "user", "content": "hi"}])
        async with e.slot(req.session_key):
            await e.generate(req)

    asyncio.run(run())
    assert seen == ["agent-9"], seen
    assert logs.current_session() is None, "the marker must be cleared on exit"


def test_the_marker_is_cleared_even_when_generation_raises(tmp_path):
    import asyncio

    import pytest as _pytest

    from vaayu.server import logs
    from vaayu.server.engine import EngineHandle
    from .test_server_engine import FakeModel

    logs.clear_current_session()
    e = EngineHandle(FakeModel(), log_dir=tmp_path)

    async def run():
        async with e.slot("agent-9"):
            raise RuntimeError("boom")

    with _pytest.raises(RuntimeError):
        asyncio.run(run())
    assert logs.current_session() is None, (
        "a marker left set would attribute the NEXT request's startup lines, "
        "and every idle line after it, to a session that already ended")


# ── warning capture ──────────────────────────────────────────────────────────

def test_warning_lines_are_collected_for_env_json():
    from vaayu.server import logs
    logs._warnings.clear()
    logs.note_if_warning("2026-01-01T00:00:00.000Z session=- "
                         "[Vaayu-NVMe] WARNING: APST is active\n")
    logs.note_if_warning("2026-01-01T00:00:00.000Z session=- ordinary line\n")
    assert logs.collected_warnings() == ["[Vaayu-NVMe] WARNING: APST is active"]


def test_rust_warnings_are_collected_too():
    # eprintln! from vaayu_rust reaches fd 2 directly; no Python-level hook can
    # see it, which is why this is harvested at the pump rather than plumbed
    # from the print sites.
    from vaayu.server import logs
    logs._warnings.clear()
    logs.note_if_warning("S session=- [vaayu_rust] WARNING: ring pool "
                         "fell back to pread\n")
    assert len(logs.collected_warnings()) == 1


def test_title_case_warning_is_collected_too():
    # I7: auto_model.py's APST warning -- the box's own live hardware tax --
    # prints "[Vaayu Warning]" (title case), which the old all-caps "WARNING"
    # match never caught, regardless of the drain race fix.
    from vaayu.server import logs
    logs._warnings.clear()
    logs.note_if_warning("S session=- [Vaayu Warning] APST is active\n")
    assert logs.collected_warnings() == ["[Vaayu Warning] APST is active"]


def test_the_warning_buffer_is_bounded():
    # I7: the cap drops the NEWEST past the limit, not the oldest. Startup
    # warnings (APST, foreign-GPU) are the oldest lines in the buffer and are
    # exactly the ones a maintainer needs -- dropping the oldest under a noisy
    # load evicted precisely those. This inverts the pre-I7 contract on
    # purpose; see logs.note_if_warning.
    from vaayu.server import logs
    logs._warnings.clear()
    for i in range(1000):
        logs.note_if_warning(f"S session=- WARNING: {i}\n")
    got = logs.collected_warnings()
    assert len(got) <= logs._WARNING_LIMIT
    assert got[0].endswith(": 0"), "the buffer must keep the OLDEST warnings"


def test_duplicate_warnings_are_not_repeated():
    # A warning printed once per layer would otherwise fill the buffer and
    # push the startup warnings -- the ones that matter -- out of it.
    from vaayu.server import logs
    logs._warnings.clear()
    for _ in range(10):
        logs.note_if_warning("S session=- WARNING: same thing\n")
    assert logs.collected_warnings() == ["WARNING: same thing"]


RACE_SCRIPT = """
import sys
sys.path.insert(0, {repo!r})
from vaayu.server.logs import capture_stdio, collected_warnings
restore = capture_stdio({log!r})
print("[Vaayu-NVMe] WARNING: race test line")
sys.stdout.flush()
immediate = collected_warnings()
with open({result!r}, "w") as f:
    f.write(repr(immediate))
restore()
"""


def test_a_just_printed_warning_is_visible_with_no_sleep(tmp_path):
    # The same race Task 3 solved for the session marker: a warning printed at
    # the very end of the load travels to the pump thread asynchronously
    # through a pipe, and collected_warnings() must not read _warnings before
    # the pump has drained that line. No sleep here on purpose -- a fixed
    # sleep would make this test slow AND still flaky; the fix is a barrier,
    # not a delay.
    log = tmp_path / "server.log"
    result_file = tmp_path / "result.txt"
    out = subprocess.run(
        [sys.executable, "-c", RACE_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]),
            log=str(log), result=str(result_file))],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    immediate = result_file.read_text()
    assert "race test line" in immediate, (
        "collected_warnings() must see a just-printed WARNING immediately, "
        "with no sleep -- without draining the pump first this is a race "
        f"(got {immediate!r}); see logs.drain()")


def test_session_event_warns_once_on_oserror(tmp_path, capsys, monkeypatch):
    """Audit item 12: a read-only logs/ used to yield an empty sessions/ with
    no hint why. The guard STAYS -- logging must never raise on the generation
    path -- but the first failure now says so."""
    from vaayu.server import logs

    monkeypatch.setattr(logs, "_session_event_warned", False)

    def boom(*a, **kw):
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(logs.Path, "mkdir", boom)

    logs.session_event(tmp_path, "s", "REQ", prompt=3)
    first = capsys.readouterr().out
    assert "session log" in first.lower()
    assert str(tmp_path) in first
    assert "30" in first or "Read-only" in first

    logs.session_event(tmp_path, "s", "DONE", tokens=1)
    assert capsys.readouterr().out == ""     # once per process, not per line


def test_session_event_still_never_raises(tmp_path, monkeypatch):
    from vaayu.server import logs

    # Same reset as the sibling test above: the warn-once latch is module
    # level, so tripping it here without restoring it silently disarms every
    # later test of that warning in the same process.
    monkeypatch.setattr(logs, "_session_event_warned", False)

    def boom(*a, **kw):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(logs.Path, "mkdir", boom)
    logs.session_event(tmp_path, "s", "REQ", prompt=3)      # must not raise
    logs.session_event(tmp_path, "s", "DONE", tokens=1)     # nor the second time


def test_a_default_config_does_not_write_run_dirs_into_the_repo():
    # The suite must not litter the repo's own logs/ root: those dirs dilute
    # the real runs this whole logging body of work exists to make trustworthy,
    # and `latest` ends up pointing at whichever test ran last. The redirect is
    # an autouse fixture in conftest.py; this is what stops it being deleted.
    from fastapi.testclient import TestClient

    from vaayu.server.app import ServerConfig, create_app

    from .test_server_app import FakeEngine

    repo_logs = Path(__file__).resolve().parents[1] / "logs"
    before = set(repo_logs.glob("run-*"))
    app = create_app(ServerConfig(model_path="/ckpt"), engine=FakeEngine())
    with TestClient(app):
        pass
    assert set(repo_logs.glob("run-*")) == before
    # ... by logging somewhere else, NOT by turning logging off -- a fixture
    # that returned None here would hide every bug in the run-dir path.
    assert app.state.run_dir is not None


def test_session_event_stamps_utc_in_the_pump_format(tmp_path):
    # One file, two writers: a REQ line and a pump line sat 5.5 h apart in
    # text because this one used naive local time (RUN-E-STALL).
    session_event(tmp_path, "s", "REQ", prompt=3)
    line = (tmp_path / "sessions" / "s.log").read_text()
    stamp = line.split()[0]
    assert stamp.endswith("Z")
    parsed = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%S.%fZ")
    assert abs((parsed - datetime.now(timezone.utc).replace(tzinfo=None)).total_seconds()) < 60


def test_a_session_log_uses_one_stamp_format_for_both_writers(tmp_path):
    session_event(tmp_path, "s", "REQ", prompt=3)
    pumped = format_line("hello", session="s")
    assert re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z ", pumped)
    first = (tmp_path / "sessions" / "s.log").read_text().split()[0]
    assert re.match(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z$", first)


# ── server.log sink must not die silently (D3 task 2) ────────────────────────
# The sink's logic lives in logs._ServerLogSink so it is driven directly here:
# capture_stdio dup2s fd 1/2, which would hijack pytest's own stdout, so the one
# end-to-end fd test below runs in a subprocess like the other fd-level tests.

def test_a_failing_server_log_write_recovers_on_the_next_line(tmp_path):
    # The sink is reopened after a write raises OSError, so the NEXT line
    # lands instead of the log dying for the life of the process.
    from vaayu.server import logs
    log = tmp_path / "server.log"
    sink = logs._ServerLogSink(log, limit=10 ** 9)
    before = logs.sink_recoveries()
    sink.write(b"before-the-break\n")
    sink.handle.close()                     # a closed handle raises on write
    sink.write(b"lost-line\n")              # must not raise (ValueError, not OSError)
    sink.write(b"after-the-break\n")
    sink.close()
    text = log.read_text()
    assert "before-the-break" in text
    assert "after-the-break" in text
    assert logs.sink_recoveries() == before + 1


def test_a_silently_replaced_server_log_inode_is_noticed(tmp_path):
    # The field symptom: the sink's fd stops pointing at server.log with no
    # error at all. Writes then vanish, so identity -- not errno -- is checked.
    from vaayu.server import logs
    log = tmp_path / "server.log"
    sink = logs._ServerLogSink(log, limit=10 ** 9)
    before = logs.sink_recoveries()
    sink.write(b"first\n")
    log.unlink()                            # the handle now names an unlinked inode
    log.write_text("")                      # a DIFFERENT inode at the same path
    for i in range(logs.LIVENESS_EVERY):    # amortised: not checked per line
        sink.write(f"line-{i}\n".encode())
    sink.close()
    assert "line-" in log.read_text()
    assert logs.sink_recoveries() == before + 1


def test_rotation_rebaselines_identity_so_it_is_not_read_as_theft(tmp_path):
    from vaayu.server import logs
    log = tmp_path / "server.log"
    sink = logs._ServerLogSink(log, limit=100)
    before = logs.sink_recoveries()
    for i in range(logs.LIVENESS_EVERY * 3):
        sink.write(b"x" * 40 + b"\n")       # forces many rotations
    sink.close()
    assert (tmp_path / "server.log.1").exists()
    assert logs.sink_recoveries() == before


def test_a_permanently_unwritable_sink_degrades_to_silence(tmp_path, monkeypatch):
    # Reopen-on-error must not become a retry storm on a read-only logs dir:
    # the pump keeps draining, no raise, and opens stay bounded.
    from vaayu.server import logs
    log = tmp_path / "server.log"
    sink = logs._ServerLogSink(log, limit=10 ** 9)
    sink.handle.close()
    attempts = []

    def refuse(*a, **k):
        attempts.append(a)
        raise OSError("read-only file system")
    monkeypatch.setattr(logs, "open", refuse, raising=False)
    for _ in range(logs.LIVENESS_EVERY - 2):    # stay inside one interval
        sink.write(b"x\n")                       # must never raise
    assert len(attempts) <= logs._MAX_REOPEN_FAILURES


STOLEN_INODE_SCRIPT = """
import sys
from pathlib import Path
sys.path.insert(0, {repo!r})
from vaayu.server import logs
log = Path({path!r})
restore = logs.capture_stdio(log)
print("first")
log.unlink()
log.write_text("")
for i in range(logs.LIVENESS_EVERY + 5):
    print(f"line-{{i}}")
sys.stdout.flush()
restore()
print("recoveries=%d" % logs.sink_recoveries())
"""


def test_fd_level_capture_survives_a_stolen_inode(tmp_path):
    log = tmp_path / "server.log"
    out = subprocess.run(
        [sys.executable, "-c", STOLEN_INODE_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]), path=str(log))],
        capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert "line-" in log.read_text()
    assert "recoveries=1" in out.stdout


def test_a_closed_and_reused_fd_is_noticed_by_the_live_fstat(tmp_path):
    # Reviewer's probe: dup2 another file onto the sink's fd. The path still
    # names the original inode, but the fd no longer does, and nothing raises.
    import os
    from vaayu.server import logs
    log = tmp_path / "server.log"
    other = tmp_path / "other.log"
    sink = logs._ServerLogSink(log, limit=10 ** 9)
    before = logs.sink_recoveries()
    sink.write(b"first\n")
    other_fd = os.open(other, os.O_WRONLY | os.O_CREAT)
    os.dup2(other_fd, sink.handle.fileno())
    os.close(other_fd)
    for i in range(logs.LIVENESS_EVERY * 2):
        sink.write(f"line-{i}\n".encode())
    sink.close()
    assert "line-" in log.read_text()
    assert logs.sink_recoveries() == before + 1


def test_a_recovery_does_not_raise_when_stdout_is_closed(tmp_path, monkeypatch):
    # The one-time warning print must not kill the pump thread.
    import io
    from vaayu.server import logs
    log = tmp_path / "server.log"
    sink = logs._ServerLogSink(log, limit=10 ** 9)
    dead = io.StringIO()
    dead.close()
    monkeypatch.setattr(sys, "stdout", dead)
    monkeypatch.setattr(logs, "_recovery_announced", False)
    sink.handle.close()
    sink.write(b"lost\n")
    sink.write(b"after\n")                  # reopen -> _recovered -> print raises
    sink.close()
    assert "after" in log.read_text()


# A raise inside _emit used to kill the pump thread, and a dead pump is the hang
# class this row exists to end: fd 1/2 still point at a pipe nobody drains, so
# the next writer -- the generation thread printing a token summary -- blocks on
# the full 64 KiB buffer while anything holds the read end, or dies with
# BrokenPipeError once it is dropped. Measured both ways before the guard: the
# reviewer's subprocess left the writer unfinished with 495 B of a 1.3 MB write
# in server.log; this script, with the guard removed, exits rc=120 (stdout
# unflushable). Driven as a subprocess for the same reason the other fd-level
# tests are -- it needs the real pipe, the real pump thread and a write far
# larger than the buffer.
PUMP_SURVIVES_SCRIPT = """
import sys
from pathlib import Path
sys.path.insert(0, {repo!r})
from vaayu.server import logs

seen = {{"n": 0}}
real = logs.note_if_warning


def raise_once(formatted):          # inside _emit, which pump() calls
    seen["n"] += 1
    if seen["n"] == 1:
        raise ValueError("emit exploded")
    return real(formatted)


logs.note_if_warning = raise_once
restore = logs.capture_stdio({path!r})
print("the-line-that-explodes")
line = "x" * 1023
for i in range(1300):               # ~1.3 MB, 20x the pipe buffer
    print(line)
print("LAST-LINE")
sys.stdout.flush()
restore()
sys.stderr.write("WRITER-DONE emit_failures=%d\\n" % logs._emit_failures)
"""


def test_a_raising_emit_cannot_kill_the_pump_or_block_the_writer(tmp_path):
    log = tmp_path / "server.log"
    out = subprocess.run(
        [sys.executable, "-c", PUMP_SURVIVES_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]), path=str(log))],
        capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    # The writer finished: without the guard it blocks on a full pipe forever.
    assert "WRITER-DONE emit_failures=1" in out.stderr
    text = log.read_text()
    # The pump kept draining past the raise, all the way to the last line.
    assert "LAST-LINE" in text
    assert text.count("x" * 1023) == 1300
    # Reported once, on the console fd, not through the pipe the pump drains.
    assert out.stdout.count("could not be emitted") == 1


# Hardening of the once-only failure report: it formats `{e!r}`, and an exception
# whose __repr__ raises must not escape _emit_guarded and kill the pump. Same
# script as above, raising such an exception from inside _emit.
_REPR_RAISES_SCRIPT = PUMP_SURVIVES_SCRIPT.replace(
    'raise ValueError("emit exploded")',
    'raise _BadRepr("emit exploded")').replace(
    "seen = {{", """class _BadRepr(Exception):
    def __repr__(self):
        raise RuntimeError("repr exploded")


seen = {{""", 1)


def test_an_exception_whose_repr_raises_cannot_kill_the_pump(tmp_path):
    assert "_BadRepr" in _REPR_RAISES_SCRIPT
    log = tmp_path / "server.log"
    out = subprocess.run(
        [sys.executable, "-c", _REPR_RAISES_SCRIPT.format(
            repo=str(Path(__file__).resolve().parents[1]), path=str(log))],
        capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert "WRITER-DONE emit_failures=1" in out.stderr
    text = log.read_text()
    assert "LAST-LINE" in text
    assert text.count("x" * 1023) == 1300


# ── the sessions/*.log writer must not die silently either ───────────────────
# `_session_write` is the SIBLING of the server.log sink: same bytes, same
# `_emit`, but it got neither of the two fixes above, so the writer that carried
# the surviving `token summary` lines the D3 diagnosis was built on could still
# go quiet for the life of the process. Driven directly, like _ServerLogSink.

def _reset_session_sink(logs):
    """Drop whatever handle a previous test left in the module-level cache."""
    fh = logs._session_sink.get("fh")
    if fh is not None:
        try:
            fh.close()
        except (OSError, ValueError):
            pass
    logs._session_sink.update({"key": None, "fh": None, "size": 0, "lines": 0})


def test_a_closed_session_handle_recovers_on_the_next_line(tmp_path):
    # A closed handle raises ValueError, not OSError, so the narrow `except`
    # let it escape AND left the dead handle cached under a still-matching
    # key: every later line raised again and the session file was silently
    # dead for the rest of the process.
    from vaayu.server import logs
    _reset_session_sink(logs)
    try:
        logs._session_write(tmp_path, "agent-7", b"before-the-break\n")
        logs._session_sink["fh"].close()
        logs._session_write(tmp_path, "agent-7", b"lost-line\n")   # must not raise
        logs._session_write(tmp_path, "agent-7", b"after-the-break\n")
    finally:
        _reset_session_sink(logs)
    text = (tmp_path / "sessions" / "agent-7.log").read_text()
    assert "before-the-break" in text
    assert "after-the-break" in text, "the writer stayed dead after one bad line"


def test_a_silently_replaced_session_log_inode_is_noticed(tmp_path):
    # Same field shape as server.log's: the cached fd stops naming the file at
    # that path and NOTHING raises, so identity -- not errno -- is what finds
    # it. Amortised at LIVENESS_EVERY, exactly as the sink does.
    from vaayu.server import logs
    path = tmp_path / "sessions" / "agent-7.log"
    _reset_session_sink(logs)
    try:
        logs._session_write(tmp_path, "agent-7", b"first\n")
        path.unlink()                       # the handle names an unlinked inode
        path.write_text("")                 # a DIFFERENT inode at the same path
        for i in range(logs.LIVENESS_EVERY):
            logs._session_write(tmp_path, "agent-7", f"line-{i}\n".encode())
    finally:
        _reset_session_sink(logs)
    assert "line-" in path.read_text(), "writes kept going to the stolen inode"


def test_a_dropped_session_handle_is_closed_not_leaked(tmp_path):
    # Dropping the handle means closing it: the stolen-inode path drops a
    # handle that is still OPEN, so forgetting to close leaks one fd per
    # recovery on a writer that recovers per LIVENESS_EVERY lines.
    from vaayu.server import logs
    path = tmp_path / "sessions" / "agent-7.log"
    _reset_session_sink(logs)
    try:
        logs._session_write(tmp_path, "agent-7", b"first\n")
        stale = logs._session_sink["fh"]
        assert not stale.closed
        path.unlink()
        path.write_text("")
        for i in range(logs.LIVENESS_EVERY):
            logs._session_write(tmp_path, "agent-7", f"line-{i}\n".encode())
        assert stale.closed, "the stale handle was dropped without being closed"
    finally:
        _reset_session_sink(logs)


def test_session_rotation_is_not_read_as_a_stolen_inode(tmp_path):
    # Rotation replaces the inode at the path on purpose. The identity check
    # must re-baseline on it, or every rotation would look like theft and the
    # writer would churn through reopens.
    from vaayu.server import logs
    path = tmp_path / "sessions" / "agent-7.log"
    _reset_session_sink(logs)
    try:
        for i in range(logs.LIVENESS_EVERY * 3):
            logs._session_write(tmp_path, "agent-7", b"x" * 40 + b"\n",
                                rotate_mb=0)
    finally:
        _reset_session_sink(logs)
    assert path.with_suffix(".log.1").exists(), "rotation did not happen"
    assert path.read_text(), "the live file is empty after rotations"
