"""The stall watch reaches the engine's three generate paths, or it ships dead.

`vaayu/server/stallwatch.py` was unit-tested and UNREACHABLE: nothing in the
process constructed a `StallWatch`, so no user could get a traceback out of a
hung request -- CLAUDE.md section 8's "banked, not shipped" exactly. This file
is the reach gate for that wiring:

* the per-token hook rides the stopping criteria, which already run once per
  generated token (tests/test_cancellation.py owns that half);
* `generate`, `stream` and `run_batch` each publish `self._live_cancels`
  SEPARATELY, and a path that forgets to arm is invisible until a hang -- so a
  static guard asserts every publish site also arms;
* `_write_request_row` feeds the estimator the numbers the row already carries;
* the SHIPPED defaults must actually arm BOTH arms. A non-positive gap is
  refused once per process and that refusal is rate-limited to one line per
  5 s, so a zero floor would leave the instrument silently OFF -- the exact
  failure class this feature exists to end.
"""
import ast
import asyncio
import inspect

import pytest

from vaayu.server import config
from vaayu.server.engine import CancelToken, EngineHandle
from vaayu.server.schemas import ChatCompletionRequest
from vaayu.server.wire import WireMeter

from .test_reqlog_engine import M, rows
from .test_server_run_batch import BatchModel, _Job, _drain
from .test_stallwatch import FakeDumper


class RecordingEstimate:
    """`ProgressEstimate.note_request`'s call log, and nothing else."""

    def __init__(self):
        self.calls = []

    def note_request(self, ttft_s, new_positions, tokens, wall_s, *,
                     matched_fraction, min_positions):
        self.calls.append(dict(ttft_s=ttft_s, new_positions=new_positions,
                               tokens=tokens, wall_s=wall_s,
                               matched_fraction=matched_fraction,
                               min_positions=min_positions))


class RecordingTicket:
    """Mirrors stallwatch._ArmTicket: a noter bound to ONE arm."""

    def __init__(self, watch):
        self.watch, self.bound = watch, False

    def note_token(self):
        self.watch.notes += 1
        self.watch.noted_through.append(self)


class RecordingWatch:
    """Exactly the StallWatch surface the engine is allowed to use."""

    def __init__(self):
        self.armed = []                 # (request_id, new_positions)
        self.disarms = 0
        self.notes = 0
        self.tickets = []               # every ticket handed out, in order
        self.bound = []                 # the tickets an arm actually bound
        self.noted_through = []         # which ticket each note came through
        self.est = RecordingEstimate()

    @property
    def armed_ids(self):
        return [rid for rid, _ in self.armed]

    def new_arm(self):
        t = RecordingTicket(self)
        self.tickets.append(t)
        return t

    def arm(self, request_id, new_positions, ticket=None):
        self.armed.append((request_id, new_positions))
        ticket = self.new_arm() if ticket is None else ticket
        ticket.bound = True
        self.bound.append(ticket)
        return ticket

    def note_token(self):
        self.notes += 1
        self.noted_through.append(None)     # not through any ticket

    def disarm(self):
        self.disarms += 1


def _req(**over):
    base = {"model": "v", "session_id": "s", "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}]}
    base.update(over)
    return ChatCompletionRequest(**base)


def _engine(model=None, **kw):
    e = EngineHandle(model if model is not None else M(), **kw)
    watch = RecordingWatch()
    e._stall = watch
    return e, watch


# ── the per-token hook, through the engine's own kwargs ─────────────────────

def test_the_criteria_the_engine_builds_carry_the_engines_watch():
    import torch
    e, watch = _engine()
    kw = e.build_generate_kwargs(_req(), [1, 2, 3], 8, cancel=CancelToken(),
                                 stall_watch=e._stall)
    kw["stopping_criteria"](torch.tensor([[1, 2, 3, 7]]), None)
    assert watch.notes == 1


def test_a_generation_notes_every_token_it_produces():
    """M calls the criteria once per appended token, as transformers does."""
    e, watch = _engine()
    asyncio.run(e.generate(_req()))
    assert watch.notes == 3, "3 generated tokens -> 3 progress notes"


# ── arm / disarm at all three publish sites ─────────────────────────────────

def test_every_generate_path_arms_and_disarms_the_watch():
    # generate(), stream() and run_batch() each publish _live_cancels
    # separately; a path that forgets to arm is invisible until a hang.
    e, watch = _engine()
    asyncio.run(e.generate(_req(), meter=WireMeter("chatcmpl-a")))
    assert watch.armed_ids == ["chatcmpl-a"] and watch.disarms == 1
    assert watch.armed[0][1] == 10, "new_positions is the prompt it must prefill"


def test_the_streaming_path_arms_and_disarms_the_watch():
    e, watch = _engine()

    async def main():
        async for _ in e.stream(_req(), meter=WireMeter("chatcmpl-b")):
            pass

    asyncio.run(main())
    assert watch.armed_ids == ["chatcmpl-b"] and watch.disarms == 1


def test_run_batch_arms_once_for_the_batch_with_its_largest_prompt():
    # ONE timer for the batch (faulthandler's is process-global), sized by the
    # member with the most to prefill, and progress from ANY member counts.
    # The server runs N=1 today, so this is correctness-under-change.
    script = [(0, ord("a")), (1, ord("x")), (0, ord("b"))]
    e, watch = _engine(BatchModel(script))
    jobs = [_Job("s0", [1] * 10, 8), _Job("s1", [1] * 12, 8)]

    async def go():
        await e.run_batch(jobs)
        return [await _drain(j) for j in jobs]

    asyncio.run(go())
    assert len(watch.armed) == 1 and watch.disarms == 1
    rid, positions = watch.armed[0]
    assert positions == 12, "the largest member's prompt sets the gap"
    assert "s0" in rid and "s1" in rid, f"the dump must name every member: {rid}"
    assert watch.notes == 3, "progress from any member re-arms the batch's timer"


def test_a_raising_request_still_disarms():
    # A left-armed repeat=True timer dumps tracebacks forever on an idle server.
    e, watch = _engine(M(raise_on_generate=RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        asyncio.run(e.generate(_req()))
    assert watch.armed and watch.disarms == 1


def test_a_raising_stream_still_disarms():
    e, watch = _engine(M(raise_on_generate=RuntimeError("boom")))

    async def main():
        async for _ in e.stream(_req()):
            pass

    with pytest.raises(RuntimeError):
        asyncio.run(main())
    assert watch.armed and watch.disarms == 1


def test_a_cancelled_request_still_disarms():
    """Starlette closes an abandoned SSE generator with GeneratorExit -- the
    disconnect path, and the one a hang is most likely to be reported from."""
    e, watch = _engine()

    async def main():
        gen = e.stream(_req())
        await gen.__anext__()
        await gen.aclose()          # exactly what Starlette does on disconnect

    asyncio.run(main())
    assert watch.armed and watch.disarms == 1


def test_a_batch_that_cannot_start_its_thread_disarms():
    """run_batch's publish is wrapped so a failed `start()` resets to idle; the
    arm must be undone there too, or the timer outlives a run that never ran."""
    e, watch = _engine(BatchModel([]))
    jobs = [_Job("s0", [1] * 10, 8)]

    import threading
    real = threading.Thread.start

    def boom(self):
        raise RuntimeError("can't start a new thread")

    async def go():
        threading.Thread.start = boom
        try:
            await e.run_batch(jobs)
        finally:
            threading.Thread.start = real

    with pytest.raises(RuntimeError):
        asyncio.run(go())
    assert watch.armed and watch.disarms == 1
    assert e._live_cancels == [], "premise: the publish was reset too"


# ── the static guard: a new publish site cannot forget to arm ───────────────

def _publishing_functions():
    """Every function in engine.py that PUBLISHES self._live_cancels."""
    from vaayu.server import engine as engine_mod
    tree = ast.parse(inspect.getsource(engine_mod))
    out = {}
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for node in ast.walk(fn):
            if not isinstance(node, ast.Assign):
                continue
            t = node.targets[0]
            if not (isinstance(t, ast.Attribute) and t.attr == "_live_cancels"
                    and isinstance(t.value, ast.Name) and t.value.id == "self"):
                continue
            # `self._live_cancels = []` is the CLEAR, not a publish.
            if isinstance(node.value, ast.List) and not node.value.elts:
                continue
            out[fn.name] = fn
    return out


def test_every_live_cancels_publish_site_also_arms_the_watch():
    # Static guard, same shape as test_server_config_module.py: parse
    # engine.py and assert each `self._live_cancels = ` site is inside a
    # function that also names the watch. This is the D6 bug class -- one of
    # two writers forgetting an argument -- caught by the suite instead.
    sites = _publishing_functions()
    assert set(sites) == {"_running", "stream", "run_batch"}, (
        f"the publish sites moved: {sorted(sites)}. Every one of them is a "
        f"generation path that must arm the stall watch")
    for name, fn in sites.items():
        calls = [n for n in ast.walk(fn)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        armed = [c for c in calls if c.func.attr == "arm"]
        disarmed = [c for c in calls if c.func.attr == "disarm"]
        assert armed, f"{name}() publishes _live_cancels but never arms the watch"
        assert disarmed, f"{name}() arms the watch but never disarms it"
        for c in armed + disarmed:
            assert isinstance(c.func.value, ast.Attribute) \
                and c.func.value.attr == "_stall", (
                    f"{name}() calls .arm/.disarm on something that is not "
                    f"self._stall")


# ── the row writer feeds the estimate ───────────────────────────────────────

def test_the_row_writer_feeds_the_estimate_the_rows_own_numbers(tmp_path):
    e, watch = _engine(log_dir=tmp_path)
    asyncio.run(e.generate(_req()))
    row = rows(tmp_path)[0]
    assert len(watch.est.calls) == 1
    call = watch.est.calls[0]
    # Derived from what the row already computed -- no second counter read.
    assert call["new_positions"] == row["prompt_tokens"] - row["prefix_match_tokens"]
    assert call["ttft_s"] == row["ttft_s"] and call["ttft_s"] is not None
    assert call["tokens"] == row["tokens"] == 3
    assert call["wall_s"] == pytest.approx(row["wall_s"])
    assert call["matched_fraction"] == 0.0


def test_the_estimate_is_fed_min_positions_from_the_prefill_chunk_size(tmp_path):
    """The module clamps to 64, but passing the CHUNK SIZE is what makes the
    filter meaningful: at 1-32 the contaminated 1198x-spread estimator returns."""
    e, watch = _engine(log_dir=tmp_path, prefill_chunk_size=1024)
    asyncio.run(e.generate(_req()))
    assert watch.est.calls[0]["min_positions"] == 1024
    assert EngineHandle(M())._min_positions == config.PREFILL_CHUNK_SIZE


def test_a_matched_prefix_is_reported_as_a_fraction(tmp_path):
    class Matched(M):
        """A pool that serves 8 of this request's 10 prompt positions. The row
        reports the counter's DIFFERENCE around the request, so the hit has to
        land DURING it -- a pre-set counter is subtracted away."""

        def __init__(self):
            super().__init__()
            self._prefix_cache = type("P", (), {"hits": 0, "matched_tokens": 0})()

        def generate(self, **kw):
            self._prefix_cache.hits += 1
            self._prefix_cache.matched_tokens += 8
            return super().generate(**kw)

    e, watch = _engine(Matched(), log_dir=tmp_path)
    asyncio.run(e.generate(_req()))
    call = watch.est.calls[0]
    assert call["new_positions"] == 2 and call["matched_fraction"] == pytest.approx(0.8)


def test_a_request_with_no_prompt_does_not_divide_by_zero(tmp_path):
    """A refusal row carries prompt_tokens 0. The row writer must never raise --
    it runs from a `finally` on the generation path and would displace the real
    exception (its own docstring's contract)."""
    e, watch = _engine(log_dir=tmp_path)
    e._write_request_row(_req(), stream=False, started=0.0, prompt_tokens=0,
                         cap=0, snap_before={}, ttft_s=None, finish="refused")
    assert watch.est.calls[0]["matched_fraction"] == 0.0
    assert watch.est.calls[0]["new_positions"] == 0


def test_the_estimate_fed_here_is_the_watchs_own(tmp_path):
    """The feedback loop closes only if the row writer feeds the SAME estimate
    the next arm derives its gap from."""
    e = EngineHandle(M(), log_dir=tmp_path)
    assert e._stall.est is e._stall.est and hasattr(e._stall, "est")
    asyncio.run(e.generate(_req()))
    assert e._stall.est.s_per_token() is not None, "a real request moved the EMA"


# ── the shipped defaults ────────────────────────────────────────────────────

def test_the_shipped_default_floors_and_margin_are_strictly_positive():
    """A non-positive gap is REFUSED (faulthandler rejects it), once per
    process, with the warning rate-limited to one line per 5 s -- so a zero
    floor ships an instrument that is silently off. BOTH floors, separately:
    the two phases are floored by two different knobs."""
    assert config.STALL_DUMP is True, "the next hang must leave a frame behind"
    assert config.STALL_DUMP_MARGIN > 0
    assert config.STALL_DUMP_PREFILL_FLOOR_S > 0
    assert config.STALL_DUMP_DECODE_FLOOR_S > 0


def test_the_shipped_defaults_actually_arm_both_arms(tmp_path):
    e = EngineHandle(M(), log_dir=tmp_path,
                     stall_dump=config.STALL_DUMP,
                     stall_dump_margin=config.STALL_DUMP_MARGIN,
                     stall_dump_prefill_floor_s=config.STALL_DUMP_PREFILL_FLOOR_S,
                     stall_dump_decode_floor_s=config.STALL_DUMP_DECODE_FLOOR_S)
    w = e._stall
    d = FakeDumper()
    w._dumper = d
    w.arm("chatcmpl-c", new_positions=1)
    try:
        assert w._prefill_gap > 0 and w._decode_gap > 0
        assert d.scheduled == [(config.STALL_DUMP_PREFILL_FLOOR_S, True)], (
            "the C arm -- the one that fires while a native call holds the GIL")
        assert w._armed and w._stop is not None, "the python arm's poll thread"
    finally:
        w.disarm()
    assert "stallwatch armed request_id=chatcmpl-c" in \
        (tmp_path / "stalls.log").read_text()


def test_the_decode_gap_is_governed_by_the_decode_floor_not_the_prefill_one(tmp_path):
    """THE REGRESSION THIS EXISTS TO PREVENT. One knob feeding both floors made
    the decode gap 600 s, so `margin x s_per_token` could never win and no dump
    existed until ten minutes of token silence -- i.e. AFTER Rudra's own 300 s
    inter-chunk timeout (`src/rudra/config/schema.py:345`, in the separate
    RudraAnvil repo -- not a path in this one) has already given up, which
    defeats the point of collecting the evidence at all."""
    e = EngineHandle(M(), log_dir=tmp_path,
                     stall_dump=config.STALL_DUMP,
                     stall_dump_margin=config.STALL_DUMP_MARGIN,
                     stall_dump_prefill_floor_s=config.STALL_DUMP_PREFILL_FLOOR_S,
                     stall_dump_decode_floor_s=config.STALL_DUMP_DECODE_FLOOR_S)
    w = e._stall
    d = FakeDumper()
    w._dumper = d
    w.arm("chatcmpl-d", new_positions=1)
    try:
        assert w._decode_gap == config.STALL_DUMP_DECODE_FLOOR_S
        assert w._decode_gap < w._prefill_gap, (
            "the two phases must be floored INDEPENDENTLY -- a decode floor "
            "pinned to the prefill one is the defect this test guards")
        w.note_token()          # the first token always re-arms, at the DECODE gap
        assert d.scheduled[-1] == (config.STALL_DUMP_DECODE_FLOOR_S, True)
    finally:
        w.disarm()


def test_the_shipped_decode_floor_is_pinned_between_its_two_bounds():
    """60 s is pinned against two numbers, and NEITHER is a measured worst-case
    token: the worst single-token decode gap is UNMEASURED (settling it needs
    per-token gap instrumentation that does not exist).
    Lower bound: 17.66 s is a WIRE silence (SSE inter-chunk, keepalive-bounded,
    spanning prefill-to-first-chunk), NOT a decode token gap. It comes from this
    row's design doc, `docs/superpowers/specs/2026-11-25-D3-signal-stop-and-orphan-hang-design.md:72`,
    and was NOT re-measured; its run folder is gone, so where in a request it
    fell is not re-checkable (the worst across the 304 surviving rows carrying
    `wire.max_silence_s` is 13.80 s). The floor is ~113x the measured MEAN token
    (0.5297 s/token cold).
    Upper bound: 5x under Rudra's 300 s default inter-chunk timeout
    (`src/rudra/config/schema.py:345`, the separate RudraAnvil repo), so the
    dump exists BEFORE the client disconnects."""
    assert config.STALL_DUMP_DECODE_FLOOR_S > 17.66, (
        "at or below the largest wire silence a client has seen (17.66 s, a "
        "wire silence, not a token gap) a slow turn risks a spurious traceback")
    assert config.STALL_DUMP_DECODE_FLOOR_S < 300.0, (
        "at or above Rudra's default inter-chunk timeout the evidence arrives "
        "after the client has already given up")


def test_a_library_caller_gets_no_process_global_timer():
    """Same decision as `log_dir=None`: a library that installs a
    process-global faulthandler timer and dumps to the caller's stderr
    unasked is a surprise. The server passes its own value (True)."""
    e = EngineHandle(M())
    assert e._stall._enabled is False
    d = FakeDumper()
    e._stall._dumper = d
    asyncio.run(e.generate(_req()))
    assert d.scheduled == [] and d.cancelled == 0


# ── the knobs reach the engine ──────────────────────────────────────────────

def test_the_stall_knobs_reach_the_engine_the_app_builds(monkeypatch):
    """ServerConfig -> EngineHandle is the only hop left after __main__.py, and
    it is the one that decides whether the arm is on at all."""
    from fastapi.testclient import TestClient

    from vaayu.server.app import ServerConfig, create_app

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return M()

    import vaayu.auto_model as am
    monkeypatch.setattr(am, "AutoModel", FakeAutoModel)
    import vaayu.gpu_audit as ga
    monkeypatch.setattr(ga, "audit", lambda **kw: [])

    cfg = ServerConfig(model_path="/ckpt", stall_dump=True,
                       stall_dump_margin=7.0, stall_dump_prefill_floor_s=11.0,
                       stall_dump_decode_floor_s=5.0, prefill_chunk_size=256)
    app = create_app(cfg)
    with TestClient(app):
        w = app.state.engine._stall
        assert w._enabled is True
        assert (w._margin, w._prefill_floor_s, w._decode_floor_s) == (7.0, 11.0, 5.0)
        assert app.state.engine._min_positions == 256
        assert w._path is not None, "the dumps must land in this run's folder"


def test_stall_dump_off_reaches_the_engine_too(monkeypatch):
    from fastapi.testclient import TestClient

    from vaayu.server.app import ServerConfig, create_app

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(path, **kwargs):
            return M()

    import vaayu.auto_model as am
    monkeypatch.setattr(am, "AutoModel", FakeAutoModel)
    import vaayu.gpu_audit as ga
    monkeypatch.setattr(ga, "audit", lambda **kw: [])

    app = create_app(ServerConfig(model_path="/ckpt", stall_dump=False))
    with TestClient(app):
        assert app.state.engine._stall._enabled is False


# ── every per-token note must come through the arm that owns it ──────────────
# The engine builds its stopping criteria BEFORE it arms, so the hook cannot
# capture an epoch at build time. If it notes through the bare watch instead of
# through a ticket the arm binds, a token outliving its own request is
# attributed to the NEXT one -- measured: it stamped `_last_progress`, flipped
# `_seen_token` and installed the new request's decode timer.

def test_every_route_notes_through_the_ticket_its_arm_bound():
    for name, run in (
        ("generate", lambda e: asyncio.run(e.generate(_req()))),
        ("stream", lambda e: asyncio.run(_consume(e.stream(_req())))),
    ):
        e, watch = _engine()
        run(e)
        assert watch.notes > 0, f"{name}: nothing was noted at all"
        assert watch.bound, f"{name}: the arm bound no ticket"
        assert None not in watch.noted_through, (
            f"{name}: a token was noted through the bare watch, so it carries "
            f"whichever arm is live rather than its own")
        assert set(watch.noted_through) == {watch.bound[-1]}, (
            f"{name}: notes did not come through the ticket the arm bound")
        assert watch.bound[-1] is watch.tickets[0], (
            f"{name}: the arm bound a DIFFERENT ticket than the one the "
            f"criteria closed over -- the hook is still unowned")


async def _consume(agen):
    async for _ in agen:
        pass


# ── the instrument must be able to report ITSELF ─────────────────────────────

def test_a_stallwatch_failure_reaches_the_repo_warning_channel(tmp_path, capsys):
    """A silently-off instrument must say so where an operator looks.

    `_warn` writes to fd 2, which `capture_stdio` dup2's into the pump
    (`logs.py`), and the pump hands every assembled line to
    `note_if_warning` -- which returns unless the line contains "warning".
    So before this test, all seven `_note` messages reached the harvester and
    were DROPPED: an instrument that refused to arm reported it in a form
    `collected_warnings()`, `env.json` and an operator's `grep -i warning`
    could not see. That is the exact failure class D3 exists to end.

    Driven through the real refusal and the real harvester, not against the
    prefix string: a test that asserted the word is in `_warn` would pass on a
    spelling the harvester still drops.
    """
    from vaayu.server import logs
    from vaayu.server.stallwatch import ProgressEstimate, StallWatch

    w = StallWatch(tmp_path, ProgressEstimate(), 3.0, 10.0, 0.0,
                   dumper=FakeDumper())
    w.arm("chatcmpl-selfreport", new_positions=10)   # refused: decode gap is 0
    w.disarm()
    err = capsys.readouterr().err
    assert "not armed for chatcmpl-selfreport" in err, err

    logs._warnings.clear()
    for line in err.splitlines():
        logs.note_if_warning(logs.format_line(line))
    assert [m for m in logs.collected_warnings() if "not armed" in m], (
        "a refusal to arm must land in collected_warnings() -- env.json's "
        f"startup warnings and `grep -i warning` are blind to it otherwise; "
        f"stderr carried {err!r}")
