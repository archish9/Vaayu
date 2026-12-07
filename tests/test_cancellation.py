"""A client that goes away must stop the generation it started.

Measured failure this exists to prevent: a Postman request was abandoned and
`/health` still reported `"queued": 1` with `ss` showing NO connection on the
port -- an 8148-token generation (44-token prompt, 8192-token window) kept the
GPU and the single slot for what would have been ~88 min at MiniMax-M2.7's
measured 1.537 tok/s, and every later request queued behind a ghost.

The thread running generate() cannot be killed from the event loop, so
cancellation is cooperative: a token set from the loop, read once per token by
a StoppingCriteria (transformers path) and by the while-loop condition
(speculative path, which has no criteria support of its own).
"""
import asyncio
import json
import threading
import time

import pytest
import torch

from vaayu.server.app import _watch_disconnect
from vaayu.server.engine import CancelToken, EngineHandle
from vaayu.server.schemas import ChatCompletionRequest
from vaayu.vaayu_base import VaayuBaseModel

from .test_server_engine import FakeModel
from .test_speculative_prefix_reuse import _FakeSpecModel

from vaayu.prefix_cache import PrefixCacheStore


class _GeneratingModel(FakeModel):
    """FakeModel plus the three things a real generate() round touches."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.tokenizer.decode = lambda ids, **k: "x" * len(ids)
        self.tokenizer.__class__.__call__ = lambda _s, t, **k: {"input_ids": [1] * len(t)}
        self.config = type("C", (), {"eos_token_id": 2})()

    def generate(self, **kw):
        new = torch.tensor([[7, 7]])
        streamer = kw.get("streamer")
        if streamer is not None:
            streamer.put(new)
            streamer.end()
        return torch.cat([kw["input_ids"], new], dim=1)


def _req(**over):
    base = {"model": "vaayu", "messages": [{"role": "user", "content": "hi"}]}
    base.update(over)
    return ChatCompletionRequest(**base)


# ── the token ────────────────────────────────────────────────────────────────

def test_a_fresh_token_is_not_cancelled():
    assert CancelToken().cancelled is False


def test_cancel_is_visible_and_sticky():
    t = CancelToken()
    t.cancel()
    assert t.cancelled is True
    t.cancel()
    assert t.cancelled is True


# ── the transformers path ────────────────────────────────────────────────────

def test_no_token_means_no_stopping_criteria():
    # Library callers and the tests' fakes must see the kwargs they always saw.
    kw = EngineHandle(FakeModel()).build_generate_kwargs(_req(), [1, 2, 3])
    assert "stopping_criteria" not in kw


def test_a_token_installs_a_criteria_that_flips_when_cancelled():
    t = CancelToken()
    kw = EngineHandle(FakeModel()).build_generate_kwargs(_req(), [1, 2, 3], cancel=t)
    crit = kw["stopping_criteria"]
    ids = torch.tensor([[1, 2, 3]])
    assert bool(crit(ids, None).any()) is False, "not cancelled -> generation runs"
    t.cancel()
    assert bool(crit(ids, None).any()) is True, "cancelled -> generation stops"


def test_the_criteria_answers_per_batch_row_as_transformers_requires():
    # StoppingCriteriaList ORs criteria into a (batch,) bool tensor; returning a
    # bare Python bool works until something batches and then fails obscurely.
    t = CancelToken()
    kw = EngineHandle(FakeModel()).build_generate_kwargs(_req(), [1, 2, 3], cancel=t)
    out = kw["stopping_criteria"](torch.tensor([[1, 2], [3, 4]]), None)
    assert out.shape == (2,) and out.dtype == torch.bool


def test_generate_stops_early_once_the_token_is_cancelled():
    """The real end-to-end shape: a model that keeps generating until the
    criteria says stop, cancelled from the event loop while it runs."""
    class SpinningModel(FakeModel):
        def __init__(self):
            super().__init__()
            self.steps = 0
            self.tokenizer.decode = lambda ids, **kw: "x" * len(ids)
            self.config = type("C", (), {"eos_token_id": 2})()

        def generate(self, **kw):
            crit = kw["stopping_criteria"]
            ids = kw["input_ids"]
            while not bool(crit(ids, None).any()):
                self.steps += 1
                if self.steps > 10_000:              # test-only runaway guard
                    raise AssertionError("criteria never fired")
                ids = torch.cat([ids, torch.tensor([[7]])], dim=1)
            return ids

    model = SpinningModel()
    e = EngineHandle(model)
    token = CancelToken()

    async def main():
        task = asyncio.create_task(e.generate(_req(max_tokens=8000), cancel=token))
        await asyncio.sleep(0.05)
        token.cancel()
        return await asyncio.wait_for(task, timeout=5)

    result = asyncio.run(main())
    assert model.steps > 0, "premise: it was generating"
    assert result.completion_tokens < 8000, "it stopped short of the cap"


def _run_generate_cancelled_mid_flight(cancel_reason):
    """Cancel the handler task while the worker is inside model.generate, so the
    awaited bridge read RAISES. Returns the meter after the worker has exited."""
    from vaayu.server.wire import WireMeter

    class SpinningModel(FakeModel):
        def __init__(self):
            super().__init__()
            self.tokenizer.decode = lambda ids, **kw: "x" * len(ids)
            self.config = type("C", (), {"eos_token_id": 2})()
            self.entered = threading.Event()

        def generate(self, **kw):
            crit = kw["stopping_criteria"]
            ids = kw["input_ids"]
            self.entered.set()
            n = 0
            while not bool(crit(ids, None).any()):
                n += 1
                if n > 1_000_000:                    # test-only runaway guard
                    raise AssertionError("criteria never fired")
                time.sleep(0.001)
            return ids

    model = SpinningModel()
    e = EngineHandle(model)
    meter = WireMeter("chatcmpl-x")
    if cancel_reason is not None:
        meter.note_cancel(cancel_reason)

    async def main():
        task = asyncio.create_task(
            e.generate(_req(max_tokens=8000), cancel=CancelToken(meter),
                       meter=meter))
        while not model.entered.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(main())
    return meter


def test_generate_stamps_cancel_honoured_even_when_the_bridge_read_raises():
    meter = _run_generate_cancelled_mid_flight("shutdown")
    assert meter.cancel_honoured_at_s is not None


def test_generate_does_not_stamp_an_uncancelled_request_on_the_error_path():
    meter = _run_generate_cancelled_mid_flight(None)
    assert meter.cancel_honoured_at_s is None


# ── the speculative path (its own loop, no criteria support) ─────────────────

def test_speculative_generate_honours_a_cancelled_criteria():
    pc = PrefixCacheStore(budget_bytes=10 ** 9)
    model = _FakeSpecModel(pc)
    token = CancelToken()
    token.cancel()

    from vaayu.server.engine import cancel_criteria
    out = VaayuBaseModel.speculative_generate(
        model, torch.tensor([[1, 2, 3, 4, 5]]), max_new_tokens=50,
        session_id="s1", stopping_criteria=cancel_criteria(token))
    # 5 prompt + the ONE token the prefill step seeds before the draft/verify
    # loop is ever entered (vaayu_base.py, "Seed the first new token from
    # prefill logits"). Cancellation cannot undo work already done; what it must
    # prevent is the other 49.
    assert out.shape[1] == 6, "cancelled at the loop head -> no draft rounds ran"


def test_speculative_generate_runs_normally_without_a_criteria():
    pc = PrefixCacheStore(budget_bytes=10 ** 9)
    model = _FakeSpecModel(pc)
    out = VaayuBaseModel.speculative_generate(
        model, torch.tensor([[1, 2, 3, 4, 5]]), max_new_tokens=3, session_id="s1")
    assert out.shape[1] == 8, "5 prompt + 3 generated"


# ── the disconnect watchdog ──────────────────────────────────────────────────

class _FakeRequest:
    """is_disconnected() flips to True after `after` calls."""

    def __init__(self, after=1):
        self.after = after
        self.calls = 0

    async def is_disconnected(self):
        self.calls += 1
        return self.calls > self.after


def test_the_watchdog_cancels_when_the_client_goes_away():
    t = CancelToken()
    asyncio.run(asyncio.wait_for(
        _watch_disconnect(_FakeRequest(after=1), t, poll_s=0.01), timeout=2))
    assert t.cancelled is True


def test_the_watchdog_returns_when_generation_finishes_first():
    # Generation done -> the token is cancelled by the caller's finally, and the
    # watchdog must exit rather than poll a completed request forever.
    t = CancelToken()

    class _Connected:
        async def is_disconnected(self):
            return False

    async def main():
        task = asyncio.create_task(_watch_disconnect(_Connected(), t, poll_s=0.01))
        await asyncio.sleep(0.05)
        t.cancel()
        await asyncio.wait_for(task, timeout=2)

    asyncio.run(main())


# ── the silent-request warning ───────────────────────────────────────────────

def test_a_non_streaming_request_with_no_cap_says_how_long_it_may_be_silent(capsys):
    """The request that started all this looked hung for 15 minutes. It was not
    hung -- it was an 8148-token generation that sends nothing until the last
    token. Say so at admission, where a log reader can act on it."""
    e = EngineHandle(_GeneratingModel(max_seq_len=8192))
    asyncio.run(e.generate(_req()))
    out = capsys.readouterr().out
    assert "no max_tokens" in out and "8182" in out, out
    assert "stream" in out, "the fix for the caller is streaming; name it"


def test_a_capped_request_is_not_warned_about(capsys):
    e = EngineHandle(_GeneratingModel(max_seq_len=8192))
    asyncio.run(e.generate(_req(max_tokens=64)))
    assert "no max_tokens" not in capsys.readouterr().out


def test_a_streaming_request_is_not_warned_about(capsys):
    e = EngineHandle(_GeneratingModel(max_seq_len=8192))

    async def drain():
        async for _ in e.stream(_req(stream=True)):
            pass

    asyncio.run(drain())
    assert "no max_tokens" not in capsys.readouterr().out


def test_cancel_criteria_stamps_the_first_token_clock_once():
    from vaayu.server.engine import FirstTokenClock, cancel_criteria
    clock, token = FirstTokenClock(), CancelToken()
    assert clock.t is None
    crit = cancel_criteria(token, clock=clock)
    ids = torch.tensor([[1, 2]])
    crit(ids, None)
    first = clock.t
    assert first is not None
    crit(ids, None)
    assert clock.t == first, "a later token must not move the first-token stamp"


def test_cancel_criteria_without_a_clock_is_unchanged():
    from vaayu.server.engine import cancel_criteria
    token = CancelToken()
    crit = cancel_criteria(token)            # positional, no clock
    assert bool(crit(torch.tensor([[1]]), None).any()) is False
    token.cancel()
    assert bool(crit(torch.tensor([[1]]), None).any()) is True


# ── the stall watch rides the criteria (D3 task 5) ───────────────────────────

class RecordingWatch:
    """Exactly the surface `cancel_criteria` is allowed to use, nothing more."""

    def __init__(self):
        self.notes = 0

    def note_token(self):
        self.notes += 1


def test_the_stopping_criteria_note_each_token_on_the_stall_watch():
    # D6's trick: the criteria already run once per generated token (and once
    # per ROUND on speculative_generate), so riding them adds no per-token call.
    from vaayu.server.engine import FirstTokenClock, cancel_criteria
    watch = RecordingWatch()
    crit = cancel_criteria(CancelToken(), clock=FirstTokenClock(), watch=watch)
    crit[0](torch.zeros((1, 3), dtype=torch.long), None)
    crit[0](torch.zeros((1, 4), dtype=torch.long), None)
    assert watch.notes == 2


def test_criteria_without_a_watch_behave_exactly_as_before():
    """`watch` is the third optional keyword and must change nothing when it is
    absent -- every library caller and every fake-backed test builds these
    criteria without one."""
    import inspect

    from vaayu.server.engine import cancel_criteria
    assert inspect.signature(cancel_criteria).parameters["watch"].default is None
    token = CancelToken()
    crit = cancel_criteria(token)                      # no clock, no watch
    out = crit(torch.tensor([[1, 2], [3, 4]]), None)   # still per batch ROW
    assert out.shape == (2,) and bool(out.any()) is False
    token.cancel()
    assert bool(crit(torch.tensor([[1, 2]]), None).any()) is True


# ── a prefill cancel files a `cancelled` row, not an error ───────────────────

def _prefill_cancel_rows(tmp_path, route, exc, cancel_reason="shutdown"):
    """Run one request whose worker raises `exc`, with the cancel already set
    (as it is when a forward raises PrefillCancelled). Returns (rows, raised)."""
    import json

    from vaayu.server.wire import WireMeter

    from .test_reqlog_engine import M

    e = EngineHandle(M(raise_on_generate=exc), log_dir=tmp_path)
    meter = WireMeter("chatcmpl-x")
    token = CancelToken(meter)
    if cancel_reason is not None:
        meter.note_cancel(cancel_reason)
        token.cancel()
    raised = []

    async def main():
        try:
            if route == "generate":
                await e.generate(_req(max_tokens=16), cancel=token, meter=meter)
            else:
                async for _ in e.stream(_req(max_tokens=16), cancel=token,
                                        meter=meter):
                    pass
        except BaseException as ex:             # noqa: BLE001 -- recorded
            raised.append(ex)

    asyncio.run(main())
    p = tmp_path / "requests.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
    return rows, raised


def test_a_prefill_cancel_files_a_cancelled_row_not_an_error_non_streaming(tmp_path):
    from vaayu.vaayu_base import PrefillCancelled

    rows, raised = _prefill_cancel_rows(tmp_path, "generate", PrefillCancelled())
    assert len(rows) == 1
    assert rows[0]["finish"] == "cancelled"
    assert rows[0]["error"] is None
    assert len(raised) == 1 and isinstance(raised[0], PrefillCancelled), \
        "the exception still propagates -- no fabricated completion"


def test_a_prefill_cancel_files_a_cancelled_row_not_an_error_streaming(tmp_path):
    from vaayu.vaayu_base import PrefillCancelled

    rows, raised = _prefill_cancel_rows(tmp_path, "stream", PrefillCancelled())
    assert len(rows) == 1
    assert rows[0]["stream"] is True
    assert rows[0]["finish"] == "cancelled"
    assert rows[0]["error"] is None
    assert len(raised) == 1 and isinstance(raised[0], PrefillCancelled)


@pytest.mark.parametrize("route", ["generate", "stream"])
def test_a_cancel_set_before_the_first_token_leaves_ttft_null(tmp_path, route):
    # ttft_s is stamped by the stopping criteria (generate) or the first delta
    # (stream); a request cancelled in prefill reaches neither.
    from vaayu.vaayu_base import PrefillCancelled

    rows, _ = _prefill_cancel_rows(tmp_path, route, PrefillCancelled())
    assert rows[0]["finish"] == "cancelled"
    assert rows[0]["ttft_s"] is None


@pytest.mark.parametrize("route", ["generate", "stream"])
def test_an_ordinary_error_is_still_filed_as_an_error(tmp_path, route):
    rows, raised = _prefill_cancel_rows(
        tmp_path, route, RuntimeError("CUDA OOM"), cancel_reason=None)
    assert len(rows) == 1
    assert rows[0]["finish"] == "error"
    assert rows[0]["error"]["type"] == "RuntimeError"
    assert len(raised) == 1 and isinstance(raised[0], RuntimeError)


@pytest.mark.parametrize("route", ["generate", "stream"])
def test_the_row_reports_how_long_the_cancel_waited(tmp_path, route):
    from vaayu.vaayu_base import PrefillCancelled

    cancelled, _ = _prefill_cancel_rows(tmp_path / "a", route, PrefillCancelled())
    assert cancelled[0]["cancel_honoured_at_s"] is not None
    clean, _ = _prefill_cancel_rows(tmp_path / "b", route,
                                    RuntimeError("x"), cancel_reason=None)
    assert clean[0]["cancel_honoured_at_s"] is None


# ── a cancelled prefill is not a server fault: the status at the route ───────
#
# MEASURED 2026-12-07 before this was fixed, through real uvicorn + real
# starlette with only the engine faked: `stream: false` served
# `HTTP/1.1 500 Internal Server Error` with uvicorn's own plain-text body (not
# Vaayu's JSON error shape) and `connection: close`, because
# `PrefillCancelled` is a BaseException -- starlette's ServerErrorMiddleware
# catches only `Exception` (starlette 1.6.0, errors.py:165), so it reaches
# uvicorn's `except BaseException` (0.52.3, httptools_impl.py:425) which sends
# a 500 when the response has not started. A shutdown is not a server error.

BODY_CANCEL = {"model": "vaayu", "messages": [{"role": "user", "content": "hi"}]}
_CANCEL_MSG = "prefill cancelled before layer model.layers.51 (13000 positions)"


def _prefill_cancel_client(reason):
    """A TestClient over an engine that does exactly what a cancelled prefill
    does: the reason is recorded on the request's meter (as `cancel_all` and
    `_watch_disconnect` record it, through the route's own CancelToken) and the
    forward then raises `PrefillCancelled` out of generate()/stream()."""
    from fastapi.testclient import TestClient

    from vaayu.server.app import ServerConfig, create_app
    from vaayu.vaayu_base import PrefillCancelled

    from .test_server_app import FakeEngine

    class _Engine(FakeEngine):
        async def generate(self, req, cancel=None, prepared=None, meter=None):
            if reason is not None:
                cancel.cancel(reason)
            raise PrefillCancelled(_CANCEL_MSG)

        async def stream(self, req, cancel=None, prepared=None, meter=None):
            if reason is not None:
                cancel.cancel(reason)
            raise PrefillCancelled(_CANCEL_MSG)
            yield ("delta", "")        # pragma: no cover -- makes this a generator

    cfg = ServerConfig(model_path="unused", require_session_id=False,
                       capture_stdio=False, sse_keepalive_s=0.0)
    return TestClient(create_app(config=cfg, engine=_Engine()))


# `shutdown` is the one reason with somebody still listening, so it is the one
# whose status a client acts on. The other two mean the socket is already gone.
@pytest.mark.parametrize("reason,status,kind", [
    ("shutdown", 503, "server_shutting_down"),
    ("client_disconnected", 499, "client_closed_request"),
    ("stream_closed", 499, "client_closed_request"),
    (None, 503, "server_shutting_down"),
])
def test_a_cancelled_prefill_is_a_deliberate_status_not_a_500(reason, status, kind):
    with _prefill_cancel_client(reason) as c:
        r = c.post("/v1/chat/completions", json=dict(BODY_CANCEL, stream=False))
    assert r.status_code == status, r.text
    body = r.json()
    assert body["error"]["type"] == kind
    # Vaayu's JSON error shape, not uvicorn's plain-text 500 body.
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]


def test_a_shutdown_cancel_carries_retry_after_like_a_full_queue_does():
    # Same promise `QueueFull` already makes: this one is worth retrying.
    with _prefill_cancel_client("shutdown") as c:
        r = c.post("/v1/chat/completions", json=dict(BODY_CANCEL, stream=False))
    assert r.status_code == 503
    assert r.headers["retry-after"] == "5"


def test_a_client_gone_cancel_carries_no_retry_after():
    with _prefill_cancel_client("client_disconnected") as c:
        r = c.post("/v1/chat/completions", json=dict(BODY_CANCEL, stream=False))
    assert r.status_code == 499
    assert "retry-after" not in r.headers


def test_the_route_writes_no_second_row_for_a_cancelled_prefill(monkeypatch):
    # The engine's own `finally` already wrote this request's `cancelled` row
    # (it owns the row the moment an ("error", ...) item arrives), so a row
    # from the route would double-count it -- and the invariant the
    # PREFILL-IGNORES-CANCEL on-device run proved is arrivals == requests.
    from vaayu.server import app as app_mod

    calls = []
    monkeypatch.setattr(app_mod, "_refusal_row",
                        lambda *a, **k: calls.append(k.get("finish")))
    for stream in (False, True):
        with _prefill_cancel_client("shutdown") as c:
            c.post("/v1/chat/completions", json=dict(BODY_CANCEL, stream=stream))
    assert calls == [], f"the route wrote a row the engine already owns: {calls}"


def _sse_frames(raw: str):
    return [l[len("data: "):] for l in raw.splitlines()
            if l.startswith("data: ")]


def test_a_cancelled_prefill_mid_stream_ends_with_an_error_frame_then_done():
    # The headers are already out (the queue/prefill keepalive chunk started
    # the response), so HTTP cannot carry the status -- the client gets a
    # readable error FRAME instead of a truncated stream and a closed socket.
    with _prefill_cancel_client("shutdown") as c:
        r = c.post("/v1/chat/completions", json=dict(BODY_CANCEL, stream=True))
    assert r.status_code == 200          # cannot be otherwise: headers are sent
    frames = _sse_frames(r.text)
    assert frames[-1] == "[DONE]"
    err = json.loads(frames[-2])
    assert err["error"]["type"] == "server_shutting_down"


def test_both_routes_report_the_same_reason_the_same_way():
    # One mapping, read twice: a status/type that differs by route is a client
    # bug waiting to happen.
    with _prefill_cancel_client("client_disconnected") as c:
        plain = c.post("/v1/chat/completions",
                       json=dict(BODY_CANCEL, stream=False)).json()
        streamed = c.post("/v1/chat/completions",
                          json=dict(BODY_CANCEL, stream=True)).text
    frame = json.loads(_sse_frames(streamed)[-2])
    assert frame["error"] == plain["error"]


@pytest.mark.parametrize("reason,status", [("shutdown", 503),
                                           ("client_disconnected", 499)])
def test_the_status_travels_inside_the_message_too(reason, status):
    # Load-bearing, not decoration. An SSE error frame carries no HTTP status,
    # and MEASURED 2026-12-07: openai 2.53.0 raises such a frame as a bare
    # `openai.APIError` with no `status_code`, so a client classifying it has
    # only the text. Rudra's own classifier reads a known status out of the
    # exception's args; without the digits it called a mid-stream shutdown
    # non-transient and would not have retried it.
    with _prefill_cancel_client(reason) as c:
        plain = c.post("/v1/chat/completions",
                       json=dict(BODY_CANCEL, stream=False))
        streamed = c.post("/v1/chat/completions",
                          json=dict(BODY_CANCEL, stream=True)).text
    assert str(status) in plain.json()["error"]["message"]
    assert str(status) in json.loads(_sse_frames(streamed)[-2])["error"]["message"]
