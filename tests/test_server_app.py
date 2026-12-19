"""HTTP surface, exercised against a fake engine -- no model, no GPU."""
import asyncio
import json

import pytest

from fastapi.testclient import TestClient

from vaayu.server.app import create_app
from vaayu.server.chat import NoChatTemplate, TemplateLacksToolSupport
from vaayu.server.engine import GenerationResult, QueueFull
from vaayu.server.schemas import ToolCall, ToolCallFunction
from vaayu.server.stopping import ContextTooLong
from vaayu.server.tools import GENERIC_JSON as _GENERIC_JSON
from vaayu.server.tools import HERMES as _HERMES


_PREPARE_ERRORS = (ContextTooLong, TemplateLacksToolSupport, NoChatTemplate)


class FakeEngine:
    """Implements only what app.py touches."""

    def __init__(self, result=None, raises=None, deltas=None, delta_delay=0.0,
                 delta_gap=0.0):
        # Seconds between deltas. 0 lets this fake run ahead of `_sse`, so the
        # whole stream is produced before the first byte is parsed -- fine for
        # byte accounting, wrong for anything that needs to know how many
        # tokens existed WHEN the buffer opened.
        self.delta_gap = delta_gap
        # Seconds to sleep before the FIRST delta -- models the prefill gap
        # (TTFT) during which _sse waits on an empty job.out and must emit
        # keepalive comments so a proxy/tunnel idle timer does not fire.
        self.delta_delay = delta_delay
        self.max_seq_len = 8192
        self.queue_depth = 8
        self.depth = 0
        self.model = type("M", (), {"name_or_path": "fake"})()
        # The real model sets this on every load path, so a fake without it
        # would be testing a shape the server cannot produce (S1b).
        self.model.speculative_status = {"requested": None, "draft_tokens": 5,
                                         "active": False, "refused_because": None}
        self._result = result or GenerationResult(
            text="hello", prompt_tokens=3, completion_tokens=2, finish_reason="stop")
        self._raises = raises
        self._deltas = deltas or ["hel", "lo"]
        self.warned = None
        self.tool_format = None
        self.cancel = None          # the CancelToken the route handed us
        self.cancelled_all = False  # set by shutdown
        self.wire_row = None        # meter.row() as of row-writing time
        # BatchScheduler._run holds this for a whole batch/serial run -- the
        # real EngineHandle's own lock, which app.py's routes no longer touch
        # directly now that admission goes through the scheduler (P10).
        self._lock = asyncio.Lock()

    def notice_if_speculation_skipped(self, req):
        return self.warned

    # The real EngineHandle raises ContextTooLong / TemplateLacksToolSupport /
    # NoChatTemplate from HERE, and generate()/stream() call it. Modelling that
    # is what makes the streaming path's status mapping testable at all.
    def prepare(self, req):
        if isinstance(self._raises, _PREPARE_ERRORS):
            raise self._raises
        return [1, 2, 3], 16

    def slot(self, session_key=None):
        engine = self

        class _Slot:
            async def __aenter__(self):
                if isinstance(engine._raises, QueueFull):
                    raise engine._raises

            async def __aexit__(self, *a):
                return False

        return _Slot()

    async def generate(self, req, cancel=None, prepared=None, meter=None):
        self.cancel = cancel
        if self._raises is not None and not isinstance(self._raises, QueueFull):
            raise self._raises
        return self._result

    async def stream(self, req, cancel=None, prepared=None, meter=None):
        self.cancel = cancel
        try:
            if self._raises is not None and not isinstance(self._raises, QueueFull):
                raise self._raises
            if self.delta_delay:
                await asyncio.sleep(self.delta_delay)
            produced = 0
            for d in self._deltas:
                produced += 1
                if meter is not None:
                    # As engine.stream does, before the delta is yielded.
                    meter.note_tokens(produced)
                yield ("delta", d)
                if self.delta_gap:
                    await asyncio.sleep(self.delta_gap)
            yield ("final", self._result)
        finally:
            # Where the REAL `EngineHandle.stream` writes its row: its own
            # `finally` calls `_write_request_row(..., meter=meter)`, which
            # reads `meter.row()`. Snapshotting the same call here is what
            # lets a test below see the `wire` block as the row carries it --
            # chunks after this point are the post-row tail the spec
            # documents, and this fake writes no row of its own.
            self.wire_row = meter.row() if meter is not None else None

    def cancel_all(self):
        self.cancelled_all = True

    def prefix_stats(self):
        return "hits=1 misses=0"


def _client(engine):
    return TestClient(create_app(engine=engine))


def _make_app(**overrides):
    """A TestClient-backed app over the fake engine, with config overrides.

    Runs lifespan (the `with` block), so the scheduler it builds is
    constructed AND started/stopped for real -- the `with` exits, and its
    shutdown, before this returns; that is fine for a test that only checks
    what BatchScheduler.__init__ was called with.
    """
    from vaayu.server.app import ServerConfig, create_app

    cfg = ServerConfig(model_path="unused", **overrides)
    app = create_app(config=cfg, engine=FakeEngine())
    with TestClient(app):
        return app


def _queue_full_on_submit(monkeypatch, message="8 requests are already queued"):
    """Monkeypatch BatchScheduler.submit to raise QueueFull unconditionally.

    Admission now happens in the scheduler, not in engine.slot()/generate()/
    stream() -- FakeEngine has no queue of its own to be full, so this is how
    a test puts the SCHEDULER'S queue-full path (contract fact 3) under load.

    This does not exercise a REAL depth limit being tripped by real traffic
    (`self.depth >= self.queue_depth` inside `submit()` itself) -- that
    coverage lives in `test_server_scheduler.py`, against a real
    `BatchScheduler`. What this file's two callers below pin is what the
    ROUTES do with a `QueueFull` once raised, which is the thing that
    actually changed here."""
    from vaayu.server.scheduler import BatchScheduler

    async def raising(self, job):
        raise QueueFull(message)

    monkeypatch.setattr(BatchScheduler, "submit", raising)


BODY = {"model": "vaayu", "messages": [{"role": "user", "content": "hi"}]}


def test_health_reports_the_queue_and_the_prefix_cache():
    r = _client(FakeEngine()).get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ready"
    assert body["queue_depth"] == 8
    assert body["max_seq_len"] == 8192
    assert "hits=1" in body["prefix_cache"]


def test_models_lists_the_one_loaded_model_with_its_derived_window():
    body = _client(FakeEngine()).get("/v1/models").json()
    assert body["object"] == "list"
    assert len(body["data"]) == 1
    assert body["data"][0]["max_seq_len"] == 8192


def _engine_with_live_pool():
    """The shipped default is ENABLE_PREFIX_CACHE=True, so a fake without a pool
    would test only the branch the real server essentially never takes."""
    e = FakeEngine()
    e.model._prefix_cache = type("PC", (), {
        "budget_bytes": 60_000_000, "compress_bits": None,
        "measured_bytes_per_token": lambda s: None})()
    e.model.prefix_sessions = 3
    e.model.pooled_kv_bytes_per_token = lambda: 4000.0
    return e                                  # 60e6 // 3 // 4000 = 5000 < 8192


def test_health_advertises_the_safe_prefix_chain():
    adv = _client(_engine_with_live_pool()).get("/health").json()["safe_prefix_chain"]
    # V-D: `tokens` is the boot-stable capability (the window); the pool figure
    # this fake binds on is the LIVE concurrency one beside it.
    assert adv["tokens"] == 8192
    assert adv["binding_constraint"] == "max_seq_len"
    assert adv["pooled_concurrency"]["tokens_per_session"] == 5000
    assert adv["pooled_concurrency"]["state"] == "derived"


def test_models_advertises_the_same_field():
    c = _client(_engine_with_live_pool())
    adv = c.get("/v1/models").json()["data"][0]["safe_prefix_chain"]
    assert adv["tokens"] == 8192
    assert adv["pooled_concurrency"]["tokens_per_session"] == 5000
    assert adv == c.get("/health").json()["safe_prefix_chain"]


def test_safe_prefix_chain_with_no_pool_is_the_window_on_both_endpoints():
    c = _client(FakeEngine())
    for adv in (c.get("/health").json()["safe_prefix_chain"],
                c.get("/v1/models").json()["data"][0]["safe_prefix_chain"]):
        assert adv["tokens"] == 8192
        assert adv["binding_constraint"] == "max_seq_len"
        assert adv["pooled_concurrency"]["state"] == "prefix_cache_disabled"


def test_models_reports_whether_speculation_is_actually_running():
    """S1b: a user who sets DRAFTER_MODEL_PATH on a MoE target gets it refused
    at load, and before this had no way to find out short of reading a startup
    line that has already scrolled away."""
    e = FakeEngine()
    e.model.speculative_status = {
        "requested": "/models/Qwen2.5-Coder-1.5B", "draft_tokens": 5,
        "active": False, "refused_because": "verify working set exceeds budget"}
    body = _client(e).get("/v1/models").json()
    spec = body["data"][0]["speculative"]
    assert spec["active"] is False
    assert "exceeds budget" in spec["refused_because"]


def test_models_reports_speculation_off_when_none_was_asked_for():
    """The field must be present and honest on an ordinary load too -- an
    absent key reads as 'unknown', which is the state this fixes."""
    body = _client(FakeEngine()).get("/v1/models").json()
    assert body["data"][0]["speculative"]["active"] is False
    assert body["data"][0]["speculative"]["requested"] is None


def test_models_reports_the_runtime_calibration_too():
    e = FakeEngine()
    e.model.speculative_status = {
        "requested": "prompt_lookup", "draft_tokens": 3, "active": True,
        "refused_because": None,
        "calibration": {"observed_union_gb": 12.9, "budget_gb": 14.7,
                        "breakeven_acceptance": 0.635,
                        "measured_acceptance": 0.907,
                        "drafting_rounds": 17, "decision": "run"}}
    spec = _client(e).get("/v1/models").json()["data"][0]["speculative"]
    assert spec["calibration"]["decision"] == "run"


def test_a_non_streaming_completion_returns_the_openai_shape():
    r = _client(FakeEngine()).post("/v1/chat/completions", json=BODY)
    assert r.status_code == 200
    b = r.json()
    assert b["object"] == "chat.completion"
    assert b["choices"][0]["message"]["content"] == "hello"
    assert b["choices"][0]["finish_reason"] == "stop"
    assert b["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    assert b["id"].startswith("chatcmpl-")


def test_tool_calls_are_returned_with_finish_reason_tool_calls():
    call = ToolCall(id="call_x", function=ToolCallFunction(name="f", arguments="{}"))
    engine = FakeEngine(result=GenerationResult(
        text="", prompt_tokens=3, completion_tokens=9,
        finish_reason="tool_calls", tool_calls=[call]))
    b = _client(engine).post("/v1/chat/completions", json=BODY).json()
    assert b["choices"][0]["finish_reason"] == "tool_calls"
    assert b["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "f"


def test_hitting_the_cap_is_reported_as_length_not_hidden():
    engine = FakeEngine(result=GenerationResult(
        text="def f(", prompt_tokens=3, completion_tokens=8, finish_reason="length"))
    b = _client(engine).post("/v1/chat/completions", json=BODY).json()
    assert b["choices"][0]["finish_reason"] == "length"


def test_an_oversized_prompt_is_a_400_carrying_the_engine_message():
    engine = FakeEngine(raises=ContextTooLong("prompt is 9000 tokens but the window is 8192"))
    r = _client(engine).post("/v1/chat/completions", json=BODY)
    assert r.status_code == 400
    assert "9000" in r.json()["error"]["message"]


def test_tools_against_a_template_without_tool_support_is_a_400():
    engine = FakeEngine(raises=TemplateLacksToolSupport("no tool support"))
    body = dict(BODY, tools=[{"type": "function", "function": {"name": "f"}}])
    r = _client(engine).post("/v1/chat/completions", json=body)
    assert r.status_code == 400


def test_a_full_queue_is_a_503_with_retry_after(monkeypatch):
    _queue_full_on_submit(monkeypatch)
    r = _client(FakeEngine()).post("/v1/chat/completions", json=BODY)
    assert r.status_code == 503
    assert "Retry-After" in r.headers


def test_an_engine_crash_is_a_500_not_a_hang():
    engine = FakeEngine(raises=RuntimeError("CUDA error"))
    r = _client(engine).post("/v1/chat/completions", json=BODY)
    assert r.status_code == 500
    assert "CUDA error" in r.json()["error"]["message"]


def test_a_speculative_sampling_warning_is_surfaced_on_the_response():
    engine = FakeEngine()
    engine.warned = "top_p will be IGNORED"
    b = _client(engine).post("/v1/chat/completions", json=BODY).json()
    assert "top_p" in b["warnings"][0]


def _post(**extra):
    return _client(FakeEngine()).post("/v1/chat/completions", json=dict(BODY, **extra))


# -- fields the server accepts but does not read are NAMED, not swallowed ----

_TOOL = {"type": "function", "function": {"name": "f"}}


def _ignored(**fields):
    from vaayu.server.engine import notice_if_fields_ignored
    from vaayu.server.schemas import ChatCompletionRequest
    return notice_if_fields_ignored(ChatCompletionRequest(**dict(BODY, **fields)))


@pytest.mark.parametrize("fields,name", [
    ({"tool_choice": "none", "tools": [_TOOL]}, "tool_choice"),
    ({"kv_cache_mode": "bf16"}, "kv_cache_mode"),
    ({"drafter_model_path": "/x/y"}, "drafter_model_path")])
def test_each_ignored_field_is_named(fields, name):
    assert name in _ignored(**fields)


@pytest.mark.parametrize("fields", [
    {}, {"tool_choice": "none"}, {"tool_choice": "auto", "tools": [_TOOL]},
    {"seed": 0}, {"seed": 7}, {"user": "u", "session_id": "s"}])
def test_nothing_is_named_when_nothing_is_ignored(fields):
    assert _ignored(**fields) is None


def test_the_notice_names_fields_not_values_and_points_load_time_ones_to_config():
    msg = _ignored(kv_cache_mode="secret-mode", drafter_model_path="/secret/path",
                   seed=12345)
    assert "secret-mode" not in msg and "/secret/path" not in msg
    assert "seed" not in msg and "12345" not in msg
    assert "config.py" in msg
    assert "config.py" not in _ignored(tool_choice="none", tools=[_TOOL])


def test_the_notice_says_each_load_time_field_once_and_agrees_with_their_count():
    assert _ignored(kv_cache_mode="bf16") == (
        "this server ignores request field(s): kv_cache_mode, which is a "
        "server setting, set in config.py and not per request.")
    assert _ignored(kv_cache_mode="bf16", drafter_model_path="/x") == (
        "this server ignores request field(s): kv_cache_mode, "
        "drafter_model_path, which are server settings, set in config.py and "
        "not per request.")
    assert _ignored(tool_choice="none", tools=[_TOOL], kv_cache_mode="bf16") == (
        "this server ignores request field(s): tool_choice, kv_cache_mode. "
        "Server settings, set in config.py and not per request: kv_cache_mode.")


def test_an_ignored_field_is_a_warnings_entry_non_streaming():
    b = _post(kv_cache_mode="bf16").json()
    assert len(b["warnings"]) == 1 and "kv_cache_mode" in b["warnings"][0]


def test_an_ignored_field_is_one_warning_comment_streaming():
    r = _post(kv_cache_mode="bf16", stream=True)
    lines = [l for l in r.text.splitlines() if l.startswith(": warning")]
    assert len(lines) == 1 and "kv_cache_mode" in lines[0]


def test_two_notices_are_a_two_element_array_and_one_stream_line():
    engine = FakeEngine()
    engine.warned = "speculative decoding is SKIPPED"
    c = _client(engine)
    b = c.post("/v1/chat/completions", json=dict(BODY, kv_cache_mode="bf16")).json()
    assert len(b["warnings"]) == 2
    assert "SKIPPED" in b["warnings"][0] and "kv_cache_mode" in b["warnings"][1]
    r = c.post("/v1/chat/completions",
               json=dict(BODY, kv_cache_mode="bf16", stream=True))
    lines = [l for l in r.text.splitlines() if l.startswith(": warning")]
    assert len(lines) == 1
    assert "SKIPPED" in lines[0] and "kv_cache_mode" in lines[0]


def test_a_defaults_only_request_gets_no_warning():
    assert "warnings" not in _post().json()
    assert ": warning" not in _post(stream=True).text


def test_n_other_than_one_is_a_400_invalid_request_error():
    for n in (4, 0, -1):
        r = _post(n=n)
        assert r.status_code == 400, n
        assert r.json()["error"]["type"] == "invalid_request_error"
        assert "one choice per request" in r.json()["error"]["message"]


def test_n_one_or_omitted_is_not_refused():
    assert _post(n=1).status_code == 200
    assert _post().status_code == 200


@pytest.mark.parametrize("tc", [None, "auto", "none"])
def test_a_non_constraining_tool_choice_is_not_refused(tc):
    assert _post(tool_choice=tc).status_code == 200


@pytest.mark.parametrize("tc", [
    "required", {"type": "function", "function": {"name": "f"}},
    {"type": "allowed_tools"}, {}, 5, True, ["auto"], "AUTO", "other"])
def test_a_constraining_tool_choice_is_a_400(tc):
    r = _post(tool_choice=tc)
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert "tool_choice" in err["message"] and '"auto"' in err["message"]


def test_the_tool_choice_refusal_does_not_echo_the_value():
    r = _post(tool_choice="secret-marker-value")
    assert r.status_code == 400
    assert "secret-marker-value" not in r.text


@pytest.mark.parametrize("seed", [2**64, -2**63 - 1, 10**30])
def test_an_out_of_range_seed_is_a_400_that_does_not_echo_it(seed):
    r = _post(seed=seed)
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error"
    assert "seed" in err["message"] and str(seed) not in r.text


@pytest.mark.parametrize("seed", [-2**63, 2**64 - 1, 0])
def test_the_boundary_seeds_are_accepted(seed):
    assert _post(seed=seed).status_code == 200


def test_a_defaults_only_request_is_not_refused():
    r = _post(n=1, seed=None, tool_choice=None, temperature=0.0, top_p=1.0,
              top_k=0, stop=[])
    assert r.status_code == 200


def _sse_events(raw: str):
    """Parse an SSE body into the list of JSON payloads, dropping [DONE]."""
    out = []
    for line in raw.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: "):]
        if payload == "[DONE]":
            continue
        out.append(json.loads(payload))
    return out


def test_a_stream_emits_role_then_content_then_a_terminating_done():
    r = _client(FakeEngine()).post("/v1/chat/completions", json=dict(BODY, stream=True))
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.text.rstrip().endswith("data: [DONE]")
    events = _sse_events(r.text)
    assert events[0]["choices"][0]["delta"]["role"] == "assistant"
    assert events[0]["object"] == "chat.completion.chunk"
    contents = [e["choices"][0]["delta"].get("content") for e in events]
    assert "".join(c for c in contents if c) == "hello"


def _live_client(engine=None, **cfg_overrides):
    """A TestClient whose lifespan is OPEN (scheduler running) for streaming."""
    from vaayu.server.app import ServerConfig, create_app
    if engine is None:
        engine = FakeEngine(delta_delay=cfg_overrides.pop("delta_delay", 0.0))
    cfg_overrides.pop("delta_delay", None)
    cfg_overrides.setdefault("require_session_id", False)
    cfg = ServerConfig(model_path="unused", **cfg_overrides)
    return TestClient(create_app(config=cfg, engine=engine))


def test_a_slow_first_token_gets_sse_heartbeat_chunks():
    # Prefill (TTFT) is a silent window: _sse waits on an empty job.out before
    # the first delta. With keepalive on, it must emit an empty-content data
    # CHUNK (not a comment: clients that time out on "no chunk" ignore
    # comments) so a proxy/tunnel idle timer and client chunk timers both reset.
    with _live_client(sse_keepalive_s=0.03, delta_delay=0.2) as c:
        r = c.post("/v1/chat/completions", json=dict(BODY, stream=True))
    assert r.status_code == 200
    assert ": keepalive" not in r.text
    events = _sse_events(r.text)
    beats = [e for e in events if e["choices"][0]["delta"] == {"content": ""}]
    assert len(beats) >= 1                       # fired during the prefill gap
    assert all(e["choices"][0].get("finish_reason") is None for e in beats)
    # And the real answer still arrives intact after the heartbeats.
    contents = [e["choices"][0]["delta"].get("content") for e in events]
    assert "".join(c for c in contents if c) == "hello"
    assert r.text.rstrip().endswith("data: [DONE]")


def test_sse_keepalive_off_emits_no_keepalive_comments():
    # 0 disables it -- the pre-fix behaviour, so a long silent prefill emits
    # nothing until the first token.
    with _live_client(sse_keepalive_s=0, delta_delay=0.2) as c:
        r = c.post("/v1/chat/completions", json=dict(BODY, stream=True))
    assert r.status_code == 200
    assert ": keepalive" not in r.text
    assert not [e for e in _sse_events(r.text)
                if e["choices"][0]["delta"] == {"content": ""}]


def test_sse_keepalive_does_not_fire_when_tokens_flow():
    # Deltas arriving faster than the interval reset the wait every time, so a
    # healthy stream carries no keepalive noise.
    with _live_client(sse_keepalive_s=0.5, delta_delay=0.0) as c:
        r = c.post("/v1/chat/completions", json=dict(BODY, stream=True))
    assert ": keepalive" not in r.text
    assert not [e for e in _sse_events(r.text)
                if e["choices"][0]["delta"] == {"content": ""}]


def _minimax_fmt():
    """MiniMax-M2.7's XML wrapper -- the format run E actually streamed."""
    from vaayu.server.tools import ToolCallFormat
    return ToolCallFormat(
        name="minimax", grammar="xml",
        open_marker="<minimax:tool_call>", close_marker="</minimax:tool_call>",
        call_open_prefix='<invoke name="', call_open_suffix='">',
        call_close="</invoke>", param_open_prefix='<parameter name="',
        param_open_suffix='">', param_close="</parameter>")


# The two grammars whose open marker the server buffers from: a JSON wrapper
# and MiniMax's XML one. A heartbeat wired into one would silently no-op on
# the other (CLAUDE.md section 5: prove it on more than one shape).
_BUFFERING_FORMATS = {
    "hermes": (_HERMES, ["<tool_call>", '{"name":"f",', '"arguments":', '{"a":1}}']),
    "minimax_xml": (_minimax_fmt(), ["<minimax:", 'tool_call>\n<invoke name="f">',
                                     '<parameter name="a">', "1</parameter>",
                                     # Filler: enough buffered deltas that a
                                     # per-check warning is distinguishable
                                     # from a per-request one on this grammar.
                                     '<parameter name="b">', "2</parameter>"]),
}


def _buffered_tool_call_engine(fmt_key="hermes", **kw):
    """A stream that opens a tool call early and then keeps generating inside
    it -- run E's shape: ~9 tokens of prose, the marker, then 600+ tokens of
    tool-call body at 0.5 s/token."""
    fmt, body = _BUFFERING_FORMATS[fmt_key]
    call = ToolCall(id="call_x", function=ToolCallFunction(name="f", arguments='{"a":1}'))
    engine = FakeEngine(
        deltas=["ok "] + body,
        result=GenerationResult(text="ok", prompt_tokens=3, completion_tokens=9,
                                finish_reason="tool_calls", tool_calls=[call]),
        **kw)
    engine.tool_format = fmt
    return engine


_TOOL_BODY = dict(BODY, stream=True,
                  tools=[{"type": "function", "function": {"name": "f"}}])


def _span_between_prose_and_call(events):
    """The events emitted while the tool call was being buffered."""
    prose = max(i for i, e in enumerate(events)
                if e["choices"][0]["delta"].get("content") == "ok ")
    call = min(i for i, e in enumerate(events)
               if e["choices"][0]["delta"].get("tool_calls"))
    return events[prose + 1:call]


class _TickingClock:
    """Stands in for `app.time`: every reading is 1 s after the last.

    The property under test is a RELATION between wire-silence and the
    keepalive interval, so driving the clock tests it exactly, where sleeping
    long enough only tests it when the machine cooperates (the engine can run
    ahead and fill job.out, and the whole buffered span is then drained with
    no time passing at all).
    """

    def __init__(self, step=1.0):
        self._t = 0.0
        self._step = step

    def monotonic(self):
        self._t += self._step
        return self._t

    def time(self):
        return 1_700_000_000.0

    def sleep(self, _s):
        raise AssertionError("no test here may really sleep")


@pytest.mark.parametrize("fmt_key", sorted(_BUFFERING_FORMATS))
def test_a_long_buffered_tool_call_still_sends_chunks(monkeypatch, fmt_key):
    # Run E's PRIMARY failure. From the open marker to the final event _sse
    # buffers every delta and emits NOTHING, so a tool call whose body takes
    # minutes to generate sends zero bytes for minutes while decode is
    # perfectly healthy (629 tokens at 1.91 tok/s, io_wait 0.0 s). A client
    # that gives up after N seconds without a CHUNK cannot tell that from a
    # hang -- and an SSE comment is not a chunk, so the keepalive comment that
    # covers the prefill window does not reach it. The heartbeat in this
    # window must therefore be a real chunk, carrying no content.
    from vaayu.server import app as app_module
    monkeypatch.setattr(app_module, "time", _TickingClock())
    with _live_client(engine=_buffered_tool_call_engine(fmt_key),
                      sse_keepalive_s=0.5) as c:
        r = c.post("/v1/chat/completions", json=_TOOL_BODY)
    events = _sse_events(r.text)
    beats = _span_between_prose_and_call(events)
    assert beats, "the wire was silent for the whole tool-call body"
    assert all(e["choices"][0]["delta"] == {"content": ""} for e in beats)
    # The raw markup stays out of `content` -- the heartbeat must not reopen
    # the leak the buffering exists to prevent.
    assert "<" not in _streamed_content(events)
    # Not the terminating shape (`delta == {}` plus a finish_reason), and no
    # text: a heartbeat may neither end the stream nor change the answer.
    assert all(e["choices"][0].get("finish_reason") is None for e in beats)
    assert _streamed_content(events) == "ok "
    assert len([e for e in events if e["choices"][0]["delta"].get("tool_calls")]) == 1
    assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_the_buffered_tool_call_heartbeat_is_off_when_keepalive_is_off(monkeypatch):
    # 0 keeps the pre-fix contract: no heartbeat anywhere.
    from vaayu.server import app as app_module
    monkeypatch.setattr(app_module, "time", _TickingClock())
    with _live_client(engine=_buffered_tool_call_engine(), sse_keepalive_s=0) as c:
        r = c.post("/v1/chat/completions", json=_TOOL_BODY)
    events = _sse_events(r.text)
    assert _span_between_prose_and_call(events) == []


# ── what the row says about the wire (run E's own numbers) ──────────────────


def _metered_clock(monkeypatch, step=1.0):
    """One ticking clock driving BOTH `app.time` and the route's `WireMeter`,
    and the list of meters the route minted.

    `wire.WireMeter` binds `time.monotonic` as a DEFAULT ARGUMENT and the
    route constructs it with no `clock=`, so patching neither `app.time` nor
    `wire.time` reaches the meter -- and production must not grow a test hook
    to make this easier. The route looks the CLASS up as a module global, so
    replacing that name is where a test clock gets in.

    Driving the clock rather than sleeping is what makes these tests
    deterministic: the fake engine runs ahead and the whole buffered span
    drains with no wall time passing at all (`_TickingClock`'s docstring).
    """
    from vaayu.server import app as app_module
    from vaayu.server.wire import WireMeter

    clock, meters = _TickingClock(step), []

    def mint(rid, **kw):
        meters.append(WireMeter(rid, clock=clock.monotonic, **kw))
        return meters[-1]

    monkeypatch.setattr(app_module, "time", clock)
    monkeypatch.setattr(app_module, "WireMeter", mint)
    return meters


def test_a_disconnect_says_client_disconnected_and_how_long_it_had_been_quiet():
    # "It timed out" vs "someone pressed stop" is the whole point of the pair:
    # the reason is the cause, the quiet span is the evidence. Driven through
    # the real watcher and token with an injected clock, so no sleeping.
    from vaayu.server.app import _watch_disconnect
    from vaayu.server.engine import CancelToken
    from vaayu.server.wire import WireMeter, cancel_fields

    clock = _TickingClock()
    meter = WireMeter("chatcmpl-x", clock=clock.monotonic)   # t0 = 1
    meter.note_chunk(10)                                      # last chunk at 2
    token = CancelToken(meter)

    class _Gone:
        async def is_disconnected(self):
            return True

    asyncio.run(_watch_disconnect(_Gone(), token))
    assert token.cancelled
    fields = cancel_fields(meter)
    assert fields["cancel_reason"] == "client_disconnected"
    assert fields["cancel_detected_at_s"] == 2.0     # arrival 1, cancel read 3
    assert fields["s_since_last_chunk"] == 1.0       # chunk at 2, cancel at 3
    # Later teardown of the abandoned stream must not relabel the cause.
    meter.note_cancel("stream_closed")
    assert cancel_fields(meter)["cancel_reason"] == "client_disconnected"


def test_cancel_fields_carries_four_keys_for_a_missing_meter():
    # Every row keeps the same keys, with or without a meter.
    from vaayu.server.wire import cancel_fields

    assert cancel_fields(None) == {
        "cancel_reason": None, "cancel_detected_at_s": None,
        "cancel_honoured_at_s": None, "s_since_last_chunk": None}


def test_cancel_all_says_shutdown_on_the_meter():
    from vaayu.server.engine import CancelToken, EngineHandle
    from vaayu.server.wire import WireMeter

    meter = WireMeter("chatcmpl-x")
    e = EngineHandle.__new__(EngineHandle)
    e._live_cancels = [CancelToken(meter)]
    e.cancel_all()
    assert meter.cancel_reason == "shutdown"


@pytest.mark.parametrize("fmt_key", sorted(_BUFFERING_FORMATS))
def test_the_row_reports_the_wire_silence_of_a_long_buffered_tool_call(
        monkeypatch, fmt_key):
    """The run-E acceptance test.

    That request's row read healthy on every engine-side number -- 629 tokens,
    1.911 tok/s, `io_wait` 0.0 s per token -- while the client got nothing for
    300 s and timed out. The row must now carry what the SOCKET did, and the
    counts must match the bytes that actually went out: a `yield` whose
    recording was forgotten shows up here as an off-by-one.
    """
    meters = _metered_clock(monkeypatch)
    engine = _buffered_tool_call_engine(fmt_key)
    with _live_client(engine=engine, sse_keepalive_s=0.5) as c:
        r = c.post("/v1/chat/completions", json=_TOOL_BODY)
    assert r.status_code == 200
    # As of ROW time, which is what reaches `requests.jsonl`. The fake engine
    # snapshots `meter.row()` where the real one writes its row.
    assert engine.wire_row is not None, "a streaming row must carry a wire block"
    assert engine.wire_row["max_silence_s"] > 0
    assert engine.wire_row["chunks_sent"] >= 1
    # >= 1, not >= 0: the queue-position line is already out by row time, and
    # a non-negative counter cannot fail the weaker form.
    assert engine.wire_row["comments_sent"] >= 1
    # The whole frame, against the body the client actually received. The fake
    # engine finishes before `_sse` drains it -- a real one is the slow part --
    # so the row-time snapshot above is early, and this is where every write
    # site is accounted for.
    wire = meters[-1].row()
    lines = r.text.splitlines()
    assert wire["chunks_sent"] == len([l for l in lines if l.startswith("data: ")])
    assert wire["comments_sent"] == len([l for l in lines if l.startswith(": ")])
    assert wire["bytes_sent"] == len(r.text)
    assert wire["heartbeats_sent"] == len(
        _span_between_prose_and_call(_sse_events(r.text)))
    # Dated, so a reader can place the span against `first_chunk_s`.
    assert wire["max_silence_at_s"] is not None
    assert wire["last_chunk_s"] >= wire["first_chunk_s"]


@pytest.mark.parametrize("fmt_key", sorted(_BUFFERING_FORMATS))
def test_the_row_says_how_many_tokens_sat_in_the_buffer(monkeypatch, fmt_key):
    """Run E's other half: not just that the wire went quiet, but that
    620 tokens sat in the buffer while it did. 24 more deltas arrive inside
    the buffer here, one token each, and no heartbeat breaks the span.

    The engine is paced (`delta_gap`): an unpaced fake finishes before `_sse`
    reads its first delta, so every token already exists when the buffer
    opens and the held count is a vacuous 0."""
    meters = _metered_clock(monkeypatch)
    engine = _buffered_tool_call_engine(fmt_key, delta_gap=0.02)
    engine._deltas = engine._deltas + ["tok"] * 24
    with _live_client(engine=engine, sse_keepalive_s=100) as c:
        r = c.post("/v1/chat/completions", json=_TOOL_BODY)
    assert r.status_code == 200
    wire = meters[-1].row()
    buf = wire["buffering"]
    assert wire["heartbeats_sent"] == 0
    # Properties, not boundaries: `note_tokens` runs on the engine side and
    # `note_buffering_open` on the `_sse` side, so under load the engine can
    # push more deltas before the marker is handled. The exact token
    # semantics are pinned deterministically in tests/test_wire_meter.py.
    assert buf is not None
    assert 1 <= buf["opened_at_token"] < 10
    assert buf["tokens_buffered"] > 0
    assert wire["tokens_held_at_max_silence"] > 0
    assert buf["bytes_buffered"] > 0


def test_tokens_held_follows_the_token_ids_not_the_delta_count():
    """Speculative / prompt-lookup decode (`use_prompt_lookup` defaults to
    auto) delivers a whole accepted run as ONE delta, so counting deltas
    under-reports. Through the REAL `EngineHandle.stream`: 3 deltas whose
    `new_ids` advance 4 at a time must read 12 held, not 3."""
    import itertools

    import vaayu.streaming as streaming_mod
    from vaayu.server.engine import EngineHandle
    from vaayu.server.schemas import ChatCompletionRequest
    from vaayu.server.wire import WireMeter
    from .test_server_engine import FakeModel, _CountingTokenizer, _Config

    model = FakeModel(max_seq_len=100)
    model.tokenizer = _CountingTokenizer()
    model.config = _Config(2)

    def fake(m, input_ids, max_new_tokens=None, token_ids_out=None, **kw):
        for i in range(3):
            token_ids_out.extend([10 + 4 * i + j for j in range(4)])
            yield "a b c d "

    real = streaming_mod.stream_generate
    streaming_mod.stream_generate = fake
    try:
        ticks = itertools.count()
        meter = WireMeter("chatcmpl-x", clock=lambda: float(next(ticks)))
        meter.note_chunk(10)    # the wire is quiet from here (tokens: 0)

        async def run():
            req = ChatCompletionRequest(
                model="v", max_tokens=50,
                messages=[{"role": "user", "content": "hi"}])
            return [k async for k, _ in EngineHandle(model).stream(req, meter=meter)]

        kinds = asyncio.run(run())
    finally:
        streaming_mod.stream_generate = real
    assert kinds.count("delta") == 3
    assert meter.row()["tokens_held_at_max_silence"] == 12


@pytest.mark.parametrize("fmt_key", sorted(_BUFFERING_FORMATS))
def test_the_quiet_the_row_reports_is_the_buffered_one_not_the_startup_wait(
        monkeypatch, fmt_key):
    """Run E's signature: a span that begins AFTER the answer started.

    A cold prefill is legitimately silence too (the run-D class, 26 s on a
    cold MiniMax load), so a row that only ever reported the wait for the
    first chunk would describe every slow load and never this. The keepalive
    interval here is longer than the whole buffered body, so no heartbeat
    intervenes -- the pre-`656e3e2` wire, which is what run E had.
    """
    meters = _metered_clock(monkeypatch)
    engine = _buffered_tool_call_engine(fmt_key)
    # Run E's shape: 620 more tokens generated INSIDE the buffer. Each delta
    # there costs a clock reading and emits nothing, so the span grows exactly
    # as that one did. They are discarded with the rest of the buffer once the
    # final event says a tool call was parsed, so the answer is unchanged.
    engine._deltas = engine._deltas + ["tok"] * 24
    with _live_client(engine=engine, sse_keepalive_s=100) as c:
        r = c.post("/v1/chat/completions", json=_TOOL_BODY)
    assert r.status_code == 200
    wire = meters[-1].row()
    assert wire["heartbeats_sent"] == 0, "no beat may break the span under test"
    assert wire["max_silence_at_s"] >= wire["first_chunk_s"]
    assert wire["max_silence_s"] > wire["first_chunk_s"]
    assert _streamed_content(_sse_events(r.text)) == "ok "


@pytest.mark.parametrize("fmt_key", sorted(_BUFFERING_FORMATS))
def test_silence_is_still_measured_when_keepalive_is_off(monkeypatch, fmt_key):
    """`SSE_KEEPALIVE_S = 0` turns the heartbeat off. It must not turn
    MEASUREMENT off, or the one configuration most likely to strand a client
    is the one whose rows say nothing about it (Review Focus 2)."""
    meters = _metered_clock(monkeypatch)
    engine = _buffered_tool_call_engine(fmt_key)
    with _live_client(engine=engine, sse_keepalive_s=0) as c:
        r = c.post("/v1/chat/completions", json=_TOOL_BODY)
    assert r.status_code == 200
    wire = meters[-1].row()
    assert wire["heartbeats_sent"] == 0 and wire["max_silence_s"] > 0
    # The queue-position line is the only comment with the keepalive off --
    # and it is the FIRST write of the frame, which is what gives even a
    # request that dies before its first chunk a wire block at all.
    assert wire["comments_sent"] == 1
    assert engine.wire_row is not None


def test_the_last_stream_event_carries_the_finish_reason():
    r = _client(FakeEngine()).post("/v1/chat/completions", json=dict(BODY, stream=True))
    events = _sse_events(r.text)
    assert events[-1]["choices"][0]["finish_reason"] == "stop"
    assert events[-1]["choices"][0]["delta"] == {}


def test_usage_is_omitted_unless_asked_for():
    r = _client(FakeEngine()).post("/v1/chat/completions", json=dict(BODY, stream=True))
    assert all("usage" not in e for e in _sse_events(r.text))


def test_usage_is_included_when_stream_options_asks():
    body = dict(BODY, stream=True, stream_options={"include_usage": True})
    events = _sse_events(_client(FakeEngine()).post("/v1/chat/completions", json=body).text)
    assert events[-1]["usage"]["total_tokens"] == 5


def test_the_non_streaming_response_reports_cached_tokens():
    engine = FakeEngine(result=GenerationResult(
        text="ok", prompt_tokens=7517, completion_tokens=2,
        finish_reason="stop", cached_tokens=7516))
    body = _client(engine).post("/v1/chat/completions", json=BODY).json()
    assert body["usage"]["prompt_tokens_details"]["cached_tokens"] == 7516
    # What Rudra actually computes off it.
    assert body["usage"]["prompt_tokens"] - 7516 == 1


def test_the_streamed_usage_chunk_reports_cached_tokens():
    engine = FakeEngine(deltas=["hel", "lo"], result=GenerationResult(
        text="hello", prompt_tokens=4839, completion_tokens=2,
        finish_reason="stop", cached_tokens=4631))
    body = dict(BODY, stream=True, stream_options={"include_usage": True})
    events = _sse_events(_client(engine).post("/v1/chat/completions", json=body).text)
    assert events[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 4631


def test_a_cold_miss_reports_zero_cached_tokens_not_an_absent_field():
    # CACHED-TOKENS (D4), end to end: exclude_none must not eat a legitimate
    # 0, so a miss is distinguishable from a server that does not send the field.
    engine = FakeEngine(result=GenerationResult(
        text="ok", prompt_tokens=11750, completion_tokens=2,
        finish_reason="stop", cached_tokens=0))
    body = _client(engine).post("/v1/chat/completions", json=BODY).json()
    assert body["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}


def test_an_unattributable_count_omits_the_details_block():
    # The N>1 case as a client sees it: absent, not zero, not null.
    engine = FakeEngine(result=GenerationResult(
        text="ok", prompt_tokens=10, completion_tokens=2, finish_reason="stop"))
    body = _client(engine).post("/v1/chat/completions", json=BODY).json()
    assert "prompt_tokens_details" not in body["usage"]


def test_the_new_field_does_not_make_streamed_usage_unconditional():
    # CACHED-TOKENS (D4): no stream_options -> no usage block at all, exactly
    # as before. OpenAI-correct and pre-existing; the new field must not change it.
    engine = FakeEngine(result=GenerationResult(
        text="hello", prompt_tokens=10, completion_tokens=2,
        finish_reason="stop", cached_tokens=9))
    r = _client(engine).post("/v1/chat/completions", json=dict(BODY, stream=True))
    assert all("usage" not in e for e in _sse_events(r.text))


def test_a_streamed_tool_call_is_emitted_once_and_complete():
    # Buffered, never emitted as partial JSON -- partial tool-call JSON breaks
    # clients that try to parse each delta.
    call = ToolCall(id="call_x", function=ToolCallFunction(name="f", arguments='{"a":1}'))
    engine = FakeEngine(
        deltas=["<tool_call>", '{"name":"f",'],
        result=GenerationResult(text="", prompt_tokens=3, completion_tokens=9,
                                finish_reason="tool_calls", tool_calls=[call]))
    engine.tool_format = _HERMES
    body = dict(BODY, stream=True,
                tools=[{"type": "function", "function": {"name": "f"}}])
    events = _sse_events(_client(engine).post("/v1/chat/completions", json=body).text)
    with_calls = [e for e in events if e["choices"][0]["delta"].get("tool_calls")]
    assert len(with_calls) == 1
    assert with_calls[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] == '{"a":1}'
    assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_a_streamed_xml_tool_call_never_leaks_its_raw_markup_as_content():
    # MiniMax emits an XML wrapper, not JSON. The server buffers from the wrapper
    # marker and emits a structured tool_calls delta -- Rudra must never see the
    # raw <minimax:tool_call> text in `content` (the exact bug reported).
    from vaayu.server.tools import ToolCallFormat
    fmt = ToolCallFormat(
        name="minimax", grammar="xml",
        open_marker="<minimax:tool_call>", close_marker="</minimax:tool_call>",
        call_open_prefix='<invoke name="', call_open_suffix='">',
        call_close="</invoke>", param_open_prefix='<parameter name="',
        param_open_suffix='">', param_close="</parameter>")
    call = ToolCall(id="call_x", function=ToolCallFunction(name="f", arguments='{"a":1}'))
    engine = FakeEngine(
        deltas=["ok ", "<minimax:", 'tool_call>\n<invoke name="f">', "..."],
        result=GenerationResult(text="ok", prompt_tokens=3, completion_tokens=9,
                                finish_reason="tool_calls", tool_calls=[call]))
    engine.tool_format = fmt
    body = dict(BODY, stream=True,
                tools=[{"type": "function", "function": {"name": "f"}}])
    events = _sse_events(_client(engine).post("/v1/chat/completions", json=body).text)
    assert "<minimax:tool_call>" not in _streamed_content(events)
    with_calls = [e for e in events if e["choices"][0]["delta"].get("tool_calls")]
    assert len(with_calls) == 1
    assert events[-1]["choices"][0]["finish_reason"] == "tool_calls"


def _streamed_content(events):
    return "".join(e["choices"][0]["delta"].get("content", "") for e in events)


def test_a_fenced_json_answer_survives_the_stream_intact():
    # B7, streaming half: for GENERIC_JSON the "open marker" is a plain ```json
    # fence, which an ordinary code answer opens too. Suppressing from there on
    # deleted the block AND everything after it, and the final event carries no
    # content -- so the client never saw it at all.
    txt = 'Here is package.json:\n```json\n{"name": "my-app"}\n```\ndone'
    engine = FakeEngine(deltas=[txt], result=GenerationResult(
        text=txt, prompt_tokens=3, completion_tokens=9, finish_reason="stop"))
    engine.tool_format = _GENERIC_JSON
    body = dict(BODY, stream=True,
                tools=[{"type": "function", "function": {"name": "read_file"}}])
    events = _sse_events(_client(engine).post("/v1/chat/completions", json=body).text)
    assert _streamed_content(events) == txt


def test_a_real_fenced_tool_call_is_still_not_duplicated_as_content():
    # The other side of the same buffer: when the block DID parse as a call it
    # is delivered as tool_calls, so it must not also appear in the prose.
    call = ToolCall(id="call_y", function=ToolCallFunction(name="read_file", arguments='{}'))
    txt = 'Sure.\n```json\n{"name": "read_file", "arguments": {}}\n```'
    engine = FakeEngine(deltas=[txt], result=GenerationResult(
        text="Sure.", prompt_tokens=3, completion_tokens=9,
        finish_reason="tool_calls", tool_calls=[call]))
    engine.tool_format = _GENERIC_JSON
    body = dict(BODY, stream=True,
                tools=[{"type": "function", "function": {"name": "read_file"}}])
    events = _sse_events(_client(engine).post("/v1/chat/completions", json=body).text)
    assert _streamed_content(events) == "Sure.\n"
    assert len([e for e in events if e["choices"][0]["delta"].get("tool_calls")]) == 1


def test_an_engine_crash_mid_stream_emits_an_error_event_and_closes():
    engine = FakeEngine(raises=RuntimeError("io_uring read failed"))
    r = _client(engine).post("/v1/chat/completions", json=dict(BODY, stream=True))
    assert "io_uring read failed" in r.text
    assert r.text.rstrip().endswith("data: [DONE]")


def test_a_queue_position_comment_precedes_the_first_event():
    r = _client(FakeEngine()).post("/v1/chat/completions", json=dict(BODY, stream=True))
    assert r.text.startswith(": vaayu queue")


# ── the resolved session id is echoed, so a dropped one is visible ────────────
# A misspelled or unsupported session field is silently ignored by pydantic
# (extra="ignore", which off-the-shelf clients need), so a client could pin
# every turn to nothing and never know. The header is the only outside tell.

def test_the_resolved_session_id_comes_back_on_a_header():
    r = _client(FakeEngine()).post("/v1/chat/completions",
                                   json={**BODY, "session_id": "agent-7"})
    assert r.headers["x-vaayu-session-id"] == "agent-7"


def test_the_header_reports_the_user_fallback_that_was_actually_used():
    r = _client(FakeEngine()).post("/v1/chat/completions",
                                   json={**BODY, "user": "agent-7"})
    assert r.headers["x-vaayu-session-id"] == "agent-7"


def test_no_usable_session_id_is_reported_as_auto_not_omitted():
    r = _client(FakeEngine()).post("/v1/chat/completions", json=BODY)
    assert r.headers["x-vaayu-session-id"] == "(auto)", (
        "a missing header is indistinguishable from an old server; say (auto) "
        "so a client that meant to pin a session can see that it did not")


def test_a_misspelled_session_field_shows_up_as_auto():
    r = _client(FakeEngine()).post("/v1/chat/completions",
                                   json={**BODY, "sessionId": "agent-7"})
    assert r.status_code == 200, "extra fields stay ignored, not 422"
    assert r.headers["x-vaayu-session-id"] == "(auto)"


def test_the_streaming_path_carries_the_same_header():
    with _client(FakeEngine()).stream(
            "POST", "/v1/chat/completions",
            json={**BODY, "stream": True, "user": "agent-7"}) as r:
        assert r.headers["x-vaayu-session-id"] == "agent-7"
        r.read()


def test_the_session_is_echoed_in_the_body_as_well_as_the_header():
    # Was "the body stays OpenAI-shaped, the echo lives only in the header".
    # Superseded: the session is now reported in both, so a client that never
    # reads headers can still confirm which session it was served under. The
    # extra key is additive -- OpenAI clients ignore unknown response fields.
    r = _client(FakeEngine()).post("/v1/chat/completions",
                                   json={**BODY, "user": "agent-7"})
    assert r.json()["session_id"] == "agent-7"
    assert r.headers["x-vaayu-session-id"] == "agent-7"


# ── B8: the streaming path must map request errors to the same statuses ──────
#
# `prepare()` used to run INSIDE `_sse`, i.e. after the StreamingResponse was
# returned, so every one of these arrived as a 200 carrying an SSE event typed
# "internal_error". DEFAULT_STREAM is True, so that is what a default client saw
# for a prompt that is simply too long.

def test_an_oversized_prompt_is_a_400_when_streaming_too():
    engine = FakeEngine(raises=ContextTooLong("prompt is 9000 tokens but the window is 8192"))
    r = _client(engine).post("/v1/chat/completions", json={**BODY, "stream": True})
    assert r.status_code == 400, "a too-long prompt is the client's error on both paths"
    assert r.json()["error"]["type"] == "invalid_request_error"
    assert "9000" in r.json()["error"]["message"]


def test_streamed_tools_against_a_template_without_tool_support_is_a_400():
    engine = FakeEngine(raises=TemplateLacksToolSupport("no tool support"))
    body = dict(BODY, stream=True,
                tools=[{"type": "function", "function": {"name": "f"}}])
    r = _client(engine).post("/v1/chat/completions", json=body)
    assert r.status_code == 400
    assert r.json()["error"]["type"] == "invalid_request_error"


def test_a_streamed_request_with_no_chat_template_is_a_400():
    engine = FakeEngine(raises=NoChatTemplate("this tokenizer has no chat template"))
    r = _client(engine).post("/v1/chat/completions", json={**BODY, "stream": True})
    assert r.status_code == 400


def test_a_queue_full_losing_the_admission_race_is_an_honest_sse_error_type(monkeypatch):
    # The route's eager depth check catches the ordinary full queue with a real
    # 503. This is the race it cannot catch: scheduler.depth was under the
    # limit at the check and submit() raised anyway. Headers are long gone by
    # then, so the status cannot be fixed -- but the event type can be honest.
    _queue_full_on_submit(monkeypatch)
    r = _client(FakeEngine()).post("/v1/chat/completions", json={**BODY, "stream": True})
    assert r.status_code == 200, "headers were already sent; only the event type is left"
    errors = [e for e in _sse_events(r.text) if "error" in e]
    assert errors, "the stream must say something went wrong"
    assert errors[0]["error"]["type"] == "server_busy", \
        "a busy engine is not an internal error"


def test_a_real_engine_crash_still_streams_as_internal_error():
    # Guard: the mapping must not swallow genuine faults into a client error.
    engine = FakeEngine(raises=RuntimeError("CUDA error"))
    r = _client(engine).post("/v1/chat/completions", json={**BODY, "stream": True})
    assert r.status_code == 200
    errors = [e for e in _sse_events(r.text) if "error" in e]
    assert errors[0]["error"]["type"] == "internal_error"


# ── MIDSTREAM-ERROR-SERVES-HTTP-200: the shapes a raise wears post-header ────
#
# Once the headers are out -- and they leave at the queue-position comment,
# app.py:1417, before the engine is ever awaited -- HTTP cannot carry a
# failure, so the frame is the only channel left. Two defects, both MEASURED
# on a real socket (real uvicorn, not TestClient) on 2026-12-07; see
# docs/2026-12-07-MIDSTREAM-ERROR-SERVES-HTTP-200-RESULTS.md:
#
#   * The TAIL after `_sse`'s `finally` had NO handler, so a raise there
#     reached the client as a truncated transport: content chunks, then
#     nothing -- no error frame, no [DONE], curl exit 18, and
#     `httpx.RemoteProtocolError` at both SDKs, which is OUTSIDE the openai
#     exception hierarchy.
#   * An SSE frame carries no HTTP status, and openai 2.53.0 raises one as a
#     bare `openai.APIError` with `status_code` unset. Measured against the
#     client Vaayu serves and ITS classifier (`rudra/llm/retry.py`): the
#     `server_busy` and `internal_error` frames both came out NON-transient,
#     while the SAME exception on the NON-streaming route is a 503/500 that
#     the same classifier retries. So the streaming route turned a retryable
#     failure into a fatal one. The digits in the message text are what close
#     that -- exactly the fix `_prefill_cancel_status`'s docstring explains,
#     generalised to the other two 5xx bridges. DO NOT TIDY THEM OUT.

def _tail_raiser_on_tool_calls():
    """A result whose tool-call chunk cannot be built: `Delta.tool_calls` is
    `list[ToolCall]`, so pydantic refuses this at app.py:1700 -- a raise in the
    tail, past every `except` the function used to have."""
    return FakeEngine(result=GenerationResult(
        text="hello", prompt_tokens=3, completion_tokens=2,
        finish_reason="tool_calls", tool_calls=[object()]))


def test_a_tail_failure_sends_an_error_frame_instead_of_cutting_the_transport():
    r = _client(_tail_raiser_on_tool_calls()).post(
        "/v1/chat/completions", json=dict(BODY, stream=True))
    assert r.status_code == 200, "the headers left with the queue comment"
    assert r.text.rstrip().endswith("data: [DONE]"), (
        "a truncated body is not an answer: it reached both SDKs as "
        "httpx.RemoteProtocolError, outside the openai exception hierarchy")
    errors = [e for e in _sse_events(r.text) if "error" in e]
    assert errors, "a raise in the tail must still say something went wrong"
    assert errors[0]["error"]["type"] == "internal_error"


def test_a_tail_failure_keeps_the_content_that_preceded_it():
    r = _client(_tail_raiser_on_tool_calls()).post(
        "/v1/chat/completions", json=dict(BODY, stream=True))
    chunks = [e for e in _sse_events(r.text) if "choices" in e]
    assert _streamed_content(chunks) == "hello", (
        "the deltas were already on the wire; the tail's failure must not "
        "retract them")


def test_a_tail_failure_in_the_usage_block_is_reported_too():
    # The other half of the tail: `Usage(...)` at app.py:1706-1709 runs only
    # with include_usage, and a None token count raises there rather than at
    # the tool-call chunk.
    engine = FakeEngine(result=GenerationResult(
        text="hello", prompt_tokens=None, completion_tokens=2,
        finish_reason="stop"))
    r = _client(engine).post("/v1/chat/completions", json=dict(
        BODY, stream=True, stream_options={"include_usage": True}))
    assert r.status_code == 200
    errors = [e for e in _sse_events(r.text) if "error" in e]
    assert errors, "the Usage block is in the tail too"
    assert r.text.rstrip().endswith("data: [DONE]")


def test_a_tail_failure_writes_no_second_row(monkeypatch):
    # The engine owns this request's row by the time the tail runs (ownership
    # transferred at the first real item, app.py:1502), and the `finally` has
    # already run. A frame from the tail must not change that: arrivals.jsonl
    # == requests.jsonl is the invariant.
    import vaayu.server.app as app_mod
    calls = []
    real = app_mod._refusal_row
    monkeypatch.setattr(app_mod, "_refusal_row",
                        lambda *a, **k: calls.append(a) or real(*a, **k))
    r = _client(_tail_raiser_on_tool_calls()).post(
        "/v1/chat/completions", json=dict(BODY, stream=True))
    assert r.status_code == 200
    assert calls == [], "the engine already wrote this request's row"


def test_the_busy_frame_carries_the_status_the_other_route_would_have_sent(monkeypatch):
    # The admission race of app.py:1565. The non-streaming route answers the
    # same QueueFull with 503 + Retry-After, which Rudra's classifier retries;
    # measured 2026-12-07, this frame came out NON-transient because the
    # status was nowhere a status reader looks.
    _queue_full_on_submit(monkeypatch)
    r = _client(FakeEngine()).post("/v1/chat/completions",
                                   json={**BODY, "stream": True})
    errors = [e for e in _sse_events(r.text) if "error" in e]
    assert errors[0]["error"]["type"] == "server_busy"
    assert "503" in errors[0]["error"]["message"], (
        "openai raises an SSE error frame as a bare APIError with no "
        "status_code, so a status-classifying client can only read the prose")


def test_the_internal_error_frame_carries_its_status_too():
    engine = FakeEngine(raises=RuntimeError("CUDA error"))
    r = _client(engine).post("/v1/chat/completions",
                             json={**BODY, "stream": True})
    errors = [e for e in _sse_events(r.text) if "error" in e]
    assert errors[0]["error"]["type"] == "internal_error"
    assert "500" in errors[0]["error"]["message"], (
        "the non-streaming route 500s this exact exception, and 500 is what "
        "makes it retryable to the client")
    assert "CUDA error" in errors[0]["error"]["message"], \
        "the status is added to the reason, never instead of it"


def test_an_error_frame_with_no_status_is_byte_identical_to_before():
    # The 400-class frame (app.py:1587) must NOT gain digits: 400 is not
    # retryable, and a transient-looking number in a permanent failure's
    # message is the inverse of the bug above. Pinned at the helper because
    # that call site is unreachable from the route, which refuses before it
    # responds.
    from vaayu.server.app import _error_event
    assert _error_event(ValueError("nope"), "invalid_request_error") == (
        'data: {"error": {"message": "ValueError: nope", '
        '"type": "invalid_request_error"}}\n\n')


# ── startup failure must not leave fd 1/2 in the log pipe (B10) ──────────────
#
# Subprocess, for the reason test_logs.py's capture tests are: this rewires fd 1
# and 2 for real, and against the pre-fix app.py it leaves them rewired -- which
# in-process would put pytest's own output down a pipe for the rest of the run.
# The verdict goes to a FILE rather than stdout: stdout is the thing under test,
# and the log pump interleaves its tee with anything written there.

FAILED_STARTUP_SCRIPT = """
import os, sys
sys.path.insert(0, {repo!r})

def say(msg):
    with open({verdict!r}, "w") as f:
        f.write(msg)
    sys.exit(0 if msg == "OK" else 1)

def fds():
    return set(os.listdir("/proc/self/fd"))

from fastapi.testclient import TestClient
from vaayu.server import app as app_mod

def refuse(config):
    # What _check_gpu_is_exclusive does: print the report, then SystemExit. It
    # is the FIRST thing after capture_stdio, so nothing else can have failed.
    print("[Vaayu-Server] refusing to load -- the GPU is not exclusive")
    raise SystemExit("refusing")

app_mod._check_gpu_is_exclusive = refuse

cfg = app_mod.ServerConfig(model_path="/nonexistent", log_dir={log_dir!r})
app = app_mod.create_app(cfg)        # engine=None -> the real startup path runs

before_stat, before_fds = (os.fstat(1), os.fstat(2)), fds()
try:
    # TestClient re-raises a lifespan SystemExit as CancelledError out of the
    # portal task group, so catch broadly: the exception TYPE is not what this
    # test is about, the fd table is.
    with TestClient(app):
        pass
except BaseException:
    pass
else:
    say("FAIL: the startup did not fail")

after_stat, after_fds = (os.fstat(1), os.fstat(2)), fds()
for fd, (b, a) in enumerate(zip(before_stat, after_stat), start=1):
    if (b.st_dev, b.st_ino) != (a.st_dev, a.st_ino):
        say("FAIL: fd %d is still in the log pipe after a failed startup" % fd)
if after_fds - before_fds:
    say("FAIL: leaked fds %s" % sorted(after_fds - before_fds))
say("OK")
"""


def test_a_failed_startup_restores_fd_1_and_2(tmp_path):
    # The pre-yield section -- the GPU audit, the load, EngineHandle -- sits
    # outside any try, so a failure there skips restore_stdio() entirely: fds 1
    # and 2 stay in the pipe, saved_out/saved_err leak, and whatever uvicorn
    # prints next reaches the console only through a daemon pump thread the
    # interpreter is about to kill.
    import subprocess
    import sys as _sys
    from pathlib import Path as _Path

    verdict = tmp_path / "verdict.txt"
    out = subprocess.run(
        [_sys.executable, "-c", FAILED_STARTUP_SCRIPT.format(
            repo=str(_Path(__file__).resolve().parents[1]),
            log_dir=str(tmp_path), verdict=str(verdict))],
        capture_output=True, text=True, timeout=120)
    assert verdict.exists(), f"the probe died before deciding:\n{out.stdout}\n{out.stderr}"
    assert verdict.read_text() == "OK", verdict.read_text()


# ── the stream emits the prose that FOLLOWS a real tool call (B15) ───────────


def _content_and_call_order(events):
    """The delta kinds in order, so a prose chunk emitted AFTER the tool_calls
    chunk is distinguishable from one emitted before it."""
    out = []
    for e in events:
        d = e["choices"][0]["delta"]
        if d.get("content"):
            out.append("content")
        if d.get("tool_calls"):
            out.append("tool_calls")
    return out


def test_prose_after_a_marked_tool_call_is_streamed_not_dropped():
    # B15. Once _sse starts buffering at the open marker it buffers to the end,
    # and the buffer is discarded whole when the final event carries a call --
    # taking anything the model wrote AFTER the call with it. The non-streaming
    # route returns that prose, so the two routes disagreed about the same
    # generation.
    call = ToolCall(id="call_z", function=ToolCallFunction(name="f", arguments='{}'))
    engine = FakeEngine(
        deltas=['Sure. ', '<tool_call>{"name":"f","arguments":{}}</tool_call>',
                ' trailing prose'],
        result=GenerationResult(text="Sure.  trailing prose", prompt_tokens=3,
                                completion_tokens=9, finish_reason="tool_calls",
                                tool_calls=[call]))
    engine.tool_format = _HERMES
    body = dict(BODY, stream=True,
                tools=[{"type": "function", "function": {"name": "f"}}])
    events = _sse_events(_client(engine).post("/v1/chat/completions", json=body).text)
    assert _streamed_content(events) == "Sure.  trailing prose"
    assert _content_and_call_order(events) == ["content", "content", "tool_calls"], (
        "the trailing prose must arrive before the tool_calls chunk")


def test_prose_after_a_fenced_tool_call_is_streamed_not_dropped():
    call = ToolCall(id="call_w", function=ToolCallFunction(name="read_file", arguments='{}'))
    txt = 'Sure.\n```json\n{"name": "read_file", "arguments": {}}\n```\nAfterwards, done.'
    engine = FakeEngine(deltas=[txt], result=GenerationResult(
        text="Sure.\n\nAfterwards, done.", prompt_tokens=3, completion_tokens=9,
        finish_reason="tool_calls", tool_calls=[call]))
    engine.tool_format = _GENERIC_JSON
    body = dict(BODY, stream=True,
                tools=[{"type": "function", "function": {"name": "read_file"}}])
    events = _sse_events(_client(engine).post("/v1/chat/completions", json=body).text)
    assert _streamed_content(events) == "Sure.\n\nAfterwards, done."


def test_a_call_with_no_prose_before_it_still_streams_the_prose_after_it():
    # Nothing was emitted before the marker, so the whole cleaned text is the
    # remainder -- and it must be sent exactly once.
    call = ToolCall(id="call_v", function=ToolCallFunction(name="f", arguments='{}'))
    engine = FakeEngine(
        deltas=['<tool_call>{"name":"f","arguments":{}}</tool_call>', ' tail'],
        result=GenerationResult(text="tail", prompt_tokens=3, completion_tokens=9,
                                finish_reason="tool_calls", tool_calls=[call]))
    engine.tool_format = _HERMES
    body = dict(BODY, stream=True,
                tools=[{"type": "function", "function": {"name": "f"}}])
    events = _sse_events(_client(engine).post("/v1/chat/completions", json=body).text)
    assert _streamed_content(events) == "tail"


def test_leading_whitespace_before_a_call_does_not_misalign_the_remainder():
    # The parser strips the JOINED string, so the prefix the stream already sent
    # is not a literal prefix of final.text. A naive final.text[len(sent):] cuts
    # in the wrong place; this is the case that catches it.
    call = ToolCall(id="call_u", function=ToolCallFunction(name="f", arguments='{}'))
    engine = FakeEngine(
        deltas=['  \nHi\n', '<tool_call>{"name":"f","arguments":{}}</tool_call>',
                '\nbye'],
        result=GenerationResult(text="Hi\n\nbye", prompt_tokens=3,
                                completion_tokens=9, finish_reason="tool_calls",
                                tool_calls=[call]))
    engine.tool_format = _HERMES
    body = dict(BODY, stream=True,
                tools=[{"type": "function", "function": {"name": "f"}}])
    events = _sse_events(_client(engine).post("/v1/chat/completions", json=body).text)
    streamed = _streamed_content(events)
    assert streamed.strip() == "Hi\n\nbye"
    assert streamed.count("bye") == 1, "the remainder must not be sent twice"


def test_a_started_server_writes_env_json_into_its_run_directory(tmp_path):
    import json

    from fastapi.testclient import TestClient

    from vaayu.server.app import ServerConfig, create_app
    from .test_server_engine import FakeModel
    from vaayu.server.engine import EngineHandle

    cfg = ServerConfig(model_path="/x", log_dir=str(tmp_path), capture_stdio=False)
    app = create_app(cfg, engine=EngineHandle(FakeModel()))
    with TestClient(app):
        pass
    runs = [p for p in tmp_path.iterdir() if p.name.startswith("run-")]
    assert len(runs) == 1
    data = json.loads((runs[0] / "env.json").read_text())
    assert "model" in data and "budgets" in data and "collect_errors" in data
    assert data["config"]["model_path"]["name"] == "x"


def test_the_app_builds_a_scheduler_with_the_configured_width(monkeypatch):
    """CLAUDE.md section 8: a knob app.py never passes is decoration."""
    from vaayu.server.scheduler import BatchScheduler

    seen = {}
    real_init = BatchScheduler.__init__

    def spy(self, engine, queue_depth=8, max_batch_size=1,
            prefill_chunk_size=512, batch_wait_s=0.05):
        seen["max_batch_size"] = max_batch_size
        seen["queue_depth"] = queue_depth
        # The window is what makes the width reachable at all -- a scheduler
        # built with the right max_batch_size and no window never batches two
        # concurrent clients (see test_an_arrival_during_the_window_joins_the
        # _batch), so it is decoration in exactly the sense section 8 means.
        seen["batch_wait_s"] = batch_wait_s
        real_init(self, engine, queue_depth, max_batch_size,
                  prefill_chunk_size, batch_wait_s)

    monkeypatch.setattr(BatchScheduler, "__init__", spy)
    _app = _make_app(max_batch_size=3, queue_depth=5, batch_wait_ms=120)
    assert seen == {"max_batch_size": 3, "queue_depth": 5, "batch_wait_s": 0.12}


def test_health_reports_the_batch_formation_counters():
    """P10 T10's instrument. `batches_run` alone conflates "gate 1 narrowed the
    batch before batched_generate saw it" with "gate 2 refused at the real
    width and fell back to serial" -- and gate 1's refusal prints NOTHING, so
    without this the on-device A/B can see that no batch formed and not say
    which gate said no."""
    app = _client(FakeEngine())
    sched = app.app.state.scheduler
    sched.max_batch_size = 2
    sched.batches_run = 3
    sched.gate1_refused = 5
    sched.gate2_refused = 1

    batch = app.get("/health").json()["batch"]
    assert batch == {"max_batch_size": 2, "batching_enabled": sched.batching_enabled,
                     "batches_run": 3, "gate1_refused": 5, "gate2_refused": 1,
                     "formation_attempts": 0}


from types import SimpleNamespace


def test_health_reports_the_decode_top_k_pick():
    eng = FakeEngine()
    eng.decode_top_k_status = lambda: {"mode": "k", "value": 8, "cost": 0.0343,
                                       "source": "cache"}
    body = _client(eng).get("/health").json()
    assert body["decode_top_k"] == {"mode": "k", "value": 8, "cost": 0.0343,
                                    "source": "cache"}


def test_health_survives_an_engine_without_the_decode_top_k_accessor():
    """/health must never be the thing that fails."""
    body = _client(FakeEngine()).get("/health").json()
    assert body["decode_top_k"]["mode"] == "off"


def test_engine_handle_forwards_decode_top_k_status():
    from vaayu.server.engine import EngineHandle
    model = SimpleNamespace(decode_top_k_status=lambda: {
        "mode": "p", "value": 0.9, "cost": 0.0176, "source": "measured"})
    assert EngineHandle.decode_top_k_status(SimpleNamespace(model=model))["mode"] == "p"
    assert EngineHandle.decode_top_k_status(SimpleNamespace(model=object()))["mode"] == "off"


# ── the live warning: a long silence is visible while it is happening ───────

# The HARVESTED headline: request-independent on purpose, so `note_if_warning`
# collapses it to one `env.json` entry however many requests stall. The
# per-request numbers are on the second line, which carries no "warning".
_SILENT = "WARNING: a stream has sent no data chunk"
_SILENT_DETAIL = "[Vaayu-Server] quiet stream "


@pytest.mark.parametrize("fmt_key", sorted(_BUFFERING_FORMATS))
def test_a_long_silence_warns_once_and_only_once(monkeypatch, capsys, fmt_key):
    # 30 s per clock reading: each buffered delta is one check, and every check
    # from the second on (60 s, 90 s, ...) is past the 45 s floor, on both
    # grammars -- so a warning per check prints more than once on either. Once per REQUEST, not per span or
    # per check -- the count is the assertion that carries weight, and it is
    # what goes red if the latch in `_sse` is dropped.
    _metered_clock(monkeypatch, step=30.0)
    with _live_client(engine=_buffered_tool_call_engine(fmt_key),
                      sse_keepalive_s=0) as c:
        r = c.post("/v1/chat/completions", json=_TOOL_BODY)
    assert r.status_code == 200
    out = capsys.readouterr().out
    assert out.count(_SILENT) == 1
    line = next(l for l in out.splitlines() if _SILENT in l)
    assert line.startswith("[Vaayu-Server] WARNING:")   # what note_if_warning keys on
    # The numbers live on the companion line, which must stay unharvestable.
    detail = next(l for l in out.splitlines() if _SILENT_DETAIL in l)
    assert out.count(_SILENT_DETAIL) == 1
    assert "no data chunk for" in detail and " s with " in detail
    assert "tokens generated and held" in detail
    assert "chatcmpl-" in detail
    assert "warning" not in detail.lower()


def test_the_silence_warning_collapses_to_one_env_json_entry(monkeypatch, capsys):
    """`note_if_warning` dedupes on the EXACT message and drops the NEWEST
    past `_WARNING_LIMIT` (200). A headline carrying the request id and the
    elapsed seconds can never dedupe, so ~200 stalled requests would fill
    `env.json`'s buffer and no further warning of ANY kind would be recorded
    for the rest of the run -- every other warning in this codebase collapses
    to one entry.

    Reddened by either half of the split in `_sse`'s `_warn_if_silent`: put
    the id or the seconds back on the headline and the two requests below
    leave two entries; let the word "warning" into the detail line and it is
    harvested per request too.
    """
    from vaayu.server import logs

    _metered_clock(monkeypatch, step=30.0)
    for _ in range(2):
        with _live_client(engine=_buffered_tool_call_engine("hermes"),
                          sse_keepalive_s=0) as c:
            assert c.post("/v1/chat/completions", json=_TOOL_BODY).status_code == 200
    lines = capsys.readouterr().out.splitlines()
    headlines = [l for l in lines if _SILENT in l]
    details = [l for l in lines if _SILENT_DETAIL in l]
    assert len(headlines) == 2 and len(details) == 2    # one pair per request
    assert len(set(headlines)) == 1, "the harvested text varies per request"
    assert len(set(details)) == 2, "the detail must still name each request"
    # Through the real harvester, as the pump feeds it: `<stamp> session=<id> `.
    monkeypatch.setattr(logs, "_warnings", [])
    for line in headlines + details:
        logs.note_if_warning(f"2026-11-09T00:00:00.000Z session=s {line}\n")
    assert logs.collected_warnings() == [headlines[0]]


@pytest.mark.parametrize("fmt_key", sorted(_BUFFERING_FORMATS))
def test_a_healthy_stream_warns_not_at_all(monkeypatch, capsys, fmt_key):
    # Same stream, 1 s per reading: the longest span is far under the floor.
    _metered_clock(monkeypatch, step=1.0)
    with _live_client(engine=_buffered_tool_call_engine(fmt_key),
                      sse_keepalive_s=0) as c:
        c.post("/v1/chat/completions", json=_TOOL_BODY)
    assert "WARNING" not in capsys.readouterr().out


# (Removed: a test that the silence warning fires from the prefill keepalive
# timeout. That window now writes heartbeat CHUNKS, which end the silence span,
# so the warning is dead code there under keepalive ON and any assertion on it
# is a timing race. The surviving warning path -- the buffered window with
# keepalive OFF -- is pinned by the tests above.)


def test_with_keepalive_off_the_warning_can_only_come_from_the_buffered_window(
        monkeypatch, capsys):
    # With keepalive 0, _sse awaits job.out.get() with NO timeout: in an
    # empty-queue silence there is no wakeup to print from. So this stream is
    # "silent" for 90+ s on the meter's clock before its first chunk, and
    # nothing is printed. A best-effort signal, not a watchdog -- pinned so
    # nobody later files it as a bug.
    meters = _metered_clock(monkeypatch, step=30.0)
    with _live_client(sse_keepalive_s=0, delta_delay=0.1) as c:
        r = c.post("/v1/chat/completions", json=dict(BODY, stream=True))
    assert r.status_code == 200
    assert meters[-1].row()["max_silence_s"] >= 45.0   # the silence was real
    assert "WARNING" not in capsys.readouterr().out

