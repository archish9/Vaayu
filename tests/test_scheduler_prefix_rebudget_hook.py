"""Reach: the host prefix-pool re-budget is called at the live request gate.

`BatchScheduler._run` is the gate every served request passes (batched or
serial); `EngineHandle.slot()` has no production caller. These tests drive
`_run` directly with fakes and assert on what the hook itself recorded, not on
timing.
"""
import asyncio

from vaayu.prefix_cache import PrefixCacheStore
from vaayu.server.engine import CancelToken, EngineHandle
from vaayu.server.scheduler import BatchScheduler, Job
from vaayu.server.schemas import ChatCompletionRequest
from vaayu.server.stopping import resolve_max_tokens
from vaayu.vaayu_base import _auto_session_id

from tests.test_prefix_cache import _FakeCache
from tests.test_server_scheduler import RecordingModel


def _job(session, n_prompt, cap):
    req = ChatCompletionRequest(model="vaayu", session_id=session,
                                messages=[{"role": "user", "content": "hi"}])
    return Job(req=req, session_key=session, prompt_ids=[1] * n_prompt,
               cap=cap, cancel=CancelToken())


class _Model(RecordingModel):
    def __init__(self, events, hook=None):
        super().__init__()
        self.events = events
        if hook is not None:
            self._rebudget_prefix_pool = hook


def _setup(monkeypatch, model, events):
    engine = EngineHandle(model)
    served = []

    async def fake_stream(req, cancel=None, prepared=None, meter=None):
        events.append("generate")
        served.append(req.session_key)
        yield ("delta", "hi")

    async def fake_run_batch(members):
        events.append("generate")
        served.extend(j.session_key for j in members)

    monkeypatch.setattr(engine, "stream", fake_stream)
    monkeypatch.setattr(engine, "run_batch", fake_run_batch)
    return BatchScheduler(engine, queue_depth=8, max_batch_size=2), served


def test_the_hook_runs_once_per_run_with_the_members_tokens_and_sessions(monkeypatch):
    events, calls = [], []

    def hook(**kw):
        calls.append(kw)
        return 0

    sched, served = _setup(monkeypatch, _Model(events, hook), events)
    members = [_job("a", 10, 4), _job("b", 7, None)]
    asyncio.run(sched._run(members))
    assert calls == [{"incoming_tokens": 10 + 7, "protect": {"a", "b"}}]
    assert sorted(served) == ["a", "b"]


def test_the_cut_prices_the_prompt_only_not_the_permitted_window(monkeypatch):
    """`Job.cap` must NOT be in the sum.

    `stopping.resolve_max_tokens` returns `max_seq_len - prompt_len` whenever
    the client omits `max_tokens` -- "the NORMAL case for a coding agent" by its
    own docstring -- so `len(prompt_ids) + cap` is exactly `max_seq_len` for ANY
    prompt length. On this box's defaults that is a whole full-length entry cut
    from the pool on a 500-token request, which inverts spec Goal 3 (a short
    request must not pay for a long one) and disables the mitigation that stands
    between the cut and reuse collapse. The real generated tail is priced where
    its size is known: `store()`'s phase 2, at the measured entry size, right
    before the host copy.

    The premise is taken from the REAL resolver, not asserted about it, so this
    test fails if either the resolver's omitted-`max_tokens` contract or the
    gate's sum changes.
    """
    events, calls = [], []
    max_seq_len, prompt_len = 32768, 500
    cap = resolve_max_tokens(None, prompt_len, max_seq_len)
    assert cap == max_seq_len - prompt_len           # the premise, measured

    def hook(**kw):
        calls.append(kw)
        return 0

    sched, served = _setup(monkeypatch, _Model(events, hook), events)
    asyncio.run(sched._run([_job("a", prompt_len, cap)]))
    assert calls[0]["incoming_tokens"] == prompt_len
    assert calls[0]["incoming_tokens"] != max_seq_len   # what the cap term made it
    assert served == ["a"]


def test_an_unnamed_session_protects_the_entry_the_pool_would_serve(monkeypatch):
    """The gate must protect the key `_select_locked` picks, not `session_key`.

    `ChatCompletionRequest.session_key` is `session_id or user or None`, but an
    unnamed turn is pooled under `_auto_session_id(ids)`. Protecting the raw key
    therefore hands `set_budget` `{None}` -- a key the pool never holds -- and
    the cut then evicts strictly by LRU, which under round-robin sessions is
    exactly the entry the next request would have auto-matched (spec §4
    anti-goal 2). Reachable only with `REQUIRE_SESSION_ID` turned off, which
    `app.py` otherwise refuses with 400; the cost is TTFT, not correctness.

    The hook here performs the cut with the set it was handed, so this fails on
    the END STATE of a real pool: with `{None}` the auto-keyed entry is the
    first thing evicted and the junk entry is what survives.
    """
    ids = [7, 8, 9, 10]
    auto = _auto_session_id(ids)
    pool = PrefixCacheStore(budget_bytes=10 ** 9)
    pool.store(auto, ids, _FakeCache(400))        # stored first, so it is LRU
    pool.store("other", [99, 98], _FakeCache(400))
    assert list(pool._pool) == [auto, "other"]
    events, seen = [], []

    def hook(*, incoming_tokens, protect):
        seen.append(set(protect))
        pool.set_budget(500, evict_to=0, protect=protect)
        return 500

    model = _Model(events, hook)
    model._prefix_cache = pool
    sched, served = _setup(monkeypatch, model, events)
    req = ChatCompletionRequest(model="vaayu",
                                messages=[{"role": "user", "content": "hi"}])
    assert req.session_key is None                # the opt-out shape
    asyncio.run(sched._run([Job(req=req, session_key=None, prompt_ids=ids,
                                cap=4, cancel=CancelToken())]))

    assert seen == [{auto}]                       # not {None}
    assert set(pool._pool) == {auto}              # it survived the cut
    assert served == [None]


def test_a_raising_hook_still_serves_the_request(monkeypatch, capsys):
    events = []

    def hook(**kw):
        raise RuntimeError("boom")

    sched, served = _setup(monkeypatch, _Model(events, hook), events)
    asyncio.run(sched._run([_job("a", 10, 4)]))
    assert served == ["a"]
    out = capsys.readouterr().out
    assert "prefix pool re-budget skipped (RuntimeError: boom); the request proceeds." in out


def test_a_model_without_the_hook_is_fine(monkeypatch):
    events = []
    model = _Model(events)
    assert not hasattr(model, "_rebudget_prefix_pool")
    sched, served = _setup(monkeypatch, model, events)
    asyncio.run(sched._run([_job("a", 10, 4)]))
    assert served == ["a"]


def test_the_hook_runs_before_generation_not_after(monkeypatch):
    events = []

    def hook(**kw):
        events.append("hook")
        return 0

    sched, _ = _setup(monkeypatch, _Model(events, hook), events)
    asyncio.run(sched._run([_job("a", 10, 4)]))
    assert events == ["hook", "generate"]


def test_a_raise_in_the_rebudget_does_not_cost_the_vram_refund(monkeypatch):
    events = []

    def hook(**kw):
        events.append("rebudget")
        raise RuntimeError("boom")

    model = _Model(events, hook)
    model._refund_expert_tier = lambda: events.append("refund")
    sched, served = _setup(monkeypatch, model, events)
    asyncio.run(sched._run([_job("a", 10, 4)]))
    assert events == ["refund", "rebudget", "generate"]
    assert served == ["a"]


def test_a_named_session_served_by_auto_match_protects_that_entry(monkeypatch):
    """The SHIPPED-DEFAULTS half of the same rule, and the larger one.

    `_select_locked`'s auto-match branch is NOT gated on `session_id is None`
    (`prefix_cache.py:97`), so with `AUTO_PREFIX_MATCH = True` a request that
    NAMES a session the pool does not hold is still served from another
    session's entry. Protecting `session_key` then protects a key the pool never
    held, and the cut evicts strictly by LRU -- which is the entry this very
    request was about to reuse. Unlike the unnamed case above, this one needs no
    opt-out: `REQUIRE_SESSION_ID` is True here and the request carries an id, so
    it is exactly what `app.py` admits.

    Fails on the END STATE of a real pool: the auto-matchable entry is stored
    first, so it is LRU and is the first thing an unprotected cut takes.
    """
    ids = [7, 8, 9, 10]
    pool = PrefixCacheStore(budget_bytes=10 ** 9)
    pool.store("owner", ids, _FakeCache(400))     # stored first, so it is LRU
    pool.store("junk", [99, 98], _FakeCache(400))
    assert list(pool._pool) == ["owner", "junk"]
    assert pool.peek_key("mine", [7, 8, 9, 11]) == "owner"   # the premise
    events, seen = [], []

    def hook(*, incoming_tokens, protect):
        seen.append(set(protect))
        pool.set_budget(500, evict_to=0, protect=protect)
        return 500

    model = _Model(events, hook)
    model._prefix_cache = pool
    sched, served = _setup(monkeypatch, model, events)
    req = ChatCompletionRequest(model="vaayu", session_id="mine",
                                messages=[{"role": "user", "content": "hi"}])
    assert req.session_key == "mine"              # the shipped-defaults shape
    asyncio.run(sched._run([Job(req=req, session_key="mine",
                                prompt_ids=[7, 8, 9, 11], cap=4,
                                cancel=CancelToken())]))

    assert seen == [{"owner"}]                    # not {"mine"}
    assert set(pool._pool) == {"owner"}           # it survived the cut
    assert served == ["mine"]
