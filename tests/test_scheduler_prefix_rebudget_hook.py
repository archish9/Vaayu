"""Reach: the host prefix-pool re-budget is called at the live request gate.

`BatchScheduler._run` is the gate every served request passes (batched or
serial); `EngineHandle.slot()` has no production caller. These tests drive
`_run` directly with fakes and assert on what the hook itself recorded, not on
timing.
"""
import asyncio

from vaayu.server.engine import CancelToken, EngineHandle
from vaayu.server.scheduler import BatchScheduler, Job
from vaayu.server.schemas import ChatCompletionRequest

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
    assert calls == [{"incoming_tokens": (10 + 4) + (7 + 0),
                      "protect": {"a", "b"}}]
    assert sorted(served) == ["a", "b"]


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
