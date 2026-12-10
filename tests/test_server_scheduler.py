"""The dispatcher: forms batches, and never sends a batch of one through
batched_generate.

Item 1 of the build handoff, and the highest-value rule on the row: Qwen's
admission grants N=1, and driving that single request through batched_generate
measured 573.88 s against 177.14 s serial -- a 3.24x regression for every Qwen
user. It is structural here, not a comment, and this file is what pins it.
"""
import asyncio

import pytest

from vaayu.server.engine import CancelToken, EngineHandle, GenerationResult, QueueFull
from vaayu.server.scheduler import BatchScheduler, Job
from vaayu.server.schemas import ChatCompletionRequest

PLAIN_TEMPLATE = "{% for m in messages %}{{ m.content }}{% endfor %}"


class CharTokenizer:
    chat_template = PLAIN_TEMPLATE
    pad_token_id = 0

    def apply_chat_template(self, messages, **kw):
        return [1] * 10

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)


class RecordingModel:
    """Records which path each run took. batched_generate raises if entered
    at N=1 -- the rule under test."""

    def __init__(self, attn="sdpa"):
        self.max_seq_len = 8192
        self.tokenizer = CharTokenizer()
        self.speculator = None
        self.running_device = "cpu"
        self._vram_plan = object()
        self._active_attn_impl = attn
        self._prefix_cache = None
        self.widths = []

    def batched_generate(self, requests, reclaim=False, should_stop=None):
        if len(requests) == 1:
            raise AssertionError("N=1 must never reach batched_generate")
        self.widths.append(len(requests))
        for i in range(len(requests)):
            yield (i, ord("a") + i)


def _job(session, prompt_ids=None, cap=4):
    req = ChatCompletionRequest(model="vaayu", session_id=session,
                                messages=[{"role": "user", "content": "hi"}])
    return Job(req=req, session_key=session,
               prompt_ids=prompt_ids or [1] * 10, cap=cap,
               cancel=CancelToken())


async def _drain(job):
    seen = []
    while True:
        item = await job.out.get()
        if item is None:
            return seen
        seen.append(item)


def test_a_single_waiting_request_runs_serially(monkeypatch):
    model = RecordingModel()
    engine = EngineHandle(model)
    served = []

    async def fake_stream(req, cancel=None, prepared=None, meter=None):
        served.append(req.session_key)
        yield ("delta", "hi")

    monkeypatch.setattr(engine, "stream", fake_stream)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=512)

    async def go():
        await sched.start()
        job = _job("s0")
        await sched.submit(job)
        out = await _drain(job)
        await sched.stop()
        return out

    out = asyncio.run(go())
    assert served == ["s0"]
    assert model.widths == [], "no batch was formed for one request"
    assert ("delta", "hi") in out
    # The rule itself, not just its side effect: a single job must never even
    # be OFFERED to run_batch, so neither counter can have moved. Without
    # this, an N=1 job routed into run_batch (which raises AssertionError,
    # caught, and falls back to serial) would still satisfy `served` and
    # `widths` above -- this is what actually pins the rule.
    assert sched.gate1_refused == 0 and sched.gate2_refused == 0 and sched.batches_run == 0


def test_max_batch_size_one_never_batches(monkeypatch):
    model = RecordingModel()
    engine = EngineHandle(model)

    async def fake_stream(req, cancel=None, prepared=None, meter=None):
        yield ("delta", "x")

    monkeypatch.setattr(engine, "stream", fake_stream)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=1,
                           prefill_chunk_size=512)

    async def go():
        await sched.start()
        jobs = [_job("s0"), _job("s1")]
        for j in jobs:
            await sched.submit(j)
        for j in jobs:
            await _drain(j)
        await sched.stop()

    asyncio.run(go())
    assert model.widths == [], "MAX_BATCH_SIZE=1 is today's behaviour exactly"
    assert sched.gate1_refused == 0 and sched.gate2_refused == 0 and sched.batches_run == 0


def test_a_non_sdpa_load_disables_batching(monkeypatch):
    """An operator who set flash_attention_2 gets the serialized path, never a
    live assert (build handoff item 2)."""
    model = RecordingModel(attn="flash_attention_2")
    engine = EngineHandle(model)

    async def fake_stream(req, cancel=None, prepared=None, meter=None):
        yield ("delta", "x")

    monkeypatch.setattr(engine, "stream", fake_stream)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=3,
                           prefill_chunk_size=512)
    assert sched.batching_enabled is False

    async def go():
        await sched.start()
        jobs = [_job("s0"), _job("s1")]
        for j in jobs:
            await sched.submit(j)
        for j in jobs:
            await _drain(j)
        await sched.stop()

    asyncio.run(go())
    assert model.widths == []


def test_two_divergent_cold_requests_form_a_batch():
    model = RecordingModel()
    engine = EngineHandle(model)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=4)
    jobs = [_job("s0", prompt_ids=[1, 2, 3] + [10] * 20),
            _job("s1", prompt_ids=[1, 2, 3] + [99] * 20)]

    async def go():
        await sched.start()
        for j in jobs:
            await sched.submit(j)
        out = [await _drain(j) for j in jobs]
        await sched.stop()
        return out

    out = asyncio.run(go())
    assert model.widths == [2]
    assert all(any(k == "delta" for k, _p in o) for o in out)


def test_the_queue_refuses_past_its_depth():
    model = RecordingModel()
    engine = EngineHandle(model)
    sched = BatchScheduler(engine, queue_depth=1, max_batch_size=1,
                           prefill_chunk_size=512)

    async def go():
        # A dispatcher must exist for a submit to be accepted at all (see
        # `submit`'s liveness guard), and neither submit() nor stop() yields
        # before its own first real suspension point, so the loop cannot
        # have picked s0 up before the depth is tested.
        await sched.start()
        await sched.submit(_job("s0"))          # occupies the depth
        with pytest.raises(QueueFull):
            await sched.submit(_job("s1"))
        await sched.stop()

    asyncio.run(go())


def test_a_gate_two_refusal_falls_back_to_serial(monkeypatch):
    """batched_generate re-checks admission at the real width and may still
    refuse. That is a fallback, never a 500."""
    from vaayu.server.logs import current_marker

    model = RecordingModel()

    def refusing(requests, reclaim=False, should_stop=None):
        raise RuntimeError("insufficient VRAM for N=2")
        yield  # pragma: no cover -- makes this a generator function

    model.batched_generate = refusing
    engine = EngineHandle(model)
    served = []
    markers = []

    async def fake_stream(req, cancel=None, prepared=None, meter=None):
        served.append(req.session_key)
        # B2 (final whole-branch review): the fallback loop narrows
        # `_current_sessions` from the whole batch to one member at a time.
        # Without clearing first, `logs.set_current_sessions` reads that as
        # an overlapping second generation, latches `_attribution_lost`, and
        # every marker for the rest of this designed serial retry comes back
        # `('*', ())` -- an unattributable "invariant violation" the
        # dispatcher itself caused.
        markers.append(current_marker())
        yield ("delta", "s")

    monkeypatch.setattr(engine, "stream", fake_stream)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=4)
    jobs = [_job("s0", prompt_ids=[1, 2, 3] + [10] * 20),
            _job("s1", prompt_ids=[1, 2, 3] + [99] * 20)]

    async def go():
        await sched.start()
        for j in jobs:
            await sched.submit(j)
        out = [await _drain(j) for j in jobs]
        await sched.stop()
        return out

    out = asyncio.run(go())
    assert served == ["s0", "s1"], "both ran, serially, after the refusal"
    assert markers == [("s0", ("s0",)), ("s1", ("s1",))], (
        "each fallback job must be attributed to its OWN session, not the "
        f"unattributable '*' marker -- got {markers!r}")
    assert sched.gate2_refused >= 1 and sched.gate1_refused == 0
    assert all(any(k == "delta" for k, _p in o) for o in out)
    assert all(not any(k == "error" for k, _p in o) for o in out), (
        "the refusal must never reach a client -- only the serial retry's "
        "own output may")


def test_prepared_is_passed_through_on_the_streaming_path(monkeypatch):
    """Correction 1: _run_serial must not re-render the chat template and
    re-tokenize a prompt the route already tokenized."""
    model = RecordingModel()
    engine = EngineHandle(model)
    seen = []

    async def fake_stream(req, cancel=None, prepared=None, meter=None):
        seen.append(prepared)
        yield ("delta", "x")

    monkeypatch.setattr(engine, "stream", fake_stream)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=512)

    async def go():
        await sched.start()
        job = _job("s0")
        job.prepared = ([1, 2, 3], 4)
        await sched.submit(job)
        await _drain(job)
        await sched.stop()

    asyncio.run(go())
    assert seen == [([1, 2, 3], 4)]


def test_stream_false_routes_to_generate(monkeypatch):
    """Correction 2: a non-streaming job calls engine.generate() (its own
    speculative dispatch, a stream=false requests.jsonl row), never
    engine.stream()."""
    model = RecordingModel()
    engine = EngineHandle(model)
    calls = []

    async def fake_generate(req, cancel=None, prepared=None, meter=None):
        calls.append(req.session_key)
        return GenerationResult(text="hi", prompt_tokens=1, completion_tokens=1,
                                finish_reason="stop")

    async def fake_stream(req, cancel=None, prepared=None, meter=None):
        raise AssertionError("stream=False must not call stream()")
        yield  # pragma: no cover -- makes this a generator function

    monkeypatch.setattr(engine, "generate", fake_generate)
    monkeypatch.setattr(engine, "stream", fake_stream)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=512)

    async def go():
        await sched.start()
        job = _job("s0")
        job.stream = False
        await sched.submit(job)
        out = await _drain(job)
        await sched.stop()
        return out

    out = asyncio.run(go())
    assert calls == ["s0"]
    assert any(kind == "final" for kind, _p in out)


def test_depth_counts_the_running_batch(monkeypatch):
    """Correction 3: depth must count the batch that is already running, not
    only the waiting queue -- the same promise today's slot() makes."""
    model = RecordingModel()
    engine = EngineHandle(model)
    resume = asyncio.Event()

    async def fake_stream(req, cancel=None, prepared=None, meter=None):
        yield ("delta", "x")
        await resume.wait()

    monkeypatch.setattr(engine, "stream", fake_stream)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=512)

    async def go():
        await sched.start()
        job = _job("s0")
        await sched.submit(job)
        # The first delta can only exist once _run has started (and set
        # `_running`), so this is a synchronisation point, not a guess.
        first = await job.out.get()
        depth_while_running = sched.depth
        resume.set()
        while True:
            item = await job.out.get()
            if item is None:
                break
        await sched.stop()
        return first, depth_while_running

    first, depth_while_running = asyncio.run(go())
    assert first == ("delta", "x")
    assert depth_while_running == 1, "the running job must still count"


def test_an_empty_first_delta_does_not_stall_other_members():
    """Critical 1's regression test. A member whose first token decodes to
    an empty delta (EOS decoded away, a half multi-byte character, a stop
    match, an immediately-retiring cap) must not hold every other member's
    real output back until the whole batch finishes -- run_batch forwards
    live, per item, straight onto the real queues, with no buffering stage
    in between.

    Job 0 gets exactly one token (0xFFFD -- CharTokenizer.decode joins it as
    the U+FFFD replacement character, which _Detok.feed treats as a split
    multi-byte character and answers with "", so nothing is ever queued for
    it) and cap=1 retires it there; job 0 gets nothing else until run_batch's
    very last step (its "final" + None, once the ENTIRE batch is done). Job
    1 keeps producing real tokens throughout. If job 1's first delta is only
    observable AFTER job 0 has already produced something, the two are being
    held together rather than forwarded independently.
    """
    class HalfCharModel(RecordingModel):
        def batched_generate(self, requests, reclaim=False, should_stop=None):
            self.widths.append(len(requests))
            yield (0, 0xFFFD)
            for ch in "zyx":
                yield (1, ord(ch))

    model = HalfCharModel()
    engine = EngineHandle(model)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=4)
    jobs = [_job("s0", prompt_ids=[1, 2, 3] + [10] * 20, cap=1),
            _job("s1", prompt_ids=[1, 2, 3] + [99] * 20, cap=8)]

    async def go():
        await sched.start()
        for j in jobs:
            await sched.submit(j)
        first1 = await asyncio.wait_for(jobs[1].out.get(), timeout=5)
        job0_untouched = jobs[0].out.empty()
        for j in jobs:
            while True:
                item = await j.out.get()
                if item is None:
                    break
        await sched.stop()
        return first1, job0_untouched

    first1, job0_untouched = asyncio.run(go())
    assert first1 == ("delta", "z")
    assert job0_untouched, (
        "job 0 (empty first delta, then nothing until the batch's very end) "
        "must still be untouched when job 1's first real delta arrives")


def test_cancelling_the_dispatch_task_ends_it(monkeypatch):
    """Regression test for review finding B (2026-09-08).

    Task 8 wires this scheduler into the app lifespan; whatever mechanism it
    uses to stop the dispatcher, a cancelled dispatch task must actually end
    rather than swallow the CancelledError and keep looping -- otherwise
    shutdown hangs forever waiting for a task that never finishes.

    `fake_stream` yields one delta then blocks "forever" on `hang`, so the
    task is genuinely suspended mid-run (inside _run_serial's own stream()
    consumption) when the test cancels it.
    """
    model = RecordingModel()
    engine = EngineHandle(model)
    hang = asyncio.Event()

    async def fake_stream(req, cancel=None, prepared=None, meter=None):
        yield ("delta", "x")
        await hang.wait()

    monkeypatch.setattr(engine, "stream", fake_stream)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=512)

    async def go():
        await sched.start()
        job = _job("s0")
        await sched.submit(job)
        first = await job.out.get()          # proves _run has actually started
        sched._task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(sched._task, timeout=5)
        rest = []
        while not job.out.empty():
            rest.append(job.out.get_nowait())
        return first, rest

    first, rest = asyncio.run(go())
    assert first == ("delta", "x")
    assert any(k == "error" for k, _p in rest), (
        "the batch's own client must still be notified before the "
        "dispatcher ends")
    assert None in rest, "and still get a sentinel"


def test_a_job_cancelled_while_queued_still_gets_a_sentinel():
    """Regression test for review finding C (2026-09-08).

    `_form` drops an already-cancelled job before it can become a batch
    member (it would waste a real batch slot on a stream nobody is
    listening to). It must still deliver the job's sentinel -- Task 8's
    non-streaming route awaits `job.out.get()` after its own disconnect
    watcher fires, and a job dropped with nothing written to its queue
    would leave that await hanging forever.
    """
    model = RecordingModel()
    engine = EngineHandle(model)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=512)
    job = _job("s0")
    job.cancel.cancel()
    sched._waiting.append(job)

    async def go():
        members = await sched._form()
        out = await asyncio.wait_for(_drain(job), timeout=5)
        return members, out

    members, out = asyncio.run(go())
    assert members == []
    assert sched._waiting == []
    assert out == []


def test_a_job_still_queued_when_the_dispatcher_stops_still_gets_a_sentinel(monkeypatch):
    """Regression test for review finding 1 (2026-09-08).

    Finding C's failure mode (a queued job dropped with nothing written to
    its queue) by a different route: a job still sitting in `_waiting` when
    the dispatch loop exits -- graceful stop() with requests still queued,
    or a re-raised CancelledError leaving mid-iteration -- must still get a
    sentinel. Every job that ever entered submit() must end with one.

    `running_job` is submitted and drained to completion FIRST, which
    parks the dispatch loop on `_arrived.wait()` (nothing left in
    `_waiting`, `_stopping` still False). `submit()` and `stop()` are then
    both synchronous up to their own first real suspension point (neither
    has an `await` that yields control before it), so `queued_job` is
    guaranteed to still be sitting in `_waiting`, never picked up, at the
    instant `_stopping` becomes True.
    """
    model = RecordingModel()
    engine = EngineHandle(model)

    async def fake_stream(req, cancel=None, prepared=None, meter=None):
        yield ("delta", "x")

    monkeypatch.setattr(engine, "stream", fake_stream)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=1,
                           prefill_chunk_size=512)

    async def go():
        await sched.start()
        running_job = _job("s0")
        await sched.submit(running_job)
        await _drain(running_job)
        queued_job = _job("s1")
        await sched.submit(queued_job)
        await sched.stop()
        return await asyncio.wait_for(_drain(queued_job), timeout=5)

    out = asyncio.run(go())
    assert any(k == "dispatch_error" for k, _p in out), (
        "a job dropped this way gets an error item, not silence -- and it "
        "must be a DISPATCH error: the engine never ran, so no "
        "requests.jsonl row exists and the route still owes one")
    assert not any(k == "error" for k, _p in out), (
        "an ordinary ('error', ...) tells the route the engine already "
        "wrote this request's row, and nothing did")


def test_stop_after_the_dispatch_task_was_cancelled_returns_cleanly():
    """Regression test for review finding 2 (2026-09-08).

    Once the dispatch task has been cancelled directly (Task 8's
    app-lifespan path, not stop()'s own cooperative one), `stop()`'s bare
    `await self._task` re-raises that CancelledError and never clears
    `self._task` -- surfacing in the lifespan's shutdown code as an
    exception. `stop()` must return cleanly and leave `_task` cleared
    regardless of which path cancelled the dispatcher.
    """
    model = RecordingModel()
    engine = EngineHandle(model)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=512)

    async def go():
        await sched.start()
        sched._task.cancel()
        await asyncio.wait_for(sched.stop(), timeout=5)
        return sched._task

    task_after = asyncio.run(go())
    assert task_after is None


def test_submit_after_stop_refuses_rather_than_enqueueing():
    """Regression test for review finding 1 (2026-09-08).

    `submit()` had no liveness guard: it appended to `_waiting` and set
    `_arrived` whether or not a dispatcher was alive to drain it. A request
    racing the app lifespan's shutdown lands here -- and its
    `await job.out.get()` would then wait forever on a queue nobody owns.
    The honest answer is a refusal (QueueFull -> 503), not a hang.
    """
    model = RecordingModel()
    engine = EngineHandle(model)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=512)

    async def go():
        await sched.start()
        await sched.stop()
        with pytest.raises(QueueFull):
            await sched.submit(_job("s0"))
        assert sched._waiting == [], "and nothing was left behind in the queue"

    asyncio.run(go())


def test_submit_refuses_once_the_dispatch_task_has_died(monkeypatch):
    """Regression test for review finding 1 (2026-09-08), second route.

    An exception escaping `_form`/`_admit` kills the dispatch task, and
    `start()` deliberately does not resurrect it (`start()` only checks
    `self._task is None`). Every LATER request would then hang forever.
    A dead dispatcher must be a loud refusal.
    """
    model = RecordingModel()
    engine = EngineHandle(model)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=512)

    def exploding_form():
        raise RuntimeError("boom in formation")

    monkeypatch.setattr(sched, "_form", exploding_form)

    async def go():
        await sched.start()
        first = _job("s0")
        await sched.submit(first)
        # The loop's own finally still strands `first` with a sentinel...
        await asyncio.wait_for(_drain(first), timeout=5)
        assert sched._task.done(), "the dispatch task died, as this test needs"
        with pytest.raises(RuntimeError):
            await sched._task          # retrieve it; don't warn at GC
        # ...but the NEXT request must be refused, not silently queued.
        with pytest.raises(QueueFull):
            await sched.submit(_job("s1"))
        assert sched._waiting == []

    asyncio.run(go())


def test_stop_propagates_the_callers_own_cancellation(monkeypatch):
    """Regression test for review finding 2 (2026-09-08).

    `except asyncio.CancelledError: pass` cannot tell "the dispatch task was
    cancelled" (finding 2 of the previous round -- still swallowed) from
    "the coroutine calling stop() was ITSELF cancelled". Swallowing the
    latter breaks cancellation for the app lifespan: the shutdown coroutine
    would sail on as though it had never been cancelled.
    """
    model = RecordingModel()
    engine = EngineHandle(model)
    blocked = asyncio.Event()

    async def fake_stream(req, cancel=None, prepared=None, meter=None):
        yield ("delta", "x")
        await blocked.wait()             # never set: the batch never finishes

    monkeypatch.setattr(engine, "stream", fake_stream)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=512)

    async def go():
        await sched.start()
        dispatch_task = sched._task
        job = _job("s0")
        await sched.submit(job)
        await job.out.get()              # proves _run is under way and stuck
        stopper = asyncio.ensure_future(sched.stop())
        await asyncio.sleep(0.05)        # let stop() reach `await task`
        assert not stopper.done()
        stopper.cancel()                 # cancel the CALLER of stop()
        with pytest.raises(asyncio.CancelledError):
            await stopper
        dispatch_task.cancel()           # test cleanup only
        try:
            await dispatch_task
        except asyncio.CancelledError:
            pass

    asyncio.run(go())


def test_gate_one_never_narrows_a_batch_gate_two_would_admit(monkeypatch):
    """B1 (final whole-branch review): `_admit`'s own pricing (gate 1) must
    not be a STRICTER filter than `batched_generate`'s admission (gate 2,
    vaayu_base.py:5302), which always adds `expert_giveback_bytes` at N>1.
    Sized so free VRAM alone admits only one of these two streams -- the
    pre-fix behaviour, confirmed below via a direct `plan_batch` call with
    `giveback=False` -- while free VRAM plus the expert cache's giveback
    entitlement admits both. This is the exact MiniMax collapse-to-one B1
    named: a giveback-blind gate 1 sitting in front of a giveback-aware
    gate 2.
    """
    import types

    from vaayu import batch as B

    n_layers, n_kv_heads, head_dim = 4, 2, 8
    per_stream = B.kv_bytes_for(1100, n_layers, n_kv_heads, head_dim, "bf16")
    floor = 1000
    giveback = per_stream
    free = B._VRAM_SAFETY_BYTES + int(1.5 * per_stream)

    monkeypatch.setattr(B.torch.cuda, "mem_get_info",
                        lambda *a, **k: (int(free), int(64 * 1024 ** 3)),
                        raising=False)

    model = RecordingModel()
    model.device = "cuda:0"
    model.config = types.SimpleNamespace(
        num_hidden_layers=n_layers, num_key_value_heads=n_kv_heads,
        num_attention_heads=n_kv_heads, hidden_size=head_dim * n_kv_heads)
    model.kv_cache_mode = "bf16"
    model._expert_vram_cache = types.SimpleNamespace(budget_bytes=giveback + floor)
    model._moe_geometry = {"working_set_bytes": floor}

    engine = EngineHandle(model)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=512)

    jobs = [_job("s0", prompt_ids=[1] * 1000, cap=100),
            _job("s1", prompt_ids=[2] * 1000, cap=100)]

    # Prove the fixture actually reproduces the collapse: giveback-blind
    # pricing (today's plan_batch default) admits only one of the two.
    reqs = [B.BatchRequest(prompt_ids=j.prompt_ids, max_new_tokens=j.cap)
            for j in jobs]
    blind_admitted, _ = B.plan_batch(model, reqs)
    assert len(blind_admitted) == 1, (
        "fixture must reproduce the giveback-blind collapse to width 1")

    admitted = sched._admit(jobs)
    assert len(admitted) == 2, (
        "gate 1 narrowed a batch gate 2 would admit")
    assert sched.gate1_refused == 0


# ── formation timing: the coalescing window ─────────────────────────────────
#
# Found 2026-09-09 by T10's dense smoke, and it is why every test above passes
# while the SERVER never batched: those tests submit both jobs before the
# dispatcher's first loop iteration, so the interleaving a real HTTP server
# produces is exactly what they do not exercise. `submit()` sets `_arrived` on
# the FIRST job, and without a window `_form` then runs it alone -- so two
# clients posting simultaneously serialize, and two steady clients anti-phase
# lock (A waits while B runs, B finishes, A runs alone, B re-posts during A's
# run, forever). Measured on Llama-3.2-1B through the real server: 2 clients,
# turn 2, batch=None on 3 of 3 runs.

def _interleaved_scheduler(monkeypatch, **kw):
    model = RecordingModel()
    engine = EngineHandle(model)

    async def fake_stream(req, cancel=None, prepared=None, meter=None):
        yield ("delta", "x")

    monkeypatch.setattr(engine, "stream", fake_stream)
    return model, BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                                 prefill_chunk_size=4, **kw)


def test_an_arrival_during_the_window_joins_the_batch(monkeypatch):
    """The wake-up race. The dispatcher is already parked on `_arrived` when
    the first job lands, so without a window it forms a batch of one before
    the second client's request is even parsed."""
    model, sched = _interleaved_scheduler(monkeypatch, batch_wait_s=0.5)

    async def go():
        await sched.start()
        a = _job("s0", prompt_ids=[1, 2, 3] + [10] * 20)
        await sched.submit(a)
        await asyncio.sleep(0.02)        # let the dispatcher actually wake
        b = _job("s1", prompt_ids=[1, 2, 3] + [99] * 20)
        await sched.submit(b)
        out = [await _drain(a), await _drain(b)]
        await sched.stop()
        return out

    out = asyncio.run(go())
    assert model.widths == [2], "the second arrival must join, not serialize"
    assert all(any(k == "delta" for k, _p in o) for o in out)


def test_a_lone_request_is_released_when_the_window_expires(monkeypatch):
    """The window is a CEILING on added latency, not a wait for a partner that
    never comes: one client at an idle server still runs."""
    model, sched = _interleaved_scheduler(monkeypatch, batch_wait_s=0.05)

    async def go():
        await sched.start()
        a = _job("s0")
        t0 = asyncio.get_running_loop().time()
        await sched.submit(a)
        await _drain(a)
        elapsed = asyncio.get_running_loop().time() - t0
        await sched.stop()
        return elapsed

    elapsed = asyncio.run(go())
    assert model.widths == []
    assert 0.05 <= elapsed < 1.0, f"released after the window, not before: {elapsed}"


def test_a_full_batch_does_not_wait_out_the_window(monkeypatch):
    """Reaching max_batch_size ends the wait immediately -- the window costs
    nothing when the load is already there."""
    model, sched = _interleaved_scheduler(monkeypatch, batch_wait_s=5.0)

    async def go():
        await sched.start()
        jobs = [_job("s0", prompt_ids=[1, 2, 3] + [10] * 20),
                _job("s1", prompt_ids=[1, 2, 3] + [99] * 20)]
        t0 = asyncio.get_running_loop().time()
        for j in jobs:
            await sched.submit(j)
        for j in jobs:
            await _drain(j)
        elapsed = asyncio.get_running_loop().time() - t0
        await sched.stop()
        return elapsed

    elapsed = asyncio.run(go())
    assert model.widths == [2]
    assert elapsed < 4.0, f"a full batch waited out the window: {elapsed}"


def test_the_window_is_off_when_batching_is(monkeypatch):
    """MAX_BATCH_SIZE=1 is today's behaviour EXACTLY -- including its latency.
    A server that cannot batch must not pay a coalescing delay."""
    model = RecordingModel()
    engine = EngineHandle(model)

    async def fake_stream(req, cancel=None, prepared=None, meter=None):
        yield ("delta", "x")

    monkeypatch.setattr(engine, "stream", fake_stream)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=1,
                           prefill_chunk_size=512, batch_wait_s=5.0)

    async def go():
        await sched.start()
        a = _job("s0")
        t0 = asyncio.get_running_loop().time()
        await sched.submit(a)
        await _drain(a)
        elapsed = asyncio.get_running_loop().time() - t0
        await sched.stop()
        return elapsed

    elapsed = asyncio.run(go())
    assert elapsed < 1.0, f"MAX_BATCH_SIZE=1 waited: {elapsed}"


def test_a_re_submitting_client_rejoins_instead_of_anti_phase_locking(monkeypatch):
    """The anti-phase lock, which is separate from the wake-up race: two steady
    clients alternate one-waiting-at-a-time forever, so neither ever meets the
    other in `_waiting`. The window closes it whenever the partner's turnaround
    is shorter than the window -- and does not pretend to close it when the
    partner takes seconds to come back (that needs continuous batching)."""
    model, sched = _interleaved_scheduler(monkeypatch, batch_wait_s=0.5)

    async def client(session, start_delay):
        await asyncio.sleep(start_delay)
        for _turn in range(2):
            j = _job(session, prompt_ids=[1, 2, 3] + [ord(session[-1])] * 20)
            await sched.submit(j)
            await _drain(j)

    async def go():
        await sched.start()
        # Staggered starts put the two clients out of phase on purpose: this
        # is the shape that produced batch=None forever on the real server.
        await asyncio.gather(client("s0", 0.0), client("s1", 0.03))
        await sched.stop()

    asyncio.run(go())
    assert 2 in model.widths, f"never re-formed a batch: widths={model.widths}"


def test_a_fallback_member_the_engine_never_ran_gets_a_dispatch_error(monkeypatch):
    """The third path onto the "no requests.jsonl row" hole (CLAUDE.md
    section 6 pending bug, 2026-09-09): gate 2 refuses, `_run` falls back to
    serial, and `_run_serial(members[0])` re-raises a BaseException (a real
    cancellation, per its own docstring). `members[1..N-1]` then never run
    at all -- their only item is `_dispatch_loop`'s own fan-out. That item
    must say so, or the route reads it as an ordinary engine error and
    assumes a row it never got.

    Job 0 is the contrast: its engine call DID start, so its ("error", ...)
    is an engine item and `engine.stream`'s `finally` wrote its row.
    """
    model = RecordingModel()

    def refusing(requests, reclaim=False, should_stop=None):
        raise RuntimeError("insufficient VRAM for N=2")
        yield  # pragma: no cover -- makes this a generator function

    model.batched_generate = refusing
    engine = EngineHandle(model)
    served = []

    async def fake_stream(req, cancel=None, prepared=None, meter=None):
        served.append(req.session_key)
        raise asyncio.CancelledError()
        yield  # pragma: no cover -- makes this an async generator function

    monkeypatch.setattr(engine, "stream", fake_stream)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=4)
    jobs = [_job("s0", prompt_ids=[1, 2, 3] + [10] * 20),
            _job("s1", prompt_ids=[1, 2, 3] + [99] * 20)]

    async def go():
        await sched.start()
        for j in jobs:
            await sched.submit(j)
        out = [await asyncio.wait_for(_drain(j), timeout=5) for j in jobs]
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(sched._task, timeout=5)
        return out

    out = asyncio.run(go())
    assert served == ["s0"], "member 1 must never have reached the engine"
    assert any(k == "error" for k, _p in out[0]), (
        "member 0's engine call started and raised -- an ENGINE error, whose "
        "row engine.stream() wrote from its own finally")
    assert [k for k, _p in out[1]] == ["dispatch_error"], (
        "member 1 got only the dispatcher's fan-out; it must be marked as "
        f"one so its route still writes the row -- got {out[1]!r}")


# ── D2 task 5d: the tier refund fires at the scheduler's live gate ──────────
# `engine.slot()` has no production caller since P10; `_run` is the gate every
# served request passes through. These drive the SCHEDULER, not slot().

def _run_one_job_through_scheduler(model, monkeypatch, on_generate=None):
    engine = EngineHandle(model)

    async def fake_stream(req, cancel=None, prepared=None, meter=None):
        if on_generate:
            on_generate()
        yield ("delta", "hi")

    monkeypatch.setattr(engine, "stream", fake_stream)
    sched = BatchScheduler(engine, queue_depth=8, max_batch_size=2,
                           prefill_chunk_size=512)

    async def go():
        await sched.start()
        job = _job("s0")
        await sched.submit(job)
        await _drain(job)
        await sched.stop()

    asyncio.run(go())


def test_the_scheduler_refunds_an_outstanding_cut_before_the_generation(monkeypatch):
    import torch
    from tests.test_vram_budget import _FakeTier, _fake_model, _patch_free
    GiB = 1024 ** 3
    tier = _FakeTier(usage=0, budget=1 * GiB - 500 * 1024 ** 2)   # cut, then capped
    _patch_free(monkeypatch, free=8 * GiB)
    m = _fake_model(tier=tier, planned=3 * GiB)
    m._rebase_cut = 2 * GiB
    m._vram_plan = object()
    seen = {}
    # No prefill pass runs (m.forward is never called): only the gate can refund.
    _run_one_job_through_scheduler(
        m, monkeypatch, on_generate=lambda: seen.update(
            budget=tier.budget_bytes, cut=m._rebase_cut))
    assert seen == {"budget": 3 * GiB - 500 * 1024 ** 2, "cut": 0}, seen  # relative, before generating
    assert m._rebase_cut == 0 and len(tier.set_budget_calls) == 1


def test_the_scheduler_refund_is_a_noop_with_nothing_outstanding(monkeypatch):
    from tests.test_vram_budget import _FakeTier, _fake_model, _patch_free
    GiB = 1024 ** 3
    tier = _FakeTier(usage=0, budget=3 * GiB)
    _patch_free(monkeypatch, free=8 * GiB)
    m = _fake_model(tier=tier, planned=3 * GiB)
    m._rebase_cut = 0
    m._vram_plan = object()
    _run_one_job_through_scheduler(m, monkeypatch)
    assert tier.set_budget_calls == []


def test_the_scheduler_tolerates_a_model_without_the_helper(monkeypatch):
    _run_one_job_through_scheduler(RecordingModel(), monkeypatch)


def test_a_raising_refund_cannot_fail_the_request(monkeypatch, capsys):
    """The serial N=1 path has no `try` in `_run`: a refund that raised would
    escape the scheduler task and strand the job. It must be swallowed with one
    named line, and the generation must still run."""
    from tests.test_vram_budget import _FakeTier, _fake_model, _patch_free
    GiB = 1024 ** 3
    tier = _FakeTier(usage=0, budget=3 * GiB)
    _patch_free(monkeypatch, free=8 * GiB)
    m = _fake_model(tier=tier, planned=3 * GiB)
    m._vram_plan = object()

    def _boom():
        raise RuntimeError("set_budget exploded")
    m._refund_expert_tier = _boom
    ran = []
    _run_one_job_through_scheduler(m, monkeypatch,
                                   on_generate=lambda: ran.append(1))
    assert ran == [1]
    assert "tier refund skipped (RuntimeError: set_budget exploded)" in capsys.readouterr().out


# ── a seeded request never joins a batch ─────────────────────────────────────


def _seeded_job(session, seed):
    j = _job(session, prompt_ids=[1, 2, 3] + [7] * 20)
    j.req = ChatCompletionRequest(model="vaayu", session_id=session, seed=seed,
                                  messages=[{"role": "user", "content": "hi"}])
    return j


def _form_with(jobs):
    sched = BatchScheduler(EngineHandle(RecordingModel()), queue_depth=8,
                           max_batch_size=4, prefill_chunk_size=4)
    sched._waiting.extend(jobs)
    return sched, asyncio.run(sched._form())


@pytest.mark.parametrize("seed", [0, 7])
def test_a_seeded_head_runs_alone(seed):
    a = _seeded_job("s0", seed)
    b = _job("s1", prompt_ids=[1, 2, 3] + [99] * 20)
    sched, members = _form_with([a, b])
    assert members == [a]
    assert sched._formation_attempts == 0, "a seeded head is not a formation attempt"


def test_a_seeded_second_job_is_left_out_of_the_batch():
    a = _job("s0", prompt_ids=[1, 2, 3] + [10] * 20)
    b = _job("s1", prompt_ids=[1, 2, 3] + [99] * 20)
    c = _seeded_job("s2", 0)
    _sched, members = _form_with([a, b, c])
    assert members == [a, b]


def test_a_seeded_second_job_leaves_the_head_alone():
    a = _job("s0")
    b = _seeded_job("s1", 3)
    _sched, members = _form_with([a, b])
    assert members == [a]


def test_two_unseeded_jobs_still_batch():
    a = _job("s0", prompt_ids=[1, 2, 3] + [10] * 20)
    b = _job("s1", prompt_ids=[1, 2, 3] + [99] * 20)
    _sched, members = _form_with([a, b])
    assert members == [a, b]
