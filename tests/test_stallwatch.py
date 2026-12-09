import threading

import pytest

from vaayu.server.stallwatch import ProgressEstimate, StallWatch, derive_gap

K = dict(matched_fraction=0.0, min_positions=64)


def test_s_per_position_is_an_ema_over_completed_requests():
    est = ProgressEstimate()
    assert est.s_per_position() is None
    est.note_request(ttft_s=2.0, new_positions=1000, tokens=10, wall_s=7.0, **K)
    assert est.s_per_position() == pytest.approx(0.002)
    est.note_request(ttft_s=4.0, new_positions=1000, tokens=10, wall_s=9.0, **K)
    # EMA with alpha 0.3: 0.002 + 0.3*(0.004-0.002); a plain "latest sample" would be 0.004
    assert est.s_per_position() == pytest.approx(0.0026)


def test_s_per_token_is_an_ema_of_decode_time_per_extra_token():
    est = ProgressEstimate()
    assert est.s_per_token() is None
    est.note_request(ttft_s=2.0, new_positions=1000, tokens=11, wall_s=7.0, **K)
    assert est.s_per_token() == pytest.approx(0.5)
    est.note_request(ttft_s=2.0, new_positions=1000, tokens=11, wall_s=12.0, **K)
    assert est.s_per_token() == pytest.approx(0.65)   # 0.5 + 0.3*(1.0-0.5)
    one = ProgressEstimate()  # a single token has no decode interval
    one.note_request(ttft_s=2.0, new_positions=1000, tokens=1, wall_s=2.0, **K)
    assert one.s_per_token() is None and one.s_per_position() == pytest.approx(0.002)


def test_a_null_ttft_contributes_nothing():
    est = ProgressEstimate()
    # tokens>1 and positions>0, so only the ttft guard keeps this out of both EMAs
    est.note_request(ttft_s=None, new_positions=1000, tokens=5, wall_s=3.0, **K)
    assert est.s_per_position() is None
    assert est.s_per_token() is None


def test_a_prefix_hit_or_a_tiny_tail_is_not_a_per_position_sample():
    est = ProgressEstimate()
    # 13940-token prompt, 13915 matched: ttft is the KV restore, not 25 positions' work
    est.note_request(ttft_s=9.135, new_positions=25, tokens=5, wall_s=11.0,
                     matched_fraction=0.998, min_positions=64)
    assert est.s_per_position() is None
    est.note_request(ttft_s=9.0, new_positions=1000, tokens=5, wall_s=11.0,
                     matched_fraction=0.5, min_positions=64)      # boundary: >= 0.5 excluded
    assert est.s_per_position() is None
    est.note_request(ttft_s=0.5, new_positions=63, tokens=5, wall_s=11.0,
                     matched_fraction=0.0, min_positions=64)      # below min_positions
    assert est.s_per_position() is None
    assert est.s_per_token() is not None                         # decode is not filtered
    est.note_request(ttft_s=2.0, new_positions=64, tokens=5, wall_s=11.0,
                     matched_fraction=0.49, min_positions=64)     # both boundaries admit
    assert est.s_per_position() == pytest.approx(2.0 / 64)


def test_min_positions_is_clamped_to_the_measured_floor():
    est = ProgressEstimate()
    est.note_request(ttft_s=9.135, new_positions=25, tokens=5, wall_s=11.0,
                     matched_fraction=0.0, min_positions=1)
    assert est.s_per_position() is None          # a caller's 1 cannot readmit a 25-position tail
    est.note_request(ttft_s=0.64, new_positions=64, tokens=5, wall_s=11.0,
                     matched_fraction=0.0, min_positions=1)
    assert est.s_per_position() == pytest.approx(0.01)


def _measured():
    est = ProgressEstimate()
    est.note_request(ttft_s=2.0, new_positions=1000, tokens=11, wall_s=7.0, **K)  # 0.002 s/pos, 0.5 s/tok
    return est


G = dict(margin=3.0, prefill_floor_s=10.0, decode_floor_s=5.0)


def test_prefill_gap_is_margin_times_positions_times_cost_above_the_floor():
    est = _measured()
    assert derive_gap(est, 30000, phase="prefill", **G) == pytest.approx(180.0)
    assert derive_gap(est, 100, phase="prefill", **G) == 10.0     # floor wins (0.6 s)


def test_decode_gap_is_margin_times_token_cost_above_the_floor():
    est = _measured()
    assert derive_gap(est, 30000, phase="decode", **G) == 5.0     # 1.5 s < floor
    assert derive_gap(est, 30000, phase="decode", margin=30.0, prefill_floor_s=10.0,
                      decode_floor_s=5.0) == pytest.approx(15.0)


def test_with_nothing_measured_each_phase_falls_back_to_its_own_floor():
    e = ProgressEstimate()
    assert derive_gap(e, 30000, phase="prefill", **G) == 10.0
    assert derive_gap(e, 30000, phase="decode", **G) == 5.0


def test_the_gap_does_not_depend_on_a_request_cap():
    import inspect
    assert "cap" not in inspect.signature(derive_gap).parameters


class FakeDumper:
    def __init__(self):
        self.scheduled, self.cancelled, self.dumps = [], 0, []

    def dump_traceback_later(self, timeout, repeat=False, file=None, exit=False):
        self.scheduled.append((timeout, repeat))

    def cancel_dump_traceback_later(self):
        self.cancelled += 1

    def dump_traceback(self, file=None, all_threads=True):
        self.dumps.append(all_threads)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _watch(tmp_path, d, clock=None, est=None, **kw):
    return StallWatch(run_dir=tmp_path, est=est or ProgressEstimate(), margin=3.0,
                      prefill_floor_s=10.0, decode_floor_s=5.0, dumper=d,
                      clock=clock or Clock(), **kw)


def test_arm_schedules_the_prefill_gap_and_disarm_cancels_it(tmp_path):
    d = FakeDumper()
    w = _watch(tmp_path, d)
    w.arm("chatcmpl-a", new_positions=10)
    assert d.scheduled == [(10.0, True)]
    w.disarm()
    assert d.cancelled == 1


def test_each_token_rearms_the_c_timer_with_the_decode_gap(tmp_path):
    d = FakeDumper()
    w = _watch(tmp_path, d, est=_measured())
    w.arm("r", new_positions=30000)
    assert d.scheduled == [(180.0, True)]
    w.note_token()                       # first token: always re-arms, now with the decode gap
    assert d.scheduled == [(180.0, True), (5.0, True)]
    w.disarm()


def test_rearm_is_throttled_to_once_per_a_quarter_gap(tmp_path):
    d, clock = FakeDumper(), Clock()
    w = _watch(tmp_path, d, clock, est=_measured())          # decode gap 5 s -> quarter 1.25 s
    w.arm("r", new_positions=100)
    w.note_token()                                           # t=0: the re-arm
    for t in (0.1, 0.5, 1.0, 1.2):
        clock.t = t
        w.note_token()                                       # inside one gap/4: no re-arm
    assert d.scheduled == [(10.0, True), (5.0, True)]
    clock.t = 1.25
    w.note_token()                                           # past it: second re-arm
    assert d.scheduled == [(10.0, True), (5.0, True), (5.0, True)]
    assert w._last_progress == 1.25                          # python arm still sees every token
    w.disarm()


def test_the_estimate_is_exposed_for_the_row_writer(tmp_path):
    est = ProgressEstimate()
    assert _watch(tmp_path, FakeDumper(), est=est).est is est


def test_the_python_arm_dumps_when_no_token_has_arrived_for_the_decode_gap(tmp_path):
    d, clock = FakeDumper(), Clock()
    w = _watch(tmp_path, d, clock, est=_measured())          # decode gap 5 s
    w.arm("chatcmpl-a", new_positions=100)
    clock.t = 1.0
    w.note_token()
    clock.t = 5.0
    w._check()
    assert w.dumps_written == 0                              # 4 s < 5 s
    clock.t = 7.0
    w._check()
    w._check()                                               # at most once per request
    assert w.dumps_written == 1 and d.dumps == [True]
    w.disarm()
    assert "stallwatch python-arm request_id=chatcmpl-a" in (tmp_path / "stalls.log").read_text()


def test_a_token_resets_the_gap(tmp_path):
    d, clock = FakeDumper(), Clock()
    w = _watch(tmp_path, d, clock, est=_measured())
    w.arm("r", new_positions=100)
    for t in (4.0, 8.0, 12.0):
        clock.t = t
        w.note_token()
        w._check()
    assert w.dumps_written == 0
    w.disarm()


def test_a_long_prefill_within_its_gap_produces_no_dump(tmp_path):
    d, clock = FakeDumper(), Clock()
    w = _watch(tmp_path, d, clock, est=_measured())          # prefill gap 180 s
    w.arm("r", new_positions=30000)
    clock.t = 100.0                                          # past both floors, still inside the gap
    w._check()
    assert w.dumps_written == 0
    clock.t = 200.0                                          # beyond the gap: a real stall
    w._check()
    assert w.dumps_written == 1
    w.disarm()


def test_no_dump_after_disarm(tmp_path):
    d, clock = FakeDumper(), Clock()
    w = _watch(tmp_path, d, clock, est=_measured())
    w.arm("r", new_positions=100)
    w.disarm()
    clock.t = 1000.0
    w._check()
    assert w.dumps_written == 0


def test_disabled_watch_schedules_nothing_and_notes_nothing(tmp_path):
    d, calls = FakeDumper(), []
    def clock():
        calls.append(1)
        return 0.0
    w = _watch(tmp_path, d, clock, est=_measured(), enabled=False)
    w.arm("r", new_positions=10)
    w.note_token()
    w._check()
    w.disarm()
    assert d.scheduled == [] and w.dumps_written == 0 and d.cancelled == 0 and calls == []


def test_arm_disarms_the_previous_request_first(tmp_path):
    d = FakeDumper()
    w = _watch(tmp_path, d)
    w.arm("first", new_positions=10)
    first_stop = w._stop
    w.arm("second", new_positions=10)
    assert first_stop.is_set()          # the first poll thread was told to stop
    assert d.cancelled == 1             # and its C timer cancelled
    w.disarm()


def test_loop_polls_until_stopped_and_never_after():
    w = StallWatch(None, ProgressEstimate(), 3.0, 10.0, 5.0, dumper=FakeDumper())
    polls = []
    w._check = lambda: polls.append(1)

    class Stop:                          # wait() -> False twice (timed out), then True (stopped)
        def __init__(self):
            self.answers = [False, False, True]
        def wait(self, t):
            return self.answers.pop(0)
    w._loop(Stop())
    assert polls == [1, 1]

    polls.clear()
    stopped = threading.Event()
    stopped.set()
    w._loop(stopped)                     # already stopped: returns without polling
    assert polls == []


def test_a_broken_dumper_never_raises_and_is_visible(tmp_path, capsys):
    class Broken:
        def __getattr__(self, name):
            raise RuntimeError(name)
    w = _watch(tmp_path, Broken())
    w.arm("r", 1)
    w.note_token()
    w._check()
    w.disarm()
    assert "C arm not armed for r" in capsys.readouterr().err


def test_a_schedule_that_raises_is_still_cancelled_by_disarm(tmp_path):
    class Raises(FakeDumper):
        def dump_traceback_later(self, *a, **k):
            raise OSError("no")
    d = Raises()
    w = _watch(tmp_path, d)
    w.arm("r", 1)
    w.disarm()
    assert d.cancelled == 1


def test_an_unopenable_stalls_file_does_not_disable_the_arms(tmp_path, capsys):
    d = FakeDumper()
    w = StallWatch(tmp_path / "missing" / "dir", ProgressEstimate(), 3.0, 10.0, 5.0, dumper=d)
    w.arm("r", 1)
    assert d.scheduled == [(10.0, True)]
    assert "cannot open" in capsys.readouterr().err
    w.disarm()


def test_a_non_positive_gap_is_refused_once_not_warned_per_token(tmp_path, capsys):
    d, clock = FakeDumper(), Clock()
    w = StallWatch(tmp_path, ProgressEstimate(), 3.0, 10.0, 0.0, dumper=d, clock=clock)
    w.arm("r", new_positions=10)
    for _ in range(2000):
        clock.t += 0.001
        w.note_token()
    assert d.scheduled == []                      # nothing armed, no per-token re-arm
    assert len(capsys.readouterr().err.strip().splitlines()) == 1
    w.disarm()


def test_a_tiny_gap_cannot_make_the_rearm_per_token(tmp_path):
    d, clock = FakeDumper(), Clock()
    w = StallWatch(tmp_path, ProgressEstimate(), 3.0, 10.0, 0.001, dumper=d, clock=clock)
    w.arm("r", new_positions=10)
    for _ in range(2000):
        clock.t += 0.001                          # 2 s of tokens
        w.note_token()
    assert len(d.scheduled) <= 1 + 2.0 / 0.05 + 1  # prefill arm + at most one per 50 ms
    w.disarm()


def test_a_disarm_that_overtakes_a_note_token_leaves_no_timer(tmp_path):
    """CHECK-THEN-ACT. `note_token`'s `_armed` early-return is not a lock, so a
    token that has already passed it can reach the scheduler AFTER `disarm`
    cancelled the timer -- re-installing a repeat=True timer that nothing will
    ever cancel, dumping tracebacks forever on an idle server.

    Driven at the real seam: the clock read inside `note_token`, which happens
    after the `_armed` check and after the epoch is captured. Reachability is
    why this is closed in the module rather than at the caller: on the
    streaming path `note_token` runs on a thread nested INSIDE
    `stream_generate`, whose `thread.join()` (vaayu/streaming.py:118) is not in
    a `finally`, so the engine's own arm/start/join/disarm bracket does not by
    itself bound it.
    """
    d = FakeDumper()
    w = StallWatch(tmp_path, _measured(), 3.0, 10.0, 5.0, dumper=d,
                   clock=lambda: 0.0)
    w.arm("r", new_positions=100)
    assert d.scheduled == [(10.0, True)] and d.cancelled == 0

    raced = []

    def clock_that_disarms_midway():
        if not raced:
            raced.append(1)
            w.disarm()          # wins the race between the check and the schedule
        return 1.0

    w._clock = clock_that_disarms_midway
    w.note_token()
    assert raced == [1], "premise: the disarm really ran inside note_token"
    assert w._armed is False and d.cancelled == 1
    assert d.scheduled == [(10.0, True)], (
        "a decode timer was installed AFTER disarm had already cancelled -- "
        "nothing will ever cancel this one")


def test_a_token_from_the_previous_request_cannot_schedule_into_the_new_one(tmp_path):
    """The same guard on the arm side: `arm` bumps the epoch too, so a
    scheduler call carrying the old request's epoch is refused rather than
    re-arming the NEW request's timer with the OLD request's decode gap.

    SCOPE, corrected 2026-12-09: this drives `_schedule_c` DIRECTLY, so it
    proves the scheduler's guard and nothing more. It used to claim the
    `_schedule_c(5.0, stale)` below was "exactly what a late note_token would
    do", and that was FALSE -- `StallWatch.note_token` captures `self._epoch`
    at CALL time, so a late token carried the NEW epoch and this guard could
    not see it. That is why the hole survived behind a green test. The
    caller-level claim this test's NAME makes now belongs to
    `test_a_late_token_from_the_previous_request_does_not_stamp_the_next_one`,
    which goes through the ticket `arm` hands out."""
    d = FakeDumper()
    w = StallWatch(tmp_path, _measured(), 3.0, 10.0, 5.0, dumper=d,
                   clock=lambda: 0.0)
    w.arm("first", new_positions=100)
    stale = w._epoch
    w.arm("second", new_positions=100)
    assert w._epoch != stale, "a fresh arm must be a fresh epoch"
    d.scheduled.clear()
    w._schedule_c(5.0, stale)           # a stale epoch reaching the scheduler
    assert d.scheduled == []
    w._schedule_c(5.0, w._epoch)        # the live epoch still schedules
    assert d.scheduled == [(5.0, True)]
    w.disarm()


def test_warnings_are_rate_limited(tmp_path, capsys):
    class Raises(FakeDumper):
        def dump_traceback_later(self, *a, **k):
            raise OSError("no")
    clock = Clock()
    w = StallWatch(tmp_path, ProgressEstimate(), 3.0, 10.0, 5.0, dumper=Raises(), clock=clock)
    w.arm("r", 1)
    for _ in range(500):
        clock.t += 0.1                            # 50 s of failing re-arms
        w.note_token()
    lines = capsys.readouterr().err.strip().splitlines()
    assert 1 <= len(lines) <= 50 / 5.0 + 2
    w.disarm()


# ── a late token must not be ATTRIBUTED to the next request ──────────────────
# The epoch guard above is real but one-sided: `_schedule_c` refuses an epoch
# that has moved, and `note_token` captures `self._epoch` at CALL time -- so a
# token from a previous request's orphaned worker carries the NEW request's
# epoch and sails through. Measured before the fix: it flipped `_seen_token`
# False->True (swapping the 10.0 prefill gap for the 5.0 decode gap before the
# new request had produced a token), stamped `_last_progress`, and installed
# `(5.0, True)`. `arm` now hands out a TICKET bound to its own epoch, which is
# what the per-request caller notes through.

def test_a_late_token_from_the_previous_request_does_not_stamp_the_next_one(tmp_path):
    d = FakeDumper()
    clock = Clock()
    w = StallWatch(tmp_path, _measured(), 3.0, 10.0, 5.0, dumper=d, clock=clock)
    first = w.arm("first", new_positions=100)
    second = w.arm("second", new_positions=100)
    assert first is not None and second is not None
    d.scheduled.clear()
    clock.t = 1.0
    first.note_token()                  # first's orphaned worker, after second armed
    assert d.scheduled == [], (
        "a stale token installed the NEW request's decode timer")
    assert w._seen_token is False, (
        "a stale token flipped the new request from the prefill gap to the "
        "decode gap before it had produced a token")
    assert w._last_progress == 0.0, (
        "a stale token stamped the new request's progress clock")
    w.disarm()


def test_the_live_arms_own_ticket_still_rearms_the_decode_timer(tmp_path):
    # The guard must not cost the real caller its re-arm.
    d = FakeDumper()
    clock = Clock()
    w = StallWatch(tmp_path, _measured(), 3.0, 10.0, 5.0, dumper=d, clock=clock)
    live = w.arm("only", new_positions=100)
    d.scheduled.clear()
    clock.t = 1.0
    live.note_token()
    assert d.scheduled == [(5.0, True)]
    assert w._seen_token is True and w._last_progress == 1.0
    w.disarm()


def test_a_ticket_made_before_the_arm_is_bound_by_it(tmp_path):
    # The ordering the engine actually has: every arm site builds the stopping
    # criteria (which closes over the noter) BEFORE calling arm, so a ticket
    # must be creatable first and bound when the arm happens.
    d = FakeDumper()
    clock = Clock()
    w = StallWatch(tmp_path, _measured(), 3.0, 10.0, 5.0, dumper=d, clock=clock)
    ticket = w.new_arm()
    clock.t = 0.5
    ticket.note_token()                 # before any arm: nothing to note
    assert d.scheduled == [] and w._last_progress == 0.0
    assert w.arm("r", new_positions=100, ticket=ticket) is ticket
    d.scheduled.clear()
    clock.t = 1.5
    ticket.note_token()
    assert d.scheduled == [(5.0, True)], "the arm did not bind the ticket"
    w.disarm()


def test_a_ticket_notes_nothing_after_its_own_disarm(tmp_path):
    d = FakeDumper()
    clock = Clock()
    w = StallWatch(tmp_path, _measured(), 3.0, 10.0, 5.0, dumper=d, clock=clock)
    ticket = w.arm("r", new_positions=100)
    w.disarm()
    d.scheduled.clear()
    clock.t = 1.0
    ticket.note_token()
    assert d.scheduled == [], "a token after disarm installed an uncancellable timer"


def test_a_disabled_watch_still_hands_back_a_usable_noter(tmp_path):
    # enabled=False must not make the engine's per-token call an AttributeError.
    d = FakeDumper()
    w = _watch(tmp_path, d, enabled=False)
    ticket = w.arm("r", new_positions=100)
    ticket.note_token()
    assert d.scheduled == [] and d.cancelled == 0
