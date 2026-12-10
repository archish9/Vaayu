"""Stall detector: a request that stops producing tokens leaves a traceback behind.

Two arms, deliberately asymmetric. Both are PROGRESS-GAP detectors: the limit is
the longest the request may go without a new token (prefill gap before the first
token, decode gap after it), never a whole-request budget.

* PRIMARY -- ``faulthandler.dump_traceback_later(gap, repeat=True)``, re-armed on
  every token. faulthandler runs its timer in a C thread that does not need the
  GIL, so it still fires while a native call holds the GIL (measured by the
  reviewer: a 7.71 s GIL-holding re.match, C arm fired 15/15, the Python poll
  thread got 1 of ~39 polls). It is also why no profiler is used: ptrace profilers
  corrupt the native io_uring ring.
* SECONDARY -- a Python daemon thread polling at ~1 Hz, at most one dump per
  request. It can be starved by exactly the native call the primary arm survives.

Telling the dumps apart in stalls.log (verified by the reviewer): the C arm's dump
is ``Timeout (H:MM:SS)!`` followed by ``Thread 0x...`` blocks and NO ``Current
thread`` line; the Python arm's dump comes from a live thread and contains
``Current thread 0x...``. The Python arm also writes a ``stallwatch python-arm``
header line first.

SINGLE-REQUEST instrument: one _request_id, one _fired flag, and faulthandler's
timer is process-global. That is correct today only because MAX_BATCH_SIZE
defaults to 1; arm() for a second concurrent request would replace the first's timer.

THREADING. Only _check runs on the poll thread (under self._lock). For the
other three, what the engine's wiring guarantees -- stated exactly, because the
dumper calls are process-global and the ORDERING is what makes them safe, not
the thread they happen on:

* `note_token` runs on a GENERATION thread on the serial paths (it rides the
  stopping criteria) and on the event-loop thread on the batched path (which
  takes no criteria, so `run_batch`'s consumer loop notes instead). On
  `stream()` that thread is nested one level deeper than the engine's own: the
  criteria run inside `stream_generate`'s worker, not on the `_pump` thread the
  engine published, so the engine's bracket reaches it only through
  `vaayu/streaming.py:118`'s `thread.join()` -- which is NOT in a `finally`.
* `arm` and `disarm` run on the EVENT-LOOP thread, strictly before the worker
  thread is started and after it has been joined (engine.py's `_running`,
  `stream` and `run_batch` all publish, arm, start, join, disarm in that order).

WITHIN one request that is a happens-before, not a shared thread. ACROSS
requests the serialisation is `BatchScheduler._run`'s `engine._lock`
(vaayu/server/scheduler.py:477), which every served request passes through,
batched or serial -- so a second request cannot arm while the first is live.
A LIBRARY caller with enabled=True and two concurrent `generate()` calls has
neither guarantee and violates this contract; the engine is the supported path.

Because of the nested-thread case above, correctness here does NOT rest on
caller discipline: `arm`/`disarm` bump `_epoch` under the lock and `_schedule_c`
re-verifies it there, so a `note_token` arriving after a `disarm` -- however
late, from whatever thread -- cannot install a timer nothing would cancel.

That guard was one-sided until 2026-12-09. It refuses a STALE epoch, but
`StallWatch.note_token` captures `self._epoch` at CALL time, so a token from a
previous request's orphaned worker carried the epoch of whichever arm was live
and sailed through -- stamping `_last_progress`, flipping `_seen_token`
False->True (the prefill gap swapped for the decode gap on a request that had
produced nothing) and installing that timer. It could not LEAK a timer, so the
direction was benign, but it dumped EARLY and named the wrong request. `arm`
now returns an `_ArmTicket` carrying ITS OWN epoch, and the per-request caller
notes through that; `note_token` is kept for a caller that cannot outlive its
own arm.

Methods of StallWatch do not raise; a failure to arm is written to stderr so it
is visible.
"""
import faulthandler
import sys
import threading
import time
from pathlib import Path

# Weight of the newest sample. 0.3 is a JUDGEMENT, not a measurement: chosen so the
# estimate follows a changed workload within a few requests while one outlier
# request cannot dominate it.
_EMA_ALPHA = 0.3
_POLL_S = 1.0  # python-arm poll period

# Why s_per_position needs a filter (measured over all 308 usable rows of
# logs/run-*/requests.jsonl, new = prompt_tokens - prefix_match_tokens): the raw
# ttft_s/new spans 0.000195-0.365 s/position, a 1870x spread, because a near-full
# prefix HIT charges its fixed KV-restore cost to the few positions actually new
# (matched>=0.5: n=53, median 0.277; matched<0.5: n=255, median 0.00610; worst row
# 13940 prompt, 13915 matched, ttft 9.135 s -> 0.365). Keeping only samples with
# matched_fraction < 0.5 and new_positions >= min_positions leaves 235 rows
# (min_positions in 64..256) with a 5.5x spread, median 0.00611. An EMA of that is
# median-like only roughly: replayed over those 235 qualifying rows, _ema at alpha 0.3
# holds 0.00591-0.01886 (median 0.00900), NOT the median 0.00611. So the prefill gap for
# a 30000-position request at margin 3 is 532-1698 s (median 810 s), which exceeds the
# 369-602 s symptom window on 86.4 % of that trajectory (re-reviewer's replay). `margin`
# is the ONLY lever that lowers the gap: the floors can only raise it, never lower it.
# (margin 2.0 puts the median 30k gap at ~540 s; that default is the wiring's to set.)
# A max-based estimator would be worse, ~2800 s at margin 3.
_MATCHED_FRACTION_MAX = 0.5
# Floor on the caller's min_positions. Measured over the same rows: min_positions
# 1..32 keeps 255 rows with a 1198x spread (tiny tails contaminate the estimate);
# 64..256 keeps 235 rows at 5.5x. The clamp exists so a caller passing a small value
# cannot silently resurrect the contamination.
_MIN_POSITIONS_FLOOR = 64
# note_token re-arms the C timer at most once per max(decode_gap/_REARM_DIV,
# _REARM_MIN_S). Measured cost of one re-arm on real faulthandler: ~12.9 us (it starts a
# C thread each time). CONSEQUENCE: the C arm's deadline is a WINDOW, not exact. The
# timer's deadline is set at the last re-arm, so it fires 0.75 x gap ... 1.0 x gap after
# the last token (measured with real faulthandler at gap=1.0 s: 0.765 s and 1.001 s).
# Detection is never LATE; the risk is an EARLY dump (up to ~25 % early) after a burst of
# tokens followed by 0.76 x gap of silence. Immaterial against the margin inside the gap.
# _REARM_MIN_S is a judgement: an absolute floor so a tiny gap cannot make the throttle
# collapse into a re-arm per token (for a gap under 4 x this the early-dump window widens;
# such gaps are not operationally meaningful).
_REARM_MIN_S = 0.05
_WARN_EVERY_S = 5.0  # judgement: at most one stderr line per this many seconds
_REARM_DIV = 4


def _ema(old, sample):
    return sample if old is None else old + _EMA_ALPHA * (sample - old)


class ProgressEstimate:
    """EMAs over COMPLETED requests, fed from the requests.jsonl row's numbers.

    Pure arithmetic: callers pass numbers (None only where the row can hold null).
    Nothing is swallowed here -- a swallow would hide a missing guard.
    """

    def __init__(self):
        self._spp = None
        self._spt = None

    def note_request(self, ttft_s, new_positions, tokens, wall_s, *,
                     matched_fraction, min_positions):
        # A null ttft_s is a request that never reached a token: no information.
        if ttft_s is None:
            return
        min_positions = max(min_positions, _MIN_POSITIONS_FLOOR)
        if new_positions > 0 and new_positions >= min_positions \
                and matched_fraction < _MATCHED_FRACTION_MAX:
            self._spp = _ema(self._spp, ttft_s / new_positions)
        if tokens > 1:
            self._spt = _ema(self._spt, (wall_s - ttft_s) / (tokens - 1))

    def s_per_position(self):
        return self._spp

    def s_per_token(self):
        return self._spt


def derive_gap(est, new_positions, *, phase, margin, prefill_floor_s, decode_floor_s):
    """Longest tolerated gap without a token, in seconds.

    prefill: margin * new_positions * s_per_position, floored at prefill_floor_s.
    decode:  margin * s_per_token, floored at decode_floor_s.
    Nothing measured -> the floor. The floors are operator/hardware-scale constants
    (how long the operator will wait with nothing measured), never model numbers.
    """
    if phase == "prefill":
        spp = est.s_per_position()
        return prefill_floor_s if spp is None else max(prefill_floor_s, margin * new_positions * spp)
    if phase == "decode":
        spt = est.s_per_token()
        return decode_floor_s if spt is None else max(decode_floor_s, margin * spt)
    raise ValueError(f"unknown phase {phase!r}")


class _ArmTicket:
    """The per-request handle `arm` hands back: a token-noter bound to THAT arm.

    `StallWatch.note_token` captures `self._epoch` at CALL time, not the epoch
    its own request was armed under, so a token from a PREVIOUS request's
    orphaned worker carries the CURRENT epoch and `_schedule_c`'s re-check
    cannot refuse it. Measured before this existed: such a token stamped
    `_last_progress`, flipped `_seen_token` False->True (swapping the prefill
    gap for the decode gap on a request that had produced nothing) and
    installed that timer. The timer was never the worst of it -- the gap swap
    is what dumps EARLY on a request that is still prefilling.

    Creatable BEFORE the arm, because every engine arm site builds the stopping
    criteria that closes over the noter first (`build_generate_kwargs`, then
    `arm`). `epoch` is None until an arm binds it, and an unbound ticket --
    including the one a disabled watch hands back -- notes nothing.
    """

    __slots__ = ("_watch", "epoch")

    def __init__(self, watch):
        self._watch, self.epoch = watch, None

    def note_token(self) -> None:
        epoch = self.epoch
        if epoch is not None:
            self._watch._note_token(epoch)


def _warn(msg):
    # "WARNING" is load-bearing, not decoration: fd 2 is dup2'd into the log
    # pump, which hands every line to logs.note_if_warning, and that returns
    # unless the line contains "warning". Without the word, an instrument that
    # refused to arm reported itself in a form collected_warnings(), env.json
    # and an operator's `grep -i warning` could not see -- a silently-off
    # detector that also silently failed to say so.
    try:
        print(f"stallwatch WARNING: {msg}", file=sys.stderr, flush=True)
    except Exception:
        pass


class StallWatch:
    def __init__(self, run_dir, est, margin, prefill_floor_s, decode_floor_s,
                 enabled=True, dumper=faulthandler, clock=time.monotonic):
        self.est = est
        self.dumps_written = 0  # python-arm dumps only; the C arm cannot be counted
        self._margin = margin
        self._prefill_floor_s = prefill_floor_s
        self._decode_floor_s = decode_floor_s
        self._enabled = enabled
        self._dumper = dumper
        self._clock = clock
        self._path = None if run_dir is None else Path(run_dir) / "stalls.log"
        self._file = None
        self._lock = threading.Lock()
        self._stop = None
        self._armed = False
        self._fired = False
        self._request_id = None
        self._last_progress = 0.0
        self._seen_token = False
        self._prefill_gap = prefill_floor_s
        self._decode_gap = decode_floor_s
        self._rearm_at = float("-inf")
        self._last_warn = float("-inf")
        # Bumped under _lock by BOTH arm and disarm. note_token captures it
        # before it does anything, and _schedule_c re-verifies it under the lock
        # -- which is what makes a late token harmless. Without it, note_token's
        # `_armed` early-return is a check-then-act: a token that has already
        # passed the check can install a repeat=True timer AFTER disarm
        # cancelled one, and nothing would ever cancel that.
        self._epoch = 0

    def _note(self, msg):
        # Rate-limited so no failure mode can write once per token.
        now = self._clock()
        if now - self._last_warn < _WARN_EVERY_S:
            return
        self._last_warn = now
        _warn(msg)

    def _sink(self):
        # Per-token / poll-thread path: never opens a file (the open happens once, in arm).
        return self._file if self._file is not None else sys.stderr

    def _out(self):
        if self._file is None and self._path is not None:
            try:
                self._file = open(self._path, "a", buffering=1)  # open for the process's life
            except Exception as e:
                self._note(f"cannot open {self._path}: {e!r}; dumping to stderr")
                self._path = None
        return self._file if self._file is not None else sys.stderr

    def _schedule_c(self, gap, epoch):
        # A second dump_traceback_later call replaces the previous timer.
        #
        # Under _lock, and only for the epoch the caller captured: disarm bumps
        # the epoch under this same lock and cancels AFTER the bump, so either
        # this call gets the lock first (and disarm's cancel then follows it) or
        # disarm does (and this call sees a moved epoch and bails). No
        # interleaving can leave a timer running. The lock is held for the
        # ~12.9 us the call costs, at most once per decode_gap/4.
        try:
            with self._lock:
                if epoch != self._epoch or not self._armed:
                    return
                self._dumper.dump_traceback_later(gap, repeat=True,
                                                  file=self._sink(), exit=False)
        except Exception as e:
            self._note(f"C arm not armed for {self._request_id}: {e!r}")

    def arm(self, request_id, new_positions, ticket=None) -> _ArmTicket:
        """Arm for one request and return its `_ArmTicket`. Pass `ticket` to
        bind one made earlier with `new_arm()`.

        A ticket comes back on EVERY path -- disabled, refused gap, or a raise
        -- so the caller's per-token call is never an AttributeError; an
        unbound one simply notes nothing."""
        ticket = _ArmTicket(self) if ticket is None else ticket
        if not self._enabled:
            return ticket
        self.disarm()
        try:
            self._prefill_gap = derive_gap(
                self.est, new_positions, phase="prefill", margin=self._margin,
                prefill_floor_s=self._prefill_floor_s, decode_floor_s=self._decode_floor_s)
            self._decode_gap = derive_gap(
                self.est, new_positions, phase="decode", margin=self._margin,
                prefill_floor_s=self._prefill_floor_s, decode_floor_s=self._decode_floor_s)
            self._request_id = request_id
            if self._prefill_gap <= 0 or self._decode_gap <= 0:
                # faulthandler rejects a non-positive timeout; refuse once here, not per token.
                self._note(f"not armed for {request_id}: non-positive gap "
                           f"(prefill {self._prefill_gap}, decode {self._decode_gap})")
                return ticket
            self._last_progress = self._clock()
            self._seen_token = False
            self._rearm_at = float("-inf")  # the first token always re-arms (prefill -> decode gap)
            self._fired = False
            with self._lock:
                # Armed BEFORE scheduling, so a raise below is still cancelled
                # by disarm; the epoch moves with it, so any token still in
                # flight from the PREVIOUS request is refused by _schedule_c
                # rather than re-arming this one with the old decode gap.
                self._armed = True
                self._epoch += 1
                epoch = self._epoch
                ticket.epoch = epoch
            try:
                self._out().write(f"stallwatch armed request_id={request_id} "
                                  f"prefill_gap_s={self._prefill_gap} decode_gap_s={self._decode_gap}\n")
            except Exception as e:
                self._note(f"cannot write arm line: {e!r}")
            self._schedule_c(self._prefill_gap, epoch)
            stop = threading.Event()
            self._stop = stop
            threading.Thread(target=self._loop, args=(stop,), daemon=True,
                             name="stallwatch").start()
        except Exception as e:
            self._note(f"python arm not armed for {request_id}: {e!r}")
        return ticket

    def new_arm(self) -> _ArmTicket:
        """An UNBOUND ticket, for a caller that must build its per-token hook
        before it can arm. `arm(..., ticket=t)` binds it; until then it notes
        nothing."""
        return _ArmTicket(self)

    def note_token(self):
        """Per-token hot path for a caller with no ticket: progress happened.

        Trusts whichever arm is live NOW, which is right only for a caller that
        cannot produce a token outliving its own arm. The engine uses the
        ticket `arm` returns instead -- see `_ArmTicket`.

        Fast path = clock read + compare; the C timer is re-armed at most once
        per decode_gap/4, so the alarm fires 0.75 x gap .. gap after the last
        token -- never LATE, with a ~25 % early-fire risk after a burst
        (measured; see _REARM_MIN_S's note above)."""
        self._note_token(None)

    def _note_token(self, epoch):
        if not self._armed:
            return
        try:
            if epoch is None:
                # No ticket: the arm that is live now (see note_token).
                epoch = self._epoch
            elif epoch != self._epoch:
                # A token from a PREVIOUS arm. Refused HERE, before it touches
                # anything: _schedule_c would refuse the timer, but nothing
                # would stop this token stamping _last_progress and _seen_token
                # on a request that has produced none of its own.
                return
            now = self._clock()
            self._last_progress = now
            self._seen_token = True
            if now < self._rearm_at:
                return
            self._rearm_at = now + max(self._decode_gap / _REARM_DIV, _REARM_MIN_S)
            self._schedule_c(self._decode_gap, epoch)
        except Exception:
            pass

    def disarm(self):
        try:
            with self._lock:
                was_armed = self._armed
                self._armed = False
                # Under the lock and BEFORE the cancel below: that ordering is
                # the whole guarantee. A note_token holding the old epoch can
                # only reach the dumper by taking this lock, and then it sees a
                # moved epoch; one that got the lock first was cancelled by the
                # cancel below, which runs after this bump.
                self._epoch += 1
                stop, self._stop = self._stop, None
            if stop is not None:
                stop.set()
            if was_armed:
                self._dumper.cancel_dump_traceback_later()
        except Exception as e:
            self._note(f"disarm failed: {e!r}")

    def _loop(self, stop):
        while not stop.wait(_POLL_S):
            self._check()

    def _check(self):
        """One poll of the python arm; driven directly by tests (no sleeping)."""
        try:
            with self._lock:
                if not self._armed or self._fired:
                    return
                limit = self._decode_gap if self._seen_token else self._prefill_gap
                gap = self._clock() - self._last_progress
                if gap <= limit:
                    return
                self._fired = True
                out = self._sink()
                out.write(f"stallwatch python-arm request_id={self._request_id} "
                          f"no token for {gap:.1f}s (limit {limit:.1f}s)\n")
                self._dumper.dump_traceback(file=out, all_threads=True)
                self.dumps_written += 1
        except Exception as e:
            self._note(f"python arm check failed: {e!r}")
