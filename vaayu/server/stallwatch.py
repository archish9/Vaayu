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

arm / note_token / disarm are called from the generation thread; only _check runs
on the poll thread (under self._lock). Methods of StallWatch do not raise; a
failure to arm is written to stderr so it is visible.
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
# median-like: margin 3 x 30000 positions x 0.00611 = ~549 s, under the 369-602 s
# symptom under investigation; a max-based estimator would give ~2800 s.
_MATCHED_FRACTION_MAX = 0.5
# Floor on the caller's min_positions. Measured over the same rows: min_positions
# 1..32 keeps 255 rows with a 1198x spread (tiny tails contaminate the estimate);
# 64..256 keeps 235 rows at 5.5x. The clamp exists so a caller passing a small value
# cannot silently resurrect the contamination.
_MIN_POSITIONS_FLOOR = 64
# note_token re-arms the C timer at most once per decode_gap/_REARM_DIV. Measured
# cost of one re-arm on real faulthandler: ~12.9 us (it starts a C thread each time).
# CONSEQUENCE: the C arm's deadline is a WINDOW, not exact: it fires between `gap` and
# 1.25 x `gap` after the last token (the timer may still hold a deadline set up to
# gap/4 before the latest token). Immaterial against the margin already inside gap.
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


def _warn(msg):
    try:
        print(f"stallwatch: {msg}", file=sys.stderr, flush=True)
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

    def _out(self):
        if self._file is None and self._path is not None:
            try:
                self._file = open(self._path, "a", buffering=1)  # open for the process's life
            except Exception as e:
                _warn(f"cannot open {self._path}: {e!r}; dumping to stderr")
                self._path = None
        return self._file if self._file is not None else sys.stderr

    def _schedule_c(self, gap):
        # A second dump_traceback_later call replaces the previous timer.
        try:
            self._dumper.dump_traceback_later(gap, repeat=True, file=self._out(), exit=False)
        except Exception as e:
            _warn(f"C arm not armed for {self._request_id}: {e!r}")

    def arm(self, request_id, new_positions):
        if not self._enabled:
            return
        self.disarm()
        try:
            self._prefill_gap = derive_gap(
                self.est, new_positions, phase="prefill", margin=self._margin,
                prefill_floor_s=self._prefill_floor_s, decode_floor_s=self._decode_floor_s)
            self._decode_gap = derive_gap(
                self.est, new_positions, phase="decode", margin=self._margin,
                prefill_floor_s=self._prefill_floor_s, decode_floor_s=self._decode_floor_s)
            self._request_id = request_id
            self._last_progress = self._clock()
            self._seen_token = False
            self._rearm_at = float("-inf")  # the first token always re-arms (prefill -> decode gap)
            self._fired = False
            self._armed = True  # before scheduling, so a raise below is still cancelled by disarm
            try:
                self._out().write(f"stallwatch armed request_id={request_id} "
                                  f"prefill_gap_s={self._prefill_gap} decode_gap_s={self._decode_gap}\n")
            except Exception as e:
                _warn(f"cannot write arm line: {e!r}")
            self._schedule_c(self._prefill_gap)
            stop = threading.Event()
            self._stop = stop
            threading.Thread(target=self._loop, args=(stop,), daemon=True,
                             name="stallwatch").start()
        except Exception as e:
            _warn(f"python arm not armed for {request_id}: {e!r}")

    def note_token(self):
        """Per-token hot path: progress happened. Fast path = clock read + compare;
        the C timer is re-armed at most once per decode_gap/4 (fire window gap..1.25 gap)."""
        if not self._armed:
            return
        try:
            now = self._clock()
            self._last_progress = now
            self._seen_token = True
            if now < self._rearm_at:
                return
            self._rearm_at = now + self._decode_gap / _REARM_DIV
            self._schedule_c(self._decode_gap)
        except Exception:
            pass

    def disarm(self):
        try:
            with self._lock:
                was_armed = self._armed
                self._armed = False
                stop, self._stop = self._stop, None
            if stop is not None:
                stop.set()
            if was_armed:
                self._dumper.cancel_dump_traceback_later()
        except Exception as e:
            _warn(f"disarm failed: {e!r}")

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
                out = self._out()
                out.write(f"stallwatch python-arm request_id={self._request_id} "
                          f"no token for {gap:.1f}s (limit {limit:.1f}s)\n")
                self._dumper.dump_traceback(file=out, all_threads=True)
                self.dumps_written += 1
        except Exception as e:
            _warn(f"python arm check failed: {e!r}")
