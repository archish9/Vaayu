"""Stall detector: a request that stops producing tokens leaves a traceback behind.

Two arms, deliberately asymmetric:

* PRIMARY -- ``faulthandler.dump_traceback_later(timeout, repeat=True)``. faulthandler
  runs its timer in a C thread that does not need the GIL, so it still fires while a
  native call holds the GIL. It is also why a profiler is not used here: ptrace
  profilers corrupt the native io_uring ring. Its dumps open with faulthandler's own
  "Timeout (...)!" line.
* SECONDARY -- a Python daemon thread polling at ~1 Hz. It can be starved by exactly
  the native call the primary arm survives. Its dumps open with a
  "stallwatch python-arm" line, which is how the two are told apart.

Nothing here may raise: it is driven from the generation path.
"""
import faulthandler
import sys
import threading
import time
from pathlib import Path

# Weight of the newest sample. 0.3 moves clearly toward a new measurement (the
# estimate follows a changed workload within a few requests) while one outlier
# request cannot dominate it.
_EMA_ALPHA = 0.3
_POLL_S = 1.0  # python-arm poll period


def _ema(old, sample):
    return sample if old is None else old + _EMA_ALPHA * (sample - old)


class ProgressEstimate:
    """EMAs over COMPLETED requests, fed from the requests.jsonl row's numbers."""

    def __init__(self):
        self._spp = None
        self._spt = None

    def note_request(self, ttft_s, new_positions, tokens, wall_s):
        try:
            # A null ttft_s is a request that never reached a token: no information.
            if ttft_s is None:
                return
            if new_positions and new_positions > 0:
                self._spp = _ema(self._spp, ttft_s / new_positions)
            if tokens and tokens > 1:
                self._spt = _ema(self._spt, (wall_s - ttft_s) / (tokens - 1))
        except Exception:
            pass

    def s_per_position(self):
        return self._spp

    def s_per_token(self):
        return self._spt


def derive_timeout(est, new_positions, cap, *, margin, bootstrap_s):
    """margin * (prefill + decode to the cap), floored at bootstrap_s.

    bootstrap_s is an operator/hardware-scale constant (how long the operator is
    willing to wait with nothing measured), never a model number.
    """
    try:
        spp, spt = est.s_per_position(), est.s_per_token()
        if spp is None or spt is None:
            return bootstrap_s
        return max(bootstrap_s, margin * (new_positions * spp + cap * spt))
    except Exception:
        return bootstrap_s


class StallWatch:
    def __init__(self, run_dir, est, margin, bootstrap_s, enabled=True,
                 dumper=faulthandler, clock=time.monotonic):
        self.est = est
        self.dumps_written = 0  # python-arm dumps only; the C arm cannot be counted
        self._margin = margin
        self._bootstrap_s = bootstrap_s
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
        self._prefill_limit = bootstrap_s
        self._decode_limit = bootstrap_s

    def _out(self):
        if self._file is None and self._path is not None:
            self._file = open(self._path, "a", buffering=1)  # open for the process's life
        return self._file if self._file is not None else sys.stderr

    def arm(self, request_id, new_positions, cap):
        if not self._enabled:
            return
        try:
            self.disarm()
            spp, spt = self.est.s_per_position(), self.est.s_per_token()
            # Python-arm gaps are floored at bootstrap_s so a legitimate prefill
            # (no tokens by construction) can never trip it.
            self._prefill_limit = self._bootstrap_s if spp is None else max(
                self._bootstrap_s, self._margin * new_positions * spp)
            self._decode_limit = self._bootstrap_s if spt is None else max(
                self._bootstrap_s, self._margin * spt)
            timeout = derive_timeout(self.est, new_positions, cap, margin=self._margin,
                                     bootstrap_s=self._bootstrap_s)
            out = self._out()
            out.write(f"stallwatch armed request_id={request_id} c_arm_timeout_s={timeout}\n")
            self._request_id = request_id
            self._last_progress = self._clock()
            self._seen_token = False
            self._fired = False
            self._dumper.dump_traceback_later(timeout, repeat=True, file=out, exit=False)
            stop = threading.Event()
            self._stop = stop
            self._armed = True
            threading.Thread(target=self._loop, args=(stop,), daemon=True,
                             name="stallwatch").start()
        except Exception:
            pass

    def note_token(self):
        self._last_progress = self._clock()
        self._seen_token = True

    def disarm(self):
        try:
            if self._stop is not None:
                self._stop.set()
            if self._armed:
                self._dumper.cancel_dump_traceback_later()
            self._armed = False
            self._stop = None
        except Exception:
            pass

    def _loop(self, stop):
        while not stop.wait(_POLL_S):
            self._check()

    def _check(self):
        """One poll of the python arm; driven directly by tests (no sleeping)."""
        try:
            with self._lock:
                if not self._armed or self._fired:
                    return
                limit = self._decode_limit if self._seen_token else self._prefill_limit
                gap = self._clock() - self._last_progress
                if gap <= limit:
                    return
                self._fired = True
                out = self._out()
                out.write(f"stallwatch python-arm request_id={self._request_id} "
                          f"no token for {gap:.1f}s (limit {limit:.1f}s)\n")
                self._dumper.dump_traceback(file=out, all_threads=True)
                self.dumps_written += 1
        except Exception:
            pass
