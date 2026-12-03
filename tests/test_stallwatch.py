import pytest

from vaayu.server.stallwatch import ProgressEstimate, StallWatch, derive_timeout


def test_s_per_position_is_an_ema_over_completed_requests():
    est = ProgressEstimate()
    assert est.s_per_position() is None
    est.note_request(ttft_s=2.0, new_positions=1000, tokens=10, wall_s=7.0)
    assert est.s_per_position() == pytest.approx(0.002)
    est.note_request(ttft_s=4.0, new_positions=1000, tokens=10, wall_s=9.0)
    assert 0.002 < est.s_per_position() <= 0.004


def test_s_per_token_is_an_ema_of_decode_time_per_extra_token():
    est = ProgressEstimate()
    assert est.s_per_token() is None
    est.note_request(ttft_s=2.0, new_positions=1000, tokens=11, wall_s=7.0)
    assert est.s_per_token() == pytest.approx(0.5)
    est.note_request(ttft_s=2.0, new_positions=1000, tokens=11, wall_s=12.0)
    assert 0.5 < est.s_per_token() <= 1.0
    one = ProgressEstimate()  # a single token has no decode interval
    one.note_request(ttft_s=2.0, new_positions=1000, tokens=1, wall_s=2.0)
    assert one.s_per_token() is None and one.s_per_position() == pytest.approx(0.002)


def test_a_null_ttft_contributes_nothing():
    est = ProgressEstimate()
    est.note_request(ttft_s=None, new_positions=1000, tokens=0, wall_s=3.0)
    assert est.s_per_position() is None
    assert est.s_per_token() is None


def test_the_timeout_is_derived_from_measurement_times_the_margin():
    est = ProgressEstimate()
    est.note_request(ttft_s=2.0, new_positions=1000, tokens=11, wall_s=7.0)
    # predicted = 1000*0.002 + 64*0.5 = 34 s; margin 3 -> 102 s, shown with a floor below it.
    assert derive_timeout(est, new_positions=1000, cap=64,
                          margin=3.0, bootstrap_s=1.0) == pytest.approx(102.0)
    assert derive_timeout(est, new_positions=1000, cap=64,
                          margin=3.0, bootstrap_s=600.0) == 600.0


def test_with_nothing_measured_it_falls_back_to_the_bootstrap():
    assert derive_timeout(ProgressEstimate(), new_positions=30000, cap=4096,
                          margin=3.0, bootstrap_s=600.0) == 600.0


def test_an_uncapped_request_gets_a_timeout_scaled_to_its_cap_not_a_tiny_one():
    est = ProgressEstimate()
    est.note_request(ttft_s=2.0, new_positions=1000, tokens=11, wall_s=7.0)
    big = derive_timeout(est, new_positions=30000, cap=32768, margin=3.0, bootstrap_s=600.0)
    small = derive_timeout(est, new_positions=100, cap=16, margin=3.0, bootstrap_s=600.0)
    assert big > small
    assert small >= 600.0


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


def _measured():
    est = ProgressEstimate()
    est.note_request(ttft_s=2.0, new_positions=1000, tokens=11, wall_s=7.0)  # 0.002 s/pos, 0.5 s/tok
    return est


def test_arm_schedules_the_c_thread_timer_and_disarm_cancels_it():
    d = FakeDumper()
    w = StallWatch(run_dir=None, est=ProgressEstimate(), margin=3.0,
                   bootstrap_s=600.0, dumper=d)
    w.arm("chatcmpl-a", new_positions=10, cap=1)
    assert d.scheduled == [(600.0, True)]
    w.disarm()
    assert d.cancelled == 1


def test_the_estimate_is_exposed_for_the_row_writer():
    est = ProgressEstimate()
    assert StallWatch(None, est, 3.0, 600.0, dumper=FakeDumper()).est is est


def test_the_python_arm_dumps_when_no_token_has_arrived_for_the_derived_gap(tmp_path):
    d, clock = FakeDumper(), Clock()
    # decode gap limit = max(bootstrap 10, margin 3 * 0.5 s/token) = 10 s
    w = StallWatch(run_dir=tmp_path, est=_measured(), margin=3.0, bootstrap_s=10.0,
                   dumper=d, clock=clock)
    w.arm("chatcmpl-a", new_positions=100, cap=64)
    clock.t = 1.0
    w.note_token()                      # first token: now in decode
    clock.t = 5.0
    w._check()
    assert w.dumps_written == 0         # 4 s gap < 10 s
    clock.t = 12.0
    w._check()
    w._check()                          # at most once per request
    assert w.dumps_written == 1
    assert d.dumps == [True]
    w.disarm()
    assert "stallwatch python-arm request_id=chatcmpl-a" in (tmp_path / "stalls.log").read_text()


def test_a_token_resets_the_gap(tmp_path):
    d, clock = FakeDumper(), Clock()
    w = StallWatch(tmp_path, _measured(), 3.0, 10.0, dumper=d, clock=clock)
    w.arm("r", new_positions=100, cap=64)
    for t in (8.0, 16.0, 24.0):
        clock.t = t
        w.note_token()
        w._check()
    assert w.dumps_written == 0
    w.disarm()


def test_a_healthy_long_prefill_produces_no_dump(tmp_path):
    d, clock = FakeDumper(), Clock()
    est = _measured()                   # 0.002 s/position
    w = StallWatch(tmp_path, est, 3.0, 10.0, dumper=d, clock=clock)
    w.arm("r", new_positions=30000, cap=64)   # prefill predicted 60 s; limit 3*60 = 180 s
    clock.t = 100.0                     # far past bootstrap, no token yet, still healthy
    w._check()
    assert w.dumps_written == 0
    clock.t = 200.0                     # beyond 3x the predicted prefill: a real stall
    w._check()
    assert w.dumps_written == 1
    w.disarm()


def test_no_dump_after_disarm(tmp_path):
    d, clock = FakeDumper(), Clock()
    w = StallWatch(tmp_path, _measured(), 3.0, 10.0, dumper=d, clock=clock)
    w.arm("r", new_positions=100, cap=64)
    w.disarm()
    clock.t = 1000.0
    w._check()
    assert w.dumps_written == 0


def test_disabled_watch_schedules_nothing_and_notes_nothing():
    d = FakeDumper()
    w = StallWatch(None, _measured(), 3.0, 10.0, enabled=False, dumper=d)
    w.arm("r", new_positions=10, cap=1)
    w.note_token()
    w._check()
    w.disarm()
    assert d.scheduled == [] and w.dumps_written == 0 and d.cancelled == 0


def test_nothing_raises_when_the_dumper_is_broken():
    class Broken:
        def __getattr__(self, name):
            raise RuntimeError(name)
    w = StallWatch(None, ProgressEstimate(), 3.0, 10.0, dumper=Broken())
    w.arm("r", 1, 1)
    w.note_token()
    w._check()
    w.disarm()
