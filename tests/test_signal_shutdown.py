"""Pins today's SIGINT/SIGTERM behaviour; guards the stall-watch batching warning.

The D3 hang investigation did NOT reproduce a signal hang (SIGINT honoured in
0.516 s mid-stream, 0.501 s idle, no orphans), so no fix was built. These tests
are a PIN on what works today: `_install_signal_cancel` must call
`engine.cancel_all()` AND chain to the handler that was installed before it
(uvicorn's, which drives the graceful shutdown). Remove either and they fail.

The real install is a no-op off the main thread (ValueError -> pass), so a
TestClient cannot reach it; the handler objects are driven directly via a
patched `signal` module. No clock, no sleeping.
"""
import signal

import pytest

from vaayu.server import app as app_mod


class _Engine:
    def __init__(self):
        self.cancel_all_calls = 0

    def cancel_all(self):
        self.cancel_all_calls += 1


@pytest.fixture
def fake_signals(monkeypatch):
    table = {}
    previous_calls = []

    def previous(signum, frame):
        previous_calls.append((signum, frame))

    table[signal.SIGINT] = previous
    table[signal.SIGTERM] = previous
    monkeypatch.setattr(signal, "getsignal", lambda s: table[s])
    monkeypatch.setattr(signal, "signal", lambda s, h: table.__setitem__(s, h))
    return table, previous, previous_calls


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM])
def test_sigint_cancels_every_live_generation_before_uvicorn_shuts_down(
        fake_signals, sig):
    table, previous, previous_calls = fake_signals
    engine = _Engine()
    restore = app_mod._install_signal_cancel(engine)

    assert table[sig] is not previous          # ours is installed
    table[sig](sig, "frame")

    assert engine.cancel_all_calls == 1
    assert previous_calls == [(sig, "frame")]  # uvicorn's handler still runs

    restore()
    assert table[sig] is previous              # and restore puts it back


def test_non_callable_previous_handler_is_not_called(fake_signals):
    table, _, previous_calls = fake_signals
    table[signal.SIGINT] = signal.SIG_DFL
    engine = _Engine()
    app_mod._install_signal_cancel(engine)
    table[signal.SIGINT](signal.SIGINT, None)
    assert engine.cancel_all_calls == 1
    assert previous_calls == []


class _Cfg:
    def __init__(self, stall_dump, max_batch_size):
        self.stall_dump = stall_dump
        self.max_batch_size = max_batch_size


def test_stall_dump_with_batching_warns_once(capsys):
    app_mod._warn_stall_dump_batching(_Cfg(True, 3))
    out = capsys.readouterr().out
    assert out.count("WARNING: STALL_DUMP is on but MAX_BATCH_SIZE is 3") == 1
    assert "ONE member" in out


@pytest.mark.parametrize("cfg", [_Cfg(True, 1), _Cfg(False, 4), None])
def test_no_warning_when_watch_off_or_serial(capsys, cfg):
    app_mod._warn_stall_dump_batching(cfg)
    assert capsys.readouterr().out == ""


def test_lifespan_prints_the_batching_warning_exactly_once(capsys):
    from fastapi.testclient import TestClient

    from tests.test_server_app import FakeEngine
    from vaayu.server.app import ServerConfig, create_app

    cfg = ServerConfig(model_path="unused", stall_dump=True, max_batch_size=3)
    with TestClient(create_app(config=cfg, engine=FakeEngine())):
        pass
    out = capsys.readouterr().out
    assert out.count("WARNING: STALL_DUMP is on but MAX_BATCH_SIZE is 3") == 1


def test_lifespan_is_silent_at_the_default_width(capsys):
    from fastapi.testclient import TestClient

    from tests.test_server_app import FakeEngine
    from vaayu.server.app import ServerConfig, create_app

    cfg = ServerConfig(model_path="unused", stall_dump=True, max_batch_size=1)
    with TestClient(create_app(config=cfg, engine=FakeEngine())):
        pass
    assert "STALL_DUMP is on but" not in capsys.readouterr().out


# ── an operator's own 0 floor ────────────────────────────────────────────────
#
# The SHIPPED defaults are pinned positive by
# tests/test_stallwatch_wiring.py::test_the_shipped_default_floors_and_margin_are_strictly_positive.
# Nothing caught an OPERATOR's 0: faulthandler rejects a non-positive timeout,
# so `arm` refuses once per request and the boot ships a detector that is
# silently off. Modelled on the batching warning above -- a warning, not a
# refusal, keyed on the operator's INTENT (`stall_dump` on).

@pytest.mark.parametrize("field", ["stall_dump_prefill_floor_s",
                                   "stall_dump_decode_floor_s"])
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_a_non_positive_floor_warns_at_boot(capsys, field, value):
    from vaayu.server.app import ServerConfig

    cfg = ServerConfig(model_path="unused", stall_dump=True, **{field: value})
    app_mod._warn_stall_dump_floors(cfg)
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1, out
    assert field.upper() in out, out
    assert str(value) in out, out


def test_the_shipped_defaults_do_not_warn_about_the_floors(capsys):
    """Both halves matter: a warning that always fires is worse than none."""
    from vaayu.server.app import ServerConfig

    app_mod._warn_stall_dump_floors(ServerConfig(model_path="unused"))
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("kwargs", [dict(stall_dump=False,
                                         stall_dump_decode_floor_s=0.0),
                                    dict()])
def test_no_floor_warning_when_the_watch_is_off_or_the_config_is_absent(capsys, kwargs):
    from vaayu.server.app import ServerConfig

    app_mod._warn_stall_dump_floors(ServerConfig(model_path="unused", **kwargs))
    app_mod._warn_stall_dump_floors(None)
    assert capsys.readouterr().out == ""


def test_the_lifespan_prints_the_floor_warning_exactly_once(capsys):
    """REACH (CLAUDE.md 8): the def is decoration unless the real boot path
    calls it. Same lifespan `_warn_stall_dump_batching` is called from."""
    from fastapi.testclient import TestClient

    from tests.test_server_app import FakeEngine
    from vaayu.server.app import ServerConfig, create_app

    cfg = ServerConfig(model_path="unused", stall_dump=True,
                       stall_dump_decode_floor_s=0.0)
    with TestClient(create_app(config=cfg, engine=FakeEngine())):
        pass
    out = capsys.readouterr().out
    assert out.count("STALL_DUMP_DECODE_FLOOR_S") == 1, out
