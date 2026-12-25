"""Dense KV spill through the server (Task 9): the KV_SPILL / KV_SPILL_DIR
knobs, the per-request `kv_spill` telemetry, env.json, and the two adverts a
spill load changes (the batching hint and /health's pooled-chain estimate).
"""
import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from vaayu.batch import compute_and_store_batching_hint
from vaayu.kv_spill.io import SpillCounters
from vaayu.kv_spill.plan import SpillPlan
from vaayu.server import envinfo, reqlog
from vaayu.server.app import (ServerConfig, _refusal_row, create_app,
                              safe_prefix_chain_payload)
from vaayu.server.engine import EngineHandle
from vaayu.vaayu_base import VaayuBaseModel

from .test_batching_hint import _fake_dense_model
from .test_envinfo import _config, _model
from .test_reqlog_engine import M, _req, rows
from .test_safe_prefix_chain_advert import FakeModel
from .test_server_run_batch import BatchModel, _drain, _Job


def test_config_defaults():
    from vaayu.server import config
    assert config.KV_SPILL == "auto" and config.KV_SPILL_DIR is None


def test_serverconfig_defaults():
    cfg = ServerConfig(model_path="x")
    assert cfg.kv_spill == "auto" and cfg.kv_spill_dir is None


# ── the knobs reach the loader ───────────────────────────────────────────────

def _capture_from_pretrained_kwargs(monkeypatch, cfg, status=None) -> dict:
    seen = {}

    class FakeAutoModel:
        @staticmethod
        def from_pretrained(path, **kwargs):
            seen.update(kwargs)
            return type("M", (), {
                "kv_spill_status": status,
                "max_seq_len": 8192, "tokenizer": type("T", (), {"chat_template": None})(),
                "speculator": None, "_vram_plan": object(), "running_device": "cpu",
            })()

    import vaayu.auto_model as am
    monkeypatch.setattr(am, "AutoModel", FakeAutoModel)
    import vaayu.gpu_audit as ga
    monkeypatch.setattr(ga, "audit", lambda **kw: [])
    with TestClient(create_app(cfg)):
        pass
    return seen


_OFF_LINE = "[Vaayu-Spill] OFF: MAX_BATCH_SIZE > 1 (spill is N=1 only)"


def test_batch_width_over_one_forces_spill_off(monkeypatch, capsys):
    seen = _capture_from_pretrained_kwargs(
        monkeypatch, ServerConfig(model_path="x", max_batch_size=2))
    assert seen["kv_spill"] is False
    assert _OFF_LINE in capsys.readouterr().out


@pytest.mark.parametrize("bad", ["off", "AUTO", None])
def test_an_invalid_kv_spill_is_refused_at_width_over_one_as_at_width_one(monkeypatch,
                                                                          capsys, bad):
    """Final review m9: MAX_BATCH_SIZE > 1 handed the engine False, so the gate's
    ValueError for a value it does not know never fired; the same config raised at
    width 1. Now it raises the gate's own error, before the load and the OFF line."""
    from vaayu.kv_spill import gate as G
    from .test_kv_spill_gate import _ok_inputs
    with pytest.raises(ValueError) as at_width_one:      # what the engine's gate raises
        G.decide_kv_spill(_ok_inputs(kv_spill=bad))
    with pytest.raises(ValueError) as at_width_two:
        _capture_from_pretrained_kwargs(
            monkeypatch, ServerConfig(model_path="x", max_batch_size=2, kv_spill=bad))
    assert str(at_width_two.value) == str(at_width_one.value)
    assert repr(bad) in str(at_width_two.value)
    assert _OFF_LINE not in capsys.readouterr().out


@pytest.mark.parametrize("kv_spill,width", [("auto", 1), (True, 1), (False, 1), (False, 2)])
def test_the_knobs_pass_through_and_the_off_line_stays_quiet(
        monkeypatch, capsys, kv_spill, width):
    seen = _capture_from_pretrained_kwargs(monkeypatch, ServerConfig(
        model_path="x", max_batch_size=width, kv_spill=kv_spill,
        kv_spill_dir="/mnt/ssd/spill"))
    assert seen["kv_spill"] is kv_spill
    assert seen["kv_spill_dir"] == "/mnt/ssd/spill"
    assert _OFF_LINE not in capsys.readouterr().out


def _engine_off_status():
    """What the engine records when the server hands it kv_spill=False."""
    return {"requested": False, "on": False, "reason": "KV_SPILL is False",
            "pinned": None, "max_seq_len": None, "dir": None}


@pytest.mark.parametrize("kv_spill", ["auto", True])
def test_env_status_names_the_batch_width_that_turned_spill_off(monkeypatch, kv_spill):
    status = _engine_off_status()
    _capture_from_pretrained_kwargs(monkeypatch, ServerConfig(
        model_path="x", max_batch_size=2, kv_spill=kv_spill), status)
    assert status == dict(_engine_off_status(), requested=kv_spill,
                          reason="MAX_BATCH_SIZE > 1 (spill is N=1 only)")


@pytest.mark.parametrize("kv_spill,width", [(False, 2), (False, 1), ("auto", 1)])
def test_the_engines_status_is_left_alone_otherwise(monkeypatch, kv_spill, width):
    status = _engine_off_status()
    _capture_from_pretrained_kwargs(monkeypatch, ServerConfig(
        model_path="x", max_batch_size=width, kv_spill=kv_spill), status)
    assert status == _engine_off_status()


def test_main_maps_the_config_constants_onto_serverconfig(monkeypatch):
    import uvicorn

    from vaayu.server import __main__ as entry
    from vaayu.server import config
    seen = {}
    monkeypatch.setattr(config, "MODEL_PATH", "/ckpt")
    monkeypatch.setattr(config, "KV_SPILL", False)
    monkeypatch.setattr(config, "KV_SPILL_DIR", "/mnt/ssd/spill")
    monkeypatch.setattr(entry, "create_app", lambda cfg: seen.setdefault("cfg", cfg))
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    assert entry.main() == 0
    assert seen["cfg"].kv_spill is False
    assert seen["cfg"].kv_spill_dir == "/mnt/ssd/spill"


# ── requests.jsonl ───────────────────────────────────────────────────────────

_ZERO = dict(read_bytes=0, write_bytes=0, stall_s=0.0, write_wait_s=0.0,
             spilled_layers=0)


def test_kv_spill_block_shapes():
    assert reqlog.kv_spill_block(None, None) is None
    assert reqlog.kv_spill_block(None, _ZERO) is None
    assert reqlog.kv_spill_block(_ZERO, None) is None
    b = reqlog.kv_spill_block(
        _ZERO, dict(read_bytes=2 * 10 ** 9, write_bytes=10 ** 9, stall_s=0.5,
                    write_wait_s=0.12345, spilled_layers=60))
    assert b == {"read_gb": 2.0, "write_gb": 1.0, "stall_s": 0.5,
                 "write_wait_s": 0.123, "spilled_layers": 60}


# One request's worth of spill I/O, added to counters that already hold earlier
# requests' totals: a row built without a `before` sample would show those too.
_ONE_REQUEST = {"read_gb": 2.0, "write_gb": 1.0, "stall_s": 0.5,
                "write_wait_s": 0.25, "spilled_layers": 60}


def _earlier():
    return dict(read_bytes=7 * 10 ** 9, write_bytes=3 * 10 ** 9, stall_s=4.0,
                write_wait_s=1.0, spilled_layers=12)


def _spill_one_request(c):
    c.read_bytes += 2 * 10 ** 9
    c.write_bytes += 10 ** 9
    c.stall_s += 0.5
    c.write_wait_s += 0.25
    c.spilled_layers = 60


def _spill_io():
    return SimpleNamespace(counters=SpillCounters(**_earlier()))


class SpillM(M):
    kv_spill_counters = VaayuBaseModel.kv_spill_counters

    def __init__(self):
        super().__init__()
        self._kv_spill_io = _spill_io()
        self.refuse = None          # raised before any forward, like admission

    def generate(self, **kw):
        if self.refuse is None:
            _spill_one_request(self._kv_spill_io.counters)
            return super().generate(**kw)
        if kw.get("streamer") is not None:
            kw["streamer"].end()
        raise self.refuse


class SpillBatchModel(BatchModel):
    kv_spill_counters = VaayuBaseModel.kv_spill_counters

    def __init__(self, script):
        super().__init__(script)
        self._kv_spill_io = _spill_io()

    def batched_generate(self, requests, reclaim=False, should_stop=None):
        _spill_one_request(self._kv_spill_io.counters)
        yield from super().batched_generate(requests, reclaim, should_stop)


def test_the_non_streaming_row_carries_kv_spill(tmp_path):
    asyncio.run(EngineHandle(SpillM(), log_dir=tmp_path).generate(_req()))
    assert [r["kv_spill"] for r in rows(tmp_path)] == [_ONE_REQUEST]


def test_the_streaming_row_carries_kv_spill(tmp_path):
    e = EngineHandle(SpillM(), log_dir=tmp_path)

    async def go():
        async for _ in e.stream(_req()):
            pass

    asyncio.run(go())
    assert [r["kv_spill"] for r in rows(tmp_path)] == [_ONE_REQUEST]


def test_the_batch_row_carries_kv_spill(tmp_path):
    e = EngineHandle(SpillBatchModel([(0, 65)]), log_dir=tmp_path)
    job = _Job("s", [1] * 10, 4)

    async def go():
        await e.run_batch([job])
        await _drain(job)

    asyncio.run(go())
    assert [r["kv_spill"] for r in rows(tmp_path)] == [_ONE_REQUEST]


_NOTHING = {"read_gb": 0.0, "write_gb": 0.0, "stall_s": 0.0, "write_wait_s": 0.0,
            "spilled_layers": 0}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("where", ["prepare", "generate"])
def test_a_request_with_no_forward_reports_no_spilled_layers(tmp_path, stream, where):
    m = SpillM()
    e = EngineHandle(m, log_dir=tmp_path)

    async def run():
        if not stream:
            return await e.generate(_req())
        async for _ in e.stream(_req()):
            pass

    asyncio.run(run())
    if where == "generate":
        m.refuse = RuntimeError("refused at admission")
    else:
        def boom(req):
            raise RuntimeError("template")
        e.prepare = boom
    with pytest.raises(RuntimeError):
        asyncio.run(run())
    assert [r["kv_spill"] for r in rows(tmp_path)] == [_ONE_REQUEST, _NOTHING]


@pytest.mark.parametrize("counters", [
    lambda **kw: None,                                   # spill OFF
    lambda **kw: (_ for _ in ()).throw(RuntimeError()),  # a counter read that fails
])
def test_no_counters_is_a_null_field_and_never_a_failed_request(tmp_path, counters):
    m = M()
    m.kv_spill_counters = counters
    out = asyncio.run(EngineHandle(m, log_dir=tmp_path).generate(_req()))
    assert out.completion_tokens == 3
    assert [r["kv_spill"] for r in rows(tmp_path)] == [None]


def test_a_refusal_row_has_the_same_key_set(tmp_path):
    e = EngineHandle(M(), log_dir=tmp_path)
    asyncio.run(e.generate(_req()))
    _refusal_row(e, _req(), "QueueFull", "full", stream=False)
    served, refused = rows(tmp_path)
    assert set(served) == set(refused)
    assert refused["kv_spill"] is None


# ── env.json ─────────────────────────────────────────────────────────────────

def test_env_json_says_whether_spill_is_on_and_why_not():
    m = _model(is_moe=False)
    m.kv_spill_status = {
        "requested": "auto", "on": False,
        "reason": "spill dir unusable: cannot create or stat /home/someone/c/kv (x)",
        "pinned": None, "max_seq_len": None, "dir": "/home/someone/c/kv"}
    d = envinfo.collect(m, _config())
    assert not [e for e in d["collect_errors"] if "kv_spill" in e], d["collect_errors"]
    assert d["kv_spill"]["on"] is False and d["kv_spill"]["requested"] == "auto"
    assert d["kv_spill"]["reason"].startswith("spill dir unusable")
    assert "/home/" not in json.dumps(d["kv_spill"])


def test_env_json_records_a_model_without_the_status_as_a_collect_error():
    m = _model(is_moe=False)
    del m.kv_spill_status
    d = envinfo.collect(m, _config())
    assert d["kv_spill"] is None
    assert [e for e in d["collect_errors"] if "kv_spill_status" in e]


# ── the batching hint (spill is N=1 only) ────────────────────────────────────

def _hinted(plan):
    model = _fake_dense_model(admits=True)
    model._kv_spill_plan = plan
    calls, admit = [], model._assert_context_fits
    model._assert_context_fits = lambda *a, **k: (calls.append(1), admit(*a, **k))[1]
    return model, calls, compute_and_store_batching_hint(model)


def test_a_spill_load_does_not_advertise_batching_and_runs_no_dry_run():
    model, calls, out = _hinted(object())
    assert out["helps"] is False and model._batching_helps is False
    assert "KV spill" in out["reason"] and "N=1" in out["reason"]
    assert calls == []


def test_a_load_without_spill_keeps_the_hint():
    _, calls, out = _hinted(None)
    assert out["helps"] is True and calls == [1]


# ── /health's pooled-chain estimate ──────────────────────────────────────────

class _Plan:
    """The real bound over hand-set terms. 10 layers x 100 B = 1,000 B/token;
    at 3 pins the constant is 2,000,000 + 7 x 64 x 100 = 2,044,800 B."""
    kv_layer_bytes_per_token, n_kv_layers, tail_positions = 100, 10, 64
    pooled_entry_bound = SpillPlan.pooled_entry_bound

    def kv_vram_cap(self, n_pinned):
        return 2_000_000


def _spill_model(**kw):
    m = FakeModel(per_token=1000, sessions=3, **kw)
    m._kv_spill_plan = _Plan()
    m._kv_spill_pinned = frozenset({0, 1, 2})
    return m


def test_the_constant_bound_lets_a_spill_pool_hold_full_length_chains():
    off = safe_prefix_chain_payload(FakeModel(budget=9_000_000, sessions=3,
                                              per_token=1000), 32768)
    on = safe_prefix_chain_payload(_spill_model(budget=9_000_000), 32768)
    assert off["pooled_concurrency"]["tokens_per_session"] == 3000
    assert off["pooled_concurrency"]["chains_at_full_length"] == 0
    assert on["pooled_concurrency"]["tokens_per_session"] == 32768
    assert on["pooled_concurrency"]["chains_at_full_length"] == 4   # 9e6 // 2,044,800
    assert on["pooled_concurrency"]["state"] == "derived"
    assert on["tokens"] == 32768
    for part in (None, "derived_from", "pooled_concurrency"):
        a, b = (on, off) if part is None else (on[part], off[part])
        assert set(a) == set(b)


@pytest.mark.parametrize("bits,source", [(None, "analytic"), (9, "analytic_unpacked")])
def test_a_short_spill_chain_is_the_largest_the_bound_allows(bits, source):
    p = safe_prefix_chain_payload(_spill_model(budget=3_000_000,
                                               compress_bits=bits), 32768)
    n = p["pooled_concurrency"]["tokens_per_session"]
    plan = _Plan()
    assert n == 1000
    assert plan.pooled_entry_bound(3, n) <= 1_000_000 < plan.pooled_entry_bound(3, n + 1)
    assert p["pooled_concurrency"]["chains_at_full_length"] == 1
    assert p["derived_from"]["packing_ratio"] == 1.0
    assert p["derived_from"]["ratio_source"] == source


def test_a_spill_pool_below_one_session_keeps_its_state():
    p = safe_prefix_chain_payload(_spill_model(budget=2000), 32768)
    assert p["pooled_concurrency"]["state"] == "prefix_pool_below_one_session"
    assert p["pooled_concurrency"]["tokens_per_session"] is None
