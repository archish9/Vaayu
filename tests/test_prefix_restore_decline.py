"""Task 2: a prefix-HIT restore the VRAM guard declines becomes a clean MISS.

Drives the real VaayuBaseModel._adopt_prefix_hit as an unbound method against
a minimal fake `self`; CPU only, no model load.
"""
from types import SimpleNamespace

import vaayu.prefix_cache as prefix_cache
from vaayu.vaayu_base import VaayuBaseModel


class _Kv:
    def __init__(self):
        self.calls = []

    def to_device(self, device):
        self.calls.append(("to_device", device))

    def crop(self, n):
        self.calls.append(("crop", n))


class _Writer:
    def __init__(self):
        self.truncates = []

    def enqueue_truncate(self, sid, n):
        self.truncates.append((sid, n))


def _model(admit, store=None):
    return SimpleNamespace(
        running_device="cpu",
        _kv_writer=_Writer(),
        _prefix_cache=store if store is not None else object(),
        _admit_prefix_restore=lambda kv, prompt_len: admit,
    )


def _adopt(model, kv, match_len=10, prompt_len=12, sid="s"):
    return VaayuBaseModel._adopt_prefix_hit(model, kv, match_len, prompt_len, sid,
                                         [1, 2, 3])


def _spy_restore(monkeypatch, returns=True):
    seen = []

    def fake(store, sid, token_ids, cache, prefix_len):
        seen.append((store, sid, token_ids, cache, prefix_len))
        return returns

    monkeypatch.setattr(prefix_cache, "restore_on_abort", fake)
    return seen


def test_a_declined_restore_returns_zero_and_never_moves_the_cache(monkeypatch):
    _spy_restore(monkeypatch)
    kv = _Kv()
    assert _adopt(_model(False), kv) == 0
    assert kv.calls == []


def test_a_declined_restore_does_not_truncate_the_on_disk_record(monkeypatch):
    _spy_restore(monkeypatch)
    m = _model(False)
    _adopt(m, _Kv())
    assert m._kv_writer.truncates == []


def test_a_declined_restore_puts_the_popped_entry_back(monkeypatch):
    seen = _spy_restore(monkeypatch)
    store, kv = object(), _Kv()
    m = _model(False, store)
    _adopt(m, kv, match_len=10)
    assert len(seen) == 1
    s, sid, tokens, cache, plen = seen[0]
    assert tokens == [1, 2, 3]
    assert (s, sid, cache, plen) == (store, "s", kv, 10)


def test_a_declined_restore_survives_a_cache_that_cannot_be_re_parked(
        monkeypatch, capsys):
    seen = _spy_restore(monkeypatch, returns=False)
    kv = _Kv()
    assert _adopt(_model(False), kv) == 0
    assert len(seen) == 1 and kv.calls == []
    out = capsys.readouterr().out
    assert "[Vaayu-Prefix]" in out and "declin" in out.lower()


def test_an_admitted_restore_is_unchanged(monkeypatch):
    seen = _spy_restore(monkeypatch)
    kv, m = _Kv(), _model(True)
    assert _adopt(m, kv, match_len=12, prompt_len=12) == 11   # clamped
    assert kv.calls == [("to_device", "cpu"), ("crop", 11)]
    assert m._kv_writer.truncates == [("s", 11)]
    assert seen == []


# --- the two call sites: a declined HIT must run as a MISS ------------------
import pytest
import torch
from transformers.generation.utils import GenerationMixin

from tests.test_speculative_prefix_reuse import _FakeSpecModel
from vaayu.prefix_cache import PrefixCacheStore

_PROMPT = torch.tensor([[1, 2, 3, 4, 5]])


def _parked_pool():
    """A pool holding one session's entry, so the next lookup HITs."""
    from tests.test_speculative_prefix_reuse import _FakeSpecCache
    pc = PrefixCacheStore(budget_bytes=10 ** 9)
    popped = _FakeSpecCache(seq_len=5)
    pc.store("s1", [1, 2, 3, 4, 5], popped)
    return pc


def _spy_pool_cache(pc):
    """Records the cache object lookup() hands out."""
    handed = []
    real = pc.lookup

    def lookup(*a, **k):
        kv, m = real(*a, **k)
        handed.append(kv)
        return kv, m

    pc.lookup = lookup
    return handed


def _decline_lines(out):
    return ([l for l in out.splitlines() if "RESTORE DECLINED" in l],
            [l for l in out.splitlines() if "] MISS" in l or " MISS " in l],
            [l for l in out.splitlines() if "] HIT" in l or " HIT " in l])


def test_generate_runs_a_declined_hit_as_a_fresh_miss(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(
        GenerationMixin, "generate",
        lambda self, *a, **k: seen.append(k["past_key_values"]) or torch.tensor([[9]]))
    pc = _parked_pool()
    handed = _spy_pool_cache(pc)
    model = VaayuBaseModel.__new__(VaayuBaseModel)
    model.running_device = "cpu"
    model._prefix_cache = pc
    model._kv_writer = _Writer()
    model._admit_prefix_restore = lambda kv, n: False
    model._assert_context_fits = lambda *a, **k: None
    model._create_kv_cache = lambda: _FRESH
    model._persist_and_store = lambda *a, **k: None
    VaayuBaseModel.generate(model, input_ids=_PROMPT, session_id="s1",
                            max_new_tokens=3)
    assert handed[0] is not None, "premise: lookup HIT"
    assert seen == [_FRESH] and seen[0] is not handed[0]
    decl, miss, hit = _decline_lines(capsys.readouterr().out)
    assert len(decl) == 1 and miss == [] and hit == []
    assert model._kv_writer.truncates == []


class _FakeCacheMarker:
    pass


_FRESH = _FakeCacheMarker()


def test_speculative_generate_runs_a_declined_hit_as_a_fresh_miss(
        monkeypatch, capsys):
    from tests.test_speculative_prefix_reuse import _FakeSpecCache
    pc = _parked_pool()
    handed = _spy_pool_cache(pc)
    model = _FakeSpecModel(pc)
    model._admit_prefix_restore = lambda kv, n: False
    fresh = _FakeSpecCache(seq_len=0)
    model._create_kv_cache = lambda: fresh
    forwards = []
    real_forward = model.forward

    def forward(input_ids, past_key_values=None, **k):
        forwards.append((past_key_values, input_ids.shape[1]))
        return real_forward(input_ids, past_key_values=past_key_values, **k)

    model.forward = forward
    VaayuBaseModel.speculative_generate(model, _PROMPT, max_new_tokens=2,
                                        session_id="s1")
    assert handed[0] is not None, "premise: lookup HIT"
    assert forwards[0][0] is fresh and fresh is not handed[0]
    assert forwards[0][1] == _PROMPT.shape[1], "full prefill, not a tail"
    decl, miss, hit = _decline_lines(capsys.readouterr().out)
    assert len(decl) == 1 and miss == [] and hit == []


def test_speculative_generate_does_not_re_park_a_declined_entry_on_abort(
        monkeypatch):
    """_checked_out must stay None on a decline: the entry is already back in
    the pool, so the except handler re-parking it would park it twice."""
    pc = _parked_pool()
    model = _FakeSpecModel(pc)
    model._admit_prefix_restore = lambda kv, n: False
    calls = []
    real = prefix_cache.restore_on_abort

    def spy(*a, **k):
        calls.append(a[3])
        return real(*a, **k)

    monkeypatch.setattr(prefix_cache, "restore_on_abort", spy)

    def boom(*a, **k):
        raise RuntimeError("forward died")

    model.forward = boom
    with pytest.raises(RuntimeError):
        VaayuBaseModel.speculative_generate(model, _PROMPT, max_new_tokens=2,
                                            session_id="s1")
    assert len(calls) == 1, "only _adopt_prefix_hit may re-park the entry"
