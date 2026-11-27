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
