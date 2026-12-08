"""Task 2: a prefix-HIT restore the VRAM guard declines becomes a clean MISS.

Drives the real VaayuBaseModel._adopt_prefix_hit as an unbound method against
a minimal fake `self`; CPU only, no model load.
"""
from types import SimpleNamespace

import vaayu.prefix_cache as prefix_cache
from vaayu.prefix_cache import PrefixCacheStore
from vaayu.vaayu_base import VaayuBaseModel


class _Kv:
    def __init__(self, seq_len=12):
        self.calls = []
        self.seq_len = int(seq_len)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """The positions this cache holds -- the capacity the restore has
        already allocated (what _adopt_prefix_hit hands the guard as
        `cap_start`), and after `crop` the length it kept, which is what
        _adopt_prefix_hit reports."""
        return self.seq_len

    def to_device(self, device):
        self.calls.append(("to_device", device))

    def crop(self, n):
        """Length-only, with the `min` every real cache class takes: a crop
        above what the cache holds is a no-op, not a lengthening."""
        self.calls.append(("crop", n))
        self.seq_len = min(self.seq_len, int(n))


class _Writer:
    def __init__(self):
        self.truncates = []

    def enqueue_truncate(self, sid, n):
        self.truncates.append((sid, n))


def _model(admit, store=None):
    asked = []

    def guard(prompt_len, match_len, cap_start, n_kv_layers, *, compressed):
        asked.append((prompt_len, match_len, cap_start, n_kv_layers, compressed))
        return admit

    return SimpleNamespace(
        running_device="cpu",
        _kv_writer=_Writer(),
        _prefix_cache=store if store is not None else PrefixCacheStore(10 ** 6),
        _admit_prefix_restore=guard,
        asked=asked,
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


def test_an_admitted_restore_is_unchanged(monkeypatch):
    seen = _spy_restore(monkeypatch)
    kv, m = _Kv(), _model(True)
    assert _adopt(m, kv, match_len=12, prompt_len=12) == 11   # clamped
    assert kv.calls == [("to_device", "cpu"), ("crop", 11)]
    assert m.asked == [], "the guard now runs before lookup, not in adopt"
    assert m._kv_writer.truncates == [("s", 11)]
    assert seen == []


def test_a_crop_that_lands_short_reports_what_the_cache_kept(monkeypatch):
    """CACHED-TOKENS-ONE-LENGTH-OVERREPORT: a cache shorter than the match it
    was cropped to reports its own length, the on-disk record is truncated to
    the same, and the store's counter gives the difference back."""
    _spy_restore(monkeypatch)
    kv, m = _Kv(seq_len=9), _model(True)
    m._prefix_cache.matched_tokens = 12
    assert _adopt(m, kv, match_len=12, prompt_len=20) == 9
    assert kv.calls == [("to_device", "cpu"), ("crop", 12)]
    assert m._kv_writer.truncates == [("s", 9)]
    assert m._prefix_cache.matched_tokens == 9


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
    model._admit_prefix_restore = lambda *a, **k: False
    model._assert_context_fits = lambda *a, **k: None
    model._create_kv_cache = lambda: _FRESH
    model._persist_and_store = lambda *a, **k: None
    VaayuBaseModel.generate(model, input_ids=_PROMPT, session_id="s1",
                            max_new_tokens=3)
    assert pc.peek_restore("s1", [1, 2, 3, 4, 5])[0] == 5, \
        "premise: the entry is in the pool and servable"
    assert handed == [], "a decline never reaches lookup"
    assert seen == [_FRESH]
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
    model._admit_prefix_restore = lambda *a, **k: False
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
    assert pc.peek_restore("s1", [1, 2, 3, 4, 5])[0] == 5, \
        "premise: the entry is in the pool and servable"
    assert handed == [], "a decline never reaches lookup"
    assert forwards[0][0] is fresh
    assert forwards[0][1] == _PROMPT.shape[1], "full prefill, not a tail"
    decl, miss, hit = _decline_lines(capsys.readouterr().out)
    assert len(decl) == 1 and miss == [] and hit == []


def test_speculative_generate_does_not_re_park_a_declined_entry_on_abort(
        monkeypatch):
    """_checked_out must stay None on a decline: the entry is already back in
    the pool, so the except handler re-parking it would park it twice."""
    pc = _parked_pool()
    model = _FakeSpecModel(pc)
    model._admit_prefix_restore = lambda *a, **k: False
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
    assert calls == [], ("a decline pops nothing, so nothing is re-parked "
                         "on the abort either")


# --- the guard runs BEFORE lookup: a decline pops, rebuilds and counts nothing
def _gen_model(pc, admit=False):
    model = VaayuBaseModel.__new__(VaayuBaseModel)
    model.running_device = "cpu"
    model._prefix_cache = pc
    model._kv_writer = _Writer()
    model._admit_prefix_restore = lambda *a, **k: admit
    model._assert_context_fits = lambda *a, **k: None
    model._create_kv_cache = lambda: _FRESH
    model._persist_and_store = lambda *a, **k: None
    return model


def _stub_hf_generate(monkeypatch):
    monkeypatch.setattr(GenerationMixin, "generate",
                        lambda self, *a, **k: torch.tensor([[9]]))


def _forbid_lookup(pc):
    def lookup(*a, **k):
        raise AssertionError("lookup() must not run on a declined restore")
    pc.lookup = lookup


def test_a_declined_restore_never_calls_lookup(monkeypatch, capsys):
    _stub_hf_generate(monkeypatch)
    pc = _parked_pool()
    _forbid_lookup(pc)
    stores = []
    pc.store = lambda *a, **k: stores.append(a)
    pool_before = dict(pc._pool)
    VaayuBaseModel.generate(_gen_model(pc), input_ids=_PROMPT,
                            session_id="s1", max_new_tokens=3)
    assert dict(pc._pool) == pool_before, "the entry is still in the pool"
    assert stores == [], "nothing was popped, so nothing is re-stored"
    assert (pc.hits, pc.misses, pc.declines) == (0, 1, 1)
    assert pc.lookup_tokens == _PROMPT.shape[1]
    assert pc.decompressions == 0
    assert len(_decline_lines(capsys.readouterr().out)[0]) == 1


def test_the_speculative_path_declines_before_lookup_too(monkeypatch):
    pc = _parked_pool()
    _forbid_lookup(pc)
    model = _FakeSpecModel(pc)
    model._admit_prefix_restore = lambda *a, **k: False
    from tests.test_speculative_prefix_reuse import _FakeSpecCache
    model._create_kv_cache = lambda: _FakeSpecCache(seq_len=0)
    VaayuBaseModel.speculative_generate(model, _PROMPT, max_new_tokens=2,
                                        session_id="s1")
    assert (pc.hits, pc.misses, pc.declines) == (0, 1, 1)
    assert "s1" in pc._pool


def test_a_plain_miss_still_counts_through_lookup(monkeypatch):
    _stub_hf_generate(monkeypatch)
    pc = PrefixCacheStore(budget_bytes=10 ** 9)
    calls = []
    real = pc.lookup
    pc.lookup = lambda *a, **k: calls.append(1) or real(*a, **k)
    VaayuBaseModel.generate(_gen_model(pc, admit=True), input_ids=_PROMPT,
                            session_id="s1", max_new_tokens=3)
    assert calls == [1]
    assert (pc.misses, pc.lookup_tokens, pc.declines) == (1, _PROMPT.shape[1], 0)


def test_a_named_session_with_a_zero_length_match_is_still_a_hit(monkeypatch):
    _stub_hf_generate(monkeypatch)
    pc = _parked_pool()                       # holds [1,2,3,4,5] under "s1"
    calls = []
    real = pc.lookup
    pc.lookup = lambda *a, **k: calls.append(1) or real(*a, **k)
    other = torch.tensor([[9, 8, 7, 6, 5]])   # m == 0 against the entry
    asked = []
    model = _gen_model(pc, admit=False)
    model._admit_prefix_restore = lambda *a, **k: asked.append(a) or False
    VaayuBaseModel.generate(model, input_ids=other, session_id="s1",
                            max_new_tokens=3)
    assert calls == [1], "m == 0 must not skip lookup"
    assert asked == [], "m == 0 is not a restore, so nothing to admit"
    assert (pc.hits, pc.declines) == (1, 0)


def test_a_one_token_prompt_is_declined_before_lookup(monkeypatch):
    _stub_hf_generate(monkeypatch)
    pc = _parked_pool()
    _forbid_lookup(pc)
    VaayuBaseModel.generate(_gen_model(pc, admit=True),
                            input_ids=torch.tensor([[1]]), session_id="s1",
                            max_new_tokens=3)
    assert (pc.hits, pc.misses, pc.declines) == (0, 1, 1)
    assert "s1" in pc._pool


def test_a_raising_peek_serves_a_full_prefill_not_a_crash(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(
        GenerationMixin, "generate",
        lambda self, *a, **k: seen.append(k["past_key_values"]) or torch.tensor([[9]]))
    pc = _parked_pool()

    def peek(*a, **k):
        raise RuntimeError("peek blew up")

    pc.peek_restore = peek
    _forbid_lookup(pc)
    VaayuBaseModel.generate(_gen_model(pc, admit=True), input_ids=_PROMPT,
                            session_id="s1", max_new_tokens=3)
    assert seen == [_FRESH]
    assert "s1" in pc._pool
    assert "peek blew up" in capsys.readouterr().out


def test_speculative_raising_peek_serves_a_full_prefill_not_a_crash(capsys):
    from tests.test_speculative_prefix_reuse import _FakeSpecCache
    pc = _parked_pool()

    def peek(*a, **k):
        raise RuntimeError("peek blew up")

    pc.peek_restore = peek
    _forbid_lookup(pc)
    model = _FakeSpecModel(pc)
    model._admit_prefix_restore = lambda *a, **k: True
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
    assert forwards[0][0] is fresh
    assert forwards[0][1] == _PROMPT.shape[1], "full prefill, not a tail"
    assert "s1" in pc._pool
    assert "peek blew up" in capsys.readouterr().out


def _lookup_that_counts_the_hit_then_raises(pc):
    """A rebuild failing INSIDE lookup(): the hit is already counted (and the
    entry popped) when it raises -- the case `counted_hit=True` exists for."""
    real = pc.lookup

    def lookup(*a, **k):
        real(*a, **k)
        raise RuntimeError("lookup blew up")

    pc.lookup = lookup


def test_a_raising_lookup_serves_a_full_prefill_not_a_crash(monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(
        GenerationMixin, "generate",
        lambda self, *a, **k: seen.append(k["past_key_values"]) or torch.tensor([[9]]))
    pc = _parked_pool()
    before = (pc.hits, pc.matched_tokens, pc.misses, pc.declines)
    _lookup_that_counts_the_hit_then_raises(pc)
    VaayuBaseModel.generate(_gen_model(pc, admit=True), input_ids=_PROMPT,
                            session_id="s1", max_new_tokens=3)
    assert seen == [_FRESH]
    out = capsys.readouterr().out
    assert "lookup raised" in out and "lookup blew up" in out
    assert (pc.hits, pc.matched_tokens) == before[:2], "the counted hit is taken back"
    assert (pc.misses, pc.declines) == (before[2] + 1, before[3] + 1)


def test_speculative_raising_lookup_serves_a_full_prefill_not_a_crash(capsys):
    from tests.test_speculative_prefix_reuse import _FakeSpecCache
    pc = _parked_pool()
    before = (pc.hits, pc.matched_tokens, pc.misses, pc.declines)
    _lookup_that_counts_the_hit_then_raises(pc)
    model = _FakeSpecModel(pc)
    model._admit_prefix_restore = lambda *a, **k: True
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
    assert forwards[0][0] is fresh
    assert forwards[0][1] == _PROMPT.shape[1], "full prefill, not a tail"
    out = capsys.readouterr().out
    assert "lookup raised" in out and "lookup blew up" in out
    assert (pc.hits, pc.matched_tokens) == before[:2]
    assert (pc.misses, pc.declines) == (before[2] + 1, before[3] + 1)
