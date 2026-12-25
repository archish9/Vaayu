"""KV spill, Task 8: the prefix pool, PREFIX_COMPRESS, the spill disk budget,
aborts and cross-session borrows coexist with spill. CPU.

What is checked here:
* the pool charges a spilled cache its RAM (resident rings + tails), never the
  spilled layers' disk bytes, and keeps spilled entries out of its measured
  bytes/token;
* every pop that is not a checkout releases the entry's spill file (R11), and a
  store never releases the cache it is storing;
* every path that drops a live spill cache without pooling it releases it (R32);
* compress-on-evict leaves the spilled layers in their file, and a compressed
  BORROW leaves the owner's entry, state and file intact while the borrower gets
  a file of its own (R34);
* admission refuses when the spill disk budget is short, after evicting pooled
  spilled entries, and does not charge the landing buffers SpillIO allocated at
  load a second time (R33);
* the load-time pool-floor WARNING sizes a spill entry off its RAM bytes.

Geometries are the synthetic rows of tests/test_kv_spill_cache.py (CLAUDE.md §5):
a Llama-70B-like (8 KV heads x 128) and a Llama-1B-like (8 x 64) row on an
8-layer stand-in whose layers 0..3 are pinned and 4..7 spill.
"""
import dataclasses
import math
import os
import re
import types

import pytest
import torch

from tests.test_kv_spill_cache import (CHUNK, DRAFT, GEOS, N_LAYERS, ORDER, PINNED,
                                       TAIL_KEEP, _check, _feed, _forward, _kv, _plan,
                                       _ref_like, _same)
from vaayu import kv_compress
from vaayu.kv_compress import CompressedKV, compress_cache, decompress_cache
from vaayu.kv_spill import io as P_io
from vaayu.kv_spill.cache import SpillKVCache
from vaayu import prefix_cache as PC
from vaayu import vaayu_base as VB
from vaayu.prefix_cache import PrefixCacheStore, restore_on_abort
from vaayu.vaayu_base import FP8DynamicCache, VaayuBaseModel, prefix_floor_warning
from vaayu.vram_plan import VramPlanError, predict_peak_vram

GEO = "llama-1b-like"
N = 600            # positions per pooled cache: several flush blocks written, plus a tail
IDS = list(range(N + 1))     # an entry's token_ids run one past its cache
SPILLED = tuple(sorted(ORDER, reverse=True))


class _Env:
    def __init__(self, tmp_path):
        self.dir = str(tmp_path)
        self.ios, self.caches = [], []

    def io(self, geo=GEO, budget=1 << 34, max_seq_len=2048, plan=None):
        plan = _plan(geo, max_seq_len) if plan is None else plan
        io = P_io.SpillIO(device="cpu", plan=plan, directory=self.dir,
                          disk_budget_bytes=budget)
        self.ios.append(io)
        return io

    def cache(self, io, n=N, force=ORDER, tag=1, geo=GEO, with_ref=False):
        """A spill cache fed n positions (force=(): nothing spills), and with
        with_ref the plain bf16 ring fed the same, compared at every update."""
        sp = SpillKVCache(io=io, pinned_layers=PINNED, spill_order=ORDER,
                          kv_vram_cap_bytes=1 << 40, grow_step=CHUNK, tail_keep=TAIL_KEEP,
                          force_spill=force)
        sp._cap_ceiling = io.plan.cap_positions
        ref = _ref_like(sp) if with_ref else None
        _feed(sp, ref, n, geo, tag)
        self.caches.append(sp)
        return (sp, ref) if with_ref else sp

    def fds(self):
        """Open fds on files in the spill dir. An O_TMPFILE file reads back as
        '<dir>/#<inode> (deleted)', the mkstemp fallback as '<dir>/tmpXXXX (deleted)'."""
        root = os.path.realpath(self.dir) + os.sep
        out = []
        for fd in os.listdir("/proc/self/fd"):
            try:
                link = os.readlink(f"/proc/self/fd/{fd}")
            except OSError:
                continue
            if link.startswith(root):
                out.append(link)
        return out


@pytest.fixture
def env(tmp_path):
    e = _Env(tmp_path)
    yield e
    for c in e.caches:
        c.release_spill()
    for io in e.ios:
        io.close()


def _forward_spilled_only(sp, ref, n, geo, tag):
    """One forward of n positions through both caches, comparing what the
    SPILLED layers return (their KV is exact; a compressed rebuild's resident
    layers are lossy by design)."""
    sp.begin_forward(n)
    try:
        for L in range(N_LAYERS):
            k, v = _kv(geo, n, tag, L)
            b = sp.update(k.clone(), v.clone(), L)
            a = ref.update(k, v, L)
            if sp.is_spilled(L):
                _check(a, b, (tag, L))
    finally:
        sp.end_forward()


# --- the pool's accounting -------------------------------------------------------

def test_evicting_a_spilled_entry_frees_its_disk(env):
    io = env.io()
    store = PrefixCacheStore(budget_bytes=1)    # holds one entry: each store evicts the rest
    a = env.cache(io, tag=1)
    store.store("a", IDS, a)
    used = io.disk_used_bytes()
    assert used == a.spill_disk_bytes() > 0
    b = env.cache(io, tag=2)
    store.store("b", IDS, b)                    # evicts "a"
    assert list(store._pool) == ["b"]
    assert a.spill_disk_bytes() == 0, "the evicted entry's spill file is still open"
    assert io.disk_used_bytes() == b.spill_disk_bytes() <= used
    assert len(env.fds()) == 1


@pytest.mark.parametrize("geo", GEOS)
def test_store_charges_only_resident_bytes_for_a_spilled_cache(env, geo):
    io = env.io(geo)
    full = env.cache(io, force=(), tag=1, geo=geo)    # nothing spilled: every layer resident
    store = PrefixCacheStore(budget_bytes=1 << 40)
    store.store("full", IDS, full)
    x, rate = store._pool["full"].nbytes, store.measured_bytes_per_token()
    sp = env.cache(io, tag=2, geo=geo)
    resident = sp.resident_bytes()
    # Room for "full" plus the spilled cache's resident part, NOT for the measured
    # rate times its length (what an unspilled cache that long costs).
    store.set_budget(x + resident)
    assert int(len(IDS) * rate) + x > store.budget_bytes, "premise"
    store.store("sp", IDS, sp)
    assert set(store._pool) == {"full", "sp"}, "the spilled cache was priced at the full rate"
    e = store._pool["sp"]
    assert e.spilled and not store._pool["full"].spilled
    assert e.nbytes == sp.resident_bytes() < x


def test_measured_rate_ignores_spilled_entries(env):
    io = env.io()
    store = PrefixCacheStore(budget_bytes=1 << 40)
    store.store("sp", IDS, env.cache(io, tag=1))
    assert store.measured_bytes_per_token() is None   # nothing unspilled to measure from
    store.store("full", IDS, env.cache(io, force=(), tag=2))
    assert store.measured_bytes_per_token() == store._pool["full"].nbytes / len(IDS)


def test_lookup_returns_the_same_spilled_cache_and_bytes(env):
    io = env.io()
    sp, ref = env.cache(io, with_ref=True)
    f, disk = sp._file, sp.spill_disk_bytes()
    store = PrefixCacheStore(budget_bytes=1 << 40)
    store.store("s", IDS, sp)
    got, m = store.lookup("s", IDS + [7], device="cpu")
    assert got is sp and m == len(IDS)
    assert got.spilled_layers == SPILLED and got._file is f and got.spill_disk_bytes() == disk
    got.to_device("cpu")
    _forward(got, ref, DRAFT + 1, GEO, tag=9)
    _forward(got, ref, 1, GEO, tag=10)


def test_compress_round_trip_leaves_spilled_bytes_untouched(env):
    io = env.io()
    sp, ref = env.cache(io, with_ref=True)
    sp._file.wait_writes()       # the counter moves when a queued write completes
    disk, written = sp.spill_disk_bytes(), io.counters.write_bytes
    clone = decompress_cache(compress_cache(ref), "cpu")     # the same round trip, unspilled
    store = PrefixCacheStore(budget_bytes=1 << 40, compress_bits=9)
    store.store("s", IDS, sp)
    e = store._pool["s"]
    assert isinstance(e.cache, CompressedKV) and e.spilled
    st = e.cache.spill_state
    assert st is not None and st.file is not None and set(st.submitted) == set(ORDER)
    for L in ORDER:                                     # empty placeholders, true lengths
        assert e.cache.k_idx[L] is None and e.cache.v_idx[L] is None
        assert e.cache.seq_lens[L] == N
    tails = sum(tk.nbytes + tv.nbytes for tk, tv in st.tails.values())
    assert tails > 0 and e.nbytes == e.cache.nbytes and e.nbytes > tails
    # Compression moved no spilled byte: same file, same size, nothing rewritten.
    assert io.disk_used_bytes() == disk and io.counters.write_bytes == written
    got, _ = store.lookup("s", IDS + [7], device="cpu")
    env.caches.append(got)
    assert isinstance(got, SpillKVCache) and got.spilled_layers == SPILLED
    assert got._cap_ceiling == io.plan.cap_positions
    for L in PINNED:                                    # resident: the unspilled round trip
        u = clone._seq_len[L]
        assert got._seq_len[L] == u
        assert _same(got.key_cache[L][..., :u, :], clone.key_cache[L][..., :u, :])
        assert _same(got.value_cache[L][..., :u, :], clone.value_cache[L][..., :u, :])
    # Spilled: what a forward returns for them is the exact KV, before and after.
    _forward_spilled_only(got, ref, DRAFT + 1, GEO, tag=11)
    _forward_spilled_only(got, ref, 1, GEO, tag=12)


# --- R11: releasing on every pop that is not a checkout ---------------------------

def test_release_payload_closes_both_payload_kinds(env, capsys):
    io = env.io()
    sp = env.cache(io, tag=1)
    PC._release_payload(sp)
    assert sp.spill_disk_bytes() == 0
    packed = compress_cache(env.cache(io, tag=2))
    f = packed.spill_state.file
    assert f is not None and f.allocated_bytes > 0
    PC._release_payload(packed)
    assert f.allocated_bytes == 0
    assert io.disk_used_bytes() == 0 and env.fds() == []
    # Anything else is left alone, and a release that raises is announced, not raised.
    for other in (None, FP8DynamicCache(quantize=False), compress_cache(_ref_like(sp))):
        PC._release_payload(other)

    class Boom:
        def release_spill(self):
            raise OSError("EIO on close")
    capsys.readouterr()
    PC._release_payload(Boom())
    assert "WARNING" in capsys.readouterr().out


@pytest.mark.parametrize("how", ["replace", "concurrent", "drop", "set_budget", "pressure"])
def test_every_non_checkout_pop_releases_the_spill_file(env, monkeypatch, how):
    io = env.io()
    old = env.cache(io, tag=1)
    store = PrefixCacheStore(budget_bytes=1 << 40)
    store.store("a", IDS, old)
    gone = [old]
    if how == "replace":                                 # store's own-entry pop
        store.store("a", IDS, env.cache(io, tag=2))
    elif how == "concurrent":                            # store's second own-entry pop
        new, other = env.cache(io, tag=2), env.cache(io, tag=3)
        real = new.to_cpu

        def racing_to_cpu():
            store.store("a", IDS, other)                 # lands while `new` is copied
            real()
        monkeypatch.setattr(new, "to_cpu", racing_to_cpu)
        store.store("a", IDS, new)
        gone.append(other)
        assert store._pool["a"].cache is new
    elif how == "drop":
        store.drop("a")
    elif how == "set_budget":                            # cap-driven eviction
        store.store("b", IDS, env.cache(io, tag=2))
        store.set_budget(0)
    elif how == "pressure":                              # store's budget eviction
        store.set_budget(1)
        store.store("b", IDS, env.cache(io, tag=2))
    for c in gone:
        assert c.spill_disk_bytes() == 0, f"{how}: a popped entry's spill file is still open"
    pooled = [e for e in store._pool.values() if e.spilled]
    assert len(env.fds()) == len(pooled)
    assert io.disk_used_bytes() == sum(e.cache.spill_disk_bytes() for e in pooled)


def test_store_never_releases_the_cache_it_is_storing(env):
    io = env.io()
    sp, ref = env.cache(io, with_ref=True)
    store = PrefixCacheStore(budget_bytes=1 << 40)
    store.store("a", IDS, sp)
    store.store("a", IDS, sp)        # the same object, again under its own id
    assert sp._file is not None and sp.spill_disk_bytes() > 0
    got, _ = store.lookup("a", IDS + [1], device="cpu")
    assert got is sp
    got.to_device("cpu")
    _forward(got, ref, 1, GEO, tag=5)


# --- R32: every dropped live spill cache is released -------------------------------

@pytest.mark.parametrize("why", ["miss", "crop_raises", "store_raises"])
def test_restore_on_abort_releases_a_cache_it_drops(env, monkeypatch, capsys, why):
    io = env.io()
    sp = env.cache(io)
    store = PrefixCacheStore(budget_bytes=1 << 40)
    prefix = 0 if why == "miss" else 300
    if why == "crop_raises":
        def bad_crop(n):
            raise RuntimeError("reload failed")
        monkeypatch.setattr(sp, "crop", bad_crop)
    elif why == "store_raises":
        def bad_store(*a, **k):
            raise MemoryError("park failed")
        monkeypatch.setattr(store, "store", bad_store)
    assert restore_on_abort(store, "s", IDS, sp, prefix) is False
    assert sp.spill_disk_bytes() == 0 and env.fds() == []


def test_restore_on_abort_keeps_the_file_of_a_cache_it_restores(env):
    io = env.io()
    sp, ref = env.cache(io, with_ref=True)
    store = PrefixCacheStore(budget_bytes=1 << 40)
    assert restore_on_abort(store, "s", IDS, sp, 300) is True
    assert sp.spill_disk_bytes() > 0 and store._pool["s"].cache is sp
    got, m = store.lookup("s", IDS, device="cpu")
    got.to_device("cpu")
    ref.crop(300)
    _forward(got, ref, 1, GEO, tag=3)


def test_persist_and_store_releases_a_cache_the_pool_refused(env, monkeypatch, capsys):
    io = env.io()
    sp = env.cache(io)
    store = PrefixCacheStore(budget_bytes=1 << 40)

    def refuse(*a, **k):
        raise MemoryError("park failed")
    monkeypatch.setattr(store, "store", refuse)
    adopter = VaayuBaseModel.__new__(VaayuBaseModel)
    adopter._kv_writer = None
    adopter._persist_and_store(store, "s", sp, IDS)          # announced, never raised
    assert "could not store" in capsys.readouterr().out
    assert sp.spill_disk_bytes() == 0 and env.fds() == []


class _Released:
    """A stand-in cache that counts release_spill calls (what _release_payload
    calls on a SpillKVCache); the rest is test_speculative_prefix_reuse's fake."""

    def __init__(self, seq_len=0):
        from tests.test_speculative_prefix_reuse import _FakeSpecCache
        self._fake = _FakeSpecCache(seq_len)
        self.released = 0

    def __getattr__(self, name):
        return getattr(self._fake, name)

    @property
    def seq_len(self):
        return self._fake.seq_len

    @seq_len.setter
    def seq_len(self, n):
        self._fake.seq_len = n

    def release_spill(self):
        self.released += 1


def _spec_model(pc, *, spill=True):
    from tests.test_speculative_prefix_reuse import _FakeSpecModel
    model = _FakeSpecModel(pc)
    made = []
    model._create_kv_cache = lambda: made.append(_Released()) or made[-1]
    model._kv_spill_plan = object() if spill else None
    return model, made


@pytest.mark.parametrize("abort", [False, True])
def test_speculative_generate_with_the_pool_off_releases_its_own_cache(abort):
    model, made = _spec_model(None)
    prompt = torch.tensor([[1, 2, 3, 4, 5]])
    if abort:
        def boom(*a, **k):
            raise RuntimeError("forward died")
        model.forward = boom
        with pytest.raises(RuntimeError):
            VaayuBaseModel.speculative_generate(model, prompt, max_new_tokens=3)
    else:
        VaayuBaseModel.speculative_generate(model, prompt, max_new_tokens=3)
    assert len(made) == 1 and made[0].released == 1


def test_speculative_generate_with_spill_off_makes_no_cache_of_its_own():
    """Spill OFF: forward makes the cache, exactly as before this change."""
    model, made = _spec_model(None, spill=False)
    VaayuBaseModel.speculative_generate(model, torch.tensor([[1, 2, 3]]), max_new_tokens=2)
    assert made == []


def test_speculative_generate_releases_a_declined_fresh_cache_on_abort():
    from tests.test_prefix_restore_decline import _parked_pool
    pc = _parked_pool()
    model, made = _spec_model(pc)
    model._admit_prefix_restore = lambda *a, **k: False

    def boom(*a, **k):
        raise RuntimeError("forward died")
    model.forward = boom
    with pytest.raises(RuntimeError):
        VaayuBaseModel.speculative_generate(model, torch.tensor([[1, 2, 3, 4, 5]]),
                                            max_new_tokens=2, session_id="s1")
    assert len(made) == 1 and made[0].released == 1
    assert "s1" in pc._pool, "the declined entry stays pooled"


@pytest.mark.parametrize("where", ["adopt_raises", "zero_length"])
def test_speculative_generate_releases_a_handed_cache_it_drops(where):
    pc = PrefixCacheStore(budget_bytes=1 << 40)
    pooled = _Released(seq_len=5)
    pc.store("s1", [1, 2, 3, 4, 5], pooled)
    model, made = _spec_model(pc)
    if where == "adopt_raises":
        def bad_adopt(*a, **k):
            raise RuntimeError("to_device OOM")
        model._adopt_prefix_hit = bad_adopt
        prompt = torch.tensor([[1, 2, 3, 4, 5]])
    else:
        model._adopt_prefix_hit = lambda *a, **k: 0
        prompt = torch.tensor([[1, 2, 3, 4, 5]])
    VaayuBaseModel.speculative_generate(model, prompt, max_new_tokens=2, session_id="s1")
    assert pooled.released == 1, f"{where}: the checked-out cache was dropped unreleased"
    assert len(made) == 1 and made[0].released == 0, "the fresh cache is pooled, not released"
    assert pc._pool["s1"].cache is made[0]


@pytest.mark.parametrize("where", ["adopt_raises", "zero_length", "forward_aborts_on_a_miss"])
def test_generate_with_the_pool_on_releases_a_cache_it_drops(monkeypatch, where):
    from transformers.generation.utils import GenerationMixin
    pc = PrefixCacheStore(budget_bytes=1 << 40)
    pooled = _Released(seq_len=5)
    pc.store("s1", [1, 2, 3, 4, 5], pooled)
    made = []
    m = VaayuBaseModel.__new__(VaayuBaseModel)
    m.running_device = "cpu"
    m._prefix_cache = pc
    m._kv_writer = None
    m._admit_prefix_restore = lambda *a, **k: True
    m._assert_context_fits = lambda *a, **k: None
    m._create_kv_cache = lambda: made.append(_Released()) or made[-1]
    m._persist_and_store = lambda *a, **k: None
    prompt = torch.tensor([[1, 2, 3, 4, 5]])
    if where == "forward_aborts_on_a_miss":
        def boom(self, *a, **k):
            raise RuntimeError("cancelled")
        monkeypatch.setattr(GenerationMixin, "generate", boom)
        with pytest.raises(RuntimeError):
            m.generate(input_ids=torch.tensor([[7, 8]]), session_id="other",
                       max_new_tokens=2)
        assert len(made) == 1 and made[0].released == 1, "a MISS's fresh cache leaked"
        assert pooled.released == 0 and "s1" in pc._pool
        return
    monkeypatch.setattr(GenerationMixin, "generate", lambda self, *a, **k: prompt)
    if where == "adopt_raises":
        def bad_adopt(*a, **k):
            raise RuntimeError("to_device OOM")
        m._adopt_prefix_hit = bad_adopt
    else:
        m._adopt_prefix_hit = lambda *a, **k: 0
    m.generate(input_ids=prompt, session_id="s1", max_new_tokens=2)
    assert pooled.released == 1, f"{where}: the checked-out cache was dropped unreleased"
    assert len(made) == 1 and made[0].released == 0


@pytest.fixture
def bare_generate(monkeypatch):
    """test_generate_seeds_vaayu_cache's prefix-off stand-in, with a cache
    that counts releases and an HF generate that may raise."""
    import contextlib
    from transformers.generation.utils import GenerationMixin
    state = {"raise": False}

    def fake_generate(self, *a, **kw):
        if state["raise"]:
            raise RuntimeError("cancelled")
        return "generated"
    monkeypatch.setattr(GenerationMixin, "generate", fake_generate)
    m = VaayuBaseModel.__new__(VaayuBaseModel)
    m._prefix_cache = None
    m.telemetry = types.SimpleNamespace()
    m._keepawake_ctx = lambda: contextlib.nullcontext()
    m._assert_context_fits = lambda n_tokens, **_kw: None
    made = []
    m._create_kv_cache = lambda: made.append(_Released()) or made[-1]
    return m, made, state


@pytest.mark.parametrize("how", ["ok", "abort", "return_dict"])
def test_generate_with_the_pool_off_releases_its_own_cache(bare_generate, how):
    m, made, state = bare_generate
    kw = dict(input_ids=torch.zeros(1, 4, dtype=torch.long), max_new_tokens=2)
    if how == "abort":
        state["raise"] = True
        with pytest.raises(RuntimeError):
            m.generate(**kw)
    elif how == "return_dict":
        m.generate(return_dict_in_generate=True, **kw)
    else:
        m.generate(**kw)
    assert len(made) == 1
    # Handed back to the caller (return_dict_in_generate carries past_key_values): kept.
    assert made[0].released == (0 if how == "return_dict" else 1)


def test_generate_never_releases_a_caller_supplied_cache(bare_generate):
    m, made, _ = bare_generate
    mine = _Released()
    m.generate(input_ids=torch.zeros(1, 4, dtype=torch.long), max_new_tokens=2,
               past_key_values=mine)
    assert made == [] and mine.released == 0


def test_disk_used_never_counts_a_closed_file(env):
    io = env.io()
    sp = env.cache(io)
    held = sp._file          # as the reader/writer threads hold a last job's file
    sp.release_spill()
    assert held is not None and held.allocated_bytes == 0
    assert io.disk_used_bytes() == 0 and env.fds() == []


# --- R34: a compressed borrow, and the restore helpers it rides on -----------------

def test_a_compressed_borrow_leaves_the_owner_intact_and_gets_its_own_file(env):
    io = env.io()
    owner, ref = env.cache(io, with_ref=True)
    store = PrefixCacheStore(budget_bytes=1 << 40, compress_bits=9)
    store.store("own", IDS, owner)
    entry = store._pool["own"]
    st = entry.cache.spill_state
    f_own, disk_own = st.file, st.file.allocated_bytes
    m0 = 300
    got, m = store.lookup("bor", IDS[:m0] + [10_000 + i for i in range(40)], device="cpu")
    env.caches.append(got)
    assert m == m0 and store.borrows == 1
    assert store._pool["own"] is entry and entry.cache.spill_state is st
    assert st.file is f_own and f_own.allocated_bytes == disk_own, "the borrow took the owner's file"
    assert got._file is not None and got._file is not f_own
    # The borrower's spilled KV is the owner's, and what it writes is its own.
    got.to_device("cpu")
    got.crop(m0)
    bref = ref.copy_prefix(m0)
    _forward_spilled_only(got, bref, DRAFT + 1, GEO, tag=21)
    _feed(got, None, CHUNK, GEO, tag=22)
    assert f_own.allocated_bytes == disk_own
    # The owner's next HIT: its own file, every spilled position intact.
    own, m2 = store.lookup("own", IDS + [5], device="cpu")
    env.caches.append(own)
    assert own._file is f_own and "own" not in store._pool
    _forward_spilled_only(own, ref, DRAFT + 1, GEO, tag=23)


def test_from_spill_state_keeps_the_state_when_it_fails(env, monkeypatch):
    io = env.io()
    state = env.cache(io).detach_spill_state()
    f = state.file

    def boom(*a, **k):
        raise RuntimeError("out of memory")
    monkeypatch.setattr(SpillKVCache, "_pad_to", boom)
    with pytest.raises(RuntimeError, match="out of memory"):
        SpillKVCache.from_spill_state(state)
    assert state.file is f, "a failed restore consumed the state's file"
    monkeypatch.undo()
    again = SpillKVCache.from_spill_state(state)
    env.caches.append(again)
    assert state.file is None and again._file is f


@pytest.mark.parametrize("geo", GEOS)
def test_from_spill_state_restores_the_cap_ceiling(env, geo):
    io = env.io(geo)
    again = SpillKVCache.from_spill_state(env.cache(io, geo=geo).detach_spill_state())
    env.caches.append(again)
    assert again._cap_ceiling == io.plan.cap_positions


def test_release_spill_warns_once_when_it_drops_a_write_failure(env, monkeypatch, capsys):
    io = env.io()

    real, last = P_io.SpillFile.write_runs, max(ORDER)

    def failing(self, layer_idx, *a, **k):
        if layer_idx == last:
            raise OSError(5, "Input/output error")
        return real(self, layer_idx, *a, **k)
    monkeypatch.setattr(P_io.SpillFile, "write_runs", failing)
    # A fresh forced cache's first forward reads nothing and writes its spilled
    # layers' blocks. The LAST layer's write fails on the writer thread after the
    # forward has submitted everything, so nothing raises it: the request ends
    # with the failure stored, unread.
    sp = env.cache(io, n=CHUNK)
    assert sp.spilled_layers == SPILLED
    capsys.readouterr()
    sp.release_spill()
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1 and "Input/output error" in out, out
    sp.release_spill()
    assert "WARNING" not in capsys.readouterr().out
    assert io.disk_used_bytes() == 0


def test_a_failed_checkout_rebuild_hands_the_file_back_to_the_entry(env, monkeypatch):
    io = env.io()
    sp, ref = env.cache(io, with_ref=True)
    store = PrefixCacheStore(budget_bytes=1 << 40, compress_bits=9)
    store.store("s", IDS, sp)
    st = store._pool["s"].cache.spill_state
    f = st.file

    def oom(*a, **k):
        raise RuntimeError("CUDA out of memory (injected)")
    monkeypatch.setattr(kv_compress, "_reconstruct_split", oom)
    with pytest.raises(RuntimeError, match="injected"):
        store.lookup("s", IDS + [1], device="cpu")
    entry = store._pool["s"]
    assert entry.cache.spill_state.file is f and f.allocated_bytes > 0
    monkeypatch.undo()
    got, _ = store.lookup("s", IDS + [1], device="cpu")
    env.caches.append(got)
    assert got._file is f
    _forward_spilled_only(got, ref, 1, GEO, tag=31)


@pytest.mark.parametrize("compressed", [False, True])
def test_a_failed_borrow_copy_leaves_no_file_behind(env, monkeypatch, compressed):
    io = env.io()
    store = PrefixCacheStore(budget_bytes=1 << 40, compress_bits=9 if compressed else None)
    store.store("own", IDS, env.cache(io))
    disk = io.disk_used_bytes()

    def broken(self, *a, **k):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(P_io.SpillFile, "copy_positions_to", broken)
    with pytest.raises(OSError):
        store.lookup("bor", IDS[:300] + [10_000], device="cpu")
    assert "own" in store._pool
    assert io.disk_used_bytes() == disk and len(env.fds()) == 1


# --- admission: the spill disk budget, and R33 --------------------------------------

def _spill_stand_in(io, pool=None):
    return types.SimpleNamespace(
        _kv_spill_plan=io.plan, _kv_spill_pinned=PINNED, _kv_spill_io=io,
        max_seq_len=io.plan.max_seq_len, _prefix_cache=pool,
        _vram_plan=None, _vram_shape=None)


@pytest.mark.parametrize("geo", GEOS)
def test_admission_refuses_when_spill_disk_budget_is_short(env, geo):   # Review Focus 3
    io = env.io(geo, budget=4096)
    m = _spill_stand_in(io)
    need = io.plan.disk_bytes_per_position(len(PINNED)) * min(4096, io.plan.max_seq_len)
    with pytest.raises(VramPlanError, match="spill disk budget") as ei:
        VaayuBaseModel._assert_context_fits_once(m, 4096)
    msg = str(ei.value)
    assert "KV_SPILL" in msg and f"{need:,} bytes" in msg and "4,096 bytes" in msg, msg
    io.disk_budget_bytes = need                     # exactly enough: admitted
    assert VaayuBaseModel._assert_context_fits_once(m, 4096) is None


def test_admission_evicts_pooled_spilled_entries_before_refusing(env, capsys):
    io = env.io()
    pool = PrefixCacheStore(budget_bytes=1 << 40)
    a = env.cache(io, tag=1)
    pool.store("a", IDS, a)
    pool.store("full", IDS, env.cache(io, force=(), tag=2))
    b = env.cache(io, tag=3)
    pool.store("b", IDS, b)
    per = a.spill_disk_bytes()
    need = io.plan.disk_bytes_per_position(len(PINNED)) * 100
    io.disk_budget_bytes = io.disk_used_bytes() + need - 1      # one byte short
    m = _spill_stand_in(io, pool)
    assert VaayuBaseModel._assert_context_fits_once(m, 100) is None
    assert list(pool._pool) == ["full", "b"], "evicted other than the LRU spilled entry"
    assert a.spill_disk_bytes() == 0 and io.disk_used_bytes() == per
    assert "spill disk budget" in capsys.readouterr().out
    io.disk_budget_bytes = need - 1                 # short even with every spilled entry gone
    with pytest.raises(VramPlanError, match="spill disk budget"):
        VaayuBaseModel._assert_context_fits_once(m, 100)
    assert list(pool._pool) == ["full"] and b.spill_disk_bytes() == 0


# --- final review m1: disk admission keeps the entry the request will be served ---

OTHER_IDS = [10_000 + i for i in range(N + 1)]


def _window_need(io):
    """What disk admission charges a request of the whole window."""
    return io.plan.disk_bytes_per_position(len(PINNED)) * io.plan.max_seq_len


@pytest.mark.parametrize("geo", GEOS)
def test_disk_admission_never_evicts_the_entry_the_request_checks_out(env, geo):
    """The session's own entry was the LRU spilled entry, so a short disk evicted
    it first and its next turn became a full prefill. Its file holds ONE layer
    here, so the checkout does not cover the request alone and another entry
    must go. Evicting the own entry could never help a checkout (it frees what
    the request would write into again), so a request still short is refused
    with it kept."""
    io = env.io(geo)
    pool = PrefixCacheStore(budget_bytes=1 << 40)
    own = env.cache(io, force=(max(ORDER),), tag=1, geo=geo)
    pool.store("own", IDS, own)                        # stored first: the LRU entry
    other = env.cache(io, tag=2, geo=geo)
    pool.store("other", OTHER_IDS, other)
    mine, need, n = own.spill_disk_bytes(), _window_need(io), io.plan.max_seq_len
    assert 0 < mine < need <= mine + other.spill_disk_bytes()      # premise
    io.disk_budget_bytes = io.disk_used_bytes() + need - mine - 1  # one byte short
    m = _spill_stand_in(io, pool)
    query = ("own", IDS + [7])                         # this session's next turn
    assert VaayuBaseModel._assert_context_fits_once(m, n, prefix_query=query) is None
    assert list(pool._pool) == ["own"] and own.spill_disk_bytes() == mine
    assert other.spill_disk_bytes() == 0
    assert pool.peek_spill_reuse(*query) == ("own", mine)
    io.disk_budget_bytes = need - 1                    # short with nothing else to evict
    with pytest.raises(VramPlanError, match="spill disk budget"):
        VaayuBaseModel._assert_context_fits_once(m, n, prefix_query=query)
    assert list(pool._pool) == ["own"] and own.spill_disk_bytes() == mine


@pytest.mark.parametrize("geo", GEOS)
def test_disk_admission_does_not_charge_a_checkout_for_regions_its_file_holds(env, geo,
                                                                               capsys):
    """A checkout writes into the regions its file already allocated, so those are
    not charged a second time (never below 0): with every non-pinned layer's
    region in the file, a full-window turn needs no new disk. A request that does
    not reuse the file is still charged in full."""
    io = env.io(geo)
    pool = PrefixCacheStore(budget_bytes=1 << 40)
    own = env.cache(io, tag=1, geo=geo)                # every non-pinned layer spilled
    pool.store("own", IDS, own)
    mine, need, n = own.spill_disk_bytes(), _window_need(io), io.plan.max_seq_len
    assert mine >= need                                 # premise: the subtraction clamps
    io.disk_budget_bytes = io.disk_used_bytes()         # nothing free
    m = _spill_stand_in(io, pool)
    assert VaayuBaseModel._assert_context_fits_once(
        m, n, prefix_query=("own", IDS + [7])) is None
    assert "own" in pool._pool and own.spill_disk_bytes() == mine
    assert "evicted" not in capsys.readouterr().out
    # Another session's MISS writes a file of its own: charged in full, so own goes.
    assert pool.peek_spill_reuse("new", OTHER_IDS) == (None, 0)
    assert VaayuBaseModel._assert_context_fits_once(
        m, n, prefix_query=("new", OTHER_IDS)) is None
    assert "own" not in pool._pool and own.spill_disk_bytes() == 0


@pytest.mark.parametrize("geo", GEOS)
def test_disk_admission_evicts_a_borrow_source_last(env, geo):
    """A borrow copies the matched prefix onto a NEW file, so its source's file is
    not subtracted. The source is still what the request reads, so it goes last,
    and it does go when nothing else frees enough: a request that fits once it is
    gone is served as a MISS, never refused to keep the source."""
    io = env.io(geo)
    pool = PrefixCacheStore(budget_bytes=1 << 40)
    src = env.cache(io, tag=1, geo=geo)
    pool.store("src", IDS, src)                         # the LRU entry
    other = env.cache(io, tag=2, geo=geo)
    pool.store("other", OTHER_IDS, other)
    need, n = _window_need(io), io.plan.max_seq_len
    query = ("bor", IDS[:300] + [20_000 + i for i in range(40)])
    m = _spill_stand_in(io, pool)
    io.disk_budget_bytes = io.disk_used_bytes() + need - 1      # one entry's file is enough
    assert VaayuBaseModel._assert_context_fits_once(m, n, prefix_query=query) is None
    assert list(pool._pool) == ["src"] and other.spill_disk_bytes() == 0
    assert pool.peek_spill_reuse(*query) == ("src", 0)          # a borrow reuses no file
    io.disk_budget_bytes = need                     # short unless the source goes too
    assert VaayuBaseModel._assert_context_fits_once(m, n, prefix_query=query) is None
    assert list(pool._pool) == [] and src.spill_disk_bytes() == 0


def test_both_entry_points_tell_admission_what_the_pool_will_be_asked(monkeypatch):
    """speculative_generate (every dense server load) and generate both admit
    BEFORE their lookup; they pass the (session, ids) the lookup will use."""
    from transformers.generation.utils import GenerationMixin
    seen = []

    def fits(n_tokens, **kw):
        seen.append(kw.get("prefix_query"))
    model, _ = _spec_model(PrefixCacheStore(budget_bytes=1 << 40))
    model._assert_context_fits = fits
    VaayuBaseModel.speculative_generate(model, torch.tensor([[1, 2, 3, 4, 5]]),
                                        max_new_tokens=2, session_id="s1")
    m = VaayuBaseModel.__new__(VaayuBaseModel)
    m.running_device = "cpu"
    m._prefix_cache = PrefixCacheStore(budget_bytes=1 << 40)
    m._kv_writer = None
    m._admit_prefix_restore = lambda *a, **k: True
    m._assert_context_fits = fits
    m._create_kv_cache = lambda: _Released()
    m._persist_and_store = lambda *a, **k: None
    prompt = torch.tensor([[7, 8, 9]])
    monkeypatch.setattr(GenerationMixin, "generate", lambda self, *a, **k: prompt)
    m.generate(input_ids=prompt, session_id="s2", max_new_tokens=2)
    m._prefix_cache = None                              # no pool: nothing to protect
    m.generate(input_ids=prompt, max_new_tokens=2)
    assert seen == [("s1", [1, 2, 3, 4, 5]), ("s2", [7, 8, 9]), None]


# --- final review m2: a spill-DISK refusal is worded as disk, never as VRAM -------

@pytest.fixture
def measured_reclaim(monkeypatch):
    """The wrapper's VRAM reclaim, measured and nothing retained (no GPU touched):
    the state in which a VRAM refusal says 'does not fit the card'."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: 5 * 1024 ** 3)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)


def test_a_spill_disk_refusal_reads_as_disk_not_vram(env, measured_reclaim, capsys):
    io = env.io(budget=4096)
    m = _spill_stand_in(io)
    with pytest.raises(VramPlanError) as ei:
        VaayuBaseModel._assert_context_fits(m, 4096)
    msg, out = str(ei.value), capsys.readouterr().out
    assert "[Vaayu-VRAM]" not in out and "card" not in msg, (out, msg)
    assert "[Vaayu-Spill] admission refused 4096 tokens" in out and "spill disk" in out
    assert "KV_SPILL_DIR" in msg and "KV_SPILL = False" in msg, msg
    assert "re-checked once after gc.collect()" in msg and "freed 0 bytes" in msg, msg
    assert type(ei.value).__name__ == "SpillDiskBudgetError"


def test_the_disk_retry_admits_when_gc_frees_a_dead_caches_spill_file(env, monkeypatch,
                                                                      measured_reclaim,
                                                                      capsys):
    """The retry is kept: under the server's frozen gc, a dead request's cache in a
    reference cycle keeps its spill file until gc.collect() runs."""
    import gc
    io = env.io()
    dead = env.cache(io, tag=1)
    per = dead.spill_disk_bytes()
    need = io.plan.disk_bytes_per_position(len(PINNED)) * 100
    io.disk_budget_bytes = io.disk_used_bytes() + need - 1     # short until it goes
    monkeypatch.setattr(gc, "collect", lambda *a, **k: (dead.release_spill(), 0)[1])
    m = _spill_stand_in(io)
    assert VaayuBaseModel._assert_context_fits(m, 100) is None
    out = capsys.readouterr().out
    assert f"freed {per:,} bytes of spill files" in out and "[Vaayu-VRAM]" not in out, out


@pytest.fixture
def gpu(monkeypatch):
    state = {"free": 0}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a, **k: (state["free"], 16 << 30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda *a, **k: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: 0)
    return state


@pytest.mark.parametrize("geo", GEOS)
def test_admission_does_not_charge_the_landing_buffers_twice(env, gpu, geo):
    """R33: SpillIO allocated the landing buffers at load, so free VRAM already
    excludes them; the capped shape's staging still carries them. Tails stay
    priced (a cache allocates them when a layer spills)."""
    io = env.io(geo)
    plan = io.plan
    capped = plan.capped_shape(len(PINNED))
    assert capped.spill_staging_bytes > io.landing_bytes > 0
    n = 1000
    lean = dataclasses.replace(capped,
                               spill_staging_bytes=capped.spill_staging_bytes - io.landing_bytes)
    need = predict_peak_vram(lean, n)
    assert predict_peak_vram(capped, n) > need, "premise: the landing buffers are in the shape"
    m = _spill_stand_in(io)
    m._vram_plan = types.SimpleNamespace(reserve_bytes=1 << 40, s_max=plan.max_seq_len)
    m._vram_shape = capped
    m._moe_geometry, m._expert_vram_cache = None, None
    gpu["free"] = need
    assert VaayuBaseModel._assert_context_fits_once(m, n) == need
    gpu["free"] = need - 1
    with pytest.raises(VramPlanError):
        VaayuBaseModel._assert_context_fits_once(m, n)
    # Spill OFF (no I/O engine): the shape is charged as it stands.
    m._kv_spill_io = m._kv_spill_plan = None
    gpu["free"] = predict_peak_vram(capped, n)
    assert VaayuBaseModel._assert_context_fits_once(m, n) == predict_peak_vram(capped, n)


def test_prefix_restore_prices_tails_but_not_the_landing_buffers(env, gpu, monkeypatch, capsys):
    """_admit_prefix_restore, consistently with R33: the tail prefill is priced
    without the landing buffers, and a compressed rebuild's own peak includes
    the spilled layers' tails (from_spill_state allocates them before the
    resident layers are rebuilt) but not the landing buffers."""
    import vaayu.vram_plan as VP
    io = env.io()
    plan = io.plan
    landing = 1 << 30
    seen = []
    monkeypatch.setattr(VP, "predict_peak_vram",
                        lambda shape, S, **kw: (seen.append(shape), 0)[1])
    m = types.SimpleNamespace(
        _vram_shape=None, _kv_spill_io=types.SimpleNamespace(landing_bytes=landing),
        _expert_vram_cache=None, _elastic_tier=None,
        _vram_plan=types.SimpleNamespace(max_seq_len=plan.max_seq_len), draft_tokens=DRAFT)
    capped = plan.capped_shape(len(PINNED))

    def rebuild_mib(staging):
        m._vram_shape = dataclasses.replace(capped, spill_staging_bytes=staging)
        capsys.readouterr()
        assert VaayuBaseModel._admit_prefix_restore(m, 900, 800, 800, N_LAYERS,
                                                    compressed=True) is False
        out = capsys.readouterr().out
        assert seen[-1].spill_staging_bytes == max(0, staging - landing), seen[-1]
        return int(re.search(r"rebuild (\d+)\) MiB", out).group(1))

    assert rebuild_mib(landing) == rebuild_mib(0), "the landing buffers were charged"
    assert rebuild_mib(landing + (2 << 30)) - rebuild_mib(landing) == 2048, (
        "the tails are not in the rebuild's peak")


# --- R37: one entry bound for the pool floor WARNING and the re-budget cut ---------

def _roomy_plan(geo, room_layers=2, max_seq_len=2048):
    """`_plan` with a reserve floor that leaves the KV cap room for
    `room_layers` more full-window layers than the pinned ones plus the growth
    transient: at the full window some non-pinned layers stay RESIDENT while
    the rest spill -- the case a pinned-only entry figure under-states."""
    p = _plan(geo, max_seq_len)
    n_pin, s = len(PINNED), p.shape
    transient = predict_peak_vram(dataclasses.replace(s, kv_per_token=0, kv_constant_bytes=0),
                                  max_seq_len) / s.alloc_factor
    target = p.kv_vram_cap(n_pin) + room_layers * p.cap_positions * p.kv_layer_bytes_per_token
    floor = math.ceil((target + transient + p.staging_bytes(n_pin)) * s.alloc_factor)
    out = dataclasses.replace(p, floor_bytes=floor)
    assert out.kv_vram_cap(n_pin) >= target, "premise: the floor widened the cap"
    return out


@pytest.mark.parametrize("geo", GEOS)
def test_the_entry_bound_covers_a_full_window_entry_with_resident_non_pinned_layers(env, geo):
    plan = _roomy_plan(geo)
    io = env.io(geo, plan=plan)
    n_pin, n = len(PINNED), plan.max_seq_len
    sp = SpillKVCache(io=io, pinned_layers=PINNED, spill_order=ORDER,
                      kv_vram_cap_bytes=plan.kv_vram_cap(n_pin), grow_step=CHUNK,
                      tail_keep=TAIL_KEEP)
    sp._cap_ceiling = plan.cap_positions
    env.caches.append(sp)
    _feed(sp, None, n, geo, tag=41)                    # natural spills only
    resident_np = set(ORDER) - set(sp.spilled_layers)
    assert sp.spilled_layers and resident_np, (
        "premise: the cap binds AND leaves non-pinned layers resident", sp.spilled_layers)
    sp.to_cpu()                                        # what the pool charges
    ram, kvL = sp.resident_bytes(), plan.kv_layer_bytes_per_token
    pinned_only = (n_pin * n + (plan.n_kv_layers - n_pin) * plan.tail_positions) * kvL
    print(f"[r37] {geo}: resident non-pinned {sorted(resident_np)}, entry RAM {ram}, "
          f"bound {plan.pooled_entry_bound(n_pin, n)}, pinned-only figure {pinned_only}")
    assert ram > pinned_only, "premise: the pinned-only figure under-states this entry"
    assert plan.pooled_entry_bound(n_pin, n) >= ram
    assert plan.pooled_entry_bound(n_pin, n) <= plan.n_kv_layers * n * kvL


@pytest.mark.parametrize("geo", GEOS)
def test_the_entry_bound_is_unspilled_kv_below_the_cap_and_capped_above_it(geo):
    plan = _plan(geo, 2048)
    n_pin, kvL, n_kv = len(PINNED), plan.kv_layer_bytes_per_token, plan.n_kv_layers
    capped = plan.kv_vram_cap(n_pin) + (n_kv - n_pin) * plan.tail_positions * kvL
    assert plan.pooled_entry_bound(n_pin, 100) == 100 * n_kv * kvL
    assert plan.pooled_entry_bound(n_pin, plan.max_seq_len) == capped
    assert plan.pooled_entry_bound(n_kv, 100) == 100 * n_kv * kvL    # all pinned: no spill


@pytest.mark.parametrize("geo", GEOS)
def test_the_pool_floor_entry_on_a_spill_load_is_the_entry_bound(geo):
    plan = _plan(geo, 2048)
    m = types.SimpleNamespace(_kv_spill_plan=plan, _kv_spill_pinned=PINNED,
                              max_seq_len=plan.max_seq_len,
                              pooled_kv_bytes_per_token=lambda: 2 ** 40)
    kvL, n_pin = plan.kv_layer_bytes_per_token, len(PINNED)
    want = plan.kv_vram_cap(n_pin) + (plan.n_kv_layers - n_pin) * plan.tail_positions * kvL
    assert VB.prefix_pool_entry_bytes(m) == want == plan.pooled_entry_bound(n_pin, plan.max_seq_len)
    assert want < plan.n_kv_layers * plan.max_seq_len * kvL


def _rebudget_stand_in(pool, plan):
    """test_rebudget_prefix_pool's stand-in: a pool and an analytic KV rate (all
    layers, as pooled_kv_bytes_per_token() reports it), plus the spill plan."""
    m = VB.VaayuBaseModel.__new__(VB.VaayuBaseModel)
    m._prefix_cache = pool
    m.pooled_kv_bytes_per_token = lambda: plan.n_kv_layers * plan.kv_layer_bytes_per_token
    m._kv_spill_plan, m._kv_spill_pinned = plan, PINNED
    return m


def _two_spilled_sessions(env, geo):
    io = env.io(geo)
    pool = PrefixCacheStore(budget_bytes=1 << 40)
    pool.store("own", IDS, env.cache(io, tag=1, geo=geo))
    pool.store("second", IDS, env.cache(io, tag=2, geo=geo))
    assert pool._pool["own"].spilled and pool._pool["second"].spilled
    assert pool.measured_bytes_per_token() is None, "premise: the cut's rate is the analytic one"
    return io, pool


@pytest.mark.parametrize("geo", GEOS)
def test_a_spill_aware_cut_keeps_a_second_sessions_spilled_entry(env, tmp_path, monkeypatch,
                                                                  capsys, geo):
    from tests.test_rebudget_prefix_pool import RESERVE, _tree, _use
    io, pool = _two_spilled_sessions(env, geo)
    m = _rebudget_stand_in(pool, io.plan)
    T = io.plan.max_seq_len
    today = int(T * m._pool_bytes_per_token())
    bound = io.plan.pooled_entry_bound(len(PINNED), T)
    second = pool._pool["second"].nbytes
    assert today > bound, "premise: today's cut over-states the entry"
    pool_cur = pool.resident_bytes()
    # Room for exactly the bound: steady = bound + pool_cur.
    _use(monkeypatch, _tree(tmp_path / "cg", "cap", basis=RESERVE + bound))
    assert pool_cur - (today - bound) < pool_cur, "premise: today's cut would evict"
    new = m._rebudget_prefix_pool(incoming_tokens=T, protect=("own",))
    assert new == bound + pool_cur
    assert set(pool._pool) == {"own", "second"}, (
        "the cut evicted the second session's spilled entry: it was priced at the "
        "all-layer rate, not the spill entry bound")
    assert pool.resident_bytes() == pool_cur and pool.cap_evictions == 0
    assert pool._pool["second"].nbytes == second
    assert f"cut {bound / 1e9:.2f} GB for {T} incoming tokens" in capsys.readouterr().out


@pytest.mark.parametrize("geo", GEOS)
def test_with_spill_off_the_cut_and_its_line_are_todays(env, tmp_path, monkeypatch, capsys,
                                                        geo):
    """No `_kv_spill_plan` (spill OFF, MoE): incoming tokens x the pool's rate,
    exactly as before R37 -- the same scenario evicts the second session."""
    from tests.test_rebudget_prefix_pool import RESERVE, _tree, _use
    io, pool = _two_spilled_sessions(env, geo)
    m = _rebudget_stand_in(pool, io.plan)
    m._kv_spill_plan = None
    T = io.plan.max_seq_len
    today = int(T * m._pool_bytes_per_token())
    bound = io.plan.pooled_entry_bound(len(PINNED), T)
    second, pool_cur = pool._pool["second"].nbytes, pool.resident_bytes()
    _use(monkeypatch, _tree(tmp_path / "cg", "cap", basis=RESERVE + bound))
    new = m._rebudget_prefix_pool(incoming_tokens=T, protect=("own",))
    assert new == bound + pool_cur
    assert list(pool._pool) == ["own"] and pool.cap_evictions == 1
    line = [ln for ln in capsys.readouterr().out.splitlines() if "pool re-budget" in ln]
    assert line == [
        f"[Vaayu-Prefix] pool re-budget: {(1 << 40) / 1e9:.2f} -> {new / 1e9:.2f} GB "
        f"(basis {(RESERVE + bound) / 1e9:.2f} GB, cgroup cap binding: yes, cut "
        f"{today / 1e9:.2f} GB for {T} incoming tokens), evicted {second / 1e9:.2f} GB, "
        f"pool now {(pool_cur - second) / 1e9:.2f} GB"], line


# Task 11a fix G1: the host ring is page-locked only while held, so while it is NOT
# held the live basis counts its bytes as free. A hold during the request then adds
# what the RAM layer cache cannot give back by evicting: its unused budget, at most
# the ring. The request's cut reserves exactly that, only where the cut applies.

def _ring_rebudget(tmp_path, monkeypatch, geo, *, held=False, slack=None, cap=True,
                   spill=True, cache=None):
    """`_rebudget_prefix_pool` on an EMPTY pool (the cut's rate is the analytic one)
    with a stub SpillIO (`host_bytes`, `host_held`) and a stub RAM layer cache
    holding `slack` bytes of unused budget (`slack(ring)`) over 3 rings of layers,
    or `cache(ring)` when given. Returns (the evict_to it asked for, the standing
    budget, the cut without the ring, the ring)."""
    from tests.test_rebudget_prefix_pool import CAP, RESERVE, _spy, _tree, _use
    plan = _plan(geo, 2048)
    pool = PrefixCacheStore(budget_bytes=1 << 40)
    m = _rebudget_stand_in(pool, plan)
    ring = plan.host_ring_bytes()
    usage = 3 * ring                                  # what the cache holds: any size
    m.ram_cache = (cache(ring) if cache is not None else
                   types.SimpleNamespace(budget_bytes=usage + slack(ring), current_usage=usage))
    m._kv_spill_io = types.SimpleNamespace(host_bytes=ring, host_held=held)
    if not spill:
        m._kv_spill_plan, m._kv_spill_io = None, None
    T = plan.max_seq_len
    today = int(T * m._pool_bytes_per_token())
    base = today if not spill else min(today, plan.pooled_entry_bound(len(PINNED), T))
    basis = RESERVE + 64 * (base + ring)              # steady > 0, room for every cut
    assert basis < CAP
    _use(monkeypatch, _tree(tmp_path / "cg", "t", basis=None if not cap else basis,
                            cap=None if not cap else CAP),
         host=basis if not cap else basis + 1)
    calls = _spy(pool)
    steady = m._rebudget_prefix_pool(incoming_tokens=T)
    assert calls and steady is not None and steady > base + ring
    return calls[-1][1]["evict_to"], steady, base, ring


@pytest.mark.parametrize("geo", GEOS)
@pytest.mark.parametrize("slack, want", [
    (lambda r: r // 3, lambda r: r // 3),             # slack below the ring: the slack
    (lambda r: 2 * r, lambda r: r),                   # slack above it: the ring
], ids=["slack-below-ring", "slack-above-ring"])
def test_an_unheld_ring_reserves_what_the_cache_cannot_give_back(tmp_path, monkeypatch,
                                                                 geo, slack, want):
    evict_to, steady, base, ring = _ring_rebudget(tmp_path, monkeypatch, geo, slack=slack)
    assert evict_to == steady - base - want(ring), (
        "the cut does not reserve min(ring, cache slack) for a hold this request may make")


@pytest.mark.parametrize("geo", GEOS)
def test_an_unheld_ring_beside_a_full_cache_reserves_nothing(tmp_path, monkeypatch, geo):
    """The cache evicts the ring's whole size (Llama-3.3-70B at load): +0."""
    evict_to, steady, base, _ = _ring_rebudget(tmp_path, monkeypatch, geo,
                                               slack=lambda r: 0)
    assert evict_to == steady - base


@pytest.mark.parametrize("geo", GEOS)
def test_a_held_ring_reserves_nothing_the_live_basis_counts_it(tmp_path, monkeypatch, geo):
    evict_to, steady, base, _ = _ring_rebudget(tmp_path, monkeypatch, geo, held=True,
                                               slack=lambda r: 2 * r)
    assert evict_to == steady - base


@pytest.mark.parametrize("geo", GEOS)
def test_an_uncapped_box_applies_no_cut_ring_or_not(tmp_path, monkeypatch, geo):
    evict_to, steady, _, _ = _ring_rebudget(tmp_path, monkeypatch, geo, cap=False,
                                            slack=lambda r: 2 * r)
    assert evict_to == steady


@pytest.mark.parametrize("geo", GEOS)
def test_with_spill_off_a_ram_cache_with_slack_changes_nothing(tmp_path, monkeypatch, geo):
    """Spill OFF (MoE, dense OFF): no SpillIO, so the cut is today's, whatever the
    RAM layer cache's slack."""
    evict_to, steady, base, _ = _ring_rebudget(tmp_path, monkeypatch, geo, spill=False,
                                               slack=lambda r: 2 * r)
    assert evict_to == steady - base


@pytest.mark.parametrize("geo", GEOS)
@pytest.mark.parametrize("budget, usage, want", [
    (lambda r: 0, lambda r: 0, lambda r: r),                       # RAM_CACHE_BUDGET_GB = 0
    (lambda r: r // 2, lambda r: r // 2, lambda r: r - r // 2),    # below the ring, full
    (lambda r: r // 2, lambda r: r // 8, lambda r: r - r // 8),    # below the ring, slack
], ids=["budget-0", "budget-below-ring-full", "budget-below-ring-slack"])
def test_a_cache_budget_below_the_ring_reserves_the_ring_less_what_it_holds(
        tmp_path, monkeypatch, geo, budget, usage, want):
    """shrink(ring) takes the budget below zero and can evict only what is stored,
    so a hold adds ring - usage -- more than the slack (0 at budget 0, which
    RAM_CACHE_BUDGET_GB = 0 reaches from the server)."""
    evict_to, steady, base, ring = _ring_rebudget(
        tmp_path, monkeypatch, geo,
        cache=lambda r: types.SimpleNamespace(budget_bytes=budget(r), current_usage=usage(r)))
    assert evict_to == steady - base - want(ring)


def _real_ram_cache(budget, sizes):
    """A real LayerRAMCache holding layers of `sizes` bytes (meta tensors: real
    nbytes, no RAM), ranked by their place in the forward."""
    from vaayu.persist.ram_cache import LayerRAMCache
    rc = LayerRAMCache(budget)
    for i, n in enumerate(sizes):
        assert rc.put_sync(f"model.layers.{i}",
                           {"w": torch.empty(n, dtype=torch.uint8, device="meta")})
    return rc


@pytest.mark.parametrize("geo", GEOS)
@pytest.mark.parametrize("budget_u, layers_u, exact", [
    (32, [1] * 30, True),          # slack below the ring
    (40, [1] * 24, True),          # slack above it
    (24, [1] * 24, True),          # full, budget >= ring
    (0, [], True),                 # budget 0
    (5, [1] * 5, True),            # budget below the ring, full
    (5, [1] * 2, True),            # budget below the ring, slack
    (32, [5] * 6, False),          # whole layers: shrink evicts past the minimum
], ids=["slack", "slack-over-ring", "full", "budget-0", "below-ring-full",
        "below-ring-slack", "whole-layers"])
def test_the_reserve_is_what_shrink_and_the_hold_add(tmp_path, monkeypatch, geo, budget_u,
                                                      layers_u, exact):
    """The re-budget's ring term against what the hold really adds to RSS: the ring,
    less what a REAL LayerRAMCache.shrink(ring) evicts, on the same numbers (unit:
    an eighth of the ring). Exact when the layers fall on the shrink target; an
    upper bound when shrink must evict a whole layer past it."""
    built = []

    def cache(ring):
        u = ring // 8
        assert u * 8 == ring, "premise: the unit divides the ring"
        built.append(_real_ram_cache(budget_u * u, [k * u for k in layers_u]))
        return built[-1]
    evict_to, steady, base, ring = _ring_rebudget(tmp_path, monkeypatch, geo, cache=cache)
    term = steady - base - evict_to
    (rc,) = built
    _, freed = rc.shrink(ring, lambda name: int(name.rsplit(".", 1)[1]))
    added = max(0, ring - freed)
    if exact:
        assert term == added, (term, added)
    else:
        assert term >= added and term > 0, (term, added)


@pytest.mark.parametrize("is_moe", [False, True])
def test_the_pool_floor_entry_without_spill_is_todays(is_moe):
    m = types.SimpleNamespace(_kv_spill_plan=None, is_moe=is_moe, max_seq_len=65536,
                              pooled_kv_bytes_per_token=lambda: 32768)
    assert VB.prefix_pool_entry_bytes(m) == 32768 * 65536
    budget = 2 * 10 ** 9
    assert (prefix_floor_warning(budget, VB.prefix_pool_entry_bytes(m), False)
            == prefix_floor_warning(budget, 32768 * 65536, False))
