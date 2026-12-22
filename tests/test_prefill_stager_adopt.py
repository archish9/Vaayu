"""The fused-EXL3 prefill stager uses the RAM expert cache (spec 2026-12-22 §6.4).

Before this, the stager (`VaayuBaseModel._prefill_stage_worker`) read EVERY expert of
each upcoming MoE layer off NVMe, cached or not, and the fused-EXL3 forward released
every staged slab once the layer was done -- so the next request's prefill read the same
experts again (Qwen3.6-35B re-streamed 24.44 GB on every request's first forward, even
on a prefix HIT). Now:

  * the stager skips an expert the RAM cache already holds (`ExpertRAMCache.has`), and
    the forward serves it from the cache instead (dispatch: staged first, then get);
  * at the end of a layer's last chunk call, each staged slab is offered to the cache
    (`try_adopt`: free room only, never evicting); an adopted slab is not released, a
    declined one goes back to the arena exactly as before;
  * an aborted stage (cancel, or a forward that raises) adopts nothing and returns
    every slab.

CPU arenas (pin=False), as the other arena tests use.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch as mock_patch

import pytest
import torch

import vaayu.persist.safetensor_model_persister as smp
import vaayu.vaayu_base as vb
from tests.test_moe_patch import MockFusedModel, MockVaayuRef, _make_fused_exl3_checkpoint
from tests.test_prefill_admission_dispatch import _FakeBC, _randomize_exl3
from vaayu.moe_patch import _make_fused_sparse_forward_exl3, detect_moe_blocks
from vaayu.persist.expert_cache import ExpertRAMCache, ExpertVRAMCache, SlabArena
from vaayu.persist.expert_offset_index import ExpertOffsetIndex
from vaayu.persist.safetensor_model_persister import _ALIGN, compute_slab_bytes
from vaayu.vaayu_base import VaayuBaseModel, stage_read_expert

N_EXPERTS = 8          # the fused-EXL3 mocks: ONE layer of 8 experts, top-2 (MockFusedRouter)
SPARE = 2              # arena slabs beyond one whole staged layer
CACHED = (2, 5)        # experts the RAM cache holds before the stager runs
TINY_SLAB = _ALIGN     # the worker tests never read a byte; the smallest legal slab

# Contrasting geometries (CLAUDE.md §5): MoE layers, experts per layer, top-k -- the axes
# the stager walks. Byte sizes do not reach the worker (TINY_SLAB stands in).
GEOMETRIES = {
    "qwen3next_like": dict(n_layers=48, num_experts=512, top_k=10),
    "minimax_like": dict(n_layers=62, num_experts=256, top_k=8),
    "qwen36_like": dict(n_layers=40, num_experts=256, top_k=8),
}
MODES = {"global_lru": 0, "per_layer": N_EXPERTS}


def _fresh_counts():
    """What the stager start site sets before the worker thread starts."""
    return {"skipped_cached": 0, "staged": 0, "pageable": 0, "adopted": 0,
            "resident_min": None, "resident_max": None}


def _cache_keys(cache):
    if cache.max_per_layer > 0:
        return {(l, e) for l, lc in cache._layer_caches.items() for e in lc}
    return set(cache.cache)


def _entry(cache, layer_idx, eidx):
    """A cached entry, read without touching LRU order or the hit counters."""
    if cache.max_per_layer > 0:
        return cache._layer_caches[layer_idx][eidx]
    return cache.cache[(layer_idx, eidx)]


def _seed(cache, keys):
    """Put `keys` in the cache through the decode path's own insert."""
    for l, e in keys:
        sidx = cache.arena.acquire()
        assert cache.put_slab(l, e, {"w": cache.arena.tensor(sidx)}, sidx)


# ── the worker, driven directly with a fake `self` ────────────────────────────

def _worker_self(cache, n_layers, num_experts):
    """Every attribute `_prefill_stage_worker` reads, and nothing else. Its metas
    carry (layer, expert) so the recorder can tell which read it was asked for."""
    blocks = [SimpleNamespace(layer_idx=l, layer_name=f"layers.{l}") for l in range(n_layers)]
    return SimpleNamespace(
        _moe_blocks=blocks,
        _prefill_stop=threading.Event(),
        _prefill_stage_sem=threading.Semaphore(n_layers),   # no consumer: never block
        checkpoint_path="/nonexistent",                     # the recorder opens nothing
        _expert_offset_index=SimpleNamespace(index={
            f"layers.{l}": {e: {"layer": l, "expert": e} for e in range(num_experts)}
            for l in range(n_layers)}),
        _expert_cache=cache,
        _overlap_trace=False,
        _moe_executor=ThreadPoolExecutor(max_workers=4),
        _prefill_staged={},
        _prefill_staged_slabs={},
        _prefill_stage_events={b.layer_idx: threading.Event() for b in blocks},
        _stage_counts=_fresh_counts(),
    )


def _recorder(arena, seen, on_read=None):
    """Stands in for stage_read_expert: records the read, then takes a free slab
    exactly as the real one does (None when the free list is empty)."""
    lock = threading.Lock()

    def read(shard, metas, arena_arg):
        assert arena_arg is arena
        with lock:
            seen.append((metas["layer"], metas["expert"]))
            n = len(seen)
        sidx = arena.acquire()
        if on_read is not None:
            on_read(n)
        return {"w": torch.full((4,), float(metas["expert"]))}, sidx
    return read


def _one_layer_with_cached(max_per_layer):
    arena = SlabArena(n_slabs=N_EXPERTS + SPARE, slab_bytes=TINY_SLAB, pin=False)
    cache = ExpertRAMCache(budget_bytes=(N_EXPERTS + SPARE) * TINY_SLAB,
                           max_per_layer=max_per_layer, arena=arena)
    _seed(cache, [(0, e) for e in CACHED])
    return cache, arena


@pytest.mark.parametrize("max_per_layer", MODES.values(), ids=MODES.keys())
def test_worker_skips_cached_experts(monkeypatch, max_per_layer):
    cache, arena = _one_layer_with_cached(max_per_layer)
    fake = _worker_self(cache, n_layers=1, num_experts=N_EXPERTS)
    seen: list = []
    monkeypatch.setattr(vb, "stage_read_expert", _recorder(arena, seen))
    expect = set(range(N_EXPERTS)) - set(CACHED)

    VaayuBaseModel._prefill_stage_worker(fake)

    assert sorted(e for _, e in seen) == sorted(expect), "cached experts were read again"
    assert fake._prefill_staged[0].keys() == expect
    assert fake._prefill_staged_slabs[0].keys() == expect
    assert all(s is not None for s in fake._prefill_staged_slabs[0].values())
    c = fake._stage_counts
    assert c["skipped_cached"] == len(CACHED)
    assert c["resident_min"] == c["resident_max"] == len(CACHED)
    assert (c["staged"], c["pageable"], c["adopted"]) == (len(expect), 0, 0)
    # has() is non-mutating: the skip moves no LRU entry and no hit/miss counter.
    assert _cache_keys(cache) == {(0, e) for e in CACHED}
    assert (cache.hits, cache.misses) == (0, 0)
    assert fake._prefill_stage_events[0].is_set()


@pytest.mark.parametrize("mode", ["global_lru", "per_layer"])
@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_worker_counts_per_layer_residency_and_pageable(monkeypatch, geometry, mode):
    """Several layers with different residency: skipped_cached sums them, resident_min
    and resident_max are the min and max over layers, and the stager's reads split into
    `staged` (got a free slab) and `pageable` (the free list was empty)."""
    g = GEOMETRIES[geometry]
    n_layers, num_experts, top_k = g["n_layers"], g["num_experts"], g["top_k"]
    # Layer l holds 1 + l % top_k experts: 1 .. top_k, every value reached (n_layers > top_k).
    cached = {(l, e) for l in range(n_layers) for e in range(1 + l % top_k)}
    free_after_seed = top_k                   # a few free slabs; the rest of the reads page
    arena = SlabArena(n_slabs=len(cached) + free_after_seed, slab_bytes=TINY_SLAB, pin=False)
    cache = ExpertRAMCache(budget_bytes=arena.n_slabs * TINY_SLAB,
                           max_per_layer=num_experts if mode == "per_layer" else 0,
                           arena=arena)
    _seed(cache, sorted(cached))
    assert len(arena._free) == free_after_seed
    fake = _worker_self(cache, n_layers=n_layers, num_experts=num_experts)
    seen: list = []
    monkeypatch.setattr(vb, "stage_read_expert", _recorder(arena, seen))

    VaayuBaseModel._prefill_stage_worker(fake)

    every = {(l, e) for l in range(n_layers) for e in range(num_experts)}
    assert sorted(seen) == sorted(every - cached)
    for l in range(n_layers):
        assert fake._prefill_staged[l].keys() == {e for (ll, e) in every - cached if ll == l}
    slabs = [s for d in fake._prefill_staged_slabs.values() for s in d.values()]
    c = fake._stage_counts
    assert c["skipped_cached"] == len(cached)
    assert (c["resident_min"], c["resident_max"]) == (1, top_k)
    assert c["staged"] == sum(s is not None for s in slabs) == free_after_seed
    assert c["pageable"] == sum(s is None for s in slabs) == len(every - cached) - free_after_seed
    assert c["adopted"] == 0


@pytest.mark.parametrize("max_per_layer", MODES.values(), ids=MODES.keys())
def test_aborted_stage_never_adopts(monkeypatch, max_per_layer):
    """Review Focus 4: the stager is cancelled mid-layer (the forward's finally sets
    _prefill_stop on cancel or raise). Nothing is adopted, nothing is published, and
    every slab the reads took goes back to the arena."""
    cache, arena = _one_layer_with_cached(max_per_layer)
    fake = _worker_self(cache, n_layers=1, num_experts=N_EXPERTS)
    free0 = len(arena._free)
    keys0, usage0, slab_of0 = _cache_keys(cache), cache.current_usage, dict(cache._slab_of)
    adopts: list = []
    real_try_adopt = cache.try_adopt
    monkeypatch.setattr(cache, "try_adopt",
                        lambda *a, **k: adopts.append(a) or real_try_adopt(*a, **k))
    seen: list = []
    accepted_at_stop: list = []

    def stop_after_third(n):
        # The third read stops the stage, but only once the worker has accepted two
        # finished reads into its slab map: the abort then holds accepted slabs (the
        # ones an adopting abort would adopt) as well as in-flight ones.
        if n == 3:
            deadline = time.monotonic() + 10
            while fake._stage_counts["staged"] < 2 and time.monotonic() < deadline:
                time.sleep(0.001)
            accepted_at_stop.append(fake._stage_counts["staged"])
            fake._prefill_stop.set()
    monkeypatch.setattr(vb, "stage_read_expert", _recorder(arena, seen, stop_after_third))

    VaayuBaseModel._prefill_stage_worker(fake)

    assert accepted_at_stop[0] >= 2, "premise: reads were accepted before the stop"
    assert fake._stage_counts["staged"] < N_EXPERTS - len(CACHED), \
        "premise: the stop fired mid-layer"
    assert adopts == []
    assert len(arena._free) == free0, "an aborted stage kept a slab"
    assert 0 not in fake._prefill_staged and 0 not in fake._prefill_staged_slabs
    assert (_cache_keys(cache), cache.current_usage, cache._slab_of) == (keys0, usage0, slab_of0)
    assert fake._prefill_stage_events[0].is_set()


# ── the fused-EXL3 forward's staged-slab release ─────────────────────────────

def _fused_exl3(tmp_path, *, budget_slabs, max_per_layer, chunk_major_n=None):
    """One fused-EXL3 layer on CPU over a real (randomized) EXL3-shaped checkpoint, with
    an arena-backed cache. The stager is armed by the caller."""
    _make_fused_exl3_checkpoint(tmp_path, num_layers=1, hidden=8, out_dim=16,
                                num_experts=N_EXPERTS)
    _randomize_exl3(tmp_path / "layers.0.safetensors")
    idx = ExpertOffsetIndex(str(tmp_path))
    idx.build()
    slab = compute_slab_bytes(idx)
    arena = SlabArena(n_slabs=N_EXPERTS + SPARE, slab_bytes=slab, pin=False)
    cache = ExpertRAMCache(budget_bytes=budget_slabs * slab, max_per_layer=max_per_layer,
                           arena=arena)
    torch.manual_seed(0)
    model = MockFusedModel(num_layers=1, hidden=8)
    block = detect_moe_blocks(model)[0]
    ref = MockVaayuRef()
    ref._moe_prefill_pass = True
    ref._chunk_major_n = chunk_major_n
    if chunk_major_n:
        # Budget for chunk-major GPU retention; prefill never fills the tier (S17).
        ref._expert_vram_cache = ExpertVRAMCache(budget_bytes=10 ** 9)
    fwd = _make_fused_sparse_forward_exl3(
        block_info=block, expert_cache=cache, offset_index=idx,
        checkpoint_path=Path(str(tmp_path)), top_k=2, device="cpu",
        dtype=torch.float32, vaayu_ref=ref)
    x = torch.randn(1, 4, 8, generator=torch.Generator().manual_seed(1))

    def run(bc=_FakeBC):
        with mock_patch("vaayu.moe_patch._make_bc_linear_exl3", side_effect=bc):
            return fwd(x)
    return SimpleNamespace(run=run, cache=cache, arena=arena, ref=ref, idx=idx, block=block,
                           shard=str(tmp_path / f"{block.layer_name}.safetensors"),
                           path=tmp_path)


def _arm_by_hand(t):
    """Stage every expert of layer 0 with the real stager read (slab-backed views,
    tensor_align=False), and arm the forward's stager state around it. Returns
    ({e: views}, {e: sidx})."""
    views, slabs = {}, {}
    for e in range(N_EXPERTS):
        views[e], slabs[e] = stage_read_expert(
            t.shard, t.idx.get_expert_offsets(t.block.layer_name, e), t.arena)
        assert slabs[e] is not None
    ref = t.ref
    ref._prefill_stager_active = True
    ref._staged_consume_count = {}
    ref._prefill_staged = {0: dict(views)}
    ref._prefill_staged_slabs = {0: dict(slabs)}
    ev = threading.Event()
    ev.set()
    ref._prefill_stage_events = {0: ev}
    sem = threading.Semaphore(1)
    assert sem.acquire(blocking=False)      # the stager holds the layer's one slot
    ref._prefill_stage_sem = sem
    ref._stage_counts = _fresh_counts()
    return views, slabs


@pytest.mark.parametrize("max_per_layer", MODES.values(), ids=MODES.keys())
@pytest.mark.parametrize("budget_slabs", [N_EXPERTS + SPARE, 0], ids=["room", "no_room"])
def test_release_adopts_with_room_and_releases_without(tmp_path, budget_slabs, max_per_layer):
    t = _fused_exl3(tmp_path, budget_slabs=budget_slabs, max_per_layer=max_per_layer,
                    chunk_major_n=2)
    views, slabs = _arm_by_hand(t)
    room = budget_slabs > 0

    t.run()                                  # chunk call 1: not the last, nothing released
    assert t.cache.current_usage == 0 and 0 in t.ref._prefill_staged_slabs
    assert not set(slabs.values()) & set(t.arena._free)

    t.run()                                  # chunk call 2: the layer's last call
    assert 0 not in t.ref._prefill_staged_slabs
    if room:
        for e, s in slabs.items():
            assert t.cache._slab_of[(0, e)] == s
            assert _entry(t.cache, 0, e) is views[e], "adopted a copy, not the staged views"
        assert not set(slabs.values()) & set(t.arena._free), "an adopted slab was released"
        assert t.ref._stage_counts["adopted"] == t.cache.prefill_admits == N_EXPERTS
        assert t.cache.current_usage == N_EXPERTS * t.arena.slab_bytes
    else:
        assert set(slabs.values()) <= set(t.arena._free), "a declined slab was not released"
        assert _cache_keys(t.cache) == set() and t.cache.current_usage == 0
        assert t.ref._stage_counts["adopted"] == 0
        assert t.cache.prefill_declines == N_EXPERTS
    assert len(t.arena._free) == t.arena.n_slabs - (N_EXPERTS if room else 0)
    assert t.cache._reserved_total == 0


def test_release_skips_a_pageable_staged_read(tmp_path):
    """A pageable staged read has no slab (`_sidx is None`): the release loop must skip
    it, never try_adopt it -- that would charge slab_bytes for an entry whose
    `_slab_of` is None and drift usage when it is later evicted."""
    t = _fused_exl3(tmp_path, budget_slabs=N_EXPERTS + SPARE, max_per_layer=0)
    views, slabs = _arm_by_hand(t)
    pageable = 3
    t.arena.release(slabs[pageable])
    slabs[pageable] = None
    t.ref._prefill_staged_slabs = {0: dict(slabs)}
    assert (0, pageable) not in t.cache._slab_of and pageable in t.ref._prefill_staged[0]

    t.run()                                  # a single call is the layer's last

    assert (0, pageable) not in _cache_keys(t.cache), "a slab-less read was adopted"
    assert None not in t.cache._slab_of.values()
    assert t.cache.current_usage == (N_EXPERTS - 1) * t.arena.slab_bytes
    assert t.ref._stage_counts["adopted"] == N_EXPERTS - 1


def test_forward_raise_on_last_call_never_adopts(tmp_path, monkeypatch):
    """Review Focus 4, the raise side: a forward that raises inside its last call skips
    the release site, adopts nothing, and leaves every slab registered in
    _prefill_staged_slabs, where the forward teardown (vaayu_base) releases it."""
    t = _fused_exl3(tmp_path, budget_slabs=N_EXPERTS + SPARE, max_per_layer=0)
    _, slabs = _arm_by_hand(t)
    adopts: list = []
    real_try_adopt = t.cache.try_adopt
    monkeypatch.setattr(t.cache, "try_adopt",
                        lambda *a, **k: adopts.append(a) or real_try_adopt(*a, **k))

    def boom(*a, **k):
        raise RuntimeError("expert kernel failed")
    with pytest.raises(RuntimeError, match="expert kernel failed"):
        t.run(boom)

    assert adopts == []
    assert _cache_keys(t.cache) == set()
    assert t.ref._prefill_staged_slabs[0] == slabs
    assert not set(slabs.values()) & set(t.arena._free)


# ── end to end: the real worker, then the forward, two requests ──────────────

def _arm_with_worker(t):
    """Arm the forward's stager state as the stager start site does, and run the real
    worker for the one layer synchronously (no consumer is waiting yet)."""
    ref = t.ref
    ref._moe_blocks = [t.block]
    ref.checkpoint_path = str(t.path)
    ref._expert_offset_index = t.idx
    ref._expert_cache = t.cache
    ref._prefill_staged = {}
    ref._prefill_staged_slabs = {}
    ref._prefill_stage_events = {t.block.layer_idx: threading.Event()}
    ref._prefill_stage_sem = threading.Semaphore(1)
    ref._prefill_stop = threading.Event()
    ref._prefill_stager_active = True
    ref._staged_consume_count = {}
    ref._stage_counts = _fresh_counts()
    VaayuBaseModel._prefill_stage_worker(ref)


def _spy_reads(monkeypatch):
    """Every expert read off disk, through either loader."""
    reads: list = []
    for name in ("load_expert_into_slab", "load_expert_sparse"):
        real = getattr(smp, name)

        def spy(*a, _real=real, _name=name, **k):
            reads.append(_name)
            return _real(*a, **k)
        monkeypatch.setattr(smp, name, spy)
    return reads


@pytest.mark.parametrize("max_per_layer", MODES.values(), ids=MODES.keys())
@pytest.mark.parametrize("budget_slabs", [N_EXPERTS, 3], ids=["whole_layer", "partial"])
def test_second_prefill_reads_only_what_the_cache_lacks(tmp_path, monkeypatch,
                                                        budget_slabs, max_per_layer):
    """Request 1 stages the whole layer and the cache adopts what fits. Request 2's
    stager skips those experts, the forward serves them from the cache, and its output
    is bit-identical to request 1's (a weight-dependent fake kernel, so other bytes
    would show)."""
    t = _fused_exl3(tmp_path, budget_slabs=budget_slabs, max_per_layer=max_per_layer)
    kept = min(budget_slabs, N_EXPERTS)

    _arm_with_worker(t)
    assert t.ref._stage_counts["staged"] == N_EXPERTS
    out1 = t.run()
    assert t.ref._stage_counts["adopted"] == kept
    assert len(_cache_keys(t.cache)) == kept
    free1 = len(t.arena._free)
    assert free1 == t.arena.n_slabs - kept

    reads = _spy_reads(monkeypatch)
    _arm_with_worker(t)
    c = t.ref._stage_counts
    assert c["skipped_cached"] == kept
    assert c["staged"] == N_EXPERTS - kept
    out2 = t.run()

    assert torch.equal(out1, out2)
    assert len(reads) == N_EXPERTS - kept, "request 2 read a cached expert again"
    assert c["adopted"] == 0                 # the cache was full after request 1
    assert len(t.arena._free) == free1
    assert t.cache._reserved_total == 0
    assert t.cache.hits >= 1, "premise: request 2 served from the RAM cache"
