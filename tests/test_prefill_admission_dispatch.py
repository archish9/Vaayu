"""MoE prefill keeps the experts it reads in free RAM-cache room (spec 2026-12-22 §6.3).

Before this, a prefill pass never inserted into the RAM expert cache: every miss went
through a reserved staging slab (or a pageable clone) and was dropped once uploaded, so
the next request's prefill read the same experts off NVMe again (Qwen3.6-35B re-streamed
24.44 GB on every request's first forward, even on a prefix HIT). Now the shared miss
loader `_dispatch_expert_misses` reads a prefill miss straight into a FREE arena slab and
the cache adopts it -- zero copy, only into room that is already free, never evicting.
A full cache (or a full layer in per-layer mode) takes today's staging path byte for
byte, with no pins and no reservations.

Every test runs over the four per-expert forwards that load through the shared helper:
module-list (MiniMax-M2.7's), fused non-EXL3, fused-EXL3 below the stager gate
(Qwen3.6-35B's short prompts) and the routed fused-3D wrapper. CPU arenas (pin=False),
as the other arena tests use.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch as mock_patch

import pytest
import torch
from safetensors.torch import load_file, save_file

import vaayu.moe_patch as mp
import vaayu.persist.safetensor_model_persister as smp
import tests.test_prefill_staging_slabs as staging_t
import tests.test_routed_fused3d_arena as routed_t
from tests.routed_fused3d_fakes import Ref, build as build_routed, patch as patch_routed, routed_ok
from tests.test_moe_patch import (MockFusedModel, MockModel, MockVaayuRef, _make_checkpoint,
                                  _make_fused_exl3_checkpoint)
from vaayu.moe_patch import _make_fused_sparse_forward_exl3, detect_moe_blocks, patch_moe_blocks
from vaayu.persist.expert_cache import ExpertRAMCache, ExpertVRAMCache, SlabArena
from vaayu.persist.expert_offset_index import ExpertOffsetIndex
from vaayu.persist.safetensor_model_persister import compute_slab_bytes

N_EXPERTS = 8                 # the default fixtures build ONE layer of 8 experts, top-2
GENERAL = N_EXPERTS + 2       # general slabs: every routed expert of one visit fits
STAGING = 2
BIG_BUDGET = 64 * 1024 * 1024

# Contrasting geometries (CLAUDE.md §5), on the axes the dispatch rule and the cache see:
# MoE layers, experts per layer, top-k. Byte sizes are scaled down (tiny experts); they
# do not reach the rule. Only the module-list and routed fused-3D builders take these:
# the fused and fused-EXL3 mocks route through MockFusedRouter, whose top-2 and 8 experts
# are fixed (tests/test_moe_patch.py).
GEOMETRIES = {
    "qwen3next_like": dict(n_layers=48, num_experts=512, top_k=10),
    "minimax_like": dict(n_layers=62, num_experts=256, top_k=8),
    "qwen36_like": dict(n_layers=40, num_experts=256, top_k=8),
}
# The module-list mock builds one nn.Module per expert: 1.3-2.5 s per build at these
# layer counts (measured), against 0.10-0.23 s for the routed fake. So that builder runs
# 1/8 of each layer count (6 / 8 / 5 layers) -- fewer layers, never fewer experts or a
# smaller top-k. The routed builder runs the full layer counts.
MODULE_LIST_LAYER_DIVISOR = 8
MAX_TOKENS = 6                # the most tokens any builder's default input carries


def _shape(kind, geometry):
    """The (n_layers, num_experts, top_k) a builder actually runs, or None for the
    default one-layer fixture."""
    if geometry is None:
        return None
    shape = dict(GEOMETRIES[geometry])
    if kind == "module_list":
        shape["n_layers"] = max(1, round(shape["n_layers"] / MODULE_LIST_LAYER_DIVISOR))
    return shape


def _general(shape):
    """General slabs so every routed expert of one pass over every layer has its own,
    plus the two spare the default fixture carries. Derived from the shape, never a
    model literal."""
    if shape is None:
        return GENERAL
    per_layer = min(shape["num_experts"], MAX_TOKENS * shape["top_k"])
    return shape["n_layers"] * per_layer + (GENERAL - N_EXPERTS)


def _cache_for(idx, *, general_slabs, budget_slabs, staging, max_per_layer):
    """general_slabs=None builds the arena-less cache (CPU compute, legacy clones)."""
    if general_slabs is None:
        return ExpertRAMCache(budget_bytes=BIG_BUDGET, max_per_layer=max_per_layer)
    slab = compute_slab_bytes(idx)
    arena = SlabArena(n_slabs=general_slabs + staging, slab_bytes=slab, pin=False)
    assert arena.reserve_staging(staging) == staging
    return ExpertRAMCache(budget_bytes=budget_slabs * slab, max_per_layer=max_per_layer,
                          arena=arena)


def _joined(outs):
    """One layer: its output, unchanged. Several: every layer's output, flattened and
    joined, so one torch.equal covers them all."""
    return outs[0] if len(outs) == 1 else torch.cat([o.reshape(-1) for o in outs])


# ── the four forward builders: (tmp_path, *, general_slabs, budget_slabs, staging,
#    max_per_layer) -> (run(x=None) -> Tensor, cache, vaayu_ref) ───────────────────
# module_list and routed_fused3d also take `shape` (see _shape): several layers, each
# run on the same input by one call of `run`.

def _module_list(tmp_path, *, general_slabs, budget_slabs, staging, max_per_layer,
                 shape=None):
    n_layers, n_experts, top_k = ((1, N_EXPERTS, 2) if shape is None else
                                  (shape["n_layers"], shape["num_experts"], shape["top_k"]))
    torch.manual_seed(0)
    model = MockModel(num_layers=n_layers, num_experts=n_experts)
    _make_checkpoint(tmp_path, model)
    idx = ExpertOffsetIndex(str(tmp_path))
    idx.build()
    cache = _cache_for(idx, general_slabs=general_slabs, budget_slabs=budget_slabs,
                       staging=staging, max_per_layer=max_per_layer)
    ref = MockVaayuRef()
    ref._moe_prefill_pass = True
    patch_moe_blocks(model=model, expert_cache=cache, offset_index=idx,
                     checkpoint_path=str(tmp_path), top_k=top_k, device="cpu",
                     dtype=torch.float32, vaayu_ref=ref, loader_strategy=None)
    x = torch.randn(1, 4, 8, generator=torch.Generator().manual_seed(1))

    def run(inp=None):
        return _joined([layer.block_sparse_moe.forward(x if inp is None else inp)[0]
                        for layer in model.layers])
    return run, cache, ref


def _fused(tmp_path, *, general_slabs, budget_slabs, staging, max_per_layer):
    idx = staging_t._checkpoint(tmp_path)
    torch.manual_seed(0)
    model = MockFusedModel(num_layers=1, hidden=staging_t.HIDDEN)
    ref = MockVaayuRef()
    ref._expert_vram_cache = None
    ref._vram_cacheable_layers = None
    ref._moe_prefill_pass = True
    cache = _cache_for(idx, general_slabs=general_slabs, budget_slabs=budget_slabs,
                       staging=staging, max_per_layer=max_per_layer)
    patch_moe_blocks(model=model, expert_cache=cache, offset_index=idx,
                     checkpoint_path=str(tmp_path), top_k=staging_t.TOP_K, device="cpu",
                     dtype=torch.float32, vaayu_ref=ref, loader_strategy=None)
    x = staging_t._x()

    def run(inp=None):
        return model.layers[0].mlp.forward(x if inp is None else inp)
    return run, cache, ref


def _randomize_exl3(path):
    """`_make_fused_exl3_checkpoint` writes all-zero trellis/scales: fine for "does it
    run", useless for "are the same bytes delivered". Seeded, sorted, so two calls give
    the same checkpoint."""
    g = torch.Generator().manual_seed(11)
    tensors = load_file(str(path))
    out = {}
    for k in sorted(tensors):
        v = tensors[k]
        if v.is_floating_point():
            out[k] = (torch.randn(v.shape, generator=g) * 0.1).to(v.dtype)
        else:
            out[k] = torch.randint(-3, 4, v.shape, generator=g).to(v.dtype)
    save_file(out, str(path))


class _FakeBC:
    """Stands in for BC_LinearEXL3 (no exllamav3 kernels on CPU), patched in as
    tests/test_layer_major_prefill.py does. Unlike that zero-returning mock, the output
    is a deterministic function of the input AND of every tensor the forward handed
    over, so delivering other bytes changes the result."""

    def __init__(self, gpu, in_features, out_features, device):
        self.s = sum(float(t.double().sum()) for t in gpu.values())

    def run_alloc(self, x, out_feats, _flag):
        y = torch.tanh(x.float().sum(-1, keepdim=True) * (1e-2 * self.s))
        return y.expand(-1, out_feats).contiguous().to(torch.float16)


def _fused_exl3_below_gate(tmp_path, *, general_slabs, budget_slabs, staging, max_per_layer):
    _make_fused_exl3_checkpoint(tmp_path, num_layers=1, hidden=8, out_dim=16,
                                num_experts=N_EXPERTS)
    _randomize_exl3(tmp_path / "layers.0.safetensors")
    idx = ExpertOffsetIndex(str(tmp_path))
    idx.build()
    torch.manual_seed(0)
    model = MockFusedModel(num_layers=1, hidden=8)
    block_info = detect_moe_blocks(model)[0]
    cache = _cache_for(idx, general_slabs=general_slabs, budget_slabs=budget_slabs,
                       staging=staging, max_per_layer=max_per_layer)
    ref = MockVaayuRef()
    ref._moe_prefill_pass = True
    ref._prefill_stager_active = False          # below the stager gate: dispatch loads
    block_info.moe_module.forward = _make_fused_sparse_forward_exl3(
        block_info=block_info, expert_cache=cache, offset_index=idx,
        checkpoint_path=Path(str(tmp_path)), top_k=2, device="cpu",
        dtype=torch.float32, vaayu_ref=ref)
    x = torch.randn(1, 4, 8, generator=torch.Generator().manual_seed(1))

    def run(inp=None):
        with mock_patch("vaayu.moe_patch._make_bc_linear_exl3", side_effect=_FakeBC):
            return model.layers[0].mlp.forward(x if inp is None else inp)
    return run, cache, ref


def _routed_fused3d(tmp_path, *, general_slabs, budget_slabs, staging, max_per_layer,
                    shape=None):
    if shape is None:
        model, idx, _ = build_routed(tmp_path, n_layers=1)
    else:
        model, idx, _ = build_routed(tmp_path, n_layers=shape["n_layers"],
                                     top_k=shape["top_k"], num_experts=shape["num_experts"])
    ref = Ref(model, routed_ok(idx))
    ref._moe_prefill_pass = True
    # A persistent multi-worker pool, as the CUDA engine creates and MockVaayuRef
    # carries. Without one, dispatch's fallback pool is get_expert_pool_size() wide,
    # which is 1 when no pinned pool was built (unit tests): reads would serialise.
    ref._moe_executor = ThreadPoolExecutor(max_workers=4)
    cache = _cache_for(idx, general_slabs=general_slabs, budget_slabs=budget_slabs,
                       staging=staging, max_per_layer=max_per_layer)
    blocks, _ = patch_routed(tmp_path, model, idx, ref, cache=cache)
    assert all(b.delivery == "routed" for b in blocks)
    hidden = routed_t._hidden(3, MAX_TOKENS)

    def run(inp=None):
        return _joined([routed_t._run(b, hidden if inp is None else inp) for b in blocks])
    run.whole = lambda: routed_t._whole(ref, blocks[0], hidden)
    return run, cache, ref


BUILD = {
    "module_list": _module_list,
    "fused": _fused,
    "fused_exl3_below_gate": _fused_exl3_below_gate,
    "routed_fused3d": _routed_fused3d,
}
KINDS = list(BUILD)

# The call each forward makes once per expert it uploads (RAM hit or miss), and the
# position of `raw` in it. The routed wrapper binds _settle_miss_upload when it is
# installed, so anything patching these must do it BEFORE building.
_UPLOAD = {
    "module_list": ("_inject_expert_weights", 1),
    "fused": ("_expert_dense_weights", 0),
    "fused_exl3_below_gate": ("_group_exl3_tensors_by_weight", 0),
    "routed_fused3d": ("_settle_miss_upload", 1),
}


def _room(kind, tmp_path, max_per_layer=0):
    return BUILD[kind](tmp_path, general_slabs=GENERAL, budget_slabs=GENERAL,
                       staging=STAGING, max_per_layer=max_per_layer)


def _build_shaped(kind, tmp_path, shape, *, budget_slabs, max_per_layer):
    """A builder at `shape` (None: its default one-layer fixture) with `_general(shape)`
    general slabs. Returns (run, cache, ref, general)."""
    general = _general(shape)
    kw = {} if shape is None else {"shape": shape}
    run, cache, ref = BUILD[kind](tmp_path, general_slabs=general,
                                  budget_slabs=general if budget_slabs is None else budget_slabs,
                                  staging=STAGING, max_per_layer=max_per_layer, **kw)
    if shape is not None:
        assert len(cache.arena._free) == general
    return run, cache, ref, general


# The geometry axis: every builder at its default fixture, plus the two builders that
# take a geometry at each of GEOMETRIES (CLAUDE.md §5: >= 2 contrasting geometries).
SHAPED = ([pytest.param(kind, None, id=kind) for kind in KINDS]
          + [pytest.param(kind, geo, id=f"{kind}-{geo}")
             for kind in ("module_list", "routed_fused3d") for geo in GEOMETRIES])


def _routed_keys(ref, shape):
    """Every (layer, expert) the last pass routed. Premise checks that the geometry
    really reached the forward: every layer ran, and each routed at least top_k
    distinct experts (a top-k router cannot route fewer)."""
    keys = {(l, e) for l, es in ref._expert_history.items() for e in es}
    assert keys, "nothing was routed"
    if shape is not None:
        assert len(ref._expert_history) == shape["n_layers"]
        assert min(len(set(es)) for es in ref._expert_history.values()) >= shape["top_k"]
    return keys


def _spy_uploads(monkeypatch, kind):
    name, pos = _UPLOAD[kind]
    real = getattr(mp, name)
    seen: list = []

    def spy(*a, **k):
        raw = a[pos]
        if raw is not mp.VRAM_RESIDENT_NO_RAW and raw:
            seen.append(next(iter(raw.values())))
        return real(*a, **k)
    monkeypatch.setattr(mp, name, spy)
    return seen


def _sources(cache, seen):
    """Where each uploaded expert's bytes sat: a staging slab, a general (cache) slab,
    or pageable memory (a legacy clone)."""
    arena = cache.arena
    out = []
    for t in seen:
        i = arena.slab_index_of(t)
        out.append("pageable" if i is None else
                   ("staging" if i in arena._staging else "general"))
    return out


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


def _entry(cache, layer_idx, eidx):
    """A cached entry, read without touching LRU order or the hit counters."""
    if cache.max_per_layer > 0:
        return cache._layer_caches[layer_idx][eidx]
    return cache.cache[(layer_idx, eidx)]


def _settle(ref):
    """Wait for every load the forward submitted (a raising forward does not)."""
    for name in ("_moe_executor", "_moe_fallback_executor"):
        ex = getattr(ref, name, None)
        if ex is not None:
            ex.shutdown(wait=True)


# ── tests ─────────────────────────────────────────────────────────────────────

def _cap(shape):
    """A per-layer cap that never binds: every expert of the layer."""
    return N_EXPERTS if shape is None else shape["num_experts"]


@pytest.mark.parametrize("mode", ["global_lru", "per_layer"])
@pytest.mark.parametrize("kind,geometry", SHAPED)
def test_room_adopts_misses_zero_copy_then_hits(tmp_path, monkeypatch, kind, geometry, mode):
    shape = _shape(kind, geometry)
    run, cache, ref, general = _build_shaped(
        kind, tmp_path, shape, budget_slabs=None,
        max_per_layer=_cap(shape) if mode == "per_layer" else 0)
    arena = cache.arena
    out1 = run()

    routed = _routed_keys(ref, shape)
    for (l, e) in routed:
        assert cache.has(l, e), f"expert {(l, e)} was read in prefill but not adopted"
        slab = cache._slab_of.get((l, e))
        assert slab is not None, f"expert {(l, e)} is cached but not slab-backed"
        # Zero copy: the cached views ARE the slab the read landed in.
        assert all(arena.slab_index_of(v) == slab for v in _entry(cache, l, e).values())
    assert len(cache._slab_of) == cache.prefill_admits == len(routed)
    assert cache._pinned == {}, f"leaked pins {cache._pinned}"
    assert cache._reserved_total == 0
    assert arena.staging_free == arena.staging_slabs, "a staging slab leaked"

    reads = _spy_reads(monkeypatch)
    out2 = run()
    assert reads == [], f"the second prefill re-read {len(reads)} experts off disk"
    assert torch.equal(out1, out2)
    routed_t._assert_clean(cache, general)


@pytest.mark.parametrize("case", ["global_lru_budget_0", "per_layer_budget_0",
                                  "per_layer_cap_reached"])
@pytest.mark.parametrize("kind,geometry", SHAPED)
def test_full_cache_takes_todays_staging_path_and_pins_nothing(tmp_path, monkeypatch,
                                                               kind, geometry, case):
    shape = _shape(kind, geometry)
    seen = _spy_uploads(monkeypatch, kind)
    if case == "per_layer_cap_reached":
        budget, max_per_layer = None, 1            # None: room for every general slab
    else:
        budget = 0
        max_per_layer = 0 if case.startswith("global") else _cap(shape)
    run, cache, ref, _general_n = _build_shaped(kind, tmp_path, shape, budget_slabs=budget,
                                                max_per_layer=max_per_layer)
    if case == "per_layer_cap_reached":
        run()       # a first prefill adopts until every layer holds its cap
        assert cache._layer_caches and all(
            len(cache._layer_caches.get(l, ())) == max_per_layer
            for l in ref._expert_history), "premise: every layer must be at its per-layer cap"
    cached_before = dict(cache._slab_of)
    usage_before, admits_before = cache.current_usage, cache.prefill_admits

    pins, reserves = [], []
    real_pin, real_reserve = cache.pin, cache.reserve_room
    monkeypatch.setattr(cache, "pin", lambda *a: (pins.append(a), real_pin(*a))[1])
    monkeypatch.setattr(cache, "reserve_room",
                        lambda *a: (reserves.append(a), real_reserve(*a))[1])
    seen.clear()
    run()

    assert pins == [], f"a full-cache prefill took {len(pins)} pins"
    assert reserves == [], "a full-cache prefill asked for a reservation"
    routed = _routed_keys(ref, shape)
    hits = routed & set(cached_before)
    srcs = _sources(cache, seen)
    assert len(srcs) == len(routed)
    assert srcs.count("staging") == len(routed) - len(hits), f"uploads: {srcs}"
    assert srcs.count("general") == len(hits), f"uploads: {srcs}"
    assert len(routed) > len(hits), "no miss reached the staging path; the test lost its point"
    assert cache._slab_of == cached_before, "the cache changed"
    assert cache.current_usage == usage_before and cache.prefill_admits == admits_before
    assert cache._pinned == {} and cache._reserved_total == 0
    assert cache.arena.staging_free == cache.arena.staging_slabs


@pytest.mark.parametrize("kind,geometry", SHAPED)
def test_no_free_slab_falls_back_to_staging_and_cancels(tmp_path, monkeypatch, kind, geometry):
    shape = _shape(kind, geometry)
    seen = _spy_uploads(monkeypatch, kind)
    run, cache, ref, general = _build_shaped(kind, tmp_path, shape, budget_slabs=None,
                                             max_per_layer=0)
    arena = cache.arena
    held = []
    while (i := arena.acquire()) is not None:
        held.append(i)
    assert len(held) == general
    reserves = []
    real_reserve = cache.reserve_room
    monkeypatch.setattr(cache, "reserve_room",
                        lambda *a: (reserves.append(a), real_reserve(*a))[1])

    run()

    assert reserves, "premise: the budget has room, so admission must be attempted"
    _routed_keys(ref, shape)
    srcs = _sources(cache, seen)
    assert srcs and set(srcs) == {"staging"}, f"uploads: {srcs}"
    assert cache._reserved_total == 0, "a reservation that found no slab was not cancelled"
    assert cache._pinned == {}
    assert cache.prefill_admits == 0 and cache._slab_of == {}
    assert arena.staging_free == arena.staging_slabs
    for i in held:
        arena.release(i)


@pytest.mark.parametrize("fail", ["first_call", "every_call"])
@pytest.mark.parametrize("kind", KINDS)
def test_failed_read_leaks_nothing(tmp_path, monkeypatch, kind, fail):
    run, cache, ref = _room(kind, tmp_path)
    arena = cache.arena
    free_before = len(arena._free)
    real = smp.load_expert_into_slab
    lock, calls = threading.Lock(), [0]

    def failing(*a, **k):
        with lock:
            calls[0] += 1
            n = calls[0]
        if fail == "every_call" or n == 1:
            raise RuntimeError("disk gone")
        return real(*a, **k)
    monkeypatch.setattr(smp, "load_expert_into_slab", failing)

    with pytest.raises(RuntimeError, match="disk gone"):
        run()
    _settle(ref)

    assert cache._reserved_total == 0, "a failed read kept its reservation"
    assert cache._pinned == {}, f"leaked pins {cache._pinned}"
    assert cache._orphan_slabs == {}
    assert arena.staging_free == arena.staging_slabs
    assert len(set(arena._free)) == len(arena._free), "a slab was released twice"
    if fail == "every_call":
        assert len(arena._free) == free_before and cache._slab_of == {}
    else:
        # Reads that succeeded were adopted; the failed one's slab went back.
        assert len(arena._free) + len(cache._slab_of) == free_before


@pytest.mark.parametrize("kind", KINDS)
def test_raise_mid_prefill_leaks_nothing_once_loads_finish(tmp_path, monkeypatch, kind):
    """Review Focus 1: the forward's finally unpins while admission loads are still in
    flight. Once they land, nothing may be left reserved, pinned, orphaned or lost."""
    name, _pos = _UPLOAD[kind]

    def boom(*a, **k):
        raise RuntimeError("compute died")
    monkeypatch.setattr(mp, name, boom)          # before build: see _UPLOAD
    run, cache, ref = _room(kind, tmp_path)
    arena = cache.arena

    # The first read waits until a second one is under way, then completes; every
    # later read is held until the forward has raised. So the raise always happens
    # with at least one admission load reserved and in flight.
    real = smp.load_expert_into_slab
    lock, calls = threading.Lock(), [0]
    second, gate = threading.Event(), threading.Event()
    second_arrived: list = []

    def gated(*a, **k):
        with lock:
            calls[0] += 1
            n = calls[0]
        if n == 1:
            # A backstop, not a sleep: a second read reaches here within ms.
            second_arrived.append(second.wait(timeout=5.0))
        else:
            second.set()
            gate.wait(timeout=5.0)
        return real(*a, **k)
    monkeypatch.setattr(smp, "load_expert_into_slab", gated)

    with pytest.raises(RuntimeError, match="compute died"):
        run()
    in_flight = cache._reserved_total
    gate.set()
    assert second_arrived == [True], "premise: a second read was in flight before the first landed"

    def settled():
        return (cache._reserved_total == 0
                and arena.staging_free == arena.staging_slabs
                and len(arena._free) + len(cache._slab_of) == GENERAL)
    deadline = time.monotonic() + 5.0
    while not settled() and time.monotonic() < deadline:
        time.sleep(0.01)

    assert in_flight > 0, "no admission load was in flight at the raise; test lost its point"
    assert cache._reserved_total == 0, "an in-flight load kept its reservation"
    assert cache._pinned == {}, f"leaked pins {cache._pinned}"
    assert cache._orphan_slabs == {}, f"stranded slabs {cache._orphan_slabs}"
    assert len(arena._free) + len(cache._slab_of) == GENERAL, "a general slab leaked"
    assert set(arena._free).isdisjoint(cache._slab_of.values()), "a cached slab is also free"
    assert arena.staging_free == arena.staging_slabs


@pytest.mark.parametrize("kind", KINDS)
def test_a_declined_adopt_returns_its_slab_at_the_final_unpin(tmp_path, monkeypatch, caplog,
                                                              kind):
    """adopt_reserved returns False only for a duplicate key, which nothing in a prefill
    produces today -- forced here. The read's views are still being uploaded, so the slab
    goes to orphan_slab and comes back at the final unpin of the pin dispatch took. That
    pin is the reason admission pins its misses: without it orphan_slab can only leak."""
    run, cache, ref = _room(kind, tmp_path)
    arena = cache.arena
    declined = []

    def decline(layer_idx, eidx, views, slab_idx):
        declined.append(eidx)
        cache.cancel_reservation(layer_idx)     # retire it, as adopt_reserved would
        return False
    monkeypatch.setattr(cache, "adopt_reserved", decline)

    with caplog.at_level("WARNING"):
        run()

    assert declined, "premise: admission must reach adopt_reserved"
    assert "orphan_slab" not in caplog.text, "a declined slab had no pin to hang on"
    assert cache._orphan_slabs == {}, "a declined slab was never returned"
    assert cache._slab_of == {} and len(arena._free) == GENERAL, "a general slab leaked"
    assert len(set(arena._free)) == len(arena._free), "a slab was released twice"
    assert cache._pinned == {} and cache._reserved_total == 0


@pytest.mark.parametrize("retain", [False, True], ids=["ram_only", "with_gpu_retention"])
@pytest.mark.parametrize("kind", ["fused", "fused_exl3_below_gate"])
def test_chunk_major_second_call_reads_nothing(tmp_path, monkeypatch, kind, retain):
    """Review Focus 2: a layer-major chunked prefill calls each layer once per chunk.
    Experts adopted by chunk call 1 are RAM hits (or retained GPU copies) in call 2:
    no second disk read, the same output. `ram_only` gives the retention dict no VRAM
    budget, so only the RAM cache can serve call 2 (fused-EXL3 below the stager gate
    never retains at all)."""
    run, cache, ref = _room(kind, tmp_path)
    ref._chunk_major_n = 2
    ref._staged_consume_count = {}
    ref._expert_vram_cache = ExpertVRAMCache(budget_bytes=10 ** 9) if retain else None
    ref._vram_cacheable_layers = None

    out1 = run()
    reads = _spy_reads(monkeypatch)
    out2 = run()

    assert reads == [], f"chunk call 2 re-read {len(reads)} experts off disk"
    assert torch.equal(out1, out2)
    assert getattr(ref, "_chunk_major_gpu", None) is None, "retention not freed at the last call"
    assert cache._pinned == {} and cache._reserved_total == 0


@pytest.mark.parametrize("kind", KINDS)
def test_admission_is_bit_identical(tmp_path, kind):
    (tmp_path / "ref").mkdir()
    (tmp_path / "new").mkdir()
    ref_run, _c, _r = BUILD[kind](tmp_path / "ref", general_slabs=None, budget_slabs=0,
                                  staging=0, max_per_layer=0)
    run, cache, _ref = _room(kind, tmp_path / "new")
    clone = ref_run()
    admitting = run()
    assert cache.prefill_admits > 0, "premise: the first pass must admit"
    hit = run()
    assert torch.equal(clone, admitting), f"max|d| = {(clone - admitting).abs().max():.3e}"
    assert torch.equal(admitting, hit), f"max|d| = {(admitting - hit).abs().max():.3e}"


@pytest.mark.parametrize("kind", KINDS)
def test_decode_never_reserves(tmp_path, monkeypatch, kind):
    run, cache, ref = _room(kind, tmp_path)
    ref._moe_prefill_pass = False
    calls = []
    for name in ("has_room", "reserve_room", "adopt_reserved", "try_adopt"):
        real = getattr(cache, name)
        monkeypatch.setattr(cache, name,
                            lambda *a, _r=real, _n=name: (calls.append(_n), _r(*a))[1])
    run()
    run()
    assert calls == [], f"decode touched the prefill admission API: {calls}"
    assert cache.prefill_admits == 0 and cache.prefill_declines == 0
    assert len(cache._slab_of) > 0, "premise: decode caches its misses as before"


def test_whole_layer_fallback_still_caches_nothing(tmp_path):
    """Spec §6.6: the whole-layer path (`load_fused_layer_tensors`, released in the
    call) never touched the RAM cache, in decode or prefill. Pinned here so admission
    cannot leak into it."""
    run, cache, ref = _routed_fused3d(tmp_path, general_slabs=GENERAL, budget_slabs=GENERAL,
                                      staging=STAGING, max_per_layer=0)
    assert cache.has_room(0), "premise: the cache has room"
    run.whole()
    assert len(cache.cache) == 0
    assert cache.prefill_admits == 0
    routed_t._assert_clean(cache, GENERAL)


@pytest.mark.parametrize("kind", KINDS)
def test_admission_counters_move_only_in_prefill(tmp_path, kind):
    """The deltas the `[Vaayu-MoE] prefill RAM admission` line prints (admitted =
    delta of prefill_admits, declined = delta of prefill_declines): positive admits
    on a prefill forward with room, and zero movement on decode."""
    run, cache, ref = _room(kind, tmp_path)
    ref._moe_prefill_pass = True
    admits0, declines0 = cache.prefill_admits, cache.prefill_declines
    run()
    assert cache.prefill_admits - admits0 > 0, "a prefill with room admitted nothing"
    assert cache.prefill_declines - declines0 == 0

    ref._moe_prefill_pass = False
    admits1, declines1 = cache.prefill_admits, cache.prefill_declines
    run()
    assert (cache.prefill_admits, cache.prefill_declines) == (admits1, declines1), \
        "decode moved the prefill counters"
