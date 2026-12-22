"""Non-evicting prefill admission primitive on ExpertRAMCache (spec §6.2).

CPU arenas (pin=False), parametrized over three contrasting geometries
(CLAUDE.md §5). Slab sizes are the plan's geometry slab sizes.
"""
import threading

import pytest

from vaayu.persist.expert_cache import ExpertRAMCache, SlabArena

QWEN3NEXT_LIKE = dict(n_layers=48, n_experts=512, top_k=10, slab_bytes=1_773_568)
MINIMAX_LIKE = dict(n_layers=62, n_experts=256, top_k=8, slab_bytes=8_818_688)
QWEN36_LIKE = dict(n_layers=40, n_experts=256, top_k=8, slab_bytes=2_392_064)
GEOS = [QWEN3NEXT_LIKE, MINIMAX_LIKE, QWEN36_LIKE]
GEO_IDS = ["qwen3next", "minimax", "qwen36"]
N_SLABS = 8


def _arena(geo, n=N_SLABS):
    return SlabArena(n_slabs=n, slab_bytes=geo["slab_bytes"], pin=False)


def _cache(geo, per_layer, budget_slabs, n=N_SLABS):
    arena = _arena(geo, n)
    return ExpertRAMCache(budget_slabs * geo["slab_bytes"], max_per_layer=per_layer,
                          arena=arena)


def _views(tag):
    return {"w": tag}


def _fill_put_slab(cache, keys):
    for (l, e) in keys:
        idx = cache.arena.acquire()
        assert cache.put_slab(l, e, _views((l, e)), idx) is True


def _order(cache):
    if cache.max_per_layer > 0:
        return list(cache._global_lru), list(cache._layer_caches)
    return list(cache.cache), []


@pytest.mark.parametrize("geo", GEOS, ids=GEO_IDS)
@pytest.mark.parametrize("per_layer", [0, 2])
def test_reserve_then_adopt_matches_put_slab(geo, per_layer):
    keys = [(0, 3), (1, 5), (0, 1), (2, 7), (1, 2)]
    a = _cache(geo, per_layer, budget_slabs=N_SLABS)
    b = _cache(geo, per_layer, budget_slabs=N_SLABS)
    _fill_put_slab(a, keys)
    for (l, e) in keys:
        idx = b.arena.acquire()
        assert b.reserve_room(l, e) is True
        assert b.adopt_reserved(l, e, _views((l, e)), idx) is True
    assert b._slab_of == a._slab_of
    assert b.current_usage == a.current_usage
    assert _order(b) == _order(a)
    assert b._reserved_total == 0 and b._reserved_by_layer == {}
    assert b.prefill_admits == len(keys)
    assert b.evictions == 0


@pytest.mark.parametrize("geo", GEOS, ids=GEO_IDS)
@pytest.mark.parametrize("per_layer", [0, 2])
def test_admission_never_evicts(geo, per_layer):
    budget = 4
    c = _cache(geo, per_layer, budget_slabs=budget)
    keys = [(0, 0), (0, 1), (1, 0), (1, 1)]
    _fill_put_slab(c, keys)
    before = (dict(c._slab_of), c.current_usage, c.evictions, _order(c))
    assert c.reserve_room(1, 9) is False
    idx = c.arena.acquire()
    assert c.try_adopt(1, 9, _views("x"), idx) is False
    assert (dict(c._slab_of), c.current_usage, c.evictions, _order(c)) == before
    assert idx not in c._slab_of.values()  # caller still owns it
    c.arena.release(idx)


@pytest.mark.parametrize("geo", GEOS, ids=GEO_IDS)
def test_try_adopt_declines_on_per_layer_cap_alone(geo):
    """The per-layer cap binds while the byte budget still has room: the decline is
    the cap's, not the budget's (test_admission_never_evicts binds both at once)."""
    c = _cache(geo, 2, budget_slabs=N_SLABS)
    _fill_put_slab(c, [(0, 0), (0, 1)])
    slab = geo["slab_bytes"]
    assert c.current_usage + slab <= c.budget_bytes, "premise: the byte budget has room"
    before = (dict(c._slab_of), c.current_usage, c.evictions, _order(c))
    declines = c.prefill_declines
    idx = c.arena.acquire()
    assert c.try_adopt(0, 2, _views("x"), idx) is False   # layer 0 is at its cap
    assert c.prefill_declines == declines + 1
    assert (dict(c._slab_of), c.current_usage, c.evictions, _order(c)) == before
    assert c.try_adopt(1, 0, _views("y"), idx) is True    # another layer still has room
    assert c._slab_of[(1, 0)] == idx


@pytest.mark.parametrize("geo", GEOS, ids=GEO_IDS)
def test_budget_counts_outstanding_reservations(geo):
    c = _cache(geo, 0, budget_slabs=2)
    assert c.reserve_room(0, 0) is True
    assert c.reserve_room(1, 0) is True
    assert c.reserve_room(2, 0) is False
    c.cancel_reservation(1)
    assert c._reserved_by_layer == {0: 1}
    assert c.reserve_room(2, 0) is True


@pytest.mark.parametrize("geo", GEOS, ids=GEO_IDS)
def test_per_layer_cap_counts_outstanding_reservations(geo):
    c = _cache(geo, 2, budget_slabs=N_SLABS)
    assert c.reserve_room(0, 0) is True
    assert c.reserve_room(0, 1) is True
    assert c.reserve_room(0, 2) is False
    assert c.reserve_room(1, 0) is True


@pytest.mark.parametrize("geo", GEOS, ids=GEO_IDS)
@pytest.mark.parametrize("per_layer", [0, 2])
def test_concurrent_reserves_never_overshoot(geo, per_layer):
    k = 5
    # per-layer mode: spread keys over layers so the budget, not the cap, binds
    c = _cache(geo, per_layer, budget_slabs=k)
    wins = []
    wl = threading.Lock()

    def worker(t):
        n = 0
        for i in range(50):
            key = (t * 50 + i) // 2, t * 50 + i  # distinct keys, ≤2 per layer
            if c.reserve_room(*key):
                n += 1
        with wl:
            wins.append(n)

    ts = [threading.Thread(target=worker, args=(t,)) for t in range(16)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sum(wins) == k
    assert c._reserved_total == k


@pytest.mark.parametrize("geo", GEOS, ids=GEO_IDS)
@pytest.mark.parametrize("per_layer", [0, 2])
def test_duplicate_key(geo, per_layer):
    c = _cache(geo, per_layer, budget_slabs=N_SLABS)
    _fill_put_slab(c, [(0, 0)])
    assert c.reserve_room(0, 0) is False
    assert c._reserved_total == 0
    # reserve a fresh key, then a concurrent put_slab inserts it first
    assert c.reserve_room(0, 1) is True
    other = c.arena.acquire()
    assert c.put_slab(0, 1, _views("other"), other) is True
    mine = c.arena.acquire()
    assert c.adopt_reserved(0, 1, _views("mine"), mine) is False
    assert c._reserved_total == 0 and c._reserved_by_layer == {}
    assert mine not in c._slab_of.values()
    assert c._slab_of[(0, 1)] == other
    c.arena.release(mine)


@pytest.mark.parametrize("geo", GEOS, ids=GEO_IDS)
@pytest.mark.parametrize("per_layer", [0, 2])
def test_has_room(geo, per_layer):
    noarena = ExpertRAMCache(10 * geo["slab_bytes"], max_per_layer=per_layer)
    assert noarena.has_room(0) is False
    c = _cache(geo, per_layer, budget_slabs=2)
    assert c.has_room(0) is True
    _fill_put_slab(c, [(0, 0), (1, 0)])
    assert c.has_room(0) is False  # at budget
    c2 = _cache(geo, per_layer, budget_slabs=N_SLABS)
    _fill_put_slab(c2, [(0, 0), (0, 1)])
    assert c2.has_room(0) is (per_layer == 0)  # per-layer cap hit only in per-layer mode
    assert c2.has_room(1) is True


@pytest.mark.parametrize("geo", GEOS, ids=GEO_IDS)
def test_has_room_takes_no_lock(geo):
    class Boom:
        def __enter__(self):
            raise AssertionError("has_room took the lock")

        def __exit__(self, *a):
            return False

        def acquire(self, *a, **k):
            raise AssertionError("has_room took the lock")

    c = _cache(geo, 2, budget_slabs=N_SLABS)
    c.lock = Boom()
    assert c.has_room(0) is True


@pytest.mark.parametrize("geo", GEOS, ids=GEO_IDS)
def test_counters(geo):
    c = _cache(geo, 0, budget_slabs=2)
    assert (c.prefill_admits, c.prefill_declines) == (0, 0)
    assert c.reserve_room(0, 0) is True
    i0 = c.arena.acquire()
    assert c.adopt_reserved(0, 0, _views(0), i0) is True
    assert (c.prefill_admits, c.prefill_declines) == (1, 0)
    i1 = c.arena.acquire()
    assert c.try_adopt(0, 1, _views(1), i1) is True
    assert (c.prefill_admits, c.prefill_declines) == (2, 0)
    assert c.reserve_room(0, 2) is False  # full
    i2 = c.arena.acquire()
    assert c.try_adopt(0, 2, _views(2), i2) is False
    assert (c.prefill_admits, c.prefill_declines) == (2, 2)
    assert c.reserve_room(0, 0) is False  # duplicate
    assert c.prefill_declines == 3
    c.arena.release(i2)
