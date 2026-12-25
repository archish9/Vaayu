"""LayerRAMCache.shrink / grow (KV spill Task 11a, USER decision 2026-12-24).

The dense KV spill host ring is page-locked only while a forward spills, and its
RAM comes out of the RAM layer cache's budget at that moment: `shrink(nbytes,
rank)` lowers the budget and evicts the layer used LAST in the forward first (the
highest rank) until the cache is back within it; `grow(nbytes)` gives the budget
back and the cache refills on later misses (`put`). Before this, the ring was cut
from the budget at load, so Llama-3.3-70B cached 33 layers instead of 34 and
decoded ~1k context +1.36 % slower although nothing spilled.

Tensors live on the `meta` device: `nbytes` is real and no RAM is used, so the
geometries keep their real layer sizes. Geometries are synthetic (CLAUDE.md §5):
a Llama-3.3-70B-like row (34 cached layers of ~0.48 GB against a 0.47 GB ring: one
layer goes) and a Llama-3.2-1B-like row at a 32k window (~0.126 GB layers against a
~0.27 GB ring: three go). The 1B's DEFAULT window has a ring (1.08 GB) larger than
all its cached layers together; that case has its own test.
"""
import random
import threading

import pytest
import torch

from vaayu.persist import ram_cache as R
from vaayu.persist.ram_cache import LayerRAMCache

PREFIX = "model.layers"
GEOS = {
    # layer bytes, transformer layers, first cached index, cached layers, host ring bytes
    "llama-70b-like": dict(layer=482_000_000, n=80, first=20, cached=34, ring=470_000_000),
    "llama-1b-like": dict(layer=126_000_000, n=16, first=8, cached=8, ring=273_000_000),
}


def _names(n):
    """Forward order, as VaayuBaseModel.layer_names lists it."""
    return ["model.embed_tokens"] + [f"{PREFIX}.{i}" for i in range(n)] + ["model.norm",
                                                                         "lm_head"]


def _rank_of(n):
    index = {name: i for i, name in enumerate(_names(n))}
    return lambda name: index.get(name, -1)


def _tensors(nbytes):
    """One layer's tensors, split unevenly in three, summing to nbytes."""
    a, b = nbytes // 2, nbytes // 3
    return {f"w{i}": torch.empty(k, dtype=torch.uint8, device="meta")
            for i, k in enumerate((a, b, nbytes - a - b))}


def _cached_names(g):
    return [f"{PREFIX}.{i}" for i in range(g["first"], g["first"] + g["cached"])]


def _full_cache(g, *, headroom=0, seed=0):
    """A cache holding every cached layer, stored in a SHUFFLED order (so "highest
    rank first" cannot pass as "last stored first" or LRU), its budget the bytes
    held plus `headroom`."""
    names = _cached_names(g)
    c = LayerRAMCache(len(names) * g["layer"] + headroom)
    for name in random.Random(seed).sample(names, len(names)):
        assert c.put_sync(name, _tensors(g["layer"]))
    assert c.current_usage == len(names) * g["layer"]
    return c


def _settle(c):
    """Every clone submitted so far has landed (the pool has ONE worker)."""
    c._clone_pool.submit(lambda: None).result()


@pytest.mark.parametrize("geo", GEOS)
@pytest.mark.parametrize("headroom", [0, "half a layer"])
def test_shrink_evicts_the_highest_rank_first_until_within_budget(geo, headroom):
    g = GEOS[geo]
    room = 0 if headroom == 0 else g["layer"] // 2
    c = _full_cache(g, headroom=room)
    budget0, usage0 = c.budget_bytes, c.current_usage
    names, freed = c.shrink(g["ring"], _rank_of(g["n"]))
    k = -(-(g["ring"] - room) // g["layer"])            # layers the ring needs past the headroom
    assert k >= 1
    want = list(reversed(_cached_names(g)))[:k]           # the last-used layers, last first
    assert names == want
    assert freed == k * g["layer"] >= g["ring"] - room
    if room == 0:
        assert freed >= g["ring"]                        # a full cache gives back the whole ring
    assert c.budget_bytes == budget0 - g["ring"]
    assert c.current_usage == usage0 - freed <= c.budget_bytes
    assert not set(names) & set(c.cache)
    assert sorted(c.cache, key=_rank_of(g["n"])) == _cached_names(g)[:g["cached"] - k]


def test_a_name_outside_the_forward_ranks_last():
    g = GEOS["llama-1b-like"]
    c = _full_cache(g)
    c.budget_bytes += g["layer"]
    assert c.put_sync("not.a.layer", _tensors(g["layer"]))
    names, _ = c.shrink(c.budget_bytes, _rank_of(g["n"]))     # down to zero: everything goes
    assert names[-1] == "not.a.layer" and len(names) == g["cached"] + 1


def test_a_ring_larger_than_the_whole_cache_empties_it_and_grow_restores():
    """Llama-3.2-1B at its default window: a 1.08 GB ring, 8 cached layers of
    0.126 GB. The cache gives back everything it holds; its budget goes below
    zero (nothing can be stored) until grow gives the ring's bytes back."""
    g = dict(GEOS["llama-1b-like"], ring=1_080_000_000)
    c = _full_cache(g)
    budget0, usage0 = c.budget_bytes, c.current_usage
    assert g["ring"] > usage0
    names, freed = c.shrink(g["ring"], _rank_of(g["n"]))
    assert names == list(reversed(_cached_names(g))) and freed == usage0
    assert c.current_usage == 0 and c.cache == {}
    assert c.budget_bytes == budget0 - g["ring"] < 0
    c.put(names[-1], _tensors(g["layer"]))
    _settle(c)
    assert c.get(names[-1]) is None and c.current_usage == 0
    c.grow(g["ring"])
    assert c.budget_bytes == budget0


@pytest.mark.parametrize("geo", GEOS)
def test_shrink_drains_a_pending_clone_before_it_evicts(geo, monkeypatch):
    """A clone still running counts in current_usage and is not in the cache yet,
    so it cannot be evicted: shrink lets it land first. The pending layer is the
    last one in the forward, so it is the one that must go; without the drain the
    next one down would go instead."""
    g = GEOS[geo]
    names = _cached_names(g)
    c = LayerRAMCache(len(names) * g["layer"])
    for name in names[:-1]:
        assert c.put_sync(name, _tensors(g["layer"]))
    gate = threading.Event()
    real = R._clone_tensors

    def held(src):
        assert gate.wait(10.0), "the test never opened the clone"
        return real(src)
    monkeypatch.setattr(R, "_clone_tensors", held)
    c.put(names[-1], _tensors(g["layer"]))
    assert names[-1] in c._pending and c.current_usage == c.budget_bytes
    timer = threading.Timer(0.2, gate.set)
    timer.start()
    try:
        evicted, freed = c.shrink(g["ring"], _rank_of(g["n"]))
    finally:
        gate.set()
        timer.cancel()
    k = -(-g["ring"] // g["layer"])
    assert evicted == list(reversed(names))[:k] and freed == k * g["layer"]
    assert evicted[0] == names[-1]                       # the clone that was pending
    assert not c._pending and c.current_usage <= c.budget_bytes


class _PreemptingPool:
    """Stands in for the clone pool. A put()'s clone submit made OUTSIDE the
    cache's lock waits until a shrink has run: the worst interleaving the
    scheduler can pick, the loader thread pre-empted between releasing the lock
    and submitting. A submit made INSIDE the lock is passed straight through:
    shrink cannot lower the budget until the lock is free, and by then the clone
    is queued ahead of its drain."""

    def __init__(self, cache):
        self._real, self._cache = cache._clone_pool, cache
        self.submitting, self.shrunk = threading.Event(), threading.Event()

    def submit(self, fn, *a, **kw):
        if getattr(fn, "__name__", "") == "_clone_and_store":
            locked = self._cache.lock.locked()
            self.submitting.set()
            if not locked:
                assert self.shrunk.wait(10.0), "the test never ran the shrink"
        return self._real.submit(fn, *a, **kw)


@pytest.mark.parametrize("geo", GEOS)
def test_a_put_racing_shrink_lands_nothing_beside_the_ring(geo):
    """Final review m3: put() reserved the budget under the lock but submitted its
    clone after releasing it, so shrink's drain could miss that clone. With a
    budget below ring + one layer the stored layers cannot make up for the
    reserved bytes, and the late clone landed beside the page-locked ring."""
    g = GEOS[geo]
    c = LayerRAMCache(g["layer"] + g["ring"] - 1)        # below ring + one layer
    pool = c._clone_pool = _PreemptingPool(c)
    name = _cached_names(g)[0]
    t = threading.Thread(target=c.put, args=(name, _tensors(g["layer"])))
    t.start()
    try:
        assert pool.submitting.wait(10.0), "put() never submitted its clone"
        c.shrink(g["ring"], _rank_of(g["n"]))
    finally:
        pool.shrunk.set()
        t.join(10.0)
    _settle(c)
    assert c.budget_bytes == g["layer"] - 1
    assert c.get(name) is None and c.current_usage == 0 and not c._pending, \
        "a clone landed beside the ring after shrink returned"


@pytest.mark.parametrize("geo", GEOS)
def test_grow_lets_put_store_again(geo):
    g = GEOS[geo]
    c = _full_cache(g)
    budget0, usage0 = c.budget_bytes, c.current_usage
    evicted, freed = c.shrink(g["ring"], _rank_of(g["n"]))
    for name in evicted:                                 # a miss while held: refused
        c.put(name, _tensors(g["layer"]))
    _settle(c)
    assert all(c.get(name) is None for name in evicted)
    assert c.current_usage == usage0 - freed
    c.grow(g["ring"])
    assert c.budget_bytes == budget0
    for name in evicted:                                 # the next misses refill it
        c.put(name, _tensors(g["layer"]))
    _settle(c)
    assert all(c.get(name) is not None for name in evicted)
    assert c.current_usage == usage0


def _rss_anon():
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) * 1024
    raise KeyError("RssAnon")


def test_evicted_layers_leave_rss_before_shrink_returns():
    """The ring is pinned right after shrink returns, so what shrink evicts must be
    out of RSS by then. glibc keeps freed blocks below its dynamic mmap threshold
    (at most 32 MiB) in its heap: measured 2026-12-24 on Llama-3.2-1B, evicting its
    8 cached layers (973,144,064 B) lowered RssAnon by 771,846,144 B, and
    malloc_trim(0) returned the other 201 MB (the 8 MiB / 2 MiB attention weights).
    Here: real 8 MiB tensors, cloned into the cache as put_sync does, below a live
    guard block so freeing them cannot shrink the heap from the top."""
    big = torch.empty(16 * 2 ** 20, dtype=torch.uint8)
    big.fill_(1)
    del big          # freeing an mmapped block <= 32 MiB raises glibc's mmap threshold to it
    layer, n = 8 * 2 ** 20, 24
    c = LayerRAMCache(n * layer)
    src = torch.ones(layer, dtype=torch.uint8)
    for i in range(n):
        assert c.put_sync(f"{PREFIX}.{i}", {"w": src})
    guard = torch.ones(2 ** 20, dtype=torch.uint8)       # keeps the cache's blocks off the top
    before = _rss_anon()
    names, freed = c.shrink(c.budget_bytes, _rank_of(n))
    dropped = before - _rss_anon()
    assert len(names) == n and freed == n * layer
    assert dropped >= 0.9 * freed, f"RssAnon dropped {dropped} B of {freed} B evicted"
    del guard


def test_shrink_and_grow_hold_the_lock():
    """put() runs on the loader's prefetch thread: a shrink must not interleave."""
    g = GEOS["llama-1b-like"]
    c = _full_cache(g)
    done = []
    with c.lock:
        t = threading.Thread(target=lambda: done.append(c.shrink(g["ring"],
                                                                 _rank_of(g["n"]))))
        t.start()
        t.join(0.2)
        assert t.is_alive() and not done, "shrink ran without the cache's lock"
    t.join(10.0)
    assert done and done[0][0]
    with c.lock:
        t = threading.Thread(target=lambda: c.grow(g["ring"]))
        t.start()
        t.join(0.2)
        assert t.is_alive(), "grow ran without the cache's lock"
    t.join(10.0)
