"""store() makes room BEFORE its host copy. Measured failure (2026-12-04, run
logs/run-2026-12-04T08-38-15Z): a 27,725-token store() allocated its copy on top
of a pool already at budget -- peak budget + one entry -- and the kernel killed
the process. Doubles reuse test_prefix_cache._FakeCache."""
from vaayu.prefix_cache import PrefixCacheStore
from tests.test_prefix_cache import _FakeCache


class _ObservingCache(_FakeCache):
    """to_cpu() records the pool's resident bytes at the moment the copy runs."""
    def __init__(self, nbytes, store):
        super().__init__(nbytes)
        self._store = store
        self.seen = None
    def to_cpu(self):
        # Runs outside the pool lock, so the public accessor is safe here.
        self.seen = self._store.resident_bytes()
        super().to_cpu()


class _NoBoundCache:
    """No resident_bytes() before the copy: the predictor has nothing to ask."""
    def __init__(self, store, nbytes):
        self._store, self._n, self.seen = store, nbytes, None
    def to_cpu(self):
        self.seen = self._store.resident_bytes()
    def __getattr__(self, name):
        if name == "resident_bytes" and self.seen is not None:
            return lambda: self._n
        raise AttributeError(name)


def test_pool_never_exceeds_its_budget_during_a_store():
    s = PrefixCacheStore(budget_bytes=2500)
    s.store("a", [1] * 10, _FakeCache(1000))
    s.store("b", [2] * 10, _FakeCache(1000))
    c = _ObservingCache(1000, s)
    s.store("c", [3] * 10, c)
    assert c.seen + 1000 <= s.budget_bytes          # room existed when the copy ran
    assert s.resident_bytes() <= s.budget_bytes


def test_room_is_made_at_the_pools_measured_rate_not_the_uncompressed_bound():
    s = PrefixCacheStore(budget_bytes=4000)
    for k in "abc":
        s.store(k, [ord(k)] * 10, _FakeCache(1000))  # measured 100 B/token
    # The cache's own bound says 5000; the measured rate says 10 * 100 = 1000,
    # which fits beside 3000 with no eviction. Preferring the bound would evict.
    c = _ObservingCache(5000, s)
    s.store("d", [9] * 10, c)
    assert c.seen == 3000


def test_falls_back_to_resident_bytes_when_the_pool_has_no_measured_rate():
    # An empty pool has no measured rate; the only way entries exist with no
    # measured rate is zero-token entries, so seed those.
    s = PrefixCacheStore(budget_bytes=2500)
    s.store("z1", [], _FakeCache(1000))
    s.store("z2", [], _FakeCache(1000))
    assert s.measured_bytes_per_token() is None
    c = _ObservingCache(1000, s)
    s.store("n", [1] * 10, c)
    assert c.seen + 1000 <= 2500                     # bound (1000) made room


def test_no_predictor_means_no_pre_eviction_but_the_own_entry_is_still_dropped():
    # Zero-token entries leave no measured rate; _NoBoundCache has no bound.
    s = PrefixCacheStore(budget_bytes=1500)
    s.store("z1", [], _FakeCache(700))
    s.store("z2", [], _FakeCache(400))
    s.store("z3", [], _FakeCache(300))
    assert s.measured_bytes_per_token() is None and s.evictions == 0
    c = _NoBoundCache(s, 400)
    s.store("z3", [1, 2, 3], c)                # own entry replaced
    assert c.seen == 1100                      # only z3's old 300 B gone
    assert s.evictions == 0                    # no pre-eviction happened
    assert s.lookup("z1", [])[0] is not None   # seeded entries survive


def test_phase_two_frees_the_last_other_entry_when_the_floor_would_bind():
    # Budget holds ONE entry; the own-entry pop leaves exactly one other entry,
    # which a one-entry floor would protect while the peak is other + new.
    s = PrefixCacheStore(budget_bytes=1000)
    s.store("other", [1] * 10, _FakeCache(400))
    s.store("me", [2] * 10, _FakeCache(300))
    assert s.resident_bytes() == 700           # 35 B/token measured
    c = _ObservingCache(600, s)                # 30 tokens -> 1050 predicted
    s.store("me", [2] * 30, c)
    assert c.seen == 0                         # other was freed before the copy
    assert s.resident_bytes() == 600


def test_the_sessions_own_entry_is_dropped_before_the_copy():
    s = PrefixCacheStore(budget_bytes=10_000)
    s.store("a", [1] * 10, _FakeCache(1000))
    c = _ObservingCache(1000, s)
    s.store("a", [1] * 10, c)                        # replaces its own entry
    assert c.seen == 0                               # old copy gone before new one
    assert s.resident_bytes() == 1000


def test_a_copy_that_raises_leaves_current_bytes_consistent():
    s = PrefixCacheStore(budget_bytes=10_000)
    s.store("a", [1] * 10, _FakeCache(1000))
    s.store("b", [2] * 10, _FakeCache(1000))
    try:
        s.store("a", [1] * 10, _RaisingCache(1000))
    except RuntimeError:
        pass
    # a's old entry is gone (documented), nothing half-converted was inserted.
    assert s.lookup("a", [1] * 10) == (None, 0)
    assert s.resident_bytes() == 1000
    s.drop("a")                                      # abort path's drop stays a no-op
    assert s.resident_bytes() == 1000


def test_budget_zero_still_keeps_one_entry():
    s = PrefixCacheStore(budget_bytes=0)
    s.store("a", [1] * 10, _FakeCache(1000))
    s.store("b", [2] * 10, _FakeCache(1000))
    assert s.resident_bytes() == 1000
    assert s.lookup("b", [2] * 10)[0] is not None


class _RaisingCache(_FakeCache):
    def to_cpu(self):
        raise RuntimeError("copy failed")
