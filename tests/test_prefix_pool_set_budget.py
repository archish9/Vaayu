"""PrefixCacheStore.set_budget: the lever that lets the pool shrink under a
cgroup squeeze. It evicts to a target, skips protected keys, never drops the
last entry, and charges its own counter and latch -- never the capacity ones,
whose silence in a production log is the evidence that the workload did not
outgrow the pool."""
from vaayu.prefix_cache import PrefixCacheStore
from tests.test_prefix_cache import _FakeCache


def _filled(n=4, size=1000, budget=10_000_000):
    s = PrefixCacheStore(budget_bytes=budget)
    for i in range(n):
        s.store(f"s{i}", [i, 1, 2], _FakeCache(size))
    return s


def _keys(s):
    return list(s._pool)


def test_set_budget_evicts_down_and_returns_the_bytes():
    s = _filled()
    before = s.resident_bytes()
    evicted = s.set_budget(2500)
    assert evicted == 2000
    assert s.budget_bytes == 2500
    assert s.resident_bytes() == before - evicted == 2000   # resident bytes FALL
    assert _keys(s) == ["s2", "s3"]                         # LRU went first


def test_set_budget_evicts_to_the_tighter_target_not_the_budget():
    s = _filled()
    evicted = s.set_budget(3500, evict_to=1500)
    assert s.budget_bytes == 3500
    assert evicted == 3000 and s.resident_bytes() == 1000


def test_set_budget_never_drops_the_last_entry_at_budget_zero():
    s = _filled()
    s.set_budget(0)
    assert len(s._pool) == 1 and _keys(s) == ["s3"]
    assert s.set_budget(0) == 0 and len(s._pool) == 1


def test_set_budget_skips_protected_keys():
    s = _filled()
    s.set_budget(2500, protect=("s0",))
    assert _keys(s) == ["s0", "s3"]          # LRU order, s0 skipped over


def test_set_budget_terminates_when_every_entry_is_protected():
    s = _filled()
    assert s.set_budget(0, protect=("s0", "s1", "s2", "s3")) == 0
    assert len(s._pool) == 4


def test_set_budget_clamps_a_negative_or_oversized_evict_target():
    s = _filled()
    s.set_budget(10_000, evict_to=-5)
    assert len(s._pool) == 1
    s = _filled()
    assert s.set_budget(2500, evict_to=10**12) == 2000   # clamped to the budget
    assert s.budget_bytes == 2500


def test_cap_evictions_counter_and_latch_are_separate_from_the_capacity_ones(capsys):
    s = _filled(n=6)
    capsys.readouterr()
    s.set_budget(4500)                       # evicts s0, s1 and warns
    out = capsys.readouterr().out
    assert s.cap_evictions == 2 and s._cap_warned
    assert s.evictions == 0 and not s._capacity_warned
    assert "over capacity" not in out
    # And it must say WHY the pool shrank -- the memory cap bound, the workload
    # did not outgrow the pool -- or a reader cannot tell the two apart.
    assert "cgroup" in out
    s.set_budget(2500)                       # evicts s2, s3: only the latch stops a warning
    assert s.cap_evictions == 4
    assert capsys.readouterr().out == ""


def test_store_still_uses_the_capacity_counter_and_latch(capsys):
    s = PrefixCacheStore(budget_bytes=1500)
    s.store("a", [1], _FakeCache(1000))
    s.store("b", [2], _FakeCache(1000))
    assert s.evictions == 1 and s._capacity_warned
    assert s.cap_evictions == 0 and not s._cap_warned
    assert "over capacity" in capsys.readouterr().out


def test_stats_renders_cap_evictions_only_when_nonzero():
    s = _filled()
    assert "cap_evict" not in s.stats()
    s.set_budget(1500)
    assert " cap_evict=3" in s.stats()
