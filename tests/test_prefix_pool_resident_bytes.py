"""The pool's resident bytes are readable and reach the per-request row.

A measurement, not a feature: the size of the shrink lever for the elastic
prefix pool was an estimate from derived rates until this field existed.
"""
import types

import pytest

from tests.test_prefix_cache import _FakeCache
from vaayu.prefix_cache import PrefixCacheStore
from vaayu.server import reqlog


class _PoolStub:
    """Just the accessor `snapshot` reads off `model._prefix_cache`."""
    def __init__(self, bytes_):
        self._bytes = bytes_

    def resident_bytes(self):
        return self._bytes


def _model(pool):
    return types.SimpleNamespace(_prefix_cache=pool)


def test_resident_bytes_reports_what_the_pool_holds():
    store = PrefixCacheStore(budget_bytes=10 ** 9)
    assert store.resident_bytes() == 0
    store.store("s", [1, 2, 3], _FakeCache(4096))
    assert store.resident_bytes() == 4096


def test_snapshot_carries_pool_bytes_and_decode_block_surfaces_it():
    snap = reqlog.snapshot(_model(_PoolStub(7 * 10 ** 9)))
    assert snap["prefix_pool_bytes"] == 7 * 10 ** 9
    row = reqlog.decode_block(snap, snap, tokens=1)
    assert row["prefix_pool_bytes"] == 7 * 10 ** 9


def test_snapshot_pool_bytes_is_none_without_a_pool():
    assert reqlog.snapshot(_model(None)).get("prefix_pool_bytes") is None
    assert reqlog.snapshot(types.SimpleNamespace()).get("prefix_pool_bytes") is None


def test_snapshot_pool_bytes_failure_yields_none_not_an_exception():
    class _Broken:
        def resident_bytes(self):
            raise RuntimeError("boom")
    assert reqlog.snapshot(_model(_Broken())).get("prefix_pool_bytes") is None


def test_pool_bytes_is_not_diffable():
    """It falls as well as rises, so `diff` must keep refusing it."""
    snap = reqlog.snapshot(_model(_PoolStub(1)))
    with pytest.raises(AssertionError):
        reqlog.diff(snap, snap, "prefix_pool_bytes")
