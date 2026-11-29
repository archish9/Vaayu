"""The KV capacity growers clamp their DOUBLING to an optional position ceiling.

A parked cache is compacted to exactly its used positions, so the first decode
token after a prefix-cache HIT finds cap == used and the doubling asks for
~1.7x max_seq_len. `_cap_ceiling` (None = unclamped) stops that.

These run on the real cache classes with quantize=False, so they need no fp8
dtype and must NOT carry a module-level skip: a skipped clamp test is the
inertness that let an earlier attempt at this bug pass the suite on device.
"""
import pytest
import torch

from vaayu.vaayu_base import FP8DynamicCache, TurboQuantKVCache
from vaayu.windowed_kv import WindowedKVCache, ring_tokens

# Two contrasting (B, H, D) fixtures: MiniMax-like and Qwen3-Next-like.
SHAPES = [(1, 8, 128), (1, 2, 64)]
C = 40          # positions in the first update
K = 60          # ceiling with C < K < 2C


@pytest.fixture(params=SHAPES, ids=["minimax-like", "qwen3next-like"])
def shape(request):
    return request.param


def _kv(shape, n, batch=None):
    B, H, D = shape
    B = batch or B
    return torch.randn(B, H, n, D), torch.randn(B, H, n, D)


def _cap(cache):
    return cache.key_cache[0].shape[-2]


def _filled(shape, ceiling, n=C, batch=None, cls=FP8DynamicCache):
    # TurboQuantKVCache fixes quantize=False itself and takes no such argument.
    cache = cls(quantize=False) if cls is FP8DynamicCache else cls()
    cache._cap_ceiling = ceiling
    k, v = _kv(shape, n, batch)
    cache.update(k, v, layer_idx=0)
    return cache


def _step(cache, shape, n=1, batch=None):
    k, v = _kv(shape, n, batch)
    cache.update(k, v, layer_idx=0)


def test_a_cache_at_capacity_grows_to_the_ceiling_not_to_double(shape):
    cache = _filled(shape, K)
    assert _cap(cache) == C
    _step(cache, shape)
    assert _cap(cache) == K          # not 2 * C


def test_below_the_ceiling_doubling_is_unchanged(shape):
    cache = _filled(shape, 2 * C)
    _step(cache, shape)
    assert _cap(cache) == 2 * C


def test_no_ceiling_is_todays_behaviour(shape):
    cache = _filled(shape, None)
    assert cache._cap_ceiling is None
    _step(cache, shape)
    assert _cap(cache) == 2 * C


def test_above_the_ceiling_growth_stays_geometric(shape):
    # cap == K already; one more position must double, not grow by one, or every
    # further position re-copies the whole buffer (O(n^2)).
    cache = _filled(shape, K, n=K)
    assert _cap(cache) == K
    _step(cache, shape)
    assert _cap(cache) == 2 * K


def test_multi_position_update_at_the_ceiling_gets_what_it_needs(shape):
    k_new = 7                        # a speculative verify pass
    cache = _filled(shape, K, n=K)
    _step(cache, shape, n=k_new)
    assert _cap(cache) >= K + k_new


def test_ceiling_is_positions_not_scaled_by_batch(shape):
    cache = _filled(shape, K, batch=3)
    _step(cache, shape, batch=3)
    assert _cap(cache) == K


def test_windowed_ring_larger_than_the_ceiling_is_still_allocated():
    window, chunk = 8, 16
    assert ring_tokens(window, chunk) > 10
    cache = WindowedKVCache(quantize=False, windows={0: window}, chunk=chunk)
    cache._cap_ceiling = 10          # below the ring: the ring is a requirement
    _step(cache, SHAPES[0], n=4)
    assert _cap(cache) >= ring_tokens(window, chunk)


@pytest.mark.parametrize("grower", ["_ensure_capacity", "_ensure_capacity_packed"])
def test_both_growers_respect_the_ceiling(grower, shape):
    if grower == "_ensure_capacity":
        cache = _filled(shape, K)
        _step(cache, shape)
        assert _cap(cache) == K
    else:
        cache = _filled(shape, K, cls=TurboQuantKVCache)
        assert _cap(cache) == C
        _step(cache, shape)
        assert _cap(cache) == K


def test_needed_exactly_at_the_ceiling_binds_the_clamp(shape):
    # cap C, one update asking for exactly K positions: grows to K, not 2C.
    cache = _filled(shape, K)
    _step(cache, shape, n=K - C)
    assert _cap(cache) == K


def test_needed_a_verify_pass_past_the_budget_stays_under_the_ceiling(shape):
    # The speculative final round asks for max_seq_len + draft_tokens; with the
    # ceiling derived as max_seq_len + draft_tokens + 1 that is still clamped.
    from types import SimpleNamespace
    from vaayu.vaayu_base import planned_cap_ceiling
    draft, msl = 5, K
    ceiling = planned_cap_ceiling(SimpleNamespace(
        _vram_plan=SimpleNamespace(max_seq_len=msl), draft_tokens=draft))
    assert ceiling == msl + draft + 1
    cache = _filled(shape, ceiling)
    _step(cache, shape, n=msl + draft - C)   # needed == msl + draft
    assert _cap(cache) == ceiling            # clamped, not 2 * ceiling
