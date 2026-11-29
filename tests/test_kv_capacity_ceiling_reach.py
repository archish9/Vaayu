"""The KV capacity ceiling REACHES the caches a request actually runs on.

`_cap_ceiling` (tests/test_kv_capacity_ceiling.py) clamps the geometric growers,
but it is None unless something sets it. A parked cache is compacted to exactly
its used positions (`to_cpu`), so the first decode token after a prefix-cache HIT
finds cap == used and doubles every layer past the plan's KV. These tests drive
the three assignment sites -- `_create_kv_cache`, `copy_prefix`,
`_adopt_prefix_hit` -- on the real cache classes (quantize=False, so no fp8 dtype
is needed). There is deliberately NO module-level skip: a skipped reach test is
the inertness that let an earlier attempt at this bug pass the suite and do
nothing on device.

K is a POSITION count (the plan's max_seq_len), never bytes, never batch-scaled.
"""
from types import SimpleNamespace

import pytest
import torch

from vaayu.prefix_cache import PrefixCacheStore
from vaayu.vaayu_base import FP8DynamicCache, VaayuBaseModel

K = 60          # the plan's max_seq_len, in positions
USED = 40       # positions parked; USED < K < 2 * USED
LAYERS = 2
# Two contrasting (B, H, D): MiniMax-like and Qwen3-Next-like.
SHAPES = [(1, 8, 128), (1, 2, 64)]


@pytest.fixture(params=SHAPES, ids=["minimax-like", "qwen3next-like"])
def shape(request):
    return request.param


def _plan(k=K):
    return SimpleNamespace(max_seq_len=k)


def _create_model(mode="bf16", plan=None):
    ns = dict(kv_cache_mode=mode, loader_strategy=object())
    if plan is not None:
        ns["_vram_plan"] = plan
    return SimpleNamespace(**ns)


def _cap(cache):
    return cache.key_cache[0].shape[-2]


def _fill(cache, shape, n=USED):
    B, H, D = shape
    for layer in range(LAYERS):
        cache.update(torch.randn(B, H, n, D), torch.randn(B, H, n, D),
                     layer_idx=layer)
    return cache


def _step(cache, shape):
    B, H, D = shape
    for layer in range(LAYERS):
        cache.update(torch.randn(B, H, 1, D), torch.randn(B, H, 1, D),
                     layer_idx=layer)


def _parked(shape, ceiling=None):
    """A cache as the prefix pool holds it: compacted to exactly USED, on CPU,
    and carrying no ceiling -- what decompress_cache / build_cache return."""
    cache = _fill(FP8DynamicCache(quantize=False), shape)
    cache.to_cpu()
    cache._cap_ceiling = ceiling
    assert _cap(cache) == USED, "premise: a parked cache has zero slack"
    return cache


def _adopt(kv, plan):
    fake = SimpleNamespace(
        running_device="cpu", _kv_writer=None,
        _prefix_cache=PrefixCacheStore(10 ** 6),
        _admit_prefix_restore=lambda kv, prompt_len: True)
    if plan is not None:
        fake._vram_plan = plan
    n = VaayuBaseModel._adopt_prefix_hit(fake, kv, USED, USED + 1, None,
                                         list(range(USED + 1)))
    assert n == USED
    return kv


def test_create_kv_cache_sets_the_ceiling_from_the_plan():
    cache = VaayuBaseModel._create_kv_cache(_create_model("bf16", _plan()))
    assert cache._cap_ceiling == K


def test_no_plan_means_no_ceiling():
    assert VaayuBaseModel._create_kv_cache(
        _create_model("bf16"))._cap_ceiling is None
    assert VaayuBaseModel._create_kv_cache(
        _create_model("bf16", plan=None))._cap_ceiling is None


def test_copy_prefix_propagates_the_ceiling(shape):
    src = _fill(FP8DynamicCache(quantize=False), shape)
    src._cap_ceiling = K
    assert src.copy_prefix(USED - 5)._cap_ceiling == K


def test_adopted_restore_carries_the_ceiling(shape):
    # THE PREMISE TEST: the cache arrives without a ceiling (as decompress_cache
    # and build_cache return it) and must leave adoption with one.
    kv = _parked(shape, ceiling=None)
    assert kv._cap_ceiling is None
    assert _adopt(kv, _plan())._cap_ceiling == K


def test_adopt_without_a_plan_leaves_no_ceiling(shape):
    assert _adopt(_parked(shape), None)._cap_ceiling is None


def test_a_restored_cache_grows_to_the_ceiling_not_past_it(shape):
    kv = _adopt(_parked(shape), _plan())
    _step(kv, shape)
    assert _cap(kv) == K


def test_one_decode_position_after_a_restore_stays_within_the_planned_kv(shape):
    B, H, D = shape
    # What the plan reserves for K positions: k and v, every layer, bf16-sized
    # elements as allocated here (randn defaults to float32).
    per_position = 2 * LAYERS * B * H * D * torch.randn(1).element_size()
    planned = per_position * K

    clamped = _adopt(_parked(shape), _plan())
    _step(clamped, shape)
    assert clamped.resident_bytes() <= planned

    unclamped = _adopt(_parked(shape), None)
    _step(unclamped, shape)
    assert unclamped.resident_bytes() > planned, (
        "without the ceiling the doubling must overshoot the plan; otherwise "
        "this test cannot tell the clamp from its absence")


def test_planned_cap_ceiling_is_positions_from_the_plan():
    from vaayu.vaayu_base import planned_cap_ceiling
    assert planned_cap_ceiling(SimpleNamespace(_vram_plan=_plan())) == K
    assert planned_cap_ceiling(SimpleNamespace()) is None
    assert planned_cap_ceiling(SimpleNamespace(_vram_plan=None)) is None


def test_batched_generate_sets_the_ceiling_on_a_pool_hit_before_it_is_used():
    # NARROW seam test. batched_generate needs a model forward, so this does NOT
    # run it: it pins, in its source, that a pool hit gets the ceiling before
    # to_device / broadcast_cache_rows touch it. It covers the line existing and
    # being ordered correctly; it does not prove the value reaches a live batch.
    import inspect
    src = inspect.getsource(VaayuBaseModel.batched_generate)
    hit = src.index("pc.lookup(None, common_ids")
    setter = src.index("kv._cap_ceiling = planned_cap_ceiling(self)", hit)
    line_start = src.rindex("\n", 0, setter) + 1
    assert not src[line_start:setter].lstrip().startswith("#"), "setter is commented out"
    assert setter < src.index("kv.to_device(device)", hit)
    assert setter < src.index("broadcast_cache_rows(kv, N)", hit)
