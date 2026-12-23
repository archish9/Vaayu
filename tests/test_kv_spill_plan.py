"""KV spill, Task 2: pin count, VRAM reserve and default-window math (pure)."""
import dataclasses

import pytest

from tests.test_vram_plan import shape_for
from vaayu.kv_spill import plan as P
from vaayu.vram_plan import predict_peak_vram

GIB = 1024 ** 3
FLOOR = int(3.5 * GIB)
GEOS = {"llama-70b": (80, 8, 128), "llama-1b": (16, 8, 64)}   # layers, kv heads, head dim


def _kw(geo, shape=None):
    """Every plan_kv_spill argument except max_seq_len and pool_bytes."""
    n, h, d = GEOS[geo]
    shape = shape or shape_for(geo, kv_capacity_buckets=False)
    return dict(shape=shape, n_kv_layers=n, kv_layer_bytes_per_token=shape.kv_per_token // n,
                floor_bytes=FLOOR, chunk=512, row_bytes=(d * 2, d * 2), tail_keep=6,
                draft_tokens=5)


def _plan(geo, S, pool=GIB * 14, shape=None):
    return P.plan_kv_spill(max_seq_len=S, pool_bytes=pool, **_kw(geo, shape))


def _plan_at(kw, s):
    return P.plan_kv_spill(max_seq_len=s, pool_bytes=0, **kw)


def test_flush_granularity():
    assert P.flush_granularity((256, 256)) == 16
    assert P.flush_granularity((128, 128)) == 32
    assert P.flush_granularity((4096,)) == 1
    assert P.flush_granularity((256, 128)) == 32     # must align every row size
    assert P.tail_capacity(16, 6) == 38


@pytest.mark.parametrize("geo", GEOS)
def test_plan_fields_and_aligned_region(geo):
    p = _plan(geo, 32768)
    G = p.granularity
    assert p.cap_positions == 32768 + 5 + 1
    assert p.region_positions % G == 0 and 0 <= p.region_positions - p.cap_positions < G
    kvL, n = p.kv_layer_bytes_per_token, p.n_kv_layers
    assert p.tail_positions == 6 + 2 * G
    assert p.staging_bytes(3) == (P.N_LANDING * p.region_positions * kvL
                                  + (n - 3) * p.tail_positions * kvL)
    assert p.host_ring_bytes() == (P.READ_WINDOW * p.region_positions * kvL
                                   + P.WRITE_SLOTS * (512 + G) * kvL)
    assert p.disk_bytes_per_position(3) == (n - 3) * kvL


@pytest.mark.parametrize("geo", GEOS)
def test_reserve_is_monotone_and_staging_vanishes_when_all_pinned(geo):
    p, n = _plan(geo, 32768), GEOS[geo][0]
    rs = [p.reserve_for(k) for k in range(n + 1)]
    assert all(rs[k] <= rs[k + 1] for k in range(n - 1))     # staging drops out only at k == n
    assert p.staging_bytes(n) == 0 and p.staging_bytes(n - 1) > 0
    assert all(p.weights_room(k) == p.pool_bytes - rs[k] for k in range(n + 1))


@pytest.mark.parametrize("geo", GEOS)
def test_no_resident_kv_at_zero_pins_is_not_read_as_uncapped(geo):
    """kv_vram_cap_bytes == 0 means UNCAPPED to the shape; zero pins must not."""
    p = _plan(geo, 131072)
    uncapped = predict_peak_vram(p.shape, p.max_seq_len, cap_ceiling=p.cap_positions)
    assert uncapped > FLOOR
    assert p.reserve_for(0) < uncapped
    assert p.capped_shape(0).kv_vram_cap_bytes > 0


@pytest.mark.parametrize("geo", GEOS)
def test_kv_cap_covers_the_pinned_layers_at_full_window(geo):
    p = _plan(geo, 32768)
    for k in (0, 5, 19, 20):
        assert p.kv_vram_cap(k) >= k * p.cap_positions * p.kv_layer_bytes_per_token


@pytest.mark.parametrize("geo", GEOS)
@pytest.mark.parametrize("buckets", [False, True])
@pytest.mark.parametrize("score", [0.0, 10.9])
@pytest.mark.parametrize("S", [4096, 32768, 33000, 131072])
def test_capped_shape_peak_stays_within_the_reserve(geo, buckets, score, S):
    p = _plan(geo, S, shape=shape_for(geo, kv_capacity_buckets=buckets,
                                      score_elem_bytes=score, alloc_factor=1.07))
    for k in (0, 1, p.n_kv_layers // 4, p.n_kv_layers - 1, p.n_kv_layers):
        c = p.capped_shape(k)
        assert c.kv_capacity_buckets is False
        assert c.spill_staging_bytes == p.staging_bytes(k)
        assert predict_peak_vram(c, S) <= p.reserve_for(k) + 1     # +1: float rounding


@pytest.mark.parametrize("geo", GEOS)
def test_derived_default_context_fits_at_every_s_up_to_it(geo):   # Review Focus 5
    n = GEOS[geo][0]
    kw = _kw(geo)
    S = P.derive_default_context(n_pinned=n // 4, s_cap=131072, **kw)
    assert S > 0 and S % 512 == 0
    for s in range(512, S + 1, 512):
        assert _plan_at(kw, s).reserve_for(n // 4) <= FLOOR
    assert S == 131072 or _plan_at(kw, S + 512).reserve_for(n // 4) > FLOOR


@pytest.mark.parametrize("geo", GEOS)
def test_derived_default_context_edges(geo):
    n = GEOS[geo][0]
    kw = _kw(geo)
    assert P.derive_default_context(n_pinned=n // 4, s_cap=5000, **kw) == 4608
    assert P.derive_default_context(n_pinned=n // 4, s_cap=511, **kw) == 0
    assert P.derive_default_context(n_pinned=n // 4, s_cap=131072,
                                    **dict(kw, floor_bytes=1024)) == 0


def _finalize(geo, **over):
    n = GEOS[geo][0]
    args = dict(plan=None, requested_max_seq_len=None, planned_max_seq_len=4096,
                planned_reserve_bytes=12345, s_max=131072, n_pinned=n // 4,
                derive_kwargs=dict(_kw(geo), pool_bytes=14 * GIB))
    args.update(over)
    return P.finalize_spill(**args)


@pytest.mark.parametrize("geo", GEOS)
def test_finalize_off_when_all_pinned(geo):
    n = GEOS[geo][0]
    for plan, requested in ((None, None), (_plan(geo, 8192), 8192)):
        f = _finalize(geo, plan=plan, requested_max_seq_len=requested, n_pinned=n)
        assert f.on is False and f.reason == P.REASON_ALL_PINNED
        assert f.plan is None
        assert (f.max_seq_len, f.reserve_bytes) == (4096, 12345)
        assert f.shape.kv_vram_cap_bytes == 0


@pytest.mark.parametrize("geo", GEOS)
def test_finalize_default_off_without_window_gain(geo):
    n = GEOS[geo][0]
    derived = P.derive_default_context(n_pinned=n // 4, s_cap=131072, **_kw(geo))
    for today in (derived, derived + 512):
        f = _finalize(geo, planned_max_seq_len=today)
        assert f.on is False and f.plan is None
        assert f.reason == f"spill would not enlarge the default window ({derived} <= {today})"
        assert (f.max_seq_len, f.reserve_bytes) == (today, 12345)
        assert f.shape.kv_vram_cap_bytes == 0


@pytest.mark.parametrize("geo", GEOS)
def test_finalize_default_on_keeps_floor_reserve(geo):
    n = GEOS[geo][0]
    derived = P.derive_default_context(n_pinned=n // 4, s_cap=131072, **_kw(geo))
    f = _finalize(geo, planned_max_seq_len=derived - 512)
    assert f.on is True and f.reason == ""
    assert f.reserve_bytes == FLOOR
    assert f.max_seq_len == derived > derived - 512
    assert f.plan.max_seq_len == derived and f.plan.pool_bytes == 14 * GIB
    assert f.shape.kv_vram_cap_bytes > 0
    assert f.shape == f.plan.capped_shape(n // 4)


@pytest.mark.parametrize("geo", GEOS)
def test_finalize_requested_uses_reserve_for(geo):
    n = GEOS[geo][0]
    plan = _plan(geo, 65536)
    f = _finalize(geo, plan=plan, requested_max_seq_len=65536,
                  planned_max_seq_len=65536, derive_kwargs={})
    assert f.on is True and f.plan is plan
    assert f.max_seq_len == 65536
    assert f.reserve_bytes == plan.reserve_for(n // 4)
    assert f.shape == plan.capped_shape(n // 4)


@pytest.mark.parametrize("geo", GEOS)
def test_pin_fits_matches_weights_room(geo):
    p = _plan(geo, 32768)
    room = p.weights_room(3)
    layer = GIB // 4
    assert P.pin_fits(p, room - layer, layer, 3)
    assert not P.pin_fits(p, room - layer + 1, layer, 3)


@pytest.mark.parametrize("geo", GEOS)
def test_capped_shape_budget_above_the_plateau_returns_bounded(geo):
    """A capped shape with no score term plateaus: the doubling search must stop
    at the position ceiling instead of never ending."""
    from vaayu.vram_plan import _largest_s_within_budget
    s = shape_for(geo)
    c = dataclasses.replace(s, kv_vram_cap_bytes=s.kv_per_token * 4096)
    got = _largest_s_within_budget(c, 1024 * GIB)
    assert got == (2 ** 31 - 1) // c.chunk * c.chunk
