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
@pytest.mark.parametrize("S", [32768, 131072])
def test_kv_cap_covers_the_pinned_layers_at_full_window(geo, S):
    """The pinned layers at full window plus ONE ring-growth transient (R17):
    one more resident ring of a full window, the most a growing ring's old
    buffer can hold beside its new one."""
    p = _plan(geo, S)
    n = p.n_kv_layers
    ring = p.cap_positions * p.kv_layer_bytes_per_token
    for k in (0, 5, n // 4, n - 1):            # every one a real pin count (< n)
        assert p.kv_vram_cap(k) >= (k + 1) * ring


def test_reserve_prices_one_ring_growth_transient():
    """Hand-derived from the shape's fields, at a window where the reserve is
    above the floor (llama-70b, 131072, 20 pins; alloc 1.0, score-free):
      T       = chunk * vocab * 4            = 512 * 128256 * 4 = 262668288
      ring    = (S + draft 5 + 1) * kvL      = 131078 * 4096    = 536895488
      KV      = (20 pins + 1 transient) * ring                 = 11274805248
      staging = 2 * region 131088 * kvL + 60 * tail 38 * kvL   = 1083211776
      reserve = T + KV + staging                               = 12620685312
    (12083789824 before R17: the KV term held 20 rings.) The cap is the KV term."""
    p = _plan("llama-70b", 131072)
    assert p.reserve_for(20) == 12620685312
    assert p.kv_vram_cap(20) == 11274805248
    assert p.capped_shape(20).kv_vram_cap_bytes == 11274805248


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
@pytest.mark.parametrize("alloc", [1.0, 1.07])
def test_kv_cap_leaves_none_of_the_reserve_unused(geo, alloc):
    """Where the cap binds, the capped peak IS the reserve: a smaller cap would
    push KV to SSD that VRAM has room for.

    Tolerance 2 bytes: kv_vram_cap truncates to int (loses < 1 byte before
    alloc_factor, so < 1.07 after it) and predict_peak_vram rounds (<= 0.5)."""
    S = 131072     # long enough that the whole KV exceeds the cap on both geometries
    p = _plan(geo, S, shape=shape_for(geo, kv_capacity_buckets=False, alloc_factor=alloc))
    # Not n - 1: there the pinned layers plus one ring-growth transient (R17)
    # are the whole window's KV, so the cap cannot bind.
    for k in (0, p.n_kv_layers // 4, p.n_kv_layers - 2):
        c = p.capped_shape(k)
        assert p.shape.kv_per_token * S > c.kv_vram_cap_bytes     # the cap binds
        assert abs(predict_peak_vram(c, S) - p.reserve_for(k)) <= 2


# Hand-computed. Both shapes: score-free, alloc 1.0, no head_bytes, so
#   transient T = chunk * vocab * 4 = 512 * 128256 * 4 = 262668288
#   floor = 3.5 GiB = 3758096384, and here reserve_for = floor
#   kvL = shape.kv_per_token / layers = 2 * kv_heads * head_dim * 2 bytes
#   G = 4096 / gcd(head_dim * 2, 4096);  tail = tail_keep 6 + 2 * G
#   region = (window + draft 5 + 1) rounded up to G
#   staging = 2 * region * kvL + (layers - pins) * tail * kvL
#   kv_vram_cap = floor - T - staging   (above its clamp, pins+1 rings, here)
# llama-70b, window 32768, 20 pins: kvL 4096, G 16, tail 38, region 32784
#   staging = 2*32784*4096 + 60*38*4096 = 277905408;  cap = 3217522688
#   (clamp: 21 * 32774 * 4096 = 2819088384 below it)
# llama-1b, window 32768, 4 pins: kvL 2048, G 32, tail 70, region 32800
#   staging = 2*32800*2048 + 12*70*2048 = 136069120;  cap = 3359358976
# Derived window S (a multiple of 512, so region = S + G). The KV term holds
# the pins plus ONE ring-growth transient of a full window (R17):
#   T + (pins+1)*(S+6)*kvL + 2*(S+G)*kvL + (layers-pins)*tail*kvL <= floor
#   S <= ((floor - T)/kvL - 6*(pins+1) - 2*G - (layers-pins)*tail) / (pins + 3)
# llama-70b: (853376 - 126 - 32 - 2280) / 23 = 36997.3  -> 36864  (38400 before R17)
# llama-1b:  (1706752 - 30 - 64 - 840) / 7  = 243688.3  -> 243200 (284160 before R17)
ANCHORS = {"llama-70b": (3217522688, 36864), "llama-1b": (3359358976, 243200)}


@pytest.mark.parametrize("geo", GEOS)
def test_kv_cap_and_derived_window_hand_computed_anchors(geo):
    pins = GEOS[geo][0] // 4
    cap, window = ANCHORS[geo]
    assert _plan(geo, 32768).kv_vram_cap(pins) == cap
    assert P.derive_default_context(n_pinned=pins, s_cap=1 << 20, **_kw(geo)) == window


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
