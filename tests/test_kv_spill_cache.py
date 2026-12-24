"""KV spill, Task 5: SpillKVCache, the FP8DynamicCache subclass whose non-pinned
layers' KV moves to the spill file once it stops fitting beside the pins.

The bar for every test that feeds K/V: what the spill cache returns is BITWISE
equal to what the plain bf16 ring (`FP8DynamicCache(quantize=False)`) returns
for the same sequence of updates and crops. CPU unless marked; the CUDA cases
run the same sequences with the GPU kept behind the host.

Geometries are synthetic (CLAUDE.md §5): a Llama-70B-like row (8 KV heads x 128,
flush granularity 16) and a Llama-1B-like row (8 x 64, granularity 32), on an
8-layer stand-in whose layers 0..3 are pinned.
"""
import dataclasses
import random

import pytest
import torch

from tests.test_vram_plan import shape_for
from vaayu.kv_spill import io as P_io
from vaayu.kv_spill import plan as P
from vaayu.kv_spill.cache import SpillKVCache, SpillState
from vaayu.vaayu_base import FP8DynamicCache

DT = torch.bfloat16
GEOS = {"llama-70b-like": (8, 128), "llama-1b-like": (8, 64)}    # (KV heads, head dim)
N_LAYERS = 8
PINNED = frozenset(range(4))
ORDER = (7, 6, 5, 4)                    # the non-pinned layers, last first
DRAFT = 5
TAIL_KEEP = DRAFT + 1
CHUNK = 512
MAX_LEN = 2000                          # the random sequences stay under this
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")


# --- helpers -----------------------------------------------------------------

def _plan(geo, max_seq_len):
    h, d = GEOS[geo]
    return P.plan_kv_spill(
        shape=shape_for("llama-1b"), max_seq_len=max_seq_len, draft_tokens=DRAFT,
        n_kv_layers=N_LAYERS, kv_layer_bytes_per_token=2 * h * d * 2,
        pool_bytes=0, floor_bytes=0, chunk=CHUNK, row_bytes=(d * 2, d * 2),
        tail_keep=TAIL_KEEP)


@pytest.fixture
def make_spill(tmp_path):
    ios, caches = [], []

    def make(geo, *, device="cpu", max_seq_len=2048, kv_vram_cap_bytes=1 << 40,
             force_spill=(), cap_ceiling="plan"):
        plan = _plan(geo, max_seq_len)
        io = P_io.SpillIO(device=device, plan=plan, directory=str(tmp_path),
                          disk_budget_bytes=1 << 34)
        ios.append(io)
        sp = SpillKVCache(io=io, pinned_layers=PINNED, spill_order=ORDER,
                          kv_vram_cap_bytes=kv_vram_cap_bytes, grow_step=CHUNK,
                          tail_keep=TAIL_KEEP, force_spill=force_spill)
        # What the engine sets (planned_cap_ceiling: max_seq_len + draft + 1).
        sp._cap_ceiling = plan.cap_positions if cap_ceiling == "plan" else cap_ceiling
        caches.append(sp)
        return sp

    yield make
    for c in caches:
        c.release_spill()
    for io in ios:
        io.close()


def _ref_like(sp):
    ref = FP8DynamicCache(quantize=False)
    ref._cap_ceiling = sp._cap_ceiling
    return ref


def _kv(geo, n, tag, layer, device="cpu"):
    """Seeded [1, H, n, D] K/V, as non-contiguous as attention's own (a
    transposed [1, n, H, D] projection)."""
    h, d = GEOS[geo]
    g = torch.Generator().manual_seed((tag * 1_000_003 + layer) * 1009 + n)
    k = torch.randn(1, n, h, d, generator=g).to(DT).transpose(1, 2)
    v = torch.randn(1, n, h, d, generator=g).to(DT).transpose(1, 2)
    return k.to(device), v.to(device)


def _same(a, b):
    """Bitwise: shape, dtype and every bit (-0 and +0 differ here)."""
    return (a.shape == b.shape and a.dtype == b.dtype
            and torch.equal(a.view(torch.int16), b.view(torch.int16)))


def _check(a, b, where):
    assert _same(a[0], b[0]), f"K differs at {where}"
    assert _same(a[1], b[1]), f"V differs at {where}"


def _forward(sp, ref, n, geo, tag, *, device="cpu", deferred=False):
    """One forward of n new positions through every layer of both caches.
    `deferred`: clone what the spill cache returned and compare after the
    whole forward has been enqueued (CUDA: a missing stream wait shows up)."""
    # Inputs first: a pageable .to("cuda") synchronizes the current stream, and
    # would drain the backlog below.
    inputs = [_kv(geo, n, tag, L, device) for L in range(N_LAYERS)]
    copies = [(k.clone(), v.clone()) for k, v in inputs]
    if deferred:
        torch.cuda._sleep(100_000_000)             # the GPU runs behind the host
    sp.begin_forward(n)
    pending = []
    try:
        for L in range(N_LAYERS):
            k, v = inputs[L]
            b = sp.update(*copies[L], L)
            if ref is None:
                continue
            a = ref.update(k, v, L)
            if deferred:
                pending.append((L, a, (b[0].clone(), b[1].clone())))
            else:
                _check(a, b, (tag, L))
    finally:
        sp.end_forward()
    for L, a, b in pending:
        _check(a, b, (tag, L))


def _feed(sp, ref, n, geo, tag, **kw):
    """n positions as the chunked prefill feeds them: forwards of <= CHUNK."""
    done = 0
    while done < n:
        step = min(CHUNK, n - done)
        _forward(sp, ref, step, geo, tag * 7919 + done, **kw)
        done += step


def _ops(seed, max_len=MAX_LEN):
    """A seeded sequence of ("update", n) / ("crop", n): prefill chunks of 512
    (and partial ones), single tokens, verify bursts of DRAFT + 1 followed by
    their crop back by 0..DRAFT, shallow crops and deep crops (most of them
    below the written watermark)."""
    rng = random.Random(seed)
    ops, length = [], 0

    def update(n):
        nonlocal length
        ops.append(("update", n))
        length += n

    def crop(n):
        nonlocal length
        ops.append(("crop", n))
        length = min(length, n)

    for _ in range(rng.randint(1, 3)):
        update(CHUNK if rng.random() < 0.6 else rng.randint(1, CHUNK))
    for _ in range(45):
        r = rng.random()
        if r < 0.30:
            n = 1
        elif r < 0.55:
            if length + DRAFT + 1 > max_len:
                crop(rng.randint(0, length))
                continue
            update(DRAFT + 1)
            crop(length - rng.randint(0, DRAFT))
            continue
        elif r < 0.70:
            n = CHUNK if rng.random() < 0.5 else rng.randint(2, CHUNK)
        elif r < 0.85:
            crop(rng.randint(0, length))
            continue
        else:
            crop(max(0, length - rng.randint(0, 3 * TAIL_KEEP)))
            continue
        if length + n > max_len:
            crop(rng.randint(0, length))
            continue
        update(n)
    return ops


def _run_ops(sp, geo, seed, *, device="cpu"):
    ref = _ref_like(sp)
    for i, (kind, n) in enumerate(_ops(seed)):
        if kind == "update":
            _forward(sp, ref, n, geo, seed * 1000 + i, device=device,
                     deferred=device == "cuda")
        else:
            ref.crop(n)
            sp.crop(n)
        assert ref.kv_layer_lengths() == sp.kv_layer_lengths(), (i, kind, n)
        assert ref.get_seq_length() == sp.get_seq_length(), (i, kind, n)
    return ref


def _kvl(geo):
    """K + V bytes per position per layer."""
    h, d = GEOS[geo]
    return 2 * h * d * DT.itemsize


# --- the bitwise bar ---------------------------------------------------------

@pytest.mark.parametrize("geo", GEOS)
@pytest.mark.parametrize("seed", range(5))
def test_returned_kv_is_bitwise_equal_to_the_plain_ring(make_spill, geo, seed):
    sp = make_spill(geo, force_spill=(5, 6, 7))
    _run_ops(sp, geo, seed)
    assert sp.spilled_layers == (7, 6, 5)


@pytest.mark.parametrize("geo", GEOS)
@pytest.mark.parametrize("seed", range(3))
def test_progressive_controller_spill_is_bitwise(make_spill, geo, seed):
    """No forced layer: the controller spills 7 and 6 when the rings first
    grow past 512 positions and 5 and 4 past 1024, each with its history so
    far, in the middle of the random sequence."""
    kvl = _kvl(geo)
    sp = make_spill(geo, kv_vram_cap_bytes=7 * 1024 * kvl)
    _run_ops(sp, geo, seed)
    assert sp.spilled_layers and not set(sp.spilled_layers) & PINNED
    assert set(sp.spilled_layers) <= set(ORDER)
    assert sp._io.counters.write_bytes > 0


@pytest.mark.parametrize("geo", GEOS)
def test_crop_across_the_written_watermark_reloads_the_tail(make_spill, geo):  # Review Focus 4
    sp = make_spill(geo, force_spill=(4, 5, 6, 7))
    ref = _ref_like(sp)
    G, kvl = sp._io.plan.granularity, _kvl(geo)
    _forward(sp, ref, 300, geo, tag=1)
    assert 37 < 300 - TAIL_KEEP - G                       # 37 is below what was written
    before = sp._io.counters.read_bytes
    ref.crop(37)
    sp.crop(37)
    assert sp._io.counters.read_bytes - before == 4 * G * kvl    # one block per layer
    assert sp.kv_layer_lengths() == ref.kv_layer_lengths() == [37] * N_LAYERS
    _forward(sp, ref, DRAFT + 1, geo, tag=2)              # nothing >= 37 comes back
    _forward(sp, ref, 1, geo, tag=3)


def test_a_verify_crop_never_reloads(make_spill):
    geo = "llama-70b-like"
    sp = make_spill(geo, force_spill=(4, 5, 6, 7))
    ref = _ref_like(sp)
    _forward(sp, ref, 300, geo, tag=1)
    rng = random.Random(0)
    for r in range(40):
        _forward(sp, ref, DRAFT + 1, geo, tag=100 + r)
        before = sp._io.counters.read_bytes
        back = rng.randint(0, DRAFT)
        n = ref.get_seq_length() - back
        ref.crop(n)
        sp.crop(n)
        assert sp._io.counters.read_bytes == before, r
    _forward(sp, ref, 1, geo, tag=999)


@pytest.mark.parametrize("die_in, how", [(6, "stop"), (6, "acquire_raises"), (2, "stop")])
@pytest.mark.parametrize("geo", GEOS)
def test_a_forward_aborted_inside_a_layer_crops_back_exactly(make_spill, monkeypatch,
                                                             geo, die_in, how):
    """The forward dies inside layer `die_in`: the layers before it advanced
    (spilled layer 5 among them when die_in is 6, its written watermark moving
    past the old length), the rest did not. end_forward, then the pool's ragged
    crop to the minimum, then the next turn: bitwise against the ring fed the
    same surviving sequence."""
    sp = make_spill(geo, force_spill=(5, 6, 7))
    ref = _ref_like(sp)
    _forward(sp, ref, 300, geo, tag=1)
    sp.begin_forward(CHUNK)
    for L in range(die_in):
        k, v = _kv(geo, CHUNK, 2, L)
        _check(ref.update(k, v, L), sp.update(k.clone(), v.clone(), L), ("abort", L))
    if how == "acquire_raises":
        real = sp._io.acquire

        def broken(layer_idx):
            if layer_idx == die_in:
                raise P_io.SpillIOError("injected read failure")
            return real(layer_idx)

        monkeypatch.setattr(sp._io, "acquire", broken)
        k, v = _kv(geo, CHUNK, 2, die_in)
        with pytest.raises(OSError):
            sp.update(k, v, die_in)
        monkeypatch.undo()
    sp.end_forward()
    lengths = sp.kv_layer_lengths()
    assert lengths == [300 + CHUNK] * die_in + [300] * (N_LAYERS - die_in)
    m = min(lengths)
    ref.crop(m)
    sp.crop(m)
    _forward(sp, ref, CHUNK, geo, tag=3)
    _forward(sp, ref, 1, geo, tag=4)


@pytest.mark.parametrize("then", ["continue", "crop_to_min"])
def test_a_crop_that_fails_part_way_leaves_every_layer_exact(make_spill, monkeypatch, then):
    """crop(280) reloads layer 5, then layer 6's reload fails. Every layer must
    hold exactly the ring's K/V at the length it reports -- the cache is ragged,
    as after an aborted forward -- and the pool's ragged crop to the minimum
    recovers bitwise. (Review repro: layer 5 was left submitted 272 / used 300,
    and the next forward returned wrong K/V with no exception.)"""
    geo = "llama-70b-like"
    sp = make_spill(geo, force_spill=(5, 6, 7))
    ref = _ref_like(sp)
    _forward(sp, ref, 300, geo, tag=1)
    real = sp._io.read_sync

    def flaky(f, i, start, n):
        if i == 6:
            raise P_io.SpillIOError("injected read failure")
        return real(f, i, start, n)

    monkeypatch.setattr(sp._io, "read_sync", flaky)
    with pytest.raises(OSError):
        sp.crop(280)
    monkeypatch.undo()
    lengths = sp.kv_layer_lengths()
    if then == "continue":
        # Each layer, one position on, against the ring cut to its own length.
        refs = {n: ref.copy_prefix(n) for n in set(lengths)}
        sp.begin_forward(1)
        try:
            for L in range(N_LAYERS):
                k, v = _kv(geo, 1, 2, L)
                _check(refs[lengths[L]].update(k, v, L),
                       sp.update(k.clone(), v.clone(), L), ("ragged", L))
        finally:
            sp.end_forward()
    else:
        m = min(lengths)
        ref.crop(m)
        sp.crop(m)
        _forward(sp, ref, CHUNK, geo, tag=3)
        _forward(sp, ref, 1, geo, tag=4)
    assert lengths == [300] * 5 + [280] + [300] * 2


# --- the controller ----------------------------------------------------------

def test_controller_spills_last_nonpinned_first_and_never_pinned(make_spill):
    geo = "llama-70b-like"
    kvl = _kvl(geo)
    # 600 positions grow every ring to 1024: six of eight fit, plus one
    # layer's growth transient (its old 512).
    cap = (6 * 1024 + 512) * kvl
    sp = make_spill(geo, kv_vram_cap_bytes=cap)
    _feed(sp, None, 600, geo, tag=1)
    assert sp.spilled_layers == (7, 6)
    assert not set(sp.spilled_layers) & PINNED
    assert sp.resident_kv_capacity_bytes() == 6 * 1024 * kvl <= cap


def test_controller_charges_one_layers_growth_transient(make_spill):
    geo = "llama-70b-like"
    kvl = _kvl(geo)
    sp = make_spill(geo, kv_vram_cap_bytes=(6 * 1024 + 511) * kvl)
    _feed(sp, None, 600, geo, tag=1)
    assert sp.spilled_layers == (7, 6, 5)            # 6 x 1024 + 512 is one too many


def test_controller_does_not_spill_what_fits(make_spill):   # S4H: +8 % if you do
    sp = make_spill("llama-1b-like", kv_vram_cap_bytes=10 ** 9, max_seq_len=4096)
    _feed(sp, None, 2048, "llama-1b-like", tag=1)
    assert sp.spilled_layers == ()
    assert sp.spill_disk_bytes() == 0
    assert sp._io.counters.write_bytes == 0


def test_controller_out_of_spillable_layers_warns_once_and_carries_on(make_spill, capsys):
    """R7: pinned KV alone over the cap. Every non-pinned layer spills, no
    pinned one does, and the cache says so once, naming the bytes over."""
    geo = "llama-70b-like"
    kvl = _kvl(geo)
    sp = make_spill(geo, kv_vram_cap_bytes=1)
    ref = _ref_like(sp)
    _feed(sp, ref, 1200, geo, tag=1)
    for t in range(3):
        _forward(sp, ref, 1, geo, tag=10 + t)
    assert sp.spilled_layers == (7, 6, 5, 4)
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1
    assert f"{4 * 512 * kvl - 1} bytes over" in out       # the first forward's shortfall


@pytest.mark.parametrize("geo", GEOS)
def test_a_full_window_at_the_planned_cap_never_warns(make_spill, capsys, geo):
    """R17: the cap from a real plan -- floor 0, so at its clamp, the tightest
    it gets: the pins plus one ring-growth transient -- carries a request
    through the whole window (prefill, decode to max_seq_len, a verify burst
    to the ceiling) with no R7 WARNING and no pinned layer spilled."""
    S, kvl = 1024, _kvl(geo)
    d = GEOS[geo][1]
    shape = dataclasses.replace(shape_for("llama-1b", kv_capacity_buckets=False),
                                kv_per_token=N_LAYERS * kvl)
    plan = P.plan_kv_spill(shape=shape, max_seq_len=S, draft_tokens=DRAFT,
                           n_kv_layers=N_LAYERS, kv_layer_bytes_per_token=kvl,
                           pool_bytes=0, floor_bytes=0, chunk=CHUNK,
                           row_bytes=(d * 2, d * 2), tail_keep=TAIL_KEEP)
    cap = plan.kv_vram_cap(len(PINNED))
    sp = make_spill(geo, max_seq_len=S, kv_vram_cap_bytes=cap)
    assert sp._cap_ceiling == plan.cap_positions
    _feed(sp, None, 600, geo, tag=1)
    while sp.get_seq_length() < S:
        _forward(sp, None, 1, geo, tag=sp.get_seq_length())
    _forward(sp, None, DRAFT + 1, geo, tag=2)                 # to the ceiling
    assert sp.get_seq_length() == plan.cap_positions
    assert "WARNING" not in capsys.readouterr().out
    assert sp.spilled_layers == ORDER and not set(sp.spilled_layers) & PINNED
    assert cap == (len(PINNED) + 1) * plan.cap_positions * kvl   # it was the clamp


def test_resident_rings_grow_by_grow_step_clamped_to_the_ceiling(make_spill):
    """Spec §6.3: doubling would spill about twice what is needed."""
    geo = "llama-1b-like"
    sp = make_spill(geo, cap_ceiling=1000, max_seq_len=4096)
    ref = _ref_like(sp)
    _feed(sp, ref, 600, geo, tag=1)
    assert sp.key_cache[0].shape[-2] == 1000              # 1024, clamped to the ceiling
    _feed(sp, ref, 500, geo, tag=2)
    assert sp.key_cache[0].shape[-2] == 1536              # past the ceiling: 1100 -> 1536
    _feed(sp, ref, 500, geo, tag=3)
    assert sp.key_cache[0].shape[-2] == 2048              # 1600 -> 2048, never 3072
    nc = make_spill(geo, cap_ceiling=None)
    _feed(nc, None, 513, geo, tag=1)
    assert nc.key_cache[0].shape[-2] == 1024


# --- the lazy host ring (Task 11a) -------------------------------------------
# begin_forward holds the SpillIO host ring before a forward that spills or reads
# (a forward boundary: the RAM layer cache can give its bytes back there) and
# releases it at the first forward with nothing spilled or pending.

def _record_ring(sp, monkeypatch):
    """The ring's transitions ("hold" / "release", from SpillIO's callbacks, which
    run only on a transition) and every submit_write / begin_reads, recorded at
    ENTRY: each holds the ring itself on use, so a hold the controller made first
    shows BEFORE them and a hold made by the write itself shows after."""
    io, calls = sp._io, []
    io.on_hold = lambda n: calls.append("hold")
    io.on_release = lambda n: calls.append("release")
    for name, tag in (("submit_write", "write"), ("begin_reads", "reads")):
        real = getattr(io, name)

        def spy(*a, _real=real, _tag=tag, **kw):
            calls.append(_tag)
            return _real(*a, **kw)
        monkeypatch.setattr(io, name, spy)
    return calls


def _next_request(sp, **kw):
    """A new request's cache on the same SpillIO (the engine makes one per request)."""
    out = SpillKVCache(io=sp._io, pinned_layers=PINNED, spill_order=ORDER,
                       kv_vram_cap_bytes=kw.pop("kv_vram_cap_bytes", 1 << 40),
                       grow_step=CHUNK, tail_keep=TAIL_KEEP, **kw)
    out._cap_ceiling = sp._cap_ceiling
    return out


@pytest.mark.parametrize("trigger", ["force", "cap"])
def test_a_forward_that_spills_holds_the_ring_before_its_first_write(make_spill, monkeypatch,
                                                                    trigger):
    """"force": layers pending from token 0 spill at their first update. "cap": the
    controller spills layers that hold data at the second chunk. Either way the
    hold comes from begin_forward, before the first write; the first chunk of the
    "cap" arm fits and holds nothing."""
    geo = "llama-70b-like"
    if trigger == "force":
        sp = make_spill(geo, force_spill=ORDER)
    else:
        sp = make_spill(geo, kv_vram_cap_bytes=(6 * 1024 + 512) * _kvl(geo))
    calls = _record_ring(sp, monkeypatch)
    _feed(sp, None, 600, geo, tag=1)
    assert sp.spilled_layers
    assert "write" in calls and calls.index("hold") < calls.index("write"), calls[:4]
    assert calls.count("hold") == 1 and "release" not in calls
    if trigger == "cap":
        _feed(sp, None, 0, geo, tag=2)
        _forward(sp, None, 1, geo, tag=3)
        assert calls.index("hold") == 0                  # chunk 1 held nothing


def test_a_still_spilled_cache_keeps_the_ring_and_the_next_unspilled_request_releases(
        make_spill, monkeypatch):
    geo = "llama-1b-like"
    sp = make_spill(geo, force_spill=ORDER)
    calls = _record_ring(sp, monkeypatch)
    _feed(sp, None, 600, geo, tag=1)
    for t in range(3):                                   # decode: still spilled, still reading
        _forward(sp, None, 1, geo, tag=10 + t)
    assert calls.count("hold") == 1 and "release" not in calls
    assert sp._io.host_held
    nxt = _next_request(sp)
    try:
        _forward(nxt, None, 300, geo, tag=2)             # fits: nothing spilled or pending
        assert calls[-1] == "release" and calls.count("release") == 1
        assert not sp._io.host_held
        for t in range(3):
            _forward(nxt, None, 1, geo, tag=20 + t)
        assert calls.count("hold") == 1 and calls.count("release") == 1    # never pins
    finally:
        nxt.release_spill()


def test_consecutive_spilling_requests_keep_the_ring_held(make_spill, monkeypatch):
    """No per-request pin cost while requests keep spilling."""
    geo = "llama-1b-like"
    sp = make_spill(geo, force_spill=ORDER)
    calls = _record_ring(sp, monkeypatch)
    _feed(sp, None, 600, geo, tag=1)
    sp.release_spill()
    nxt = _next_request(sp, force_spill=ORDER)
    try:
        ref = _ref_like(nxt)
        _feed(nxt, ref, 600, geo, tag=2)                 # still bitwise
        assert nxt.spilled_layers == ORDER
    finally:
        nxt.release_spill()
    assert calls.count("hold") == 1 and "release" not in calls


# --- cache semantics callers rely on (spec §6.7) -----------------------------

def test_crop_front_refuses_on_a_spilled_cache(make_spill):
    geo = "llama-1b-like"
    sp = make_spill(geo, force_spill=(7,))
    _feed(sp, None, 100, geo, tag=1)
    with pytest.raises(RuntimeError, match="KV spill"):
        sp.crop_front(50)
    plain = make_spill(geo)                               # nothing spilled: base behaviour
    ref = _ref_like(plain)
    _feed(plain, ref, 100, geo, tag=1)
    ref.crop_front(50)
    plain.crop_front(50)
    _forward(plain, ref, 3, geo, tag=2)


@pytest.mark.parametrize("parked", [False, True])
@pytest.mark.parametrize("length", [37, 290])          # below / above the watermark (288)
def test_copy_prefix_is_independent(make_spill, parked, length):
    geo = "llama-70b-like"
    sp = make_spill(geo, force_spill=(5, 6, 7))
    ref = _ref_like(sp)
    _forward(sp, ref, 300, geo, tag=1)
    if parked:
        sp.to_cpu()
        ref.to_cpu()
    disk = sp.spill_disk_bytes()
    b, rb = sp.copy_prefix(length), ref.copy_prefix(length)
    try:
        assert isinstance(b, SpillKVCache) and b.spilled_layers == sp.spilled_layers
        assert b.kv_layer_lengths() == rb.kv_layer_lengths() == [length] * N_LAYERS
        if parked:
            for c in (b, sp, rb, ref):
                c.to_device("cpu")
        # The borrower writes the same positions the owner has on disk.
        _forward(b, rb, DRAFT + 1, geo, tag=2)
        _feed(b, rb, 600, geo, tag=3)
        assert sp.spill_disk_bytes() == disk
        # The owner's returned KV is unchanged by anything the borrower did.
        _forward(sp, ref, DRAFT + 1, geo, tag=4)
        _forward(sp, ref, 1, geo, tag=5)
    finally:
        b.release_spill()


@pytest.mark.parametrize("geo", GEOS)
def test_park_and_restore_keep_spilled_bytes_in_place(make_spill, geo):
    sp = make_spill(geo, force_spill=(5, 6, 7))
    ref = _ref_like(sp)
    _feed(sp, ref, 300, geo, tag=1)
    for t in range(3):
        _forward(sp, ref, 1, geo, tag=10 + t)
    disk, c = sp.spill_disk_bytes(), sp._io.counters
    moved = (c.read_bytes, c.write_bytes)
    sp.to_cpu()
    ref.to_cpu()
    assert sp.spill_disk_bytes() == disk and (c.read_bytes, c.write_bytes) == moved
    resident = [i for i in range(N_LAYERS) if not sp.is_spilled(i)]
    for i in resident:                                    # compacted, as the base does
        assert sp.key_cache[i].shape == ref.key_cache[i].shape
    tails = sum(tk.nbytes + tv.nbytes for tk, tv in sp._tails.values())
    assert tails > 0
    assert sp.resident_bytes() == tails + sum(
        ref.key_cache[i].nbytes + ref.value_cache[i].nbytes for i in resident)
    sp.to_device("cpu")
    ref.to_device("cpu")
    assert sp.spill_disk_bytes() == disk and (c.read_bytes, c.write_bytes) == moved
    _forward(sp, ref, 1, geo, tag=20)
    _feed(sp, ref, 520, geo, tag=21)


def test_detach_and_reattach_round_trip(make_spill):
    geo = "llama-1b-like"
    sp = make_spill(geo, force_spill=(5, 6, 7))
    ref = _ref_like(sp)
    _feed(sp, ref, 300, geo, tag=1)
    _forward(sp, ref, 1, geo, tag=2)
    state = sp.detach_spill_state()
    assert isinstance(state, SpillState)
    assert set(state.submitted) == set(state.used) == set(state.tails) == {5, 6, 7}
    assert all(t.device.type == "cpu" for kv in state.tails.values() for t in kv)
    assert state.used == {i: 301 for i in (5, 6, 7)}
    f = state.file
    again = SpillKVCache.from_spill_state(state)
    try:
        assert state.file is None                         # the cache owns it now
        again._cap_ceiling = sp._cap_ceiling
        assert again.spilled_layers == (7, 6, 5)
        for i in range(N_LAYERS):                         # what decompress_cache does
            if not again.is_spilled(i):
                used = ref._seq_len[i]
                again.update(ref.key_cache[i][..., :used, :].clone(),
                             ref.value_cache[i][..., :used, :].clone(), i)
        assert again.kv_layer_lengths() == ref.kv_layer_lengths()
        _forward(again, ref, DRAFT + 1, geo, tag=3)
        _feed(again, ref, 600, geo, tag=4)
        assert again.spill_disk_bytes() > 0
    finally:
        again.release_spill()
    assert f.allocated_bytes == 0                         # closed by its owner
    state.close()                                         # owns nothing: a no-op


def test_from_spill_state_takes_ownership_of_the_file(make_spill):
    """Two caches built from one state would write into the same file regions."""
    geo = "llama-1b-like"
    sp = make_spill(geo, force_spill=(6, 7))
    _feed(sp, None, 300, geo, tag=1)
    state = sp.detach_spill_state()
    f = state.file
    again = SpillKVCache.from_spill_state(state)
    try:
        assert state.file is None and again._file is f
        with pytest.raises(ValueError, match="no spill file"):
            SpillKVCache.from_spill_state(state)          # a second cache on the same file
        state.close()                                     # owns nothing now
        assert f.allocated_bytes > 0
    finally:
        again.release_spill()
    assert f.allocated_bytes == 0


def test_from_spill_state_refuses_a_state_without_its_file(make_spill):
    geo = "llama-1b-like"
    sp = make_spill(geo, force_spill=(7,))
    _feed(sp, None, 300, geo, tag=1)
    state = sp.detach_spill_state()
    try:
        with pytest.raises(ValueError, match="no spill file"):
            SpillKVCache.from_spill_state(dataclasses.replace(state, file=None))
    finally:
        state.close()
    plain = make_spill(geo)                               # nothing spilled: needs no file
    _feed(plain, None, 10, geo, tag=2)
    empty = plain.detach_spill_state()
    assert empty.file is None
    c = SpillKVCache.from_spill_state(empty)
    assert c.spilled_layers == ()
    c.release_spill()


def test_a_detached_state_closes_its_file(make_spill):
    geo = "llama-1b-like"
    sp = make_spill(geo, force_spill=(6, 7))
    _feed(sp, None, 300, geo, tag=1)
    disk = sp.spill_disk_bytes()
    state = sp.detach_spill_state()
    assert disk > 0 and sp._io.disk_used_bytes() == disk
    state.close()
    assert sp._io.disk_used_bytes() == 0


def test_release_spill_closes_the_file_once(make_spill):
    geo = "llama-1b-like"
    sp = make_spill(geo, force_spill=(7,))
    _feed(sp, None, 300, geo, tag=1)
    assert sp._io.disk_used_bytes() == sp.spill_disk_bytes() > 0
    sp.release_spill()
    sp.release_spill()
    assert sp.spill_disk_bytes() == 0 and sp._io.disk_used_bytes() == 0


def test_force_spill_of_a_pinned_layer_is_refused(make_spill):
    with pytest.raises(ValueError, match="pinned"):
        make_spill("llama-1b-like", force_spill=(2, 6))


def test_kv_layer_indices_include_spilled_layers(make_spill):
    geo = "llama-70b-like"
    sp = make_spill(geo, force_spill=(4, 5, 6, 7))
    _feed(sp, None, 70, geo, tag=1)
    assert sp._kv_layer_indices() == list(range(N_LAYERS))
    assert sp.kv_layer_lengths() == [70] * N_LAYERS
    assert sp.get_seq_length() == 70 and sp.get_seq_length(6) == 70
    assert [sp.is_spilled(i) for i in range(N_LAYERS)] == [False] * 4 + [True] * 4
    for i in (4, 5, 6, 7):                                 # no ring VRAM
        assert sp.key_cache[i].shape[-2] == 0 and sp.value_cache[i].shape[-2] == 0


# --- the engine's grad mode (Task 7 fix round 1) --------------------------------
# forward runs every cache update inside torch.inference_mode(), so a tail or ring a
# forward made is an INFERENCE tensor; every engine caller of crop runs outside that
# mode (_trim_kv_cache, _adopt_prefix_hit, prefix_cache.restore_on_abort,
# batch.resolve_matched_len). A crop below the written watermark writes the reloaded
# block into the tail in place.

def _forward_im(sp, ref, n, geo, tag, **kw):
    with torch.inference_mode():
        _forward(sp, ref, n, geo, tag, **kw)


def _crop_outside(sp, ref, n):
    assert not torch.is_inference_mode_enabled()
    before = sp._io.counters.read_bytes
    ref.crop(n)
    sp.crop(n)
    assert sp._io.counters.read_bytes > before, "premise: the crop reloaded a block"
    assert sp.kv_layer_lengths() == ref.kv_layer_lengths() == [n] * N_LAYERS


@pytest.mark.parametrize("geo", GEOS)
@pytest.mark.parametrize("source", ["forward", "copy_prefix", "copy_prefix_low", "park",
                                    "detach"])
def test_a_crop_outside_inference_mode_reloads_whatever_made_the_tail(make_spill, geo,
                                                                      source, device="cpu"):
    """`forward`: tails born in a forward (inference tensors) -- the engine's case.
    `copy_prefix` / `park` / `detach`: tails those methods rebuilt outside the mode
    (ordinary tensors); then a borrower or restored cache crops the same way.
    `copy_prefix_low`: copy_prefix itself goes below the watermark outside the
    mode, re-reading a block into the borrower's new tail."""
    sp = make_spill(geo, device=device, force_spill=(4, 5, 6, 7))
    ref = _ref_like(sp)
    _forward_im(sp, ref, 300, geo, tag=1, device=device)
    assert sp._tails[7][0].is_inference(), "premise: the forward's tail is an inference tensor"
    extra = []
    if source in ("copy_prefix", "copy_prefix_low"):
        owner, oref = sp, ref
        n = 290 if source == "copy_prefix" else 37
        sp, ref = sp.copy_prefix(n), ref.copy_prefix(n)
        extra.append(sp)
        if source == "copy_prefix_low":
            # Premise: below the owner's watermark, so the copy's watermark drops under
            # 37 and its tail holds a block re-read from the owner's file.
            assert all(sub < n <= owner._submitted[i] for i, sub in sp._submitted.items()), (
                sp._submitted, owner._submitted)
    elif source == "park":
        sp.to_cpu()
        ref.to_cpu()
        sp.to_device(device)
        ref.to_device(device)
    elif source == "detach":
        again = SpillKVCache.from_spill_state(sp.detach_spill_state())
        again._cap_ceiling = sp._cap_ceiling
        for i in range(N_LAYERS):                         # what decompress_cache does
            if not again.is_spilled(i):
                used = ref._seq_len[i]
                again.update(ref.key_cache[i][..., :used, :].clone(),
                             ref.value_cache[i][..., :used, :].clone(), i)
        sp = again
        extra.append(sp)
    try:
        if source == "copy_prefix_low":                   # already at 37, nothing to reload
            assert sp.kv_layer_lengths() == ref.kv_layer_lengths() == [37] * N_LAYERS
        else:
            _crop_outside(sp, ref, 37)
        _forward_im(sp, ref, DRAFT + 1, geo, tag=2, device=device)
        _forward_im(sp, ref, 1, geo, tag=3, device=device)
        if source.startswith("copy_prefix"):              # the owner's tails are the forward's
            _crop_outside(owner, oref, 41)
            _forward_im(owner, oref, 1, geo, tag=4, device=device)
    finally:
        for c in extra:
            c.release_spill()


@cuda
@pytest.mark.parametrize("geo", GEOS)
def test_cuda_a_crop_outside_inference_mode_reloads_a_forward_made_tail(make_spill, geo):
    test_a_crop_outside_inference_mode_reloads_whatever_made_the_tail(
        make_spill, geo, "forward", device="cuda")
    torch.cuda.synchronize()


# --- CUDA ----------------------------------------------------------------------

@cuda
@pytest.mark.parametrize("geo", GEOS)
@pytest.mark.parametrize("seed", range(2))
def test_cuda_returned_kv_is_bitwise_equal_to_the_plain_ring(make_spill, geo, seed):
    sp = make_spill(geo, device="cuda", force_spill=(5, 6, 7))
    _run_ops(sp, geo, seed, device="cuda")
    torch.cuda.synchronize()


@cuda
def test_cuda_progressive_controller_spill_is_bitwise(make_spill):
    geo = "llama-70b-like"
    kvl = _kvl(geo)
    sp = make_spill(geo, device="cuda", kv_vram_cap_bytes=7 * 1024 * kvl)
    _run_ops(sp, geo, 7, device="cuda")
    assert sp.spilled_layers
    torch.cuda.synchronize()


@cuda
def test_cuda_park_restore_and_crop_reload(make_spill):
    geo = "llama-70b-like"
    sp = make_spill(geo, device="cuda", force_spill=(5, 6, 7))
    ref = _ref_like(sp)
    _feed(sp, ref, 700, geo, tag=1, device="cuda", deferred=True)
    sp.to_cpu()
    ref.to_cpu()
    assert all(tk.device.type == "cpu" for tk, _ in sp._tails.values())
    sp.to_device("cuda")
    ref.to_device("cuda")
    assert all(t.device.type == "cuda" for kv in sp._tails.values() for t in kv)
    ref.crop(41)
    sp.crop(41)
    _forward(sp, ref, DRAFT + 1, geo, tag=2, device="cuda", deferred=True)
    _feed(sp, ref, 600, geo, tag=3, device="cuda", deferred=True)
    torch.cuda.synchronize()
