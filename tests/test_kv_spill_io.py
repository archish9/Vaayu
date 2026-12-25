"""KV spill, Task 4: the anonymous O_DIRECT spill file and the model-level I/O
engine (pinned host ring, reader/writer threads, landing buffers, ordering).

CPU unless marked. Geometries are synthetic (CLAUDE.md §5): a Llama-70B-like
row (8 KV heads x 128), a Llama-1B-like row (8 x 64) and one whose K and V rows
differ, so the region layout and the flush granularity are not one model's.
"""
import errno
import gc
import inspect
import os
import queue
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import weakref

import pytest
import torch

from tests.test_vram_plan import shape_for
from vaayu.kv_spill import io as P_io
from vaayu.kv_spill import plan as P

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIB = 1024 ** 2
DT = torch.bfloat16
GEOS = {                                   # (heads_k, dim_k, heads_v, dim_v)
    "llama-70b-like": (8, 128, 8, 128),
    "llama-1b-like": (8, 64, 8, 64),
    "mixed-kv-like": (4, 96, 4, 64),
}


# --- helpers -----------------------------------------------------------------

def _layout(hk, dk, cap, hv=None, dv=None):
    hv, dv = (hk if hv is None else hv), (dk if dv is None else dv)
    g = P.flush_granularity((dk * 2, dv * 2))
    return P_io.SpillLayout(heads_k=hk, dim_k=dk, heads_v=hv, dim_v=dv, elem_bytes=2,
                            cap_positions=-(-cap // g) * g, granularity=g, dtype=DT)


def _empty_runs(h, n, d):
    """[h, n, d] bf16 in IO_ALIGN-aligned host memory."""
    return P_io.aligned_host_buffer(h * n * d * 2, pin=False).view(DT).view(h, n, d)


def _rand_runs(h, n, d, seed=0):
    """Random BIT patterns (NaNs included), so equality below is bitwise."""
    t = _empty_runs(h, n, d)
    g = torch.Generator().manual_seed(seed)
    t.view(torch.uint8).view(-1).copy_(
        torch.randint(0, 256, (h * n * d * 2,), dtype=torch.uint8, generator=g))
    return t


def _runs(h, n, d):
    return _rand_runs(h, n, d, 1), _rand_runs(h, n, d, 2)


def _bits(t):
    return t.contiguous().view(torch.uint8).cpu()


def _same(a, b):
    return a.shape == b.shape and torch.equal(_bits(a), _bits(b))


def _plan(geo, max_seq_len=1000, chunk=64):
    hk, dk, hv, dv = GEOS[geo]
    return P.plan_kv_spill(
        shape=shape_for("llama-1b"), max_seq_len=max_seq_len, draft_tokens=5,
        n_kv_layers=16, kv_layer_bytes_per_token=(hk * dk + hv * dv) * 2,
        pool_bytes=0, floor_bytes=0, chunk=chunk, row_bytes=(dk * 2, dv * 2),
        tail_keep=6)


def _layout_of(plan, geo):
    hk, dk, hv, dv = GEOS[geo]
    return P_io.layout_for(torch.empty(1, hk, 3, dk, dtype=DT),
                           torch.empty(1, hv, 3, dv, dtype=DT),
                           cap_positions=plan.cap_positions, granularity=plan.granularity)


@pytest.fixture
def make_io(tmp_path):
    made = []

    def make(geo="llama-1b-like", *, device="cpu", bind=True, **plan_kw):
        plan = _plan(geo, **plan_kw)
        io = P_io.SpillIO(device=device, plan=plan, directory=str(tmp_path),
                          disk_budget_bytes=1 << 30)
        made.append(io)
        if bind:
            io.bind_layout(_layout_of(plan, geo))
        return io, plan

    yield make
    for io in made:
        io.close()


def _ref_kv(geo, cap, layer, device="cpu"):
    """A layer's full-capacity reference K/V, [1, heads, cap, dim], random bits."""
    hk, dk, hv, dv = GEOS[geo]
    k = _rand_runs(hk, cap, dk, seed=100 + 2 * layer).unsqueeze(0)
    v = _rand_runs(hv, cap, dv, seed=101 + 2 * layer).unsqueeze(0)
    return k.to(device), v.to(device)


def _write_span(io, f, layer, ref, start, stop):
    """Submit [start, stop) of `ref` in pieces that fit a write slot."""
    step = io.write_slot_positions
    k, v = ref
    for a in range(start, stop, step):
        b = min(stop, a + step)
        io.submit_write(f, layer, a, k[:, :, a:b], v[:, :, a:b])


def _slow_writes(monkeypatch, delay=0.05):
    """Every pwritev takes `delay` longer, so a read racing a write would see it."""
    real = P_io.os.pwritev

    def slow(*a, **kw):
        time.sleep(delay)
        return real(*a, **kw)

    monkeypatch.setattr(P_io.os, "pwritev", slow)


def _forward(io, f, reads, refs, *, between=None):
    """One forward over `reads`; checks each acquired layer against its ref."""
    io.begin_reads(f, reads)
    for layer, n in reads:
        kl, vl = io.acquire(layer)
        if between is not None:
            between()
        got_k, got_v = kl[:, :, :n].clone(), vl[:, :, :n].clone()
        io.release(layer)
        assert _same(got_k, refs[layer][0][:, :, :n]), f"layer {layer} K"
        assert _same(got_v, refs[layer][1][:, :, :n]), f"layer {layer} V"
    io.end_forward()


# --- host buffers and layout ---------------------------------------------------

def test_aligned_host_buffer_alignment():
    for n in (1, 4095, 4096, 10 ** 6):
        t = P_io.aligned_host_buffer(n, pin=False)
        assert t.data_ptr() % 4096 == 0
        assert t.dtype == torch.uint8 and t.numel() == n


@pytest.mark.parametrize("geo", GEOS)
def test_layout_for_reads_the_live_tensors(geo):
    hk, dk, hv, dv = GEOS[geo]
    g = P.flush_granularity((dk * 2, dv * 2))
    lay = P_io.layout_for(torch.empty(1, hk, 7, dk, dtype=DT), torch.empty(1, hv, 7, dv, dtype=DT),
                          cap_positions=1000, granularity=g)
    assert (lay.heads_k, lay.dim_k, lay.heads_v, lay.dim_v, lay.elem_bytes) == (hk, dk, hv, dv, 2)
    assert lay.cap_positions % g == 0 and 0 <= lay.cap_positions - 1000 < g
    assert lay.row_k == dk * 2 and lay.row_v == dv * 2
    assert lay.bytes_per_position == (hk * dk + hv * dv) * 2
    assert lay.region_bytes == lay.cap_positions * lay.bytes_per_position
    assert lay.region_bytes % P.IO_ALIGN == 0
    with pytest.raises(ValueError):
        P_io.layout_for(torch.empty(2, hk, 7, dk, dtype=DT), torch.empty(2, hv, 7, dv, dtype=DT),
                        cap_positions=1000, granularity=g)


def test_layout_refuses_a_granularity_that_breaks_alignment():
    with pytest.raises(ValueError):
        P_io.SpillLayout(heads_k=8, dim_k=128, heads_v=8, dim_v=128, elem_bytes=2,
                         cap_positions=1024, granularity=8, dtype=DT)     # 8 x 256 B < 4 KiB


# --- SpillFile ---------------------------------------------------------------

@pytest.mark.parametrize("geo", GEOS)
def test_write_then_read_round_trips_bitwise(tmp_path, geo):
    hk, dk, hv, dv = GEOS[geo]
    lay = _layout(hk, dk, cap=1024, hv=hv, dv=dv)
    n = 3 * lay.granularity
    f = P_io.SpillFile(str(tmp_path), lay)
    k, v = _rand_runs(hk, n, dk, 1), _rand_runs(hv, n, dv, 2)
    f.write_runs(3, lay.granularity, n, k, v)
    k2, v2 = _empty_runs(hk, n, dk), _empty_runs(hv, n, dv)
    f.read_runs(3, lay.granularity, n, k2, v2)
    assert _same(k, k2) and _same(v, v2)
    assert list(tmp_path.iterdir()) == []          # anonymous
    f.close()
    f.close()                                      # idempotent


def test_unaligned_write_is_refused(tmp_path):
    lay = _layout(8, 128, cap=1024)
    f = P_io.SpillFile(str(tmp_path), lay)
    with pytest.raises(ValueError):
        f.write_runs(0, 3, 16, *_runs(8, 16, 128))           # start
    with pytest.raises(ValueError):
        f.write_runs(0, 0, 8, *_runs(8, 8, 128))             # length
    with pytest.raises(ValueError):
        f.write_runs(0, 1024, 16, *_runs(8, 16, 128))        # past the region
    k, v = _runs(8, 32, 128)
    with pytest.raises(ValueError):
        f.write_runs(0, 0, 16, k[:, 1:17], v[:, 1:17])       # unaligned host memory
    f.close()


def test_otmpfile_fallback_path(monkeypatch, tmp_path):
    monkeypatch.delattr(P_io.os, "O_TMPFILE")
    lay = _layout(8, 64, cap=1024)
    f = P_io.SpillFile(str(tmp_path), lay)
    assert list(tmp_path.iterdir()) == []
    k, v = _runs(8, 64, 64)
    f.write_runs(1, 0, 64, k, v)
    k2, v2 = _empty_runs(8, 64, 64), _empty_runs(8, 64, 64)
    f.read_runs(1, 0, 64, k2, v2)
    assert _same(k, k2) and _same(v, v2)
    assert list(tmp_path.iterdir()) == []
    f.close()


def test_region_slots_are_the_disk_charge(tmp_path):
    lay = _layout(8, 64, cap=1024)
    f = P_io.SpillFile(str(tmp_path), lay)
    assert f.allocated_bytes == 0
    f.write_runs(5, 0, 32, *_runs(8, 32, 64))
    assert f.allocated_bytes == lay.region_bytes
    f.write_runs(5, 64, 32, *_runs(8, 32, 64))               # same layer: same region
    assert f.allocated_bytes == lay.region_bytes
    f.write_runs(2, 0, 32, *_runs(8, 32, 64))
    assert f.allocated_bytes == 2 * lay.region_bytes
    f.close()
    assert f.allocated_bytes == 0


def test_copy_positions_to_is_an_independent_copy(tmp_path):
    lay = _layout(4, 96, cap=1024, hv=4, dv=64)
    n = 4 * lay.granularity
    src, dst = P_io.SpillFile(str(tmp_path), lay), P_io.SpillFile(str(tmp_path), lay)
    k, v = _rand_runs(4, n, 96, 1), _rand_runs(4, n, 64, 2)
    src.write_runs(6, 0, n, k, v)
    src.copy_positions_to(dst, 6, n)
    k2, v2 = _empty_runs(4, n, 96), _empty_runs(4, n, 64)
    dst.read_runs(6, 0, n, k2, v2)
    assert _same(k, k2) and _same(v, v2)
    dst.write_runs(6, 0, n, *(_rand_runs(4, n, 96, 7), _rand_runs(4, n, 64, 8)))
    src.read_runs(6, 0, n, k2, v2)                           # owner untouched
    assert _same(k, k2) and _same(v, v2)
    src.close()
    dst.close()


_WRITE_64MIB_THEN_SLEEP = r"""
import os, sys, time
sys.path.insert(0, {repo!r})
import torch
from vaayu.kv_spill import io as P_io
from vaayu.kv_spill.plan import flush_granularity
hk, dk = 8, 128
n = 64 * 1024 ** 2 // (2 * hk * dk * 2)       # K + V of one layer = 64 MiB
lay = P_io.SpillLayout(heads_k=hk, dim_k=dk, heads_v=hk, dim_v=dk, elem_bytes=2,
                       cap_positions=n, granularity=flush_granularity((dk * 2, dk * 2)),
                       dtype=torch.bfloat16)
f = P_io.SpillFile({d!r}, lay)
k = P_io.aligned_host_buffer(hk * n * dk * 2, pin=False).view(torch.bfloat16).view(hk, n, dk)
k.fill_(1.0)
f.write_runs(0, 0, n, k, k)
print("WROTE", os.getpid(), f._fd, flush=True)
time.sleep(600)
"""


def _wait_for_marker(child, timeout=120.0):
    """The child's WROTE line, read on a thread so a hung child cannot hang the test."""
    lines = queue.Queue()
    threading.Thread(target=lambda: [lines.put(l) for l in child.stdout] + [lines.put("")],
                     daemon=True).start()
    deadline = time.monotonic() + timeout
    while True:
        try:
            line = lines.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            raise AssertionError("child did not report its writes in time") from None
        if not line:
            raise AssertionError(f"child exited before writing (rc={child.wait()})")
        if line.startswith("WROTE"):
            return line.split()


def test_sigkilled_child_leaves_no_spill_bytes(tmp_path):          # Review Focus 1
    before = shutil.disk_usage(tmp_path).used
    child = subprocess.Popen(
        [sys.executable, "-c", _WRITE_64MIB_THEN_SLEEP.format(repo=REPO, d=str(tmp_path))],
        stdout=subprocess.PIPE, text=True, cwd=REPO)
    try:
        _, pid, fd = _wait_for_marker(child)
        # The bytes really are on disk, in a file with no name.
        st = os.stat(f"/proc/{pid}/fd/{fd}")
        assert st.st_nlink == 0 and st.st_blocks * 512 >= 64 * MIB
        assert list(tmp_path.iterdir()) == []
    finally:
        os.kill(child.pid, signal.SIGKILL)
        child.wait()
    assert list(tmp_path.iterdir()) == []
    deadline = time.monotonic() + 30
    while shutil.disk_usage(tmp_path).used - before >= 8 * MIB and time.monotonic() < deadline:
        time.sleep(0.1)                  # the filesystem's free count can lag the close
    assert shutil.disk_usage(tmp_path).used - before < 8 * MIB


@pytest.mark.parametrize("geo", ["llama-70b-like", "mixed-kv-like"])
def test_a_spill_dir_removed_while_running_is_recreated(tmp_path, geo):
    """Final review m5: a cache cleaner emptying ~/.cache under a running server
    made every later spill file fail with a bare FileNotFoundError until restart.
    The directory is re-created (private, as the gate makes it) and the open
    retried once."""
    hk, dk, hv, dv = GEOS[geo]
    lay = _layout(hk, dk, cap=1024, hv=hv, dv=dv)
    d = tmp_path / "vaayu" / "kv-spill"
    d.mkdir(parents=True)
    first = P_io.SpillFile(str(d), lay)
    shutil.rmtree(tmp_path / "vaayu")
    f = P_io.SpillFile(str(d), lay)
    try:
        assert d.is_dir() and d.stat().st_mode & 0o777 == 0o700
        n = lay.granularity
        k, v = _rand_runs(hk, n, dk, 3), _rand_runs(hv, n, dv, 4)
        f.write_runs(0, 0, n, k, v)
        k2, v2 = _empty_runs(hk, n, dk), _empty_runs(hv, n, dv)
        f.read_runs(0, 0, n, k2, v2)
        assert _same(k, k2) and _same(v, v2) and list(d.iterdir()) == []
    finally:
        f.close()
        first.close()


def test_a_spill_dir_that_cannot_be_recreated_names_the_knob(tmp_path):
    lay = _layout(8, 64, cap=1024)
    parent = tmp_path / "ro"
    parent.mkdir()
    d = parent / "kv-spill"
    d.mkdir()
    d.rmdir()
    parent.chmod(0o500)                  # the directory is gone and cannot come back
    try:
        with pytest.raises(OSError) as e:
            P_io.SpillFile(str(d), lay)
    finally:
        parent.chmod(0o700)
    assert "KV_SPILL_DIR" in str(e.value) and str(d) in str(e.value), str(e.value)
    assert e.value.errno == errno.EACCES


class _FakeCudart:
    """What _HostArena calls on torch.cuda.cudart(), with a chosen unregister result."""

    class cudaError:
        success = 0

    def __init__(self, unregister=0):
        self.unregister = unregister

    def cudaHostRegister(self, ptr, nbytes, flags):
        return 0

    def cudaHostUnregister(self, ptr):
        return self.unregister

    def cudaGetErrorString(self, err):
        return "invalid argument" if err == 1 else "no error"


def test_a_failed_unregister_keeps_the_ring_registered_and_its_pages(monkeypatch, capsys):
    """Final review m4: unpin() ignored cudaHostUnregister's return code, cleared
    `_registered` and dropped the pages anyway -- pages the driver may still map,
    and the next pin() would fail with 'already registered'. Now it warns with the
    code, stays registered and keeps the pages; a later unpin that succeeds drops
    them. No GPU: the CUDA runtime is a fake."""
    fake, cleared = _FakeCudart(unregister=1), []
    monkeypatch.setattr(torch.cuda, "cudart", lambda: fake)
    monkeypatch.setattr(P_io, "_clear_cuda_last_error", lambda: cleared.append(1))
    arena = P_io._HostArena([2 * P.IO_ALIGN, P.IO_ALIGN], cuda=True)
    arena.tensor.fill_(7)                # resident pages with data in them
    arena.pin()
    capsys.readouterr()
    arena.unpin()
    out = capsys.readouterr().out
    assert arena._registered, "a failed unregister cleared the registration"
    assert int(arena.tensor.min()) == 7, "pages the driver may still map were dropped"
    assert "WARNING" in out and "cudaHostUnregister" in out and "code 1" in out, out
    assert "invalid argument" in out and str(arena.nbytes) in out and cleared == [1]
    fake.unregister = 0
    arena.unpin()
    assert not arena._registered and int(arena.tensor.max()) == 0
    assert "WARNING" not in capsys.readouterr().out
    arena.release()


# --- SpillIO -----------------------------------------------------------------

@pytest.mark.parametrize("geo", GEOS)
def test_host_ring_and_landing_bytes_match_the_plan(make_io, geo):
    io, plan = make_io(geo)
    kvL = plan.kv_layer_bytes_per_token
    assert plan.region_positions != plan.cap_positions       # the rounding is exercised
    # The planner charges exactly host_ring_bytes() against RAM.
    assert io.host_bytes == plan.host_ring_bytes()
    assert io.landing_bytes == P.N_LANDING * plan.region_positions * kvL
    assert io.write_slot_positions % plan.granularity == 0
    assert io.write_slot_positions * kvL <= (plan.chunk + plan.granularity) * kvL
    assert _layout_of(plan, geo).cap_positions == plan.region_positions


def test_bind_layout_rejects_a_mismatched_plan(make_io):
    io, plan = make_io("llama-70b-like", bind=False)
    wrong = _layout_of(_plan("llama-1b-like"), "llama-1b-like")
    with pytest.raises(RuntimeError) as e:
        io.bind_layout(wrong)
    assert str(plan.kv_layer_bytes_per_token) in str(e.value)
    assert str(wrong.bytes_per_position) in str(e.value)
    with pytest.raises(RuntimeError):
        io.new_file()                                        # nothing bound yet
    io.bind_layout(_layout_of(plan, "llama-70b-like"))
    io.bind_layout(_layout_of(plan, "llama-70b-like"))       # same layout again: fine


def test_spill_io_cpu_reads_land_in_layer_order(make_io):
    geo = "llama-1b-like"
    io, plan = make_io(geo)
    f = io.new_file()
    cap = plan.region_positions
    refs = {L: _ref_kv(geo, cap, L) for L in (2, 5, 7)}
    n = 5 * plan.granularity
    for L in refs:
        _write_span(io, f, L, refs[L], 0, n)
    _forward(io, f, [(2, n), (5, n), (7, n)], refs)
    io.begin_reads(f, [(2, n)])
    k, v = io.acquire(2)                                     # full-capacity views
    assert tuple(k.shape) == tuple(refs[2][0].shape) == (1, GEOS[geo][0], cap, GEOS[geo][1])
    assert tuple(v.shape) == tuple(refs[2][1].shape)
    io.release(2)
    io.end_forward()


@pytest.mark.parametrize("geo", GEOS)
def test_spill_io_cpu_window_wraps_over_many_layers_and_forwards(make_io, geo):
    """More layers than read slots and landing buffers, several forwards, the
    history growing between them (writes interleaved with acquires)."""
    io, plan = make_io(geo)
    f = io.new_file()
    G, cap = plan.granularity, plan.region_positions
    layers = list(range(0, 2 * P.READ_WINDOW + 2))
    refs = {L: _ref_kv(geo, cap, L) for L in layers}
    done = 0
    for n in (2 * G, 2 * G, 7 * G, 7 * G, 12 * G):
        io.begin_reads(f, [(L, done) for L in layers])
        for L in layers:
            kl, vl = io.acquire(L)
            assert _same(kl[:, :, :done], refs[L][0][:, :, :done])
            assert _same(vl[:, :, :done], refs[L][1][:, :, :done])
            if n > done:                       # the forward appends, as the cache will
                kl[:, :, done:n] = refs[L][0][:, :, done:n]
                vl[:, :, done:n] = refs[L][1][:, :, done:n]
                _write_span(io, f, L, (kl, vl), done, n)
            io.release(L)
        io.end_forward()
        done = max(done, n)


def test_read_waits_for_an_in_flight_write(make_io, monkeypatch):     # spec §6.5
    geo = "llama-70b-like"
    io, plan = make_io(geo)
    f = io.new_file()
    G = plan.granularity
    ref = _ref_kv(geo, plan.region_positions, 4)
    _slow_writes(monkeypatch)
    _write_span(io, f, 4, ref, 0, 4 * G)
    _forward(io, f, [(4, 4 * G)], {4: ref})       # begins at once, writes still in flight


def test_read_sync_returns_exactly_n_positions_and_waits_for_writes(make_io, monkeypatch):
    geo = "mixed-kv-like"
    io, plan = make_io(geo)
    f = io.new_file()
    G = plan.granularity
    ref = _ref_kv(geo, plan.region_positions, 3)
    _slow_writes(monkeypatch)
    _write_span(io, f, 3, ref, 0, 3 * G)
    for start, n in ((G, 5), (G, G), (0, 2 * G + 1), (2 * G, 0)):
        k, v = io.read_sync(f, 3, start, n)
        assert tuple(k.shape) == (1, 4, n, 96) and tuple(v.shape) == (1, 4, n, 64)
        assert _same(k, ref[0][:, :, start:start + n])
        assert _same(v, ref[1][:, :, start:start + n])
    with pytest.raises(ValueError):
        io.read_sync(f, 3, 1, 4)                              # unaligned start


def test_copy_positions_to_waits_for_queued_writes(make_io, monkeypatch):
    geo = "llama-70b-like"
    io, plan = make_io(geo)
    src, dst = io.new_file(), io.new_file()
    n, kvL = 3 * plan.granularity, plan.kv_layer_bytes_per_token
    ref = _ref_kv(geo, plan.region_positions, 2)
    _slow_writes(monkeypatch)
    _write_span(io, src, 2, ref, 0, n)
    src.copy_positions_to(dst, 2, n)                         # writes still queued
    k, v = io.read_sync(dst, 2, 0, n)
    assert _same(k, ref[0][:, :, :n]) and _same(v, ref[1][:, :, :n])
    assert io.counters.write_bytes == 2 * n * kvL            # the copy is counted too


def test_end_forward_mid_forward_then_the_next_forward_is_correct(make_io):
    geo = "llama-1b-like"
    io, plan = make_io(geo)
    f = io.new_file()
    n = 4 * plan.granularity
    layers = list(range(2 * P.READ_WINDOW + 1))
    refs = {L: _ref_kv(geo, plan.region_positions, L) for L in layers}
    for L in layers:
        _write_span(io, f, L, refs[L], 0, n)
    reads = [(L, n) for L in layers]
    for stop_after in (0, 1, 3, len(layers) - 1):
        io.begin_reads(f, reads)
        for L in layers[:stop_after]:
            io.acquire(L)
            io.release(L)
        if stop_after:
            io.acquire(layers[stop_after])     # abort while holding a buffer
        io.end_forward()
        _forward(io, f, reads, refs)
    io.begin_reads(f, reads)                    # a forward never ended explicitly
    _forward(io, f, reads, refs)


def test_end_forward_waits_for_a_read_in_flight(make_io, monkeypatch):
    """After end_forward returns no preadv is running, so none can land in a
    ring slot once the next forward has started."""
    geo = "llama-1b-like"
    io, plan = make_io(geo)
    f = io.new_file()
    n = 2 * plan.granularity
    for L in range(3):
        _write_span(io, f, L, _ref_kv(geo, plan.region_positions, L), 0, n)
    io.drain_writes(f)
    active, started, lock = [0], threading.Event(), threading.Lock()
    real = P_io.os.preadv

    def slow(*a, **kw):
        with lock:
            active[0] += 1
        started.set()
        try:
            time.sleep(0.1)
            return real(*a, **kw)
        finally:
            with lock:
                active[0] -= 1

    monkeypatch.setattr(P_io.os, "preadv", slow)
    io.begin_reads(f, [(L, n) for L in range(3)])
    assert started.wait(5)
    io.end_forward()
    assert active[0] == 0


def test_slot_claims_follow_position_order(make_io, monkeypatch):
    """A reader woken late from its slot wait must not lose the slot to a
    reader holding a later position. Review repro: reader 0 slow to re-take the
    lock after a slot-wait wakeup let reader 1 claim pos p's slot ahead of
    pos p - READ_WINDOW, and acquire then waited for ever."""
    src, first = inspect.getsourcelines(P_io.SpillIO._reader)
    job_wait = next(first + i + 1 for i, line in enumerate(src) if "while not self._jobs" in line)

    class SlowWake(threading.Condition):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            restore = self._acquire_restore

            def slow(state):
                fr = sys._getframe(2)               # slow -> Condition.wait -> its caller
                if (threading.current_thread().name.endswith("read-0")
                        and fr.f_code.co_name == "_reader" and fr.f_lineno != job_wait):
                    time.sleep(0.01)                # an OS scheduling delay
                return restore(state)
            self._acquire_restore = slow

    monkeypatch.setattr(P_io.threading, "Condition", SlowWake)
    geo = "llama-1b-like"
    io, plan = make_io(geo)                         # its locks are SlowWake now
    f = io.new_file()
    G, layers = plan.granularity, list(range(6 * P.READ_WINDOW))
    refs = {L: _ref_kv(geo, plan.region_positions, L) for L in layers}
    for L in layers:
        _write_span(io, f, L, refs[L], 0, G)
    io.drain_writes(f)
    done, failure = threading.Event(), []

    def forward():
        try:
            _forward(io, f, [(L, G) for L in layers], refs, between=lambda: time.sleep(0.002))
        except BaseException as e:                  # surfaced below
            failure.append(e)
        done.set()

    threading.Thread(target=forward, daemon=True).start()
    assert done.wait(30), (f"forward stuck: next_acquire {io._next_acquire}, "
                           f"slot_pos {io._slot_pos}, slot_state {io._slot_state}")
    assert not failure, failure


def test_acquire_out_of_order_is_refused(make_io):
    geo = "llama-1b-like"
    io, plan = make_io(geo)
    f = io.new_file()
    n = plan.granularity
    for L in (1, 2):
        _write_span(io, f, L, _ref_kv(geo, plan.region_positions, L), 0, n)
    io.begin_reads(f, [(1, n), (2, n)])
    with pytest.raises(RuntimeError):
        io.acquire(2)
    io.end_forward()
    with pytest.raises(ValueError):
        io.begin_reads(f, [(2, n), (1, n)])                  # not ascending
    with pytest.raises(ValueError):
        io.begin_reads(f, [(1, n + 1)])                      # not a block multiple


def test_a_failed_write_surfaces_and_is_never_read_as_data(make_io, monkeypatch):
    geo = "llama-1b-like"
    io, plan = make_io(geo)
    f = io.new_file()
    n = plan.granularity
    ref = _ref_kv(geo, plan.region_positions, 0)

    def full(*a, **kw):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(P_io.os, "pwritev", full)
    _write_span(io, f, 0, ref, 0, n)
    with pytest.raises(OSError):
        io.drain_writes(f, 0)
    io.begin_reads(f, [(0, n)])
    with pytest.raises(OSError):
        io.acquire(0)
    io.end_forward()
    monkeypatch.undo()
    g = io.new_file()                                        # a new file is unaffected
    _write_span(io, g, 0, ref, 0, n)
    _forward(io, g, [(0, n)], {0: ref})


def test_a_stored_failure_keeps_no_caller_frame_alive(make_io, monkeypatch):
    """The server freezes gc after load: an error stored on a long-lived object
    must not collect the frames (and KV) of every caller it was raised into."""
    geo = "llama-1b-like"
    io, plan = make_io(geo)
    f = io.new_file()
    G = plan.granularity

    def full(*a, **kw):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(P_io.os, "pwritev", full)
    ref = _ref_kv(geo, plan.region_positions, 0)
    _write_span(io, f, 0, ref, 0, G)
    io.begin_reads(f, [(0, G)])

    def caller(call):
        kv = torch.zeros(1024)                      # stands for a request's KV
        alive = weakref.ref(kv)
        with pytest.raises(OSError) as e:
            call()
        assert e.value.errno == errno.ENOSPC
        return alive

    for call in (lambda: io.drain_writes(f, 0),                          # stored on the file
                 lambda: io.submit_write(f, 0, 0, ref[0][:, :, :G], ref[1][:, :, :G]),
                 lambda: io.acquire(0)):                                 # stored by a reader
        alive = caller(call)
        gc.collect()
        assert alive() is None
    io.end_forward()


@pytest.mark.parametrize("geo,layers,device", [("llama-70b-like", 80, "cpu"),
                                               ("llama-1b-like", 16, "cpu"),
                                               ("llama-70b-like", 80, "cuda")])
def test_a_decode_flush_never_waits_for_the_writer(make_io, monkeypatch, geo, layers, device):
    """At decode every spilled layer's tail fills a block on the same token.
    That whole flush fits the write area, so the caller never waits for the
    drive (spec §6.5: no host sync on the decode path)."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA")
    io, plan = make_io(geo, device=device, chunk=512)
    f = io.new_file()
    G, kvL = plan.granularity, plan.kv_layer_bytes_per_token
    assert layers * G * kvL <= P.WRITE_SLOTS * (plan.chunk + G) * kvL   # 5 MiB / 1 MiB
    hk, dk, hv, dv = GEOS[geo]
    blocks = {L: (_rand_runs(hk, G, dk, 2 * L).unsqueeze(0).to(device),
                  _rand_runs(hv, G, dv, 2 * L + 1).unsqueeze(0).to(device)) for L in range(layers)}
    drive = threading.Event()
    real = P_io.os.pwritev

    def held(*a, **kw):                             # the first write sits behind the drive
        if not drive.wait(2.0):
            drive.set()
        return real(*a, **kw)

    monkeypatch.setattr(P_io.os, "pwritev", held)
    start = 5 * G
    t0 = time.perf_counter()
    for L in range(layers):
        io.submit_write(f, L, start, *blocks[L])
    took = time.perf_counter() - t0
    drive.set()
    io.drain_writes(f)
    assert took < 0.25, f"the flush waited {took:.3f} s for the writer (held 2 s)"
    assert io.counters.write_wait_s == 0.0
    for L in range(layers):
        k, v = io.read_sync(f, L, start, G)
        assert _same(k, blocks[L][0]) and _same(v, blocks[L][1]), L


def test_write_area_is_reused_only_after_its_pwrite(make_io, monkeypatch):
    """Three write areas' worth of writes while the writer is held: the caller
    must wait for space (counted), and no write's bytes are reused before
    they reach the file."""
    geo = "llama-1b-like"
    io, plan = make_io(geo)
    f = io.new_file()
    G, kvL = plan.granularity, plan.kv_layer_bytes_per_token
    per_area = P.WRITE_SLOTS * (plan.chunk + G) * kvL // (G * kvL)
    hk, dk, hv, dv = GEOS[geo]
    spans = [(L, j * G) for L in range(6) for j in range(-(-3 * per_area // 6))]
    blocks = {sp: (_rand_runs(hk, G, dk, 2 * i).unsqueeze(0),
                   _rand_runs(hv, G, dv, 2 * i + 1).unsqueeze(0)) for i, sp in enumerate(spans)}
    drive = threading.Event()
    real = P_io.os.pwritev

    def held(*a, **kw):
        drive.wait(5.0)
        return real(*a, **kw)

    monkeypatch.setattr(P_io.os, "pwritev", held)
    threading.Timer(0.3, drive.set).start()
    for (L, start), (k, v) in blocks.items():
        io.submit_write(f, L, start, k, v)
    io.drain_writes(f)
    assert io.counters.write_wait_s >= 0.2              # it waited for the held writer
    for (L, start), (k, v) in blocks.items():
        k2, v2 = io.read_sync(f, L, start, G)
        assert _same(k2, k) and _same(v2, v), (L, start)


def test_counters_count_file_bytes_and_acquire_stalls(make_io, monkeypatch):
    geo = "llama-70b-like"
    io, plan = make_io(geo)
    f = io.new_file()
    G, kvL = plan.granularity, plan.kv_layer_bytes_per_token
    refs = {L: _ref_kv(geo, plan.region_positions, L) for L in (0, 1)}
    for L in refs:
        _write_span(io, f, L, refs[L], 0, 6 * G)
    io.drain_writes(f)
    assert io.counters.write_bytes == 2 * 6 * G * kvL
    real = P_io.os.preadv
    monkeypatch.setattr(P_io.os, "preadv",
                        lambda *a, **kw: (time.sleep(0.01), real(*a, **kw))[1])
    _forward(io, f, [(0, 6 * G), (1, 4 * G)], refs)
    assert io.counters.read_bytes == (6 + 4) * G * kvL
    assert io.counters.stall_s > 0.0
    io.read_sync(f, 0, 0, 3)                                 # reads one whole block
    assert io.counters.read_bytes == (6 + 4 + 1) * G * kvL


def test_disk_used_bytes_sums_the_live_files(make_io):
    geo = "llama-1b-like"
    io, plan = make_io(geo)
    a, b = io.new_file(), io.new_file()
    region = _layout_of(plan, geo).region_bytes
    ref = _ref_kv(geo, plan.region_positions, 0)
    assert io.disk_used_bytes() == 0
    _write_span(io, a, 0, ref, 0, plan.granularity)
    _write_span(io, a, 3, ref, 0, plan.granularity)
    _write_span(io, b, 0, ref, 0, plan.granularity)
    io.drain_writes(a)
    io.drain_writes(b)
    assert io.disk_used_bytes() == 3 * region
    a.close()
    assert io.disk_used_bytes() == region
    assert io.disk_budget_bytes == 1 << 30


# --- the lazy host ring (Task 11a) -----------------------------------------------
# The ring is mapped at load and page-locked only while a forward spills or reads:
# its RAM comes out of the RAM layer cache (on_hold) BEFORE it is pinned, and goes
# back (on_release) after it is unpinned and its pages dropped.

_PAGE = os.sysconf("SC_PAGE_SIZE")


def resident_bytes(addr, nbytes):
    """Bytes of [addr, addr + nbytes) resident in RAM, page by page, from
    /proc/self/pagemap's present bit (readable unprivileged). Exact for the range
    itself, where smaps would report a VMA the kernel may have merged with a
    neighbouring anonymous mapping."""
    first, last = addr // _PAGE, (addr + nbytes - 1) // _PAGE
    with open("/proc/self/pagemap", "rb") as fh:
        fh.seek(first * 8)
        raw = fh.read((last - first + 1) * 8)
    return sum(1 for (e,) in struct.iter_unpack("<Q", raw) if e >> 63 & 1) * _PAGE


def _arena_resident(io):
    return resident_bytes(io._arena.tensor.data_ptr(), io.host_bytes)


def _spy_callbacks(io, calls, hold_note=None, release_note=None):
    def on_hold(n):
        calls.append(("on_hold", n))
        return hold_note

    def on_release(n):
        calls.append(("on_release", n))
        return release_note
    io.on_hold, io.on_release = on_hold, on_release


_HELD_LINE = re.compile(r"\[Vaayu-Spill\] host ring held: (\d+\.\d\d) GB pinned in "
                        r"(\d+\.\d) ms \(RAM layer cache lend (\d+\.\d) ms\)(.*)")
_RELEASED_LINE = re.compile(r"\[Vaayu-Spill\] host ring released in (\d+\.\d) ms(.*)")


def test_the_host_ring_is_mapped_at_load_and_costs_no_ram_until_held(make_io):
    io, plan = make_io("llama-70b-like")
    assert io.host_bytes == plan.host_ring_bytes()
    assert not io.host_held
    assert _arena_resident(io) == 0                    # mapped, never touched


def test_hold_host_lends_the_ram_before_it_pins_and_is_idempotent(make_io, monkeypatch,
                                                                 capsys):
    io, _ = make_io()
    calls = []
    _spy_callbacks(io, calls, hold_note="RAM layer cache gave back 1 layer(s) (0.48 GB), "
                                        "budget 16.40 -> 15.93 GB")
    real_pin, real_lend = io._arena.pin, io.on_hold
    LEND_S = 0.05                                         # a lend this slow shows in the line

    def pin():
        calls.append(("pin",))
        real_pin()

    def slow_lend(nbytes):
        time.sleep(LEND_S)
        return real_lend(nbytes)
    monkeypatch.setattr(io._arena, "pin", pin)
    io.on_hold = slow_lend
    io.hold_host()
    assert calls == [("on_hold", io.host_bytes), ("pin",)]
    assert io.host_held
    io.hold_host()
    assert calls == [("on_hold", io.host_bytes), ("pin",)]       # held once
    (line,) = capsys.readouterr().out.splitlines()
    m = _HELD_LINE.fullmatch(line)
    assert m, line
    assert m.group(1) == f"{io.host_bytes / 1e9:.2f}"
    # The lend (on_hold) is timed on its own, not folded into the pin's figure.
    assert float(m.group(3)) >= LEND_S * 1e3 > float(m.group(2)), line
    assert m.group(4) == ("; RAM layer cache gave back 1 layer(s) (0.48 GB), "
                          "budget 16.40 -> 15.93 GB")


def test_submit_write_and_begin_reads_hold_the_ring_on_use(make_io, capsys):
    """Hold on use: no path can touch a ring that is not page-locked. A forward
    with nothing to read holds nothing; a release drops the ring's bytes, and the
    next forward reads its layer back from the file, not from the ring."""
    geo = "llama-1b-like"
    io, plan = make_io(geo)
    calls = []
    _spy_callbacks(io, calls)
    f = io.new_file()
    G = plan.granularity
    ref = _ref_kv(geo, plan.region_positions, 3)
    io.begin_reads(f, [])
    io.end_forward()
    assert not io.host_held and calls == []
    _write_span(io, f, 3, ref, 0, 4 * G)
    assert io.host_held and calls == [("on_hold", io.host_bytes)]
    io.release_host()
    assert not io.host_held and calls[-1] == ("on_release", io.host_bytes)
    assert _arena_resident(io) == 0
    _forward(io, f, [(3, 4 * G)], {3: ref})
    assert io.host_held and calls[-1] == ("on_hold", io.host_bytes)
    io.release_host()
    io.release_host()                                     # idempotent
    assert [c[0] for c in calls] == ["on_hold", "on_release", "on_hold", "on_release"]
    out = capsys.readouterr().out.splitlines()
    assert [bool(_HELD_LINE.fullmatch(ln)) for ln in out] == [True, False, True, False]
    assert all(_RELEASED_LINE.fullmatch(ln) for ln in out[1::2])
    assert _RELEASED_LINE.fullmatch(out[1]).group(2) == ""      # the default callbacks say nothing


def test_release_host_waits_for_a_queued_write_then_gives_the_ram_back(make_io,
                                                                      monkeypatch):
    """The write area is dropped (MADV_DONTNEED zeroes it) only after every queued
    write has reached the file: a release that did not wait writes zeros."""
    geo = "llama-70b-like"
    io, plan = make_io(geo)
    order = []
    _spy_callbacks(io, order)
    real_unpin = io._arena.unpin

    def unpin():
        order.append(("unpin", len(io._wjobs), len(io._wlive)))
        real_unpin()
    monkeypatch.setattr(io._arena, "unpin", unpin)
    f = io.new_file()
    G = plan.granularity
    ref = _ref_kv(geo, plan.region_positions, 2)
    gate = threading.Event()
    real = P_io.os.pwritev

    def held(*a, **kw):
        assert gate.wait(5.0)
        return real(*a, **kw)
    monkeypatch.setattr(P_io.os, "pwritev", held)
    _write_span(io, f, 2, ref, 0, 3 * G)
    timer = threading.Timer(0.3, gate.set)
    timer.start()
    t0 = time.perf_counter()
    io.release_host()
    waited = time.perf_counter() - t0
    timer.join()
    assert waited >= 0.2, "release_host did not wait for the held writer"
    assert order == [("on_hold", io.host_bytes), ("unpin", 0, 0),
                     ("on_release", io.host_bytes)]
    monkeypatch.undo()
    k, v = io.read_sync(f, 2, 0, 3 * G)
    assert _same(k, ref[0][:, :, :3 * G]) and _same(v, ref[1][:, :, :3 * G])


def test_release_host_ends_a_forward_still_in_progress(make_io, monkeypatch):
    """Never unpinned under a reader: the forward is ended first, its readers out."""
    geo = "llama-1b-like"
    io, plan = make_io(geo)
    f = io.new_file()
    G = plan.granularity
    layers = list(range(2 * P.READ_WINDOW))
    refs = {L: _ref_kv(geo, plan.region_positions, L) for L in layers}
    for L in layers:
        _write_span(io, f, L, refs[L], 0, 2 * G)
    io.drain_writes(f)
    real_unpin = io._arena.unpin
    seen = []

    def unpin():
        seen.append((io._live, io._inflight))
        real_unpin()
    monkeypatch.setattr(io._arena, "unpin", unpin)
    _slow_reads = P_io.os.preadv
    monkeypatch.setattr(P_io.os, "preadv",
                        lambda *a, **kw: (time.sleep(0.02), _slow_reads(*a, **kw))[1])
    io.begin_reads(f, [(L, 2 * G) for L in layers])
    io.acquire(layers[0])
    io.release_host()
    assert seen == [(None, 0)]
    assert not io.host_held


def test_a_failing_pin_gives_the_ram_back_and_raises_naming_the_knob(make_io, monkeypatch):
    """A pin failure surfaces at hold time, as the request's error: the RAM layer
    cache gets its budget back, nothing is held, and a write that needed the ring
    leaves no queued write behind (a stuck count would hang wait_writes)."""
    geo = "llama-1b-like"
    io, plan = make_io(geo)
    calls = []
    _spy_callbacks(io, calls)

    def boom():
        raise RuntimeError(f"KV spill: cudaHostRegister of {io.host_bytes} bytes failed "
                           f"(cudaError.memoryAllocation)")
    monkeypatch.setattr(io._arena, "pin", boom)
    with pytest.raises(P_io.SpillIOError) as e:
        io.hold_host()
    assert "KV_SPILL" in str(e.value) and str(io.host_bytes) in str(e.value)
    assert isinstance(e.value.__cause__, RuntimeError)
    assert calls == [("on_hold", io.host_bytes), ("on_release", io.host_bytes)]
    assert not io.host_held
    f = io.new_file()
    ref = _ref_kv(geo, plan.region_positions, 1)
    with pytest.raises(P_io.SpillIOError):
        _write_span(io, f, 1, ref, 0, plan.granularity)
    assert not any(f._pending.values()) and not io._wlive
    f.wait_writes()
    monkeypatch.undo()
    io.hold_host()                                       # a later hold tries again
    assert io.host_held


# --- CUDA ----------------------------------------------------------------------

def _rss_kib(field):
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    raise KeyError(field)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
@pytest.mark.parametrize("geo", ["llama-70b-like", "mixed-kv-like"])
def test_spill_io_cuda_landing_matches_written_bytes(make_io, geo):
    """Writes from device views, reads back via acquire, bitwise. The GPU is
    kept busy between acquire and release, so a landing buffer reused before
    its compute finished, or a ring slot refilled before its copy ran, shows
    up as wrong bytes."""
    io, plan = make_io(geo, device="cuda")
    f = io.new_file()
    G, cap = plan.granularity, plan.region_positions
    layers = list(range(2 * P.READ_WINDOW + 1))
    refs = {L: _ref_kv(geo, cap, L, device="cuda") for L in layers}
    n = cap - 2 * G
    for L in layers:
        _write_span(io, f, L, refs[L], 0, n)
    reads = [(L, n) for L in layers]
    for _ in range(3):
        _forward(io, f, reads, refs, between=lambda: torch.cuda._sleep(5_000_000))
        _forward_backlogged(io, f, reads, refs)
    torch.cuda.synchronize()


def _forward_backlogged(io, f, reads, refs):
    """The GPU is busy while the host enqueues the forward and nothing syncs
    until the end, so each landing copy is still running when the compute that
    reads it is reached: compute that does not wait reads stale bytes."""
    torch.cuda._sleep(50_000_000)
    io.begin_reads(f, reads)
    got = []
    for layer, n in reads:
        kl, vl = io.acquire(layer)
        got.append((layer, n, kl[:, :, :n].clone(), vl[:, :, :n].clone()))
        io.release(layer)
    io.end_forward()
    for layer, n, k, v in got:
        assert _same(k, refs[layer][0][:, :, :n]), f"layer {layer} K"
        assert _same(v, refs[layer][1][:, :, :n]), f"layer {layer} V"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_cuda_write_waits_for_the_kernel_that_produced_it(make_io):
    geo = "llama-1b-like"
    io, plan = make_io(geo, device="cuda")
    f = io.new_file()
    n = io.write_slot_positions
    ref = _ref_kv(geo, plan.region_positions, 9, device="cuda")
    for i in range(3):
        k, v = torch.zeros_like(ref[0]), torch.zeros_like(ref[1])
        torch.cuda._sleep(20_000_000)                        # the producer is slow
        k.copy_(ref[0])
        v.copy_(ref[1])
        io.submit_write(f, 9, i * n, k[:, :, i * n:(i + 1) * n], v[:, :, i * n:(i + 1) * n])
        k.zero_()                                            # reused right after, stream-ordered
        v.zero_()
    io.drain_writes(f, 9)
    got = io.read_sync(f, 9, 0, 3 * n)
    assert _same(got[0], ref[0][:, :, :3 * n]) and _same(got[1], ref[1][:, :, :3 * n])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_cuda_host_ring_is_page_locked_only_while_held_and_charged_exactly(make_io):
    """The caching host allocator charges a pinned request the next power of
    two; the ring must cost what the planner charges, so it must not use it.
    Task 11a: it costs that only while held -- nothing at load, nothing after
    a release (unregistered, its pages dropped), and it holds again."""
    torch.zeros(1, device="cuda")
    rss0 = _rss_kib("RssAnon") + _rss_kib("RssShmem")
    io, plan = make_io("llama-70b-like", device="cuda", max_seq_len=4500, chunk=512)

    def grew():
        return (_rss_kib("RssAnon") + _rss_kib("RssShmem") - rss0) * 1024
    pow2 = sum(1 << (b.numel() - 1).bit_length() for b in io._arena.buffers)
    assert io.host_bytes > 16 * MIB and pow2 > io.host_bytes + 32 * MIB   # discriminating
    assert grew() <= 4 * MIB and _arena_resident(io) == 0                 # not at load
    assert not io._arena.tensor.is_pinned() and not io.host_held
    for _ in range(2):
        io.hold_host()
        assert 0.9 * io.host_bytes <= grew() <= io.host_bytes + 4 * MIB   # registered = resident
        assert _arena_resident(io) == io.host_bytes
        assert io._arena.tensor.is_pinned()
        io.release_host()
        assert grew() <= 4 * MIB and _arena_resident(io) == 0
        assert not io._arena.tensor.is_pinned()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")
def test_cuda_a_real_pin_failure_raises_once_and_leaves_cuda_clean(make_io):
    """A REAL cudaHostRegister failure at hold time (the range is registered
    already, so the hold's register fails): SpillIOError naming the knob, the RAM
    back, and the CUDA runtime's last error cleared. torch.cuda.cudart() returns
    the error but leaves it set, and torch's next kernel-launch check raises it
    from an unrelated op (measured 2026-12-24: a multiply raised 'part or all of
    the requested memory range is already mapped')."""
    io, _ = make_io("llama-1b-like", device="cuda")
    calls = []
    _spy_callbacks(io, calls)
    cudart = torch.cuda.cudart()
    ptr = io._arena.tensor.data_ptr()
    assert cudart.cudaHostRegister(ptr, io.host_bytes, 0) == cudart.cudaError.success
    try:
        with pytest.raises(P_io.SpillIOError, match="KV_SPILL") as exc:
            io.hold_host()
        # The runtime's text, not torch's enum name: 712 is not in that enum
        # ('cudaError.???' before).
        assert "already mapped, code 712)" in str(exc.value), str(exc.value)
        x = torch.ones(1000, device="cuda") * 3            # raised the stale error before
        torch.cuda.synchronize()
        assert float(x.sum()) == 3000.0
    finally:
        assert cudart.cudaHostUnregister(ptr) == cudart.cudaError.success
    assert calls == [("on_hold", io.host_bytes), ("on_release", io.host_bytes)]
    assert not io.host_held and _arena_resident(io) == 0
    io.hold_host()
    assert io.host_held and io._arena.tensor.is_pinned()
    io.release_host()


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                                         reason="CUDA"))])
@pytest.mark.parametrize("where", ["landing buffer", "second thread start"])
def test_a_half_built_spill_io_releases_what_it_built(tmp_path, monkeypatch, device, where):
    """R28a: since R26 a default-window load keeps running when SpillIO fails, so a
    constructor that fails after the host arena exists must unregister and unmap it
    and stop any thread it started -- and re-raise the ORIGINAL exception."""
    arenas, started = [], []

    class Recording(P_io._HostArena):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            arenas.append(self)
    monkeypatch.setattr(P_io, "_HostArena", Recording)
    boom = RuntimeError("injected failure")
    if where == "landing buffer":
        real_empty = torch.empty

        def empty(*a, **kw):
            if "device" in kw:
                raise boom
            return real_empty(*a, **kw)
        monkeypatch.setattr(torch, "empty", empty)
    else:
        real_start = threading.Thread.start

        def start(self):
            if started:
                raise boom
            real_start(self)
            started.append(self)
        monkeypatch.setattr(threading.Thread, "start", start)
    with pytest.raises(RuntimeError) as exc:
        P_io.SpillIO(device=device, plan=_plan("llama-1b-like"), directory=str(tmp_path),
                     disk_budget_bytes=1 << 30)
    assert exc.value is boom
    (arena,) = arenas
    assert arena._registered is False                 # since Task 11a never pinned at load
    assert arena._map.closed and arena.buffers == []
    assert bool(started) == (where == "second thread start")
    assert not any(t.is_alive() for t in started)
