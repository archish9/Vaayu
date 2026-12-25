"""KV spill I/O: the anonymous O_DIRECT spill file, and the per-model engine
that streams spilled layers' KV between that file and the GPU.

File layout (one region per layer, assigned on the layer's first write),
head-major: ``[K heads][cap][dim_k]`` then ``[V heads][cap][dim_v]``. `cap` is a
multiple of the flush granularity, so every offset and length is a multiple of
IO_ALIGN, and positions ``[0, n)`` are ``heads_k + heads_v`` contiguous runs.
Every size comes from the live K/V tensors (`layout_for`), never from config.

Ordering protocol (spec §6.4/§6.5). Every CUDA operation (H2D into a landing
buffer, D2H into a write slot, event records, stream waits) is enqueued on the
CALLER's thread, inside begin_reads/acquire/release/submit_write/end_forward.
`cudaStreamWaitEvent` on an event not yet recorded is a silent no-op, so no
background thread ever enqueues CUDA work or waits on an event the caller has
yet to record.
* Readers (READER_THREADS) take layers in order into ring slots, at most
  READ_WINDOW ahead. Before a read: wait (host) until the slot's previous copy
  has been RECORDED, synchronize that copy's event, and wait until the file has
  no write in flight for that layer (§6.5). Then preadv, then mark the slot
  filled.
* The caller copies a filled slot into landing buffer ``pos % N_LANDING`` on a
  side stream: wait the buffer's free-event (recorded by `release` on the
  compute stream), one copy_ per head, record the buffer's ready-event and the
  slot's done-event. This happens in `acquire`, or earlier inside the previous
  `release`/`acquire` when the slot is already filled. `acquire` makes the
  current stream wait on the ready-event.
* Readers claim slot s in position order (pos, pos + READ_WINDOW, ...): a
  per-slot turn, so a reader woken late cannot lose its slot to a later one.
* `submit_write` carves the write's bytes out of the write area (an oldest-first
  ring; a decode flush of every spilled layer fits without waiting), copies
  the device views there on the current stream, records an event, then queues
  the job. The writer thread synchronizes that event, pwritev, frees the bytes.
* A stored failure is re-raised as a fresh SpillIOError from it, never as the
  stored instance, so no caller's frames attach to a long-lived object.
* The host ring (read slots + write area) is page-locked only while held
  (Task 11a): begin_reads and submit_write hold it on use; release_host waits
  out every write and slot copy before it unpins and drops the pages.
"""
from __future__ import annotations

import collections
import errno
import mmap
import os
import tempfile
import threading
import time
import weakref
from dataclasses import dataclass

import torch

from .plan import (IO_ALIGN, N_LANDING, READ_WINDOW, READER_THREADS, WRITE_SLOTS,
                   SpillPlan)

_COUNT_LOCK = threading.Lock()


def _round_up(x: int, m: int) -> int:
    return -(-x // m) * m


def _open_anonymous_once(directory: str) -> int:
    try:
        return os.open(directory, os.O_TMPFILE | os.O_RDWR | os.O_DIRECT, 0o600)
    except (AttributeError, OSError):          # AttributeError: no O_TMPFILE here
        fd, name = tempfile.mkstemp(dir=directory)
        try:
            return os.open(name, os.O_RDWR | os.O_DIRECT)
        finally:
            os.close(fd)
            os.unlink(name)


def open_anonymous(directory: str) -> int:
    """An O_DIRECT read/write fd on a file with no name in `directory`. A
    directory removed while the server runs (a cache cleaner emptying
    ~/.cache) is re-created, private as the gate makes it, and the open retried
    once; if that fails too, the error names KV_SPILL_DIR."""
    try:
        return _open_anonymous_once(directory)
    except FileNotFoundError:
        pass
    try:
        os.makedirs(directory, mode=0o700, exist_ok=True)
        return _open_anonymous_once(directory)
    except OSError as e:
        raise OSError(e.errno, f"KV spill: the spill directory {directory} is gone and "
                               f"could not be re-created and opened ({e}); point "
                               f"KV_SPILL_DIR at a writable directory on an SSD, or set "
                               f"KV_SPILL = False") from e


def aligned_host_buffer(nbytes: int, *, pin: bool) -> torch.Tensor:
    """A uint8 host tensor of `nbytes` with data_ptr() % IO_ALIGN == 0, cut out
    of an over-allocation. pin=True uses pin_memory=True, which torch's caching
    host allocator charges at the NEXT POWER OF TWO; SpillIO's ring does not use
    this for that reason (see _HostArena)."""
    raw = torch.empty(nbytes + IO_ALIGN - 1, dtype=torch.uint8, pin_memory=pin)
    off = -raw.data_ptr() % IO_ALIGN
    return raw[off:off + nbytes]


def _clear_cuda_last_error() -> None:
    """Clear the CUDA runtime's last error after a failed cudaHostRegister.
    torch.cuda.cudart() returns the error but leaves it set, and torch's next
    kernel-launch check raises it from an unrelated op (measured 2026-12-24: a
    multiply raised 'part or all of the requested memory range is already
    mapped'). cudaGetLastError of the runtime torch already loaded (RTLD_NOLOAD:
    never a second copy) reads and clears it; none is loaded under that name ->
    nothing to clear here."""
    import ctypes
    try:
        lib = ctypes.CDLL(f"libcudart.so.{torch.version.cuda.split('.')[0]}",
                          mode=os.RTLD_NOLOAD)
    except OSError:
        return
    lib.cudaGetLastError()


class _HostArena:
    """Anonymous page-aligned memory cut into IO_ALIGN-aligned buffers. It is
    mapped here and never touched, so it costs no RAM until used; `pin()`
    page-locks it with cudaHostRegister when `cuda`, `unpin()` unlocks it and
    drops its pages (MADV_DONTNEED), so it leaves RSS again while the mapping and
    every view of it stay valid (reading zeros). It costs exactly its size: torch's
    caching host allocator would charge each pinned buffer the next power of two
    (measured 2026-12-23, torch 2.11: a 134,287,359 B pin_memory request took
    ~254 MiB of RssShmem), while the planner charges host_ring_bytes() exactly."""

    def __init__(self, sizes: list[int], *, cuda: bool):
        offsets, total = [], 0
        for n in sizes:
            total = _round_up(total, IO_ALIGN)
            offsets.append(total)
            total += n
        self.nbytes = total
        self._cuda = cuda
        self._map = mmap.mmap(-1, total, flags=mmap.MAP_PRIVATE)   # anonymous, page-aligned
        self.tensor = torch.frombuffer(self._map, dtype=torch.uint8)
        assert self.tensor.data_ptr() % IO_ALIGN == 0
        self.buffers = [self.tensor[o:o + n] for o, n in zip(offsets, sizes)]
        self._registered = False

    def pin(self) -> None:
        """Page-lock (idempotent; no-op without CUDA). A failure drops whatever
        pages the attempt faulted in, then raises."""
        if self._registered or not self._cuda:
            return
        cudart = torch.cuda.cudart()
        err = cudart.cudaHostRegister(self.tensor.data_ptr(), self.nbytes, 0)
        if err != cudart.cudaError.success:
            _clear_cuda_last_error()
            self._map.madvise(mmap.MADV_DONTNEED)
            raise RuntimeError(f"KV spill: cudaHostRegister of {self.nbytes} bytes failed "
                               f"({cudart.cudaGetErrorString(err)}, code {int(err)})")
        self._registered = True

    def unpin(self) -> None:
        """Unlock, then drop every page (idempotent). If the unlock fails the
        range stays registered and its pages stay: dropping pages the driver may
        still map is never safe. A WARNING names the code; the next unpin tries
        again."""
        if self._registered:
            cudart = torch.cuda.cudart()
            err = cudart.cudaHostUnregister(self.tensor.data_ptr())
            if err != cudart.cudaError.success:
                _clear_cuda_last_error()
                print(f"[Vaayu-Spill] WARNING: cudaHostUnregister of the {self.nbytes}-byte "
                      f"host ring failed ({cudart.cudaGetErrorString(err)}, code {int(err)}); "
                      f"it stays page-locked and keeps its pages until a later release "
                      f"succeeds (usually a broken CUDA context: restart the server)")
                return
            self._registered = False
        self._map.madvise(mmap.MADV_DONTNEED)

    def release(self) -> None:
        """Unpin. The mapping itself goes when the last view of it does."""
        self.unpin()
        self.buffers = []


@dataclass(frozen=True)
class SpillLayout:
    heads_k: int
    dim_k: int
    heads_v: int
    dim_v: int
    elem_bytes: int
    cap_positions: int          # a multiple of granularity
    granularity: int
    dtype: torch.dtype

    def __post_init__(self):
        if self.elem_bytes != self.dtype.itemsize:
            raise ValueError(f"elem_bytes {self.elem_bytes} != {self.dtype} itemsize")
        g = self.granularity
        if (g <= 0 or self.cap_positions % g or (g * self.row_k) % IO_ALIGN
                or (g * self.row_v) % IO_ALIGN):
            raise ValueError(
                f"granularity {g} must make rows of {self.row_k} and {self.row_v} bytes "
                f"{IO_ALIGN}-aligned and divide cap_positions {self.cap_positions}")

    @property
    def row_k(self) -> int:
        return self.dim_k * self.elem_bytes

    @property
    def row_v(self) -> int:
        return self.dim_v * self.elem_bytes

    @property
    def bytes_per_position(self) -> int:
        return (self.heads_k * self.dim_k + self.heads_v * self.dim_v) * self.elem_bytes

    @property
    def region_bytes(self) -> int:
        return self.cap_positions * self.bytes_per_position


def layout_for(key_states: torch.Tensor, value_states: torch.Tensor, *,
               cap_positions: int, granularity: int) -> SpillLayout:
    """The layout of live ``[B, H, S, D]`` K/V tensors; B must be 1."""
    k, v = key_states, value_states
    if k.dim() != 4 or v.dim() != 4 or k.shape[0] != 1 or v.shape[0] != 1:
        raise ValueError(f"KV spill needs [1, H, S, D] K/V, got {tuple(k.shape)} / "
                         f"{tuple(v.shape)}")
    if k.dtype != v.dtype:
        raise ValueError(f"K and V dtypes differ ({k.dtype} / {v.dtype})")
    return SpillLayout(heads_k=k.shape[1], dim_k=k.shape[3], heads_v=v.shape[1],
                       dim_v=v.shape[3], elem_bytes=k.element_size(),
                       cap_positions=_round_up(cap_positions, granularity),
                       granularity=granularity, dtype=k.dtype)


def _packed_views(buf: torch.Tensor, lay: SpillLayout, n: int):
    """[heads_k, n, dim_k] and [heads_v, n, dim_v] views packed into a uint8 buffer."""
    kb = lay.heads_k * n * lay.row_k
    k = buf[:kb].view(lay.dtype).view(lay.heads_k, n, lay.dim_k)
    v = buf[kb:kb + lay.heads_v * n * lay.row_v].view(lay.dtype).view(lay.heads_v, n, lay.dim_v)
    return k, v


def _head_buffers(t: torch.Tensor, heads: int, n: int, dim: int, elem_bytes: int) -> list:
    """One buffer per head of a [heads, n, dim] host tensor, for preadv/pwritev."""
    if (t.device.type != "cpu" or tuple(t.shape) != (heads, n, dim)
            or t.element_size() != elem_bytes):
        raise ValueError(f"expected a host [{heads}, {n}, {dim}] tensor of {elem_bytes}-byte "
                         f"elements, got {t.device} {tuple(t.shape)} {t.dtype}")
    if n == 0:
        return []
    if t.stride(2) != 1 or t.stride(1) != dim or (t.stride(0) * elem_bytes) % IO_ALIGN \
            or t.data_ptr() % IO_ALIGN:
        raise ValueError("each head's [n, dim] must be contiguous and IO_ALIGN-aligned")
    arr = t.view(torch.uint8).numpy()
    return [arr[h] for h in range(heads)]


class SpillIOError(OSError):
    """A spill read or write failed (now or earlier). Raised fresh each time,
    from the stored original: re-raising the stored instance would chain every
    caller's frames (and the KV they hold) onto it, and the server freezes gc."""


def _fresh(stored: BaseException) -> SpillIOError:
    code = getattr(stored, "errno", None)
    msg = f"KV spill I/O failed: {stored!r}"
    return SpillIOError(code, msg) if code else SpillIOError(msg)


def _transfer(op, fd: int, buf, offset: int) -> None:
    """`op` (os.preadv or os.pwritev) over all of `buf`; OSError if it stops short."""
    mv = memoryview(buf).cast("B")
    done = 0
    while done < len(mv):
        got = op(fd, [mv[done:]], offset + done)
        if got <= 0:
            raise OSError(errno.EIO, f"short KV spill transfer at offset {offset + done}")
        done += got


@dataclass
class SpillCounters:
    read_bytes: int = 0
    write_bytes: int = 0
    stall_s: float = 0.0
    write_wait_s: float = 0.0       # host time blocked waiting for write-area space
    spilled_layers: int = 0


class SpillFile:
    """One cache's anonymous spill file. Thread-safe: SpillIO's reader and
    writer threads use it beside the caller."""

    def __init__(self, directory: str, layout: SpillLayout, *,
                 counters: SpillCounters | None = None):
        self.layout = layout
        self._fd = open_anonymous(directory)
        self._close_fd = weakref.finalize(self, os.close, self._fd)
        self._counters = counters
        self._cv = threading.Condition()
        self._regions: dict[int, int] = {}      # layer -> byte offset of its region
        self._pending: dict[int, int] = {}      # layer -> queued writes not yet on disk
        self._failed: BaseException | None = None
        self._busy = 0                          # calls inside the fd right now
        self._closed = False

    @property
    def allocated_bytes(self) -> int:
        with self._cv:
            return 0 if self._closed else len(self._regions) * self.layout.region_bytes

    @property
    def write_error(self) -> BaseException | None:
        """The first write to this file that failed, or None. Read-only: a
        caller about to close the file unread reports it (`release_spill`)."""
        with self._cv:
            return self._failed

    def _check_span(self, start: int, n: int) -> None:
        g, cap = self.layout.granularity, self.layout.cap_positions
        if start < 0 or n < 0 or start % g or n % g or start + n > cap:
            raise ValueError(f"KV spill span [{start}, {start + n}) must be multiples of "
                             f"{g} positions inside [0, {cap})")

    def _region(self, layer_idx: int, *, create: bool) -> int:
        """Byte offset of the layer's region; the caller holds _cv."""
        if self._closed:
            raise ValueError("KV spill file is closed")
        if self._failed is not None:
            raise _fresh(self._failed) from self._failed
        base = self._regions.get(layer_idx)
        if base is None:
            if not create:
                raise ValueError(f"layer {layer_idx} has nothing in this spill file")
            base = self._regions[layer_idx] = len(self._regions) * self.layout.region_bytes
        return base

    def _enter(self, layer_idx: int, *, create: bool) -> int:
        """The layer's region offset, counting one call inside the fd."""
        with self._cv:
            base = self._region(layer_idx, create=create)
            self._busy += 1
            return base

    def _exit(self) -> None:
        with self._cv:
            self._busy -= 1
            self._cv.notify_all()

    def _offsets(self, base: int, start: int) -> list[int]:
        lay = self.layout
        ks, vs = lay.cap_positions * lay.row_k, lay.cap_positions * lay.row_v
        vbase = base + lay.heads_k * ks
        return ([base + h * ks + start * lay.row_k for h in range(lay.heads_k)]
                + [vbase + h * vs + start * lay.row_v for h in range(lay.heads_v)])

    def _count(self, field: str, nbytes: int) -> None:
        if self._counters is not None and nbytes:
            with _COUNT_LOCK:
                setattr(self._counters, field, getattr(self._counters, field) + nbytes)

    def _runs(self, write: bool, layer_idx: int, start: int, n: int,
              k_host: torch.Tensor, v_host: torch.Tensor) -> None:
        self._check_span(start, n)
        lay = self.layout
        bufs = (_head_buffers(k_host, lay.heads_k, n, lay.dim_k, lay.elem_bytes)
                + _head_buffers(v_host, lay.heads_v, n, lay.dim_v, lay.elem_bytes))
        if n == 0:
            return
        base = self._enter(layer_idx, create=write)
        try:
            for off, buf in zip(self._offsets(base, start), bufs):
                _transfer(os.pwritev if write else os.preadv, self._fd, buf, off)
        finally:
            self._exit()
        self._count("write_bytes" if write else "read_bytes", n * lay.bytes_per_position)

    def write_runs(self, layer_idx: int, start: int, n: int,
                   k_host: torch.Tensor, v_host: torch.Tensor) -> None:
        """Write positions [start, start+n) from [heads, n, dim] host views."""
        self._runs(True, layer_idx, start, n, k_host, v_host)

    def read_runs(self, layer_idx: int, start: int, n: int,
                  k_host: torch.Tensor, v_host: torch.Tensor) -> None:
        """Read positions [start, start+n) into [heads, n, dim] host views."""
        self._runs(False, layer_idx, start, n, k_host, v_host)

    def copy_positions_to(self, dst: "SpillFile", layer_idx: int, n: int) -> None:
        """Copy positions [0, n) of a layer into `dst`, one head run at a time."""
        lay = self.layout
        if dst.layout != lay:
            raise ValueError("spill files have different layouts")
        self._check_span(0, n)
        if n == 0:
            return
        self.wait_writes(layer_idx)
        dst.wait_writes(layer_idx)
        buf = aligned_host_buffer(n * max(lay.row_k, lay.row_v), pin=False).numpy()
        rows = [lay.row_k] * lay.heads_k + [lay.row_v] * lay.heads_v
        src_base = self._enter(layer_idx, create=False)
        try:
            dst_base = dst._enter(layer_idx, create=True)
            try:
                for s_off, d_off, row in zip(self._offsets(src_base, 0),
                                             dst._offsets(dst_base, 0), rows):
                    _transfer(os.preadv, self._fd, buf[:n * row], s_off)
                    _transfer(os.pwritev, dst._fd, buf[:n * row], d_off)
            finally:
                dst._exit()
        finally:
            self._exit()
        self._count("read_bytes", n * lay.bytes_per_position)
        dst._count("write_bytes", n * lay.bytes_per_position)

    # SpillIO's write bookkeeping (spec §6.5: a read never covers a write in flight)
    def _submitted(self, layer_idx: int) -> None:
        with self._cv:
            self._region(layer_idx, create=True)      # the disk charge starts now
            self._pending[layer_idx] = self._pending.get(layer_idx, 0) + 1

    def _write_done(self, layer_idx: int, error: BaseException | None) -> None:
        with self._cv:
            self._pending[layer_idx] -= 1
            if error is not None and self._failed is None:
                self._failed = error.with_traceback(None)   # no thread frames kept
            self._cv.notify_all()

    def wait_writes(self, layer_idx: int | None = None) -> None:
        """Block until no queued write is in flight (for one layer, or all);
        raise if any write to this file failed."""
        with self._cv:
            while (self._pending.get(layer_idx, 0) if layer_idx is not None
                   else any(self._pending.values())):
                self._cv.wait()
            if self._failed is not None:
                raise _fresh(self._failed) from self._failed

    def close(self) -> None:
        """Wait for queued writes and calls in progress, then close (idempotent).
        The kernel frees the blocks with the last fd."""
        with self._cv:
            if self._closed:
                return
            while self._busy or any(self._pending.values()):
                self._cv.wait()
            self._closed = True
        self._close_fd()


def _lend_nothing(nbytes: int) -> None:
    return None


class SpillIO:
    """The per-model spill engine: a host ring of READ_WINDOW layer regions, a
    write area of WRITE_SLOTS x (chunk + granularity) positions (allocated by
    bytes, per write), N_LANDING landing buffers on `device`, READER_THREADS
    readers and one writer. All of it is allocated here, at load, from the plan's
    figures. Call close() at unload: the threads hold it alive.

    The ring (read slots + write area) is mapped at load but page-locked only
    while HELD (Task 11a): `hold_host()` before a forward spills or reads,
    `release_host()` at the first forward that does neither. Its RAM comes out
    of the RAM layer cache while held: `on_hold(nbytes)` runs BEFORE the pin and
    `on_release(nbytes)` after the unpin (the model sets both; each may return a
    note for the log line). Hold, release and every ring access run on the
    caller's thread."""

    def __init__(self, *, device, plan: SpillPlan, directory: str, disk_budget_bytes: int):
        self.device = torch.device(device)
        self.plan = plan
        self.directory = directory
        self.disk_budget_bytes = int(disk_budget_bytes)
        self.counters = SpillCounters()
        self.on_hold = self.on_release = _lend_nothing
        self._host_held = False
        self._cuda = self.device.type == "cuda"
        kvL, g = plan.kv_layer_bytes_per_token, plan.granularity
        region = plan.region_positions * kvL
        self.write_slot_positions = (plan.chunk + g) // g * g    # the largest single write
        self._warea_bytes = WRITE_SLOTS * (plan.chunk + g) * kvL
        self._arena = _HostArena([region] * READ_WINDOW + [self._warea_bytes], cuda=self._cuda)
        try:
            self._build(region)
        except BaseException as e:
            try:
                self._release_partial()
            except BaseException as cleanup:
                e.add_note(f"KV spill: releasing the half-built SpillIO also failed "
                           f"({type(cleanup).__name__}: {cleanup})")
            raise

    def _build(self, region: int) -> None:
        """__init__ past the host arena: every step that can fail once it is mapped."""
        self._warea = self._arena.buffers[READ_WINDOW]
        self.host_bytes = self._arena.nbytes
        self._landing = [torch.empty(region, dtype=torch.uint8, device=self.device)
                         for _ in range(N_LANDING)]
        self.landing_bytes = N_LANDING * region
        self._layout: SpillLayout | None = None
        self._files: weakref.WeakSet = weakref.WeakSet()
        if self._cuda:
            self._h2d = torch.cuda.Stream(device=self.device)
            self._slot_done = [torch.cuda.Event(blocking=True) for _ in range(READ_WINDOW)]
            self._ready = [torch.cuda.Event() for _ in range(N_LANDING)]
            self._free = [torch.cuda.Event() for _ in range(N_LANDING)]
        self._free_recorded = [False] * N_LANDING
        # Shared with the threads, under _cv.
        self._cv = threading.Condition()
        self._jobs: collections.deque = collections.deque()   # (epoch, pos, layer, n, file)
        self._epoch = 0
        self._live: int | None = None          # epoch of the forward in progress
        self._inflight = 0                     # readers holding a job of some epoch
        self._slot_state = ["free"] * READ_WINDOW   # free | filling | filled | h2d
        self._slot_pos = [-1] * READ_WINDOW
        self._slot_turn = list(range(READ_WINDOW))   # the position that may claim it next
        self._read_errors: dict[int, BaseException] = {}
        self._wjobs: collections.deque = collections.deque()  # (file, layer, start, n, bytes, ev)
        self._wlive: collections.deque = collections.deque()  # (offset, size), oldest first
        self._ev_pool: list = []                               # write events not in use
        self._stop = False
        # The caller's per-forward state.
        self._reads: list[tuple[int, int]] = []
        self._next_acquire = 0
        self._h2d_next = 0
        self._held: dict[int, int] = {}        # pos -> landing buffer
        self._closed = False
        self._threads = [threading.Thread(target=self._reader, daemon=True,
                                          name=f"vaayu-kv-spill-read-{i}")
                         for i in range(READER_THREADS)]
        self._threads.append(threading.Thread(target=self._writer, daemon=True,
                                              name="vaayu-kv-spill-write"))
        for t in self._threads:
            t.start()

    def _release_partial(self) -> None:
        """__init__ failed after the host arena was built (R28a): stop any thread it
        started, drop the landing buffers, unmap the arena. Since R26
        a default-window load falls back to spill OFF and keeps running, so none of
        it may outlive the failure (a started thread would hold the object alive)."""
        started = [t for t in getattr(self, "_threads", ()) if t.ident is not None]
        if started:
            with self._cv:
                self._stop = True
                self._cv.notify_all()
            for t in started:
                t.join()
        self._threads, self._landing = [], []
        self._arena.release()
        # torch.frombuffer holds no buffer export, so close() would NOT refuse a live
        # view (it would leave it dangling): drop every view first. release() emptied
        # `buffers`; these are the last two.
        self._arena.tensor = self._warea = None
        self._arena._map.close()

    # --- setup ------------------------------------------------------------------
    def bind_layout(self, layout: SpillLayout) -> None:
        """Fix the live layout (at first spill). It must be the one planned."""
        if self._layout is not None:
            if layout != self._layout:
                raise RuntimeError(f"KV spill layout already bound to {self._layout}, got {layout}")
            return
        plan = self.plan
        if layout.bytes_per_position != plan.kv_layer_bytes_per_token:
            raise RuntimeError(
                f"KV spill: the live K/V take {layout.bytes_per_position} bytes per position "
                f"per layer, but the plan charged {plan.kv_layer_bytes_per_token}")
        if layout.cap_positions != plan.region_positions or layout.granularity != plan.granularity:
            raise RuntimeError(
                f"KV spill: live region {layout.cap_positions} positions at granularity "
                f"{layout.granularity}, planned {plan.region_positions} at {plan.granularity}")
        self._layout = layout
        kb = layout.heads_k * layout.cap_positions * layout.row_k

        def region_views(buf):
            cap = layout.cap_positions
            return (buf[:kb].view(layout.dtype).view(layout.heads_k, cap, layout.dim_k),
                    buf[kb:layout.region_bytes].view(layout.dtype)
                    .view(layout.heads_v, cap, layout.dim_v))

        self._slot_kv = [region_views(b) for b in self._arena.buffers[:READ_WINDOW]]
        self._land_kv = [tuple(t.unsqueeze(0) for t in region_views(b)) for b in self._landing]

    def _bound(self) -> SpillLayout:
        if self._layout is None:
            raise RuntimeError("KV spill: no layout bound yet (bind_layout)")
        return self._layout

    def new_file(self) -> SpillFile:
        f = SpillFile(self.directory, self._bound(), counters=self.counters)
        self._files.add(f)
        return f

    def disk_used_bytes(self) -> int:
        return sum(f.allocated_bytes for f in list(self._files))

    # --- the host ring: held only while a forward spills or reads (Task 11a) ----
    @property
    def host_held(self) -> bool:
        return self._host_held

    def hold_host(self) -> None:
        """Page-lock the ring (idempotent). The RAM layer cache gives back its
        bytes first (on_hold), never beside it. A pin that fails gives them back
        (on_release) and raises SpillIOError, as the request's error. The ring's
        contents carry nothing across a hold: read slots are refilled every
        forward, write-area bytes live only until written."""
        if self._host_held:
            return
        n = self.host_bytes
        t0 = time.perf_counter()
        note = self.on_hold(n)
        lend_ms = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        try:
            self._arena.pin()
        except Exception as e:
            self.on_release(n)
            raise SpillIOError(
                f"KV spill: page-locking the {n}-byte host ring failed ({e}); this request "
                f"needed it to spill KV. Free host RAM, or set KV_SPILL = False") from e
        ms = (time.perf_counter() - t0) * 1e3
        self._host_held = True
        print(f"[Vaayu-Spill] host ring held: {n / 1e9:.2f} GB pinned in {ms:.1f} ms "
              f"(RAM layer cache lend {lend_ms:.1f} ms)" + (f"; {note}" if note else ""))

    def release_host(self) -> None:
        """Unpin the ring and drop its pages, then give its RAM back (on_release)
        (idempotent). A forward still in progress is ended first; then it waits
        until no write is queued or in flight and every copy out of a read slot
        has run, so nothing touches the ring once it is unpinned."""
        if not self._host_held:
            return
        if self._live is not None:
            self.end_forward()
        with self._cv:
            while self._wjobs or self._wlive:
                self._cv.wait()
        if self._cuda:
            self._h2d.synchronize()
        t0 = time.perf_counter()
        self._arena.unpin()
        ms = (time.perf_counter() - t0) * 1e3
        self._host_held = False
        note = self.on_release(self.host_bytes)
        print(f"[Vaayu-Spill] host ring released in {ms:.1f} ms"
              + (f"; {note}" if note else ""))

    # --- reads ------------------------------------------------------------------
    def begin_reads(self, file: SpillFile, reads: list[tuple[int, int]]) -> None:
        """Start reading `(layer_idx, n_positions)` in ascending layer order.
        Ends a forward still in progress first."""
        lay = self._bound()
        if self._live is not None:
            self.end_forward()
        reads = [(int(layer), int(n)) for layer, n in reads]
        for i, (layer, n) in enumerate(reads):
            if i and layer <= reads[i - 1][0]:
                raise ValueError(f"KV spill reads must be in ascending layer order: {reads}")
            if n < 0 or n % lay.granularity or n > lay.cap_positions:
                raise ValueError(f"layer {layer}: {n} positions is not a multiple of "
                                 f"{lay.granularity} inside [0, {lay.cap_positions}]")
        if reads:
            self.hold_host()                      # readers fill ring slots
        self._reads, self._next_acquire, self._h2d_next, self._held = reads, 0, 0, {}
        with self._cv:
            self._epoch += 1
            self._live = self._epoch
            self._slot_turn = list(range(READ_WINDOW))
            self._jobs.extend((self._epoch, p, layer, n, file)
                              for p, (layer, n) in enumerate(reads))
            self._cv.notify_all()

    def _reader(self) -> None:
        while True:
            with self._cv:
                while not self._jobs and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                epoch, pos, layer, n, f = self._jobs.popleft()
                s = pos % READ_WINDOW
                self._inflight += 1
                while self._live == epoch and not (
                        self._slot_turn[s] == pos and self._slot_state[s] in ("free", "h2d")):
                    self._cv.wait()
                if self._live != epoch:
                    self._inflight -= 1
                    self._cv.notify_all()
                    continue
                synced = self._slot_state[s] == "free"
                self._slot_state[s] = "filling"
                self._slot_turn[s] = pos + READ_WINDOW
            error = None
            try:
                if not synced:
                    self._slot_done[s].synchronize()     # the copy out of the slot ran
                    synced = True
                f.wait_writes(layer)                     # §6.5
                if n:
                    k, v = self._slot_kv[s]
                    f.read_runs(layer, 0, n, k[:, :n], v[:, :n])
            except BaseException as e:
                error = e
            with self._cv:
                self._inflight -= 1
                if self._live == epoch and error is not None:
                    self._read_errors[pos] = error.with_traceback(None)
                if not synced:
                    self._slot_state[s] = "h2d"
                elif self._live == epoch:
                    self._slot_state[s], self._slot_pos[s] = "filled", pos
                else:
                    self._slot_state[s] = "free"
                self._cv.notify_all()

    def _filled(self, p: int) -> bool:
        s = p % READ_WINDOW
        return self._slot_state[s] == "filled" and self._slot_pos[s] == p

    def _landing_free(self, p: int) -> bool:
        prev = p - N_LANDING
        return prev < 0 or (prev < self._next_acquire and prev not in self._held)

    def _copy_in(self, p: int) -> None:
        """Copy read slot -> landing buffer for position p (caller's thread)."""
        s, b, n = p % READ_WINDOW, p % N_LANDING, self._reads[p][1]
        (sk, sv), (lk, lv) = self._slot_kv[s], self._land_kv[b]
        if self._cuda:
            with torch.cuda.stream(self._h2d):
                if self._free_recorded[b]:
                    self._h2d.wait_event(self._free[b])
                if n:                         # one copy per head: never a strided copy_
                    for h in range(sk.shape[0]):
                        lk[0, h, :n].copy_(sk[h, :n], non_blocking=True)
                    for h in range(sv.shape[0]):
                        lv[0, h, :n].copy_(sv[h, :n], non_blocking=True)
                self._ready[b].record(self._h2d)
                self._slot_done[s].record(self._h2d)
            state = "h2d"
        else:
            lk[0, :, :n].copy_(sk[:, :n])
            lv[0, :, :n].copy_(sv[:, :n])
            state = "free"
        with self._cv:
            self._slot_state[s] = state      # readers may reuse the slot after the record
            self._cv.notify_all()
        self._h2d_next = p + 1

    def _advance(self) -> None:
        """Enqueue copies for positions whose slot is filled and buffer free."""
        while self._h2d_next < len(self._reads):
            q = self._h2d_next
            with self._cv:
                ok = self._filled(q) and q not in self._read_errors
            if not (ok and self._landing_free(q)):
                return
            self._copy_in(q)

    def acquire(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Full-capacity landing views ``[1, heads, cap, dim]`` holding the layer's
        positions [0, n). Blocks the host only until the copy is enqueued."""
        p = self._next_acquire
        if self._live is None or p >= len(self._reads) or self._reads[p][0] != layer_idx:
            live = self._live is not None and p < len(self._reads)
            expected = self._reads[p][0] if live else None
            raise RuntimeError(f"KV spill: acquire({layer_idx}) out of order, expected {expected}")
        if self._h2d_next == p:
            if not self._landing_free(p):
                raise RuntimeError(f"KV spill: layer {layer_idx}'s landing buffer is still held "
                                   f"by layer {self._reads[p - N_LANDING][0]}")
            t0 = time.perf_counter()
            with self._cv:
                while p not in self._read_errors and not self._filled(p):
                    self._cv.wait()
                error = self._read_errors.get(p)
            self.counters.stall_s += time.perf_counter() - t0
            if error is not None:
                raise _fresh(error) from error
            self._copy_in(p)
        b = p % N_LANDING
        self._held[p] = b
        self._next_acquire = p + 1
        if self._cuda:
            torch.cuda.current_stream(self.device).wait_event(self._ready[b])
        self._advance()
        return self._land_kv[b]

    def release(self, layer_idx: int) -> None:
        """The current stream is done with the layer's landing buffer."""
        p = next((q for q in self._held if self._reads[q][0] == layer_idx), None)
        if p is None:
            raise RuntimeError(f"KV spill: release({layer_idx}) of a layer not acquired")
        b = self._held.pop(p)
        if self._cuda:
            self._free[b].record(torch.cuda.current_stream(self.device))
            self._free_recorded[b] = True
        self._advance()

    def end_forward(self) -> None:
        """Cancel reads not yet acquired, wait out any preadv in flight, release
        a held buffer. Safe to call when no forward is in progress."""
        with self._cv:
            self._live = None
            self._jobs.clear()
            self._cv.notify_all()
            while self._inflight:
                self._cv.wait()
            for s in range(READ_WINDOW):
                if self._slot_state[s] == "filled":
                    self._slot_state[s] = "free"
            self._read_errors.clear()
        for p in list(self._held):
            self.release(self._reads[p][0])
        self._reads, self._next_acquire, self._h2d_next, self._held = [], 0, 0, {}

    # --- writes -----------------------------------------------------------------
    def submit_write(self, file: SpillFile, layer_idx: int, start: int,
                     k_dev: torch.Tensor, v_dev: torch.Tensor) -> None:
        """Queue positions [start, start+n) from device views ``[1, heads, n, dim]``.
        The copy into a write slot is enqueued on the current stream."""
        lay = self._bound()
        n = k_dev.shape[2]
        for t, heads, dim in ((k_dev, lay.heads_k, lay.dim_k), (v_dev, lay.heads_v, lay.dim_v)):
            if tuple(t.shape) != (1, heads, n, dim) or t.dtype != lay.dtype \
                    or t.device.type != self.device.type:
                raise ValueError(f"expected [1, {heads}, {n}, {dim}] {lay.dtype} on "
                                 f"{self.device}, got {tuple(t.shape)} {t.dtype} {t.device}")
        if n > self.write_slot_positions:
            raise ValueError(f"a spill write of {n} positions exceeds a write slot "
                             f"({self.write_slot_positions})")
        file._check_span(start, n)
        if n == 0:
            return
        self.hold_host()                          # before the write is counted: it may raise
        need = n * lay.bytes_per_position
        file._submitted(layer_idx)
        waited = 0.0
        with self._cv:
            off = self._walloc(need)
            if off is None:                       # only a write bigger than what is free
                t0 = time.perf_counter()
                while (off := self._walloc(need)) is None:
                    self._cv.wait()
                waited = time.perf_counter() - t0
            area = (off, need)
            self._wlive.append(area)
            ev = None
            if self._cuda:
                ev = self._ev_pool.pop() if self._ev_pool else torch.cuda.Event(blocking=True)
        self.counters.write_wait_s += waited
        try:
            k_host, v_host = _packed_views(self._warea[off:off + need], lay, n)
            for h in range(lay.heads_k):
                k_host[h].copy_(k_dev[0, h], non_blocking=self._cuda)
            for h in range(lay.heads_v):
                v_host[h].copy_(v_dev[0, h], non_blocking=self._cuda)
            if ev is not None:
                ev.record(torch.cuda.current_stream(self.device))
        except BaseException:
            file._write_done(layer_idx, None)
            with self._cv:
                self._wlive.remove(area)
                if ev is not None:
                    self._ev_pool.append(ev)
                self._cv.notify_all()
            raise
        with self._cv:
            self._wjobs.append((file, layer_idx, start, n, area, ev))
            self._cv.notify_all()

    def _walloc(self, need: int) -> int | None:
        """Offset of `need` free bytes in the write area, or None. Writes free
        oldest first, so the live bytes are one run, possibly wrapped. Every
        size is a multiple of IO_ALIGN, so every offset is aligned. Holds _cv."""
        if not self._wlive:
            return 0 if need <= self._warea_bytes else None
        tail = self._wlive[0][0]
        last_off, last_size = self._wlive[-1]
        head = last_off + last_size
        if last_off >= tail:                          # live bytes: [tail, head)
            if self._warea_bytes - head >= need:
                return head
            return 0 if tail >= need else None
        return head if tail - head >= need else None  # live: [tail, end) + [0, head)

    def _writer(self) -> None:
        while True:
            with self._cv:
                while not self._wjobs and not self._stop:
                    self._cv.wait()
                if not self._wjobs:
                    return                        # stopped, and every write is done
                f, layer, start, n, area, ev = self._wjobs.popleft()
            error = None
            try:
                if ev is not None:
                    ev.synchronize()                         # the D2H has landed
                off, need = area
                k, v = _packed_views(self._warea[off:off + need], self._layout, n)
                f.write_runs(layer, start, n, k, v)
            except BaseException as e:
                error = e
            f._write_done(layer, error)
            with self._cv:
                self._wlive.remove(area)
                if ev is not None:
                    self._ev_pool.append(ev)
                self._cv.notify_all()

    def drain_writes(self, file: SpillFile, layer_idx: int | None = None) -> None:
        file.wait_writes(layer_idx)

    def read_sync(self, file: SpillFile, layer_idx: int, start: int, n: int):
        """Positions [start, start+n) as new device tensors ``[1, heads, n, dim]``
        (the crop reload). `start` is block-aligned; whole blocks are read."""
        lay = self._bound()
        if start < 0 or n < 0 or start % lay.granularity or start + n > lay.cap_positions:
            raise ValueError(f"read_sync [{start}, {start + n}): start must be a multiple of "
                             f"{lay.granularity} inside [0, {lay.cap_positions})")
        m = _round_up(n, lay.granularity)
        file.wait_writes(layer_idx)
        k, v = _packed_views(aligned_host_buffer(m * lay.bytes_per_position, pin=False), lay, m)
        file.read_runs(layer_idx, start, m, k, v)
        out_k = torch.empty((1, lay.heads_k, n, lay.dim_k), dtype=lay.dtype, device=self.device)
        out_v = torch.empty((1, lay.heads_v, n, lay.dim_v), dtype=lay.dtype, device=self.device)
        out_k[0].copy_(k[:, :n])
        out_v[0].copy_(v[:, :n])
        return out_k, out_v

    def close(self) -> None:
        """Finish queued writes, stop the threads, free the buffers (idempotent).
        Spill files belong to their caches and stay open."""
        if self._closed:
            return
        self.end_forward()
        with self._cv:
            while self._wjobs or self._wlive:
                self._cv.wait()
            self._stop = True
            self._cv.notify_all()
        for t in self._threads:
            t.join()
        if self._cuda:
            self._h2d.synchronize()              # no copy still reads the ring
        self._arena.release()
        self._host_held = False
        self._slot_kv, self._land_kv, self._landing = [], [], []
        self._closed = True
