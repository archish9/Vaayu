import logging
import threading
from collections import Counter, OrderedDict

import torch

from .safetensor_model_persister import _ALIGN, chunk_decomposition

_log = logging.getLogger(__name__)


class _LoadClaim:
    """One in-flight expert load. See ExpertRAMCache.claim_load()."""
    __slots__ = ("key", "owner", "running", "done")

    def __init__(self, key: tuple, owner: str):
        self.key = key
        self.owner = owner
        # False until the worker actually begins the read. Decode waits only on
        # a RUNNING load, never on a queued one.
        self.running = False
        self.done = threading.Event()


class SlabArena:
    """Fixed-size slab pool backing the expert RAM cache (zero-clone path).

    One slab holds one expert's full contiguous file span (aligned); io_uring
    reads land directly in the slab and the cache adopts VIEWS into it — no
    clones anywhere on the disk→RAM→GPU path. Slab size/count are DERIVED from
    the model's offset index and the cache budget (CLAUDE.md §5: model numbers
    are never hardcoded). pin=True allocates CUDA-pinned memory so H2D copies
    run at pinned bandwidth and non_blocking=True is honored.

    Allocation is SEVERAL exact-power-of-two pinned chunks, not one backing
    tensor: the caching host allocator charges the next power of two for every
    pinned request, so a single 9.13 GB arena is charged 16 GiB and ~7.9 GB is
    resident but unaddressable. Chunks are charged exactly (measured 2026-08-07:
    9.14 GB charged, 9.245 GB resident, every slab kept, H2D unchanged at 102%
    of the single-tensor figure). slab_bytes is _ALIGN-aligned and every chunk
    base is _ALIGN-aligned, so every slab start stays sector-aligned for
    O_DIRECT; a slab never straddles a chunk boundary, so each chunk's tail
    remainder (chunk_bytes % slab_bytes) is deliberately left unused. A chunk
    sized tight against its own slab count can lose a slab to interior
    alignment; when that happens the chunk is doubled to the next exact power
    of two (still charged exactly) and a WARNING is printed, per CLAUDE.md §5.
    """

    def __init__(self, n_slabs: int, slab_bytes: int, pin: bool):
        # The class docstring above asserts every slab start is sector-aligned
        # for O_DIRECT. Slab starts are multiples of slab_bytes from an aligned
        # chunk base, so that assertion is only true if slab_bytes is aligned
        # too -- and nothing used to check it (H2). Enforce it here rather than
        # trusting every caller's arithmetic; compute_slab_bytes aligns its own
        # result, but it is not the only possible source.
        if int(slab_bytes) % _ALIGN != 0:
            raise ValueError(
                f"slab_bytes must be a multiple of _ALIGN ({_ALIGN}) so every "
                f"slab start stays sector-aligned for O_DIRECT; got "
                f"{int(slab_bytes)}.")
        self.slab_bytes = int(slab_bytes)
        self.n_slabs = int(n_slabs)
        self.requested_n_slabs = int(n_slabs)
        self.pin = bool(pin)
        self._chunks: list[torch.Tensor] = []
        self._chunk_first: list[int] = []      # first GLOBAL slab index in chunk
        self._chunk_nslabs: list[int] = []     # slabs this chunk actually holds
        self._chunk_base_ptr: list[int] = []   # cached: data_ptr() per chunk
        placed = 0
        alloc_failed = False
        # Computed once: the error path below needs the count, and recomputing
        # the whole decomposition just to call len() on it was the only reason
        # chunk_decomposition ran twice (H5.4).
        self._planned_chunks = chunk_decomposition(self.n_slabs, self.slab_bytes)
        for chunk_bytes in self._planned_chunks:
            if placed >= self.n_slabs:
                break
            # ONE allocation per chunk, at the EXACT power of two -- that is the
            # whole point: the caching host allocator charges an exact power of
            # two exactly. Never request chunk_bytes + anything; a non-pow2
            # request is charged the NEXT power of two, which for an 8 GiB chunk
            # means 16 GiB and re-creates the waste this design removes.
            #
            # O_DIRECT needs every slab start sector-aligned, and slab starts are
            # offsets from the chunk base -- so the base must be aligned too.
            # The allocation itself is NOT reliably aligned: pageable torch.empty
            # is only posix_memalign(64)-aligned, and a fragmented pinned pool can
            # serve a small request from a misaligned split remainder (measured
            # 2026-08-07: 2 of 120 pow2 requests, both 4 KiB, at offset 1024;
            # large pow2 requests stayed page-aligned). So take the aligned offset
            # INSIDE the allocation rather than padding the request.
            #
            # That slicing can itself cost up to _ALIGN-1 bytes of the chunk's
            # OWN capacity (chunk_bytes // slab_bytes), not just its already-
            # discarded tail remainder -- fatal for a chunk sized tight against
            # its slab count (e.g. exactly 2 slabs, no slack) with no later
            # chunk to make up the loss. Measured: this cost a real slab on
            # SlabArena(n_slabs=2, slab_bytes=4096) every run. If that happens,
            # escalate the REQUEST to the next exact power of two -- still
            # charged exactly, never a non-pow2 size -- and retry (WARNING
            # below; this doubles the chunk's resident cost and the abandoned
            # buffer is not returned to the OS, so it must not be silent per
            # CLAUDE.md §5). The loop (not a single bounded retry) is what
            # guarantees termination: once request_bytes >= _ALIGN +
            # natural_held * slab_bytes, the post-pad remainder always covers
            # natural_held, and that threshold is a fixed number of doublings
            # away since natural_held * slab_bytes is fixed. (NOT "one
            # doubling always suffices" -- that assumed _ALIGN <= slab_bytes,
            # which SlabArena does not validate and does not always hold: the
            # suite's own SlabArena(n_slabs=2, slab_bytes=64) takes five.) This
            # never fires for the real 8 GiB/512 MiB/16 MiB production chunks
            # (E2 measured them page-aligned with huge margin, and the
            # re-review independently confirmed zero escalations on the real
            # geometry) -- it exists for tight small chunks like this suite's
            # fixtures.
            natural_held = chunk_bytes // self.slab_bytes
            request_bytes = chunk_bytes
            while True:
                try:
                    raw = torch.empty(request_bytes, dtype=torch.uint8, pin_memory=self.pin)
                except RuntimeError:
                    # Keep the chunks already secured: they are still pinned, and a
                    # pageable fallback costs 19.8 -> ~7.1 GB/s across the whole
                    # expert path. The decomposition is largest-first, so a tail
                    # failure keeps ~99% of capacity. An allocation failure at ANY
                    # point -- the chunk's first request or an escalated retry --
                    # stops placement entirely; a partially-escalated chunk is
                    # never accepted. The caller applies the working-set floor and
                    # decides whether the surviving capacity is good enough
                    # (vaayu_base, Plan L Task 5 / E5).
                    alloc_failed = True
                    break
                pad = (-raw.data_ptr()) % _ALIGN
                chunk = raw[pad:] if pad else raw
                if chunk.data_ptr() % _ALIGN != 0:
                    raise RuntimeError(
                        f"chunk base {chunk.data_ptr():#x} is not {_ALIGN}-aligned "
                        f"after padding by {pad}B; O_DIRECT slab reads would fail")
                aligned_capacity = chunk.numel() // self.slab_bytes
                if aligned_capacity >= natural_held:
                    break
                print(f"[Vaayu-MoE] WARNING: chunk {len(self._chunks)} ({chunk_bytes} B) came back "
                      f"{pad}B off a {_ALIGN}B boundary, leaving room for {aligned_capacity} of "
                      f"{natural_held} slabs; retrying at {request_bytes * 2} B. This doubles the "
                      f"chunk's resident cost -- the allocator charges an exact power of two, so the "
                      f"larger request is still charged exactly, but the abandoned buffer is not "
                      f"returned to the OS.")
                request_bytes *= 2
            if alloc_failed:
                break
            held = min(self.n_slabs - placed, aligned_capacity)
            if held == 0:
                continue
            self._chunks.append(chunk)
            self._chunk_first.append(placed)
            self._chunk_nslabs.append(held)
            self._chunk_base_ptr.append(chunk.data_ptr())
            placed += held
        if not self._chunks:
            raise RuntimeError(
                f"slab arena could not allocate any of "
                f"{len(self._planned_chunks)} "
                f"chunks for {self.requested_n_slabs} x {self.slab_bytes}B slabs")
        self.n_slabs = placed
        self._free: list[int] = list(range(self.n_slabs))
        self._lock = threading.Lock()
        # Slabs withheld from `_free` for TRANSIENT prefill staging (S1-L1). They
        # are never handed to the cache, and the condition below is what lets a
        # loader thread WAIT for one instead of falling back to a pageable clone.
        self._staging: list[int] = []
        self._staging_free: list[int] = []
        self._staging_cv = threading.Condition(self._lock)
        # slab idx -> CUDA event marking the most recent async (non_blocking)
        # H2D copy that reads FROM this slab's pinned memory. acquire()
        # synchronizes on it before handing the slab out for a fresh CPU-side
        # write, so an io_uring rewrite can't race an in-flight DMA read of the
        # same bytes (silent torn-read corruption). See record_read().
        self._pending_read: dict[int, "torch.cuda.Event"] = {}

    @property
    def chunk_count(self) -> int:
        """Number of power-of-two chunks actually backing this arena."""
        return len(self._chunks)

    @property
    def charged_bytes(self) -> int:
        """Bytes the host allocator is charged for this arena.

        Not the same as `n_slabs * slab_bytes`: each chunk is an exact power of
        two, so the surplus over the slabs it holds is charged but unusable.
        Reporting both is how the arena's overhead stays visible (H5.1) --
        vaayu_base used to compute this by reaching into `_chunks`.
        """
        return sum(c.numel() for c in self._chunks)

    def acquire(self) -> "int | None":
        with self._lock:
            if not self._free:
                return None
            idx = self._free.pop()
            ev = self._pending_read.pop(idx, None)
        # Sync OUTSIDE the lock: a previously-enqueued H2D copy sourced from this
        # slab may still be draining on the CUDA stream. The caller is about to
        # overwrite the slab CPU-side (io_uring), which the DMA engine cannot
        # see — block until that read completes so it can't read torn bytes.
        # Near-zero cost in the common case (the read finished long ago); the
        # host only actually waits inside the genuine reuse-race window.
        if ev is not None:
            ev.synchronize()
        return idx

    @property
    def staging_slabs(self) -> int:
        """Slabs reserved for prefill staging (0 = the feature is not armed)."""
        return len(self._staging)

    @property
    def staging_free(self) -> int:
        """Reserved staging slabs not currently held by a loader thread."""
        return len(self._staging_free)

    def reserve_staging(self, n: int) -> int:
        """Withhold up to `n` slabs for TRANSIENT prefill staging; returns how many
        were actually reserved (never more than the arena holds free).

        Staging slabs stay TRANSIENT: a prefill read that lands in one is never
        cached. Since spec 2026-12-22 a prefill read MAY be adopted by the RAM
        cache, but only into room that is already free and only through a general
        slab (`moe_patch._admit_prefill_expert`: reserve_room, then acquire()'s free
        list, never evicting); staging is the path for every read the cache has no
        room for. Without it those reads went through load_expert_sparse and landed
        in PAGEABLE clones
        (safetensor_model_persister.py's clone-out, S1-L1: 67-89 us of host stall
        per expert, 6.6-8.8 % of a prefill, because a pageable copy cannot honour
        non_blocking). A reserved slab gives prefill page-locked bytes to upload
        from without making it a cache filler. Reserved slabs leave `_free`, so
        `acquire()` — the cache's path — can never hand one out.
        """
        with self._lock:
            n = max(0, min(int(n), len(self._free)))
            for _ in range(n):
                self._staging.append(self._free.pop())
            self._staging_free = list(self._staging)
        return n

    def acquire_staging(self, timeout: "float | None" = None) -> "int | None":
        """A free staging slab, waiting up to `timeout` for one. None when nothing
        is reserved or the wait expired — the caller then takes the clone path.

        Waiting (rather than falling back immediately) is deliberate: it bounds
        prefill's read-ahead to the staging depth. Completed-but-unconsumed loads
        hold their slabs, so an immediate fallback would leave all but the first
        few experts on the pageable path this reservation exists to remove.
        """
        with self._staging_cv:
            if not self._staging:
                return None
            if not self._staging_free and not self._staging_cv.wait_for(
                    lambda: bool(self._staging_free), timeout=timeout):
                return None
            idx = self._staging_free.pop()
            ev = self._pending_read.pop(idx, None)
        # Same torn-read guard as acquire(), and for the same reason: the caller is
        # about to rewrite these bytes with io_uring, which the DMA engine driving
        # a still-draining H2D of them cannot see.
        if ev is not None:
            ev.synchronize()
        return idx

    def release_staging(self, idx: int) -> None:
        """Return a staging slab. Idempotent, and it never reaches `_free`: a
        staging slab stays staging for the process's life."""
        with self._staging_cv:
            if idx in self._staging and idx not in self._staging_free:
                self._staging_free.append(idx)
                self._staging_cv.notify()

    def release(self, idx: int) -> None:
        # NOTE: no event bookkeeping here on purpose — a slab may be released
        # while an H2D read from it is still in flight (e.g. eviction under
        # concurrent stager churn). The pending-read event is kept and consumed
        # by acquire() at the actual point of reuse, which is the only moment
        # the race matters.
        with self._lock:
            self._free.append(idx)

    def _chunk_of(self, idx: int) -> int:
        """Index of the chunk holding global slab `idx`. Linear scan: k is 3 on
        both target geometries and bounded near 5 on any plausible box (chunk
        count tracks log2 of the arena, which is bounded by the RAM budget, not
        by model size)."""
        for c, first in enumerate(self._chunk_first):
            if first <= idx < first + self._chunk_nslabs[c]:
                return c
        raise IndexError(f"slab index {idx} outside arena of {self.n_slabs} slabs")

    def tensor(self, idx: int) -> torch.Tensor:
        c = self._chunk_of(idx)
        off = (idx - self._chunk_first[c]) * self.slab_bytes
        return self._chunks[c][off:off + self.slab_bytes]

    def record_read(self, idx: int) -> None:
        """Mark that an async (non_blocking) H2D copy reading FROM slab `idx`
        was just enqueued on the current CUDA stream. Records an event now;
        acquire() will synchronize on it before reusing this slab. No-op when
        CUDA is unavailable (the race only exists for real async H2D DMA)."""
        if not torch.cuda.is_available():
            return
        ev = torch.cuda.Event()
        ev.record()  # captures all work enqueued so far on the current stream
        with self._lock:
            self._pending_read[idx] = ev

    def slab_index_of(self, tensor: torch.Tensor) -> "int | None":
        """Return the slab index whose backing span contains `tensor`'s storage,
        or None if `tensor` is not a view into this arena (e.g. a legacy cloned
        expert). Pure host-side pointer arithmetic — no CUDA, no lock.

        Bounds each chunk by its USED span (`_chunk_nslabs * slab_bytes`), not by
        `chunk.numel()`: a chunk is a power of two and slab_bytes is not, so the
        tail remainder belongs to no slab and a pointer there must be rejected
        rather than mapped to a bogus index. A wrong index here attaches the H2D
        read-guard to the wrong slab and lets the right one be reused mid-DMA —
        silent torn-read corruption, not a crash.
        """
        ptr = tensor.data_ptr()
        for c, base in enumerate(self._chunk_base_ptr):
            off = ptr - base
            if 0 <= off < self._chunk_nslabs[c] * self.slab_bytes:
                return self._chunk_first[c] + int(off // self.slab_bytes)
        return None


class ExpertRAMCache:
    """
    LRU cache for MoE expert weight tensors, keyed by (layer_idx, expert_idx).

    Separate from LayerRAMCache (which caches whole layers for dense models).
    Thread-safe: single lock guards all mutations and reads.

    Two eviction constraints enforced simultaneously:
      1. Per-layer cap (max_per_layer): prevents a single hot layer from
         monopolising the cache. Evicts oldest expert *within* that layer.
      2. Global budget (budget_bytes): hard RAM ceiling. Evicts the
         globally-oldest expert across *all* layers (true LRU).

    When max_per_layer == 0, falls back to a flat global LRU (original path).
    """

    def __init__(self, budget_bytes: int, max_per_layer: int = 0,
                 arena: "SlabArena | None" = None):
        self.budget_bytes = budget_bytes
        self.max_per_layer = max_per_layer
        # Zero-clone mode: entries adopted via put_slab() are views into arena
        # slabs; eviction releases the slab back to the arena's freelist.
        self.arena = arena
        self._slab_of: dict[tuple, int] = {}  # (layer, expert) -> slab idx
        # per-layer mode: {layer_idx: OrderedDict[expert_idx, tensors]}
        self._layer_caches: dict[int, OrderedDict] = {} if max_per_layer > 0 else {}
        # True global LRU: tracks (layer_idx, expert_idx) insertion/access order
        # across all layers. Used for cross-layer eviction when budget is exceeded.
        self._global_lru: OrderedDict = OrderedDict()  # key → None (order-only)
        self.cache: OrderedDict = OrderedDict()  # global LRU (used when max_per_layer == 0)
        self.current_usage = 0
        self.lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        # Baseline for per-interval delta reporting (see delta_stats).
        self._last_hits = 0
        self._last_misses = 0
        self._last_evictions = 0
        self.prefetch_inserts = 0
        self.prefetch_hits = 0
        self._prefetched: set = set()  # keys inserted by prefetch, not yet used
        # Pin refcounts: a key with a positive count is CHECKED OUT by a compute
        # thread (its slab-backed views were handed out by get()/put_slab() but
        # the H2D copy has not been issued yet) and must NEVER be chosen as an
        # eviction victim. Without this, a concurrent evictor (esp. the lookahead
        # stager, which drives heavy eviction churn) can release-and-reuse a slab
        # whose bytes another thread is about to DMA to GPU — a silent torn read.
        # The caller unpins once the copy is issued, after which SlabArena's
        # record_read()/acquire() event-sync guards the in-flight-copy window.
        # Guarded by self.lock (same lock as all cache mutations — no new lock).
        self._pinned: dict[tuple, int] = {}
        # Optional access trace for offline capacity replay (todo row 14). None
        # when off, which is always unless a probe turns it on: the hot path then
        # costs one attribute load and one branch, under a lock already held.
        # See vaayu/expert_sim.py for the replay.
        self._trace: list | None = None
        # Slabs whose put_slab() was DECLINED and which the caller therefore
        # still owns. Keyed by the cache key whose pin keeps them alive; the
        # final unpin() of that key returns them to the arena. See put_slab()
        # and orphan_slab().
        self._orphan_slabs: dict[tuple, int] = {}
        # (layer, expert) -> _LoadClaim for a read that is in flight right now.
        # Stops the stager and the decode path reading the same expert twice.
        self._loading: dict[tuple, "_LoadClaim"] = {}
        # Non-evicting prefill admission (spec 2026-12-22 §6.2). Reservations
        # count against budget and the per-layer cap so concurrent loader
        # threads can never overshoot. Guarded by self.lock.
        self._reserved_total = 0
        self._reserved_by_layer: dict[int, int] = {}
        self.prefill_admits = 0
        self.prefill_declines = 0

    def claim_load(self, layer_idx: int, expert_idx: int, owner: str) -> "_LoadClaim | None":
        """Claim the right to load (layer_idx, expert_idx), or None if taken.

        The lookahead stager and the decode miss path both do "is it cached? no
        -> read ~5.8ms of expert off NVMe -> insert", which is check-then-act:
        measured at ~200 stager and ~190 decode duplicate reads per token, each
        one a full expert read that the loser of the insert race then discards.
        Whoever wins this claim does the read; the loser skips it (stager, which
        is opportunistic) or waits for the winner (decode, which needs the
        weights this layer) — see moe_patch._load_one.

        The winner MUST call finish_load() in a finally, so a failed load frees
        the key instead of stranding a waiter until its timeout.
        """
        with self.lock:
            key = (layer_idx, expert_idx)
            if key in self._loading:
                return None
            claim = _LoadClaim(key, owner)
            self._loading[key] = claim
            return claim

    def peek_load(self, layer_idx: int, expert_idx: int) -> "_LoadClaim | None":
        """The in-flight claim for this key, or None. Read `.running` before
        deciding to wait: a claim that is only QUEUED belongs to a stager worker
        that may sit behind other prefetches, and waiting on it would let
        prefetch preempt an on-path decode read (the exact inversion the
        dedicated _stager_executor exists to prevent)."""
        with self.lock:
            return self._loading.get((layer_idx, expert_idx))

    def mark_running(self, claim: "_LoadClaim | None") -> None:
        """Called by the worker at the moment the read actually starts."""
        if claim is not None:
            claim.running = True

    def finish_load(self, claim: "_LoadClaim | None") -> None:
        """Release the claim and wake any waiter. Tolerates None so callers can
        call it unconditionally in a finally, including on the path where they
        proceeded without a claim."""
        if claim is None:
            return
        with self.lock:
            if self._loading.get(claim.key) is claim:
                del self._loading[claim.key]
        claim.done.set()

    def orphan_slab(self, layer_idx: int, expert_idx: int, slab_idx: int) -> None:
        """Hand a DECLINED slab back to the cache for release at final unpin().

        put_slab() returning False leaves the caller owning `slab_idx` while it
        still holds views into it. Rather than make every caller thread its own
        release through the forward, the release is tied to the pin the miss
        paths already take: `_dispatch_expert_misses` pins every miss key before
        dispatching, on the decode miss path and on the prefill admission path
        (a duplicate adopt there reaches this method too), and every MoE
        forward that loads through
        `_dispatch_expert_misses` unpins in a finally that runs after
        their H2D copy is issued and record_read() has armed the arena's event
        guard. So the slab stays out of the free list for exactly the window the
        caller is reading it, and comes back exactly once.

        Callers that do no further reads (the lookahead stager) should just call
        arena.release() directly instead — they have no pin to hang this on.
        """
        if self.arena is None:
            return
        with self.lock:
            key = (layer_idx, expert_idx)
            prev = self._orphan_slabs.get(key)
            if prev is not None and prev != slab_idx:
                # Two declines against one pinned key would strand `prev`. Not
                # reachable today (one _load_one per expert per dispatch), but
                # releasing it here is strictly better than leaking it silently.
                self.arena.release(prev)
            self._orphan_slabs[key] = slab_idx
            if key not in self._pinned:
                # No pin to hang the release on, so nothing will ever collect
                # this slab: it leaks one slab of arena capacity, and it warns.
                # Deliberately NOT released here. Releasing a slab whose caller
                # may still be reading it is precisely the bug this method
                # exists to fix, and an unpinned key means we cannot know
                # whether the read window is over. Losing capacity is
                # recoverable; handing out a live buffer is not.
                # Unreachable today on both callers: the decode miss path (put_slab
                # implies an arena and a non-prefill pass) and the prefill admission
                # path (a duplicate adopt) each run under the pin that
                # _dispatch_expert_misses takes for every miss key.
                _log.warning(
                    "[Vaayu-MoE] orphan_slab: slab %d declined for unpinned key "
                    "%s — leaking one slab rather than risk reuse under a live "
                    "read. This should be unreachable; if it appears, a caller "
                    "(the decode miss path or the prefill admission path in "
                    "_dispatch_expert_misses) stopped pinning before dispatch.",
                    slab_idx, key)

    def pin(self, layer_idx: int, expert_idx: int) -> None:
        """Refcount-pin (layer_idx, expert_idx) so eviction skips it. Safe to
        call for a key not currently in the cache (the pin still blocks a future
        victim selection until unpinned). Idempotent-safe via refcount."""
        with self.lock:
            key = (layer_idx, expert_idx)
            self._pinned[key] = self._pinned.get(key, 0) + 1

    def unpin(self, layer_idx: int, expert_idx: int) -> None:
        """Release one pin. No-op if the key isn't pinned (tolerant of double
        unpin / never-pinned, so callers can unpin defensively in a finally)."""
        with self.lock:
            key = (layer_idx, expert_idx)
            c = self._pinned.get(key)
            if c is None:
                return
            if c <= 1:
                del self._pinned[key]
                # Last pin gone: any slab whose insert was declined while this
                # key was checked out is now safe to reuse — the caller's H2D
                # copy has been issued and record_read() armed the arena event.
                orphan = self._orphan_slabs.pop(key, None)
                if orphan is not None:
                    self.arena.release(orphan)
            else:
                self._pinned[key] = c - 1

    def enable_trace(self) -> None:
        """Start recording every (layer_idx, expert_idx) lookup. Diagnostics only."""
        with self.lock:
            self._trace = []

    def take_trace(self) -> list:
        """Return the recorded lookups and stop recording."""
        with self.lock:
            t, self._trace = (self._trace or []), None
            return t

    def get(self, layer_idx: int, expert_idx: int, *, pin: bool = False) -> dict | None:
        with self.lock:
            if self._trace is not None:
                self._trace.append((layer_idx, expert_idx))
            if self.max_per_layer > 0:
                lc = self._layer_caches.get(layer_idx)
                if lc and expert_idx in lc:
                    lc.move_to_end(expert_idx)
                    # Update global LRU access order
                    key = (layer_idx, expert_idx)
                    if key in self._global_lru:
                        self._global_lru.move_to_end(key)
                    self.hits += 1
                    if key in self._prefetched:
                        self._prefetched.discard(key)
                        self.prefetch_hits += 1
                    if pin:
                        self._pinned[key] = self._pinned.get(key, 0) + 1
                    return dict(lc[expert_idx])
                self.misses += 1
                return None
            key = (layer_idx, expert_idx)
            if key in self.cache:
                self.cache.move_to_end(key)
                self.hits += 1
                if key in self._prefetched:
                    self._prefetched.discard(key)
                    self.prefetch_hits += 1
                if pin:
                    self._pinned[key] = self._pinned.get(key, 0) + 1
                return dict(self.cache[key])
            self.misses += 1
            return None

    def has(self, layer_idx: int, expert_idx: int) -> bool:
        with self.lock:
            if self.max_per_layer > 0:
                lc = self._layer_caches.get(layer_idx)
                return lc is not None and expert_idx in lc
            return (layer_idx, expert_idx) in self.cache

    def resident_set(self, layer_idx: int) -> set:
        """Experts currently resident for `layer_idx`. Non-mutating (no LRU bump,
        no stat change) — for cache-aware routing's resident mask. One lock."""
        with self.lock:
            if self.max_per_layer > 0:
                lc = self._layer_caches.get(layer_idx)
                return set(lc.keys()) if lc else set()
            return {e for (l, e) in self.cache if l == layer_idx}

    def put(self, layer_idx: int, expert_idx: int, tensors: dict, *, prefetch: bool = False) -> None:
        cloned = {k: v.clone().detach() for k, v in tensors.items()}
        raw_size = sum(t.nbytes for t in cloned.values())
        with self.lock:
            if self.max_per_layer > 0:
                lc = self._layer_caches.setdefault(layer_idx, OrderedDict())
                if expert_idx in lc:
                    return

                # 1. Per-layer fairness: evict oldest UNPINNED within this layer
                while len(lc) >= self.max_per_layer:
                    if not self._evict_layer_oldest(layer_idx, lc):
                        return  # every entry in this layer is pinned — refuse
                # 2. Global budget enforcement: evict globally-oldest across ALL layers
                while self.current_usage + raw_size > self.budget_bytes:
                    if not self._evict_global_oldest():
                        return  # Can't free anything — refuse insert (OOM guard)

                lc[expert_idx] = cloned
                self.current_usage += raw_size
                self._global_lru[(layer_idx, expert_idx)] = None
                self._note_prefetch(layer_idx, expert_idx, prefetch)
                return

            # Global LRU path (max_per_layer == 0) — unchanged
            key = (layer_idx, expert_idx)
            if key in self.cache:
                return
            while self.current_usage + raw_size > self.budget_bytes:
                if not self._evict_global_oldest():
                    break
            if self.current_usage + raw_size > self.budget_bytes:
                return
            self.cache[key] = cloned
            self.current_usage += raw_size
            self._note_prefetch(layer_idx, expert_idx, prefetch)

    def acquire_slab(self) -> "int | None":
        """Free slab index, evicting LRU entries if the arena is exhausted.
        Returns None when there's no arena or nothing can be evicted (caller
        falls back to the legacy clone path)."""
        if self.arena is None:
            return None
        idx = self.arena.acquire()
        while idx is None:
            with self.lock:
                if not self._evict_global_oldest():
                    return None
            idx = self.arena.acquire()
        return idx

    def put_slab(self, layer_idx: int, expert_idx: int, views: dict, slab_idx: int,
                 *, prefetch: bool = False) -> bool:
        """Adopt slab-backed tensor views WITHOUT cloning (zero-copy insert).
        Byte accounting uses slab_bytes — the real resident footprint.

        Returns True when the cache ADOPTED `slab_idx` (it now owns the slab and
        releases it on eviction), False when the insert was declined — duplicate
        key, or no evictable room — in which case **the caller still owns the
        slab and must release it once its own reads of that slab are done**.

        This method must NEVER release a declined slab itself. The caller is
        still holding views into it: `moe_patch._load_one` returns exactly those
        views to the forward, which then DMAs from them. Releasing here put a
        live buffer back in the free list, where the next acquire() handed it out
        to be overwritten mid-read — the VAAYU_LOOKAHEAD corruption (torn expert
        weights -> NaN logits -> multinomial's inf/nan assert). The lookahead
        stager is what made declines common: it races the decode path on the same
        keys, so one of the two always loses the insert. Declines were measured at
        190 per token with the stager on and 0 with it off.

        NOTE: a caller that intends to DMA this slab to GPU shortly should pin()
        the key BEFORE the read completes (the decode miss path pins in the main
        thread before submitting the load) so a concurrent evictor can't
        reuse the slab in the checked-out-but-not-yet-copied window. That pin is
        also how a declined slab gets released — see orphan_slab()."""
        key = (layer_idx, expert_idx)
        size = self.arena.slab_bytes
        with self.lock:
            if self.max_per_layer > 0:
                lc = self._layer_caches.setdefault(layer_idx, OrderedDict())
                if expert_idx in lc:
                    return False
                while len(lc) >= self.max_per_layer:
                    if not self._evict_layer_oldest(layer_idx, lc):
                        return False
                while self.current_usage + size > self.budget_bytes:
                    if not self._evict_global_oldest():
                        return False
                lc[expert_idx] = views
                self.current_usage += size
                self._global_lru[key] = None
                self._slab_of[key] = slab_idx
                self._note_prefetch(layer_idx, expert_idx, prefetch)
                return True
            if key in self.cache:
                return False
            while self.current_usage + size > self.budget_bytes:
                if not self._evict_global_oldest():
                    break
            if self.current_usage + size > self.budget_bytes:
                return False
            self.cache[key] = views
            self.current_usage += size
            self._slab_of[key] = slab_idx
            self._note_prefetch(layer_idx, expert_idx, prefetch)
            return True

    # ── non-evicting prefill admission (spec 2026-12-22 §6.2) ───────────────
    # NEVER-EVICTS CONTRACT: nothing below calls an eviction helper. A request
    # that does not fit is declined and the caller keeps its slab. put_slab()
    # (decode) is untouched and keeps its evicting behaviour.

    def has_room(self, layer_idx: int) -> bool:
        """Lock-free optimistic check (spec §6.2): False when there is no arena,
        when one more slab would exceed budget_bytes, or (per-layer mode) when
        the layer already holds max_per_layer experts. Ignores reservations, and
        nothing evicts during a prefill so a stale read is only ever optimistic;
        reserve_room() is the authoritative check. Never evicts."""
        arena = self.arena
        if arena is None:
            return False
        if self.current_usage + arena.slab_bytes > self.budget_bytes:
            return False
        if self.max_per_layer > 0 and \
                len(self._layer_caches.get(layer_idx, ())) >= self.max_per_layer:
            return False
        return True

    def reserve_room(self, layer_idx: int, expert_idx: int) -> bool:
        """Reserve one slab of room for (layer_idx, expert_idx) under the lock.

        True iff the key is absent, outstanding reservations plus this one still
        fit the budget, and (per-layer mode) the layer's entries plus its
        reservations stay under max_per_layer. A refusal bumps prefill_declines.
        Never evicts (spec §6.2); pair every True with adopt_reserved() or
        cancel_reservation()."""
        key = (layer_idx, expert_idx)
        with self.lock:
            ok = self.arena is not None
            if ok:
                if self.max_per_layer > 0:
                    lc = self._layer_caches.get(layer_idx, ())
                    present = expert_idx in lc
                    layer_n = len(lc) + self._reserved_by_layer.get(layer_idx, 0)
                else:
                    present = key in self.cache
                    layer_n = 0
                ok = (not present
                      and self.current_usage + (self._reserved_total + 1)
                      * self.arena.slab_bytes <= self.budget_bytes
                      and not (self.max_per_layer > 0
                               and layer_n >= self.max_per_layer))
            if not ok:
                self.prefill_declines += 1
                return False
            self._reserved_total += 1
            self._reserved_by_layer[layer_idx] = \
                self._reserved_by_layer.get(layer_idx, 0) + 1
            return True

    def _retire_reservation(self, layer_idx: int) -> None:
        # Must be called while self.lock is held.
        n = self._reserved_by_layer.get(layer_idx, 0)
        if n <= 0:
            return
        self._reserved_total -= 1
        if n == 1:
            del self._reserved_by_layer[layer_idx]
        else:
            self._reserved_by_layer[layer_idx] = n - 1

    def cancel_reservation(self, layer_idx: int) -> None:
        """Retire one reservation for the layer (the read failed or found no
        slab). Never evicts."""
        with self.lock:
            self._retire_reservation(layer_idx)

    def _insert_adopted(self, layer_idx: int, expert_idx: int, views: dict,
                        slab_idx: int) -> bool:
        """put_slab()'s insertion with NO eviction loop. Must be called while
        self.lock is held. False only for a duplicate key (caller keeps slab)."""
        key = (layer_idx, expert_idx)
        size = self.arena.slab_bytes
        if self.max_per_layer > 0:
            lc = self._layer_caches.setdefault(layer_idx, OrderedDict())
            if expert_idx in lc:
                return False
            lc[expert_idx] = views
            self._global_lru[key] = None
        else:
            if key in self.cache:
                return False
            self.cache[key] = views
        self.current_usage += size
        self._slab_of[key] = slab_idx
        self.prefill_admits += 1
        return True

    def adopt_reserved(self, layer_idx: int, expert_idx: int, views: dict,
                       slab_idx: int) -> bool:
        """Retire one reservation for the layer and insert exactly as put_slab()
        does (same structures and LRU position), with no eviction loop (spec
        §6.2). False only for a duplicate key, in which case the caller still
        owns the slab. Never evicts."""
        with self.lock:
            self._retire_reservation(layer_idx)
            return self._insert_adopted(layer_idx, expert_idx, views, slab_idx)

    def try_adopt(self, layer_idx: int, expert_idx: int, views: dict,
                  slab_idx: int) -> bool:
        """reserve_room + adopt_reserved as one locked step, for a slab that is
        already read (spec §6.2). False means the caller still owns the slab.
        Never evicts."""
        key = (layer_idx, expert_idx)
        with self.lock:
            if self.arena is None:
                self.prefill_declines += 1
                return False
            if self.max_per_layer > 0:
                lc = self._layer_caches.get(layer_idx, ())
                present = expert_idx in lc
                layer_n = len(lc) + self._reserved_by_layer.get(layer_idx, 0)
            else:
                present = key in self.cache
                layer_n = 0
            if (present
                    or self.current_usage + (self._reserved_total + 1)
                    * self.arena.slab_bytes > self.budget_bytes
                    or (self.max_per_layer > 0 and layer_n >= self.max_per_layer)):
                self.prefill_declines += 1
                return False
            return self._insert_adopted(layer_idx, expert_idx, views, slab_idx)

    def _account_evict(self, layer_idx: int, expert_idx: int, evicted: dict) -> None:
        """Shared eviction bookkeeping: usage, counters, prefetch set, slab release.
        Must be called while self.lock is held."""
        key = (layer_idx, expert_idx)
        slab_idx = self._slab_of.pop(key, None)
        if slab_idx is not None:
            self.current_usage -= self.arena.slab_bytes
            self.arena.release(slab_idx)
        else:
            self.current_usage -= sum(t.nbytes for t in evicted.values())
        self._global_lru.pop(key, None)
        self.evictions += 1
        self._prefetched.discard(key)

    def _note_prefetch(self, layer_idx, expert_idx, prefetch):
        # Must be called while self.lock is held, after a successful insert.
        if prefetch:
            self.prefetch_inserts += 1
            self._prefetched.add((layer_idx, expert_idx))

    def _evict_layer_oldest(self, layer_idx: int, lc: OrderedDict) -> bool:
        """Evict the oldest UNPINNED expert within one layer's cache.

        Returns False if every entry in the layer is pinned (no valid victim).
        Must be called while self.lock is held.
        """
        for eidx in lc:  # OrderedDict iterates oldest-first
            if (layer_idx, eidx) not in self._pinned:
                evicted = lc.pop(eidx)
                self._account_evict(layer_idx, eidx, evicted)
                return True
        return False

    def _evict_global_oldest(self) -> bool:
        """Evict the single oldest UNPINNED expert across all layers (true global
        LRU). Pinned (checked-out) entries are skipped — they are never valid
        eviction victims.

        Returns False if nothing evictable remains (all remaining entries pinned
        or cache empty). Must be called while self.lock is held.
        """
        if self.max_per_layer > 0:
            victim = None
            for key in self._global_lru:  # oldest-first
                if key not in self._pinned:
                    victim = key
                    break
            if victim is None:
                return False
            del self._global_lru[victim]
            lid, eidx = victim
            lc = self._layer_caches.get(lid)
            if lc and eidx in lc:
                evicted = lc.pop(eidx)
                self._account_evict(lid, eidx, evicted)
                # Clean up empty layer dicts to avoid unbounded key growth
                if not lc:
                    del self._layer_caches[lid]
            return True
        # Flat global-LRU mode (max_per_layer == 0): evict oldest from self.cache.
        victim = None
        for key in self.cache:  # oldest-first
            if key not in self._pinned:
                victim = key
                break
        if victim is None:
            return False
        evicted = self.cache.pop(victim)
        self._account_evict(victim[0], victim[1], evicted)
        return True

    def clear(self) -> None:
        with self.lock:
            if self.max_per_layer > 0:
                self._layer_caches.clear()
                self._global_lru.clear()
            else:
                self.cache.clear()
            if self.arena is not None:
                for _slab_idx in self._slab_of.values():
                    self.arena.release(_slab_idx)
            self._slab_of.clear()
            self.current_usage = 0
            self._prefetched.clear()
            self._pinned.clear()

    def reset_stats(self) -> None:
        """Zero all counters. Called at the prefill→decode boundary so decode
        hit-rate is measured clean, without prefill's ~100%-miss pollution."""
        with self.lock:
            self.hits = 0
            self.misses = 0
            self.evictions = 0
            self._last_hits = 0
            self._last_misses = 0
            self._last_evictions = 0
            self.prefetch_inserts = 0
            self.prefetch_hits = 0
            self._prefetched.clear()

    def stats(self) -> str:
        with self.lock:
            total = self.hits + self.misses
            rate = f"{self.hits / total:.0%}" if total > 0 else "n/a"
            pf = (f"{self.prefetch_hits}/{self.prefetch_inserts}"
                  if self.prefetch_inserts else "0/0")
            return (
                f"{self.hits}hit/{self.misses}miss/{self.evictions}evict "
                f"hit_rate={rate} prefetch_used={pf} "
                f"usage={self.current_usage / 1e9:.2f}GB/"
                f"{self.budget_bytes / 1e9:.2f}GB"
            )

    def delta_stats(self) -> str:
        """Hits/misses/evictions since the previous delta_stats() call, plus the
        per-interval hit rate. Reveals per-token decode behaviour that cumulative
        stats() hides. Advances the baseline each call."""
        with self.lock:
            dh = self.hits - self._last_hits
            dm = self.misses - self._last_misses
            de = self.evictions - self._last_evictions
            self._last_hits = self.hits
            self._last_misses = self.misses
            self._last_evictions = self.evictions
            total = dh + dm
            rate = f"{dh / total:.0%}" if total > 0 else "n/a"
            return f"{dh}hit/{dm}miss/{de}evict hit_rate={rate}"


class ExpertVRAMCache:
    """GPU-resident LRU of per-expert tensor groups, keyed by (layer, expert).

    Fix #7: eliminates per-token host->device copies for hot experts. Stores the
    already-on-GPU {"gate":{...}, "up":{...}, "down":{...}} dicts. Byte-budgeted
    (budget derived from free VRAM, a hardware limit — see caller). Thread-safe;
    a single lock guards all state. Evicted tensors' references are dropped so the
    torch caching allocator can reuse the memory.
    """

    def __init__(self, budget_bytes: int, track_evicted_keys: bool = False):
        self.budget_bytes = budget_bytes
        self.cache: "OrderedDict[tuple[int, int], dict]" = OrderedDict()
        self.current_usage = 0
        self.lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.prefill_evictions = 0   # evict_until_free: prefill headroom, admission (S18)
        self.prefill_hits = 0        # prefill lookups served from the tier (peek)
        # Per-(layer, expert) attribution of BUDGET-PRESSURE evictions only, for
        # the expert usage histogram. None unless explicitly enabled (ships dark).
        #
        # Deliberately NOT incremented by evict_until_free(): that is the
        # wholesale prefill wipe (measured at 1362 entries in a single pass),
        # not the LRU failing to afford an expert. Counting it here would drown
        # the signal and make every expert look like a pin candidate.
        self.evicted_keys = Counter() if track_evicted_keys else None
        self._last_hits = 0
        self._last_misses = 0
        self._last_evictions = 0

    @staticmethod
    def _group_bytes(groups: dict) -> int:
        total = 0
        for role_name, role in groups.items():
            if role_name == "bc" or not isinstance(role, dict):
                # "bc": cached BC_LinearEXL3 objects (Task 7) — C++ wrappers
                # around the tensors already counted below, no separate byte
                # footprint, and a dict, so it needs its own name check.
                # Not-a-dict: the packed-blob entry's "geom", the derived shapes
                # the fused dequant slices its output by (row 30, S2b (iii)).
                continue
            for t in role.values():
                total += t.nbytes
        return total

    def get(self, layer_idx: int, expert_idx: int):
        with self.lock:
            key = (layer_idx, expert_idx)
            if key in self.cache:
                self.cache.move_to_end(key)
                self.hits += 1
                return self.cache[key]
            self.misses += 1
            return None

    def has(self, layer_idx: int, expert_idx: int) -> bool:
        with self.lock:
            return (layer_idx, expert_idx) in self.cache

    def peek(self, layer_idx: int, expert_idx: int):
        """A PREFILL pass's lookup (S17): the entry or None, read-only.

        No LRU promotion and no hit/miss count. Prefill routes ~every expert
        once, so promoting what it touches would re-order the tier by one
        prompt's sweep, and counting it would bury the decode hit rate that
        `hits`/`misses` report. `prefill_hits` is its own counter."""
        with self.lock:
            entry = self.cache.get((layer_idx, expert_idx))
            if entry is not None:
                self.prefill_hits += 1
            return entry

    def resident_set(self, layer_idx: int) -> set:
        """Experts resident on GPU for `layer_idx`. Non-mutating — for
        cache-aware routing's resident mask. One lock."""
        with self.lock:
            return {e for (l, e) in self.cache if l == layer_idx}

    def put(self, layer_idx: int, expert_idx: int, gpu_groups: dict) -> bool:
        """Insert; returns True if the cache now owns gpu_groups, False if refused
        (caller keeps ownership and must free it itself)."""
        size = self._group_bytes(gpu_groups)
        with self.lock:
            key = (layer_idx, expert_idx)
            if key in self.cache:
                return False
            if size > self.budget_bytes:
                return False  # single expert bigger than whole budget — refuse
            while self.current_usage + size > self.budget_bytes and self.cache:
                _ekey, evicted = self.cache.popitem(last=False)
                self.current_usage -= self._group_bytes(evicted)
                self.evictions += 1
                if self.evicted_keys is not None:
                    self.evicted_keys[_ekey] += 1
                del evicted  # drop GPU references so the allocator can reuse
            self.cache[key] = gpu_groups
            self.current_usage += size
            return True

    def drop(self, layer_idx: int, expert_idx: int) -> bool:
        """Remove a key that turned out to be unusable (e.g. a re-attach that
        failed structurally). NOT counted in self.evictions — that counter
        tracks budget-pressure evictions only, and this is a correctness
        removal of a stale/broken entry, not the LRU making room. Returns
        whether a key was actually removed."""
        with self.lock:
            key = (layer_idx, expert_idx)
            entry = self.cache.pop(key, None)
            if entry is None:
                return False
            self.current_usage -= self._group_bytes(entry)
            return True

    def set_budget(self, budget_bytes: int) -> int:
        """Change the budget and evict LRU entries until usage fits it. Returns how
        many were evicted -- counted in `evictions`, since this IS budget pressure
        (S12: the decode graphs' pool is charged to this tier)."""
        with self.lock:
            self.budget_bytes = int(budget_bytes)
            n = 0
            while self.current_usage > self.budget_bytes and self.cache:
                _ekey, evicted = self.cache.popitem(last=False)
                self.current_usage -= self._group_bytes(evicted)
                self.evictions += 1
                if self.evicted_keys is not None:
                    self.evicted_keys[_ekey] += 1
                del evicted  # drop GPU references so the allocator can reuse
                n += 1
            return n

    def evict_until_free(self, free_target_bytes: int) -> int:
        """Evict LRU entries until free VRAM would reach free_target_bytes, then
        return blocks to the driver. Used reactively during prefill, and by request
        admission before it refuses (S18): a prefill pass only reads the tier (peek),
        and a layer visit holds the entries it took, so evicting here has no
        correctness impact -- an evicted expert is simply uploaded again, and re-warms
        during decode. Both callers are counted in `prefill_evictions`.

        Reads free VRAM once, evicts enough BYTES to cover the deficit, then calls
        empty_cache() ONCE — dropping Python refs alone leaves blocks in PyTorch's
        caching allocator where mem_get_info still counts them used; only
        empty_cache() reclaims them, so a per-pop re-poll would never see free
        rise and would evict the whole cache. Returns bytes freed."""
        if not torch.cuda.is_available():
            return 0
        with self.lock:
            free, _ = torch.cuda.mem_get_info()
            deficit = free_target_bytes - free
            if deficit <= 0:
                return 0
            freed = 0
            while freed < deficit and self.cache:
                _key, evicted = self.cache.popitem(last=False)   # LRU
                n = self._group_bytes(evicted)
                self.current_usage -= n
                freed += n
                self.prefill_evictions += 1
                del evicted   # drop GPU refs so empty_cache can reclaim
        torch.cuda.empty_cache()   # outside the lock: realize the freed blocks
        return freed

    def reset_stats(self) -> None:
        """Zero hit/miss/eviction counters. Deliberately does NOT clear
        evicted_keys (the per-key eviction attribution used by the expert usage
        report): that mapping is meant to accumulate whole-run totals for the
        report to join against, so a per-turn `evict=` telemetry number reset
        here will legitimately read lower than evicted_keys' cumulative sum."""
        with self.lock:
            self.hits = self.misses = self.evictions = 0
            self._last_hits = self._last_misses = self._last_evictions = 0

    def stats(self) -> str:
        with self.lock:
            total = self.hits + self.misses
            rate = f"{self.hits / total:.0%}" if total > 0 else "n/a"
            return (f"{self.hits}hit/{self.misses}miss/{self.evictions}evict "
                    f"hit_rate={rate} "
                    f"prefill_evict={self.prefill_evictions} "
                    f"prefill_hit={self.prefill_hits} "
                    f"usage={self.current_usage / 1e9:.2f}GB/{self.budget_bytes / 1e9:.2f}GB")

    def delta_stats(self) -> str:
        with self.lock:
            dh = self.hits - self._last_hits
            dm = self.misses - self._last_misses
            de = self.evictions - self._last_evictions
            self._last_hits, self._last_misses, self._last_evictions = self.hits, self.misses, self.evictions
            total = dh + dm
            rate = f"{dh / total:.0%}" if total > 0 else "n/a"
            return f"{dh}hit/{dm}miss/{de}evict hit_rate={rate}"

    def clear(self) -> None:
        with self.lock:
            self.cache.clear()
            self.current_usage = 0


class LRUTensorCache:
    """
    Byte-budgeted LRU cache for arbitrary tensor dicts, keyed by string.

    Used for non-expert tensor caching (attention weights, norms, router gates)
    where keys are layer names like "model.layers.3". Prevents the unbounded
    dict growth that exhausted RAM on large MoE models.

    Thread-safe: single lock guards all mutations and reads.
    """

    def __init__(self, budget_bytes: int):
        self.budget_bytes = budget_bytes
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._sizes: dict[str, int] = {}  # key → byte size
        self.current_usage = 0
        self.lock = threading.Lock()

    def __contains__(self, key: str) -> bool:
        with self.lock:
            return key in self._cache

    def get(self, key: str) -> dict | None:
        with self.lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            return None

    def put(self, key: str, tensors: dict) -> None:
        raw_size = sum(t.nbytes for t in tensors.values())
        with self.lock:
            if key in self._cache:
                return
            # Evict LRU entries until there's room
            while self.current_usage + raw_size > self.budget_bytes and self._cache:
                evicted_key, _ = self._cache.popitem(last=False)
                self.current_usage -= self._sizes.pop(evicted_key, 0)
            if self.current_usage + raw_size > self.budget_bytes:
                return  # single entry exceeds budget — refuse
            self._cache[key] = tensors
            self._sizes[key] = raw_size
            self.current_usage += raw_size

    def clear(self) -> None:
        with self.lock:
            self._cache.clear()
            self._sizes.clear()
            self.current_usage = 0
