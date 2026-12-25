"""Cross-turn KV prefix caching (A1): reuse a session's KV cache across turns,
prefilling only the divergent tail. See
docs/superpowers/specs/2026-07-12-vaayu-prefix-caching-design.md."""
import threading


def longest_common_prefix(a: list, b: list) -> int:
    """Number of leading elements equal in both sequences."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


from collections import OrderedDict


class _Entry:
    __slots__ = ("token_ids", "cache", "nbytes", "spilled")
    def __init__(self, token_ids, cache, nbytes, spilled=False):
        self.token_ids = token_ids
        self.cache = cache
        self.nbytes = nbytes
        # KV spill: some of this entry's layers live in a spill file, not in
        # `nbytes` (which charges only what the entry holds in RAM).
        self.spilled = spilled


def _payload_spilled(payload) -> bool:
    """Whether a pooled payload keeps layers in a KV spill file: a
    SpillKVCache with spilled layers, or a CompressedKV whose detached spill
    state has some. Duck-typed, so this module imports neither."""
    layers = getattr(payload, "spilled_layers", None)
    if layers is not None:
        return bool(layers)
    state = getattr(payload, "spill_state", None)
    return state is not None and bool(state.submitted)


def _payload_spill_bytes(payload) -> int:
    """Disk bytes a pooled payload's KV spill file holds: a SpillKVCache's own
    file, or a CompressedKV's detached spill state's; 0 for anything else.
    Duck-typed, like `_payload_spilled`."""
    if hasattr(payload, "spill_disk_bytes"):
        return int(payload.spill_disk_bytes())
    f = getattr(getattr(payload, "spill_state", None), "file", None)
    return int(f.allocated_bytes) if f is not None else 0


def _release_payload(payload) -> None:
    """Close the KV spill file a payload leaving the pool owns: a SpillKVCache
    releases its file, a CompressedKV closes its spill state's; anything else
    owns none. Called on every pop that is NOT a checkout (a checkout hands the
    file to the request that popped it). Never raises: it runs inside the
    pool's own bookkeeping, after the entry is already gone, and a close that
    fails must not turn an eviction into an error. Announced instead."""
    try:
        if hasattr(payload, "release_spill"):
            payload.release_spill()
        else:
            state = getattr(payload, "spill_state", None)
            if state is not None:
                state.close()
    except Exception as e:      # noqa: BLE001 -- announced, never re-raised
        print(f"[Vaayu-Prefix] WARNING: closing a pooled entry's KV spill file failed "
              f"({type(e).__name__}: {e}); its disk space is freed when the process "
              f"exits.")


class PrefixCacheStore:
    """Thread-safe, byte-budgeted pool of per-session KV caches held in RAM
    between turns (A1). See the design spec for the reuse protocol."""

    def __init__(self, budget_bytes: int, auto_prefix_match: bool = True,
                 compress_bits: int | None = None):
        self.budget_bytes = budget_bytes
        self.auto_prefix_match = auto_prefix_match
        # None = store cache objects as-is (default, unchanged behaviour).
        # An int = TurboQuant-pack entries while they sit in the pool, so the
        # same budget holds ~2x more sessions at 8 bits. Compression happens
        # once per turn here, never on the decode path -- see
        # docs/superpowers/plans/2026-08-02-compress-on-evict-kv.md.
        self.compress_bits = compress_bits
        self.compressions = 0
        self.decompressions = 0
        self._pool: "OrderedDict[str, _Entry]" = OrderedDict()  # LRU order
        self._current_bytes = 0
        self._lock = threading.Lock()
        # Telemetry (chain step 4). Plain ints, mutated under _lock exactly like
        # the pool itself. Mirrors ExpertRAMCache's hits/misses/evictions; the
        # token counters exist because hit/miss alone reports 100% for a cache
        # that saved nothing (see the design spec's "Why token accounting").
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.matched_tokens = 0
        self.declines = 0
        self.lookup_tokens = 0
        # Hits served from ANOTHER session's entry, which are copied rather
        # than checked out. Counted separately because they are the expensive
        # kind (a copy of the matched prefix) and because a workload that is
        # mostly borrows is one where every session is re-prefilling most of
        # its own context -- visible here, invisible in hits/misses.
        self.borrows = 0
        # Lookups refused because the entry holds recurrent state and the match
        # would restore it at a length it does not describe (42-B). These are
        # MISSES, not failures: the request takes the full prefill it would have
        # taken before hybrids could reuse anything at all. Counted separately
        # because a workload that is mostly these is one where the hybrid prefix
        # cache is buying nothing, which hit_rate alone renders as healthy.
        self.recurrent_partial_misses = 0
        # Latch for the capacity warning below: once per store lifetime, not
        # once per eviction. The agentic workload re-stores every session every
        # turn, so per-eviction warning would emit hundreds of lines per run and
        # bury the first one.
        self._capacity_warned = False
        # The cap-driven twins of `evictions` / `_capacity_warned`, charged ONLY
        # by `set_budget`. Kept apart on purpose: the absence of the over-capacity
        # warning in a production log is the evidence that the pool stayed inside
        # its budget while the process was killed anyway. A shrink forced by the
        # cgroup burning that latch would destroy that inference for every later
        # run, and would conflate "the workload outgrew the pool" with "the
        # kernel squeezed the pool".
        self.cap_evictions = 0
        self._cap_warned = False

    def _select_locked(self, session_id, input_ids: list):
        """The entry `lookup` would serve for `input_ids`, and at what length.

        Called with `self._lock` held. Returns `(key, m, refused_one_length)`;
        `key` is None when nothing is servable, and `refused_one_length` says
        that was because a one-length entry was refused (`lookup` counts it as
        a recurrent partial miss, not a plain miss). Moves NO counter and
        allocates nothing.
        `lookup` and `peek_restore` both go through here, so they cannot
        disagree about which entry serves or at what length."""
        key = None
        if session_id is not None and session_id in self._pool:
            key = session_id
        if key is None and self.auto_prefix_match:
            # NOT gated on `session_id is None`. An explicit id that misses
            # used to skip this branch entirely, so NAMING a session and
            # missing was strictly worse than not naming it -- a full
            # prefill where a usable prefix was sitting in the pool. Prefix
            # reuse is this engine's largest measured lever (136-377x TTFT);
            # a silent path to zero reuse is a defect, not a nuance.
            best, best_m = None, 0
            for k, e in self._pool.items():
                m = longest_common_prefix(e.token_ids, input_ids)
                if m > best_m:
                    best, best_m = k, m
            key = best
        if key is None:
            return None, 0, False
        entry = self._pool[key]
        m = longest_common_prefix(entry.token_ids, input_ids)
        # A recurrent (linear-attention) entry is servable at exactly ONE
        # length: the L positions its conv/recurrent state summarises. The
        # KV half crops anywhere; the state half cannot be cropped at all,
        # because it is a fixed-size summary with no per-token history. The
        # caller's crop is min(m, prompt_len - 1) (_adopt_prefix_hit) and
        # crop() itself takes a min, so the cache lands on L whenever that
        # clamp is >= L. Refuse below it, and refuse any match that does not
        # consume the WHOLE entry -- the latter is also what keeps `borrowed`
        # False, so the raising copy_prefix stays unreachable. Stored entries
        # always satisfy L == len(token_ids) - 1 (the last sampled token was
        # never fed), so the second clause is an invariant guard: it fires
        # only if some future store breaks that relationship.
        # The same rule serves a cache that DECLARES itself one-length
        # (DeepSeek-V4's preallocated window, S34): it cannot be cropped
        # either, for a different reason, and `cache_is_one_length` is true
        # for both.
        from .batch import cache_is_one_length
        if cache_is_one_length(entry.cache):
            fed = entry.cache.get_seq_length()
            if (m < len(entry.token_ids)
                    or min(m, len(input_ids) - 1) < fed):
                return None, 0, True
        return key, m, False

    @staticmethod
    def _kv_layer_count(cache) -> int:
        """Layers of a live `cache` that store KV, read without allocating.
        `kv_layer_lengths()` when the cache has it; else the `key_cache`
        entries with a non-empty position dimension; else 0 (unknown -- a
        valid answer, the caller then skips its per-layer refinement). Some
        poolable caches (DeepSeek-V4's one-length window) expose neither."""
        if hasattr(cache, "kv_layer_lengths"):
            return len(cache.kv_layer_lengths())
        try:
            return len([t for t in cache.key_cache if t.shape[-2] > 0])
        except (AttributeError, TypeError, IndexError):
            return 0

    def peek_restore(self, session_id, input_ids: list) -> tuple[int, int, int, bool]:
        """What `lookup` would serve, without serving it: `(match_len,
        cap_start, n_kv_layers, compressed)`, or `(0, 0, 0, False)` when
        nothing is servable.

        `cap_start` is the capacity a restore allocates (`max(seq_lens)` for a
        compressed entry, else the live cache's length) and `n_kv_layers` the
        number of layers that store KV. `cap_start` is exact for a checked-out
        entry but an UPPER BOUND for a borrowed hit, where `lookup` copies only
        the matched prefix. `compressed` is whether THIS entry is packed (it
        needs a rebuild on restore), not whether the store would compress.
        Non-destructive: no pop, no counters, no allocation -- a compressed
        entry is NOT rebuilt. Selection is `_select_locked`, the same code
        `lookup` runs."""
        with self._lock:
            key, m, _ = self._select_locked(session_id, input_ids)
            if key is None:
                return 0, 0, 0, False
            cache = self._pool[key].cache
            from .kv_compress import CompressedKV
            if isinstance(cache, CompressedKV):
                return (m, max(cache.seq_lens),
                        len([s for s in cache.seq_lens if s > 0]), True)
            return m, cache.get_seq_length(), self._kv_layer_count(cache), False

    @staticmethod
    def _borrows(key, session_id, m: int, entry) -> bool:
        """Whether `lookup` serves `entry` (pooled under `key`, matched for `m`
        tokens) as a BORROW -- a copy, the entry staying pooled -- rather than
        checking it out. `lookup` explains the rule; `peek_spill_reuse` asks the
        same question, so both read it from here."""
        return key != session_id and m < len(entry.token_ids)

    def peek_spill_reuse(self, session_id, input_ids: list):
        """For KV-spill disk admission: `(key, reused_bytes)`. `key` is the pool
        key `lookup` would serve for `input_ids` (None: nothing). `reused_bytes`
        is the spill-file bytes the request takes over with it: the entry's own
        file on a checkout, whose regions the request writes into again; 0 on a
        borrow, which copies onto a NEW file, and for an entry with no spill file.
        Non-destructive (no pop, no counters, nothing allocated), selected by
        `_select_locked` like `peek_key`; takes `_lock` itself."""
        with self._lock:
            key, m, _ = self._select_locked(session_id, input_ids)
            if key is None:
                return None, 0
            entry = self._pool[key]
            if self._borrows(key, session_id, m, entry):
                return key, 0
            return key, _payload_spill_bytes(entry.cache)

    def lookup(self, session_id, input_ids: list, device=None):
        """Return (cache_or_None, match_len). A hit REMOVES the entry from the
        pool (checked out to the in-flight request); store() re-inserts it."""
        with self._lock:
            self.lookup_tokens += len(input_ids)
            key, m, refused = self._select_locked(session_id, input_ids)
            if key is None:
                self.misses += 1
                if refused:
                    self.recurrent_partial_misses += 1
                return None, 0
            entry = self._pool[key]
            self.hits += 1
            self.matched_tokens += m
            # BORROWED, not checked out. A hit removes the entry because the
            # caller crops it and writes its own decode tokens in -- correct for
            # your OWN context, destructive across sessions: `store` then
            # re-inserts it under the BORROWER's id and the owner's context is
            # gone. Two agents sharing a system prompt therefore destroyed each
            # other's cache every turn, reported as hits with zero evictions.
            # Measured on MiniMax-M2.7 at ~4.17k tokens: the session that kept
            # its entry prefilled 59 new positions (TTFT 15.0 s), the one that
            # lost it prefilled 4172 (190.0 s). So a borrower gets a COPY of the
            # matched prefix -- which is all it matched, and cropping is its next
            # move anyway -- and the owner keeps its entry.
            # Not "someone else's entry" but "an entry this prompt does not
            # fully contain". A prompt that consumes the WHOLE entry is a
            # continuation: it will store a superset back, which still serves
            # the original owner as a complete prefix, so checking it out loses
            # nobody anything -- and that is the unnamed single-user path, where
            # each turn hashes to a fresh id and would otherwise copy forever.
            borrowed = self._borrows(key, session_id, m, entry)
            from .kv_compress import CompressedKV
            if isinstance(entry.cache, CompressedKV):
                if device is None:
                    raise ValueError(
                        f"session {key!r} is stored compressed; lookup() needs a "
                        f"device= to rebuild it. Returning the packed container "
                        f"would hand the caller indices in place of values.")
                from .kv_compress import decompress_cache
                self.decompressions += 1
                # Already a fresh object, so a borrow costs nothing extra here --
                # except a KV spill file: a borrow copies the owner's spilled
                # positions onto a file of its own (borrow=True), a checkout
                # takes the entry's file over.
                rebuilt = decompress_cache(entry.cache, device, borrow=borrowed)
                if borrowed:
                    self.borrows += 1
                    self._pool.move_to_end(key)
                    return rebuilt, m
                self._pool.pop(key)
                self._current_bytes -= entry.nbytes
                return rebuilt, m
            if borrowed:
                self.borrows += 1
                self._pool.move_to_end(key)     # actively useful: keep it MRU
                return entry.cache.copy_prefix(m), m
            self._pool.pop(key)
            self._current_bytes -= entry.nbytes
            return entry.cache, m

    def peek_match(self, session_id, input_ids: list) -> int:
        """Longest prefix this pool COULD serve for `input_ids`. Non-destructive.

        `lookup()` POPS on a hit -- the entry is checked out to the in-flight
        request and only `store()` puts it back -- so it cannot be used to ask
        "how much would this request save?" before deciding anything. This
        answers exactly that and changes nothing: no pop, no counters, so a
        peek can never show up in the hit rate as reuse that did not happen.

        Same key selection `lookup()` uses -- named session first, then the
        best auto-match -- so the two cannot disagree about which entry would
        serve. Used by the server's batch formation (spec 4.3) to compare what
        batching would throw away against what it would buy.
        """
        with self._lock:
            if session_id is not None and session_id in self._pool:
                return longest_common_prefix(
                    self._pool[session_id].token_ids, input_ids)
            if not self.auto_prefix_match:
                return 0
            best_m = 0
            for e in self._pool.values():
                m = longest_common_prefix(e.token_ids, input_ids)
                if m > best_m:
                    best_m = m
            return best_m

    def peek_key(self, session_id, input_ids: list):
        """The POOL KEY `lookup` would serve for `input_ids`, or None when
        nothing is servable. Non-destructive: no pop, no counters, nothing
        allocated -- `peek_match`'s sibling, answering which entry rather than
        how much.

        `_select_locked` is the one place `lookup` and `peek_restore` agree on
        that choice, so this cannot disagree with either. It exists because a
        caller that wants to PROTECT the entry about to be reused cannot derive
        the key itself: an unnamed turn is pooled under `_auto_session_id(ids)`,
        a named one that misses can still be served by another session's entry
        through auto-matching, and only `_select_locked` knows which.

        Same locking convention as `peek_match`: takes `_lock` itself, so never
        call it while holding `_lock` (it is non-reentrant)."""
        with self._lock:
            return self._select_locked(session_id, input_ids)[0]

    def store(self, session_id: str, token_ids: list, cache) -> None:
        """Pool `cache` for `session_id`, making room BEFORE the host copy.

        Three phases. (1) Predict the entry's pooled size outside the lock: the
        pool's measured bytes/token times this prompt's length when the pool has
        entries, else `cache.resident_bytes()` when the cache offers it, else
        nothing (no pre-eviction, exactly the old behaviour). The measured rate
        is preferred over the bound on purpose: under PREFIX_COMPRESS=9 the bound
        over-states by ~1.63x (2.000 vs ~1.19 B/element), which at the pressure
        point is a whole session of needless eviction. (2) Under the lock, drop
        this session's own entry (it is replaced unconditionally) and evict LRU
        down to `budget - predicted`. (3) Copy, insert at the REAL size, then
        the post-insert eviction as before, which absorbs a prediction error.

        Behaviour change, deliberate: if the copy raises after phase 2, the
        session's old entry is already gone, where it used to survive. Under
        budget pressure the cost is one full prefill for that session -- what
        the eviction would have cost anyway. With budget to spare it is a real
        loss: a borrowed lookup() hit leaves its source entry in the pool, and
        when this store resolves to that same id a failed copy now deletes a
        VALID entry. Accepted. The benefit is that the peak never holds old +
        new: in run logs/run-2026-12-04T08-38-15Z a 27,725-token store() copied
        on top of a pool already at budget and the process was killed at
        28.25 GB of a 30.06 GB cgroup.

        Phase 2 evicts with `floor=0`: the own-entry pop can leave exactly one
        OTHER entry, and the one-entry floor would then free nothing, leaving a
        peak of that entry + the new copy. Phase 3 evicts that same entry anyway
        (the pool is then {other, own_new}, two entries), so phase 2 only
        changes WHEN, not whether. Budget 0 still ends with one entry.

        That `floor=0` is also the ONE path on which the pool's "at least one
        entry at any budget" rule is transiently broken to ZERO: phase 2 pops
        this session's own entry and may then evict every other, so a copy that
        raises there -- plausible precisely under the host-memory pressure this
        evict-before-insert exists for -- leaves the pool empty where before it
        kept one entry. Deliberate, and the right trade: the bytes are freed,
        which is the point, and the next turn of each dropped session re-fills
        the pool at one full prefill each."""
        incoming = None
        rate = self.measured_bytes_per_token()
        if _payload_spilled(cache):
            # KV spill: the spilled layers stay in their file, so the entry costs
            # RAM for its resident layers and tails only -- not the rate an
            # unspilled entry of this length measured.
            incoming = cache.resident_bytes()
        elif rate is not None:
            incoming = int(len(token_ids) * rate)
        elif hasattr(cache, "resident_bytes"):
            incoming = cache.resident_bytes()
        with self._lock:
            if session_id in self._pool:
                old = self._pool.pop(session_id)
                self._current_bytes -= old.nbytes
                # Never the cache being stored: a store of the object this id
                # already holds would close the file it is about to pool.
                if old.cache is not cache:
                    _release_payload(old.cache)
            _evicted_early = (incoming is not None and self._evict_to_locked(
                self.budget_bytes - incoming, frozenset(), floor=0) > 0)
        if self.compress_bits is None:
            cache.to_cpu()
            payload, nbytes = cache, cache.resident_bytes()
        else:
            # Compress-on-evict: once per turn, off the decode path entirely.
            from .kv_compress import compress_cache
            payload = compress_cache(cache, bits_total=self.compress_bits)
            nbytes = payload.nbytes
            self.compressions += 1
        with self._lock:
            if session_id in self._pool:
                # A concurrent store() for the same session landed meanwhile.
                old = self._pool.pop(session_id)
                self._current_bytes -= old.nbytes
                if old.cache is not cache and old.cache is not payload:
                    _release_payload(old.cache)
            self._pool[session_id] = _Entry(list(token_ids), payload, nbytes,
                                            spilled=_payload_spilled(payload))
            self._current_bytes += nbytes
            # Budget pressure in EITHER phase is the one-shot warning's signal:
            # phase 2 now does most of the evicting, phase 3 only the remainder.
            _evicted_here = self._evict_to_locked(
                self.budget_bytes, frozenset()) > 0 or _evicted_early
            if _evicted_here and not self._capacity_warned:
                self._capacity_warned = True
                self._warn_over_capacity(nbytes)

    def _evict_to_locked(self, target: int, protect: frozenset, *,
                         cap_driven: bool = False, floor: int = 1) -> int:
        """Evict LRU entries while the pool holds more than `target` bytes,
        skipping keys in `protect` and never going below `floor` entries
        (default one; `store()`'s pre-copy phase passes 0). Returns the
        bytes evicted. Called with `_lock` held.

        One pass over the LRU order, so it terminates even when every entry is
        protected. `store()` calls it with the default `cap_driven=False` and
        keeps charging `evictions`; `set_budget` passes True and charges
        `cap_evictions` (see `__init__` for why the two never mix). The loop
        cannot tell its callers apart, so the call site says which it is."""
        freed = 0
        for key in list(self._pool):
            if self._current_bytes <= target or len(self._pool) <= floor:
                break
            if key in protect:
                continue
            ev = self._pool.pop(key)
            self._current_bytes -= ev.nbytes
            freed += ev.nbytes
            _release_payload(ev.cache)
            if cap_driven:
                self.cap_evictions += 1
            else:
                self.evictions += 1
        return freed

    def release_spilled_entries(self, target_free: int, io, protect=frozenset()) -> int:
        """Evict pooled entries that keep layers in a KV spill file, LRU first,
        until the spill disk budget has `target_free` bytes free
        (`io.disk_budget_bytes - io.disk_used_bytes()`), skipping the keys in
        `protect`. Returns the spill-file bytes freed. Entries with no spill
        file are left alone: they hold no disk. Admission calls this before
        refusing a request for disk (`vaayu_base.assert_spill_disk_fits`, which
        protects the entry the request will be served); counted as evictions."""
        freed = 0
        with self._lock:
            for key in [k for k, e in self._pool.items() if e.spilled and k not in protect]:
                if int(io.disk_budget_bytes) - int(io.disk_used_bytes()) >= int(target_free):
                    break
                ev = self._pool.pop(key)
                self._current_bytes -= ev.nbytes
                before = int(io.disk_used_bytes())
                _release_payload(ev.cache)
                freed += before - int(io.disk_used_bytes())
                self.evictions += 1
        return freed

    def set_budget(self, new_bytes: int, *, evict_to: int | None = None,
                   protect=()) -> int:
        """Re-budget the pool and evict LRU down to `evict_to` (default: the new
        budget), skipping `protect`. Returns the bytes evicted.

        `evict_to` is clamped into [0, new_bytes]: a target above the budget would
        leave the pool over it, and a negative one means nothing. The pool keeps
        at least one entry at any budget, budget 0 included -- the degraded but
        working state `vaayu_base.py` documents. Counts on `cap_evictions` and
        warns at most once through `_cap_warned`; never touches `evictions` or
        `_capacity_warned`."""
        new_bytes = max(0, int(new_bytes))
        target = new_bytes if evict_to is None else min(max(0, int(evict_to)), new_bytes)
        with self._lock:
            self.budget_bytes = new_bytes
            before = self.cap_evictions
            freed = self._evict_to_locked(target, frozenset(protect),
                                          cap_driven=True)
            if self.cap_evictions > before and not self._cap_warned:
                self._cap_warned = True
                # History (kept out of the user-facing text): measured in
                # logs/run-2026-12-04T08-38-15Z, a store() on a pool already at
                # budget was SIGKILLed at 28.25 GB of a 30.06 GB cgroup cap.
                print(f"[Vaayu-Prefix] WARNING: prefix pool shrunk to "
                      f"{self._current_bytes / 1e9:.2f} GB (budget "
                      f"{new_bytes / 1e9:.2f} GB, target {target / 1e9:.2f} GB); "
                      f"{len(self._pool)} session(s) kept. The memory cap this "
                      f"process runs under (its cgroup's memory.max/high) leaves "
                      f"less room for the pool than it was holding, so it handed "
                      f"bytes back rather than let the kernel kill the process. "
                      f"This is not the capacity warning (the workload outgrowing "
                      f"the pool): raise the cgroup memory cap or lower "
                      f"max_seq_len. Cross-turn reuse for the evicted sessions is "
                      f"lost. Further shrinks are counted in cap_evict, not "
                      f"repeated.")
        return freed

    def drop(self, session_id: str) -> None:
        """Forget this session's entry, if the pool holds one.

        For a `store()` that failed partway: the pool must not keep a
        half-converted cache (some layers on CPU, some still on CUDA), and
        `_current_bytes` must not drift by the size of an entry that is no
        longer there. Not an eviction -- nothing was displaced -- so no counter
        moves.
        """
        with self._lock:
            entry = self._pool.pop(session_id, None)
            if entry is not None:
                self._current_bytes -= entry.nbytes
                _release_payload(entry.cache)

    def _warn_over_capacity(self, sess_bytes: int) -> None:
        """Announce that the pool is over capacity, on the first budget-pressure
        eviction. Called under _lock.

        A budget-pressure eviction is unambiguous — the loop above only runs when
        the pool is over budget — and it is the moment cross-turn reuse stops
        working. Measured on-device (Plan J Task 4): one session past capacity
        does not cost a proportional share of the reuse, it costs ALL of it. At
        K=7 against a pool holding 5-6, the final round scored 0 hits, not 5,
        because each recomputed session's re-store cascade-evicts the ones before
        it. Round-2 TTFT stayed at the cold 352 s against 9.8 s at K=6.

        Everything printed is derived from this pool's own state (CLAUDE.md §5):
        the budget it was constructed with and the size of the session just
        stored. No model constant appears here — the two on-device geometries
        differ by ~30% per session and their pool budgets by ~2.7x.
        """
        capacity = int(self.budget_bytes // sess_bytes) if sess_bytes else 0
        if self.compress_bits is None:
            remedy = ("Set prefix_compress=9 to pack pooled KV (~0.61x, so roughly "
                      "1.6x the sessions) — measured cost is ~0.7s of TTFT on the "
                      "hit path, against a full cold prefill if you thrash.")
        else:
            remedy = (f"Pooled KV is already compressed at {self.compress_bits} bits, "
                      f"so the remaining levers are fewer concurrent sessions or less "
                      f"context per session.")
        print(f"[Vaayu-Prefix] WARNING: prefix pool over capacity — evicting under "
              f"budget pressure. Budget {self.budget_bytes / 1e9:.2f} GB holds "
              f"{capacity} session(s) at this session's measured "
              f"{sess_bytes / 1e9:.2f} GB; beyond that, cross-turn reuse collapses to "
              f"zero rather than degrading, because each session's re-store evicts "
              f"the others. {remedy} Run tune_advisor.py with "
              f"POOL_BUDGET_GB={self.budget_bytes / 1e9:.2f} for the full trade-off. "
              f"(a real capacity limit, not a bug)")

    def resident_bytes(self) -> int:
        """Host bytes the pool holds right now, read under the lock. The one
        public door to `_current_bytes`, so no other module reaches into it.

        Do NOT call this while holding `_lock`: the lock is a plain
        non-reentrant `threading.Lock`, so it deadlocks. Inside a locked section
        read `self._current_bytes` directly."""
        with self._lock:
            return self._current_bytes

    def measured_bytes_per_token(self):
        """Pooled host bytes per token across every live entry, or None when
        the pool holds no tokens. Total bytes over total tokens, not a mean of
        per-entry rates: a 50-token entry and a 20,000-token entry carry the
        same per-layer fixed overhead. Entries that keep layers in a KV spill
        file are left out: their RAM is not a per-token figure (it stops
        growing on the spilled layers), so they would under-price the next
        unspilled entry."""
        with self._lock:
            live = [e for e in self._pool.values() if not e.spilled]
            tokens = sum(len(e.token_ids) for e in live)
            if tokens == 0:
                return None
            return sum(e.nbytes for e in live) / tokens

    def fixed_bytes_per_entry(self, kv_bytes_per_token: int):
        """Host bytes a pooled entry costs ON TOP of its KV, or None when the
        pool holds nothing to measure it from.

        `store()` charges an uncompressed entry `cache.resident_bytes()`, which
        is the entry's KV PLUS whatever fixed-size state the cache carries --
        on a hybrid model, the conv/recurrent state of every linear-attention
        layer, which does not grow with context. An analytic per-token figure
        (`pooled_kv_bytes_per_token`) is KV only, so a caller pricing an entry
        from it needs this term as well or it prices the entry below what the
        pool charged for it.

        Derived, never assumed (CLAUDE.md §5): the residual of this pool's own
        entries against the per-token figure the caller is using. `max` across
        entries because one model per process means every entry carries the same
        term, and a short entry measures it least reliably; floored at 0 so a
        per-token figure above an entry's real cost cannot read as a credit that
        WIDENS a chain. An entry holds `len(token_ids) - 1` positions -- the last
        sampled token was never fed through the model.

        For the UNCOMPRESSED pool only: a compressed entry's payload is a packed
        container whose bytes are not `tokens * kv_bytes_per_token` at all, so
        the residual means nothing there. `_build_prefix_store` drops compression
        on every cache that carries a fixed term, so the two never meet.
        """
        with self._lock:
            if not self._pool:
                return None
            return max(max(0, e.nbytes - max(0, len(e.token_ids) - 1)
                           * int(kv_bytes_per_token))
                       for e in self._pool.values())

    def stats(self) -> str:
        """One grep-able line: pool hit/miss/evict, plus the share of requested
        prompt tokens the cache let us skip.

        Both rates render "n/a" rather than dividing by zero when nothing has
        been looked up yet.

        NOTE on precision: matched_tokens records the raw match length computed
        here, and the caller hands back whatever its crop did not keep
        (`record_adopted_match`, called from `_adopt_prefix_hit`), so `saved`
        counts positions the model did NOT have to run. Two things take
        positions off the raw match and both come back: the clamp that leaves
        at least one token for the model to run when the new prompt is a
        complete prefix of the cached one, and the one position an entry's
        `token_ids` run past its cache (the last sampled token was never fed).
        Deciding those stays in the caller on purpose -- needing a token to run
        is a generation concern, not a caching one -- but the correction does
        not, because the counter lives here.

        NOTE on hit_rate asymmetry: "hit" means different things on the two
        lookup() paths. On a named session, the key is set whenever the
        session's entry exists in the pool, so a session whose context fully
        diverged still counts as a HIT with 0 matched_tokens (check `saved`
        for the real payoff). On an anonymous lookup (session_id=None, the
        default `generate()` call shape), the key is only set when some pool
        entry shares at least one token, so the same "entry present, nothing
        shared" case counts as a MISS. A mixed workload's hit_rate is
        therefore not directly comparable across the two modes.
        """
        with self._lock:
            total = self.hits + self.misses
            rate = f"{self.hits / total:.0%}" if total > 0 else "n/a"
            saved = (f"{self.matched_tokens / self.lookup_tokens:.0%}"
                     if self.lookup_tokens > 0 else "n/a")
            out = (f"{self.hits}hit/{self.misses}miss/{self.evictions}evict "
                   f"hit_rate={rate} "
                   f"saved={self.matched_tokens}/{self.lookup_tokens} tok ({saved})")
            if self.borrows:
                # Hits served by COPYING another session's prefix. Worth its own
                # number: a workload that is mostly borrows is one where every
                # session keeps re-prefilling its own context, which hit_rate
                # alone renders as a healthy 75%.
                out += f" borrow={self.borrows}"
            if self.declines:
                out += f" declined={self.declines}"
            if self.cap_evictions:
                out += f" cap_evict={self.cap_evictions}"
            if self.recurrent_partial_misses:
                out += f" recurrent_partial={self.recurrent_partial_misses}"
            if self.compress_bits is not None:
                out += (f" compress={self.compress_bits}b "
                        f"{self.compressions}pack/{self.decompressions}unpack")
            return out

    def record_declined_restore(self, matched: int, *, counted_hit: bool = True,
                                prompt_len: int = 0) -> None:
        """Account for a restore the caller's VRAM admission declined.

        With `counted_hit=True` (the default), lookup() already counted a HIT
        before the caller's admission ran, so take it back: a declined restore
        prefills in full, so it is a MISS, and leaving the hit in place makes
        requests.jsonl claim `prefix_hit: true` with a full match for a request
        that re-prefilled everything. `declines` keeps the signal from being
        erased.

        With `counted_hit=False` the decline came BEFORE lookup() ran, so
        there is no hit to take back and no matched count to subtract; the
        miss is simply counted, and `prompt_len` (the prompt's token count)
        advances `lookup_tokens` as the skipped lookup() would have."""
        with self._lock:
            if counted_hit:
                self.hits -= 1
                self.matched_tokens -= matched
            else:
                self.lookup_tokens += prompt_len
            self.misses += 1
            self.declines += 1

    def record_adopted_match(self, matched: int, adopted: int) -> None:
        """Take back the matched positions the caller's crop did not keep.

        `lookup` counts the RAW match. The caller then crops the cache to it,
        and the cache can land SHORT: an entry's `token_ids` run one past its
        cache (the last sampled token was never fed through a forward), so a
        match that consumes the WHOLE entry asks for one position more than
        exists, and `crop` -- length-only, with its own `min` -- silently gives
        the shorter answer. The forward is unaffected, because the engine
        prefills `input_ids[:, kv.get_seq_length():]`; only the COUNT was
        wrong, and four reported figures read off it: the wire's
        `usage.prompt_tokens_details.cached_tokens` and `requests.jsonl`'s
        `prefix_match_tokens`, `new_positions` and `matched_fraction`
        (CACHED-TOKENS-ONE-LENGTH-OVERREPORT, 2026-12-08). A one-length /
        recurrent entry is served only by a whole-entry match, so it hit this
        on EVERY continuation; an ordinary entry hits it whenever the new
        prompt contains the previous reply's last token too.

        `hits` does not move: a hit that served `adopted` positions is a real
        hit, and `declines` would claim a full prefill that did not happen.
        Only the token count is corrected. Idempotent for a caller that kept
        everything it matched -- `adopted >= matched` is a no-op, so the call
        is unconditional at the one site that owes it.
        """
        if adopted >= matched:
            return
        with self._lock:
            self.matched_tokens -= (matched - adopted)

    def reset_stats(self) -> None:
        """Zero the counters, leaving the pool untouched. Called between
        measurement rounds so one round's hit count is measured clean, without
        the previous round's guaranteed-miss cold pass polluting it (same role
        as ExpertRAMCache.reset_stats at the prefill->decode boundary).

        NOTE: when enable_kv_persist=True, kv_persist.py's disk-restore path
        calls store.store() during model construction, before any harness
        obtains its handle — so load-time evictions can already be nonzero by
        the time a caller first reads stats() or calls reset_stats(). A
        "[R0] ...Nevict" line is not necessarily round 0's own activity."""
        with self._lock:
            self.hits = 0
            self.misses = 0
            self.evictions = 0
            self.cap_evictions = 0
            self.matched_tokens = 0
            self.lookup_tokens = 0
            self.declines = 0
            self.borrows = 0
            self.recurrent_partial_misses = 0
            self.compressions = 0
            self.decompressions = 0


def restore_on_abort(store, session_id: str, token_ids: list, cache,
                     prefix_len: int) -> bool:
    """Put a checked-out prefix entry back after a turn died mid-flight.

    lookup() POPS an entry and store() only re-inserts it once generate()
    returns, so an aborted turn -- an SSE client disconnecting, a cancellation,
    an OOM -- loses that entry PERMANENTLY. A single-user script never hits
    this; a server hits it constantly.

    The adopted cache was mutated by however many forward passes completed, so
    it is CROPPED back to a length whose tokens are known before being stored.
    Re-storing the mutated cache against the original token list would be
    corruption, which is worse than losing the entry.

    That length is one EVERY KV layer holds. A forward that dies inside layer k
    has appended this turn's positions to layers 0..k and not to the rest, and
    the adopted cache can itself be one position short of `prefix_len` (the
    stored turn's last sampled token is never fed). `get_seq_length()` reads the
    FIRST KV layer, so cropping to min(prefix_len, it) stored a ragged entry --
    measured on Llama-3.2-1B through the server (I4, 2026-10-08): layers 0-8 at
    88, layers 9-15 at 87, and the client's retry answered from it.

    A cache servable at one length only (`cache_is_one_length`) is never
    restored, whatever its lengths say. A recurrent (linear-attention) state is
    a fixed-size summary that a forward advances before any KV length moves: on
    Qwen3-Next an abort inside layer 1 left every KV length at the adopted value
    while the state had consumed the turn, and restoring it made the client's
    retry diverge in 95 of 172 cache tensors (I4). DeepSeek-V4's attention
    writes its Compressor / Indexer state before it advances the layer's length
    -- the same shape. Dropping costs that session's next turn a full prefill.

    Not always a pool no-op on failure: it goes through `store()`, which drops
    this session's own entry before the copy, so a failed restore can delete an
    entry that was already pooled under this id.

    Never raises: this runs on an exception path, and a failure here would
    replace the real error the caller is about to re-raise. Returns True only
    when an entry actually went back. A cache it does NOT put back has its KV
    spill file (if any) released here, since nothing else holds it.
    """
    if store is None or prefix_len <= 0:
        _release_payload(cache)
        return False
    try:
        from .batch import cache_holds_recurrent_state, cache_is_one_length
        if cache_is_one_length(cache):
            why = ("its recurrent (linear-attention) state advances before any "
                   "KV length does, so no length can vouch for it"
                   if cache_holds_recurrent_state(cache) else
                   "its cache is servable at one length only and cannot vouch "
                   "for its state after an interrupted forward")
            print(f"[Vaayu-Prefix] WARNING: aborted turn on session "
                  f"{session_id!r}: {why}; dropping the entry. The next turn "
                  f"prefills in full.")
            _release_payload(cache)
            return False
        lengths = (cache.kv_layer_lengths() if hasattr(cache, "kv_layer_lengths")
                   else None) or [cache.get_seq_length()]
        keep = min([int(prefix_len), *(int(n) for n in lengths)])
        if keep <= 0:
            _release_payload(cache)
            return False
        cache.crop(keep)
        store.store(session_id, list(token_ids[:keep]), cache)
        return True
    except Exception as e:
        print(f"[Vaayu-Prefix] WARNING: could not restore session {session_id!r} "
              f"after an aborted turn ({type(e).__name__}: {e}); the pool loses "
              f"this entry and the next turn will prefill in full.")
        _release_payload(cache)
        return False
