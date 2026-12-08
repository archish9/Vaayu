from vaayu.prefix_cache import longest_common_prefix


def test_lcp_identical():
    assert longest_common_prefix([1, 2, 3], [1, 2, 3]) == 3


def test_lcp_partial():
    assert longest_common_prefix([1, 2, 3, 9], [1, 2, 3, 8, 8]) == 3


def test_lcp_none():
    assert longest_common_prefix([5, 1], [4, 1]) == 0


def test_lcp_empty():
    assert longest_common_prefix([], [1, 2]) == 0
    assert longest_common_prefix([1, 2], []) == 0


def test_lcp_one_is_prefix_of_other():
    assert longest_common_prefix([1, 2], [1, 2, 3, 4]) == 2


from vaayu.prefix_cache import PrefixCacheStore


class _FakeCache:
    """Stands in for FP8DynamicCache: tracks bytes + records to_cpu()."""
    def __init__(self, nbytes):
        self._nbytes = nbytes
        self.on_cpu = False
    def resident_bytes(self):
        return self._nbytes
    def to_cpu(self):
        self.on_cpu = True
    def copy_prefix(self, length):
        """Lending a prefix to another session copies it (2026-09-09). Any
        cache the pool holds owes this method."""
        out = _FakeCache(self._nbytes)
        out.on_cpu = self.on_cpu
        out.copied_from = self
        out.copied_len = length
        return out


def test_store_lookup_session_hit():
    s = PrefixCacheStore(budget_bytes=10_000)
    c = _FakeCache(1000)
    s.store("s1", [1, 2, 3, 4], c)
    assert c.on_cpu                                 # moved to RAM on store
    kv, m = s.lookup("s1", [1, 2, 3, 9, 9])
    assert kv is c and m == 3


def test_lookup_miss_returns_none():
    s = PrefixCacheStore(budget_bytes=10_000)
    assert s.lookup("nope", [1, 2, 3]) == (None, 0)


def test_auto_prefix_match_when_no_session():
    s = PrefixCacheStore(budget_bytes=10_000, auto_prefix_match=True)
    s.store("s1", [1, 2, 3, 4], _FakeCache(500))
    s.store("s2", [1, 2, 9, 9], _FakeCache(500))
    kv, m = s.lookup(None, [1, 2, 3, 7])           # best LCP is s1 (len 3)
    assert m == 3


def test_auto_match_off_no_session_is_miss():
    s = PrefixCacheStore(budget_bytes=10_000, auto_prefix_match=False)
    s.store("s1", [1, 2, 3], _FakeCache(500))
    assert s.lookup(None, [1, 2, 3]) == (None, 0)


def test_budget_evicts_lru():
    s = PrefixCacheStore(budget_bytes=1500)
    s.store("s1", [1], _FakeCache(1000))
    s.store("s2", [2], _FakeCache(1000))           # over budget -> evict s1
    assert s.lookup("s1", [1]) == (None, 0)
    kv, _ = s.lookup("s2", [2])
    assert kv is not None


def test_lookup_checks_out_entry():
    s = PrefixCacheStore(budget_bytes=10_000)
    s.store("s1", [1, 2, 3], _FakeCache(500))
    s.lookup("s1", [1, 2, 3])                       # checked out
    assert s.lookup("s1", [1, 2, 3]) == (None, 0)   # gone until next store


def test_counters_start_at_zero():
    s = PrefixCacheStore(budget_bytes=10_000)
    assert (s.hits, s.misses, s.evictions) == (0, 0, 0)
    assert (s.matched_tokens, s.lookup_tokens) == (0, 0)


def test_miss_counts_lookup_tokens_only():
    s = PrefixCacheStore(budget_bytes=10_000)
    s.lookup("nope", [1, 2, 3])
    assert s.misses == 1
    assert s.hits == 0
    assert s.lookup_tokens == 3
    assert s.matched_tokens == 0


def test_hit_counts_matched_tokens():
    s = PrefixCacheStore(budget_bytes=10_000)
    s.store("s1", [1, 2, 3, 4], _FakeCache(1000))
    s.lookup("s1", [1, 2, 3, 9, 9])          # shares 3 of 5 requested tokens
    assert s.hits == 1
    assert s.misses == 0
    assert s.matched_tokens == 3
    assert s.lookup_tokens == 5


def test_degenerate_hit_shows_full_hit_rate_but_no_savings():
    """A session whose context fully diverged still hits the pool but saves
    nothing. hit_rate must read 100% while saved reads 0% — this is exactly
    why token accounting exists alongside hit/miss."""
    s = PrefixCacheStore(budget_bytes=10_000)
    s.store("s1", [1, 2, 3, 4], _FakeCache(1000))
    s.lookup("s1", [9] * 100)                # entry found, zero tokens shared
    assert s.hits == 1
    assert s.matched_tokens == 0
    out = s.stats()
    assert "hit_rate=100%" in out
    assert "saved=0/100 tok (0%)" in out


def test_auto_match_shared_tokens_counts_hit():
    """session_id=None with an entry that shares tokens: counts a HIT and
    matched_tokens equals the shared-prefix length (best_m > 0 path)."""
    s = PrefixCacheStore(budget_bytes=10_000, auto_prefix_match=True)
    s.store("s1", [1, 2, 3, 4], _FakeCache(1000))
    kv, m = s.lookup(None, [1, 2, 3, 9])
    assert kv is not None and m == 3
    assert s.hits == 1
    assert s.misses == 0
    assert s.matched_tokens == 3


def test_auto_match_zero_shared_tokens_counts_miss():
    """session_id=None with an entry that shares ZERO tokens: counts a MISS,
    unlike the named-session path (test_degenerate_hit_shows_full_hit_rate_
    but_no_savings) where the same situation counts as a HIT. This pins the
    documented asymmetry rather than leaving it accidental."""
    s = PrefixCacheStore(budget_bytes=10_000, auto_prefix_match=True)
    s.store("s1", [1, 2, 3, 4], _FakeCache(1000))
    kv, m = s.lookup(None, [9] * 100)
    assert kv is None and m == 0
    assert s.hits == 0
    assert s.misses == 1
    assert s.matched_tokens == 0


def test_evictions_counted_once_per_dropped_entry():
    """One store() call can drop several entries; each is a lost reuse."""
    s = PrefixCacheStore(budget_bytes=1000)
    s.store("s1", [1], _FakeCache(300))
    s.store("s2", [2], _FakeCache(300))
    s.store("s3", [3], _FakeCache(300))      # 900 bytes resident, still under
    assert s.evictions == 0
    s.store("s4", [4], _FakeCache(900))      # 1800 -> must drop s1, s2, s3
    assert s.evictions == 3


def test_stats_format():
    s = PrefixCacheStore(budget_bytes=10_000)
    s.store("s1", [1, 2, 3, 4], _FakeCache(1000))
    s.lookup("s1", [1, 2, 3, 9])             # hit, 3 of 4
    s.lookup("other", [7, 7])                # miss, 2 requested
    assert s.stats() == (
        "1hit/1miss/0evict hit_rate=50% saved=3/6 tok (50%)"
    )


def test_stats_with_no_lookups_is_not_a_division_error():
    s = PrefixCacheStore(budget_bytes=10_000)
    assert s.stats() == "0hit/0miss/0evict hit_rate=n/a saved=0/0 tok (n/a)"


def test_reset_stats_zeroes_all_counters():
    s = PrefixCacheStore(budget_bytes=1000)
    s.store("s1", [1], _FakeCache(600))
    s.store("s2", [2], _FakeCache(600))      # evicts s1
    s.lookup("s2", [2])
    s.lookup("gone", [1, 2, 3])
    assert (s.hits, s.misses, s.evictions) != (0, 0, 0)
    s.reset_stats()
    assert (s.hits, s.misses, s.evictions) == (0, 0, 0)
    assert (s.matched_tokens, s.lookup_tokens) == (0, 0)


def test_reset_stats_does_not_evict_the_pool():
    """Counters are telemetry; resetting them must not touch cached KV."""
    s = PrefixCacheStore(budget_bytes=10_000)
    c = _FakeCache(500)
    s.store("s1", [1, 2, 3], c)
    s.reset_stats()
    kv, m = s.lookup("s1", [1, 2, 3])
    assert kv is c and m == 3


# --- Plan I: compress-on-evict ----------------------------------------------

def _bf16_cache(seq=64, heads=4, dim=128, layers=1):
    import torch
    from vaayu.vaayu_base import FP8DynamicCache
    c = FP8DynamicCache(quantize=False)
    for L in range(layers):
        k = torch.randn(1, heads, seq, dim, dtype=torch.bfloat16)
        c.update(k, k, L)
    return c


def test_compression_off_by_default_stores_the_cache_itself():
    from vaayu.prefix_cache import PrefixCacheStore
    c = _bf16_cache(seq=8)
    s = PrefixCacheStore(budget_bytes=10 ** 9)
    s.store("a", [1, 2, 3], c)
    got, _ = s.lookup("a", [1, 2, 3])
    assert got is c


def test_compressed_store_shrinks_the_entry_and_round_trips():
    import torch
    from vaayu.prefix_cache import PrefixCacheStore
    c = _bf16_cache(seq=64)
    k = c.key_cache[0][..., :64, :].clone()
    raw = c.resident_bytes()

    s = PrefixCacheStore(budget_bytes=10 ** 9, compress_bits=8)
    s.store("a", [1, 2, 3], c)
    assert s._current_bytes < raw * 0.6          # 1.031 vs 2.000 B/elem

    got, m = s.lookup("a", [1, 2, 3], device="cpu")
    assert got is not c                           # rebuilt, not the original
    assert got.get_seq_length(0) == 64
    err = ((got.key_cache[0][..., :64, :].float() - k.float()).norm()
           / k.float().norm()).item()
    assert err < 0.05


def test_compressed_pool_holds_more_sessions_than_bf16():
    """The point of the feature: same budget, more resident sessions."""
    from vaayu.prefix_cache import PrefixCacheStore
    budget = _bf16_cache(seq=64).resident_bytes() * 3 + 1024   # ~3 bf16 sessions
    plain = PrefixCacheStore(budget_bytes=budget)
    comp = PrefixCacheStore(budget_bytes=budget, compress_bits=8)
    for i in range(6):
        plain.store(f"s{i}", [i], _bf16_cache(seq=64))
        comp.store(f"s{i}", [i], _bf16_cache(seq=64))
    assert len(comp._pool) > len(plain._pool)
    assert comp.evictions < plain.evictions


def test_lookup_without_device_on_a_compressed_entry_raises():
    """No silent degradation: never hand a caller packed data."""
    import pytest
    from vaayu.prefix_cache import PrefixCacheStore
    s = PrefixCacheStore(budget_bytes=10 ** 9, compress_bits=8)
    s.store("a", [1], _bf16_cache(seq=8))
    with pytest.raises(ValueError, match="device"):
        s.lookup("a", [1])


def test_stats_reports_compression_and_reset_zeroes_it():
    from vaayu.prefix_cache import PrefixCacheStore
    s = PrefixCacheStore(budget_bytes=10 ** 9, compress_bits=8)
    s.store("a", [1], _bf16_cache(seq=8))
    s.lookup("a", [1], device="cpu")
    line = s.stats()
    assert "compress=8b" in line and "1pack/1unpack" in line
    s.reset_stats()
    assert "0pack/0unpack" in s.stats()
    # off by default -> no compression fragment at all
    assert "compress=" not in PrefixCacheStore(budget_bytes=10 ** 9).stats()


def test_persist_runs_before_store_compresses():
    """kv_persist reads the cache directly; store() may compress it. If the
    order ever flips back, the disk file silently receives packed indices."""
    import types
    from vaayu.vaayu_base import VaayuBaseModel

    order = []

    class _Writer:
        def enqueue_append(self, sid, cache, cfg, toks, length):
            order.append(("persist", type(cache).__name__))

    class _PC:
        def store(self, sid, toks, cache):
            order.append(("store", type(cache).__name__))

    c = _bf16_cache(seq=4)
    fake = types.SimpleNamespace(
        _kv_writer=_Writer(), config=None,
        telemetry=types.SimpleNamespace())
    VaayuBaseModel._persist_and_store(fake, _PC(), "sess", c, [1, 2, 3, 4, 5])
    assert [o[0] for o in order] == ["persist", "store"]


# ── D1: a failed store must not fail an already-answered request ────────────
#
# Measured in logs/run-2026-11-25T07-45-35Z, session d1-none-1: the park's own
# device allocation raised a CUDA OOM inside store() -> to_cpu(), 130 s AFTER
# the prefill and AFTER the reply had been streamed. _persist_and_store is
# called outside generate()'s `except BaseException`, so the raise (a) turned a
# finished answer into a 500, (b) skipped restore_on_abort and (c) handed the
# engine an exception whose traceback holds frames referencing `kv`.

def _oom_on_park(cache):
    """Make this cache's park raise the OOM the D1 run raised."""
    import torch

    def _boom():
        raise torch.cuda.OutOfMemoryError(
            "CUDA out of memory. Tried to allocate 44.00 MiB")
    cache.to_cpu = _boom


def test_store_failure_does_not_fail_the_request(capsys):
    import types
    from vaayu.prefix_cache import PrefixCacheStore
    from vaayu.vaayu_base import VaayuBaseModel

    pc = PrefixCacheStore(budget_bytes=10 ** 9)
    pc.store("other", [9, 9, 9], _bf16_cache(seq=6))
    kept = pc._current_bytes
    assert kept > 0, "premise: the pool holds another session's entry"

    c = _bf16_cache(seq=4)
    _oom_on_park(c)
    fake = types.SimpleNamespace(_kv_writer=None, config=None)
    VaayuBaseModel._persist_and_store(fake, pc, "sess", c, [1, 2, 3, 4, 5])
    assert pc.peek_match("sess", [1, 2, 3, 4]) == 0
    # The blast radius stops at the failed session: a neighbour sharing the
    # pool keeps its entry, and the byte count still accounts for exactly it.
    assert pc.peek_match("other", [9, 9, 9]) == 3
    assert pc._current_bytes == kept
    out = capsys.readouterr().out
    assert "WARNING" in out and "sess" in out and "OutOfMemoryError" in out


def test_store_failure_loses_the_entry_under_that_id_but_not_its_bytes(capsys):
    """CHANGED 2026-12-08 (host-RAM pool Task 3): store() now drops the session's
    own entry BEFORE the host copy, so a copy that raises leaves that entry gone
    (one prefill for the session, in exchange for a peak that never holds old +
    new). What must still hold: no half-converted entry stays pooled and
    `_current_bytes` does not drift. The original concern, a `drop()` in the
    failure handler deleting a VALID entry this store never inserted, is
    ACCEPTED AS COST, not moot, for the same-id entry: a borrowed hit leaves its
    source in the pool, so with budget to spare a failed store now deletes a
    valid entry. OTHER ids are still guarded by the test above.

    Before the change: a failed store may NOT delete the entry sitting under its own id.

    `lookup()` does not always pop: a BORROWED hit (`key != session_id and m <
    len(entry.token_ids)`) hands back a copy and leaves the entry in the pool,
    and a recurrent one-length refusal returns `None, 0` without touching it.
    The id a store resolves to is the same one that entry sits under -- with no
    `session_id` the server's default, `_auto_session_id()` hashes the prompt
    head, which is exactly what matched. So a `drop(resolved_sid)` in the
    failure handler deletes a VALID entry this store never inserted, and the
    next turn prefills in full. The neighbour-session assertion above cannot
    see that: it only proves the blast radius misses OTHER ids."""
    import types
    from vaayu.prefix_cache import PrefixCacheStore
    from vaayu.vaayu_base import VaayuBaseModel

    pc = PrefixCacheStore(budget_bytes=10 ** 9)
    pc.store("sess", [1, 2, 3, 4, 5, 6], _bf16_cache(seq=6))
    kept = pc._current_bytes
    assert pc.peek_match("sess", [1, 2, 3, 4, 5, 6]) == 6, "premise"

    c = _bf16_cache(seq=4)
    _oom_on_park(c)
    fake = types.SimpleNamespace(_kv_writer=None, config=None)
    VaayuBaseModel._persist_and_store(fake, pc, "sess", c, [1, 2, 3, 4, 5])
    assert "WARNING" in capsys.readouterr().out, "premise: the store failed"
    assert pc.peek_match("sess", [1, 2, 3, 4, 5, 6]) == 0, (
        "the old entry should be gone: store() made room before the copy")
    assert pc._current_bytes == 0 and kept > 0, "no byte drift, nothing half-pooled"


def test_a_persist_failure_still_propagates():
    """The handler wraps the POOL STORE only. A kv_persist failure means the
    on-disk record silently missed this turn's tokens -- a different failure
    with a different meaning, undetectable until a restore serves the previous
    turn's bytes. Widening the `try` to cover `enqueue_append` would swallow
    it, so this pins the scope."""
    import types
    import pytest
    from vaayu.prefix_cache import PrefixCacheStore
    from vaayu.vaayu_base import VaayuBaseModel

    class _Writer:
        def enqueue_append(self, sid, cache, cfg, toks, length):
            raise RuntimeError("the kv writer died")

    c = _bf16_cache(seq=4)
    pc = PrefixCacheStore(budget_bytes=10 ** 9)
    fake = types.SimpleNamespace(_kv_writer=_Writer(), config=None)
    with pytest.raises(RuntimeError, match="the kv writer died"):
        VaayuBaseModel._persist_and_store(fake, pc, "sess", c, [1, 2, 3, 4, 5])


def test_store_failure_retains_no_reference_to_the_cache():
    """Hygiene: once the caller's local goes, the device KV must be
    collectable. A re-raised exception's retained traceback holds frames
    referencing `kv` -- ~7.75 GiB of device KV that nothing can free."""
    import gc
    import types
    import weakref
    from vaayu.prefix_cache import PrefixCacheStore
    from vaayu.vaayu_base import VaayuBaseModel

    c = _bf16_cache(seq=4)
    _oom_on_park(c)
    alive = (weakref.ref(c), weakref.ref(c.key_cache[0]))
    pc = PrefixCacheStore(budget_bytes=10 ** 9)
    fake = types.SimpleNamespace(_kv_writer=None, config=None)
    VaayuBaseModel._persist_and_store(fake, pc, "sess", c, [1, 2, 3, 4, 5])
    del c
    gc.collect()
    assert [r() for r in alive] == [None, None]


# ── cross-session cannibalisation ───────────────────────────────────────────
#
# Found 2026-09-09 by P10 T10's arms. Two agent sessions that share a system
# prompt and nothing else destroy each other's cached context: a `lookup` for
# session B auto-matches A's entry on the shared prefix, and because a hit
# CHECKS THE ENTRY OUT of the pool, `store` then re-inserts it under B's id.
# A's ~4000-token entry is gone, so A's next turn matches only the system
# prompt again. Measured on MiniMax-M2.7 at ~4.17k tokens: the session that
# kept its entry prefilled 59 new positions (TTFT 15.0 s); the one that lost it
# prefilled 4172 (TTFT 190.0 s). Reported as 3 hits, 0 evictions, so no counter
# says anything is wrong.
#
# `config.py`'s REQUIRE_SESSION_ID says naming a session is what PREVENTS
# exactly this ("two agents sharing a system prompt land on ONE entry and evict
# each other, and reuse collapses to zero") -- these sessions were named.

def test_a_named_session_keeps_its_own_entry_when_another_borrows_the_prefix():
    s = PrefixCacheStore(budget_bytes=10_000, auto_prefix_match=True)
    a_long = [1, 2, 3] + list(range(100, 140))       # A's own long context
    s.store("A", a_long, _FakeCache(500))

    # B shares only [1,2,3] and has no entry of its own -- it may borrow, but
    # borrowing must not take A's entry away.
    kv, m = s.lookup("B", [1, 2, 3] + list(range(900, 930)))
    assert m == 3
    s.store("B", [1, 2, 3] + list(range(900, 930)), _FakeCache(500))

    _kv, m_a = s.lookup("A", a_long + [7])
    assert m_a == len(a_long), (
        f"A's own {len(a_long)}-token entry must survive B's borrow; got {m_a}")


def test_two_sessions_alternating_keep_reusing_their_own_context():
    """The agentic fan-out shape: N sessions, one shared system prompt, each
    coming back for a second turn. Every session must reuse ITS OWN context,
    not re-prefill because a sibling ran in between."""
    s = PrefixCacheStore(budget_bytes=100_000, auto_prefix_match=True)
    shared = [1, 2, 3, 4, 5]
    ctx = {sid: shared + list(range(base, base + 50))
           for sid, base in (("X", 100), ("Y", 500))}

    for sid in ("X", "Y"):                            # turn 1: cold
        s.lookup(sid, ctx[sid])
        s.store(sid, ctx[sid], _FakeCache(1000))

    for sid in ("X", "Y"):                            # turn 2: must be warm
        _kv, m = s.lookup(sid, ctx[sid] + [999])
        assert m == len(ctx[sid]), (
            f"session {sid} re-prefilled {len(ctx[sid]) - m} of its own "
            f"{len(ctx[sid])} tokens")
        s.store(sid, ctx[sid] + [999], _FakeCache(1000))


# ── the copy primitive the borrow path needs ────────────────────────────────

def test_copy_prefix_is_independent_of_its_source():
    """A borrowed prefix must not alias the owner's buffers: the borrower crops
    and then WRITES its own decode tokens into what it got back."""
    import torch
    from vaayu.vaayu_base import FP8DynamicCache

    src = FP8DynamicCache(quantize=False)
    for layer in range(2):
        k = (torch.arange(10, dtype=torch.bfloat16)
             .reshape(1, 1, 10, 1).repeat(1, 2, 1, 4))
        src.update(k, k + 100, layer, {})

    cp = src.copy_prefix(4)
    assert cp.get_seq_length() == 4
    assert src.get_seq_length() == 10, "the source keeps its full length"
    assert cp.quantize is src.quantize
    assert len(cp.key_cache) == len(src.key_cache) == 2
    assert cp.key_cache[0].shape[-2] == 4, "copies only the matched tokens"
    assert torch.equal(cp.key_cache[0][..., :4, :], src.key_cache[0][..., :4, :])
    assert torch.equal(cp.value_cache[1][..., :4, :], src.value_cache[1][..., :4, :])

    cp.key_cache[0][..., 0, :] = -1
    assert not torch.equal(cp.key_cache[0][..., :1, :], src.key_cache[0][..., :1, :]), \
        "writing the copy must not touch the source"


def test_copy_prefix_carries_the_quantized_buffers_too():
    """fp8 mode has four more buffer lists (scales + the dequantized mirror);
    a copy that dropped them would return a cache attention cannot read."""
    import torch
    from vaayu.vaayu_base import FP8DynamicCache

    src = FP8DynamicCache(quantize=True)
    k = (torch.arange(8, dtype=torch.float32)
         .reshape(1, 1, 8, 1).repeat(1, 2, 1, 4))
    src.update(k, k + 5, 0, {})

    cp = src.copy_prefix(3)
    assert cp.get_seq_length() == 3
    for name in src._BUFFER_LISTS:
        assert getattr(cp, name)[0].shape[-2] == 3, name


def test_a_continuation_still_checks_the_entry_out():
    """The unnamed single-user path: `store` resolves an auto id by HASHING the
    prompt, so every turn lands under a different key and matches its own
    previous turn through auto-match. That prompt CONTAINS the whole entry, so
    it will store a superset back -- checking out loses nobody anything, and
    copying it every turn would be pure overhead plus a pool entry per turn."""
    s = PrefixCacheStore(budget_bytes=10_000, auto_prefix_match=True)
    turn1 = [1, 2, 3, 4]
    s.store("hash-of-turn1", turn1, _FakeCache(500))

    kv, m = s.lookup(None, turn1 + [5, 6])
    assert m == 4
    assert not hasattr(kv, "copied_from"), "a continuation is not a copy"
    assert len(s._pool) == 0, "checked out, as before"
    assert s.borrows == 0


def test_a_partial_cross_session_match_is_counted_as_a_borrow():
    s = PrefixCacheStore(budget_bytes=10_000, auto_prefix_match=True)
    s.store("A", [1, 2, 3] + list(range(50, 90)), _FakeCache(500))

    kv, m = s.lookup("B", [1, 2, 3, 77, 78])
    assert m == 3
    assert kv.copied_len == 3, "copies only what was matched"
    assert s.borrows == 1
    assert list(s._pool) == ["A"], "the owner keeps its entry"

# ── 42-B: a recurrent entry is servable at exactly ONE length ────────────────
#
# The conv/recurrent state summarises L fed positions and cannot be cropped to
# anything else, so a partial match is a MISS -- a full prefill, no regression
# -- rather than a hit that restores a state the tokens never produced.

import types


class _FakeRecurrentCache(_FakeCache):
    """A _FakeCache that reports recurrent layers and a fed length L."""
    def __init__(self, nbytes, seq_len):
        super().__init__(nbytes)
        self._seq = seq_len
        self.layers = [types.SimpleNamespace(conv_states=object(),
                                             recurrent_states=object())]

    def get_seq_length(self, layer_idx=0):
        return self._seq


def _recurrent_store(ids, seq_len):
    """A pool holding one recurrent entry stored under 'sid'."""
    store = PrefixCacheStore(budget_bytes=10 ** 9)
    store.store("sid", list(ids), _FakeRecurrentCache(1000, seq_len))
    return store


def test_recurrent_entry_serves_a_continuation():
    """The agent loop's shape: turn N+1 resends turn N's ids and appends."""
    store = _recurrent_store([1, 2, 3, 4], seq_len=3)      # T=4 ids, L=3 fed
    cache, m = store.lookup("sid", [1, 2, 3, 4, 5, 6])
    assert cache is not None and m == 4
    assert store.hits == 1 and store.recurrent_partial_misses == 0


def test_recurrent_entry_refuses_a_partial_match():
    """Divergence before the end: the state describes 3 positions, the match
    would restore at 2."""
    store = _recurrent_store([1, 2, 3, 4], seq_len=3)
    cache, m = store.lookup("sid", [1, 2, 9, 9, 9])
    assert cache is None and m == 0
    assert store.misses == 1 and store.recurrent_partial_misses == 1


def test_recurrent_entry_serves_an_exact_resend():
    """The same ids again: served at L, replaying the one token the entry
    holds in token_ids but never fed through the model."""
    store = _recurrent_store([1, 2, 3, 4], seq_len=3)
    cache, m = store.lookup("sid", [1, 2, 3, 4])
    assert cache is not None and m == 4
    assert store.recurrent_partial_misses == 0


def test_recurrent_entry_refuses_a_prompt_shorter_than_the_entry():
    """prompt_len == L: the entry is not fully consumed, so there is no point
    at which its state is valid for this prompt."""
    store = _recurrent_store([1, 2, 3, 4], seq_len=3)
    cache, m = store.lookup("sid", [1, 2, 3])
    assert cache is None and m == 0
    assert store.recurrent_partial_misses == 1


def test_recurrent_entry_serves_a_continuation_from_another_session():
    """A prompt that consumes the WHOLE entry is a continuation, not a borrow:
    lookup checks it out rather than copying, so copy_prefix is not reached."""
    store = _recurrent_store([1, 2, 3, 4], seq_len=3)
    cache, m = store.lookup("other-session", [1, 2, 3, 4, 5])
    assert cache is not None and m == 4
    assert store.borrows == 0


def test_recurrent_entry_is_never_borrowed_by_another_session():
    """A borrow calls copy_prefix, which refuses on recurrent state. The gate
    makes that unreachable: a borrow implies m < len(token_ids)."""
    store = _recurrent_store([1, 2, 3, 4], seq_len=3)
    cache, m = store.lookup("other-session", [1, 2, 3, 9, 9])
    assert cache is None and m == 0
    assert store.borrows == 0 and store.recurrent_partial_misses == 1


def test_recurrent_partial_misses_appear_in_stats():
    store = _recurrent_store([1, 2, 3, 4], seq_len=3)
    store.lookup("sid", [1, 2, 9])
    assert "recurrent_partial=1" in store.stats()


def test_non_recurrent_entries_are_unaffected():
    """Regression guard: a plain entry still serves partial matches."""
    store = PrefixCacheStore(budget_bytes=10 ** 9)
    store.store("sid", [1, 2, 3, 4], _FakeCache(1000))
    cache, m = store.lookup("sid", [1, 2, 9, 9])
    assert cache is not None and m == 2
    assert store.recurrent_partial_misses == 0


# --- measured_bytes_per_token (D5 Task 3) -------------------------------------

import pytest
import torch

from vaayu.kv_compress import packed_bytes_per_element
from vaayu.prefix_cache import _Entry
from vaayu.vaayu_base import FP8DynamicCache


def _measured_bf16_cache(layers, kv_heads, head_dim, seq, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = FP8DynamicCache(quantize=False)
    for L in range(layers):
        k = torch.randn(1, kv_heads, seq, head_dim, generator=g).to(torch.bfloat16)
        v = torch.randn(1, kv_heads, seq, head_dim, generator=g).to(torch.bfloat16)
        c.update(k, v, L)
    return c


def test_measured_bytes_per_token_is_none_on_an_empty_pool():
    store = PrefixCacheStore(budget_bytes=10 ** 9)
    assert store.measured_bytes_per_token() is None


def test_measured_bytes_per_token_pools_every_entry():
    """Total bytes over total tokens -- not a mean of per-entry means."""
    store = PrefixCacheStore(budget_bytes=10 ** 9)
    store._pool["a"] = _Entry([1] * 100, object(), 1000)
    store._pool["b"] = _Entry([1] * 300, object(), 6000)
    store._current_bytes = 7000
    assert store.measured_bytes_per_token() == pytest.approx(7000 / 400)


def test_measured_tracks_analytic_at_two_entry_lengths():
    """A short entry and a long one must not give materially different per-token
    figures, or the advertised chain would swing between GETs."""
    store = PrefixCacheStore(budget_bytes=10 ** 12, compress_bits=9)
    for sid, seq in (("short", 32), ("long", 512)):
        store.store(sid, list(range(seq)),
                    _measured_bf16_cache(layers=2, kv_heads=4, head_dim=128, seq=seq))
    analytic = packed_bytes_per_element(head_dim=128, bits_total=9) * 2 * 2 * 4 * 128
    measured = store.measured_bytes_per_token()
    assert measured == pytest.approx(analytic, rel=0.05)


def _decline_deltas(store, act):
    names = ("hits", "misses", "declines", "matched_tokens", "lookup_tokens")
    before = {n: getattr(store, n) for n in names}
    act()
    return {n: getattr(store, n) - before[n] for n in names}


def test_a_decline_before_lookup_counts_a_miss_without_un_counting_a_hit():
    from vaayu.prefix_cache import PrefixCacheStore
    s = PrefixCacheStore(budget_bytes=10 ** 9)
    d = _decline_deltas(s, lambda: s.record_declined_restore(
        7, counted_hit=False, prompt_len=11))
    assert d == {"hits": 0, "misses": 1, "declines": 1,
                 "matched_tokens": 0, "lookup_tokens": 11}


def test_a_decline_after_lookup_is_byte_identical_to_today():
    from vaayu.prefix_cache import PrefixCacheStore
    s = PrefixCacheStore(budget_bytes=10 ** 9)
    s.store("a", [1, 2, 3, 4], _bf16_cache(seq=4))
    s.lookup("a", [1, 2, 3, 4, 5])           # hit: matched 4, lookup_tokens 5
    d = _decline_deltas(s, lambda: s.record_declined_restore(4))
    assert d == {"hits": -1, "misses": 1, "declines": 1,
                 "matched_tokens": -4, "lookup_tokens": 0}


# --- fixed_bytes_per_entry (SAFE-PREFIX-CHAIN-UNCOMPRESSED-OPTIMISTIC) --------
#
# `store()` charges an uncompressed entry `cache.resident_bytes()`, which is the
# entry's KV PLUS any fixed per-entry term the cache carries -- on a hybrid model,
# the conv/recurrent state of every linear-attention layer. The pooled-chain
# advert prices an entry at `tokens * pooled_kv_bytes_per_token()`, which is the
# KV alone, so it needs the fixed term from the pool to price an entry the way the
# pool charges for one.


def _hybrid_cache(seq=64, layers=8, interval=4):
    """A REAL recurrent cache: the conv/recurrent state is produced by running
    transformers' own gated-delta mixer, never synthesized here, because its
    shape is the mixer's to decide (CLAUDE.md §5)."""
    import torch
    from vaayu.vaayu_base import FP8DynamicCache
    from transformers.models.qwen3_next.configuration_qwen3_next import Qwen3NextConfig
    from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextGatedDeltaNet
    cfg = Qwen3NextConfig(
        num_hidden_layers=layers, full_attention_interval=interval,
        hidden_size=256, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=32, linear_value_head_dim=32, vocab_size=256,
        num_experts=2, num_experts_per_tok=2, moe_intermediate_size=8,
        shared_expert_intermediate_size=8)
    c = FP8DynamicCache(quantize=False, config=cfg)
    hs = torch.randn(1, seq, cfg.hidden_size, dtype=torch.bfloat16)
    with torch.no_grad():
        for i, kind in enumerate(cfg.layer_types):
            if kind == "linear_attention":
                mx = Qwen3NextGatedDeltaNet(cfg, layer_idx=i).to(torch.bfloat16).eval()
                mx(hidden_states=hs, cache_params=c, attention_mask=None)
                del mx
            else:
                k = torch.randn(1, cfg.num_key_value_heads, seq, cfg.head_dim,
                                dtype=torch.bfloat16)
                c.update(k, k, i)
    return c, cfg


def _state_bytes(cache):
    return sum(l.conv_states.nbytes + l.recurrent_states.nbytes
               for _i, l in cache._recurrent_state_layers())


def test_fixed_bytes_per_entry_is_none_on_an_empty_pool():
    """Nothing to measure from: the caller must not read 0 as 'no fixed cost'."""
    from vaayu.prefix_cache import PrefixCacheStore
    assert PrefixCacheStore(budget_bytes=10 ** 9).fixed_bytes_per_entry(1000) is None


def test_fixed_bytes_per_entry_is_zero_on_an_ordinary_cache():
    """An FP8DynamicCache with no recurrent layers is compacted to its used
    length by `to_cpu()`, so the entry is EXACTLY its KV and nothing else."""
    from vaayu.prefix_cache import PrefixCacheStore
    store = PrefixCacheStore(budget_bytes=10 ** 12)
    seq, heads, dim, layers = 64, 4, 128, 3
    store.store("a", list(range(seq + 1)),
                _bf16_cache(seq=seq, heads=heads, dim=dim, layers=layers))
    per_token = layers * heads * dim * 2 * 2          # K+V, bf16
    assert store.fixed_bytes_per_entry(per_token) == 0


def test_fixed_bytes_per_entry_is_the_recurrent_state():
    """On a hybrid cache the fixed term is exactly the conv/recurrent state the
    pool charged for and the analytic per-token figure leaves out."""
    from vaayu.prefix_cache import PrefixCacheStore
    cache, cfg = _hybrid_cache(seq=64)
    state = _state_bytes(cache)
    assert state > 0, "the fixture produced no recurrent state"
    kv = cache.resident_bytes() - state
    store = PrefixCacheStore(budget_bytes=10 ** 12)
    store.store("a", list(range(65)), cache)
    assert store.fixed_bytes_per_entry(kv // 64) == state


def test_fixed_bytes_per_entry_takes_the_largest_entry():
    """One model per process, so every entry carries the same fixed term; `max`
    keeps a mis-measured short entry from under-charging the advert."""
    from vaayu.prefix_cache import PrefixCacheStore, _Entry
    store = PrefixCacheStore(budget_bytes=10 ** 12)
    store._pool["a"] = _Entry([1] * 101, object(), 100 * 10 + 500)
    store._pool["b"] = _Entry([1] * 201, object(), 200 * 10 + 900)
    assert store.fixed_bytes_per_entry(10) == 900


def test_fixed_bytes_per_entry_never_goes_negative():
    """A per-token figure above the entry's real cost must read 0, not a
    negative credit that would widen the advertised chain."""
    from vaayu.prefix_cache import PrefixCacheStore, _Entry
    store = PrefixCacheStore(budget_bytes=10 ** 12)
    store._pool["a"] = _Entry([1] * 101, object(), 1000)
    assert store.fixed_bytes_per_entry(10 ** 6) == 0
