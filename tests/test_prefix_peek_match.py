"""peek_match: what the pool WOULD serve, without checking the entry out.

lookup() pops on a hit -- only store() puts the entry back -- so the scheduler
cannot use it to price a formation decision. peek_match answers the same
question and changes nothing: no pop, no counters.
"""
from vaayu.prefix_cache import PrefixCacheStore


class FakeCache:
    """Minimum surface store() drives: to_cpu + resident_bytes."""

    def __init__(self, nbytes=1024):
        self._nbytes = nbytes

    def to_cpu(self):
        pass

    def to_device(self, device):
        pass

    def resident_bytes(self):
        return self._nbytes


def _store(pool, session_id, ids):
    pool.store(session_id, list(ids), FakeCache())


def test_peek_reports_the_match_it_would_serve():
    pool = PrefixCacheStore(budget_bytes=10 ** 9)
    _store(pool, "a", [1, 2, 3, 4, 5])
    assert pool.peek_match("a", [1, 2, 3, 9, 9]) == 3


def test_peek_does_not_check_the_entry_out():
    pool = PrefixCacheStore(budget_bytes=10 ** 9)
    _store(pool, "a", [1, 2, 3, 4, 5])
    pool.peek_match("a", [1, 2, 3])
    cache, m = pool.lookup("a", [1, 2, 3, 4, 5])
    assert cache is not None, "peek must not pop the entry it measured"
    assert m == 5


def test_peek_leaves_the_counters_alone():
    pool = PrefixCacheStore(budget_bytes=10 ** 9)
    _store(pool, "a", [1, 2, 3])
    before = (pool.hits, pool.misses, pool.lookup_tokens)
    pool.peek_match("a", [1, 2, 3])
    pool.peek_match("nobody", [7, 7, 7])
    assert (pool.hits, pool.misses, pool.lookup_tokens) == before


def test_peek_falls_back_to_the_best_auto_match_like_lookup_does():
    """An explicit id that MISSES must still see the pool -- naming a session
    and missing is not allowed to be worse than not naming one (the same rule
    lookup() carries)."""
    pool = PrefixCacheStore(budget_bytes=10 ** 9)
    _store(pool, "other", [1, 2, 3, 4])
    assert pool.peek_match("unknown-session", [1, 2, 3, 9]) == 3


def test_peek_prefers_the_named_session_over_a_longer_stranger():
    """Same key selection lookup() uses, so the two cannot disagree about
    which entry would serve."""
    pool = PrefixCacheStore(budget_bytes=10 ** 9)
    _store(pool, "mine", [1, 2])
    _store(pool, "stranger", [1, 2, 3, 4, 5])
    assert pool.peek_match("mine", [1, 2, 3, 4, 5]) == 2


def test_peek_on_an_empty_pool_is_zero():
    pool = PrefixCacheStore(budget_bytes=10 ** 9)
    assert pool.peek_match("a", [1, 2, 3]) == 0


def test_peek_with_auto_match_off_and_an_unknown_session_is_zero():
    pool = PrefixCacheStore(budget_bytes=10 ** 9, auto_prefix_match=False)
    _store(pool, "other", [1, 2, 3])
    assert pool.peek_match("unknown", [1, 2, 3]) == 0


# --- peek_restore: what lookup() WOULD serve, and at what capacity ----------

import pytest
import torch

from vaayu.vaayu_base import FP8DynamicCache


def _kv_cache(seq, layers=2, heads=2, dim=16, config=None, layer_ids=None):
    c = FP8DynamicCache(quantize=False, config=config)
    for L in (layer_ids if layer_ids is not None else range(layers)):
        k = torch.randn(1, heads, seq, dim, dtype=torch.bfloat16)
        c.update(k, k, L)
    return c


def _hybrid_config():
    from transformers.models.qwen3_next.configuration_qwen3_next import (
        Qwen3NextConfig)
    return Qwen3NextConfig(num_hidden_layers=8, full_attention_interval=4)


def _three_pools(compress_bits=None):
    pool = PrefixCacheStore(budget_bytes=10 ** 9, compress_bits=compress_bits)
    pool.store("a", [1, 2, 3, 4, 5], _kv_cache(4))
    pool.store("b", [1, 2, 9, 9, 9, 9], _kv_cache(5))
    return pool


@pytest.mark.parametrize("compress_bits", [None, 8], ids=["live", "compressed"])
@pytest.mark.parametrize("sid,ids", [
    ("a", [1, 2, 3, 4, 5, 6]),         # named-session hit
    (None, [1, 2, 9, 9, 7, 7]),        # auto-match picks "b"
    ("zzz", [1, 2, 3, 9, 9, 9, 9]),    # unknown id falls back to auto-match
    ("a", [7, 7, 7]),                  # miss
], ids=["named", "auto", "unknown-id", "miss"])
def test_peek_restore_agrees_with_lookup_on_entry_and_length(
        compress_bits, sid, ids):
    pool = _three_pools(compress_bits)
    m, cap, n_layers, packed = pool.peek_restore(sid, ids)
    held = {k: e.token_ids for k, e in pool._pool.items()}
    cache, got_m = pool.lookup(sid, ids, device="cpu")
    assert m == got_m
    if cache is None:
        assert (m, cap, n_layers, packed) == (0, 0, 0, False)
    else:
        assert len(cache.kv_layer_lengths()) == n_layers
        assert packed == (compress_bits is not None)
        if any(len(t) == m and t[:m] == ids[:m] for t in held.values()):
            # Checked out whole: exactly the capacity the peek named.
            assert cache.get_seq_length() == cap
        else:
            # Borrowed: a copy of only the matched prefix, so the peek's
            # capacity is an upper bound on what is rebuilt.
            assert cache.get_seq_length() <= cap


def test_peek_restore_refuses_a_one_length_entry_exactly_as_lookup_does():
    class OneLength:
        is_one_length = True

        def to_cpu(self):
            pass

        def resident_bytes(self):
            return 1024

        def get_seq_length(self, layer_idx=0):
            return 4

        def kv_layer_lengths(self):
            return [4]

    pool = PrefixCacheStore(budget_bytes=10 ** 9)
    pool.store("a", [1, 2, 3, 4, 5], OneLength())
    # Does not consume the whole entry (token_ids has 5, prompt matches 3).
    prompt = [1, 2, 3, 9, 9, 9]
    assert pool.peek_restore("a", prompt) == (0, 0, 0, False)
    assert pool.lookup("a", prompt) == (None, 0)
    # A prompt that consumes it all is served by both.
    whole = [1, 2, 3, 4, 5, 6]
    assert pool.peek_restore("a", whole) == (5, 4, 1, False)
    cache, m = pool.lookup("a", whole)
    assert cache is not None and m == 5


def test_peek_restore_reports_the_capacity_the_restore_will_allocate():
    live = PrefixCacheStore(budget_bytes=10 ** 9)
    live.store("a", [1, 2, 3, 4, 5], _kv_cache(7))
    assert live.peek_restore("a", [1, 2, 3, 4, 5, 6])[1] == 7

    comp = PrefixCacheStore(budget_bytes=10 ** 9, compress_bits=8)
    comp.store("a", [1, 2, 3, 4, 5], _kv_cache(6))
    entry = comp._pool["a"].cache
    assert comp.peek_restore("a", [1, 2, 3, 4, 5, 6])[1] == max(entry.seq_lens)
    assert max(entry.seq_lens) == 6


def test_peek_restore_reports_the_kv_bearing_layer_count():
    live = PrefixCacheStore(budget_bytes=10 ** 9)
    live.store("a", [1, 2, 3], _kv_cache(4, layers=3))
    assert live.peek_restore("a", [1, 2, 3, 4])[2] == 3

    comp = PrefixCacheStore(budget_bytes=10 ** 9, compress_bits=8)
    comp.store("a", [1, 2, 3], _kv_cache(4, layers=3))
    assert comp.peek_restore("a", [1, 2, 3, 4])[2] == 3

    # A compressed cache whose entry holds an empty layer: not a KV layer.
    comp._pool["a"].cache.seq_lens[1] = 0
    assert comp.peek_restore("a", [1, 2, 3, 4])[2] == 2

    # A hybrid cache: only the full-attention layers (3 and 7 of 8) store KV.
    hyb = PrefixCacheStore(budget_bytes=10 ** 9)
    hyb_cache = _kv_cache(4, config=_hybrid_config(), layer_ids=[3, 7])
    assert len(hyb_cache.kv_layer_lengths()) == 2
    hyb._pool["h"] = type(live._pool["a"])([1, 2, 3, 4], hyb_cache, 1)
    # Not one-length here (no recurrent layer objects materialised), so this
    # asserts the count is the KV layers, not the 8-layer depth.
    assert hyb.peek_restore("h", [1, 2, 3, 4, 5])[2] == 2


def test_peek_restore_mutates_nothing():
    for bits in (None, 8):
        pool = _three_pools(bits)
        keys = list(pool._pool)
        stats = pool.stats()
        counters = (pool.hits, pool.misses, pool.borrows, pool.declines,
                    pool.matched_tokens, pool.lookup_tokens,
                    pool.recurrent_partial_misses, pool.decompressions,
                    pool._current_bytes)
        for sid, ids in (("a", [1, 2, 3, 4, 5, 6]), (None, [1, 2, 9, 9]),
                         ("a", [7, 7])):
            pool.peek_restore(sid, ids)
        assert list(pool._pool) == keys
        assert pool.stats() == stats
        assert (pool.hits, pool.misses, pool.borrows, pool.declines,
                pool.matched_tokens, pool.lookup_tokens,
                pool.recurrent_partial_misses, pool.decompressions,
                pool._current_bytes) == counters


class _BareCache:
    """Poolable, but exposes neither kv_layer_lengths nor key_cache (as
    DeepSeek-V4's one-length cache does)."""
    is_one_length = True

    def to_cpu(self):
        pass

    def resident_bytes(self):
        return 1024

    def get_seq_length(self, layer_idx=0):
        return 4


def test_peek_restore_on_a_cache_with_no_layer_introspection_reports_zero_layers():
    pool = PrefixCacheStore(budget_bytes=10 ** 9)
    pool.store("a", [1, 2, 3, 4, 5], _BareCache())
    assert pool.peek_restore("a", [1, 2, 3, 4, 5, 6]) == (5, 4, 0, False)


def test_peek_restore_falls_back_to_key_cache_for_the_layer_count():
    class KeyCacheOnly(_BareCache):
        is_one_length = False
        key_cache = [torch.zeros(1, 2, 4, 8), torch.zeros(1, 2, 0, 8),
                     torch.zeros(1, 2, 4, 8)]

    pool = PrefixCacheStore(budget_bytes=10 ** 9)
    pool.store("a", [1, 2, 3, 4, 5], KeyCacheOnly())
    assert pool.peek_restore("a", [1, 2, 3, 9]) == (3, 4, 2, False)


def test_peek_restore_reports_whether_the_entry_itself_is_packed():
    """`compressed` is the ENTRY's state, not the store's setting: a store with
    compression on still pools an entry it could not pack as a live cache."""
    comp = PrefixCacheStore(budget_bytes=10 ** 9, compress_bits=8)
    comp.store("a", [1, 2, 3, 4, 5], _kv_cache(6))
    assert comp.peek_restore("a", [1, 2, 3, 4, 5, 6])[3] is True

    live = PrefixCacheStore(budget_bytes=10 ** 9)
    live.store("a", [1, 2, 3, 4, 5], _kv_cache(6))
    assert live.peek_restore("a", [1, 2, 3, 4, 5, 6])[3] is False

    # Setting ON, entry never packed (compression refused for it).
    comp._pool["a"].cache = _kv_cache(6)
    assert comp.compress_bits is not None
    assert comp.peek_restore("a", [1, 2, 3, 4, 5, 6])[3] is False


# --- peek_key: WHICH entry lookup() would serve ----------------------------
#
# `peek_match`'s sibling: the scheduler's cgroup-pressure cut must protect the
# entry the request is about to reuse, and it cannot derive that key itself --
# an unnamed turn is pooled under `_auto_session_id(ids)`, and a NAMED turn
# that misses can still be served from another session's entry, because the
# auto-match branch of `_select_locked` is not gated on `session_id is None`.
# That second case is the one reachable on SHIPPED DEFAULTS (REQUIRE_SESSION_ID
# True, AUTO_PREFIX_MATCH True) and it is what these pin.
#
# What they assume about m == 0, stated rather than guessed: a NAMED session
# already in the pool is servable at ANY match length, m == 0 included (the key
# is taken before the auto-match branch runs), while the auto-match branch
# needs m > 0 (`m > best_m`, `best_m = 0`). So the last case below is a key with
# a zero-length match, and that is a HIT for `lookup` too.

from vaayu.prefix_cache import longest_common_prefix

from tests.test_prefix_cache import _FakeCache as _CopyableCache


def _two_pools():
    """`_FakeCache` from test_prefix_cache, not this file's `FakeCache`: a
    BORROWED hit copies the matched prefix, so the entry owes `copy_prefix`."""
    pool = PrefixCacheStore(budget_bytes=10 ** 9)
    pool.store("a", [1, 2, 3, 4, 5], _CopyableCache(400))
    pool.store("b", [1, 2, 9, 9, 9, 9], _CopyableCache(400))
    return pool


@pytest.mark.parametrize("sid,ids,expect", [
    # Named hit, and the named session wins over a LONGER stranger ("b"
    # matches all 6 here, "a" only 2) -- the rule `peek_match` carries too.
    ("a", [1, 2, 9, 9, 9, 9], "a"),
    ("zzz", [1, 2, 3, 9], "a"),                 # NAMED miss, served by auto-match
    (None, [1, 2, 9, 9, 9, 9, 7], "b"),         # unnamed turn, auto-match
    ("zzz", [7, 7, 7], None),                   # nothing servable
    ("a", [7, 7, 7], "a"),                      # named, m == 0: still servable
], ids=["named", "named-miss-auto", "unnamed-auto", "nothing", "named-m0"])
def test_peek_key_names_the_entry_lookup_serves(sid, ids, expect):
    pool = _two_pools()
    held = {k: list(e.token_ids) for k, e in pool._pool.items()}
    key = pool.peek_key(sid, ids)
    assert key == expect
    # And it cannot disagree with lookup's own choice: same servability, the
    # same match length off the key it named, and no OTHER entry left the pool.
    cache, m = pool.lookup(sid, ids)
    assert (cache is None) == (key is None)
    if key is not None:
        assert m == longest_common_prefix(held[key], ids)
        assert set(held) - set(pool._pool) <= {key}


def test_peek_key_changes_nothing():
    """Non-destructive is part of the claim: no pop, no counters, so a protect
    peek can never show up in the hit rate as reuse that did not happen."""
    pool = _two_pools()
    keys = list(pool._pool)
    stats = pool.stats()
    counters = (pool.hits, pool.misses, pool.borrows, pool.declines,
                pool.matched_tokens, pool.lookup_tokens,
                pool.recurrent_partial_misses, pool.decompressions,
                pool._current_bytes)
    for sid, ids in (("a", [1, 2, 3, 4, 5]), ("zzz", [1, 2, 3, 9]),
                     (None, [1, 2, 9, 9]), ("zzz", [7, 7])):
        pool.peek_key(sid, ids)
    assert list(pool._pool) == keys
    assert pool.stats() == stats
    assert (pool.hits, pool.misses, pool.borrows, pool.declines,
            pool.matched_tokens, pool.lookup_tokens,
            pool.recurrent_partial_misses, pool.decompressions,
            pool._current_bytes) == counters
    # LRU order too: a peek must not promote what it looked at.
    cache, m = pool.lookup("a", [1, 2, 3, 4, 5])
    assert cache is not None and m == 5
