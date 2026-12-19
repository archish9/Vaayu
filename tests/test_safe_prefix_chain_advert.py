"""D5 Task 4: safe_prefix_chain_payload -- the derived pooled-chain advert."""
import types

import pytest
import torch

from vaayu.server.app import safe_prefix_chain_payload


class FakePC:
    def __init__(self, budget, compress_bits, measured):
        self.budget_bytes = budget
        self.compress_bits = compress_bits
        self._measured = measured

    def measured_bytes_per_token(self):
        return self._measured


class FakeModel:
    def __init__(self, budget=10 ** 9, sessions=3, per_token=1000,
                 compress_bits=None, measured=None, head_dim=128, pc="default",
                 dtype=torch.bfloat16):
        self._prefix_cache = (FakePC(budget, compress_bits, measured)
                              if pc == "default" else pc)
        self.prefix_sessions = sessions
        self._per_token = per_token
        self.config = types.SimpleNamespace(head_dim=head_dim)
        self.kv_cache_mode = "auto"
        self.loader_strategy = None
        self.dtype = dtype

    def pooled_kv_bytes_per_token(self):
        return self._per_token


def test_pool_capacity_binds_the_concurrency_figure():
    """budget // sessions // per-token -> the CONCURRENCY figure (V-D: it was
    `tokens` until 2026-12-19, and `tokens` is the capability now)."""
    p = safe_prefix_chain_payload(FakeModel(budget=60_000_000, sessions=3,
                                            per_token=1000, compress_bits=None), 32768)
    assert p["pooled_concurrency"]["tokens_per_session"] == 20_000
    assert p["tokens"] == 32768
    assert p["pooled_concurrency"]["state"] == "derived"
    assert p["derived_from"]["packing_ratio"] == 1.0
    assert p["derived_from"]["ratio_source"] == "analytic"


def test_window_binds_when_the_pool_is_roomy():
    p = safe_prefix_chain_payload(FakeModel(budget=10 ** 12, sessions=3,
                                            per_token=1000, compress_bits=None), 32768)
    assert p["tokens"] == 32768 and p["binding_constraint"] == "max_seq_len"
    assert p["pooled_concurrency"]["state"] == "derived"


def test_compression_widens_the_chain_only_when_the_store_applied_it():
    """The EFFECTIVE bits off the store, never the config."""
    off = safe_prefix_chain_payload(FakeModel(budget=60_000_000, sessions=3,
                                              per_token=1000, compress_bits=None), 32768)
    on = safe_prefix_chain_payload(FakeModel(budget=60_000_000, sessions=3,
                                             per_token=1000, compress_bits=9), 32768)
    assert (on["pooled_concurrency"]["tokens_per_session"]
            > off["pooled_concurrency"]["tokens_per_session"])
    assert on["derived_from"]["compress_bits"] == 9
    assert 0.0 < on["derived_from"]["packing_ratio"] < 1.0


def test_unbudgeted_pool_advertises_the_window_not_zero():
    """The eviction loop keeps one entry regardless of budget."""
    for budget in (0, 1000):
        p = safe_prefix_chain_payload(FakeModel(budget=budget, sessions=3,
                                                per_token=1000, compress_bits=None), 32768)
        assert p["tokens"] == 32768
        assert p["pooled_concurrency"]["state"] == "prefix_pool_below_one_session"


def test_prefix_cache_off_advertises_the_window():
    p = safe_prefix_chain_payload(FakeModel(pc=None), 32768)
    assert p["tokens"] == 32768
    assert p["pooled_concurrency"]["state"] == "prefix_cache_disabled"


def test_measured_overrides_analytic_and_says_so():
    """On a COMPRESSED pool the live bytes/token wins, and packing_ratio is
    re-expressed against the uncompressed figure."""
    m = FakeModel(budget=30_000_000, sessions=3, per_token=1000, compress_bits=9,
                  measured=500.0)
    p = safe_prefix_chain_payload(m, 32768)
    assert p["pooled_concurrency"]["tokens_per_session"] == 20_000   # 30e6 // 3 // 500
    assert p["derived_from"]["ratio_source"] == "measured"
    assert p["derived_from"]["packing_ratio"] == pytest.approx(0.5)


def test_uncompressed_pool_uses_the_exact_analytic_cost():
    """On an uncompressed pool pooled_kv_bytes_per_token() is exact PER TOKEN by
    construction, so a measured figure (which folds in fixed per-entry overhead
    a short pool misweights) is ignored: ratio 1.0, source analytic.

    "Exact" is per token, NOT per entry: an entry also costs whatever fixed-size
    state its cache carries, which this fake pool has none of. That gap was
    SAFE-PREFIX-CHAIN-UNCOMPRESSED-OPTIMISTIC -- measured at 33,423,360 B, i.e.
    1,632 tokens of KV, on Qwen3.6-35B -- and is charged separately now; see
    `test_the_advert_never_exceeds_what_the_real_pool_can_hold` below."""
    m = FakeModel(budget=60_000_000, sessions=3, per_token=1000, compress_bits=None,
                  measured=1980.0)
    p = safe_prefix_chain_payload(m, 32768)
    assert p["pooled_concurrency"]["tokens_per_session"] == 20_000   # not // 1980
    assert p["derived_from"]["ratio_source"] == "analytic"
    assert p["derived_from"]["packing_ratio"] == 1.0


def test_zero_sessions_on_a_live_pool_is_underived_not_disabled():
    """PREFIX_SESSIONS=0 with a pool running: the pool exists, so it is not
    'disabled'; a per-session chain just cannot be derived."""
    p = safe_prefix_chain_payload(FakeModel(sessions=0), 32768)
    assert p["tokens"] == 32768
    assert p["pooled_concurrency"]["state"] == "underived"


def test_a_junk_model_does_not_raise():
    """/health must never be the thing that fails."""
    class Boom:
        prefix_sessions = 3

        def pooled_kv_bytes_per_token(self):
            raise RuntimeError("no geometry")
        _prefix_cache = type("PC", (), {"budget_bytes": 10 ** 9, "compress_bits": 9,
                                        "measured_bytes_per_token": lambda s: None})()
    p = safe_prefix_chain_payload(Boom(), 32768)
    assert p["tokens"] == 32768
    assert p["pooled_concurrency"]["state"] == "pooled_kv_cost_unknown"
    p = safe_prefix_chain_payload(object(), 32768)
    assert p["tokens"] == 32768


def test_ratio_above_one_narrows_the_chain():
    """An unpackable residual costs more than bf16. Not clamped."""
    wide = safe_prefix_chain_payload(FakeModel(budget=60_000_000, sessions=3,
                                               per_token=1000, compress_bits=9,
                                               head_dim=128), 32768)
    narrow = safe_prefix_chain_payload(FakeModel(budget=60_000_000, sessions=3,
                                                 per_token=1000, compress_bits=9,
                                                 head_dim=8), 32768)
    assert narrow["derived_from"]["packing_ratio"] > 1.0
    assert (narrow["pooled_concurrency"]["tokens_per_session"]
            < wide["pooled_concurrency"]["tokens_per_session"])


# ---- fix round 1: labels, fallbacks, stable key set ----

def _delete(m, name):
    m.__dict__.pop(name, None)
    return m


def test_missing_dtype_falls_back_to_unpacked_and_keeps_deriving():
    m = FakeModel(budget=60_000_000, sessions=3, per_token=1000, compress_bits=9)
    m.dtype = None
    p = safe_prefix_chain_payload(m, 32768)
    assert p["pooled_concurrency"]["tokens_per_session"] == 20_000
    assert p["pooled_concurrency"]["state"] == "derived"
    assert p["derived_from"]["ratio_source"] == "analytic_unpacked"
    assert p["derived_from"]["packing_ratio"] == 1.0
    p = safe_prefix_chain_payload(_delete(
        FakeModel(budget=60_000_000, sessions=3, per_token=1000, compress_bits=9),
        "dtype"), 32768)
    assert p["derived_from"]["ratio_source"] == "analytic_unpacked"
    assert p["pooled_concurrency"]["tokens_per_session"] == 20_000


def test_bad_kv_cache_mode_falls_back_to_unpacked():
    m = FakeModel(budget=60_000_000, sessions=3, per_token=1000, compress_bits=9)
    m.kv_cache_mode = "no-such-mode"
    p = safe_prefix_chain_payload(m, 32768)
    assert p["derived_from"]["ratio_source"] == "analytic_unpacked"
    assert p["pooled_concurrency"]["tokens_per_session"] == 20_000


def test_missing_budget_bytes_is_underived_not_cost_unknown():
    m = FakeModel(budget=60_000_000)
    del m._prefix_cache.budget_bytes
    p = safe_prefix_chain_payload(m, 32768)
    assert p["pooled_concurrency"]["state"] == "underived" and p["tokens"] == 32768


def test_raising_measured_falls_back_to_analytic():
    class Raises(FakePC):
        def measured_bytes_per_token(self):
            raise RuntimeError("x")
    m = FakeModel(budget=30_000_000, sessions=3, per_token=1000, compress_bits=9)
    m._prefix_cache = Raises(30_000_000, 9, None)
    p = safe_prefix_chain_payload(m, 32768)
    assert p["derived_from"]["ratio_source"] == "analytic"


def test_zero_measured_falls_back_to_analytic():
    m = FakeModel(budget=30_000_000, sessions=3, per_token=1000, compress_bits=9,
                  measured=0.0)
    p = safe_prefix_chain_payload(m, 32768)
    assert p["derived_from"]["ratio_source"] == "analytic"
    assert p["pooled_concurrency"]["tokens_per_session"] > 0


def test_derived_from_key_set_is_identical_across_all_six_states():
    class Boom(FakeModel):
        def pooled_kv_bytes_per_token(self):
            raise RuntimeError("no geometry")
    nobudget = FakeModel()
    del nobudget._prefix_cache.budget_bytes
    cases = {
        "prefix_pool_capacity": FakeModel(budget=60_000_000),
        "max_seq_len": FakeModel(budget=10 ** 12),
        "prefix_pool_below_one_session": FakeModel(budget=1000),
        "prefix_cache_disabled": FakeModel(pc=None),
        "pooled_kv_cost_unknown": Boom(),
        "underived": nobudget,
    }
    keysets = set()
    for label, m in cases.items():
        p = safe_prefix_chain_payload(m, 32768)
        # V-D: the labels describe the CONCURRENCY figure now; a pool that
        # derives one is "derived" whether or not it binds below the window.
        want = "derived" if label in ("prefix_pool_capacity", "max_seq_len") else label
        assert p["pooled_concurrency"]["state"] == want, (label, p)
        keysets.add(frozenset(p["derived_from"]))
    assert len(keysets) == 1


# ---- SAFE-PREFIX-CHAIN-UNCOMPRESSED-OPTIMISTIC -------------------------------
#
# `PrefixCacheStore.store()` charges an uncompressed entry `resident_bytes()` --
# its KV plus any FIXED per-entry term the cache carries. On a hybrid model that
# term is the conv/recurrent state of every linear-attention layer, and
# `pooled_kv_bytes_per_token()` is KV only, so pricing an entry at
# `tokens * per_token` alone advertised a chain the pool cannot hold.


class FixedPC(FakePC):
    """A pool that can report its per-entry fixed cost, as the real one does."""

    def __init__(self, budget, compress_bits, measured, fixed):
        super().__init__(budget, compress_bits, measured)
        self._fixed = fixed

    def fixed_bytes_per_entry(self, kv_bytes_per_token):
        return self._fixed


def _model(budget, fixed, sessions=3, per_token=1000, compress_bits=None,
           measured=None, recurrent=True):
    m = FakeModel(budget=budget, sessions=sessions, per_token=per_token,
                  compress_bits=compress_bits, measured=measured)
    m._prefix_cache = FixedPC(budget, compress_bits, measured, fixed)
    m._cache_holds_recurrent_state = recurrent
    return m


def test_the_advert_charges_the_pools_fixed_per_entry_cost():
    """60e6 / 3 = 20e6 per session. 5e6 of that is the fixed term, so 15,000
    tokens fit, not 20,000."""
    p = safe_prefix_chain_payload(_model(budget=60_000_000, fixed=5_000_000), 32768)
    assert p["pooled_concurrency"]["tokens_per_session"] == 15_000
    assert p["pooled_concurrency"]["state"] == "derived"
    assert p["derived_from"]["fixed_bytes_per_entry"] == 5_000_000


def test_a_pool_with_no_fixed_cost_keeps_the_exact_analytic_answer():
    """The control: 0 must not shift the number that SAFE-WINDOW-ADVERT measured."""
    p = safe_prefix_chain_payload(_model(budget=60_000_000, fixed=0,
                                         recurrent=False), 32768)
    assert p["pooled_concurrency"]["tokens_per_session"] == 20_000
    assert p["derived_from"]["fixed_bytes_per_entry"] == 0


def test_an_unmeasurable_fixed_cost_is_reported_as_none_not_zero():
    """An empty pool on a recurrent model: the term is real but unmeasured, and
    the advert must SAY so rather than report a silently optimistic number.
    The payload is recomputed per GET, so it self-corrects once an entry exists."""
    p = safe_prefix_chain_payload(_model(budget=60_000_000, fixed=None), 32768)
    assert p["pooled_concurrency"]["tokens_per_session"] == 20_000
    assert p["derived_from"]["fixed_bytes_per_entry"] is None


def test_a_non_recurrent_model_with_an_empty_pool_reports_zero():
    """Nothing to charge: an ordinary cache is exactly its KV once compacted."""
    p = safe_prefix_chain_payload(_model(budget=60_000_000, fixed=None,
                                         recurrent=False), 32768)
    assert p["derived_from"]["fixed_bytes_per_entry"] == 0
    assert p["pooled_concurrency"]["tokens_per_session"] == 20_000


def test_a_fixed_cost_larger_than_a_session_is_below_one_session():
    p = safe_prefix_chain_payload(_model(budget=60_000_000, fixed=30_000_000), 32768)
    assert p["pooled_concurrency"]["state"] == "prefix_pool_below_one_session"
    assert p["tokens"] == 32768


def test_a_pool_that_cannot_answer_the_fixed_cost_does_not_raise():
    """/health must never be the thing that fails: an older pool object has no
    such method, and one that raises is no different."""
    class Raises(FakePC):
        def fixed_bytes_per_entry(self, kv_bytes_per_token):
            raise RuntimeError("x")
    for pc in (FakePC(60_000_000, None, None), Raises(60_000_000, None, None)):
        m = FakeModel(budget=60_000_000, sessions=3, per_token=1000,
                      compress_bits=None)
        m._prefix_cache = pc
        m._cache_holds_recurrent_state = False
        p = safe_prefix_chain_payload(m, 32768)
        assert p["pooled_concurrency"]["tokens_per_session"] == 20_000
        assert p["pooled_concurrency"]["state"] == "derived"


def test_a_compressed_pool_does_not_subtract_it_twice():
    """On a compressed pool the MEASURED bytes/token already folds the fixed cost
    in, amortized over the entry's length -- and compression is dropped on every
    cache that carries one (`_build_prefix_store`), so there is nothing to charge."""
    p = safe_prefix_chain_payload(_model(budget=30_000_000, fixed=5_000_000,
                                         compress_bits=9, measured=500.0), 32768)
    assert p["pooled_concurrency"]["tokens_per_session"] == 20_000  # 30e6 // 3 // 500
    assert p["derived_from"]["ratio_source"] == "measured"


@pytest.mark.parametrize("layers,interval", [(8, 4), (12, 3)],
                         ids=["qwen3-next-like", "denser-full-attention"])
def test_the_advert_never_exceeds_what_the_real_pool_can_hold(layers, interval):
    """End to end over the REAL store and a REAL recurrent cache, on two
    geometries (CLAUDE.md §5). The oracle is the pool's own arithmetic: a
    session's share of the budget must hold `tokens` of KV AND the fixed term.
    """
    from vaayu.prefix_cache import PrefixCacheStore
    from tests.test_prefix_cache import _hybrid_cache, _state_bytes

    SEQ, SESSIONS = 64, 3
    cache, _cfg = _hybrid_cache(seq=SEQ, layers=layers, interval=interval)
    state = _state_bytes(cache)
    assert state > 0
    kv_per_token = (cache.resident_bytes() - state) // SEQ
    assert kv_per_token > 0

    store = PrefixCacheStore(budget_bytes=10 ** 12, compress_bits=None)
    store.store("s0", list(range(SEQ + 1)), cache)
    charged = store._current_bytes
    assert charged == SEQ * kv_per_token + state, "the pool charges KV plus the state"

    # A budget the pool BINDS in: a session's share must be a few entries' worth.
    budget = SESSIONS * (state + 400 * kv_per_token)
    store.budget_bytes = budget

    class M(FakeModel):
        def pooled_kv_bytes_per_token(self):
            return kv_per_token
    m = M(budget=budget, sessions=SESSIONS, per_token=kv_per_token,
          compress_bits=None)
    m._prefix_cache = store
    m._cache_holds_recurrent_state = True

    p = safe_prefix_chain_payload(m, 32768)
    adv = p["pooled_concurrency"]["tokens_per_session"]
    assert p["pooled_concurrency"]["state"] == "derived", p
    assert p["derived_from"]["fixed_bytes_per_entry"] == state
    assert adv * kv_per_token + state <= budget // SESSIONS, (
        f"advertised {adv} tokens = {adv * kv_per_token + state} B against a "
        f"{budget // SESSIONS} B session share -- the advert exceeds the pool")
    # And it is not needlessly pessimistic: one more token would not fit.
    assert (adv + 1) * kv_per_token + state > budget // SESSIONS


# ---- V-D: a boot-stable capability under `tokens`, concurrency under its own key -
#
# `tokens` published a CONCURRENCY figure (the length at which all PREFIX_SESSIONS
# chains fit at once) under a CAPABILITY label. The pool never truncates and never
# refuses a chain -- `store()` inserts at the real size with no budget check,
# `_evict_to_locked` evicts whole entries, `set_budget` keeps one entry at budget 0 --
# so chain LENGTH is bounded by `max_seq_len` and nothing else, and the budget decides
# only HOW MANY sessions keep their reuse. MEASURED 2026-12-19 on MiniMax-M2.7: a
# 32,607-token COLD first request served (200, ttft 176.68 s, 54 MiB of VRAM to spare)
# and the same prompt re-served from the pool in 2.66 s, both at a pool whose advert
# read 27,127. docs/2026-12-19-V-D-step1-cold-limit-RESULTS.md.

# KV bytes/token for two contrasting on-device geometries (CLAUDE.md §5), DERIVED
# from their configs rather than written down: (layers that store KV, kv heads,
# head_dim) x K and V x bf16.
_GEOMETRIES = {
    "minimax-like": 62 * 8 * 128 * 2 * 2,          # 62 layers, 8 kv heads, head_dim 128
    "qwen3.6-35b-like": (40 // 4) * 2 * 256 * 2 * 2,  # 10 of 40 layers full-attention
}


def test_tokens_is_the_window_however_small_the_pool_budget_is():
    """Field 1 is a CAPABILITY: the pool cannot shorten a chain, so a pool that
    holds fewer sessions does not make the model serve less context."""
    for budget in (60_000_000, 10 ** 12):
        p = safe_prefix_chain_payload(FakeModel(budget=budget, sessions=3,
                                                per_token=1000, compress_bits=None),
                                      32768)
        assert p["tokens"] == 32768, p
        assert p["binding_constraint"] == "max_seq_len"


def test_tokens_is_invariant_under_a_budget_move_and_concurrency_is_not():
    """The one test that cannot pass on the old shape, and the acceptance bar
    (design §8): a request that re-sizes the pool budget must not move `tokens`."""
    before = safe_prefix_chain_payload(
        FakeModel(budget=60_000_000, sessions=3, per_token=1000, compress_bits=None),
        32768)
    after = safe_prefix_chain_payload(
        FakeModel(budget=30_000_000, sessions=3, per_token=1000, compress_bits=None),
        32768)
    assert before["tokens"] == after["tokens"] == 32768
    assert (before["pooled_concurrency"]["tokens_per_session"]
            != after["pooled_concurrency"]["tokens_per_session"])


@pytest.mark.parametrize("geometry", sorted(_GEOMETRIES), ids=sorted(_GEOMETRIES))
def test_pooled_concurrency_carries_the_number_tokens_used_to_publish(geometry):
    """Nothing is lost (anti-goal A3): the length at which all sessions fit is
    still published -- as what it is. Two geometries, same arithmetic."""
    per_token = _GEOMETRIES[geometry]
    sessions, budget = 3, 3 * 20_000 * _GEOMETRIES[geometry]
    p = safe_prefix_chain_payload(
        FakeModel(budget=budget, sessions=sessions, per_token=per_token,
                  compress_bits=None), 32768)
    conc = p["pooled_concurrency"]
    assert conc["tokens_per_session"] == 20_000
    assert conc["prefix_sessions"] == sessions
    assert conc["state"] == "derived"


@pytest.mark.parametrize("geometry", sorted(_GEOMETRIES), ids=sorted(_GEOMETRIES))
def test_chains_at_full_length_counts_what_the_live_budget_holds(geometry):
    """The pressure signal: how many `tokens`-long chains fit right now."""
    per_token = _GEOMETRIES[geometry]
    window = 32768
    one_chain = window * per_token
    for want, budget in ((0, one_chain - 1), (1, one_chain), (3, 3 * one_chain)):
        p = safe_prefix_chain_payload(
            FakeModel(budget=budget, sessions=3, per_token=per_token,
                      compress_bits=None), window)
        assert p["pooled_concurrency"]["chains_at_full_length"] == want, (want, budget)


def test_concurrency_charges_the_fixed_per_entry_cost_too():
    """SAFE-PREFIX-CHAIN-UNCOMPRESSED-OPTIMISTIC applies to the concurrency figure
    now that it is the one doing the pool arithmetic."""
    p = safe_prefix_chain_payload(_model(budget=60_000_000, fixed=5_000_000), 32768)
    assert p["pooled_concurrency"]["tokens_per_session"] == 15_000
    assert p["derived_from"]["fixed_bytes_per_entry"] == 5_000_000


def test_a_disabled_or_underived_pool_says_so_under_concurrency():
    """The old `binding_constraint` vocabulary describes the CONCURRENCY figure
    now -- `tokens` is the window on every branch, so it cannot carry them."""
    nobudget = FakeModel()
    del nobudget._prefix_cache.budget_bytes

    class Boom(FakeModel):
        def pooled_kv_bytes_per_token(self):
            raise RuntimeError("no geometry")

    cases = {
        "prefix_cache_disabled": FakeModel(pc=None),
        "prefix_pool_below_one_session": FakeModel(budget=1000),
        "pooled_kv_cost_unknown": Boom(),
        "underived": nobudget,
    }
    for state, m in cases.items():
        p = safe_prefix_chain_payload(m, 32768)
        assert p["tokens"] == 32768, (state, p)
        assert p["binding_constraint"] == "max_seq_len", (state, p)
        assert p["pooled_concurrency"]["state"] == state, p
        assert p["pooled_concurrency"]["tokens_per_session"] is None, p
        assert p["pooled_concurrency"]["chains_at_full_length"] is None, p


def test_concurrency_key_set_is_identical_on_every_state():
    """Same contract as `derived_from`: /health is a support artifact, so the
    shape must not depend on which branch answered."""
    nobudget = FakeModel()
    del nobudget._prefix_cache.budget_bytes
    keysets = set()
    for m in (FakeModel(budget=60_000_000), FakeModel(budget=10 ** 12),
              FakeModel(budget=1000), FakeModel(pc=None), nobudget, object()):
        keysets.add(frozenset(safe_prefix_chain_payload(m, 32768)["pooled_concurrency"]))
    assert len(keysets) == 1
