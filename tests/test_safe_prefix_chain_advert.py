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


def test_pool_capacity_binds():
    """budget // sessions // per-token lands below the window -> that is the answer."""
    p = safe_prefix_chain_payload(FakeModel(budget=60_000_000, sessions=3,
                                            per_token=1000, compress_bits=None), 32768)
    assert p["tokens"] == 20_000
    assert p["binding_constraint"] == "prefix_pool_capacity"
    assert p["derived_from"]["packing_ratio"] == 1.0
    assert p["derived_from"]["ratio_source"] == "analytic"


def test_window_binds_when_the_pool_is_roomy():
    p = safe_prefix_chain_payload(FakeModel(budget=10 ** 12, sessions=3,
                                            per_token=1000, compress_bits=None), 32768)
    assert p["tokens"] == 32768 and p["binding_constraint"] == "max_seq_len"


def test_compression_widens_the_chain_only_when_the_store_applied_it():
    """The EFFECTIVE bits off the store, never the config."""
    off = safe_prefix_chain_payload(FakeModel(budget=60_000_000, sessions=3,
                                              per_token=1000, compress_bits=None), 32768)
    on = safe_prefix_chain_payload(FakeModel(budget=60_000_000, sessions=3,
                                             per_token=1000, compress_bits=9), 32768)
    assert on["tokens"] > off["tokens"]
    assert on["derived_from"]["compress_bits"] == 9
    assert 0.0 < on["derived_from"]["packing_ratio"] < 1.0


def test_unbudgeted_pool_advertises_the_window_not_zero():
    """The eviction loop keeps one entry regardless of budget."""
    for budget in (0, 1000):
        p = safe_prefix_chain_payload(FakeModel(budget=budget, sessions=3,
                                                per_token=1000, compress_bits=None), 32768)
        assert p["tokens"] == 32768
        assert p["binding_constraint"] == "prefix_pool_below_one_session"


def test_prefix_cache_off_advertises_the_window():
    p = safe_prefix_chain_payload(FakeModel(pc=None), 32768)
    assert p["tokens"] == 32768 and p["binding_constraint"] == "prefix_cache_disabled"
    p = safe_prefix_chain_payload(FakeModel(budget=10 ** 9, sessions=0,
                                            per_token=1000), 32768)
    assert p["binding_constraint"] == "prefix_cache_disabled"


def test_measured_overrides_analytic_and_says_so():
    """On a COMPRESSED pool the live bytes/token wins, and packing_ratio is
    re-expressed against the uncompressed figure."""
    m = FakeModel(budget=30_000_000, sessions=3, per_token=1000, compress_bits=9,
                  measured=500.0)
    p = safe_prefix_chain_payload(m, 32768)
    assert p["tokens"] == 20_000                      # 30e6 // 3 // 500
    assert p["derived_from"]["ratio_source"] == "measured"
    assert p["derived_from"]["packing_ratio"] == pytest.approx(0.5)


def test_uncompressed_measured_is_ignored_because_capacity_inflates_it():
    """An uncompressed entry's nbytes is the ring CAPACITY (~2x used after a
    decode append), so it must not shrink the advertised chain."""
    m = FakeModel(budget=60_000_000, sessions=3, per_token=1000, compress_bits=None,
                  measured=1980.0)
    p = safe_prefix_chain_payload(m, 32768)
    assert p["tokens"] == 20_000                      # 60e6 // 3 // 1000, not //1980
    assert p["derived_from"]["ratio_source"] == "analytic"
    assert p["derived_from"]["packing_ratio"] == 1.0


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
    assert p["binding_constraint"] == "pooled_kv_cost_unknown"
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
    assert narrow["tokens"] < wide["tokens"]
