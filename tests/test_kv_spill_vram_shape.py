"""KV spill, Task 1: a shape whose resident KV is capped (the rest is on SSD)."""
import dataclasses

import pytest
import torch

from tests.test_admission_tier_eviction import (GEOMETRIES as TIER_GEOMETRIES,
                                                FakeTier, _hit_model, _priced,
                                                cuda_reads, gpu, shape_for as tier_shape_for)
from tests.test_vram_plan import shape_for
from vaayu.vram_plan import predict_peak_vram, _kv_term_bytes, _kv_bytes_at_capacity

GEOS = ["llama-70b", "llama-1b"]


@pytest.mark.parametrize("geo", GEOS)
def test_uncapped_shape_is_byte_identical(geo):
    s = shape_for(geo)
    for S in (1, 511, 512, 513, 8192, 32768):
        assert _kv_bytes_at_capacity(s, S) == s.kv_per_token * S * s.N + s.kv_constant_bytes * s.N


@pytest.mark.parametrize("geo", GEOS)
def test_cap_bounds_the_kv_term_and_adds_staging(geo):
    s = shape_for(geo)
    cap, stg = s.kv_per_token * 4096, 123 * 4096
    c = dataclasses.replace(s, kv_vram_cap_bytes=cap, spill_staging_bytes=stg)
    assert _kv_bytes_at_capacity(c, 1024) == s.kv_per_token * 1024 + stg
    assert _kv_bytes_at_capacity(c, 32768) == cap + stg
    assert _kv_term_bytes(c, 32768) == cap + stg


@pytest.mark.parametrize("geo", GEOS)
def test_predict_peak_uses_the_cap(geo):
    s = shape_for(geo)
    c = dataclasses.replace(s, kv_vram_cap_bytes=s.kv_per_token * 4096)
    assert predict_peak_vram(c, 32768) < predict_peak_vram(s, 32768)
    assert predict_peak_vram(c, 2048) == predict_peak_vram(s, 2048)   # below the cap: unchanged


@pytest.mark.parametrize("geo", GEOS)
def test_predict_peak_layer_major_uses_the_cap_and_staging(geo):
    """The other forward branch: exactly the KV excess over the cap comes off,
    exactly the staging goes on."""
    s = dataclasses.replace(shape_for(geo, alloc_factor=1.0), layer_major_prefill=True)
    cap, stg = s.kv_per_token * 4096, 123 * 4096
    c = dataclasses.replace(s, kv_vram_cap_bytes=cap, spill_staging_bytes=stg)
    assert (predict_peak_vram(c, 32768)
            == predict_peak_vram(s, 32768) - (s.kv_per_token * 32768 - cap) + stg)


@pytest.mark.parametrize("geo", list(TIER_GEOMETRIES))
def test_admit_prefix_restore_prices_a_compressed_spilled_entry_at_the_cap(
        geo, gpu, cuda_reads, capsys):
    """The rebuild's KV term is what stays in VRAM (the cap); its transient is one
    layer's K or V tensor, which spilling other layers does not shrink, so it
    stays priced off the whole entry."""
    n = TIER_GEOMETRIES[geo]["kv_layers"]
    cap_start = 40000
    plain = tier_shape_for(geo)
    entry = int(plain.kv_per_token * cap_start)
    cap = int(plain.kv_per_token * 4096)
    shape = dataclasses.replace(plain, kv_vram_cap_bytes=cap)
    tier = FakeTier(2 * 1024 ** 3, gpu)
    m = _hit_model(shape, tier, max_seq_len=65536)
    need = _priced(m, tier, gpu, prompt_len=cap_start + 2, match_len=cap_start,
                   cap_start=cap_start, n_kv_layers=n, compressed=True)
    transient = -(-entry * 7 // n) + -(-entry // 128)
    assert need == cap + transient
    assert f"rebuild {need / 1024 ** 2:.0f}) MiB" in capsys.readouterr().out
