"""Task 4: the derived prefill-stager reserve (spec 6.5)."""
import pytest

from vaayu.vaayu_base import compute_stage_depth, stager_reserve_slabs


def _geo(layers, experts, top_k, expert_bytes):
    return {"expert_bytes": expert_bytes, "num_moe_layers": layers,
            "num_experts": experts, "top_k": top_k,
            "working_set_bytes": top_k * layers * expert_bytes}


QWEN3NEXT_LIKE = (_geo(48, 512, 10, 1_700_000), 1_773_568)
MINIMAX_LIKE = (_geo(62, 256, 8, 8_800_000), 8_818_688)
QWEN36_LIKE = (_geo(40, 256, 8, 2_374_668), 2_392_064)
GEOS = [QWEN3NEXT_LIKE, MINIMAX_LIKE, QWEN36_LIKE]
IDS = ["qwen3next", "minimax", "qwen36"]


def test_qwen36_measured_sizing_gives_105():
    geo, slab = QWEN36_LIKE
    assert stager_reserve_slabs(stager_capable=True, budget_bytes=8855 * slab,
                                slab_bytes=slab, geometry=geo) == 105


@pytest.mark.parametrize("geo,slab", GEOS, ids=IDS)
def test_zero_when_not_stager_capable(geo, slab):
    assert stager_reserve_slabs(stager_capable=False, budget_bytes=100 * slab,
                                slab_bytes=slab, geometry=geo) == 0


@pytest.mark.parametrize("geo,slab", GEOS, ids=IDS)
def test_zero_when_every_layer_fits(geo, slab):
    budget = geo["num_moe_layers"] * geo["num_experts"] * slab
    assert stager_reserve_slabs(stager_capable=True, budget_bytes=budget,
                                slab_bytes=slab, geometry=geo) == 0


@pytest.mark.parametrize("geo,slab", GEOS, ids=IDS)
def test_formula_matches_spec(geo, slab):
    n, e = geo["num_moe_layers"], geo["num_experts"]
    b = n * e * 3 // 4                      # 3/4 of full residency
    budget = b * slab
    expect = (compute_stage_depth(budget, geo) + 1) * (e - b // n)
    assert expect > 0
    assert stager_reserve_slabs(stager_capable=True, budget_bytes=budget,
                                slab_bytes=slab, geometry=geo) == expect


@pytest.mark.parametrize("geo,slab", GEOS, ids=IDS)
def test_reserve_never_shrinks_cache_below_working_set(geo, slab):
    ws_slabs = -(-geo["working_set_bytes"] // slab)
    r = stager_reserve_slabs(stager_capable=True,
                             budget_bytes=(ws_slabs + 10) * slab,
                             slab_bytes=slab, geometry=geo)
    assert 0 <= r <= 10
    assert stager_reserve_slabs(stager_capable=True,
                                budget_bytes=(ws_slabs - 1) * slab,
                                slab_bytes=slab, geometry=geo) == 0


def test_zero_without_slab_bytes():
    geo, _ = QWEN36_LIKE
    assert stager_reserve_slabs(stager_capable=True, budget_bytes=10**10,
                                slab_bytes=0, geometry=geo) == 0
