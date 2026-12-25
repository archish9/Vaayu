"""KV spill, Task 6: the engine LOAD path -- gate, spill plan, spill-aware pinning,
finalize, RAM budget, SpillIO and the one `[Vaayu-Spill]` line.

No model is loaded. The load-path pieces are small methods of VaayuBaseModel,
driven here on bare stand-ins (`object.__new__(VaayuBaseModel)` plus the
attributes each one reads); where the property is "the loader passes X", the
test reads `__init__`'s own source, as this suite already does for other load
sites. Geometries are synthetic (CLAUDE.md §5): a Llama-70B-like and a
Llama-1B-like row from tests/test_vram_plan.py.
"""
import ast
import dataclasses
import inspect
import os
import re
import textwrap
from types import SimpleNamespace

import pytest
import torch

from tests.test_vram_plan import GEOMETRIES, shape_for
from vaayu.kv_spill import gate as G
from vaayu.kv_spill import plan as P
from vaayu.persist.ram_cache import LayerRAMCache
from vaayu.vaayu_base import FP8DynamicCache, VaayuBaseModel
from vaayu.vram_plan import VramPlan

GEOS = ("llama-70b", "llama-1b")
DRAFT = 5
CHUNK = 512
PREFIX = "model.layers"
_GIB = 1024 ** 3


# --- stand-ins -----------------------------------------------------------------

def _kvl(geo):
    g = GEOMETRIES[geo]
    return 2 * g["num_key_value_heads"] * g["head_dim"] * 2


def _status(kv_spill="auto"):
    return {"requested": kv_spill, "on": False, "reason": "undecided",
            "pinned": None, "max_seq_len": None, "dir": None}


def _dense(tmp_path, geo="llama-70b", **over):
    """A dense CUDA load as far as the spill gate can see it."""
    g = GEOMETRIES[geo]
    n = g["num_hidden_layers"]
    m = object.__new__(VaayuBaseModel)
    m.is_moe = False
    m.running_device = "cuda:0"
    m.enable_kv_persist = False
    m.kv_cache_mode = "auto"
    m.loader_strategy = None
    m.draft_tokens = DRAFT
    m.prefill_chunk_size = CHUNK
    m.running_dtype = torch.bfloat16
    m.config = SimpleNamespace(num_hidden_layers=n, num_attention_heads=g["n_heads"],
                               num_key_value_heads=g["num_key_value_heads"],
                               head_dim=g["head_dim"], hidden_size=g["hidden"])
    m.layer_names_dict = {"embed": "model.embed_tokens", "norm": "model.norm",
                          "lm_head": "lm_head", "layer_prefix": PREFIX}
    m.layer_names = (["model.embed_tokens"] + [f"{PREFIX}.{i}" for i in range(n)]
                     + ["model.norm", "lm_head"])
    m.model_local_path = str(tmp_path / "model")
    m.checkpoint_path = str(tmp_path / "model" / "splitted_model")
    m._vram_plan = VramPlan(max_seq_len=8192, reserve_bytes=11 * _GIB,
                            pinning_budget=2 * _GIB, s_max=60000, reason="today")
    m.planned_kv_bytes_per_token = lambda: (n * _kvl(geo), True, "config")
    m.probes_built = 0

    def make_cache():
        m.probes_built += 1
        return FP8DynamicCache(quantize=False)
    m._create_kv_cache = make_cache
    m.kv_spill_status = _status()
    m._kv_spill_plan = None
    m._kv_spill_io = None
    for k, v in over.items():
        setattr(m, k, v)
    return m


@pytest.fixture
def dir_spy(monkeypatch, tmp_path):
    """Records every spill-dir probe; answers OK with plenty of room."""
    calls = []

    def probe(path, need_bytes, **kw):
        calls.append((path, need_bytes))
        return G.DirProbe(True, "", path, 10 ** 12, 2 * 10 ** 12)
    monkeypatch.setattr(G, "probe_spill_dir", probe)
    return calls


def _gate(m, **kw):
    args = dict(kv_spill="auto", kv_spill_dir=None, requested_max_seq_len=None,
                drafter_model_path=None, floor_bytes=int(3.5 * _GIB))
    args.update(kw)
    return VaayuBaseModel._kv_spill_gate(m, **args)


def _plan(geo, *, max_seq_len=4096, pool_bytes=0, floor_bytes=0):
    g = GEOMETRIES[geo]
    row = g["head_dim"] * 2
    shape = dataclasses.replace(shape_for(geo), kv_per_token=g["num_hidden_layers"] * _kvl(geo))
    return P.plan_kv_spill(
        shape=shape, max_seq_len=max_seq_len, draft_tokens=DRAFT,
        n_kv_layers=g["num_hidden_layers"], kv_layer_bytes_per_token=_kvl(geo),
        pool_bytes=pool_bytes, floor_bytes=floor_bytes, chunk=CHUNK,
        row_bytes=(row, row), tail_keep=DRAFT + 1)


def _init_src():
    return inspect.getsource(VaayuBaseModel.__init__)


# --- the brief's tests -----------------------------------------------------------

def test_spill_subclass_carries_the_decode_graph_seam():
    from vaayu.decode_graphs import _SEAM, _install_seams
    from vaayu.kv_spill.cache import SpillKVCache
    _install_seams(SimpleNamespace(_moe_blocks=()))
    assert getattr(SpillKVCache.update, _SEAM, False)


def test_the_spill_subclass_is_imported_before_the_seams_are_installed():
    """`_install_seams` wraps only the FP8DynamicCache subclasses that EXIST when
    it runs, so the import must precede install_decode_graphs on every load."""
    src = _init_src()
    imp = src.index("from .kv_spill.cache import SpillKVCache")
    assert imp < src.index("self._decode_graphs = install_decode_graphs(self)")


def test_engine_signature_defaults_spill_off():
    sig = inspect.signature(VaayuBaseModel.__init__)
    assert sig.parameters["kv_spill"].default is False
    assert sig.parameters["kv_spill_dir"].default is None


def test_batched_generate_refuses_with_spill_on():
    """batched_generate is a generator, so its body -- and the refusal -- runs
    at the first next(), before any work (no keep-awake, no admission)."""
    m = object.__new__(VaayuBaseModel)
    m._kv_spill_plan = object()
    with pytest.raises(NotImplementedError, match="KV_SPILL"):
        next(VaayuBaseModel.batched_generate(m, []))


def test_kv_spill_status_is_set_when_off(monkeypatch):
    """Set at the very top of __init__, so even a load that dies early carries it.
    No stand-in in tests/ runs a full load to `_init_pinned_layers` (the two that
    reach it call the method directly), so this drives the real __init__ up to the
    checkpoint split and stops it there."""
    import vaayu.vaayu_base as vb

    class Stop(Exception):
        pass

    def stop(*a, **kw):
        raise Stop
    monkeypatch.setattr(vb, "find_or_create_local_splitted_path", stop)
    for kv_spill, reason in ((False, G.REASON_DISABLED), ("auto", G.REASON_NOT_CUDA)):
        m = object.__new__(VaayuBaseModel)
        with pytest.raises(Stop):
            VaayuBaseModel.__init__(m, "/nonexistent", device="cpu", kv_spill=kv_spill)
        assert m.kv_spill_status == {"requested": kv_spill, "on": False, "reason": reason,
                                     "pinned": None, "max_seq_len": None, "dir": None}
        assert m._kv_spill_plan is None and m._kv_spill_io is None
        assert m.kv_spill == kv_spill and m.kv_spill_dir is None
        assert VaayuBaseModel.kv_spill_counters(m) is None


def _top_of_init(monkeypatch, kv_spill, device="cpu"):
    """A model through the top of the real __init__ (kv_spill_status set), stopped
    at the checkpoint split, as test_kv_spill_status_is_set_when_off does."""
    import vaayu.vaayu_base as vb

    class Stop(Exception):
        pass

    def stop(*a, **kw):
        raise Stop
    monkeypatch.setattr(vb, "find_or_create_local_splitted_path", stop)
    m = object.__new__(VaayuBaseModel)
    with pytest.raises(Stop):
        VaayuBaseModel.__init__(m, "/nonexistent", device=device, kv_spill=kv_spill)
    return m


@pytest.mark.parametrize("kv_spill,reason", [
    (False, G.REASON_DISABLED), ("auto", G.REASON_NOT_CUDA), (True, G.REASON_NOT_CUDA)])
def test_a_load_without_cuda_prints_the_one_off_line(monkeypatch, capsys, kv_spill, reason):
    """Final review m6 / spec §6.1: every refusal prints `[Vaayu-Spill] OFF:`. The
    gate runs only inside the CUDA plan block, so a CPU load printed nothing."""
    m = _top_of_init(monkeypatch, kv_spill)
    capsys.readouterr()
    VaayuBaseModel._kv_spill_off_without_cuda(m, kv_spill)
    assert capsys.readouterr().out == f"[Vaayu-Spill] OFF: {reason}\n"
    assert m.kv_spill_status["reason"] == reason and m.kv_spill_status["on"] is False


@pytest.mark.parametrize("bad", ["off", "AUTO", None, 0])
def test_a_load_without_cuda_refuses_an_invalid_kv_spill_as_the_gate_does(monkeypatch,
                                                                          capsys, bad):
    from tests.test_kv_spill_gate import _ok_inputs
    with pytest.raises(ValueError) as gate_err:          # what the CUDA path's gate raises
        G.decide_kv_spill(_ok_inputs(kv_spill=bad))
    m = _top_of_init(monkeypatch, bad)
    capsys.readouterr()
    with pytest.raises(ValueError) as cpu_err:
        VaayuBaseModel._kv_spill_off_without_cuda(m, bad)
    assert str(cpu_err.value) == str(gate_err.value)
    assert "[Vaayu-Spill]" not in capsys.readouterr().out


def test_the_cuda_plan_blocks_else_is_the_no_cuda_refusal():
    """The wiring: the `if` that runs the gate (the CUDA plan block) has an `else`
    that calls the no-CUDA refusal with the requested value, so every load that
    skips the gate prints its OFF line."""
    tree = ast.parse(textwrap.dedent(_init_src()))
    (block,) = [n for n in ast.walk(tree) if isinstance(n, ast.If)
                and ast.unparse(n.test) == "device.startswith('cuda') and torch.cuda.is_available()"
                and any(isinstance(c, ast.Call) and getattr(c.func, "attr", None)
                        == "_kv_spill_gate" for b in n.body for c in ast.walk(b))]
    calls = [c for b in block.orelse for c in ast.walk(b) if isinstance(c, ast.Call)
             and getattr(c.func, "attr", None) == "_kv_spill_off_without_cuda"]
    assert [ast.unparse(c) for c in calls] == ["self._kv_spill_off_without_cuda(kv_spill)"]


# --- the gate: lazy, in gate order (R16) ---------------------------------------

@pytest.mark.parametrize("over,kw,reason", [
    ({}, dict(kv_spill=False), G.REASON_DISABLED),
    (dict(is_moe=True), {}, G.REASON_MOE),
    (dict(running_device="cpu"), {}, G.REASON_NOT_CUDA),
])
def test_an_early_refusal_builds_no_probe_cache_and_probes_no_dir(tmp_path, dir_spy,
                                                                   over, kw, reason):
    m = _dense(tmp_path, **over)
    decision, probe, need = _gate(m, **kw)
    assert decision == G.SpillDecision(False, reason)
    assert m.probes_built == 0, "a probe cache was built for a load the gate already refused"
    assert dir_spy == [], "the spill dir was probed for a load the gate already refused"
    assert probe is None and need == 0


@pytest.mark.parametrize("geo", GEOS)
@pytest.mark.parametrize("requested", [None, 32768])
def test_an_eligible_dense_load_probes_the_dir_for_one_worst_case_cache(
        tmp_path, dir_spy, geo, requested):
    """R8: need = n_kv_layers * kvL * (S + draft + 1), S the requested window or
    the plan's s_max when none was asked for."""
    m = _dense(tmp_path, geo)
    n = GEOMETRIES[geo]["num_hidden_layers"]
    decision, probe, need = _gate(m, requested_max_seq_len=requested)
    assert decision == G.SpillDecision(True, G.REASON_ELIGIBLE)
    assert m.probes_built == 1
    S = requested if requested is not None else m._vram_plan.s_max
    assert need == n * _kvl(geo) * (S + DRAFT + 1)
    assert dir_spy == [(G.default_spill_dir(), need)]
    assert probe.ok and probe.path == G.default_spill_dir()


def test_a_refusal_after_the_probe_cache_probes_no_dir(tmp_path, dir_spy):
    m = _dense(tmp_path)
    decision, probe, _ = _gate(m, drafter_model_path="/some/drafter")
    assert decision == G.SpillDecision(False, G.REASON_DRAFTER)
    assert dir_spy == [] and probe is None


class _NotPlainRing(FP8DynamicCache):
    pass


@pytest.mark.parametrize("over,detail", [
    (dict(kv_cache_mode="fp8"), "kv_cache_mode 'fp8' resolves to 'fp8'"),
    (dict(_create_kv_cache=lambda: _NotPlainRing(quantize=False)), "the cache is _NotPlainRing"),
    (dict(_create_kv_cache=lambda: FP8DynamicCache(quantize=True)), "it quantizes K/V"),
    (dict(kv_cache_preallocated=lambda: True), "it is preallocated at max_seq_len"),
])
def test_the_bf16_ring_comes_from_the_gates_own_probe(tmp_path, dir_spy, over, detail):
    """R16: decided off one probe cache, NOT off `_cache_is_windowed` & co., which
    only the prefix-cache refusal sets."""
    m = _dense(tmp_path, **over)
    m._cache_is_windowed = m._cache_is_one_length = m._cache_holds_recurrent_state = False
    decision, _, _ = _gate(m)
    assert decision == G.SpillDecision(False, G.REASON_NOT_BF16_RING.format(detail=detail))
    assert dir_spy == []


def test_a_recurrent_or_one_length_probe_refuses(tmp_path, dir_spy):
    one = FP8DynamicCache(quantize=False)
    one.is_one_length = True
    m = _dense(tmp_path, _create_kv_cache=lambda: one)
    assert _gate(m)[0].reason == G.REASON_NOT_BF16_RING.format(
        detail="it is served at one length only")


def test_layout_must_match_the_plans_kv_figure(tmp_path, dir_spy):
    n = GEOMETRIES["llama-70b"]["num_hidden_layers"]
    m = _dense(tmp_path, planned_kv_bytes_per_token=lambda: ((n - 1) * _kvl("llama-70b"),
                                                            True, "config"))
    assert _gate(m)[0] == G.SpillDecision(False, G.REASON_NO_LAYOUT)


def test_a_non_uniform_config_refuses(tmp_path, dir_spy):
    m = _dense(tmp_path)
    m.config.sliding_window = 4096
    assert _gate(m)[0] == G.SpillDecision(False, G.REASON_NOT_UNIFORM)


@pytest.mark.parametrize("chunk", [0, -1])
def test_an_unchunked_prefill_refuses_spill_and_probes_no_dir(tmp_path, dir_spy, chunk):
    """R31: PREFILL_CHUNK_SIZE=0 is the server's off switch for chunking, and
    spill's grow_step, write area, chunk transient and tail all assume chunks
    (grow_step 0 divides by zero at the first ring growth)."""
    m = _dense(tmp_path, prefill_chunk_size=chunk)
    decision, probe, need = _gate(m)
    assert decision == G.SpillDecision(False, G.REASON_UNCHUNKED)
    assert dir_spy == [] and probe is None and need == 0
    VaayuBaseModel._kv_spill_off(m, decision.reason)
    assert m.kv_spill_status["on"] is False
    assert m.kv_spill_status["reason"] == "PREFILL_CHUNK_SIZE=0 (unchunked prefill)"


# --- the spill dir (R13) -------------------------------------------------------

@pytest.mark.parametrize("inside", ["model", "model/splitted_model/kv"])
def test_a_spill_dir_inside_the_model_dir_is_refused(tmp_path, dir_spy, inside):
    m = _dense(tmp_path)
    (tmp_path / "model").mkdir()
    target = tmp_path / inside
    decision, probe, _ = _gate(m, kv_spill_dir=str(target))
    assert not decision.on and decision.reason.startswith(G.REASON_DIR.format(reason=""))
    assert "model directory" in decision.reason
    assert dir_spy == [], "a dir inside the model dir was probed (and so created)"
    assert not probe.ok
    if inside != "model":
        assert not target.exists()


def test_the_spill_dir_is_user_expanded(tmp_path, dir_spy, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    m = _dense(tmp_path)
    decision, probe, _ = _gate(m, kv_spill_dir="~/kv")
    assert decision.on
    assert dir_spy[0][0] == str(tmp_path / "home" / "kv") == probe.path


# --- plan inputs: floor, pool, layout (R20) -------------------------------------

@pytest.mark.parametrize("geo", GEOS)
def test_plan_args_derive_the_layout_from_config_and_dtype(tmp_path, geo):
    g = GEOMETRIES[geo]
    m = _dense(tmp_path, geo)
    shape = shape_for(geo)
    args = VaayuBaseModel._kv_spill_plan_args(m, shape=shape, floor_bytes=123,
                                              pool_bytes=456)
    assert args == dict(shape=shape, draft_tokens=DRAFT,
                        n_kv_layers=g["num_hidden_layers"],
                        kv_layer_bytes_per_token=_kvl(geo), pool_bytes=456,
                        floor_bytes=123, chunk=CHUNK,
                        row_bytes=(g["head_dim"] * 2, g["head_dim"] * 2),
                        tail_keep=DRAFT + 1)
    P.plan_kv_spill(max_seq_len=4096, **args)          # every argument it needs


def _calls_in_init(name):
    tree = ast.parse(textwrap.dedent(_init_src()))
    return [c for c in ast.walk(tree) if isinstance(c, ast.Call)
            and getattr(c.func, "attr", getattr(c.func, "id", None)) == name]


def _kw(call, arg):
    return next(ast.unparse(k.value) for k in call.keywords if k.arg == arg)


def test_the_spill_floor_is_the_floor_plan_vram_is_given():
    """R20: never the bare _VRAM_RESERVE_FLOOR_BYTES -- under a score-materializing
    kernel the load's own floor is larger, and spill must not reserve below it."""
    floors = {_kw(c, "reserve_floor") for c in _calls_in_init("plan_vram")
              if any(k.arg == "free_vram" and ast.unparse(k.value) == "_free_vram"
                     for k in c.keywords) and _kw(c, "shape") == "_shape"}
    assert floors == {"_derive_floor"}
    (gate,) = _calls_in_init("_kv_spill_gate")
    (args,) = _calls_in_init("_kv_spill_plan_args")
    assert _kw(gate, "floor_bytes") == "_derive_floor" == _kw(args, "floor_bytes")
    assert _kw(args, "pool_bytes") == "_free_vram - _layer_slack"
    assert _kw(args, "shape") == "_shape"


# --- pinning: pass 1 is today's, pass 2 (requested window only) adds spill room (R25)

class _Strategy:
    def __init__(self, sizes):
        self.sizes = sizes
        self.injected = []

    def load_from_disk(self, layer_name, checkpoint_path):
        return {f"{layer_name}.w": torch.empty(self.sizes.get(layer_name, 0),
                                               dtype=torch.uint8)}

    def inject_to_gpu(self, model, layer_name, tensors, *a, **kw):
        self.injected.append(layer_name)


def _pin_model(n_layers, layer_bytes, *, budget):
    names = {"embed": "model.embed_tokens", "norm": "model.norm", "lm_head": "lm_head",
             "layer_prefix": PREFIX}
    sizes = {f"{PREFIX}.{i}": layer_bytes for i in range(n_layers)}
    sizes.update({"model.embed_tokens": 0, "model.norm": 0, "lm_head": 0})
    m = SimpleNamespace(
        layer_names_dict=names, loader_strategy=_Strategy(sizes), checkpoint_path="/x",
        model=SimpleNamespace(model=SimpleNamespace(layers=[None] * n_layers)),
        running_device="cpu", running_dtype=torch.bfloat16, hf_quantizer=None,
        pinned_layer_names=set(), non_expert_pinned_layer_names=set(), is_moe=False,
        max_pinned_layers=-1)
    m._get_vram_pinning_budget = lambda: budget
    m._install_cpu_resident_embedding = lambda tensors=None: False
    m._dense_transformer_layer_size = lambda: (0, 0)
    return m


def _xformer_pinned(m):
    return sorted(int(n.rsplit(".", 1)[1]) for n in m.pinned_layer_names
                  if n.startswith(PREFIX + "."))


def _loadable(tmp_path, geo, *, layer_bytes, today_budget, max_pinned=-1, shared=0):
    """A dense stand-in that can run the REAL _init_pinned_layers (both passes) and
    _kv_spill_finalize. Its pinning budget is read off the plan at call time, so a
    plan swapped before pass 1 would show up in the pins."""
    n = GEOMETRIES[geo]["num_hidden_layers"]
    m = _dense(tmp_path, geo)
    sizes = {f"{PREFIX}.{i}": layer_bytes for i in range(n)}
    sizes.update({"model.embed_tokens": shared, "model.norm": shared, "lm_head": shared})
    m.loader_strategy = _Strategy(sizes)
    m.model = SimpleNamespace(model=SimpleNamespace(layers=[None] * n))
    m.hf_quantizer = None
    m.pinned_layer_names, m.non_expert_pinned_layer_names = set(), set()
    m.max_pinned_layers = max_pinned
    m._vram_plan = dataclasses.replace(m._vram_plan, pinning_budget=today_budget)
    m._get_vram_pinning_budget = lambda: m._vram_plan.pinning_budget
    m._install_cpu_resident_embedding = lambda tensors=None: False
    m._dense_transformer_layer_size = lambda: (0, 0)
    m._vram_shape = shape_for(geo)
    m.max_seq_len = m._vram_plan.max_seq_len
    return m


S_REQ = 4096
L_BYTES = 1000


def _requested(tmp_path, geo, *, k_today, k_total, pool=None, **kw):
    """Pass 1 (today's flat budget) pins k_today layers. The spill plan's pool leaves
    pin_fits room for exactly k_total pins: pool = reserve_for(k_total) + (k_total + 1)
    layers, so the (k_total + 1)-th layer misses by the reserve growth alone -- and an
    off-by-one in n_pinned_after (reserve_for(n) for the n-th pin) WOULD pin it."""
    L = L_BYTES
    m = _loadable(tmp_path, geo, layer_bytes=L, today_budget=k_today * L + L // 2, **kw)
    args = VaayuBaseModel._kv_spill_plan_args(m, shape=shape_for(geo), floor_bytes=0,
                                              pool_bytes=0)
    base = P.plan_kv_spill(max_seq_len=S_REQ, **args)
    args["pool_bytes"] = (pool if pool is not None
                          else base.reserve_for(k_total) + (k_total + 1) * L)
    return m, args, m._vram_plan


def test_nothing_is_swapped_into_the_plan_before_pass_one():
    """R25: pass 1 is today's pinning, byte for byte -- no spill budget beforehand."""
    src = _init_src()
    before = src[src.index("self._kv_spill_gate("):src.index("self._init_pinned_layers()")]
    assert "self._vram_plan =" not in before and "weights_room" not in before
    assert "self._kv_spill_prepare(" not in before         # the old pre-pin budget swap
    assert not hasattr(VaayuBaseModel, "_kv_spill_prepare")


def test_finalize_runs_after_pinning_and_before_the_ram_layer_cache():
    src = _init_src()
    assert (src.index("self._init_pinned_layers()") < src.index("self._kv_spill_finalize(")
            < src.index("self.ram_cache = LayerRAMCache(_cache_budget)"))


@pytest.mark.parametrize("geo", GEOS)
@pytest.mark.parametrize("k_today,k", [(0, 0), (0, 3), (1, 3)])
def test_pass_two_pins_by_pin_fits_from_the_first_unpinned_layer(tmp_path, capsys, geo,
                                                                 k_today, k):
    """Each pass-2 pin must fit the weights room LEFT at the pin count AFTER it: the
    reserve grows with every pinned layer's full-window KV. The pool leaves exactly
    k pins (see _requested), so checking the n-th pin at reserve_for(n - 1) pins one more."""
    m, args, _ = _requested(tmp_path, geo, k_today=k_today, k_total=k)
    used = VaayuBaseModel._init_pinned_layers(m)
    assert _xformer_pinned(m) == list(range(k_today)) and used == k_today * L_BYTES
    plan = P.plan_kv_spill(max_seq_len=S_REQ, **args)
    capsys.readouterr()
    used = VaayuBaseModel._init_pinned_layers(m, spill_plan=plan, used=used)
    assert _xformer_pinned(m) == list(range(k)) and used == k * L_BYTES
    out = capsys.readouterr().out
    assert (f"[Vaayu-Pin] KV-spill pass: budget exhausted at {PREFIX}.{k} "
            f"({k * L_BYTES / 1e9:.2f}/{plan.weights_room(k + 1) / 1e9:.2f} GB)") in out
    for i in range(k_today, k):
        assert f"[Vaayu-Pin] KV-spill pass: pinned {PREFIX}.{i}: " in out
    assert "[Vaayu-Pin] KV-spill pass: skip" not in out   # pass 1's names are skipped silently


def _lm_head_skipped(tmp_path, geo, *, k_today, max_pinned=-1):
    """Pass 1 pins k_today transformer layers but skips lm_head (H bytes, past
    today's budget)."""
    L, H = L_BYTES, 5 * L_BYTES
    m = _loadable(tmp_path, geo, layer_bytes=L, today_budget=k_today * L + L // 2,
                  max_pinned=max_pinned)
    m.loader_strategy.sizes["lm_head"] = H
    args = VaayuBaseModel._kv_spill_plan_args(m, shape=shape_for(geo), floor_bytes=0,
                                              pool_bytes=0)
    return m, args, H


@pytest.mark.parametrize("geo", GEOS)
def test_pass_two_leaves_the_shared_layers_as_pass_one_left_them(tmp_path, capsys, geo):
    """R27: the KV-spill pass pins TRANSFORMER layers only. lm_head missed today's
    budget; with room for it AND layers, pass 2 still pins only layers."""
    L = L_BYTES
    m, args, H = _lm_head_skipped(tmp_path, geo, k_today=2)
    used = VaayuBaseModel._init_pinned_layers(m)
    assert "lm_head" not in m.pinned_layer_names and _xformer_pinned(m) == [0, 1]
    base = P.plan_kv_spill(max_seq_len=S_REQ, **args)
    plan = dataclasses.replace(base, pool_bytes=base.reserve_for(3) + 4 * L + H)
    capsys.readouterr()
    used = VaayuBaseModel._init_pinned_layers(m, spill_plan=plan, used=used)
    assert "lm_head" not in m.pinned_layer_names and _xformer_pinned(m) == [0, 1, 2]
    assert used == 3 * L
    out = capsys.readouterr().out
    assert "lm_head" not in out and "embed_tokens" not in out and "model.norm" not in out


@pytest.mark.parametrize("geo", GEOS)
@pytest.mark.parametrize("k_today,max_pinned", [(2, -1), (0, 0)])
def test_room_for_a_shared_layer_alone_turns_spill_off(tmp_path, capsys, geo, k_today,
                                                       max_pinned):
    """R27 (the re-review's repro): pass 2 has room for the lm_head pass 1 skipped but
    not for one more transformer layer. Spill would gain no transformer layer, so it
    is OFF, the plan is today's, and lm_head stays unpinned."""
    m, args, H = _lm_head_skipped(tmp_path, geo, k_today=k_today, max_pinned=max_pinned)
    today, shape = m._vram_plan, m._vram_shape
    used = VaayuBaseModel._init_pinned_layers(m)
    pass_one = set(m.pinned_layer_names)
    assert "lm_head" not in pass_one and _xformer_pinned(m) == list(range(k_today))
    base = P.plan_kv_spill(max_seq_len=S_REQ, **args)
    args["pool_bytes"] = base.reserve_for(k_today) + k_today * L_BYTES + H
    plan = P.plan_kv_spill(max_seq_len=S_REQ, **args)
    assert P.pin_fits(plan, used, H, k_today)                    # lm_head would fit
    assert not P.pin_fits(plan, used, L_BYTES, k_today + 1)      # one more layer would not
    capsys.readouterr()
    VaayuBaseModel._kv_spill_finalize(m, args, today=today, requested_max_seq_len=S_REQ,
                                      pinned_bytes=used)
    reason = P.REASON_NO_PIN_GAIN.format(n=k_today)
    assert capsys.readouterr().out.endswith(f"[Vaayu-Spill] OFF: {reason}\n")
    assert m._vram_plan is today and m._vram_shape is shape and m._kv_spill_plan is None
    assert m.pinned_layer_names == pass_one and "lm_head" not in m.pinned_layer_names


def test_pass_one_keeps_the_flat_budget(capsys):
    m = _pin_model(8, 1000, budget=3500)
    assert VaayuBaseModel._init_pinned_layers(m) == 3000
    assert _xformer_pinned(m) == [0, 1, 2]
    out = capsys.readouterr().out
    assert f"[Vaayu-Pin] budget exhausted at {PREFIX}.3 (0.00/0.00 GB)" in out
    assert "KV-spill pass" not in out


@pytest.mark.parametrize("geo", GEOS)
def test_a_requested_window_extended_by_pass_two_turns_on(tmp_path, capsys, geo):
    m, args, today = _requested(tmp_path, geo, k_today=2, k_total=5)
    used = VaayuBaseModel._init_pinned_layers(m)
    VaayuBaseModel._kv_spill_finalize(m, args, today=today, requested_max_seq_len=S_REQ,
                                      pinned_bytes=used)
    plan = m._kv_spill_plan
    n = GEOMETRIES[geo]["num_hidden_layers"]
    assert plan == P.plan_kv_spill(max_seq_len=S_REQ, **args)
    assert _xformer_pinned(m) == list(range(5)) and m._kv_spill_pinned == frozenset(range(5))
    assert m._kv_spill_order == tuple(range(n - 1, 4, -1))
    assert m.max_seq_len == S_REQ == m._vram_plan.max_seq_len
    assert m._vram_plan.reserve_bytes == plan.reserve_for(5)
    assert m._vram_plan.pinning_budget == args["pool_bytes"] - plan.reserve_for(5)
    assert m._vram_shape == plan.capped_shape(5)
    assert "caller-supplied" in m._vram_plan.reason
    assert "[Vaayu-Spill]" not in capsys.readouterr().out   # the ON line waits for SpillIO


def _spill_off_pins(tmp_path, geo, **kw):
    """The pin set of the same stand-in loaded with spill off: pass 1 alone."""
    m, _, _ = _requested(tmp_path, geo, **kw)
    VaayuBaseModel._init_pinned_layers(m)
    return set(m.pinned_layer_names)


@pytest.mark.parametrize("geo", GEOS)
@pytest.mark.parametrize("case,kw,n_today", [
    ("pool-bound", dict(k_today=3, k_total=3), 3),
    ("MAX_PINNED_LAYERS already met", dict(k_today=3, k_total=10, max_pinned=3), 3),
    ("library default max_pinned_layers=0", dict(k_today=3, k_total=10, max_pinned=0), 0),
])
def test_pass_two_pinning_nothing_turns_spill_off_with_the_plan_untouched(
        tmp_path, capsys, geo, case, kw, n_today):
    """R25 / Minor 5: spill ON with no extra pins only spills KV that fits (measured
    ~8 % slower), so it is refused, and the load is exactly today's."""
    m, args, today = _requested(tmp_path, geo, **kw)
    shape, msl = m._vram_shape, m.max_seq_len
    used = VaayuBaseModel._init_pinned_layers(m)
    capsys.readouterr()
    VaayuBaseModel._kv_spill_finalize(m, args, today=today, requested_max_seq_len=S_REQ,
                                      pinned_bytes=used)
    reason = P.REASON_NO_PIN_GAIN.format(n=n_today)
    assert capsys.readouterr().out.endswith(f"[Vaayu-Spill] OFF: {reason}\n")
    assert m._vram_plan is today and m._vram_shape is shape and m.max_seq_len == msl
    assert m._kv_spill_plan is None
    assert m.pinned_layer_names == _spill_off_pins(tmp_path, geo, **kw)
    assert m.kv_spill_status["reason"] == reason and not m.kv_spill_status["on"]


@pytest.mark.parametrize("geo", GEOS)
def test_pass_two_never_pins_the_last_layer(tmp_path, capsys, geo):
    n = GEOMETRIES[geo]["num_hidden_layers"]
    m, args, today = _requested(tmp_path, geo, k_today=2, k_total=0, pool=14 * _GIB)
    used = VaayuBaseModel._init_pinned_layers(m)
    VaayuBaseModel._kv_spill_finalize(m, args, today=today, requested_max_seq_len=S_REQ,
                                      pinned_bytes=used)
    assert _xformer_pinned(m) == list(range(n - 1))
    assert m._kv_spill_plan is not None and m._kv_spill_order == (n - 1,)
    # IMPORTANT 1: the plan left in place never reports less room than was pinned.
    assert m._vram_plan.pinning_budget >= (n - 1) * L_BYTES
    assert f"[Vaayu-Pin] KV-spill pass: stopped at {PREFIX}.{n - 1}" in capsys.readouterr().out


@pytest.mark.parametrize("geo", GEOS)
@pytest.mark.parametrize("requested", [None, S_REQ])
def test_every_layer_pinned_by_pass_one_restores_todays_plan(tmp_path, capsys, geo, requested):
    n = GEOMETRIES[geo]["num_hidden_layers"]
    m = _loadable(tmp_path, geo, layer_bytes=L_BYTES, today_budget=(n + 1) * L_BYTES)
    today, shape = m._vram_plan, m._vram_shape
    used = VaayuBaseModel._init_pinned_layers(m)
    assert _xformer_pinned(m) == list(range(n))
    capsys.readouterr()
    args = VaayuBaseModel._kv_spill_plan_args(m, shape=shape, floor_bytes=int(3.5 * _GIB),
                                              pool_bytes=14 * _GIB)
    VaayuBaseModel._kv_spill_finalize(m, args, today=today, requested_max_seq_len=requested,
                                      pinned_bytes=used)
    assert m._vram_plan is today and m._vram_shape is shape and m._kv_spill_plan is None
    assert m.max_seq_len == today.max_seq_len
    assert capsys.readouterr().out == f"[Vaayu-Spill] OFF: {P.REASON_ALL_PINNED}\n"
    assert m.kv_spill_status["reason"] == P.REASON_ALL_PINNED and not m.kv_spill_status["on"]


# --- after pinning: finalize, default window (one pass) ---------------------------

def _finalize_model(tmp_path, geo, n_pinned):
    """No pin machinery at all: a default-window finalize must not run pass 2."""
    m = _dense(tmp_path, geo)
    m.pinned_layer_names = {"model.norm"} | {f"{PREFIX}.{i}" for i in range(n_pinned)}
    m._vram_shape = shape_for(geo)
    m.max_seq_len = m._vram_plan.max_seq_len
    return m


@pytest.mark.parametrize("geo", GEOS)
def test_a_default_window_derives_past_today_and_rebuilds_the_plan(tmp_path, capsys, geo):
    n = GEOMETRIES[geo]["num_hidden_layers"]
    m = _finalize_model(tmp_path, geo, n_pinned=n // 4)
    today = m._vram_plan
    floor = int(3.5 * _GIB)
    args = VaayuBaseModel._kv_spill_plan_args(m, shape=shape_for(geo), floor_bytes=floor,
                                              pool_bytes=14 * _GIB)
    VaayuBaseModel._kv_spill_finalize(m, args, today=today, requested_max_seq_len=None,
                                      pinned_bytes=0)
    plan = m._kv_spill_plan
    assert plan is not None and m.max_seq_len == plan.max_seq_len > today.max_seq_len
    assert m._kv_spill_pinned == frozenset(range(n // 4))
    assert m._kv_spill_order == tuple(range(n - 1, n // 4 - 1, -1))
    assert m._kv_spill_tail_keep == DRAFT + 1
    vp = m._vram_plan
    assert (vp.max_seq_len, vp.reserve_bytes, vp.s_max) == (plan.max_seq_len, floor, today.s_max)
    assert vp.pinning_budget == 14 * _GIB - floor
    assert m._vram_shape == plan.capped_shape(n // 4)
    # R22: rebuilt from the final numbers, not today's text plus a suffix.
    assert vp.reason.endswith("; KV spill ON") and "today" not in vp.reason
    assert f"max_seq_len={plan.max_seq_len}" in vp.reason
    assert f"{floor / _GIB:.2f} GiB" in vp.reason
    assert capsys.readouterr().out == ""          # the ON line waits for SpillIO


# --- the RAM layer cache budget (R21) ---------------------------------------------

@pytest.mark.parametrize("geo", GEOS)
def test_the_ram_cache_keeps_its_whole_budget_at_load(tmp_path, geo):
    """Task 11a: the host ring is no longer cut from the budget at load (on
    Llama-3.3-70B that cost a cached layer, 34 -> 33, and +1.36 % decode at ~1k
    context with nothing spilled). It comes out only while a request spills, and
    the note says so."""
    m = _dense(tmp_path, geo)
    m._kv_spill_plan = _plan(geo)
    ring = m._kv_spill_plan.host_ring_bytes()
    budget, note = VaayuBaseModel._kv_spill_ram_budget(m, 10 * ring, "RAM layer cache budget")
    assert budget == 10 * ring
    assert note == (f"RAM layer cache budget; KV spill host ring {ring / 1e9:.2f} GB comes "
                    f"out of it only while a request spills")
    assert VaayuBaseModel._kv_spill_ram_budget(m, ring // 2, "x")[0] == ring // 2


def test_the_ram_cache_budget_is_untouched_with_spill_off(tmp_path):
    m = _dense(tmp_path)
    assert VaayuBaseModel._kv_spill_ram_budget(m, 12345, "note") == (12345, "note")


def test_spill_io_is_built_after_the_ram_cache_is_populated():
    """R21: SpillIO lends its host ring's RAM out of the RAM layer cache while it
    is held (Task 11a), so the cache exists, populated at its whole budget, before
    SpillIO is built and wired to it."""
    src = _init_src()
    detect = src.index("_cache_budget = auto_detect_cache_budget(")
    take = src.index("self._kv_spill_ram_budget(_cache_budget, _budget_note)")
    assert detect < take < src.index("self.ram_cache = LayerRAMCache(_cache_budget)")
    assert src.index("self._prepopulate_ram_cache()") < src.index("self._kv_spill_start_io(")


# --- SpillIO and the ON line ----------------------------------------------------

def _on_model(tmp_path, geo="llama-1b", n_pinned=4, max_seq_len=1024):
    m = _finalize_model(tmp_path, geo, n_pinned)
    m.running_device = "cpu"                      # SpillIO's CPU path, as in its tests
    n = GEOMETRIES[geo]["num_hidden_layers"]
    plan = _plan(geo, max_seq_len=max_seq_len, pool_bytes=14 * _GIB)
    m._kv_spill_plan = plan
    m._kv_spill_pinned = frozenset(range(n_pinned))
    m._kv_spill_order = tuple(range(n - 1, n_pinned - 1, -1))
    m._vram_shape = plan.capped_shape(n_pinned)
    m._vram_plan = dataclasses.replace(m._vram_plan, max_seq_len=max_seq_len,
                                       reserve_bytes=plan.reserve_for(n_pinned))
    m.max_seq_len = max_seq_len
    m.ram_cache = LayerRAMCache(16 * _GIB)        # built before SpillIO, as __init__ does
    return m, plan


def test_spill_io_starts_and_prints_the_one_on_line(tmp_path, capsys):
    m, plan = _on_model(tmp_path)
    spill = tmp_path / "spill"
    spill.mkdir()
    probe = G.DirProbe(True, "", str(spill), 100 * _GIB, 400 * _GIB)
    need = 3 * _GIB
    VaayuBaseModel._kv_spill_start_io(m, probe, need, today=m._vram_plan,
                                      requested_max_seq_len=None)
    try:
        io = m._kv_spill_io
        assert io is not None and io.plan is plan and io.directory == str(spill)
        assert io.disk_budget_bytes == 100 * _GIB - max(int(G._FREE_FRACTION * 400 * _GIB), need)
        shape = m._vram_shape
        out = capsys.readouterr().out
        assert out == (
            f"[Vaayu-Spill] ON: dir={spill}, pinned=4/16 transformer layers, "
            f"max_seq_len=1024, reserve={m._vram_plan.reserve_bytes / _GIB:.2f} GiB "
            f"(KV cap {shape.kv_vram_cap_bytes / _GIB:.2f} GiB, staging "
            f"{shape.spill_staging_bytes / _GIB:.2f} GiB), host ring "
            f"{plan.host_ring_bytes() / _GIB:.2f} GiB, disk budget "
            f"{io.disk_budget_bytes / _GIB:.1f} GiB\n")
        assert m.kv_spill_status == {"requested": "auto", "on": True,
                                     "reason": G.REASON_ELIGIBLE, "pinned": 4,
                                     "max_seq_len": 1024, "dir": str(spill)}
        assert VaayuBaseModel.kv_spill_counters(m) == dataclasses.asdict(io.counters)
        # Task 11a: the load pins nothing and takes nothing from the RAM layer cache.
        assert not io.host_held and m.ram_cache.budget_bytes == 16 * _GIB
    finally:
        m._kv_spill_io.close()


def test_a_decode_flush_that_overflows_the_write_area_is_warned(tmp_path, capsys):
    """CLAUDE.md §5: a real limit of the geometry is warned, never silent. With
    chunk 512 the write area holds WRITE_SLOTS * (512 + G) positions; 16 spilled
    layers at G = 32 do not reach it, so shrink the chunk to make them."""
    m, plan = _on_model(tmp_path, n_pinned=0)
    plan = dataclasses.replace(plan, chunk=8)
    m._kv_spill_plan = plan
    m._kv_spill_pinned = frozenset()
    spill = tmp_path / "spill"
    spill.mkdir()
    VaayuBaseModel._kv_spill_start_io(m, G.DirProbe(True, "", str(spill), 100 * _GIB,
                                                    400 * _GIB), _GIB,
                                      today=m._vram_plan, requested_max_seq_len=None)
    try:
        out = capsys.readouterr().out
        write_positions = P.WRITE_SLOTS * (plan.chunk + plan.granularity)
        assert 16 * plan.granularity > write_positions
        assert "[Vaayu-Spill] WARNING:" in out and f"{write_positions}-position" in out
    finally:
        m._kv_spill_io.close()


_LANDING_OOM = "CUDA out of memory (injected: landing buffer)"


def _failing_landing_buffer(monkeypatch):
    """A real SpillIO whose landing-buffer allocation fails. Since Task 11a the host
    ring is mapped at load but page-locked only while a request spills, so a
    cudaHostRegister failure cannot stop a load any more (it fails that request:
    test_a_pin_failure_surfaces_at_hold_time_...); the mmap, the landing buffers
    and the threads still can."""
    real_empty = torch.empty

    def empty(*a, **kw):
        if "device" in kw:
            raise RuntimeError(_LANDING_OOM)
        return real_empty(*a, **kw)
    monkeypatch.setattr(torch, "empty", empty)


def test_a_spill_io_failure_on_a_default_window_falls_back_to_todays_load(
        tmp_path, monkeypatch, capsys):
    """R26: a default window pins exactly today's layers (one pass), so a SpillIO
    failure can fall back to OFF instead of stopping the load."""
    m, plan = _on_model(tmp_path)
    today = dataclasses.replace(m._vram_plan, max_seq_len=512)   # a distinct object
    _failing_landing_buffer(monkeypatch)
    VaayuBaseModel._kv_spill_start_io(m, G.DirProbe(True, "", str(tmp_path), 10 ** 12,
                                                    10 ** 12), 1,
                                      today=today, requested_max_seq_len=None)
    assert m._vram_plan is today and m._vram_shape is plan.shape and m.max_seq_len == 512
    assert m._kv_spill_plan is None and m._kv_spill_io is None
    assert (m._kv_spill_pinned, m._kv_spill_order, m._kv_spill_tail_keep) == (
        frozenset(), (), None)
    reason = m.kv_spill_status["reason"]
    assert not m.kv_spill_status["on"] and _LANDING_OOM in reason
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 2 and out[0].startswith("[Vaayu-Spill] WARNING:")
    assert _LANDING_OOM in out[0] and "max_seq_len=512" in out[0]
    # R28b, since Task 11a: nothing was cut from the RAM layer cache, so the line
    # claims no cut, and the cache keeps its whole budget.
    assert "under its budget" not in out[0] and "not given back" not in out[0]
    assert m.ram_cache.budget_bytes == 16 * _GIB
    assert out[1] == f"[Vaayu-Spill] OFF: {reason}"
    assert VaayuBaseModel.kv_spill_counters(m) is None


def test_a_spill_io_failure_on_a_requested_window_fails_the_load_naming_the_knob(
        tmp_path, monkeypatch):
    """R21/R26: a requested window turned ON only because pass 2 pinned MORE layers
    than today's plan has room for, so falling back to OFF would over-pin."""
    m, _ = _on_model(tmp_path)
    _failing_landing_buffer(monkeypatch)
    with pytest.raises(RuntimeError, match="KV_SPILL = False") as exc:
        VaayuBaseModel._kv_spill_start_io(m, G.DirProbe(True, "", str(tmp_path), 10 ** 12,
                                                        10 ** 12), 1,
                                          today=m._vram_plan, requested_max_seq_len=1024)
    assert "KV-spill pinning pass" in str(exc.value)
    assert _LANDING_OOM in str(exc.value)


def _cached_ram(m, layer_bytes):
    """Fill the RAM layer cache as pre-population does: every transformer layer that
    is not pinned, in forward order, `layer_bytes` each (meta tensors: no RAM), the
    budget exactly what it holds (full)."""
    n = sum(1 for name in m.layer_names if name.startswith(PREFIX + "."))
    names = [f"{PREFIX}.{i}" for i in range(n) if i not in m._kv_spill_pinned]
    m.ram_cache = LayerRAMCache(len(names) * layer_bytes)
    for name in names:
        assert m.ram_cache.put_sync(
            name, {"w": torch.empty(layer_bytes, dtype=torch.uint8, device="meta")})
    return names


def _start(m, tmp_path):
    spill = tmp_path / "spill"
    spill.mkdir()
    VaayuBaseModel._kv_spill_start_io(m, G.DirProbe(True, "", str(spill), 100 * _GIB,
                                                    400 * _GIB), _GIB,
                                      today=m._vram_plan, requested_max_seq_len=None)
    assert m.kv_spill_status["on"]
    return m._kv_spill_io


@pytest.mark.parametrize("geo", GEOS)
def test_spill_io_lends_the_host_ring_out_of_the_ram_layer_cache_while_held(
        tmp_path, capsys, geo):
    """Task 11a wiring: on_hold shrinks the RAM layer cache by the ring's bytes,
    evicting the layer used LAST in the forward first (rank = place in
    layer_names), before the pin; on_release grows it back. One line each way."""
    m, plan = _on_model(tmp_path, geo)
    ring = plan.host_ring_bytes()
    layer = ring * 2 // 3                              # the ring needs two layers
    names = _cached_ram(m, layer)
    budget0, usage0 = m.ram_cache.budget_bytes, m.ram_cache.current_usage
    io = _start(m, tmp_path)
    try:
        capsys.readouterr()
        assert not io.host_held and m.ram_cache.budget_bytes == budget0
        assert m.ram_cache.current_usage == usage0      # the load lent nothing
        io.hold_host()
        assert io.host_held
        assert m.ram_cache.budget_bytes == budget0 - ring
        assert sorted(set(names) - set(m.ram_cache.cache)) == sorted(names[-2:])
        assert m.ram_cache.current_usage == usage0 - 2 * layer <= m.ram_cache.budget_bytes
        io.release_host()
        assert not io.host_held and m.ram_cache.budget_bytes == budget0
        held, released = capsys.readouterr().out.splitlines()
        assert re.fullmatch(
            rf"\[Vaayu-Spill\] host ring held: {ring / 1e9:.2f} GB pinned in \d+\.\d ms "
            rf"\(RAM layer cache lend \d+\.\d ms\); "
            rf"RAM layer cache gave back 2 layer\(s\) \({2 * layer / 1e9:.2f} GB\), budget "
            rf"{budget0 / 1e9:.2f} -> {(budget0 - ring) / 1e9:.2f} GB", held), held
        assert re.fullmatch(
            rf"\[Vaayu-Spill\] host ring released in \d+\.\d ms; RAM layer cache budget "
            rf"back to {budget0 / 1e9:.2f} GB", released), released
    finally:
        io.close()


def test_a_pin_failure_surfaces_at_hold_time_naming_the_knob_and_the_ram_comes_back(
        tmp_path, monkeypatch):
    """Moved from load (R26's old injection): a cudaHostRegister failure now fails
    the REQUEST that needed the ring, naming KV_SPILL, and the RAM layer cache gets
    its budget back; the load stays ON."""
    from vaayu.kv_spill.io import SpillIOError
    m, plan = _on_model(tmp_path)
    _cached_ram(m, plan.host_ring_bytes() // 2)
    budget0 = m.ram_cache.budget_bytes
    io = _start(m, tmp_path)
    try:
        at_pin = []

        def boom():
            at_pin.append(m.ram_cache.budget_bytes)
            raise RuntimeError(f"KV spill: cudaHostRegister of {io.host_bytes} bytes "
                               f"failed (cudaError.memoryAllocation)")
        monkeypatch.setattr(io._arena, "pin", boom)
        with pytest.raises(SpillIOError, match="KV_SPILL") as exc:
            io.hold_host()
        assert "cudaHostRegister" in str(exc.value) and str(io.host_bytes) in str(exc.value)
        assert at_pin == [budget0 - io.host_bytes]       # the cache gave back first
        assert not io.host_held and m.ram_cache.budget_bytes == budget0
        assert m.kv_spill_status["on"] and m._kv_spill_io is io
    finally:
        io.close()


def test_an_off_decision_prints_one_line_and_fills_the_status(tmp_path, capsys):
    m = _dense(tmp_path)
    VaayuBaseModel._kv_spill_off(m, G.REASON_MOE)
    assert capsys.readouterr().out == f"[Vaayu-Spill] OFF: {G.REASON_MOE}\n"
    assert m.kv_spill_status["reason"] == G.REASON_MOE and m.kv_spill_status["on"] is False


# --- unload (R23) ---------------------------------------------------------------

def test_teardown_closes_the_spill_io():
    from vaayu.server.app import _teardown, create_app

    from .test_server_app import FakeEngine

    class Rec:
        closed = False

        def close(self):
            Rec.closed = True
    app = create_app(engine=FakeEngine())
    app.state.engine.model._kv_spill_io = Rec()
    _teardown(app)
    assert Rec.closed


def test_teardown_survives_a_failing_spill_io_close(capsys):
    from vaayu.server.app import _teardown, create_app

    from .test_server_app import FakeEngine

    class Bad:
        def close(self):
            raise OSError("gone")
    app = create_app(engine=FakeEngine())
    app.state.engine.model._kv_spill_io = Bad()
    _teardown(app)
    assert "KV spill I/O close failed: OSError: gone" in capsys.readouterr().out
    assert app.state.engine is None


# --- SpillKVCache validates its layer sets (carried from Task 5) -----------------

@pytest.fixture
def spill_io(tmp_path):
    from vaayu.kv_spill.io import SpillIO
    io = SpillIO(device="cpu", plan=_plan("llama-1b", max_seq_len=1024),
                 directory=str(tmp_path), disk_budget_bytes=1 << 30)
    yield io
    io.close()


@pytest.mark.parametrize("pinned,order,why", [
    (range(4), tuple(range(4, 16)), "strictly descending"),
    (range(4), (15, 14, 14) + tuple(range(13, 3, -1)), "strictly descending"),
    (range(4), tuple(range(15, 4, -1)), "every KV layer"),
    (range(5), tuple(range(15, 3, -1)), "names pinned layers"),
    (range(4), tuple(range(16, 3, -1)), "every KV layer"),
])
def test_spill_cache_refuses_a_bad_layer_split(spill_io, pinned, order, why):
    from vaayu.kv_spill.cache import SpillKVCache
    with pytest.raises(ValueError, match=why):
        SpillKVCache(io=spill_io, pinned_layers=pinned, spill_order=order,
                     kv_vram_cap_bytes=1 << 30, grow_step=CHUNK, tail_keep=DRAFT + 1)


def test_spill_cache_accepts_the_split_the_loader_builds(spill_io):
    from vaayu.kv_spill.cache import SpillKVCache
    SpillKVCache(io=spill_io, pinned_layers=range(4), spill_order=tuple(range(15, 3, -1)),
                 kv_vram_cap_bytes=1 << 30, grow_step=CHUNK, tail_keep=DRAFT + 1)


# --- Task 7: the runtime wiring (_create_kv_cache, forward's begin/end) ------------

_CAP = 123_456_789          # a KV cap no planner would produce, so its source shows


def _cache_owner(geo, *, spill, **over):
    """What `_create_kv_cache` reads, on a bare stand-in. Spill ON pins the first
    half of the layers (as a derived split, not a model number)."""
    n = GEOMETRIES[geo]["num_hidden_layers"]
    m = object.__new__(VaayuBaseModel)
    m.kv_cache_mode = "auto"
    m.loader_strategy = None
    m.config = None
    m._kv_windows = {}
    m.prefill_chunk_size = CHUNK
    m.draft_tokens = DRAFT
    m._vram_plan = VramPlan(max_seq_len=4096, reserve_bytes=4 * _GIB, pinning_budget=_GIB,
                            s_max=60000, reason="t7")
    m._kv_spill_plan = None
    if spill:
        plan = _plan(geo, max_seq_len=4096)
        m._kv_spill_plan = plan
        m._kv_spill_io = SimpleNamespace(plan=plan)     # SpillKVCache reads io.plan only
        m._kv_spill_pinned = frozenset(range(n // 2))
        m._kv_spill_order = tuple(range(n - 1, n // 2 - 1, -1))
        m._kv_spill_tail_keep = DRAFT + 1
        m._vram_shape = SimpleNamespace(kv_vram_cap_bytes=_CAP)
    for k, v in over.items():
        setattr(m, k, v)
    return m


@pytest.mark.parametrize("geo", GEOS)
def test_create_kv_cache_builds_the_spill_cache_from_the_load(geo):
    from vaayu.kv_spill.cache import SpillKVCache
    from vaayu.vaayu_base import planned_cap_ceiling
    m = _cache_owner(geo, spill=True)
    cache = VaayuBaseModel._create_kv_cache(m)
    assert type(cache) is SpillKVCache
    assert cache._io is m._kv_spill_io
    assert cache._pinned == m._kv_spill_pinned
    assert cache._spill_order == m._kv_spill_order
    assert cache._cap == _CAP
    assert cache._grow_step == m.prefill_chunk_size
    assert cache._tail_keep == DRAFT + 1
    assert cache._force == frozenset() and not cache._pending
    assert cache._cap_ceiling == planned_cap_ceiling(m) == 4096 + DRAFT + 1
    assert cache.quantize is False


@pytest.mark.parametrize("geo", GEOS)
def test_create_kv_cache_hands_the_test_only_force_to_the_cache(geo):
    m = _cache_owner(geo, spill=True)
    m._kv_spill_force = [m._kv_spill_order[0], m._kv_spill_order[-1]]
    cache = VaayuBaseModel._create_kv_cache(m)
    want = frozenset((m._kv_spill_order[0], m._kv_spill_order[-1]))
    assert cache._force == want and cache._pending == set(want)


@pytest.mark.parametrize("geo", GEOS)
def test_create_kv_cache_without_a_spill_plan_is_the_plain_ring(geo):
    # A stray force with no plan changes nothing: the load's own probes (prefix
    # cache, spill gate) run before the plan is set and must get exactly this.
    m = _cache_owner(geo, spill=False, _kv_spill_force=(1,))
    cache = VaayuBaseModel._create_kv_cache(m)
    assert type(cache) is FP8DynamicCache and cache.quantize is False
    assert cache._cap_ceiling == 4096 + DRAFT + 1


def test_init_has_no_force_parameter():
    # Test-only: an __init__ parameter would be a knob the server reachability
    # audit (tests/test_engine_param_reachability.py) must account for.
    assert "kv_spill_force" not in inspect.signature(VaayuBaseModel.__init__).parameters


def _spill_spy_cls():
    from vaayu.kv_spill.cache import SpillKVCache

    class _SpillSpy(SpillKVCache):
        """A SpillKVCache in type only: records forward's hooks into `events`."""

        def __init__(self, events, length):          # never the real one: no SpillIO
            self.events, self.length = events, length

        def get_seq_length(self, layer_idx=0):
            return self.length

        def begin_forward(self, n_new):
            self.events.append(("spill.begin", n_new))

        def end_forward(self):
            self.events.append(("spill.end",))
    return _SpillSpy


class _GraphsSpy:
    """A decode-graph runner that records its hooks beside the spill cache's."""

    def __init__(self, events):
        self.events = events

    def begin_forward(self, **kw):
        self.events.append(("dg.begin",))
        return True

    def run(self, name, layer, seq, kwargs):
        return layer(seq, **kwargs)

    def end_forward(self):
        self.events.append(("dg.end",))


def _recording_model(events, n_dec=3, fail_at=None):
    from tests.test_s33_host_edits import make

    def dec(i):
        def layer(seq, **kw):
            events.append(("layer", i))
            if i == fail_at:
                raise RuntimeError(f"layer {i} died")
            return (seq + 1.0,)
        return layer
    m = make(n_dec=n_dec, graphs=_GraphsSpy(events))
    for i in range(n_dec):
        m.layers[1 + i] = dec(i)              # layers = [embed, dec0.., norm, lm_head]
    return m


@pytest.mark.parametrize("new", [1, 7], ids=["decode token", "prefill"])
def test_forward_begins_and_ends_the_spill_forward_once(new):
    import vaayu.vaayu_base as vb
    events = []
    m = _recording_model(events)
    spy = _spill_spy_cls()(events, length=5)
    vb.VaayuBaseModel.forward(m, input_ids=torch.zeros(1, new, dtype=torch.long),
                              past_key_values=spy, use_cache=True)
    assert events == [("spill.begin", new), ("dg.begin",),
                      ("layer", 0), ("layer", 1), ("layer", 2),
                      ("dg.end",), ("spill.end",)]


def test_forward_ends_the_spill_forward_when_a_layer_raises():
    import vaayu.vaayu_base as vb
    events = []
    m = _recording_model(events, fail_at=1)
    spy = _spill_spy_cls()(events, length=5)
    with pytest.raises(RuntimeError, match="layer 1 died"):
        vb.VaayuBaseModel.forward(m, input_ids=torch.zeros(1, 1, dtype=torch.long),
                                  past_key_values=spy, use_cache=True)
    assert events == [("spill.begin", 1), ("dg.begin",), ("layer", 0), ("layer", 1),
                      ("dg.end",), ("spill.end",)]


def test_a_chunked_prefill_begins_once_per_chunk_with_its_own_length():
    import vaayu.vaayu_base as vb
    events = []
    m = _recording_model(events, n_dec=2)
    m.prefill_chunk_size = 4
    spy = _spill_spy_cls()(events, length=0)
    vb.VaayuBaseModel.forward(m, input_ids=torch.zeros(1, 7, dtype=torch.long),
                              past_key_values=spy, use_cache=True)
    spill = [e for e in events if e[0].startswith("spill")]
    assert spill == [("spill.begin", 4), ("spill.end",), ("spill.begin", 3), ("spill.end",)]


def test_forward_on_the_plain_ring_calls_no_spill_hook():
    import vaayu.vaayu_base as vb
    events = []
    m = _recording_model(events)
    vb.VaayuBaseModel.forward(m, input_ids=torch.zeros(1, 1, dtype=torch.long),
                              past_key_values=FP8DynamicCache(quantize=False), use_cache=True)
    assert not [e for e in events if e[0].startswith("spill")]


class _RaisingGraphs(_GraphsSpy):
    def begin_forward(self, **kw):
        self.events.append(("dg.begin",))
        raise RuntimeError("graph begin died")


def test_forward_ends_the_spill_forward_when_the_graph_begin_raises():
    """m3: the spill reads have started when the decode-graph begin runs; a raise
    there must still end them (both begins sit inside forward's try)."""
    import vaayu.vaayu_base as vb
    events = []
    m = _recording_model(events)
    m._decode_graphs = _RaisingGraphs(events)
    spy = _spill_spy_cls()(events, length=5)
    with pytest.raises(RuntimeError, match="graph begin died"):
        vb.VaayuBaseModel.forward(m, input_ids=torch.zeros(1, 1, dtype=torch.long),
                                  past_key_values=spy, use_cache=True)
    assert events == [("spill.begin", 1), ("dg.begin",), ("dg.end",), ("spill.end",)]


def test_forward_ends_the_spill_forward_when_its_own_begin_raises():
    """end_forward tolerates a forward that never began; it runs once anyway."""
    import vaayu.vaayu_base as vb
    events = []
    m = _recording_model(events)
    cls = _spill_spy_cls()

    class _BeginDies(cls):
        def begin_forward(self, n_new):
            self.events.append(("spill.begin", n_new))
            raise OSError("spill write failed")
    spy = _BeginDies(events, length=5)
    with pytest.raises(OSError, match="spill write failed"):
        vb.VaayuBaseModel.forward(m, input_ids=torch.zeros(1, 1, dtype=torch.long),
                                  past_key_values=spy, use_cache=True)
    assert events == [("spill.begin", 1), ("dg.end",), ("spill.end",)]


@pytest.mark.parametrize("geo", GEOS)
def test_the_kv_cache_log_line_says_when_it_is_the_spill_cache(geo, capsys):
    """m8: logs/run-*/ is what users mail in, so the per-request cache line must
    name the spill cache, its non-pinned layer count and the cap."""
    m = _cache_owner(geo, spill=True)
    VaayuBaseModel._create_kv_cache(m)
    out = capsys.readouterr().out
    n = GEOMETRIES[geo]["num_hidden_layers"]
    line = next(x for x in out.splitlines() if x.startswith("[Vaayu] KV Cache:"))
    assert "KV spill ON" in line, line
    assert f"{len(m._kv_spill_order)}/{n} layers" in line, line
    assert f"{_CAP / _GIB:.2f} GiB" in line, line
    VaayuBaseModel._create_kv_cache(_cache_owner(geo, spill=False))
    plain = capsys.readouterr().out
    assert "[Vaayu] KV Cache: bf16 ring buffer" in plain and "spill" not in plain
