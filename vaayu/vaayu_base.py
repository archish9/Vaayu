import atexit
import contextlib
import gc
import itertools
import json
import os
import re
import struct
import subprocess
from typing import List, Optional, Tuple, Union
from tqdm import tqdm
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, AutoModel, GenerationMixin, LlamaForCausalLM, GenerationConfig
from transformers.modeling_outputs import CausalLMOutputWithPast
from accelerate import init_empty_weights

from accelerate.utils.modeling import set_module_tensor_to_device
from transformers.quantizers import AutoHfQuantizer, HfQuantizer
from transformers.quantizers.quantizer_finegrained_fp8 import FineGrainedFP8HfQuantizer

from .profiler import LayeredProfiler
from .persist.loader_strategy import build_loader_strategy, LoaderStrategy
from .telemetry import VaayuTelemetry, LayerTiming
from .persist.safetensor_model_persister import get_and_clear_pinned_timings as _get_layer_disk_timings
from .persist.safetensor_model_persister import get_expert_pool_size
from .prefix_cache import PrefixCacheStore, _release_payload
from .cgroup_limits import cgroup_cap_bytes, effective_available_bytes
from .keepawake import KeepAwake
from . import turboquant

# BetterTransformer is deprecated in newer optimum versions
try:
    from optimum.bettertransformer import BetterTransformer
    better_transformer_available = True
except (ImportError, ModuleNotFoundError):
    better_transformer_available = False
    print('>>>> BetterTransformer not available, will use sdpa attention implementation')

from .utils import clean_memory, load_layer, \
    find_or_create_local_splitted_path

try:
    import bitsandbytes as bnb

    bitsandbytes_installed = True
    print('>>>> bitsandbytes installed')
except ImportError:
    bitsandbytes_installed = False



try:
    from transformers.cache_utils import Cache, DynamicCache

    cache_utils_installed = True
    print('>>>> cache_utils installed')
except ImportError:
    cache_utils_installed = False


# Routed-expert tensors inside a MoE shard: the layer loop filters them out of
# inject_to_gpu (sparse_forward loads experts itself).
_EXPERT_TENSOR_RE = re.compile(r'\.experts\.')


def next_unpinned_table(layer_names, pinned) -> list:
    """table[i] is the smallest k >= i whose layer is NOT in `pinned`, or None.

    One entry more than there are layers, so `table[i + 1]` ("the next layer
    to prefetch after layer i") is always in range. Built once per forward:
    the layer loop used to rescan `layer_names[i + 1:]` at every layer, which
    on a fully pinned model walks the whole remaining list every time.
    """
    table = [None] * (len(layer_names) + 1)
    for k in range(len(layer_names) - 1, -1, -1):
        table[k] = k if layer_names[k] not in pinned else table[k + 1]
    return table


def _disk_timings_for_layer(file_path: str, cache_hit: bool,
                            wall_io_wait_us: int) -> dict:
    """The four disk-timing fields of one LayerTiming.

    A cache hit read nothing from NVMe, so it has no header-parse, submit or
    reconstruct time; its only real cost is the wall-clock wait on the prefetch
    future. It must not take the persister's per-file record either: that record
    is written by whichever read last touched the file and is cleared only when
    consumed, and _prepopulate_ram_cache reads every cacheable layer at LOAD
    time with nothing to consume it -- so the first token to hit the RAM cache
    billed itself that load-time read (measured on Llama-3.3-70B: 30 of 33 hit
    layers on token 0, ~115 ms each, 3.50 s of phantom io_wait; tokens 1-3 were
    clean because token 0 had already popped them). The stale entry is popped
    and discarded here so it cannot be attributed to a later read either.
    """
    disk = _get_layer_disk_timings(file_path)
    if cache_hit:
        return {"header_parse_us": 0, "io_submit_us": 0,
                "io_wait_us": wall_io_wait_us, "tensor_reconstruct_us": 0}
    return {"header_parse_us": disk.get("header_parse_us", 0),
            "io_submit_us": disk.get("io_submit_us", 0),
            "io_wait_us": disk.get("io_wait_us", wall_io_wait_us),
            "tensor_reconstruct_us": disk.get("tensor_reconstruct_us", 0)}


def _auto_session_id(token_ids: list) -> str:
    """Stable key for a session the caller didn't name — hash of the first
    tokens. Lets auto-prefix-match sequences be stored and re-found."""
    import hashlib
    head = bytes(str(token_ids[:64]), "utf-8")
    return "auto:" + hashlib.sha1(head).hexdigest()[:16]


DEFAULT_DECODE_TOP_K_BUDGET = 0.035


def check_decode_top_k_value(requested) -> None:
    """DECODE_TOP_K must be None, an int, or "auto" -- on EVERY checkpoint, dense
    included, so a bad value fails the same way whatever the architecture."""
    if requested is None or requested == "auto":
        return
    if not isinstance(requested, int) or isinstance(requested, bool):
        raise ValueError(f'DECODE_TOP_K must be None, an int, or "auto"; got {requested!r}')


def validate_decode_top_k_budget(budget) -> float:
    """DECODE_TOP_K_BUDGET: the perplexity cost DECODE_TOP_K="auto" may spend."""
    budget = float(budget)
    if not 0.0 < budget < 1.0:
        raise ValueError(f"DECODE_TOP_K_BUDGET must be between 0 and 1 (a fraction: "
                         f"0.035 = 3.5 % perplexity); got {budget}")
    return budget


def resolve_decode_top_k(config_top_k: int, requested) -> int:
    """Effective DECODE-time top_k at load (row 33 / T2).

    `None` is the feature off and `"auto"` defers the choice to
    `decode_top_k_auto.resolve()` at the end of load -- both return the
    checkpoint's own value here. A request is never honoured ABOVE it: the
    router only ever selected `config_top_k` experts. Clamping is a real limit,
    so it WARNS rather than degrading silently (CLAUDE.md §5)."""
    check_decode_top_k_value(requested)
    if requested is None or requested == "auto":
        return config_top_k
    if requested > config_top_k:
        print(f"[Vaayu-MoE] WARNING: DECODE_TOP_K={requested} exceeds the "
              f"checkpoint's num_experts_per_tok={config_top_k}; using "
              f"{config_top_k}")
        return config_top_k
    requested = max(1, requested)
    if requested < config_top_k:
        # The ONLY knob in vaayu/server/config.py whose wrong value fails
        # silently -- no error, just quietly worse output. Say so once, at
        # load. The measured cost differs 4x between the two MoE models tested
        # (row 33), so nobody can know THIS checkpoint's cost without measuring
        # it on THIS checkpoint.
        print(f"[Vaayu-MoE] WARNING: DECODE_TOP_K={requested} routes fewer "
              f"experts than the checkpoint's {config_top_k}. Output is "
              f"DEGRADED by design (greedy ids will differ). The cost on this "
              f"checkpoint is unknown unless you measured it -- "
              f"scripts/decode_top_k_ppl.py")
    return requested


def compute_moe_geometry(expert_offset_index, num_layers, moe_top_k, moe_num_experts):
    """Model-agnostic MoE geometry, derived — never hardcoded (REPORT §1.5).

    Returns dict: expert_bytes, num_moe_layers, top_k, num_experts,
    working_set_bytes (= top_k * num_moe_layers * expert_bytes, one decode step).
    """
    # Sample one full layer's experts to derive expert_bytes. Uniform for
    # trellis-quant checkpoints (constant size); if a future MoE has
    # non-uniform experts, take the MAX (conservative — never underestimates
    # the working set) and WARN (CLAUDE.md §5: don't silently degrade).
    sizes = []
    for layer_tensors in expert_offset_index.index.values():
        for expert_tensors in layer_tensors.values():
            sizes.append(sum(t.byte_length for t in expert_tensors.values()))
        if sizes:
            break  # one layer's experts are a sufficient uniformity sample
    expert_bytes = max(sizes) if sizes else 0
    if sizes and min(sizes) != max(sizes):
        print(f"[Vaayu-MoE] WARNING: non-uniform expert sizes "
              f"(min={min(sizes)} max={max(sizes)}); using max for cache sizing")
    num_moe_layers = len(expert_offset_index.index) or max(1, num_layers - 3)
    working_set_bytes = moe_top_k * num_moe_layers * expert_bytes
    return {
        "expert_bytes": expert_bytes,
        "num_moe_layers": num_moe_layers,
        "top_k": moe_top_k,
        "num_experts": moe_num_experts,
        "working_set_bytes": working_set_bytes,
    }


def largest_injection_group_bytes(expert_offset_index) -> int:
    """Bytes ONE `build_exl3_qmatrix` call moves H2D for the largest single
    expert submodule: the max, over every layer, expert and submodule path, of
    the summed `byte_length` of that submodule's tensors.

    Grouped exactly as `moe_patch._inject_expert_weights` does it: the index
    stores FULL checkpoint keys (`...experts.<n>.w1.trellis`), so the expert
    prefix is stripped with `_EXPERT_PREFIX_RE` and the rest is split at its
    last dot (`w1` is the group, `trellis` the tensor).

    The max, never a sample: this is a ceiling a VRAM margin is sized on, and
    one outsized expert in any layer would OOM an underestimate. Unlike
    `compute_moe_geometry` it therefore scans EVERY layer.

    Returns 0 for None, an empty index, or one whose keys carry no
    `.experts.<n>.` prefix (the fused-3D whole-layer forward keys differently);
    a load must not die because an index is shaped unexpectedly.
    """
    from .moe_patch import _EXPERT_PREFIX_RE

    layers = getattr(expert_offset_index, "index", None)
    if not layers:
        return 0
    largest = 0
    for layer_tensors in layers.values():
        for expert_tensors in layer_tensors.values():
            groups: dict[str, int] = {}
            for param_key, tensor in expert_tensors.items():
                m = _EXPERT_PREFIX_RE.match(param_key)
                if m is None:
                    continue
                submod_path = param_key[m.end():].rpartition(".")[0]
                groups[submod_path] = groups.get(submod_path, 0) + tensor.byte_length
            if groups:
                largest = max(largest, max(groups.values()))
    return largest


def compute_spec_working_set(geometry: dict, verify_positions: int) -> int:
    """Expert working set of ONE speculative verify pass, in bytes (Fix #9).

    A verify pass routes `verify_positions` tokens through every MoE layer in a
    single forward; per layer the unique-expert union is bounded by
    min(num_experts, verify_positions * top_k). Conservative upper bound — cache
    sizing must not underestimate thrash (REPORT §2.4). verify_positions=1
    reduces to the single-token working set.
    """
    per_layer = min(
        geometry["num_experts"],
        max(1, verify_positions) * geometry["top_k"],
    )
    return per_layer * geometry["num_moe_layers"] * geometry["expert_bytes"]


def spec_decode_fits(geometry: dict, draft_tokens: int, budget_bytes: int) -> bool:
    """True if a speculative verify pass's expert working set fits the expert
    cache budget (Fix #9). draft_tokens drafts + 1 correction = verify positions."""
    return compute_spec_working_set(geometry, draft_tokens + 1) <= budget_bytes


def spec_budget_upper_bound(available_bytes: int, geometry: dict) -> int:
    """The largest expert RAM cache budget the sizing code below could produce.

    S1a: the Fix #9 gate needs `_expert_cache.budget_bytes`, which only exists
    after the drafter is resident -- the gate's input depends on the thing the
    gate may reject. This breaks that circle by asking the REAL sizing helpers
    what they would return under the most generous assumptions available before
    the load, rather than re-deriving their arithmetic here (which would drift
    the moment either changes):

    * `derive_expert_ceiling` with no prefix reservation at all -- the real call
      subtracts room for `prefix_sessions` full-length sessions, so the real
      ceiling is never larger than this one;
    * `compute_expert_budget` against RAM measured BEFORE the drafter is
      loaded, which is never less than what is free after;
    * the slab arena's trim, which only ever lowers the budget further.

    Upper bound on purpose: over-stating the budget can only make the pre-load
    gate more permissive, so it can never refuse a configuration the post-load
    gate would accept. Under-stating it would silently turn off speculation
    that works, which is the failure this must not have.
    """
    ceiling = derive_expert_ceiling(
        available_bytes=int(available_bytes), prefix_sessions=0,
        kv_bytes_per_token=0, max_seq_len=0, prefix_enabled=False)
    budget, _ne, _per_layer = compute_expert_budget(
        available_bytes=int(available_bytes),
        working_set_bytes=geometry["working_set_bytes"],
        num_moe_layers=geometry["num_moe_layers"],
        expert_bytes=geometry["expert_bytes"],
        moe_top_k=geometry["top_k"],
        moe_num_experts=geometry["num_experts"],
        ceiling_bytes=ceiling,
    )
    return budget


def max_draft_tokens_that_fit(geometry: dict, budget_bytes: int) -> int:
    """Largest `draft_tokens` whose verify pass fits `budget_bytes`. 0 = none.

    The working set is non-decreasing in verify positions and saturates at
    `num_experts` per layer, so the search space is bounded by the geometry
    itself -- no literal anywhere (CLAUDE.md 5). Exists so the refusal can say
    whether ANY value would work instead of telling a user to lower a number
    that on both on-device targets cannot be lowered far enough.
    """
    top_k = max(1, geometry["top_k"])
    # Past this, another position cannot add an expert on any layer.
    ceiling_positions = max(1, -(-geometry["num_experts"] // top_k))
    best = 0
    for draft_tokens in range(1, ceiling_positions + 1):
        if not spec_decode_fits(geometry, draft_tokens, budget_bytes):
            break
        best = draft_tokens
    return best


def spec_no_geometry_refusal(is_moe: bool, geometry: dict | None,
                             device: str) -> str | None:
    """Why speculation cannot be CHECKED on this model, or None if it can (C1).

    Every gate that governs MoE speculation reads `_moe_geometry`, and on a MoE
    checkpoint whose compute device is not CUDA that attribute is None -- the
    expert offset index it is derived from is built under a CUDA guard, as is
    the expert cache the post-load gate prices against and the forward patching
    that writes `_expert_history`. So the S1a bound, the Fix #9 bound and the
    S1d runtime gate all skip themselves, and the generation loop reads a
    missing gate as "no restriction": the one configuration nothing can check
    is also the only one that runs unchecked.

    Refusing CONSTRUCTION is the fix rather than building the runtime gate on
    that path, because it calibrates from routing snapshots that are never
    written there: it would latch `off_no_routing` every time, which is a
    refusal disguised as a measurement.

    Dense is unaffected on every device (it never has an expert geometry and
    never needed one), and so is CUDA MoE (the geometry exists there, so the
    real gates decide). `VAAYU_SPEC_FORCE=1` still overrides at the call site,
    which is how a CPU-compute MoE workload can be measured if one appears.
    """
    if not is_moe or geometry is not None:
        return None
    return (f"this MoE model has no expert geometry on device={device!r} "
            f"(the expert offset index, the expert cache and the routing "
            f"history are all built only for CUDA compute), so NOTHING can "
            f"size or measure speculation on it -- the pre-load bound, the "
            f"post-load bound and the runtime gate all skip themselves and it "
            f"would run unchecked for the life of the process. Load this model "
            f"with a CUDA device to speculate on it, or set VAAYU_SPEC_FORCE=1 "
            f"to run it unchecked deliberately")


def spec_preload_refusal(geometry: dict, draft_tokens: int,
                         available_bytes: int) -> str | None:
    """Why speculation cannot fit on this MoE model, or None if it can.

    Decided against `spec_budget_upper_bound`, so it is answerable before the
    drafter is loaded -- which is the whole point (S1a/D1). A None here is not
    an acceptance: the post-load gate still runs against the REAL budget and
    may refuse. This one only avoids paying for a load whose result is already
    known.
    """
    bound = spec_budget_upper_bound(available_bytes, geometry)
    if spec_decode_fits(geometry, draft_tokens, bound):
        return None
    sws = compute_spec_working_set(geometry, draft_tokens + 1)
    viable = max_draft_tokens_that_fit(geometry, bound)
    if viable:
        # Deliberately "could", not "will": this is decided against an UPPER
        # BOUND of the budget, so a value that fits the bound may still be
        # refused by the post-load gate against the real one (measured on
        # Qwen3-235B: bound 20.6 GB names draft_tokens=1, real budget 15.8 GB
        # refuses it). Naming a value as a fix the user can rely on would send
        # them to restart into the same refusal.
        remedy = (f"the largest draft_tokens that could fit is {viable}, "
                  f"decided against an upper bound of the cache budget — the "
                  f"post-load check re-tests it against the real one")
    else:
        # The case on both on-device MoE targets: even ONE drafted token
        # doubles the per-layer expert union, so there is no value to fall
        # back to and saying "reduce draft_tokens" sends the user round a
        # loop. Name the lever that does apply to this workload instead.
        remedy = ("no draft_tokens value fits, including 1 — speculation "
                  "cannot pay on this model on this hardware. Drop the drafter "
                  "here (keep it for a dense target, where it is worth several "
                  "times decode) and use batched decode for aggregate "
                  "throughput instead")
    return (f"speculative verify working set {sws / 1e9:.1f} GB "
            f"((draft_tokens={draft_tokens}+1) positions × top-{geometry['top_k']}) "
            f"exceeds the largest expert cache budget this box could give it, "
            f"{bound / 1e9:.1f} GB: {remedy}")


# Hardware constant for THIS 32 GB box: max safe expert-cache size before OOM.
# Model-independent. Raised from the old 7 GB only after shrinking other RAM
# consumers (below). Do NOT exceed 9 GB — 10 GB caused a confirmed OOM-kill.
# HARDWARE CONSTANT, and now a FLOOR rather than a cap. Set 2026-07-10, when the
# pinned host allocator charged the next power of two for every request -- a
# 9.13 GB arena cost 16 GiB resident. The chunked-arena fix (2026-08-07) made
# chunks charge exactly, and this figure was never revisited. Measured
# 2026-08-16 on Qwen3-235B (2 sessions x 3 rounds, real context, MemoryMax=27G):
#
#   ceiling  8.5 GiB -> expert  9.12 GB, prefix 11.73 GB, warm wall 36.6 s
#   ceiling 13   GiB -> expert 13.95 GB, prefix  7.45 GB, warm wall 32.0 s
#   ceiling 18   GiB -> expert 19.33 GB, prefix  2.00 GB, warm wall 27.3 s
#
# -25 % end to end, with prefix reuse unchanged at 83 % in every arm. It is kept
# as the floor because it is the figure known to run on the smallest box this
# repo targets; derive_expert_ceiling raises it from available RAM.
_EXPERT_CACHE_OOM_CEILING = int(8.5 * 1024 ** 3)

# HARDWARE CONSTANT: RAM left for the OS, the CUDA host context and post-sizing
# host allocations when deriving the expert ceiling. Property of the 32 GB box.
_EXPERT_CEILING_RESERVE = int(3.5 * 1024 ** 3)


def derive_expert_ceiling(available_bytes: int, prefix_sessions: int,
                          kv_bytes_per_token: int, max_seq_len: int,
                          prefix_enabled: bool = True) -> int:
    """Ceiling for the expert RAM cache, derived rather than asserted.

    The expert arena is pinned BEFORE the prefix pool is sized
    (compute_prefix_cache_budget runs later and measures what is left), so an
    expert cache that takes everything silently starves cross-turn reuse. Reuse
    does not degrade gracefully: one session past capacity it collapses to ZERO,
    because each recomputed session's re-store cascade-evicts the ones before it
    (Plan I). So room for `prefix_sessions` full-length sessions is subtracted
    FIRST, and the expert cache gets what remains.

    Every term is derived from geometry (CLAUDE.md §5) -- `kv_bytes_per_token`
    and `max_seq_len` come from the model, `prefix_sessions` is a policy choice.
    Only the reserve and the floor are hardware literals.
    """
    reserve = _EXPERT_CEILING_RESERVE
    if prefix_enabled and prefix_sessions > 0:
        reserve += int(prefix_sessions) * int(max_seq_len) * int(kv_bytes_per_token)
    derived = int(available_bytes) - reserve
    # Floor, not cap: 8.5 GiB is the figure known to run everywhere.
    return max(_EXPERT_CACHE_OOM_CEILING, min(derived, int(available_bytes)))


def compute_expert_budget(
    available_bytes: int,
    working_set_bytes: int,
    num_moe_layers: int,
    expert_bytes: int,
    moe_top_k: int,
    moe_num_experts: int,
    ceiling_bytes: int | None = None,
):
    """Size the expert RAM cache to exceed the DERIVED decode working set, up to
    the hardware OOM ceiling. Model-agnostic (Fix #1, REPORT §1.5).

    working_set_bytes comes from compute_moe_geometry — never hardcoded. When RAM
    allows, budget > working_set → no thrash (Qwen: raises to ~8.5 GB; M2.5: its
    5.5 GB working set already fits). When the model's working set exceeds the
    achievable budget, the caller warns and proceeds (real hardware limit).

    Returns (expert_budget_bytes, ne_budget_bytes, max_per_layer).
    """
    GB = 1024 ** 3
    MB = 1024 ** 2
    # Non-expert cache shrunk 2GB -> 0.5GB: all layers are non-expert-pinned, so
    # this LRU is idle during decode (measured cache=0hit/0miss).
    ne_budget = min(512 * MB, int(available_bytes / 8))
    overhead = (
        int(1.5 * GB)        # OS + CUDA context margin (was 2 GB)
        + ne_budget          # non-expert tensor cache
        + 512 * MB           # io_uring expert buffer pool
    )
    # ceiling_bytes: None keeps the historical literal, so every existing caller
    # and test is unchanged; vaayu_base passes a figure from
    # derive_expert_ceiling, which reserves for the prefix pool first.
    _ceiling = _EXPERT_CACHE_OOM_CEILING if ceiling_bytes is None else int(ceiling_bytes)
    expert_budget = min(
        _ceiling,
        max(1 * GB, available_bytes - overhead),
    )
    # max_per_layer derived from expert_bytes (any quant/model). Clamped so the
    # collective per-layer capacity never exceeds the global budget (Fix #4).
    per_layer_bytes = expert_budget // max(1, num_moe_layers)
    max_per_layer = max(
        moe_top_k,
        min(moe_num_experts, int(per_layer_bytes // max(1, expert_bytes))),
    )
    return expert_budget, ne_budget, max_per_layer


def decode_stats_reset(*, is_moe: bool, has_expert_cache: bool,
                       is_prefill_pass: bool,
                       already_reset: bool) -> tuple[bool, bool]:
    """Should this forward pass reset the expert-cache counters, and what does
    the latch become? Returns (reset_now, latched).

    Decode hit-rate telemetry has to exclude prefill, which routes ~every expert
    once and so misses ~100% by construction. The reset therefore fires on the
    FIRST DECODE PASS of a turn -- and the latch that stops it firing again must
    drop when the next prefill runs, or it only ever fires once per process
    (F13). Turn 2's prefill pollutes the counters exactly as turn 1's did.

    Pure so the state machine is testable without a model load, per todo.md's
    METHOD NOTES.
    """
    if is_prefill_pass:
        return False, False          # the polluter itself: never reset, re-arm
    if is_moe and has_expert_cache and not already_reset:
        return True, True
    return False, already_reset


def unclamped_slab_count(budget_bytes: int, slab_bytes: int, pool_size: int) -> int:
    """Slabs the expert cache budget asks for, before allocator-round-up clamping:
    the cache's own slabs plus `pool_size` extra so in-flight loader threads never
    starve while the cache is full."""
    return max(1, int(budget_bytes) // int(slab_bytes)) + int(pool_size)


def cap_slabs_at_indexed_experts(n_slabs: int, n_indexed_experts: int,
                                 withheld: int) -> int:
    """Row 40 (fixed in S8): never ask for more slabs than the model has experts.

    The arena is sized from the RAM budget, which knows nothing about the model's
    own expert bytes. A model whose experts total less than that budget -- the first
    one on this box is gpt-oss-20b, whose experts (10.17 GB) sit under a 12.81 GB
    budget once S8 gives it the arena -- would pin RAM no expert can ever fill. The
    cap is every indexed expert plus the `withheld` in-flight/staging slabs, which
    are never cache capacity. Derived from the offset index, never a model number
    (CLAUDE.md §5); a model larger than its budget is returned unchanged.
    """
    return min(int(n_slabs), int(n_indexed_experts) + int(withheld))


def count_indexed_experts(offset_index) -> int:
    """Experts the offset index can deliver, summed over every MoE layer."""
    return sum(len(experts) for experts in offset_index.index.values())


# Pinned RAM this box will spend on prefill staging slabs (S1-L1). A HARDWARE
# allowance, not a model number: 128 MiB of 32 GB, spent so prefill's expert
# uploads leave page-locked memory instead of pageable clones (67-89 us of host
# stall per expert load, 6.6-8.8 % of a prefill). The slab COUNT it buys is
# derived from the model's own slab size.
_PREFILL_STAGING_RAM_BYTES = 128 * 1024 * 1024


def prefill_staging_slabs(pool_size: int, slab_bytes: int,
                          max_bytes: int = _PREFILL_STAGING_RAM_BYTES) -> int:
    """Slabs to reserve for transient prefill expert staging.

    Twice the loader width, so a full set of worker threads can be reading while a
    full set of completed loads waits for the compute loop to consume them — a
    depth of exactly `pool_size` would idle the drive every time the consumer fell
    behind. Capped by the pinned-RAM allowance above, which is what binds on a
    large-expert model (MiniMax's ~8.4 MiB experts get 15 slabs, Qwen3-Next's
    1.69 MiB ones get the full 16).

    The depth is a read-ahead bound, never a capacity requirement: one slab still
    serves a whole layer, just serialised.
    """
    slab_bytes = int(slab_bytes)
    if slab_bytes <= 0:
        return 0
    return max(1, min(2 * int(pool_size), int(max_bytes) // slab_bytes))


def clamp_slab_count(budget_bytes: int, slab_bytes: int, pool_size: int,
                      working_set_bytes: int = 0) -> int:
    """Slab count whose pinned backing store is a power of two.

    The backing store is ONE pinned allocation, and the caching host allocator
    charges the next power of two >= its size — so a backing store a hair over a
    power of two costs nearly double, and the surplus is never addressable. Clamp
    the whole backing store (cache slabs AND the in-flight staging addend, which
    must stay INSIDE the clamped total or it pushes the size back over the
    boundary) down to the power of two already being paid for.

    No longer on the arena's construction path as of Plan L (chunked backing is
    charged exactly per chunk, so there is nothing to clamp) — retained because it
    still describes real allocator behaviour for any future single pinned allocation.

    No-op when the unclamped backing size is already an exact power of two — which
    is exactly the case where the allocator was not over-charging. Never returns
    fewer than `pool_size` slabs: the loader's landing zone survives any clamp.

    `working_set_bytes` (default 0, a true no-op) floors the clamp at the model's
    working set: measured on-device, the clamp cut Qwen3-235B's cache budget from
    9.13 GB to 8.49 GB and crossed its 8.90 GB working-set boundary, costing 48% of
    decode throughput (MiniMax's 4.40 GB working set was nowhere near either
    boundary, so it clamped for free). Clamp only when the clamped cache still
    covers the working set; when the clamped cache would NOT cover it but the
    unclamped one does, skip the clamp — a fitting model must not be made to
    thrash. When the working set fits neither way it thrashes regardless, so take
    the RAM and clamp anyway.
    """
    from .persist.safetensor_model_persister import largest_pow2_at_most
    slab_bytes = int(slab_bytes)
    pool_size = int(pool_size)
    working_set_bytes = int(working_set_bytes)
    n = unclamped_slab_count(budget_bytes, slab_bytes, pool_size)
    max_backing = largest_pow2_at_most(n * slab_bytes)
    n_clamped = max(pool_size, max_backing // slab_bytes)
    # Compare CACHE bytes only (exclude the pool_size staging addend), matching
    # what the cache actually gets (Task 1 Step 7).
    unclamped_cache_bytes = max(0, n - pool_size) * slab_bytes
    clamped_cache_bytes = max(0, n_clamped - pool_size) * slab_bytes
    if clamped_cache_bytes < working_set_bytes <= unclamped_cache_bytes:
        return n
    return n_clamped


def arena_slab_count(budget_bytes: int, slab_bytes: int, pool_size: int,
                     working_set_bytes: int = 0, *, pin: bool) -> int:
    """Slab count for a single-pinned-allocation arena, clamped if pinning.

    No longer called from the arena's construction path as of Plan L (chunked
    backing is charged exactly per chunk, so there is nothing to clamp) —
    retained because it still describes real allocator behaviour for any future
    single pinned allocation. Do not wire this back into the loader.

    Power-of-two charging is a property of the caching HOST allocator, i.e.
    pinned memory only: a pageable arena pays no round-up, so clamping it would
    cost cache for zero RAM freed. Clamp only when we are actually about to pin;
    `working_set_bytes` is inert on the pageable path for the same reason (it
    exists solely to floor the clamp).
    """
    if not pin:
        return unclamped_slab_count(budget_bytes, slab_bytes, pool_size)
    return clamp_slab_count(budget_bytes, slab_bytes, pool_size, working_set_bytes)


def cache_budget_for_arena(n_slabs: int, slab_bytes: int, pool_size: int) -> int:
    """Bytes the expert RAM cache may charge against an arena of `n_slabs`.

    Excludes the `pool_size` in-flight staging addend: those slabs are the
    loader's landing zone and must stay permanently free, not be handed to the
    cache as usable budget (see `unclamped_slab_count`). Returns 0 for an arena
    with nothing beyond that reserve — the caller must WARN there rather than
    disable the cache silently (CLAUDE.md §5).
    """
    return max(0, int(n_slabs) - int(pool_size)) * int(slab_bytes)


def arena_backing_is_sufficient(n_slabs: int, requested_n_slabs: int,
                                slab_bytes: int, pool_size: int,
                                working_set_bytes: int) -> bool:
    """Whether a possibly-degraded chunked arena is worth keeping.

    A chunked arena keeps whatever chunks it secured when a later one fails to
    allocate (Plan L / E5): those chunks are still PINNED, and falling back to a
    pageable arena costs 19.8 -> ~7.1 GB/s across the whole expert path, far more
    than a slightly smaller cache. But a cache below the model's working set
    thrashes — measured on Qwen3-235B, 0.85 -> 0.43 tok/s with the expert RAM
    cache falling 47% -> 0% hit — so a shortfall that crosses that boundary is
    not worth keeping and the caller should fall back instead.

    Compares the CACHE share (excluding the staging reserve), matching
    clamp_slab_count. `working_set_bytes=0` is a true no-op.
    """
    if n_slabs >= requested_n_slabs:
        return True
    return cache_budget_for_arena(n_slabs, slab_bytes, pool_size) >= int(working_set_bytes)


def degraded_arena_decision(n_slabs: int, requested_n_slabs: int, slab_bytes: int,
                            pool_size: int, working_set_bytes: int,
                            pinned: bool) -> tuple:
    """Whether to keep a partially-allocated arena, and the operator-facing reason.

    Returns (keep, why). Split out from the loader so the branch selection and its
    message are testable without a model load -- the two defects this replaced
    (a hardcoded "(pinned)" on a pageable arena, and a pageable->pageable retry
    that could only lose slabs) were both invisible to the suite.

    A pageable arena has nothing to trade: a pageable retry would use the same
    slab count and the same pin=False, so it can only do as well or worse. Keep
    it unconditionally -- the working-set-exceeds-cache-budget WARNING further
    down the loader already reports a shortfall, if there is one. Only a PINNED
    degraded arena has a real trade to weigh (this arena's slightly smaller
    pinned cache vs. a pageable arena's full-but-slower one), so only that case
    calls arena_backing_is_sufficient.
    """
    _pin_word = "pinned" if pinned else "pageable"
    if not pinned:
        return True, (f"keeping it ({_pin_word}) — already pageable, so a "
                       f"pageable retry could not do better")
    _ws_gb = working_set_bytes / 1e9
    if arena_backing_is_sufficient(n_slabs, requested_n_slabs, slab_bytes,
                                    pool_size, working_set_bytes):
        return True, (f"keeping it ({_pin_word}) since its cache share still "
                       f"covers the {_ws_gb:.2f}GB working set")
    return False, (f"below the {_ws_gb:.2f}GB working set, falling back "
                    f"to a pageable arena")


def slab_arena_exhausted_warning(err: Exception) -> str:
    """Operator-facing message for when the pageable retry after a rejected
    degraded arena ALSO fails to allocate: there is no slab arena at all, not
    just a smaller one.

    Split into its own function (rather than an inline print, CLAUDE.md §5)
    so this exact path -- the arena falling through to `None` with nothing
    printed -- is covered by a test that does not need a model load, and a
    future edit that drops the print cannot do so without also breaking that
    assertion. This is the third silent-degradation defect on this branch.
    """
    return (f"[Vaayu-MoE] WARNING: pageable fallback also failed ({err}) — "
            f"there is NO slab arena at all. Every expert streams from disk "
            f"via the clone path; expect very slow decode (a real hardware "
            f"limit on this box, not a bug).")


# Hardware constant: VRAM headroom to leave UNused by the resident expert cache.
# Property of the 16 GB box, NOT the model (§5). Sizes the cache = free_vram - this.
#
# Raised 2 GB -> 3.5 GB after the 2026-07-23 prefill-OOM diagnostic
# (docs/superpowers/plans/2026-07-23-vram-prefill-diagnostic-RESULTS.md). The 2 GB
# value covered PREFILL (proven: prefill held 2.01 GB free across all 62 layers and
# never OOMed) but NOT DECODE: at the prefill->decode boundary the cache re-warms
# toward its full budget while weights (~3.5 GB) + KV (~1.1 GB) are resident, leaving
# no room for the first decode step's logits/sampling transient (dies in
# TopKLogitsWarper) plus allocator fragmentation — OOM at 13.73 GB alloc / 17 MB free
# on the 3rd generation. 3.5 GB shrinks the cache by ~1.5 GB so decode peak drops
# clear of the 15.47 GB usable ceiling. The on-device gate
# (docs/superpowers/plans/2026-07-24-vram-decode-headroom-fix-RESULTS.md) attributed the
# fix to the reserve bump ALONE (4/4, zero OOM with no expandable_segments set);
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True is optional fragmentation insurance
# on top, not required for correctness.
#
# RETIRED as a sizing constant 2026-08-09 -- superseded by
# vaayu.vram_plan.VramPlan.reserve_bytes, which is context-aware. The 3.5 GB
# figure documented its own ceiling ("this reserve is context-length-insensitive
# -- the ~1.1 GB KV figure above was measured at MAX_LENGTH=2048"), and bug F4
# was the other half of the same defect.
#
# Kept ONLY as the floor below which no derived reserve may fall: it is the
# measured decode-boundary requirement at short context (2026-07-24 RESULTS,
# 4/4 with no expandable_segments), so a reserve smaller than this is known bad
# regardless of how short the context is.
_VRAM_RESERVE_FLOOR_BYTES = int(3.5 * 1024 ** 3)

# S42 (residency-first pinning): VRAM kept free above the reserve when the
# pin phase extends PAST pinning_budget to resident the last streamed
# non-expert layers. A hardware safety margin against the expert-cache-creation
# and first-prefill transients that allocate just after pinning. 0.20 GiB is the
# margin S40's oracle used, which ran bit-identical with no OOM on DeepSeek-V4.
_RESIDENCY_FIRST_PIN_MARGIN_BYTES = int(0.20 * 1024 ** 3)


# S50 stage 3: a windowed load whose context is left to derive larger (parity
# dropped, no static-tier protection) is derived against the reserve floor MINUS
# this margin. plan_vram maximizes the context until its predicted peak equals the
# reserve, which leaves nothing at admission: free-with-the-tier-emptied sits below
# the load-time reserve by the allocator's reserved-but-noncontiguous slack and by
# any permanent foreign GPU process (this box carries ~0.14 GiB), so the raw-derived
# max_seq_len is advertised but REFUSED at its own full window (S50 limit run
# 2026-10-13: predicted peak 11.09 GiB vs 11.05 GiB free with the tier emptied, a
# 0.04 GiB shortfall on top of the 0.14 GiB foreign tax). Backing the derivation off
# by this margin keeps the full-window request admissible. Hardware headroom, not a
# model number (CLAUDE.md §5): 0.30 GiB covers the observed gap plus the foreign tax
# with ~0.20 GiB to spare. Only the DERIVED context uses it; a user-set MAX_SEQ_LEN
# is validated against s_max as before.
_STAGE3_ADMISSION_MARGIN_BYTES = int(0.30 * 1024 ** 3)

# D2: the CUDA caching allocator expands a segment by a whole contiguous unit, so
# a per-expert H2D allocation can fail with MORE free than it asked for. Measured:
# 20.00 MiB requested against 21.75 MiB free, five times
# (logs/run-2026-11-25T11-50-18Z). An allocator/hardware property, not a model
# number (CLAUDE.md §5); `tier_margin_bytes` adds one such unit to the margin.
_CUDA_ALLOCATOR_EXPANSION_BYTES = int(20 * 1024 ** 2)


def stage3_derive_floor(*, reserve_floor: int, base_floor: int, raised: bool,
                        requested_max_seq_len: int | None, margin: int) -> int:
    """The reserve floor plan_vram should DERIVE the stage-3 context against.

    On an elastic load whose context was raised (`raised`) and is being derived
    (`requested_max_seq_len is None`), subtract `margin` so the full-window request
    stays admissible once the elastic tier is emptied (see _STAGE3_ADMISSION_MARGIN_BYTES).
    Never below `base_floor`, which is itself measured. Every other case -- a
    user-requested length, or a non-raised load -- returns the floor unchanged."""
    if raised and requested_max_seq_len is None:
        return max(int(base_floor), int(reserve_floor) - int(margin))
    return int(reserve_floor)


# Hardware constant: RAM to leave for the OS + io_uring pools + post-sizing
# host allocations when sizing the prefix-cache pool. Property of the 32 GB
# box, NOT the model. Prefix caching borrows only what's comfortably free.
#
# This used to also reserve for "the expert RAM cache", double-counting it:
# by the time compute_prefix_cache_budget runs, the expert RAM cache AND its
# mirroring pinned slab arena are already allocated (see
# `test_the_two_budgets_leave_room_for_the_prefix_cache`), so they are already
# subtracted out of the `available`/free-RAM figure passed in here. Reserving
# for them again left the prefix cache at 0 on this box (RAM-accounting
# diagnostic RESULTS Q5). What legitimately remains, all allocated AFTER the
# prefix cache measures:
#   ~1.5 GB  OS working set / CUDA context margin (same figure
#            compute_expert_budget uses for its own overhead)
#   ~0.5 GB  io_uring expert buffer pool(s) (get_expert_pool_size() returns
#            1-2 buffers, each ~expert_bytes)
#   ~1.5 GB  safety margin for post-prefix-cache host allocations, notably
#            KV-cache growth and PyTorch host staging during generation
#
# NOTE: the "already allocated" premise holds for the EXL3/arena path (the
# on-device targets), where the slab arena is pinned up-front before this
# runs. On non-EXL3 clone-path layouts the expert cache fills lazily during
# decode, so at sizing time it is NOT yet in `available` and this reserve is
# not headroom-validated for that path — safe today because prefix caching
# defaults OFF and clone paths are gated-in-but-untuned (CLAUDE.md).
_PREFIX_CACHE_RAM_RESERVE = int(3.5 * 1024 ** 3)


def ram_snapshot() -> dict:
    """Categorized process RAM accounting, for the memory-arbitration ledger.

    Reads /proc/self/smaps_rollup — the kernel's pre-aggregated rollup, one small
    file, far cheaper than parsing per-mapping /proc/self/smaps. Fields:
      rss            resident set size
      pss            proportional set size (shared pages divided by sharer count)
      shared_clean   file-backed pages shared and unmodified (e.g. mmapped weights)
      shared_dirty   shared and modified
      private_clean  private and unmodified
      private_dirty  private and modified — anonymous allocations live here, which
                     is where a pinned arena and PyTorch host buffers show up
      swap           pages pushed to swap (pinned memory can never appear here)
    plus `available`/`total` from psutil for the system view.

    Degrades to zeros for smaps-derived fields on a kernel without smaps_rollup;
    never raises, because this is diagnostics and must not break a load.
    """
    import psutil as _ps
    _FIELDS = {
        "Rss": "rss", "Pss": "pss",
        "Shared_Clean": "shared_clean", "Shared_Dirty": "shared_dirty",
        "Private_Clean": "private_clean", "Private_Dirty": "private_dirty",
        "Swap": "swap",
    }
    out = {v: 0 for v in _FIELDS.values()}
    out["available"] = 0
    out["total"] = 0
    try:
        with open("/proc/self/smaps_rollup") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                if key in _FIELDS:
                    out[_FIELDS[key]] = int(rest.strip().split()[0]) * 1024
    except Exception:
        pass   # diagnostics only — a missing/!readable smaps_rollup must not break load
    try:
        _vm = _ps.virtual_memory()
        out["available"] = int(_vm.available)
        out["total"] = int(_vm.total)
    except Exception:
        pass   # diagnostics only — psutil must never break a load either
    return out


def compute_prefix_cache_budget(free_ram_bytes: int) -> int:
    """RAM bytes the cross-turn prefix-cache pool may hold (A1). Derived from
    free system memory minus a hardware headroom reserve. Model-agnostic."""
    return max(0, int(free_ram_bytes) - _PREFIX_CACHE_RAM_RESERVE)


def prefix_floor_warning(budget_bytes: int, entry_bytes: int, compressed: bool):
    """Load-time WARNING text when the prefix budget cannot hold ONE full-length
    pooled entry, else None. The pool keeps one entry whatever the budget, so it
    then lives at its floor and swaps (D1). Budget 0 is left to the existing
    budget-0 warning so the two never both fire; entry_bytes <= 0 is "unknown"."""
    if budget_bytes <= 0 or entry_bytes <= 0 or budget_bytes >= entry_bytes:
        return None
    return (f"[Vaayu] WARNING: prefix cache budget {budget_bytes / 1e9:.2f} GB is below "
            f"ONE full-length entry ({entry_bytes / 1e9:.2f} GB"
            f"{', uncompressed -- an upper bound with prefix_compress' if compressed else ''}). "
            f"The pool keeps one entry regardless, so a second long session evicts the "
            f"first and the process may swap. Lower max_seq_len or free RAM.")


def stage3_parity_kv(*, kv_constant_bytes: int, score_elem_bytes: float,
                     pooled_kv_per_token: int) -> int | None:
    """The per-token KV cost at which the reserve floor prices flash-attention
    parity, or None to search parity at the shape's own (cheaper, windowed) cost.

    S35 held a windowed-cache load's parity at the full-length (pooled) KV cost so
    the context stayed at its flash-derived operating point and the saving went to
    a large static expert VRAM tier -- a choice made before an elastic tier existed.

    S50 stage 3: a windowed load under a score-materializing kernel (eager/sdpa,
    `score_elem_bytes > 0`) is ELASTIC. Windowed layers make decode graphs refuse
    for the whole process (`decode_graphs.py`), so `build_elastic_tier`
    (`elastic_tier.py`) builds a tier that lends the reserve up for shorter
    requests. So the context is left to DERIVE larger (~40,442, +22 % on gpt-oss)
    by returning None, instead of being held to protect a static tier.

    Model-agnostic -- every input is derived (CLAUDE.md §5). A non-windowed load
    (`kv_constant_bytes <= 0`) has no ring to price and returns None, as before.
    A windowed load under flash (`score_elem_bytes <= 0`) keeps the pooled value;
    `reserve_floor_bytes` ignores parity under flash, so this is the pre-S50 value
    unchanged. The one theoretical elastic-INELIGIBLE windowed load -- a speculator
    or a KV cache preallocated at max_seq_len, neither known at plan time and
    neither present today -- is flagged loudly by the post-load WARN after
    `_build_elastic_tier`, not handled here."""
    if int(kv_constant_bytes) <= 0:
        return None
    if float(score_elem_bytes) > 0:
        return None
    return int(pooled_kv_per_token)


def batch_union_per_layer(geometry: dict, n_streams: int) -> int:
    """Unique experts ONE MoE layer inserts per decode step at batch width
    `n_streams` — the zero-overlap upper bound, `min(num_experts, N * top_k)`.

    The N streams of a batch share ONE forward per layer, so what the VRAM LRU
    must hold for an entry to survive to the next step is the routing UNION
    across the batch, not one stream's top_k. Same bound `compute_spec_working_set`
    applies to a verify pass's positions, and pessimistic in the same way:
    measured 14.38/visit on Qwen at N=3 (1.80 x top_k) against this bound's 24,
    16.51 on MiniMax (2.06 x) — see docs/2026-09-06-P1-...-RESULTS.md §4.
    Over-stating the load can only shorten the prefix, which is the safe
    direction (a too-long prefix is the failure being fixed).

    Every term is derived (CLAUDE.md §5). N < 1 floors at 1 so a degenerate
    caller gets today's single-stream sizing rather than a zero divisor.
    """
    return min(int(geometry["num_experts"]),
               max(1, int(n_streams)) * int(geometry["top_k"]))


def compute_vram_layer_range(vram_budget_bytes: int, geometry: dict,
                             moe_layer_ids: list,
                             experts_per_layer: "int | None" = None) -> "set | None":
    """Fix #7 sizing gap: a single VRAM LRU walked in layer order self-evicts
    and hits 0% whenever budget < one token's working set (see
    2026-07-10-fix7-vram-cache-zero-hit-report.md §4). Restrict caching to the
    FIRST N MoE layers whose per-token insert load (top_k experts each) fits
    the budget — those entries then survive across tokens and hit at the
    cross-token routing-overlap rate. Returns None when the whole working set
    fits (no restriction needed — e.g. MiniMax-M2.5), else the cacheable set.
    Model-agnostic: all inputs derived from _moe_geometry / detected blocks.

    `experts_per_layer` is that per-layer insert load, and defaults to
    `geometry["top_k"]` — ONE stream, which is all the load-time caller knows.
    `batched_generate` passes the batch's routing union instead (P6): at N=3 the
    N=1 sizing left Qwen claiming 7.31 GB of a 4.09 GB budget and left MiniMax
    unrestricted entirely, measured at 0.1% and 2.4% hit rates against 44.0% and
    29.0% at N=1. The working-set test scales with it too, since a batch working
    set that does not fit is exactly the case `None` must stop returning.
    """
    per_layer = (geometry["top_k"] if experts_per_layer is None
                 else max(1, int(experts_per_layer)))
    working_set = per_layer * geometry["num_moe_layers"] * geometry["expert_bytes"]
    if vram_budget_bytes >= working_set:
        return None
    per_layer_bytes = per_layer * geometry["expert_bytes"]
    n_fit = int(vram_budget_bytes // max(1, per_layer_bytes))
    return set(sorted(moe_layer_ids)[:n_fit])


def set_tier_layer_range(model, budget: int) -> None:
    """Re-derive which MoE layers the VRAM expert tier may hold from `budget`,
    exactly as the load derives it. Shared by the admission cap below and the elastic
    tier (S35-E). (batched_generate and the decode graphs move the budget too, and
    keep their own handling of the range.)

    A tier under one token's working set self-evicts to 0 % hits while every miss
    still pays for its entry, and a budget of zero must switch that off
    (compute_vram_layer_range returns an empty set, which _vram_tier_visit reads as
    "no tier for any layer").
    """
    geometry = getattr(model, "_moe_geometry", None)
    blocks = getattr(model, "_moe_blocks", None)
    if geometry and blocks:
        layers = compute_vram_layer_range(budget, geometry, [b.layer_idx for b in blocks])
        if layers is not None and layers != getattr(model, "_vram_cacheable_layers", None):
            print(f"[Vaayu-MoE] WARNING: VRAM cache budget {budget / 1e9:.2f}GB is now under "
                  f"the per-token working set {geometry['working_set_bytes'] / 1e9:.2f}GB -- "
                  f"restricting the VRAM cache to the first {len(layers)}/{len(blocks)} MoE "
                  f"layers (partial caching).")
        model._vram_cacheable_layers = layers


def cap_tier_after_admission_eviction(model, tier) -> "tuple[int, int]":
    """Keep the promise an admission eviction makes (S18); returns (budget before,
    budget after).

    Evicting to admit a request spends bytes the tier no longer owns: left at its
    old budget it refills during decode into VRAM the card does not have, which
    "moves the OOM from prefill to decode" (admission_headroom's docstring). So the
    tier keeps what it holds now and no more. `min(budget, usage)`, not
    `budget - evicted`: with the tier not full, only the usage left after the
    eviction satisfies budget <= free + usage - need.

    The layer range is re-derived from the new budget (set_tier_layer_range).
    Raises if the tier cannot be capped; the caller then refuses instead of
    admitting on a promise it cannot keep.
    """
    before = int(tier.budget_bytes)
    after = min(before, int(tier.current_usage))
    tier.set_budget(after)
    set_tier_layer_range(model, after)
    return before, after


def moe_supports_slab_arena(expert_styles, is_exl3: bool, cuda: bool = False) -> bool:
    """True iff this model's MoE forward reads expert weights through the
    pinned slab arena on its decode miss path.

    Both the fused-EXL3 forward and the module-list forward reach
    `acquire_slab` / `load_expert_into_slab` / `put_slab` via the shared
    `moe_patch._dispatch_expert_misses` helper, which takes that path whenever
    `expert_cache.arena is not None` (falling back to a clone + `put()` when the
    arena is exhausted). Without an arena both silently clone into PAGEABLE RAM,
    and host-to-device transfer runs at bounce-buffer speed — measured at
    ~7.1 GB/s for MiniMax-M2.7, ~35% of a decode token.

    History worth keeping: the module-list layout was excluded here until
    2026-07-22 because its forward genuinely did clone — it carried its own
    inline serial loader. The Task 4/5 extraction (commits 2f50fea, dee5cdf)
    moved it onto the shared helper and made it slab-capable; this predicate
    lagged that change, so the arena was skipped and the clone path taken.

    Model-agnostic (CLAUDE.md §5): derived from the DETECTED expert layout and
    the loader strategy, never from an architecture name. An unrecognised style
    returns False — a layout whose forward has not been checked must not be
    assumed to consume the arena, since allocating one nothing reads is exactly
    the double-spend this gate exists to prevent. Mixed layouts return False: a
    partially-usable arena is not worth the pinned, unswappable RAM.

    Row 30-P (2026-09-18): the NON-EXL3 fused forward reads the arena too -- it
    loads through `_dispatch_expert_misses` -- but only CUDA pays for it: the
    arena exists so miss uploads come from PINNED memory and run async
    (measured 157 us -> 32-40 us of host time per expert, +10.62 % decode
    tok/s on Qwen3-Next-80B int4). A CPU-compute load has no host-to-device
    copy, so pinning RAM for it would buy nothing.

    S5-M (2026-09-26): the non-EXL3 MODULE-LIST forward reads it too, on the
    same CUDA terms. Excluded until then as "never measured", which sent
    DeepSeek-V4-Flash down the clone path: every miss cloned twice, and glibc
    malloc kept the evicted clones' pages (free space 2.52 -> 5.51 GB). RSS grew
    ~0.19 GB/token past a flat expert cache (live tensors flat; malloc_trim(0)
    handed back 5.5 GB) and the server was OOM-killed on its 2nd request. On the
    arena: RSS flat over 128 decode tokens, greedy ids identical over 48.
    """
    styles = list(expert_styles)
    if not styles or len(set(styles)) != 1:
        return False
    if is_exl3:
        return styles[0] in ("fused", "module_list")
    return bool(cuda) and styles[0] in ("fused", "module_list")


def moe_supports_prefill_stager(expert_styles, is_exl3: bool) -> bool:
    """True iff this model's MoE forward CONSUMES the prefill stager's staged
    layers (`vaayu_ref._prefill_staged`).

    Only `moe_patch._make_fused_sparse_forward_exl3` does: it alone peeks/pops
    `_prefill_staged`, tracks `_staged_consume_count`, and releases
    `_prefill_stage_sem`. The module-list forward passes `staged_layer=None` to
    `_dispatch_expert_misses` and never reads the staged dict, so starting the
    stager for it would read every expert of every layer into memory no consumer
    ever touches — pure wasted I/O and RAM, and it would hold stage slots against
    the TTFT this path just improved.

    Deliberately narrower than `moe_supports_slab_arena`: arena capability and
    staged-layer consumption are independent, and conflating them is what caused
    the module-list arena to be skipped after that layout became slab-capable.
    """
    styles = list(expert_styles)
    return bool(is_exl3) and bool(styles) and all(s == "fused" for s in styles)


def should_use_tied_lm_head(layer_name, lm_head_name, state_dict, load_failed: bool) -> bool:
    """True iff `layer_name`'s weights must come from the embedding instead.

    A checkpoint with `tie_word_embeddings` stores no `lm_head` tensor. Two
    shapes of that reach the loader:

    - the shard is ABSENT      -> `load_layer` raises      -> `load_failed=True`
    - the shard is EMPTY       -> `load_layer` SUCCEEDS with `{}` (bug D1)

    Splits written before D4 (2026-08-15) hold the second: a valid 16-byte
    `{}` safetensors file and its `.done` marker, so the load never raises and
    `lm_head` kept its meta-initialized weights -- uniform-random logits. Since
    D4's `drop_absent_lm_head` a fresh split holds the first (S10c).

    Only the head can be tied, so every other layer keeps propagating its
    error — an empty decoder layer is a real failure, not something to paper
    over with embeddings. `lm_head_name` may be None when the module tree
    exposes no nn.Linear head (see `detect_layer_names`), which is not a
    fallback case either.
    """
    if lm_head_name is None or layer_name is None:
        return False
    if layer_name.rstrip(".") != lm_head_name.rstrip("."):
        return False
    return bool(load_failed) or not state_dict


def rekey_embed_as_lm_head(state_dict, embed_name: str, lm_head_name: str) -> dict:
    """Re-key an embedding shard's tensors so they land on the tied head.

    Names come from `layer_names_dict`, never assumed to be Llama's (§5).
    Returns {} for an empty input so callers can fail honestly rather than
    inject an unweighted head.
    """
    return {k.replace(embed_name, lm_head_name): v for k, v in state_dict.items()}


def load_from_strategy_or_tied_head(loader_strategy, checkpoint_path,
                                    layer_names_dict, layer_name, log_prefix=""):
    """`loader_strategy.load_from_disk`, with the tied-head fallback.

    Covers both shapes of a tied head (see `should_use_tied_lm_head`): an
    EMPTY shard (a pre-D4 split, loads as `{}`) and an ABSENT one (a fresh
    split since D4's `drop_absent_lm_head` writes none, so the load raises
    FileNotFoundError). The pin path and the prefetch path each handled only
    the empty shape, so a fresh split of Llama-3.2-1B skipped pinning the
    head and then crashed the first forward (S10c, 2026-09-28).

    Only a MISSING file counts as absent. That is safe because the splitter
    drops the head only when the checkpoint INDEX has no head weight, and
    otherwise refuses to call the split complete without its shard. Any other
    failure on the head stays loud: falling back would silently swap an untied
    model's trained head for its embedding.
    """
    lm_head_name = layer_names_dict.get("lm_head")
    try:
        tensors = loader_strategy.load_from_disk(layer_name, checkpoint_path)
        load_failed = False
    except FileNotFoundError:
        # safetensors' `load_file` (the no-CUDA persister branch) raises
        # FileNotFoundError for ANY open failure, permission denied included,
        # so the type alone does not prove the file is missing.
        if (not should_use_tied_lm_head(layer_name, lm_head_name, None, load_failed=True)
                or (Path(checkpoint_path) / (layer_name + ".safetensors")).exists()):
            raise
        tensors, load_failed = None, True
    if should_use_tied_lm_head(layer_name, lm_head_name, tensors, load_failed):
        embed = layer_names_dict["embed"]
        print(f"{log_prefix}{layer_name} shard is absent or holds no tensors (tied "
              f"weights); loading them from {embed} instead.")
        tensors = rekey_embed_as_lm_head(
            loader_strategy.load_from_disk(embed, checkpoint_path), embed, layer_name)
    return tensors


def _non_expert_tier_hit(owner, layer_name):
    """S14 P: `owner`'s resident tier copy of `layer_name`, or None.

    A hit reads nothing from NVMe, so it is billed as a cache hit
    (LayerTiming.cache_hit) exactly like the LRU's. Module-level and getattr-
    guarded so the bare objects older tests build still reach every loader."""
    tier = getattr(owner, "_non_expert_tier", None)
    held = tier.get(layer_name) if tier is not None else None
    if held is not None:
        if getattr(owner, "_layer_from_cache", None) is None:
            owner._layer_from_cache = {}
        owner._layer_from_cache[layer_name] = True
    return held


def compute_rope_inv_freq(config, device=None) -> "torch.Tensor":
    """RoPE inverse frequencies for `config`, honouring PARTIAL rotary.

    Single source of truth for the three places Vaayu computes RoPE itself:
    the `ROPE_INIT_FUNCTIONS["default"]` shim, `_compute_full_position_embeddings`,
    and the `_init_weights` `compute_default_rope_parameters` shim. All three
    previously duplicated the same full-`head_dim` formula, so a partial-rotary
    model was corrupted identically by whichever one happened to run.

    A model may rotate only a PREFIX of each head: MiniMax-M2 sets
    `rotary_dim: 64` against `head_dim: 128` (its config derives
    `partial_rotary_factor = rotary_dim / head_dim = 0.5`). `apply_rotary_pos_emb`
    infers the rotated width from `cos.shape[-1]`, so emitting a full-width
    cos/sin makes it rotate all 128 dims — including the half meant to pass
    through untouched — at the wrong frequency spacing. Measured effect: layer-0
    attention output ~500x the known-good Qwen baseline, degenerate text, and no
    NaN to make it obvious.

    Matches the transformers convention `dim = int(head_dim * partial_rotary_factor)`.
    Models without the attribute default to 1.0 (full rotary), which is
    byte-identical to the previous behaviour — Qwen3-MoE and Mixtral included.
    """
    head_dim = getattr(config, "head_dim", None)
    if not isinstance(head_dim, int):
        head_dim = config.hidden_size // config.num_attention_heads
    partial = getattr(config, "partial_rotary_factor", 1.0) or 1.0
    dim = int(head_dim * partial)
    base = float(getattr(config, "rope_theta", 10000.0))
    return 1.0 / (base ** (
        torch.arange(0, dim, 2, dtype=torch.int64).to(
            device=device, dtype=torch.float) / dim
    ))


def compute_rope_params(config, device=None):
    """(inv_freq, attention_scaling) for `config`, honouring ROPE SCALING.

    `compute_rope_inv_freq` above implements the DEFAULT formula only. A
    checkpoint that declares `rope_scaling` was trained on different
    frequencies, and for some types on a cos/sin factor as well -- both live in
    transformers' ROPE_INIT_FUNCTIONS, which is where the model's own rotary
    module reads them from.

    Computing the default formula for a scaled model is not a small error.
    Llama-3.2-1B and Llama-3.3-70B both declare `rope_type: llama3`, which
    divides the long-wavelength inverse frequencies by `factor` (32 and 8):
    measured max relative error against the correct frequencies, 1414x on the
    1B. The models run here that declare no scaling -- Qwen3-235B
    (`rope_type: default`) and MiniMax-M2.7 (no rope params at all) -- take the
    fall-through and are byte-identical to before.

    'default' is resolved here rather than through ROPE_INIT_FUNCTIONS because
    transformers >= 5.6 removed that entry (see the shim in
    _apply_transformers_compat_patches) and
    because compute_rope_inv_freq is the partial-rotary-aware source of truth.
    """
    params = (getattr(config, "rope_parameters", None)
              or getattr(config, "rope_scaling", None) or {})
    rope_type = params.get("rope_type") or params.get("type") or "default"
    fn = None
    if rope_type != "default":
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
        fn = ROPE_INIT_FUNCTIONS.get(rope_type)
    if fn is None:
        return compute_rope_inv_freq(config, device), 1.0
    inv_freq, attention_scaling = fn(config, device=device)
    return inv_freq, float(attention_scaling)


def act_stats(t) -> str:
    """Compact activation summary for VAAYU_TRACE_ACT=1 diagnostics.

    Forces a device sync (`.item()`), so it is DIAGNOSTIC ONLY and must never be
    called on the default path — every call site is gated on the env flag being
    captured at init. Reports norm/absmax plus explicit NaN/Inf flags, because a
    collapsed (norm -> 0) and an exploded (NaN) hidden state are different bugs
    and the norm alone cannot distinguish them.

    Deliberately print-based: ptrace-based samplers (py-spy) corrupt this
    process's io_uring state — see the io_uring_cqe_overflow_bug finding — so
    env-gated prints are the established instrumentation mechanism here.
    """
    f = t.detach().float()
    return (f"norm={f.norm().item():.4e} absmax={f.abs().max().item():.4e} "
            f"nan={int(torch.isnan(f).any().item())} "
            f"inf={int(torch.isinf(f).any().item())}")


def compute_prefill_pass(seq_len: int, has_speculator: bool, draft_tokens: int) -> bool:
    """True iff a forward pass of seq_len positions is prompt prefill.

    A speculative verify pass is (draft_tokens + 1) positions wide and must be
    treated as decode (its expert loads should be cached). Model-agnostic.
    """
    verify_cap = (draft_tokens + 1) if has_speculator else 1
    return seq_len > verify_cap


def speculative_ignored_sampling(temperature, kwargs) -> list:
    """Names the sampling controls a `speculative_generate` call asked for and
    will NOT get, so the caller can be told instead of guessing from the text.

    That loop is GREEDY at every decision point -- the prefill seed, the
    drafter, and the verifier all argmax -- and it takes `temperature` only to
    swallow it unread, so temperature belongs in this list like the rest.
    `top_p`/`top_k` are named only when sampling was actually requested, since
    HF's generate() ignores them under do_sample=False too and naming them
    there would fire on every greedy request carrying the defaults along.
    `stop_strings` is dropped regardless (this hand-written loop has no such
    machinery); `stopping_criteria` IS honoured per round, so it is never named.
    """
    ignored = []
    if bool(kwargs.get("do_sample")) or (temperature or 0.0) > 0.0:
        if (temperature or 0.0) > 0.0:
            ignored.append("temperature")
        top_p = kwargs.get("top_p")
        if top_p is not None and top_p != 1.0:
            ignored.append("top_p")
        top_k = kwargs.get("top_k")
        if top_k not in (None, 0):
            ignored.append("top_k")
        if not ignored:
            ignored.append("do_sample")
    if kwargs.get("stop_strings"):
        ignored.append("stop_strings")
    return ignored


def keepawake_for(model):
    """The model's keep-awake context, or a no-op for a partial object.

    The generation loops are borrowed as unbound methods by stub engines all
    over the suite (the same reason `_build_prefix_store` reads its flags with
    getattr). A real VaayuBaseModel always has `_keepawake_ctx`; a stub that
    borrowed one loop must not be forced to grow the rest of the model.
    """
    ctx = getattr(model, "_keepawake_ctx", None)
    return ctx() if ctx is not None else contextlib.nullcontext()


@contextlib.contextmanager
def cancel_poll_installed(model, cancel_check):
    """Hold `cancel_check` on `model._cancel_check` for the block, and clear it on
    the way out -- including a raise -- so no poll leaks into a later call.

    `forward` reads it (PREFILL-CANCEL); a None poll leaves that path untouched.
    """
    model._cancel_check = cancel_check
    try:
        yield
    finally:
        model._cancel_check = None


def choose_speculative_target(model, temperature, kwargs):
    """The generate callable this ONE request should run on.

    Speculation is a per-request choice, not a per-process one: the speculative
    loop is greedy at every decision point and has no stop-string machinery, so
    a request asking for either must run on the ordinary path or silently not
    get what it asked for. Both call sites -- `stream_generate` and the server's
    non-streaming route -- ask here rather than each answering it themselves,
    which is how the non-streaming route came to never speculate at all.

    Announces the skip, once, naming what caused it, so a caller wondering why
    speculation did not engage is not left guessing. Silent when there is no
    speculator: nothing was skipped, and a line there would fire on every
    request of every ordinary load.
    """
    if getattr(model, "speculator", None) is None:
        return model.generate
    dropped = speculative_ignored_sampling(temperature, kwargs)
    if not dropped:
        return model.speculative_generate
    print(f"[Vaayu-Spec] speculation SKIPPED for this request: its loop would "
          f"drop {', '.join(dropped)}. Running the ordinary path, which "
          f"honours them.")
    return model.generate


def compute_stage_gate(seq_len: int, geometry: dict) -> bool:
    """Enable prefill expert staging only when the prompt is long enough that
    routing touches ~all experts per layer (expected coverage >= ~86% at
    seq_len * top_k == 2 * num_experts). Below that, staging every expert
    would read more than routing needs. Model-agnostic."""
    return seq_len * geometry["top_k"] >= 2 * geometry["num_experts"]


def compute_stage_depth(expert_budget_bytes: int, geometry: dict) -> int:
    """How many full layers of experts may be staged ahead during prefill.
    Bounded by the expert-cache budget and hard-capped at 2: depth beyond 2
    adds RAM risk without TTFT benefit once disk is saturated. Prefill may now
    fill the cache's free room, so the stager's slabs come from the load-time
    reserve (``stager_reserve_slabs``) and the loader pool, not from RAM that
    prefill leaves empty."""
    layer_bytes = geometry["num_experts"] * geometry["expert_bytes"]
    by_budget = int(expert_budget_bytes // max(1, layer_bytes)) - 1
    return max(1, min(2, by_budget))


def stager_reserve_slabs(*, stager_capable: bool, budget_bytes: int,
                         slab_bytes: int, geometry: dict) -> int:
    """Arena slabs withheld from the RAM expert cache's budget so the prefill
    stager keeps finding free pinned slabs (spec 6.5).

    The stager holds depth + 1 layers; each needs one slab per uncached expert,
    and a full cache spread evenly holds floor(B / N) experts per layer:
    R = (depth + 1) * max(0, E - B // N), with B = budget in slabs before the
    reserve. Clamped so the cache never drops below one decode step's routed
    working set (an LRU smaller than that hits 0%). 0 when the stager cannot
    run. Model-agnostic: everything comes from `geometry`."""
    if not stager_capable or slab_bytes <= 0:
        return 0
    b = int(budget_bytes) // int(slab_bytes)
    n = max(1, int(geometry["num_moe_layers"]))
    e = int(geometry["num_experts"])
    depth = compute_stage_depth(budget_bytes, geometry)
    r = (depth + 1) * max(0, e - b // n)
    ws_slabs = -(-int(geometry["working_set_bytes"]) // int(slab_bytes))
    return min(r, max(0, b - ws_slabs))


def compute_chunk_past_lens(chunk_lens: list, past0: int) -> list:
    """Layer-major chunked prefill: batch element j's KV-past length is the
    initial past plus the lengths of all earlier chunks (they were appended to
    the same per-layer cache before element j runs). Model-agnostic."""
    out, acc = [], int(past0)
    for L in chunk_lens:
        out.append(acc)
        acc += int(L)
    return out


def build_sdpa_causal_mask(attn_impl: str, max_q_len: int, kv_total: int,
                           device):
    """Explicit bottom-right causal mask for `sdpa`, or None when sdpa's own
    implicit mask is already correct.

    transformers' sdpa_attention_forward sets
    `is_causal = query.shape[2] > 1 and attention_mask is None`, and torch's
    `is_causal=True` is TOP-LEFT aligned -- correct only at q_len == kv_len.
    Every prefill chunk after the first carries past KV (q_len < kv_len), so
    each query attended the wrong key range and the output was garbage
    (row 17). flash_attention_2 aligns bottom-right and stays on the None
    path: it is correct there, and an explicit mask would re-introduce the
    score buffer vram_plan.SCORE_ELEM_BYTES prices at 0.0 for it.

    Returns None (keeping sdpa's GQA fast path, which needs a null mask) when
    there is nothing to fix: q_len == kv_total (chunk 0 / unchunked prefill),
    or max_q_len == 1 (decode, where is_causal is already False).

    Shape is [1, 1, max_q_len, kv_total], sized off (past + THIS call's
    tokens) -- never off max_seq_len, and only the rows
    get_attention_mask_args can slice (it reads
    `[:, :, -len_s:, -len_p-len_s:]`, so rows above the last max_q_len are
    unreachable). The full kv_total square would be the 268 MB / 12.9 GB
    transient the eager branch's comment already warns about.

    Row r of the returned mask is row (kv_total - max_q_len + r) of the
    kv_total-square causal matrix, which is what makes the bottom-right
    slice come out right for EVERY chunk-major element regardless of its own
    past length. Model-agnostic: no geometry enters."""
    if attn_impl != "sdpa" or max_q_len <= 1 or kv_total <= max_q_len:
        return None
    q_pos = torch.arange(kv_total - max_q_len, kv_total,
                         device=device)[:, None]      # [max_q_len, 1]
    k_pos = torch.arange(kv_total, device=device)[None, :]   # [1, kv_total]
    return (k_pos <= q_pos)[None, None]               # True == attend


def build_eager_causal_mask(q_len: int, kv_total: int, dtype, device):
    """Additive causal mask for EAGER attention: the [1, 1, q_len, kv_total]
    block the layers read -- never the (kv_total x kv_total) square.

    Eager adds the mask to the scores (`attn_weights + attention_mask`), so it
    is additive: `finfo(dtype).min` where a key is AFTER its query, 0.0
    elsewhere. Row r is query position `kv_total - q_len + r`, the same
    bottom-right convention as build_sdpa_causal_mask. `triu(diagonal=
    kv_total - q_len + 1)` keeps (r, c) iff c >= (kv_total - q_len + r) + 1:
    the same test the square's `triu(diagonal=1)` applied to the same row, on
    the same values -- so the logits are bit-identical (S14 3b, gpt-oss-20b,
    4 lengths, prefill-last + 11 decode steps: max|d| 0).

    Why (S14 3b, gpt-oss-20b, chunk 512, measured): the square was rebuilt
    every forward, decode included, and _windowed_mask cached a second one
    across requests. 32.5k prefill peak 12.48 GiB square vs 8.69 block; decode
    at 32k 332.9 vs 271.1 ms/token; up to 3.52 GiB still allocated between
    requests, which refused the next long request at admission.
    Model-agnostic: no geometry enters."""
    return torch.full((q_len, kv_total), torch.finfo(dtype).min, dtype=dtype,
                      device=device).triu(diagonal=kv_total - q_len + 1)[None, None]


def _safetensors_tensor_bytes(path, skip=None) -> int:
    """Total tensor bytes recorded in a safetensors file's header, or 0 when the
    file is absent (a fresh split of a tied checkpoint has no head shard, S10c).
    Reads the header only. `skip`: a compiled regex; matching keys are not
    counted."""
    try:
        with open(path, "rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    except FileNotFoundError:
        return 0
    return sum(int(v["data_offsets"][1]) - int(v["data_offsets"][0])
               for k, v in header.items()
               if k != "__metadata__" and not (skip is not None and skip.search(k)))


def compute_pos_range(max_seq_len: int, past_len: int, seq_total: int) -> int:
    """Size of the precomputed RoPE cos/sin cache: must cover every position
    that will be sliced during this forward pass (existing past + ALL new
    tokens across every chunk combined, not just max_seq_len or a single
    chunk's length). seq_total is the TOTAL token count this call will
    process -- for layer-major chunked prefill (input_ids as a list of chunk
    tensors) that's the sum of every chunk, not any one chunk's length."""
    return max(int(max_seq_len), int(past_len) + int(seq_total))


def check_batch_kv_invariant(pad_mask, q_len: int, past_key_values) -> None:
    """Raise if the batched padding mask disagrees with the cache it will be
    used against.

    build_batch_attention_mask derives its KV axis from pad_mask.shape[1]
    alone; it never inspects the cache. Attention then expands that mask to
    the real key length, so any disagreement dies deep inside a decoder layer
    as a bare torch expand error naming head counts and no cause -- the same
    diagnostic-at-the-wrong-frame shape as bug D3. One 2026-08-09 batched run
    failed exactly this way (mask 1127 wide against a 1690-long KV) and was
    never explained, because nothing recorded which side was wrong.

    Both halves matter:
      - total length: pad_mask width must equal past + this call's queries.
      - per-layer agreement: get_seq_length() reads ONE layer, so a cache
        whose layers hold different lengths satisfies every length check in
        forward() and still mismatches at whichever layer differs. Checked
        only for caches that expose the per-layer view (Vaayu's own classes);
        a plain transformers DynamicCache has none to check. Layers that hold
        no KV at all are excluded -- see kv_layer_lengths.
    """
    past = past_key_values.get_seq_length() if past_key_values is not None else 0
    # Only the layers that STORE KV can disagree. A hybrid-attention model keeps
    # a permanent 0 in `_seq_len` for every linear-attention layer, which is an
    # absence, not a mismatch -- comparing it raised on a consistent cache.
    lens = (past_key_values.kv_layer_lengths()
            if hasattr(past_key_values, "kv_layer_lengths")
            else getattr(past_key_values, "_seq_len", None))
    if lens and min(lens) != max(lens):
        raise RuntimeError(
            f"batched KV cache has per-layer lengths that disagree: "
            f"min={min(lens)} max={max(lens)} over {len(lens)} layers. The "
            f"attention mask can only be built for one length (layer 0's "
            f"{past}), so every layer that differs would mismatch inside "
            f"attention. A partially-completed forward (an exception in the "
            f"layer loop) is the way a cache reaches this state.")
    width = int(pad_mask.shape[1])
    if width != past + int(q_len):
        raise RuntimeError(
            f"batched attention mask is {width} wide but the KV it will be "
            f"used against will be {past + int(q_len)} long "
            f"(past={past} + q_len={int(q_len)}). The mask is built from the "
            f"caller's padding mask, so the caller's idea of how many cached "
            f"tokens precede this call is wrong by {past + int(q_len) - width}.")


def compute_warmup_ranges(offset_index, checkpoint_path, warm_bytes: int):
    """Byte ranges to pre-read to prime the NVMe controller's DRAM cache before
    generation (Task 7). Walks the offset index in order, emitting one
    (shard_path, file_offset, length) per expert tensor, until the accumulated
    length reaches warm_bytes. Model-agnostic: derived entirely from the index;
    warm_bytes is a hardware constant chosen by the caller."""
    ranges = []
    total = 0
    for layer_name, experts in offset_index.index.items():
        shard = f"{checkpoint_path}/{layer_name}.safetensors"
        for _eidx, metas in experts.items():
            for _key, meta in metas.items():
                ranges.append((shard, meta.file_offset, meta.byte_length))
                total += meta.byte_length
                if total >= warm_bytes:
                    return ranges
    return ranges


def check_lookahead_flag_safe() -> None:
    """Hard-block guard for VAAYU_LOOKAHEAD=1. **The reason changed on
    2026-08-30: the corruption is FIXED. The block now stands on performance.**

    History, because the previous version of this message sent readers to the
    wrong subsystem for six weeks. It claimed the cause was "worker-vs-worker
    races inside the multi-worker _stager_executor" and asked for a stager-pool
    concurrency audit. That was wrong. The bug was stager-vs-MAIN-thread, in
    ExpertRAMCache.put_slab's DECLINED-INSERT path: on a duplicate key or when
    no room could be freed, it called arena.release(slab_idx) and returned
    normally, while the caller was still holding views into that slab and about
    to DMA from them (moe_patch._load_one returns exactly those views to the
    forward). The next acquire() handed the live buffer out and io_uring
    overwrote it mid-copy -> torn expert weights -> NaN logits -> multinomial's
    "probability tensor contains inf, nan" assert. record_read()'s event guard
    could not help: the slab was freed BEFORE any read event existed. Both
    earlier fix rounds hardened the evict->reuse window; this was a different
    one, which is why neither found it. Fixed by making put_slab report
    ownership and never release a declined slab -- see put_slab() and
    ExpertRAMCache.orphan_slab() in vaayu/persist/expert_cache.py, and
    plans/2026-08-30-R2-structural-probe-RESULTS.md for the measurement trail.

    **Status 2026-08-30 (second revision, same day): the flag is now a WIN and
    this block is stale.** When the corruption was first fixed, the flag ran
    clean but read 60% more bytes and cost 15% of decode, because the stager and
    the decode miss path both read the same expert and one of the two threw its
    copy away. An in-flight load reservation (ExpertRAMCache.claim_load and
    friends) removed 6796 duplicate expert reads per 64 tokens, and the flag
    inverted from a regression to a gain:

        lookahead OFF                1.277 tok/s   (3 arms, 1.267-1.284)
        lookahead ON, no reservation 1.070 tok/s   (-15%)
        lookahead ON, reservation    1.422 tok/s   (+11.4%, 3 arms, 1.420-1.425)

    Interleaved same-box same-day arms; the two distributions do not overlap
    (worst ON beats best OFF by 10.6%). Coverage 62.6% -> 82.8%, NVMe bandwidth
    3.786 -> 5.009 GB/s, bulk bytes still +17.8% over baseline (that residual is
    attributed to eviction churn here; P4 REFUTED that attribution on 2026-09-03
    -- see below). Soaked at 1024 tokens with the stager
    at 4x width: no crashes, and greedy token ids byte-identical to a
    lookahead-off run across 256 tokens.

    **Status 2026-09-03 (P2): both coverage gaps are now CLOSED BY MEASUREMENT,
    and the flag is refuted as a default. The guard stays on a new reason.**
    The two grounds it used to stand on were "the predictor is wired ONLY into
    _make_fused_sparse_forward_exl3, so the flag is a silent no-op on the
    module-list forward (MiniMax)" and "everything is single-stream". Neither is
    true any more:

      - The module-list forward IS wired (moe_patch._lookahead_step, one
        implementation called by both forwards) and the predictor demonstrably
        fires on MiniMax: 76.6% accuracy, 13 000 prefetch inserts per 64-token
        arm, on-path misses 28 484 -> 24 098 (-15.4%), greedy ids byte-identical.
      - Fan-out was measured on both models (P1 for Qwen, P2 for MiniMax).

    **What the measurement says, same box, same hour, 64 tokens greedy,
    BALLAST_GB=25, ring pool 3 (post-P8):**

        MiniMax N=1  OFF 1.798/1.792/1.808   ON 1.804/1.815/1.809   +0.6% (OVERLAPS)
        MiniMax N=3  OFF 2.784/2.775         ON 2.639/2.607         -5.7% (no overlap)
        Qwen    N=1  OFF 1.083/1.122         ON 1.219/1.220        +10.6% (no overlap)

    MiniMax predicts worse (0.766 vs Qwen's 0.902) and wastes more of what it
    stages (28% vs 12%), so it pays +18.0% bytes/token at N=1 and +26.4% at N=3
    to remove 15% of its misses -- and the trade nets out negative under fan-out.
    Defaulting the flag ON would ship +10.6% to one actively-tested model and
    -5.7% to the other at the fan-out this engine exists for: the asymmetry
    CLAUDE.md section 5 forbids, now measured rather than assumed.

    **Status 2026-09-03 (P4): the byte residual is REDUCED and its stated cause
    was WRONG. The guard still stays -- MiniMax still loses at N=3.**
    P4 was written on the theory that the residual is eviction churn. It is not:
    a 12-slot-per-layer prefetch reservation removes 99.96% of prefetch-caused
    history evictions and makes BOTH models worse, and LRU-cold admission costs
    +22-27% reads because a prefetched entry's useful life is ONE layer-visit.
    What pays is not staging each routed row's LOWEST-WEIGHT prediction (the
    marginal misses a prefetch read removes cliffs at the last weight rank:
    Qwen 0.607 -> 0.418, MiniMax 0.654 -> 0.312). Re-measured on that code, same
    box, same hour, interleaved, ring pool 3, BALLAST_GB=25:

        MiniMax N=1  OFF 1.811   ON 1.873/1.838   +2.5% (no overlap vs OFF)
        MiniMax N=3  OFF 2.777   ON 2.672/2.677   -3.7% (was -6.1% pre-P4)
        Qwen    N=1  OFF 1.104   ON 1.229/1.238  +11.7% (was  +9.9% pre-P4)

    **To lift it:** MiniMax has to stop LOSING at N>1, and admission is no longer
    the lever -- P4 exhausted it. What is left is prediction QUALITY: MiniMax
    predicts 76.6% of its routed set against Qwen's 90.2%, so it still reads
    +30% bytes at N=3 to remove its misses. Full trail:
    plans/2026-09-03-P4-admission-RESULTS.md and
    plans/2026-09-03-P2-modulelist-lookahead-RESULTS.md.

    Called from __init__ before any MoE cache/executor/prefetch object is
    created, so a set flag fails fast at engine construction. No-op (dead code)
    when the flag is unset -- the default path is unaffected.
    """
    if os.environ.get("VAAYU_LOOKAHEAD") == "1":
        raise RuntimeError(
            "VAAYU_LOOKAHEAD=1 is disabled pending model coverage, NOT because "
            "it is unsafe or slow -- both of those were true earlier on 2026-08-30 "
            "and neither is now. The memory corruption was root-caused and fixed "
            "(ExpertRAMCache.put_slab released a declined slab the caller was "
            "still reading), and an in-flight load reservation then turned the "
            "flag's 15% regression into a measured +11.4% on Qwen3-235B (1.277 "
            "-> 1.422 tok/s, 3 interleaved arms each, non-overlapping; 1024-token "
            "soak clean, greedy ids byte-identical). It stays off because the win "
            "is Qwen's, not the flag's: the module-list forward IS wired now "
            "(P2, 2026-09-03) and after P4's admission fix the same day MiniMax "
            "measures +2.5% at N=1 but STILL -3.7% at N=3, against Qwen's +11.7% "
            "at N=1 on the same box the same hour -- it costs MiniMax +30% "
            "bytes/token at N=3 to remove its misses. P4 exhausted the admission "
            "lever (its eviction-churn premise was refuted); what is left is "
            "prediction QUALITY, 0.766 against Qwen's 0.902. See "
            "check_lookahead_flag_safe.__doc__. Unset VAAYU_LOOKAHEAD (or set it "
            "to anything other than \"1\") to proceed."
        )


def format_byte_fields(read_bytes_delta: int) -> str:
    """The token summary's `bytes=` / `gb_tok=` fields, as one substring.

    A module-level function rather than an inline f-string fragment so the
    formatting is testable without loading a model -- the summary line itself
    lives inside a forward pass and cannot be reached from a unit test.

    GB is DECIMAL, matching every other GB figure this engine prints. The two
    fields are the fix for audit item 7: `expert_disk` is a STALL, not read
    time, and GB/token appeared nowhere, so it was being reconstructed by hand
    from miss counts -- which is how ~5.5 GB/s once got promoted to a hardware
    constant (CLAUDE.md 5).
    """
    return f"  bytes={read_bytes_delta}  gb_tok={read_bytes_delta / 1e9:.2f}"


def planned_cap_ceiling(model):
    """The KV capacity ceiling the plan implies: `max_seq_len`, a POSITION count
    (per sequence, so never bytes and never scaled by batch width), or None when
    the model carries no plan (CPU loads, partial stand-ins), which keeps the
    unclamped doubling. A function, not a method: the callers include fake
    `self`s driving unbound methods. Every site that hands a request a KV cache
    must set `cache._cap_ceiling` from this."""
    msl = getattr(getattr(model, "_vram_plan", None), "max_seq_len", None)
    if msl is None:
        return None
    # speculative_generate's verify pass writes draft_tokens + 1 positions past
    # the last accepted one and trims AFTER, so a request that spends its whole
    # budget asks for max_seq_len + draft_tokens + 1. Below that the clamp would
    # disengage (needed > ceiling) and re-allocate every layer to 2x.
    draft = getattr(model, "draft_tokens", None)
    return msl if draft is None else msl + draft + 1


def spill_admission_shape(model, shape):
    """`shape` as admission must charge it on a KV-spill load: without the
    landing buffers. The capped shape's `spill_staging_bytes` holds them AND the
    spilled layers' tails, but SpillIO allocated the landing buffers once, at
    load, so driver-free VRAM already excludes them and charging them again
    refuses requests that fit. The tails stay priced: a cache allocates them
    when a layer spills. `shape` unchanged when spill is off or the shape is
    uncapped. A function, like `planned_cap_ceiling`: stand-ins call it."""
    io = getattr(model, "_kv_spill_io", None)
    if io is None or shape is None or int(getattr(shape, "kv_vram_cap_bytes", 0)) <= 0:
        return shape
    import dataclasses
    return dataclasses.replace(
        shape, spill_staging_bytes=max(0, int(shape.spill_staging_bytes)
                                       - int(io.landing_bytes)))


def assert_spill_disk_fits(model, n_tokens: int, prefix_query=None) -> None:
    """KV spill: refuse a request whose spill writes the disk budget cannot
    hold, after evicting pooled entries that hold spill files. A no-op with
    spill off. The worst case is every non-pinned layer spilled for the
    whole context: `disk_bytes_per_position(n_pinned)` bytes per position,
    up to max_seq_len positions. A function, like `planned_cap_ceiling`:
    admission stand-ins call it.

    `prefix_query` is the `(session_id, ids)` the request's prefix lookup will
    use, read only when the disk is short (`PrefixCacheStore.peek_spill_reuse`,
    a read-only peek: admission runs before the lookup). The entry it would
    serve is evicted last: a checkout's entry never (evicting it frees only
    regions the request would write into again), a borrow source only when
    nothing else frees enough. A checkout is not charged for the regions its
    file already holds. If that restore is then declined or adopts nothing,
    the request prefills onto a new file beside the entry's: an over-commit of
    at most that file, inside the load-time margin of max(10 % of the
    filesystem, one all-layer full-window cache) (`_kv_spill_start_io`)."""
    plan = getattr(model, "_kv_spill_plan", None)
    io = getattr(model, "_kv_spill_io", None)
    if plan is None or io is None:
        return
    positions = min(int(n_tokens), int(model.max_seq_len or n_tokens))
    need = int(plan.disk_bytes_per_position(len(model._kv_spill_pinned))) * positions
    free = int(io.disk_budget_bytes) - int(io.disk_used_bytes())
    if need <= free:
        return
    pc = getattr(model, "_prefix_cache", None)
    served, reused = None, 0
    if pc is not None:
        if prefix_query is not None:
            served, reused = pc.peek_spill_reuse(*prefix_query)
        need = max(0, need - int(reused))
        if need <= free:
            return
        freed = pc.release_spilled_entries(
            need, io, protect=frozenset() if served is None else frozenset({served}))
        if served is not None and not reused and (
                int(io.disk_budget_bytes) - int(io.disk_used_bytes()) < need):
            freed += pc.release_spilled_entries(need, io)    # a borrow source, last
        if freed:
            print(f"[Vaayu-Spill] spill disk budget: evicted pooled entries' spill "
                  f"files ({freed:,} bytes) to admit {int(n_tokens)} tokens")
        free = int(io.disk_budget_bytes) - int(io.disk_used_bytes())
        if need <= free:
            return
    from .vram_plan import SpillDiskBudgetError
    raise SpillDiskBudgetError(
        f"Context of {int(n_tokens)} tokens does not fit the KV_SPILL spill disk "
        f"budget: its spilled layers may write up to {need:,} bytes, and "
        f"{max(0, free):,} bytes of the {int(io.disk_budget_bytes):,}-byte budget "
        f"are free in {io.directory} (pooled entries' spill files already "
        f"evicted{', except the one this request checks out' if reused else ''}). "
        f"The budget was measured when the model loaded: free disk space "
        f"there and restart, point KV_SPILL_DIR at a larger drive, shorten the "
        f"context, or set KV_SPILL = False.")


def prefix_pool_entry_bytes(model) -> int:
    """Host RAM of ONE full-length prefix-pool entry, for the load-time pool
    floor WARNING. KV spill on: `SpillPlan.pooled_entry_bound` at max_seq_len
    (the resident rings at most the KV cap, plus the spilled layers' tails; the
    rest stays in the spill file) -- the same bound `_rebudget_prefix_pool`
    cuts by. Otherwise the pooled bytes per token over the window, as before.
    May raise; the caller treats a failure as "unknown"."""
    plan = getattr(model, "_kv_spill_plan", None)
    if plan is not None:
        return int(plan.pooled_entry_bound(len(model._kv_spill_pinned),
                                           int(model.max_seq_len or 0)))
    return int(model.pooled_kv_bytes_per_token()) * int(model.max_seq_len or 0)


def resolve_kv_cache_mode(mode: str, loader_strategy) -> str:
    """The mode `_create_kv_cache` will actually honour, given a REQUESTED one.

    `"auto"` is a request, not a KV dtype -- it resolves to bf16 on every
    loader -- and `"fp8"` silently becomes fp16 on a PyTorch build without
    float8. Both resolutions used to live only inside
    the constructor, copied a second time into `_kv_cache_is_bucketed`, so
    nothing outside could say which dtype ran: `env.json` reported `"auto"`
    verbatim, against its own premise that every field is DERIVED. This is
    the single source of truth for the answer; every reader calls it rather
    than re-deriving it (a second copy drifts, then misreports).

    An unrecognised mode is passed through unchanged -- `_create_kv_cache`
    refuses it there, with the message that names the known values.
    """
    # "auto" -> bf16 on every loader. It was fp16 off EXL3 until 2026-09-11
    # (row 3), and fp16 builds a bare transformers DynamicCache, which lacks the
    # to_cpu/to_device/resident_bytes surface PrefixCacheStore drives -- so the
    # prefix cache switched itself off at load for every non-EXL3 model. bf16
    # mode is FP8DynamicCache(quantize=False): the ring buffer holding K/V in
    # the model's own dtype, not a cast, so this changes no model's KV dtype.
    # loader_strategy stays in the signature for the readers that pass it.
    if mode == "auto":
        return "bf16"
    if mode == "fp8" and not hasattr(torch, "float8_e4m3fn"):
        return "fp16"
    return mode


def resolve_use_prompt_lookup(requested, is_moe: bool) -> bool:
    """The `use_prompt_lookup` this load will actually honour.

    `"auto"` is a REQUEST, not an answer: it means "on where it is known to pay,
    off where it is not", and that cannot be decided in a config file because
    `is_moe` is not known until the checkpoint is loaded. Same shape as
    `resolve_kv_cache_mode`, and resolved in the same place -- once, where the
    answer exists, so nothing downstream re-derives it and drifts.

    Dense -> ON. Prompt lookup is worth 1.94x on streamed dense and a round that
    finds no n-gram match drafts nothing, which is an ordinary greedy decode.

    MoE -> OFF, and this is not a performance judgement. The runtime gate's
    TRIAL phase has a fixed exploration cost that does not amortize on short
    generations (measured 0.932x on a 128-token Qwen3-235B run) and that row is
    still open; PLD on MoE is 1.285x on MiniMax-M2.7 and 0.836x on Qwen3-235B,
    the same one-model-wins asymmetry CLAUDE.md section 5 forbids defaulting into.
    Opt in per model with an explicit True, which always wins here.
    """
    if requested == "auto":
        return not is_moe
    if isinstance(requested, bool):
        return requested
    raise ValueError(
        f"use_prompt_lookup={requested!r} is not recognised; pass True, False, "
        f'or "auto" (on for dense, off for MoE).')


def resolve_use_torch_compile(requested: bool, device: str) -> bool:
    """The `use_torch_compile` this load will actually honour: False, on every device.

    On CUDA it crashes (todo.md row 48). The layer callable is compiled with
    `mode="reduce-overhead"` -- torch.compile plus inductor's cudagraph trees,
    which assume one model invocation per step -- and the forward replays that
    ONE callable once per layer with no step boundary, so a layer's output is
    overwritten by the next layer's replay before it is read. Reproduced on
    Qwen3-Next and on the dense Llama-3.2-1B, on the first generation. Without
    cudagraphs it runs, but measured 24-35 % slower on Qwen3-Next (row 36).
    Refused, not raised: the same warn-and-disable the CPU branch has always done.
    """
    if not requested:
        return False
    if not hasattr(torch, 'compile'):
        print("⚠️ torch.compile requires PyTorch 2.0+. Disabling.")
    elif not device.startswith("cuda"):
        print("⚠️ use_torch_compile is refused off CUDA, and on CUDA too (todo.md row 48). Disabling.")
    else:
        print("[Vaayu] WARNING: use_torch_compile DISABLED — its mode=\"reduce-overhead\" "
              "cudagraphs crash on the first generation (\"accessing tensor output of "
              "CUDAGraphs that has been overwritten by a subsequent run\"): the engine "
              "replays one compiled callable per layer with no step boundary (todo.md "
              "row 48). Without cudagraphs it measured 24-35 % slower on Qwen3-Next (row 36).")
    return False


# The only dtypes bitsandbytes' quantize_nf4 / quantize_blockwise accept; every
# other one raises, and compress_layer_state_dict applies them to every tensor.
_COMPRESSIBLE_DTYPES = {"F16", "BF16", "F32"}


def resolve_compression(requested, model_local_path_or_repo_id, layer_shards_saving_path=None):
    """The `compression` this load will actually honour: `requested`, or None.

    Decided from the ORIGINAL shards' safetensors headers and config.json,
    before the split, so a refused request writes nothing. Refused -- warn and
    disable, loading the checkpoint as it is -- when (todo.md S10b):
    - no original `*.safetensors` shard is on disk AND no earlier
      `splitted_model.<requested>` split (>= 1 `.done` marker) to reuse: a repo
      id (its headers are not read before download), originals deleted after an
      uncompressed split (the splitter then dies on a bare AssertionError), or a
      `.bin` checkpoint. An earlier compressed split IS reused:
      `delete_original=True` leaves exactly that behind, and a same-arguments
      reload must keep working. One marker does not prove the split complete;
      an incomplete one fails in the splitter as it did before this check;
    - any tensor is not F16/BF16/F32: bitsandbytes raises on it mid-split,
      leaving a partial split dir;
    - config.json names routed experts: the offset index streams experts as raw
      split bytes and never decompresses them.
    """
    if requested is None:
        return None
    if requested not in ("4bit", "8bit"):
        raise ValueError(f'compression={requested!r} is not recognised; pass "4bit", "8bit" or None.')
    from .persist.expert_offset_index import ExpertOffsetIndex

    path = Path(model_local_path_or_repo_id)
    shards = sorted(path.glob("*.safetensors")) if path.is_dir() else []
    reason = None
    if not shards:
        # Where split_and_save_layers would put it. At least one `.done` marker
        # rules out the empty dir a crash at the first layer leaves; completeness
        # is still the splitter's own check.
        root = Path(layer_shards_saving_path) if layer_shards_saving_path is not None else path
        if not any((root / f"splitted_model.{requested}").glob("*.done")):
            reason = (f"no original *.safetensors shard under {model_local_path_or_repo_id} to "
                      f"compress from, and no earlier {requested} split to reuse (a repo id, whose "
                      f"headers are not read before download; originals deleted after an "
                      f"uncompressed split; or a .bin checkpoint)")
    else:
        dtypes = set()
        for shard in shards:
            with open(shard, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            dtypes |= {meta["dtype"] for key, meta in header.items() if key != "__metadata__"}
        others = sorted(dtypes - _COMPRESSIBLE_DTYPES)
        if others:
            reason = (f"the checkpoint holds non-float tensors (dtypes {others}), typically an "
                      f"already-quantized one; bitsandbytes only quantizes F16/BF16/F32 and would "
                      f"crash the split part-way")
    if reason is None and ExpertOffsetIndex(str(path)).expected_expert_count() is not None:
        reason = ("config.json names routed experts, and the offset index streams experts "
                  "as raw split bytes that are never decompressed")
    if reason is None:
        return requested
    print(f"[Vaayu] WARNING: compression DISABLED — {reason}. Loading the checkpoint as it is.")
    return None


def embed_shard_shape(embed_path, embed_key):
    """The [vocab, hidden] shape of `embed_key` in the split's embedding shard, or None.

    A 4bit split stores the weight nf4-PACKED ([vocab * hidden / 2, 1]); its
    logical shape is kept in the packed quant state saved beside it. 8bit keeps
    the shape, so its header is already right.
    """
    import safetensors.torch
    with safetensors.torch.safe_open(embed_path, framework="pt", device="cpu") as f:
        if embed_key not in f.keys():
            return None
        packed_state = f"{embed_key}.4bit.quant_state.bitsandbytes__nf4"
        if packed_state in f.keys():
            from bitsandbytes.utils import unpack_tensor_to_dict
            return list(unpack_tensor_to_dict(f.get_tensor(packed_state))["shape"])
        return f.get_slice(embed_key).get_shape()


def cache_config_if_non_uniform(config):
    """The config to hand a Cache constructor, or None for uniform attention.

    transformers needs the config for ONE thing: picking a per-layer CacheLayer
    class. A hybrid model (qwen3_next: gated delta net on 3 of every 4 layers)
    must get `LinearAttentionLayer` for its conv/recurrent state or the forward
    raises `AttributeError: 'DynamicLayer' object has no attribute
    'conv_states'`. But passing it also MATERIALIZES `cache.layers` up front,
    which flips `len(cache)` from 0 to num_hidden_layers and `is_initialized`
    from False to True before a single token is stored -- an observable change
    for the uniform-attention models that work today (Qwen3-235B, MiniMax-M2.7,
    both Llamas: none declares `layer_types`, none has a sliding window).

    So: hand it over only when the layer classes actually differ.
    """
    if config is None:
        return None
    types = set(getattr(config, "layer_types", None) or ())
    window = (getattr(config, "sliding_window", None)
              or getattr(config, "attention_chunk_size", None))
    if window is not None or (types and types != {"full_attention"}):
        return config
    return None


class PrefillCancelled(BaseException):
    """A cancel was observed between two layers of a multi-position forward.

    A BaseException on purpose: it cannot be swallowed by an incidental
    `except Exception` that would let the prefill run on -- the same reason
    `asyncio.CancelledError` is one. It is not free on the scheduler path:
    `_run_serial` reports it to the job and then re-raises it (it only swallows a
    plain `Exception`), so `_dispatch_loop` also sends each member a
    `dispatch_error` plus a sentinel and logs a WARNING. Client-harmless (a job's
    contract is stop at the first sentinel) and the dispatcher keeps running.
    """


class FP8DynamicCache(DynamicCache):
    """
    DynamicCache variant that stores K/V tensors in torch.float8_e4m3fn.

    Per-head per-token scales (shape [B, H, S, 1]) are stored alongside
    the FP8 data so decode steps are O(1): only new tokens are quantized.
    Full cache is dequantized to BF16/FP16 before returning to attention.

    Note: this class manages its own key_cache / value_cache lists directly
    rather than delegating to the parent's layer-based storage, so that FP8
    tensors (and their companion scale tensors) are stored contiguously and
    can be concatenated cheaply across decode steps.

    With quantize=False the fp8 store, the scales and the dequantized mirror are
    all skipped: K/V are held directly in their source dtype (bf16/fp16) and
    update() returns slices of them. Measured 2.0 vs 3.016 bytes/element -- the
    fp8 copy buys nothing once a full-precision copy has to exist for attention
    anyway, and bf16 storage is lossless where fp8 is not. What this class
    actually provides is the ring buffer (amortized O(1) append), which is
    mode-independent.
    """

    def __init__(self, quantize: bool = True, config=None):
        # config is what tells transformers which CacheLayer each model layer
        # needs -- a hybrid model needs LinearAttentionLayer to hold its
        # conv/recurrent state. Callers pass it only for non-uniform attention
        # (see cache_config_if_non_uniform): handing it over eagerly also
        # materializes self.layers, which is observable.
        super().__init__(config=config)
        self.quantize = bool(quantize)
        # Capacity buffers (allocated lazily on first update per layer). Each holds
        # >= _seq_len[layer] valid tokens on the dim=-2 (sequence) axis; the tail is
        # unused capacity. Fix #8: replaces per-token torch.cat (O(seq^2)) with
        # in-place writes + geometric doubling (amortized O(1) append).
        self.key_cache: list = []       # fp8 K, shape [B, H, capacity, D]
        self.value_cache: list = []     # fp8 V
        # The four buffer lists below stay empty when quantize=False.
        self._key_scales: list = []     # [B, H, capacity, 1]
        self._value_scales: list = []
        self._k_out_cache: list = []    # dequantized K, [B, H, capacity, D]
        self._v_out_cache: list = []
        self._seq_len: list = []        # per-layer used length
        # Position ceiling on the DOUBLING (derived from the VRAM plan; None =
        # unclamped). A restored cache arrives compacted to exactly its used
        # length, so its first decode token finds cap == used and doubles.
        self._cap_ceiling = None

    _GROWTH = 2  # capacity doubling factor (amortized O(1) append)

    def _ensure_capacity(self, layer_idx, needed, template_kv, template_scale):
        """Grow layer_idx's buffers so capacity >= needed. Copies existing valid
        tokens once on growth. template_* provide dtype/device/leading dims."""
        # Layers do NOT necessarily update in order from 0: a hybrid-attention
        # model stores KV only on its full-attention layers (qwen3_next: 3, 7,
        # 11, ...), so these lists are addressed by layer_idx and padded with
        # zero-capacity placeholders rather than appended to positionally.
        # Placeholders keep every list indexable and every slice-based consumer
        # (crop, crop_front, copy_prefix, resident_bytes) working unchanged.
        while len(self._seq_len) <= layer_idx:
            self._seq_len.append(0)
        cap = self.key_cache[layer_idx].shape[-2] if layer_idx < len(self.key_cache) else 0
        if layer_idx < len(self.key_cache) and cap >= needed:
            return
        # Clamp the doubling to the ceiling, never the requirement. A restored
        # cache has zero slack, so position cap + 1 doubled 13,940 -> 27,880 =
        # 1.70x max_seq_len, asking 5.94 GB against a 4.16 GB KV reserve and
        # 3.442 GB free (docs/superpowers/specs/2026-11-29-kv-capacity-ceiling-
        # design.md). `needed <= ceiling` keeps growth geometric ABOVE it: else
        # each further position would grow by one and re-copy the whole buffer.
        grown = max(1, cap) * self._GROWTH
        if self._cap_ceiling and needed <= self._cap_ceiling:
            grown = min(grown, int(self._cap_ceiling))
        new_cap = max(needed, grown)
        B, H, _, D = template_kv.shape
        dev, kv_dtype = template_kv.device, template_kv.dtype
        # unquantized: template_kv IS the source K, so its dtype is the storage
        # dtype and there is no separate scale dtype.
        out_dtype = kv_dtype if template_scale is None else template_scale.dtype

        def _grow(old_list, last_dim, dtype):
            buf = torch.zeros((B, H, new_cap, last_dim), dtype=dtype, device=dev)
            while len(old_list) <= layer_idx:
                old_list.append(torch.zeros((B, H, 0, last_dim), dtype=dtype, device=dev))
            used = self._seq_len[layer_idx]
            buf[..., :used, :] = old_list[layer_idx][..., :used, :]
            old_list[layer_idx] = buf

        _grow(self.key_cache,     D, kv_dtype)
        _grow(self.value_cache,   D, kv_dtype)
        if self.quantize:
            _grow(self._key_scales,   1, template_scale.dtype)
            _grow(self._value_scales, 1, template_scale.dtype)
            _grow(self._k_out_cache,  D, out_dtype)
            _grow(self._v_out_cache,  D, out_dtype)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if not self.quantize:
            n_new = key_states.shape[-2]
            prev = self._seq_len[layer_idx] if layer_idx < len(self._seq_len) else 0
            self._ensure_capacity(layer_idx, prev + n_new, key_states, None)
            s = slice(prev, prev + n_new)
            self.key_cache[layer_idx][..., s, :] = key_states
            self.value_cache[layer_idx][..., s, :] = value_states
            self._seq_len[layer_idx] = prev + n_new
            used = self._seq_len[layer_idx]
            return (self.key_cache[layer_idx][..., :used, :],
                    self.value_cache[layer_idx][..., :used, :])

        k_scale = key_states.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 448.0
        v_scale = value_states.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 448.0
        k_fp8 = (key_states / k_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        v_fp8 = (value_states / v_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        k_new_out = k_fp8.to(key_states.dtype) * k_scale
        v_new_out = v_fp8.to(value_states.dtype) * v_scale

        n_new = key_states.shape[-2]
        prev = self._seq_len[layer_idx] if layer_idx < len(self._seq_len) else 0
        self._ensure_capacity(layer_idx, prev + n_new, k_fp8, k_scale)

        s = slice(prev, prev + n_new)
        self.key_cache[layer_idx][..., s, :] = k_fp8
        self.value_cache[layer_idx][..., s, :] = v_fp8
        self._key_scales[layer_idx][..., s, :] = k_scale
        self._value_scales[layer_idx][..., s, :] = v_scale
        self._k_out_cache[layer_idx][..., s, :] = k_new_out
        self._v_out_cache[layer_idx][..., s, :] = v_new_out
        self._seq_len[layer_idx] = prev + n_new

        used = self._seq_len[layer_idx]
        return (self._k_out_cache[layer_idx][..., :used, :],
                self._v_out_cache[layer_idx][..., :used, :])

    def _kv_layer_indices(self) -> list:
        """Layer indices that actually store KV, in order.

        `_seq_len` carries an entry per layer index and `_ensure_capacity` pads
        the gaps with zero-capacity placeholders, so a hybrid-attention model's
        linear-attention layers sit there with a permanent 0. Only a layer that
        has been through `update()` has real capacity, which is what separates
        the two -- derived from the buffers themselves, never from a config
        field or a layer-type name (CLAUDE.md §5).
        """
        return [i for i, t in enumerate(self.key_cache) if t.shape[-2] > 0]

    def kv_layer_lengths(self) -> list:
        """Used lengths of only the layers that store KV.

        For callers that compare lengths ACROSS layers: the permanent 0 on a
        linear-attention layer is not a disagreement, it is an absence.
        """
        return [self._seq_len[i] for i in self._kv_layer_indices()]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Length of layer `layer_idx`, or of the first KV-bearing layer.

        The default arg is what transformers' generation loop calls, and on a
        hybrid-attention model layer 0 is linear attention: it never calls
        `update()`, so its length is 0 for the whole run. Reporting that made
        the cache look empty after prefill, `prepare_inputs_for_generation`
        never trimmed `input_ids`, and every decode step re-ran the entire
        sequence -- measured on a 48-layer hybrid at 7.49 GB read per token
        against a 0.849 GB working set, with the RAM cache permanently empty
        because a `seq_len > 1` forward is classified as prefill.

        `Cache.get_seq_length` in transformers falls through to the first real
        attention layer for exactly this reason. This class overrides that
        method, so it has to do the same.
        """
        if layer_idx == 0:
            kv_layers = self._kv_layer_indices()
            if kv_layers:
                layer_idx = kv_layers[0]
        if layer_idx >= len(self._seq_len):
            return 0
        return self._seq_len[layer_idx]

    def crop(self, max_length: int) -> None:
        """Truncate every layer to max_length tokens (Fix #8: length-only, no copy).
        Ring buffer retains capacity; the leading [0:max_length) tokens are already
        the valid data, so trimming the tail is just shrinking the length."""
        for i in range(len(self._seq_len)):
            self._seq_len[i] = min(self._seq_len[i], max_length)

    def crop_front(self, keep_len: int) -> None:
        """Drop the oldest tokens, keeping only the newest keep_len (Fix #8:
        OOM-pressure path only, so a single copy-shift per layer is acceptable).
        Ring buffer's valid data starts at index 0, so removing the front
        requires shifting the retained [used-keep_len:used) window down to
        [0:keep_len) before shrinking the length."""
        for i in range(len(self._seq_len)):
            used = self._seq_len[i]
            if keep_len >= used:
                continue
            start = used - keep_len
            for name in self._BUFFER_LISTS:
                buf = getattr(self, name)
                buf[i][..., :keep_len, :] = buf[i][..., start:used, :].clone()
            self._seq_len[i] = keep_len

    @property
    def _BUFFER_LISTS(self):
        """Only the buffer lists this instance actually allocates: unquantized
        mode has no scales and no dequantized mirror."""
        if self.quantize:
            return ("key_cache", "value_cache", "_key_scales",
                    "_value_scales", "_k_out_cache", "_v_out_cache")
        return ("key_cache", "value_cache")

    def copy_prefix(self, length: int) -> "FP8DynamicCache":
        """An INDEPENDENT cache holding this one's first `length` tokens.

        For lending a prefix to a session that does not own this entry. A hit
        normally CHECKS THE ENTRY OUT of the prefix pool and the borrower then
        crops and writes into it -- fine when it is your own context, fatal
        across sessions: it destroyed the owner's entry to save the borrower the
        shared system prompt (measured on MiniMax-M2.7 at ~4.17k tokens: the
        session that kept its entry prefilled 59 new positions, the one that
        lost it prefilled 4172 -- TTFT 15.0 s against 190.0 s).

        Copies only `length` tokens, not the whole entry: the borrower matched
        that much and cropping is its next move anyway. Buffers come back
        contiguous and unpinned; `to_device` is what the caller does with them.
        """
        from .batch import cache_holds_recurrent_state
        if cache_holds_recurrent_state(self):
            raise RuntimeError(
                "copy_prefix cannot lend a cache that holds recurrent state. "
                "A hybrid-attention model's conv/recurrent layers keep a "
                "fixed-size summary of everything seen, not a per-token "
                "history, so there is no prefix of it to copy -- and the copy "
                "would have no linear-attention layers at all, which fails "
                "inside transformers at update_conv_state.")
        out = type(self)(quantize=self.quantize)
        for name in self._BUFFER_LISTS:
            src = getattr(self, name)
            setattr(out, name, [t[..., :min(length, self._seq_len[i]), :]
                                .contiguous().clone()
                                for i, t in enumerate(src)])
        out._seq_len = [min(length, n) for n in self._seq_len]
        # Sliced to exactly `length`: the same zero-slack shape a parked cache
        # has, so the first grow after a lend needs the same clamp.
        out._cap_ceiling = self._cap_ceiling
        return out

    def _recurrent_state_layers(self):
        """(index, layer) for every cache layer holding conv/recurrent state.

        A hybrid-attention model keeps a fixed-size summary on its
        linear-attention layers instead of a per-token KV history. Found by
        the capability the layer exposes -- never from a config field or an
        architecture name (CLAUDE.md §5). Both attributes are None until that
        layer's first forward, so a cache that has never run carries nothing.
        """
        out = []
        for i, layer in enumerate(getattr(self, "layers", None) or ()):
            conv = getattr(layer, "conv_states", None)
            rec = getattr(layer, "recurrent_states", None)
            if conv is not None and rec is not None:
                out.append((i, layer))
        return out

    def _move_recurrent_state(self, device) -> None:
        """Move conv/recurrent state to `device`, in place on the layer objects.

        The state travels with the entry rather than in a side object: the
        pool stores this cache, and a restore is `to_device` -- there is no
        separate snapshot to keep in sync. Unlike the KV buffers there is
        nothing to compact, because the state is a fixed-size summary whose
        shape does not depend on how many tokens it has seen.

        Blocking when the target is CPU: a CUDA tensor's
        `.to("cpu", non_blocking=True)` into pageable memory returns before
        any byte has arrived, so the parked state would be read half-written.
        The device direction stays async (H2D).
        """
        to_cpu = torch.device(device).type == "cpu"
        for _i, layer in self._recurrent_state_layers():
            for name in ("conv_states", "recurrent_states"):
                moved = getattr(layer, name).to(device, non_blocking=not to_cpu)
                setattr(layer, name, moved)

    # One-time latch for the fallback's WARNING below. On the CLASS, not an
    # instance: a 62-layer park must not print 62 lines, and the condition is a
    # property of the buffer layout rather than of one cache.
    _park_fallback_warned = False

    @staticmethod
    def _compact_to_cpu(src, used: int, out=None):
        """`src[..., :used, :]` in ordinary CPU memory, allocating NOTHING on
        the device.

        `[..., :used, :].contiguous().to("cpu")` -- what this replaced --
        materializes the compacted buffer ON THE DEVICE before the D2H, and
        those staging bytes are in nobody's VRAM budget: the planner hands
        every spare byte to the expert cache. Measured (D1,
        `logs/run-2026-11-25T07-45-35Z`): a 44.00 MiB park allocation raised a
        CUDA OOM against 42.12 MiB free, 130 s AFTER the prefill and AFTER the
        reply had been streamed. Same class of defect as row 12a, where the
        drafter's VRAM was in nobody's budget.

        A `[*lead, S_cap, D]` KV buffer is contiguous, so `[..., :used, :]` is a
        set of contiguous `[used, D]` prefixes -- one per leading index, strided
        apart by `S_cap * D`. Copying them block by block touches no device
        memory at all. The PCIe bytes are UNCHANGED: the old `.contiguous()`
        was a device-to-device copy, so that path too sent only `used`
        positions over the bus. What this removes is one device ALLOCATION and
        one device-side copy. Bit-identical to the old reference by
        construction: the same bytes, in the same order.

        Every copy is BLOCKING. The destination is pageable (never pinned --
        pinned pages are unreclaimable and walked the cgroup into a SIGKILL,
        `cbb1bf4`), and a `non_blocking=True` D2H into pageable memory returns
        before any byte has arrived.

        `out` lets a caller fill a slice of a larger CPU tensor (windowed_kv's
        ring tail). It is checked, not trusted: `copy_` BROADCASTS, so a
        wrong-shaped destination would silently replicate one position across
        the rest instead of failing. Every shape is read off `src`/`out` -- no
        layer, head or dim count appears here (§5).
        """
        used = int(used)
        if src.dim() < 2:
            raise ValueError(
                f"_compact_to_cpu needs a [*lead, S, D] buffer; got "
                f"{src.dim()} dim(s), shape {tuple(src.shape)}")
        if not 0 <= used <= src.shape[-2]:
            raise ValueError(
                f"used={used} is off this buffer's sequence axis "
                f"[0, {src.shape[-2]}] (shape {tuple(src.shape)})")
        want = (*src.shape[:-2], used, src.shape[-1])
        if out is None:
            out = torch.empty(want, dtype=src.dtype, device="cpu")
        elif tuple(out.shape) != want:
            raise ValueError(
                f"out has shape {tuple(out.shape)}, expected {want}")
        if not src.is_contiguous():
            # The per-block argument holds only for a contiguous source: a
            # transposed or otherwise strided buffer has no contiguous
            # [used, D] prefixes to copy. Take the old path, which DOES
            # allocate on the device, rather than copy the wrong bytes --
            # announced, because an OOM from here would otherwise be
            # indistinguishable from the pre-fix defect (§5: warn, never
            # degrade silently).
            if not FP8DynamicCache._park_fallback_warned:
                FP8DynamicCache._park_fallback_warned = True
                print(f"[Vaayu-Prefix] WARNING: parking a non-contiguous KV "
                      f"buffer (shape {tuple(src.shape)}, strides "
                      f"{tuple(src.stride())}) -- it has no contiguous "
                      f"per-position blocks to copy, so the park is staging on "
                      f"the GPU again and allocating device memory that no "
                      f"VRAM budget charges. Printed once per process. "
                      f"(a real limit, announced -- not a swallowed error)")
            out.copy_(src[..., :used, :])
        elif used == src.shape[-2]:
            # Contiguous end to end: one DMA. Still device-clean when `out` is a
            # non-contiguous view (windowed_kv's ring tail), but then copy_ has
            # to stage a CONTIGUOUS HOST temp of `out.numel()` elements -- a
            # host transient, on a branch named for the host-RAM ceiling.
            out.copy_(src)
        else:
            for idx in itertools.product(*(range(n) for n in src.shape[:-2])):
                out[idx].copy_(src[idx][:used])
        return out

    def to_cpu(self) -> None:
        """Compact each layer to its used length and move all buffers to CPU
        (ordinary reclaimable memory, NOT pinned: pinned pages are
        unreclaimable and the pool walks the cgroup into a SIGKILL), for
        RAM-resident prefix-cache storage between turns. Drops the geometric-growth capacity tail. The recurrent
        state travels with the KV."""
        for name in self._BUFFER_LISTS:
            lst = getattr(self, name)
            for i in range(len(lst)):
                lst[i] = self._compact_to_cpu(lst[i], self._seq_len[i])
        self._move_recurrent_state("cpu")

    def to_device(self, device) -> None:
        """Move all buffers to `device` (GPU) for an in-flight request. The
        recurrent state travels with the KV."""
        for name in self._BUFFER_LISTS:
            lst = getattr(self, name)
            for i in range(len(lst)):
                lst[i] = lst[i].to(device, non_blocking=True)
        self._move_recurrent_state(device)

    def resident_bytes(self) -> int:
        """Total byte footprint of all resident buffers (for budget sizing).
        Includes the recurrent state's bytes."""
        return (sum(t.nbytes for name in self._BUFFER_LISTS
                    for t in getattr(self, name))
                + sum(l.conv_states.nbytes + l.recurrent_states.nbytes
                      for _i, l in self._recurrent_state_layers()))


class TurboQuantKVCache(FP8DynamicCache):
    """KV cache storing TurboQuant codes instead of values (arXiv 2504.19874).

    Per (token, head) it holds bit-packed codebook indices, bit-packed QJL sign
    bits and two fp16 norms -- 0.531 bytes/element at bits_total=4 and
    head_dim=128, against bf16's 2.000. Reconstruction happens on READ, inside
    update(); nothing full-size is ever retained, because a persistent
    reconstructed mirror is exactly what Plan E deleted from the fp8 mode.

    key_cache / value_cache keep their names so inherited code paths work, but
    they hold INDICES, NOT VALUES. Any consumer reading them directly must
    special-case this class -- see kv_extract._extract_kv_as_bf16 and
    kv_persist.DiskWriter.enqueue_append.

    Lossy in a way bf16 is not: measured relative L2 error ~0.23 on random K/V
    at bits_total=4.
    """

    def __init__(self, bits_total: int = 4, rot_seed: int = 0x5EED,
                 qjl_seed: int = 0x9317, config=None):
        # quantize=False: there are no fp8 scales. The flag alone does NOT make
        # the persistence path safe (both of its values mis-describe this
        # layout); explicit type checks do.
        super().__init__(quantize=False, config=config)
        if bits_total < 2:
            raise ValueError(f"bits_total must be >= 2 (1 bit goes to QJL), got {bits_total}")
        self.bits_total = int(bits_total)
        self._b_mse = self.bits_total - 1
        self.rot_seed = rot_seed
        self.qjl_seed = qjl_seed
        self._k_signs: list = []    # packed QJL signs, [B, H, capacity, D/8]
        self._v_signs: list = []
        self._k_norms: list = []    # (||x||, gamma) fp16, [B, H, capacity, 2]
        self._v_norms: list = []
        self._params: dict = {}     # (dim, device) -> (rot, gauss, codebook)
        self._head_dims: dict = {}  # layer_idx -> (k head_dim, v head_dim)

    @property
    def _BUFFER_LISTS(self):
        return ("key_cache", "value_cache", "_k_signs", "_v_signs",
                "_k_norms", "_v_norms")

    def _get_params(self, dim: int, device):
        """Rotation, QJL sketch and codebook for this head_dim. Built once from
        fixed seeds (data-oblivious) and shared across every layer and head."""
        key = (dim, str(device))
        params = self._params.get(key)
        if params is None:
            params = (turboquant.make_rotation(dim, self.rot_seed, device),
                      turboquant.make_gaussian(dim, self.qjl_seed, device),
                      turboquant.make_codebook(self._b_mse, dim, device))
            self._params[key] = params
        return params

    def _quantize(self, x):
        rot, gauss, cb = self._get_params(x.shape[-1], x.device)
        return turboquant.quantize(x, rot, gauss, cb, self._b_mse)

    def _reconstruct(self, packed, signs, norms, dim, dtype):
        rot, gauss, cb = self._get_params(dim, packed.device)
        return turboquant.reconstruct(packed, signs, norms, rot, gauss, cb,
                                      self._b_mse, dim, out_dtype=dtype)

    def _ensure_capacity_packed(self, layer_idx, needed, tensors):
        """Grow layer_idx's six buffers so capacity >= needed, reusing the
        parent's geometric-doubling policy. Each list has its own last dim and
        dtype, so the templates come from the freshly packed tensors."""
        # Same layer_idx-addressed padding as the parent's _ensure_capacity: a
        # hybrid-attention model updates only some layer indices.
        while len(self._seq_len) <= layer_idx:
            self._seq_len.append(0)
        cap = self.key_cache[layer_idx].shape[-2] if layer_idx < len(self.key_cache) else 0
        if layer_idx < len(self.key_cache) and cap >= needed:
            return
        # Clamp the doubling to the ceiling, never the requirement. A restored
        # cache has zero slack, so position cap + 1 doubled 13,940 -> 27,880 =
        # 1.70x max_seq_len, asking 5.94 GB against a 4.16 GB KV reserve and
        # 3.442 GB free (docs/superpowers/specs/2026-11-29-kv-capacity-ceiling-
        # design.md). `needed <= ceiling` keeps growth geometric ABOVE it: else
        # each further position would grow by one and re-copy the whole buffer.
        grown = max(1, cap) * self._GROWTH
        if self._cap_ceiling and needed <= self._cap_ceiling:
            grown = min(grown, int(self._cap_ceiling))
        new_cap = max(needed, grown)
        for name, t in zip(self._BUFFER_LISTS, tensors):
            lst = getattr(self, name)
            B, H, _, D = t.shape
            buf = torch.zeros((B, H, new_cap, D), dtype=t.dtype, device=t.device)
            while len(lst) <= layer_idx:
                lst.append(torch.zeros((B, H, 0, D), dtype=t.dtype, device=t.device))
            used = self._seq_len[layer_idx]
            buf[..., :used, :] = lst[layer_idx][..., :used, :]
            lst[layer_idx] = buf

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        k_idx, k_sign, k_norm = self._quantize(key_states)
        v_idx, v_sign, v_norm = self._quantize(value_states)
        tensors = (k_idx, v_idx, k_sign, v_sign, k_norm, v_norm)

        n_new = key_states.shape[-2]
        prev = self._seq_len[layer_idx] if layer_idx < len(self._seq_len) else 0
        self._ensure_capacity_packed(layer_idx, prev + n_new, tensors)

        s = slice(prev, prev + n_new)
        for name, t in zip(self._BUFFER_LISTS, tensors):
            getattr(self, name)[layer_idx][..., s, :] = t
        self._seq_len[layer_idx] = prev + n_new

        self._head_dims[layer_idx] = (key_states.shape[-1], value_states.shape[-1])
        return self.reconstruct_layer(layer_idx, dtype=key_states.dtype)

    def reconstruct_layer(self, layer_idx: int, dtype=torch.bfloat16):
        """Full-length (K, V) for one layer, reconstructed to `dtype`.

        The ONLY supported way to read this cache's contents: key_cache and
        value_cache hold packed indices, so anything that slices them directly
        gets indices interpreted as values.
        """
        k_dim, v_dim = self._head_dims[layer_idx]
        w = slice(0, self._seq_len[layer_idx])
        return (self._reconstruct(self.key_cache[layer_idx][..., w, :],
                                  self._k_signs[layer_idx][..., w, :],
                                  self._k_norms[layer_idx][..., w, :],
                                  k_dim, dtype),
                self._reconstruct(self.value_cache[layer_idx][..., w, :],
                                  self._v_signs[layer_idx][..., w, :],
                                  self._v_norms[layer_idx][..., w, :],
                                  v_dim, dtype))


def _layer_path_exists(model: nn.Module, path: str) -> bool:
    if not path:
        return False
    obj = model
    for part in path.split("."):
        if not hasattr(obj, part):
            return False
        obj = getattr(obj, part)
    return True


def _auto_detect_layer_names(model: nn.Module) -> dict:
    EMBED = {"embed_tokens", "word_embeddings", "wte", "embed", "token_embeddings"}
    NORM = {"norm", "final_layernorm", "ln_f", "final_norm", "layer_norm", "ln_out"}
    HEAD = {"lm_head", "output_layer", "embed_out", "output", "head"}

    best_path, best_len = "", 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) > best_len:
            best_len, best_path = len(mod), name

    if not best_path:
        return {}

    embed_path = norm_path = lm_head_path = None
    for name, mod in model.named_modules():
        if name.startswith(best_path + "."):
            continue
        leaf = name.rsplit(".", 1)[-1] if "." in name else name
        if embed_path is None and leaf in EMBED and isinstance(mod, nn.Embedding):
            embed_path = name
        if norm_path is None and leaf in NORM and not isinstance(mod, (nn.Embedding, nn.Linear, nn.ModuleList)):
            norm_path = name
        if lm_head_path is None and leaf in HEAD and isinstance(mod, nn.Linear):
            lm_head_path = name

    return {
        "embed": embed_path,
        "layer_prefix": best_path,
        "norm": norm_path,
        "lm_head": lm_head_path,
    }


def stage_read_expert(shard_file: str, metas: dict, arena):
    """Prefill stager read: into a borrowed pinned arena slab when one is free
    (zero-clone, async-capable H2D later), else pageable load_expert_sparse
    fallback. Returns (views_dict, slab_idx_or_None). Caller owns the slab and
    must release it exactly once (consumer after H2D completes, or the stager/
    forward cleanup paths for never-consumed layers)."""
    from .persist.safetensor_model_persister import load_expert_sparse, load_expert_into_slab
    if arena is not None:
        sidx = arena.acquire()
        if sidx is not None:
            slab = arena.tensor(sidx)
            try:
                # tensor_align=False (B1): stage RAW — zero CPU copy, exactly
                # like decode's cache-miss path. The 16-byte alignment EXL3's
                # uint4* kernel needs is now applied on the GPU by
                # gpu_repack_aligned in the staged-consume path (moe_patch.py),
                # off the CPU memory bus the O_DIRECT DMA contends for. This
                # removes ~142 GB of per-prefill CPU copy_ (+285 GB bus traffic).
                views = load_expert_into_slab(shard_file, metas, slab,
                                              allow_direct=arena.pin,
                                              tensor_align=False)
            except Exception:
                arena.release(sidx)
                raise
            return views, sidx
    return load_expert_sparse(shard_file, metas), None


_pcie_topology_checked: set = set()

# HARDWARE CONSTANT: the worst pinned H2D bandwidth this box tolerates before a
# slot/riser/BIOS problem is the likely cause. ~8 GB/s sits below the Gen3 x16 /
# Gen4 x8 class. A property of the machine and its PCIe wiring, not of any model.
#
# The health test is MEASURED bandwidth, deliberately NOT link topology: idle
# GPUs downtrain to Gen1 for power save, and native-x8 cards (e.g. RTX 5060 Ti)
# can never report x16, so a gen/width rule raises false alarms on healthy
# hardware. This box measures ~20 GB/s while nvidia-smi reads "Gen1 x8".
PCIE_MIN_HEALTHY_GBPS = 8.0


def pcie_link_label(returncode: int, stdout: str) -> str:
    """Human-readable link state from nvidia-smi's gen,width row, or "unknown".

    The query asks for `pcie.link.gen.current,pcie.link.width.current` in that
    order, so the FIRST field is the generation. Never raises: this is a
    diagnostic and must not become the failure it exists to report.
    """
    if returncode != 0:
        return "unknown"
    try:
        gen, width = stdout.strip().splitlines()[0].split(", ")
        return f"Gen{gen} x{width}"
    except Exception:
        return "unknown"


def pcie_health_message(h2d_gbps: float, link: str, model_size_gb: float) -> str:
    """The line(s) the PCIe probe prints. Pure, so the decision is testable
    without a GPU or a subprocess."""
    if h2d_gbps < PCIE_MIN_HEALTHY_GBPS:
        return (f"⚠️  [Vaayu-Warning] Measured pinned H2D only {h2d_gbps:.1f} GB/s "
                f"(link under load: {link}).\n"
                f"   Streaming {model_size_gb:.1f}GB models will be PCIe-bound. "
                f"Check slot/riser/BIOS PCIe generation settings.")
    return (f"✅ [Vaayu] PCIe measured: {h2d_gbps:.1f} GB/s pinned H2D "
            f"(link under load: {link})")


def _check_pcie_topology(gpu_index: int = 0, model_size_gb: float = 132.0):
    """Measure real H2D bandwidth with a pinned burst copy, then report the
    uptrained link state. Idle GPUs downtrain to Gen1 (power save), so probing
    link registers without load produces false warnings; and native-x8 cards
    (e.g. RTX 5060 Ti) can never show x16 — width alone is not a defect signal.
    """
    if gpu_index in _pcie_topology_checked:
        return
    _pcie_topology_checked.add(gpu_index)
    if not torch.cuda.is_available():
        return
    try:
        # Burst copy: forces the link to uptrain and gives a measured number.
        _src = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, pin_memory=True)
        _dst = torch.empty(256 * 1024 * 1024, dtype=torch.uint8,
                           device=f"cuda:{gpu_index}")
        _dst.copy_(_src)
        torch.cuda.synchronize(gpu_index)
        _t0 = time.perf_counter()
        for _ in range(3):
            _dst.copy_(_src, non_blocking=True)
        torch.cuda.synchronize(gpu_index)
        _h2d_gbps = 3 * _src.nbytes / 1e9 / (time.perf_counter() - _t0)
        del _src, _dst

        result = subprocess.run(
            ["nvidia-smi", f"-i={gpu_index}",
             "--query-gpu=pcie.link.gen.current,pcie.link.width.current",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        _link = pcie_link_label(result.returncode, result.stdout)
        print(pcie_health_message(_h2d_gbps, _link, model_size_gb))
    except Exception:
        pass


class VaayuBaseModel(GenerationMixin):

    # customize layer names here; subclasses or layer_names_dict kwarg override
    def set_layer_names_dict(self):
        self.layer_names_dict = {
            'embed': 'model.embed_tokens',
            'layer_prefix': 'model.layers',
            'norm': 'model.norm',
            'lm_head': 'lm_head',
        }
        self.layer_names_dict.update(self._layer_names_override)

    def get_checkpoint_key_remap(self):
        """A `str -> str | None` rename applied to checkpoint keys BEFORE the split.

        None -- the default, and what every model on this box uses -- means the
        checkpoint's keys already name the module tree, which is the case for
        every HF-conventional checkpoint. A model whose keys do not (DeepSeek-V4
        ships `layers.3.ffn.experts.7.w1.weight`, not `model.layers.3.…`)
        returns a callable; a key it maps to None is dropped from the split.

        Renaming here rather than at load time is not a preference: the splitter
        matches keys by SUBSTRING, so this checkpoint's own names would put 248
        layer-internal `*norm` keys into the `norm` shard.
        """
        return None

    def get_prompt_renderer(self):
        """The model's own prompt renderer, for a checkpoint whose prompt format
        is not a Jinja `chat_template`. None -- the default, and what every model
        with a template uses -- leaves rendering to the tokenizer's template.

        A renderer is an object with `render(messages, enable_thinking) -> str`
        returning the WHOLE prompt text, BOS included. If it cannot load what it
        renders with, `render` raises FileNotFoundError naming the file, and the
        server answers 400 with that reason (`vaayu/server/chat.py`).
        """
        return None


    def __init__(self, model_local_path_or_repo_id, device="cuda:0", dtype=torch.float16, max_seq_len=None,
                 layer_shards_saving_path=None, profiling_mode=False, compression=None,
                 hf_token=None, prefetching=True, delete_original=False,
                 use_torch_compile=False, kv_cache_mode="auto", max_pinned_layers=0,
                 layer_names_dict=None, tokenizer_class=None, prefill_chunk_size=512,
                 drafter_model_path=None, draft_tokens=5, use_prompt_lookup=False,
                 attn_implementation=None, enable_prefix_cache=False,
                 prefix_compress=None,
                 auto_prefix_match=True, enable_kv_persist=False,
                 kv_persist_dir=None, kv_persist_sync=False,
                 enable_expert_usage=False, ram_cache_budget=None,
                 prefix_sessions=3, keep_awake="auto", pin_engine_threads=True,
                 decode_top_k=None, decode_top_k_budget=DEFAULT_DECODE_TOP_K_BUDGET,
                 kv_spill=False, kv_spill_dir=None):
        """
        Sharded version of LlamaForCausalLM : the model is splitted into layer shards to reduce GPU memory usage.
        During the forward pass, the inputs are processed layer by layer, and the GPU memory is freed after each layer.
        To avoid loading the layers multiple times, we could save all the intermediate activations in RAM.

        Parameters
        ----------
        model_local_path_or_repo_id : str or Path
            path to the local model checkpoint or huggingface repo id
        device : str, optional
            device, by default "cuda:0"
        dtype : torch.dtype, optional
            dtype, by default torch.float16
        max_seq_len : int, optional
            max seq length, by default None -- derives the largest context that
            fits in free VRAM (vaayu.vram_plan.plan_vram). A supplied value is
            validated against that derived ceiling and raises if it does not fit.
        layer_shards_saving_path : str, optional
            optional path to save layered shards model file, by default just save to the local cache of model, subdir named splitted_model will be saved
        profiling_mode : book, optional
            if to profile the model loading time, default to False
        compression: str, optinal
            setting to '4bit' or '8bit' to enable compression from 16 bits to 4 bits/8 bits which speeed up 4x or 2x inference time with a tiny accuracy loss.
            Refused with a warning (loaded uncompressed) on a quantized or MoE checkpoint, and wherever no original
            safetensors shard is on disk (repo id, originals deleted, .bin) unless an earlier compressed split (>= 1 `.done` marker) can be reused;
            see `resolve_compression`.
        hf_token: str, optional
            huggingface api token could be provided, by default None
        kv_spill : bool or "auto", optional
            dense KV spill: the KV of the transformer layers that are not pinned
            lives in an O_DIRECT file and streams back each forward, so more
            layers stay pinned or the context grows. True behaves like "auto":
            the load-time gate (vaayu/kv_spill/gate.py) still decides. Default False.
        kv_spill_dir : str, optional
            the spill directory (on an SSD, never inside the model directory);
            None = $XDG_CACHE_HOME/vaayu/kv-spill (else ~/.cache/vaayu/kv-spill).
        """

        # Dense KV spill: what was asked, whether it runs, and why not. Set first, so
        # every load path -- CPU, MoE, an early return, an exception -- carries it.
        from .kv_spill.gate import REASON_DISABLED, REASON_NOT_CUDA
        self.kv_spill = kv_spill
        self.kv_spill_dir = kv_spill_dir
        self._kv_spill_plan = None
        self._kv_spill_io = None
        self._kv_spill_pinned = frozenset()
        self._kv_spill_order = ()
        self._kv_spill_tail_keep = None
        self.kv_spill_status = {
            "requested": kv_spill, "on": False,
            "reason": (REASON_DISABLED if kv_spill is False
                       else REASON_NOT_CUDA if not (str(device).startswith("cuda")
                                                    and torch.cuda.is_available())
                       else "the load stopped before the KV spill gate"),
            "pinned": None, "max_seq_len": None, "dir": None}

        # Diagnostic only (VAAYU_TRACE_ACT=1): per-layer activation norms during
        # prefill + the first decode step, to localize where hidden states go
        # wrong. Captured once here; every call site reads this, never os.environ
        # live, so the default path is unaffected. Off => zero cost.
        self._trace_act = os.environ.get("VAAYU_TRACE_ACT") == "1"
        # VAAYU_TRACE_EXPERT=<layer_idx>: per-expert magnitudes for ONE MoE
        # layer (the checks sync per expert, so model-wide is far too costly).
        _te = os.environ.get("VAAYU_TRACE_EXPERT")
        self._trace_expert_layer = int(_te) if _te and _te.lstrip("-").isdigit() else None

        self.profiling_mode = profiling_mode
        self.profiler = LayeredProfiler()
        self.telemetry = VaayuTelemetry()
        self._token_count = 0
        # S33 E5: a server sets `defer_decode_hygiene`; forward then only marks
        # the every-32-token host hygiene as due, and `run_deferred_hygiene`
        # runs it once the response has been sent.
        self.defer_decode_hygiene = False
        self._decode_hygiene_due = False
        # Monotonic expert-disk stall, folded from the per-token
        # `_expert_disk_s` at the END of each forward pass. The server diffs it
        # per request (requests.jsonl); left uninitialised, the first request of
        # a process had no `before` value and reported a null stall.
        self._expert_disk_total_s = 0.0

        self.total_disk_loading_time = None
        self.total_gpu_loading_time = None
        self.total_compression_overhead_time = None
        self._supports_cache_class = True
        self.hf_quantizer = None

        if compression is not None:
            if not bitsandbytes_installed:
                raise ImportError('WARNING: bitsandbytes not found. Compression needs bitsandbytes. To use compression, please install bitsandbytes: `pip install bitsandbytes`')
            if not device.startswith("cuda"):
                raise ValueError(
                    "Compression (4bit/8bit) currently requires a CUDA GPU. "
                    "For CPU-only mode, use compression=None. "
                    "CPU compression support is planned for a future release."
                )


        # Before the split below, which is handed this resolved value: a refused
        # request must not write a second, partial copy of the checkpoint.
        compression = resolve_compression(compression, model_local_path_or_repo_id, layer_shards_saving_path)
        self.compression = compression
        self.hf_token = hf_token
        self._forced_attn_impl = attn_implementation
        self.enable_prefix_cache = enable_prefix_cache
        # None = pooled KV stays bf16 (default). An int = TurboQuant-pack pooled
        # entries at that many bits/channel; 9 is the lowest width that passed
        # the quality gate on BOTH on-device models. Costs one pack per turn,
        # nothing per token.
        self.prefix_compress = prefix_compress
        self.auto_prefix_match = auto_prefix_match
        # Concurrent agent sessions the prefix pool must hold before the
        # expert cache may claim the rest. 3 is a policy default for an
        # agent with a few parallel streams, not a hardware figure.
        self.prefix_sessions = prefix_sessions
        self.enable_kv_persist = enable_kv_persist
        self.kv_persist_dir = kv_persist_dir
        self.kv_persist_sync = kv_persist_sync
        self.enable_expert_usage = enable_expert_usage
        # Row 27: an idle CPU package costs Qwen3-235B ~21 % of decode. Both
        # default ON because that is the measured configuration.
        self.keep_awake = keep_awake
        self.pin_engine_threads = pin_engine_threads
        # Read by _detect_moe() below, which resolves it against the
        # checkpoint's own num_experts_per_tok (row 33 / T2). Validated here,
        # before the layer split, so a typo does not cost a full split first.
        check_decode_top_k_value(decode_top_k)
        self._requested_decode_top_k = decode_top_k
        self._decode_top_k_budget = validate_decode_top_k_budget(decode_top_k_budget)
        self._decode_top_p = None

        # Save parameters
        self._layer_names_override = layer_names_dict or {}
        self._tokenizer_class = tokenizer_class
        self.set_layer_names_dict()


        self.model_local_path, self.checkpoint_path = find_or_create_local_splitted_path(model_local_path_or_repo_id,
                                                                                         layer_shards_saving_path,
                                                                                         compression=compression,
                                                                                         layer_names=self.layer_names_dict,
                                                                                         hf_token=hf_token,
                                                                                         delete_original=delete_original,
                                                                                         key_remap=self.get_checkpoint_key_remap())
        self.running_device = device
        self.device = torch.device(self.running_device)
        if dtype == torch.float16 and device.startswith("cuda"):
            try:
                cc = torch.cuda.get_device_capability()
                if cc[0] >= 8:
                    self.running_dtype = torch.bfloat16
                    print(f"✅ GPU supports BF16 (compute capability {cc[0]}.{cc[1]}). Using bfloat16 for better stability.")
                else:
                    self.running_dtype = dtype
                    print(f"ℹ️ GPU compute capability {cc[0]}.{cc[1]} — using float16.")
            except Exception:
                self.running_dtype = dtype
        elif not device.startswith("cuda") and dtype == torch.float16:
            # CPU lacks native float16 ALUs — float32 is 10-50x faster on x86/ARM
            self.running_dtype = torch.float32
            print("ℹ️ CPU mode: using float32 (float16 is very slow on CPU).")
        else:
            self.running_dtype = dtype
        self.dtype = self.running_dtype

        if device.startswith("cuda"):
            gpu_index = int(device.split(":")[-1]) if ":" in device else 0
            try:
                model_size_bytes = sum(
                    os.path.getsize(p) for p in Path(self.checkpoint_path).glob("*.safetensors")
                )
                model_size_gb = model_size_bytes / (1024 ** 3)
                if model_size_gb == 0:
                    model_size_gb = 132.0
            except Exception:
                model_size_gb = 132.0
            _check_pcie_topology(gpu_index, model_size_gb)

        self.use_torch_compile = resolve_use_torch_compile(use_torch_compile, device)
        self.kv_cache_mode = kv_cache_mode
        self.max_pinned_layers = max_pinned_layers
        self.prefill_chunk_size = prefill_chunk_size
        self._compiled_layer_fn = None

        # Create model
        if hf_token is not None:
            self.config = AutoConfig.from_pretrained(self.model_local_path, token=hf_token, trust_remote_code=True)
        else:
            self.config = AutoConfig.from_pretrained(self.model_local_path, trust_remote_code=True)

        self.generation_config = self.get_generation_config()
        #print(f"using generation_config: {self.generation_config}")

        self.tokenizer = self.get_tokenizer(hf_token=hf_token)

        # Probe exact physical vocab/hidden dimensions from extracted shard metadata to prevent PyTorch embedding mismatches
        embed_path = Path(self.checkpoint_path) / f"{self.layer_names_dict['embed']}.safetensors"
        if os.path.exists(embed_path):
            try:
                real_shape = embed_shard_shape(embed_path, f"{self.layer_names_dict['embed']}.weight")
                if real_shape is not None:
                    self.config.vocab_size = real_shape[0]
                    self.config.hidden_size = real_shape[1]
            except Exception:
                pass

        # Native fallback if probe failed
        if not hasattr(self.config, "vocab_size"):
            if hasattr(self.tokenizer, "vocab_size"):
                self.config.vocab_size = self.tokenizer.vocab_size
            else:
                self.config.vocab_size = len(self.tokenizer)

        # Pull everything from nested configurations if this is a VLM wrapper
        if hasattr(self.config, "text_config"):
            for k in dir(self.config.text_config):
                if not k.startswith("_") and not hasattr(self.config, k):
                    setattr(self.config, k, getattr(self.config.text_config, k))

        # Dynamically map custom aliases
        fallback_mappings = {
            "hidden_size": ["d_model", "n_embd", "n_emb"],
            "num_hidden_layers": ["num_layers", "n_layer", "n_layers"],
            "num_attention_heads": ["num_heads", "n_head", "n_heads"],
            "num_key_value_heads": ["num_kv_heads", "n_kv_head", "num_attention_heads"],
            "intermediate_size": ["ffn_dim", "inner_dim"],
            "rms_norm_eps": ["layer_norm_eps", "norm_eps"],
            "max_position_embeddings": ["n_positions", "max_seq_len", "seq_length"],
            "rope_theta": ["rotary_emb_base"],
            "hidden_act": ["activation_function"],
        }

        for target_key, fallbacks in fallback_mappings.items():
            if not hasattr(self.config, target_key):
                for fb in fallbacks:
                    if hasattr(self.config, fb):
                        setattr(self.config, target_key, getattr(self.config, fb))
                        break

        # Token bounds protection
        if not hasattr(self.config, "pad_token_id"):
            self.config.pad_token_id = None
        if getattr(self.config, "pad_token_id", None) is not None and getattr(self.config, "vocab_size", 0) <= self.config.pad_token_id:
            self.config.pad_token_id = None

        if not hasattr(self.config, "eos_token_id"):
            self.config.eos_token_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0
        if not hasattr(self.config, "bos_token_id"):
            self.config.bos_token_id = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else 1

        # Hard generic defaults to blindly satisfy transformers instantiation for totally blank models
        if not hasattr(self.config, "num_hidden_layers"): self.config.num_hidden_layers = 24
        if not hasattr(self.config, "num_attention_heads"): self.config.num_attention_heads = 16
        if not hasattr(self.config, "num_key_value_heads"): self.config.num_key_value_heads = getattr(self.config, "num_attention_heads", 16)
        if not hasattr(self.config, "intermediate_size"): self.config.intermediate_size = getattr(self.config, "hidden_size", 4096) * 4
        if not hasattr(self.config, "rms_norm_eps"): self.config.rms_norm_eps = 1e-5
        if not hasattr(self.config, "max_position_embeddings"): self.config.max_position_embeddings = 8192
        if not hasattr(self.config, "hidden_act"): self.config.hidden_act = "silu"
        if not hasattr(self.config, "rope_theta"): self.config.rope_theta = 10000.0

        if device.startswith("cuda"):
            from .persist.safetensor_model_persister import _should_use_direct_io, init_model_io
            self._use_direct_io = _should_use_direct_io(str(self.checkpoint_path),
                                                        ram_cache_budget=ram_cache_budget)
            init_model_io(str(self.checkpoint_path), use_direct_io=self._use_direct_io)
        else:
            self._use_direct_io = False

        # Build loader strategy (auto-detects EXL3 vs standard safetensors)
        self.loader_strategy: LoaderStrategy = build_loader_strategy(
            str(self.checkpoint_path), self
        )

        self.init_model()

        # fill in any layer name keys that don't resolve on this model (unknown architectures)
        _detected = _auto_detect_layer_names(self.model)
        for key, val in _detected.items():
            if val and (key not in self.layer_names_dict or not _layer_path_exists(self.model, self.layer_names_dict[key])):
                self.layer_names_dict[key] = val

        # get layer count:
        model_attr = self.model
        for attr_name in self.layer_names_dict["layer_prefix"].split("."):
            model_attr = getattr(model_attr, attr_name)

        layers_count = len(model_attr)


        self.layer_names = [self.layer_names_dict['embed']] + [f'{self.layer_names_dict["layer_prefix"]}.{i}' for i in
                                                               range(layers_count)] + \
                           [self.layer_names_dict['norm'], self.layer_names_dict['lm_head']]

        self.max_seq_len = max_seq_len

        self.main_input_name = "input_ids"

        # model weights prefetch cuda stream
        self.prefetching = prefetching

        if self.compression is not None:
            self.prefetching = False
            print(f"not support prefetching for compression for now. loading with no prepetching mode.")

        # this operation should run only if gpu is available
        if prefetching and device.startswith("cuda"):
            self.stream = torch.cuda.Stream()
        else:
            self.stream = None

        # Before any cache is sized: the MoE expert ceiling reserves RAM for
        # prefix sessions only if the prefix cache will actually run.
        self._refuse_unsupported_prefix_cache()

        # MoE detection — must happen before pinning so setup_model has correct context
        self._detect_moe()

        # Build MoE key remapper (one-time, before any weight loading)
        if self.is_moe:
            from .moe_key_remap import build_moe_key_remap
            self._moe_key_remapper = build_moe_key_remap(
                self.model, str(self.checkpoint_path), self.layer_names_dict
            )
        else:
            self._moe_key_remapper = None

        # Pin shared layers (embed, norm, lm_head) permanently in VRAM.
        # Skips load/inject/free in forward() for these layers every token.
        self.pinned_layer_names: set = set()
        self.non_expert_pinned_layer_names: set = set()
        self.loader_strategy.setup_model(
            self.model, self.config, self.running_device, self.running_dtype,
            pinned_layer_names=self.pinned_layer_names,
        )
        
        # Refresh layers list to pick up newly replaced modules (e.g. ExLlamaV3Linear for lm_head)
        self.set_layers_from_layer_names()

        # On the final module tree: fill persistent buffers the checkpoint lacks
        # from a fetched sidecar, and warn about any still missing.
        self._apply_missing_buffers()

        self.draft_tokens = draft_tokens if draft_tokens is not None else 5

        # Build offset index BEFORE _init_pinned_layers so Phase 2 can use
        # _load_non_expert_strategy (80 MB) instead of full layer load (2.9 GB).
        self._expert_offset_index = None
        if device.startswith("cuda") and self.is_moe:
            from .persist.expert_offset_index import ExpertOffsetIndex
            self._expert_offset_index = ExpertOffsetIndex(
                str(self.checkpoint_path), config_path=str(self.model_local_path))
            self._expert_offset_index.build_or_load()

        # Geometry is needed by plan_vram below (for its min_resident floor), so
        # it is computed BEFORE pinning rather than at cache-sizing time. Its
        # inputs are all ready: _detect_moe() ran above, set_layers_from_layer_names()
        # ran above that, the offset index just above.
        self._build_moe_geometry()

        self._vram_plan = None
        # Dense KV spill, load side: set inside the CUDA plan block below only when
        # the gate says ON; None keeps every later spill step a no-op.
        _spill_args = _spill_today = _spill_probe = None
        _spill_need = _spill_used = 0
        self._expert_tier_margin_bytes = 0
        self._expert_tier_planned_budget = 0   # load-time tier ceiling; 0 = no tier
        self._rebase_cut = 0                   # bytes the re-base itself has taken from the tier
        if device.startswith("cuda") and torch.cuda.is_available():
            from .vram_plan import (DEFAULT_ALLOC_FACTOR, VramShape,
                                    plan_vram, reserve_floor_bytes,
                                    score_elem_bytes)
            # S14 3c: what one attention forward costs -- measured on this
            # load's own attention module for eager, the kernel table for
            # flash/sdpa. BEFORE the free-VRAM snapshot: the measurement's own
            # transient is released (the hook empties the cache) and never
            # enters the budget.
            _score_per_elem, _score_per_key, _score_source = self.attention_score_cost()
            _cost_warn = ("WARNING: " if _score_source.startswith(
                "kernel table: measurement failed") else "")
            print(f"[Vaayu-VRAM] {_cost_warn}attention cost: {_score_per_elem:.2f} B/score-element + "
                  f"{_score_per_key / 1024:.1f} KiB/key ({_score_source}; kernel table "
                  f"{score_elem_bytes(self._active_attn_impl):.2f})")
            _free_vram, _ = torch.cuda.mem_get_info()
            _n_heads = self.config.num_attention_heads
            _layer0 = Path(self.checkpoint_path) / \
                f"{self.layer_names_dict['layer_prefix']}.0.safetensors"
            try:
                _layer_slack = _layer0.stat().st_size
            except Exception:
                _layer_slack = int(0.6 * 1024 ** 3)   # hardware fallback
            # Bytes of lm_head weight that go resident when the logits are
            # computed -- a file stat on the checkpoint's own head shard, the
            # same way _layer_slack above is one, so no model number is typed
            # (§5). A tied-embedding checkpoint ships an EMPTY lm_head shard
            # (Llama-3.2-1B: 16 bytes) because the head IS the embedding, so
            # read the embedding shard instead -- decided by the config flag,
            # not by a size threshold. Missing shard -> 0, which under-reserves
            # by this one term rather than failing the load.
            _head_name = (self.layer_names_dict['embed']
                          if getattr(self.config, "tie_word_embeddings", False)
                          else self.layer_names_dict['lm_head'])
            try:
                _head_bytes = (Path(self.checkpoint_path)
                               / f"{_head_name}.safetensors").stat().st_size
            except Exception:
                _head_bytes = 0
            # kv_growth_factor/kv_capacity_buckets are algorithmic properties of
            # the KV cache class _create_kv_cache will build (Amendment 1,
            # task-6-brief.md), not of any model (§5) — derived by mirroring
            # _create_kv_cache's own mode resolution, not guessed.
            # Chunk-major GPU retention exists ONLY in the fused-EXL3 forward
            # (_chunk_major_gpu, moe_patch.py): it holds one layer's routed
            # experts across prefill chunks. Measured on Qwen3-235B 2026-08-15 at
            # a flat 1.514 GB = 128 experts x 11.8 MB, constant across
            # S=5000..12288 and reset per layer. The module-list and dense
            # forwards have no equivalent, so DETECT the layout rather than
            # assume it -- charging MiniMax's 256 experts would over-reserve
            # 2.28 GB and shrink its expert cache for nothing.
            #
            # NOT clamped to the expert VRAM cache budget, even though that is
            # the runtime bound: that budget is `free - reserve`, so clamping
            # would make the reserve depend on itself. Unclamped can only
            # over-reserve, and the clamp is ~6x from binding on this box.
            #
            # num_experts, not the count actually routed: a full prefill chunk
            # routes essentially all of them, and over-reserving is the safe
            # error for a value whose job is "every request up to this length
            # fits" (S5: both numbers come from _moe_geometry, never literals).
            _resident_expert_bytes = 0
            if self._moe_geometry is not None:
                # Local imports: both names are imported further down in
                # __init__, past this point, so referencing them here without
                # this would make them unbound locals. (It did: both MoE models
                # failed to load with UnboundLocalError, and the 836-test suite
                # could not see it -- nothing unit-tests this path.)
                from .moe_patch import detect_moe_blocks
                from .persist.loader_strategy import EXL3LoaderStrategy
                if getattr(self, "_detected_moe_blocks", None) is None:
                    self._detected_moe_blocks = detect_moe_blocks(self.model)
                if (isinstance(self.loader_strategy, EXL3LoaderStrategy)
                        and any(b.expert_style == "fused"
                                for b in self._detected_moe_blocks)):
                    _resident_expert_bytes = int(
                        self._moe_geometry["num_experts"]
                        * self._moe_geometry["expert_bytes"])
            # KV bytes per token: the config figure (only the layers that store
            # KV, RC4 (c)), or a model's own measurement of its cache (S15 L-b:
            # DeepSeek-V4's preallocated compressed cache).
            _kv_per_token, _kv_bucketed, _kv_source = self.planned_kv_bytes_per_token()
            _kv_constant = self.planned_kv_constant_bytes()
            # Byte-identical to the pre-S35 line on every model without windowed layers.
            print(f"[Vaayu-VRAM] KV cost: {_kv_per_token / 1024:.1f} KiB/token "
                  f"({'bucketed' if _kv_bucketed else 'exact'}; {_kv_source})"
                  + (f" + {_kv_constant / 1024 ** 2:.1f} MiB for "
                     f"{len(getattr(self, '_kv_windows', None) or {})} windowed layer(s) "
                     f"stored at window length" if _kv_constant else ""))
            _shape = VramShape(
                kv_per_token=_kv_per_token,
                kv_constant_bytes=_kv_constant,
                N=1, chunk=max(1, self.prefill_chunk_size),
                hidden=self.config.hidden_size, n_heads=_n_heads,
                vocab=self.config.vocab_size,
                elem_bytes=torch.finfo(self.running_dtype).bits // 8,
                # Kernel property for flash/sdpa: sdpa materializes an S-sized
                # score buffer and flash_attention_2 does not, a gap that GROWS
                # with S and flips OOM outcomes at large context (todo row 10).
                # Eager: measured per model at load (attention_score_cost, S14 3c).
                score_elem_bytes=_score_per_elem,
                score_bytes_per_key=_score_per_key,
                resident_expert_bytes=_resident_expert_bytes,
                head_bytes=_head_bytes,
                alloc_factor=DEFAULT_ALLOC_FACTOR,
                kv_growth_factor=FP8DynamicCache._GROWTH,
                kv_capacity_buckets=_kv_bucketed,
                # Which prefill forward this load will run -- mirrors
                # _chunked_prefill's own branch (is_moe AND a kernel that takes
                # an implicit/self-built mask), read off the module tree rather
                # than an architecture string (§5). It decides which chunk sets
                # the peak, and getting it WRONG in this direction is the safe
                # one: the per-chunk loop (False) always predicts >= the
                # layer-major branch. The one direction that is NOT safe:
                # a MoE load that falls back into the loop (output_attentions /
                # output_hidden_states) after being charged here for
                # layer-major would under-reserve the logits term by
                # (chunk - trailing) * vocab * 4. That fallback is reached only
                # by `output_hidden_states=True`, a diagnostic nothing in the
                # engine or the server passes (`output_attentions` raises at
                # the top of forward; todo row 18), and a long diagnostic
                # prompt on a MoE load may OOM there -- it also holds one
                # chunk's num_hidden_layers + 1 hidden states, uncharged. Charged here
                # rather than pessimised back to the loop because doing so would
                # hand back the whole saving on both MoE geometries.
                layer_major_prefill=bool(
                    getattr(self, 'is_moe', False)
                    and self._active_attn_impl in ("flash_attention_2", "sdpa")))
            _min_resident = (self._moe_geometry["expert_bytes"]
                             if self._moe_geometry else 0)
            # Kernel-conditional floor (todo row 8, decided 2026-08-15). Rows
            # 6/7 made the peak form kernel-aware, which cut every sdpa load's
            # derived context; this raises the floor just far enough that an
            # sdpa load derives what flash would have, paid out of the expert
            # VRAM cache / pinning budget. flash loads keep the base floor
            # unchanged. Derived per geometry -- see reserve_floor_bytes.
            # S15 L-b: on a MoE load the raise may not take the bytes the pin
            # planner needs for the weights that otherwise stream every token;
            # a requested max_seq_len caps the parity it buys.
            _protected = self._protected_pin_bytes()
            if _protected:
                print(f"[Vaayu-VRAM] protected pin demand: {_protected / 1024 ** 3:.2f} GiB "
                      f"(MoE non-expert weights the reserve floor may not take)")
            # S35: a windowed layer's ring holds ring_tokens(W, chunk) positions
            # whatever the context, so it saves VRAM only when the context is longer
            # than the ring. Plan the FULL-LENGTH layout first; a layer whose ring is
            # not shorter than the context that layout affords keeps full-length
            # storage, as before S35 (windows_that_pay has the measured case).
            if _kv_constant:
                from dataclasses import replace as _dc_replace
                from .vram_plan import VramPlanError
                from .windowed_kv import windows_that_pay
                _full_shape = _dc_replace(_shape, kv_per_token=self.pooled_kv_bytes_per_token(),
                                          kv_constant_bytes=0)
                try:
                    _full_ctx = plan_vram(
                        free_vram=_free_vram, shape=_full_shape, min_resident=_min_resident,
                        requested_max_seq_len=max_seq_len,
                        position_limit=getattr(self.config, "max_position_embeddings",
                                               2 ** 31 - 1),
                        layer_slack=_layer_slack,
                        reserve_floor=reserve_floor_bytes(
                            shape=_full_shape, base_floor=_VRAM_RESERVE_FLOOR_BYTES,
                            free_vram=_free_vram, min_resident=_min_resident,
                            layer_slack=_layer_slack, protected_bytes=_protected,
                            requested_max_seq_len=max_seq_len)).max_seq_len
                except VramPlanError:
                    _full_ctx = None     # the full-length layout cannot plan this request: keep the rings
                _paying = (windows_that_pay(self._kv_windows, self.prefill_chunk_size, _full_ctx)
                           if _full_ctx is not None else self._kv_windows)
                if len(_paying) != len(self._kv_windows):
                    print(f"[Vaayu-VRAM] {len(self._kv_windows) - len(_paying)} windowed attention "
                          f"layer(s) keep full-length KV: their ring would hold more positions "
                          f"than the {_full_ctx}-token context this load can afford, so "
                          f"window-length storage would cost VRAM instead of saving it")
                    self._kv_windows = _paying
                    if not _paying:
                        self._cache_is_windowed = False
                    _kv_per_token = self.planned_kv_bytes_per_token()[0]
                    _kv_constant = self.planned_kv_constant_bytes()
                    _shape = _dc_replace(_shape, kv_per_token=_kv_per_token,
                                         kv_constant_bytes=_kv_constant)
            # S35 (USER decision 2026-10-09): a load whose cache stores windowed
            # layers at window length keeps its context target -- flash parity is
            # priced at the pooled, full-length KV cost -- so the saving lowers the
            # reserve (expert tier / pinning) instead of raising the target. None on
            # every other load: the old path, byte for byte. The rule applies under a
            # score-materializing kernel (eager / sdpa); on flash the reserve is the
            # base floor and the saving goes to context.
            # S50 stage 3: an elastic load (windowed layers under a score-
            # materializing kernel -- gpt-oss today) leaves its context to derive
            # larger instead of protecting a static tier at the full-length KV cost;
            # the elastic tier lends the reserve up for shorter requests. See
            # stage3_parity_kv and the post-load WARN after _build_elastic_tier.
            _parity_kv = stage3_parity_kv(
                kv_constant_bytes=_kv_constant, score_elem_bytes=_score_per_elem,
                pooled_kv_per_token=self.pooled_kv_bytes_per_token() if _kv_constant else 0)
            self._stage3_context_raised = bool(_kv_constant) and _score_per_elem > 0
            if _parity_kv is not None and _score_per_elem > 0:
                print(f"[Vaayu-VRAM] context target priced at the full-length KV cost "
                      f"({_parity_kv / 1024:.1f} KiB/token); "
                      f"set max_seq_len for more context")
            _reserve_floor = reserve_floor_bytes(
                shape=_shape, base_floor=_VRAM_RESERVE_FLOOR_BYTES,
                free_vram=_free_vram, min_resident=_min_resident,
                layer_slack=_layer_slack, protected_bytes=_protected,
                requested_max_seq_len=max_seq_len,
                parity_kv_per_token=_parity_kv)
            # S50: when stage 3 raised the context (parity dropped), derive it with
            # admission headroom so the full window is serviceable, not just the
            # largest context that fits the reserve (see _STAGE3_ADMISSION_MARGIN_BYTES).
            _derive_floor = stage3_derive_floor(
                reserve_floor=_reserve_floor, base_floor=_VRAM_RESERVE_FLOOR_BYTES,
                raised=self._stage3_context_raised, requested_max_seq_len=max_seq_len,
                margin=_STAGE3_ADMISSION_MARGIN_BYTES)
            self._vram_plan = plan_vram(
                free_vram=_free_vram, shape=_shape,
                min_resident=_min_resident,
                requested_max_seq_len=max_seq_len,
                position_limit=getattr(self.config, "max_position_embeddings",
                                       2 ** 31 - 1),
                layer_slack=_layer_slack,
                reserve_floor=_derive_floor)
            self._vram_shape = _shape      # Task 8's predicate re-uses it at N>1
            self.max_seq_len = self._vram_plan.max_seq_len
            # expert_vram_budget_for at this same free-VRAM snapshot -- the
            # ceiling the reserve implies, not yet corrected for what pinning
            # (below) actually consumes; the real post-pinning figure is
            # printed at the expert-cache-creation call site further down.
            from .vram_plan import expert_vram_budget_for as _expert_budget_for
            # D2: the tier does not get the last byte above the reserve. Derived
            # ONCE per load and reused at the real sizing site below, so the
            # printed ceiling and the tier actually built cannot disagree. Comes
            # out of the tier only: plan_vram / max_seq_len are untouched.
            from .vram_plan import tier_margin_bytes as _tier_margin_bytes
            self._expert_tier_margin_bytes = _tier_margin_bytes(
                injection_bytes=largest_injection_group_bytes(self._expert_offset_index),
                hardware_floor=_RESIDENCY_FIRST_PIN_MARGIN_BYTES,
                allocator_unit=_CUDA_ALLOCATOR_EXPANSION_BYTES)
            _expert_budget_planned = _expert_budget_for(
                self._vram_plan, _free_vram,
                margin_bytes=self._expert_tier_margin_bytes)
            _gib = 1024.0 ** 3
            print(f"[Vaayu-VRAM] {self._vram_plan.reason}; "
                  f"pinning_budget={self._vram_plan.pinning_budget / _gib:.2f} GiB; "
                  f"expert cache ceiling={_expert_budget_planned / _gib:.2f} GiB; "
                  f"tier margin={self._expert_tier_margin_bytes / _gib:.2f} GiB")
            # CLAUDE.md §5: warn rather than silently degrade when the plan
            # leaves nothing for pinning -- a real hardware limit, not a bug
            # to hide. (The parallel "expert budget under one expert" case is
            # warned at the expert-cache-creation call site below, where the
            # real post-pinning free VRAM is known.)
            if self._vram_plan.pinning_budget == 0:
                print(f"[Vaayu-VRAM] WARNING: pinning_budget is 0 — no shared "
                      f"or transformer layers can be pinned in VRAM. Every "
                      f"layer streams from disk/RAM on every token; expect "
                      f"very slow decode (a real hardware limit on this box, "
                      f"not a bug).")

            # Dense KV spill (spec §6.1-§6.2): decided against the plan just built.
            # The gate computes its inputs lazily, so a KV_SPILL=False or MoE load
            # builds no probe cache, probes no directory, and prints one OFF line.
            _spill_today = self._vram_plan
            _spill_decision, _spill_probe, _spill_need = self._kv_spill_gate(
                kv_spill=kv_spill, kv_spill_dir=kv_spill_dir,
                requested_max_seq_len=max_seq_len,
                drafter_model_path=drafter_model_path, floor_bytes=_derive_floor)
            if _spill_decision.on:
                _spill_args = self._kv_spill_plan_args(
                    shape=_shape, floor_bytes=_derive_floor,
                    pool_bytes=_free_vram - _layer_slack)
            else:
                self._kv_spill_off(_spill_decision.reason)
        else:
            # No CUDA plan, so the gate above never ran: validate KV_SPILL as it
            # would, and print the one OFF line every refusal prints (spec §6.1).
            self._kv_spill_off_without_cuda(kv_spill)

        if self.max_seq_len is None:
            # CPU / no-CUDA path (§5: dense and non-EXL3/CPU paths must keep
            # working; CPU builds no VramPlan at all since there is no free-VRAM
            # figure to derive a ceiling from). Keep the historical default
            # rather than leaving max_seq_len unset.
            self.max_seq_len = 512

        if device.startswith("cuda"):
            _spill_used = self._init_pinned_layers()

        # Dense KV spill: today's pinning is done, so decide ON (window, reserve, capped
        # shape; a requested window first runs the KV-spill pinning pass) or OFF (the
        # plan pinning ran against, unchanged). Before the RAM layer cache and the
        # prefix pool, which read max_seq_len and the plan.
        if _spill_args is not None:
            self._kv_spill_finalize(_spill_args, today=_spill_today,
                                    requested_max_seq_len=max_seq_len,
                                    pinned_bytes=_spill_used)

        # RAM layer cache — measured AFTER _init_pinned_layers so pinned-layer RAM
        # consumption is already reflected in available memory, preventing over-budget.
        if device.startswith("cuda"):
            from .persist.ram_cache import (LayerRAMCache, auto_detect_cache_budget,
                                            describe_cache_budget)
            # MoE models skip pre-population entirely; the RAM layer cache budget
            # is wasted allocation. Their experts live in the PINNED expert RAM
            # cache instead, which is a different and much scarcer resource --
            # page-locked, unswappable, and rounded up to a power of two by the
            # allocator, hence its own 8.5 GiB ceiling rather than this one.
            if self.is_moe:
                _cache_budget = 0
                _budget_note = "0.0 GB budget (MoE: experts use the pinned expert RAM cache)"
            else:
                # cgroup-aware live basis (total stays the host hardware figure)
                _eff_avail = effective_available_bytes()
                _cache_budget = auto_detect_cache_budget(
                    available_bytes=_eff_avail, override_bytes=ram_cache_budget)
                _budget_note = describe_cache_budget(
                    available_bytes=_eff_avail, override_bytes=ram_cache_budget)
                # KV spill ON: its host ring (mapped below) is page-locked only while a
                # request spills, and comes out of this budget only then; the note says so.
                _cache_budget, _budget_note = self._kv_spill_ram_budget(_cache_budget, _budget_note)
            self.ram_cache = LayerRAMCache(_cache_budget)
            print(f"[Vaayu-Cache] {_budget_note}")
            self._prepopulate_ram_cache()
            self.loader_strategy._cache = self.ram_cache
            # After the RAM layer cache: SpillIO lends its host ring's RAM out of it
            # while a request spills (_kv_spill_start_io wires the two).
            if self._kv_spill_plan is not None:
                self._kv_spill_start_io(_spill_probe, _spill_need, today=_spill_today,
                                        requested_max_seq_len=max_seq_len)
        else:
            self.ram_cache = None

        # Speculative drafter — built HERE, above the MoE section, because the
        # expert VRAM cache below sizes itself from `mem_get_info() - reserve`
        # and the drafter is a real resident cost the cache must not double-spend
        # (bug 12a: 10.5 GB of cache + 2.47 GB of drafter + a 3.50 GiB reserve
        # overcommitted 15.47 GiB, and the drafter's first F.linear died with
        # CUBLAS_STATUS_INTERNAL_ERROR). Loading it first makes the cache's own
        # measurement account for it, with no size estimate anywhere.
        # The Fix #9 MoE gate that may DISABLE it runs further down, after the
        # RAM expert cache it needs exists and before the VRAM cache is sized.
        self.speculator = None
        # Resolve BEFORE anything reads it. `"auto"` is a truthy string, so an
        # unresolved value would sail through the `if ... or use_prompt_lookup`
        # below and build a speculator on exactly the MoE models this default
        # exists to spare -- and report `"requested": "prompt_lookup"` for a load
        # nobody asked it of. Stored so a caller (and env.json) can read what
        # actually ran rather than what was requested.
        use_prompt_lookup = resolve_use_prompt_lookup(use_prompt_lookup, self.is_moe)
        self.use_prompt_lookup = use_prompt_lookup
        # What was asked for, what is running, and why not (S1b). Always a
        # dict, on every load path -- dense, CPU, no drafter at all -- so a
        # reader never has to distinguish "not reported" from "not refused".
        self.speculative_status = {
            "requested": (str(drafter_model_path) if drafter_model_path
                          else ("prompt_lookup" if use_prompt_lookup else None)),
            "draft_tokens": self.draft_tokens,
            "active": False,
            "refused_because": None,
        }
        if drafter_model_path or use_prompt_lookup:
            # S1a: on a MoE model, ask the Fix #9 question BEFORE paying for
            # the drafter's load. The post-load gate below is the one that
            # decides against the real budget; this one only declines to load
            # something whose refusal is already certain (it gates on an upper
            # bound of that budget, so it can never refuse what the real gate
            # would accept). Both write the same status field.
            # C1, and it runs FIRST because it is not a byte bound: on a MoE
            # model with no expert geometry (any non-CUDA compute device) the
            # two bounds below and the runtime gate all skip themselves, so a
            # speculator built here would be checked by nothing at all. This
            # covers prompt lookup as well as a weighted drafter -- the PLD
            # exemption below is an argument about which gate decides, and on
            # this path there is no gate to hand it to. Dense and CUDA MoE are
            # untouched (both have `spec_no_geometry_refusal` return None).
            _pre = spec_no_geometry_refusal(self.is_moe, self._moe_geometry,
                                            str(self.running_device))
            # S1d: a prompt-lookup proposer has no load to avoid paying for
            # (zero VRAM, CPU n-gram search) -- so the "avoid a load that is
            # certain to fail" argument this bound exists for does not apply
            # to it. Its admission is decided from OBSERVED routing instead,
            # by the runtime AdaptiveSpecGate built in _build_spec_gate() once
            # generation starts (design doc §1: the static bound both over-
            # and under-admits -- it refuses MiniMax's 1.29x config and admits
            # Qwen's 0.836x one). A real weighted drafter still has VRAM/time
            # to lose on a load that is certain to fail, so it keeps this
            # static pre-check.
            if drafter_model_path and self.is_moe and self._moe_geometry is not None:
                try:
                    _avail = effective_available_bytes()
                except Exception:            # noqa: BLE001 -- sizing, not correctness
                    _avail = None
                if _avail is not None:
                    _pre = spec_preload_refusal(self._moe_geometry,
                                                self.draft_tokens, _avail)
            if _pre is not None and os.environ.get("VAAYU_SPEC_FORCE") == "1":
                # MEASUREMENT ESCAPE HATCH, off by default. The gate decides on
                # a ZERO-OVERLAP bound; consecutive decode positions measurably
                # overlap (2026-09-05: MiniMax's 4-position verify is 17.61 GB
                # by the bound and 12.78 GB measured, against a 14.7 GB budget),
                # so the configurations worth measuring cannot otherwise be run
                # at all. This exists to get that A/B number, NOT as a way to
                # ship speculation on MoE -- if the real working set does not
                # fit, the expert cache thrashes and decode gets slower, which
                # is what the gate is for.
                print(f"[Vaayu-Spec] WARNING: VAAYU_SPEC_FORCE=1 -- OVERRIDING "
                      f"the refusal below. This is a measurement hatch and the "
                      f"gate's reasoning still stands unless an A/B says "
                      f"otherwise: {_pre}")
                self.speculative_status["forced"] = True
                _pre = None
            if _pre is None:
                # Row 41: correctness, not a byte bound, so it sits after the
                # measurement hatch above -- VAAYU_SPEC_FORCE does not lift it.
                from .batch import spec_recurrent_refusal
                _pre = spec_recurrent_refusal(self._create_kv_cache())
            if _pre is not None:
                # C1 made this reachable for prompt lookup too, which has no
                # drafter to leave unloaded -- say what was actually declined.
                _what = ("the drafter is NOT loaded" if drafter_model_path
                         else "no prompt-lookup proposer is built")
                print(f"[Vaayu-Spec] WARNING: {_pre} DISABLING speculative "
                      f"decoding for this model; {_what}.")
                self.speculative_status["refused_because"] = _pre
            else:
                from .speculative import build_speculator
                self.speculator = build_speculator(
                    drafter_model_path=drafter_model_path,
                    base_model=self,
                    device=device,
                    use_prompt_lookup=use_prompt_lookup,
                )
                self.speculative_status["active"] = self.speculator is not None

        # MoE Expert-Aware Streaming: expert cache and patched forwards.
        # _expert_offset_index is initialized above (before _init_pinned_layers).
        self._expert_history: dict[int, list[int]] = {}
        self._expert_cache = None
        self._moe_blocks: list = []
        # Non-expert tensor cache: byte-budgeted LRU avoids re-reading ~44 MB per
        # non-pinned MoE layer per token. Capped to prevent unbounded RAM growth
        # on large models (e.g. Qwen3-235B with 94 layers).
        self._non_expert_tensor_cache = None  # initialized below for MoE
        self._non_expert_tier = None  # S14 P: filled below for MoE, after the arena
        self._layer_from_cache = {}  # records whether each layer's last load was a cache hit
        self._expert_vram_cache = None  # initialized below for MoE (Fix #7)
        self._elastic_tier = None  # S35-E: built at the end of the load, if there is reserve to lend
        # Expert usage histogram (measurement only, ships dark). Default None
        # so the attribute always exists, on every load path (dense, CPU, or
        # no VRAM cache) — the hook's getattr must never be the only guard.
        self._expert_usage = None
        if self.running_device.startswith("cuda") and self.is_moe:
            # Hard-block guard (Task 5 follow-up) — must fire before any MoE
            # cache/executor/prefetch object is created. See
            # check_lookahead_flag_safe() docstring for the full rationale.
            check_lookahead_flag_safe()
            # Capture the flag decision ONCE, here, right after the guard above
            # raises if VAAYU_LOOKAHEAD=1 — so this is always False on this path
            # today. Read from this captured value at forward time (moe_patch.py),
            # never re-read os.environ live, so mutating the env var AFTER init
            # can't re-arm the known-corrupting Phase B prefetch path (final
            # whole-branch review finding: closes a guard-bypass window).
            self._lookahead_enabled = os.environ.get("VAAYU_LOOKAHEAD") == "1"
            # Diagnostic only (Task 3 GIL-contention investigation, not shipped
            # behavior): when set, logs wall-clock start/end timestamps around
            # the prefill stager's per-layer reads and the consumer's per-layer
            # wait/compute, so real overlap can be measured directly instead of
            # via a ptrace-based profiler (py-spy corrupts this process's
            # io_uring state — see io_uring_cqe_overflow_bug memory).
            self._overlap_trace = os.environ.get("VAAYU_OVERLAP_TRACE") == "1"
            from .persist.expert_cache import ExpertRAMCache, ExpertVRAMCache, LRUTensorCache, SlabArena
            from .moe_patch import detect_moe_blocks, dispatches_whole_layer, patch_moe_blocks
            from .persist.loader_strategy import EXL3LoaderStrategy
            import psutil as _psutil

            # Detect the expert layout BEFORE sizing caches: which layouts can use
            # the pinned slab arena and which consume the prefill stager are two
            # separate questions (see the predicates below), and the arena is
            # allocated below — before patch_moe_blocks() would otherwise reveal
            # the layout. Detection is reused by patch_moe_blocks so the module
            # tree is walked exactly once.
            if getattr(self, "_detected_moe_blocks", None) is None:
                self._detected_moe_blocks = detect_moe_blocks(self.model)
            _styles_detected = [b.expert_style for b in self._detected_moe_blocks]
            _is_exl3 = isinstance(self.loader_strategy, EXL3LoaderStrategy)
            # Independent capabilities — see the two predicates' docstrings.
            # The module-list layout reads the arena but does not consume staged
            # layers, a combination the previous single gate could not express.
            self._moe_slab_capable = moe_supports_slab_arena(_styles_detected, _is_exl3, cuda=str(self.running_device).startswith("cuda"))
            # 47-m5: the style predicate above cannot see this. A fused-3D
            # checkpoint's style is legitimately "fused", so it answers yes --
            # but dispatch then installs _make_whole_layer_sparse_forward, which
            # takes no expert_cache and reads neither cache, and the arena is
            # pinned, unswappable RAM nothing ever touches. ALL, not ANY: a mixed
            # model's other blocks do read the arena, so it is only skipped when
            # every block dispatches whole-layer.
            # S8: a fused-3D block whose kernel provably reads only the routed
            # experts' rows takes ROUTED delivery, which reads the arena like any
            # per-expert forward. The proof runs here -- before the arena decision,
            # and before patch_moe_blocks, because it drives each block's own,
            # still-unpatched forward on one real layer. CUDA only: the kernels that
            # route inside a fused tensor are GPU kernels.
            from .routed_fused3d import run_routed_self_checks, routed_delivery_enabled
            self._routed_fused3d_ok = {}
            if str(self.running_device).startswith("cuda"):
                self._routed_fused3d_ok = run_routed_self_checks(
                    self, self._detected_moe_blocks, self._expert_offset_index,
                    checkpoint_path=str(self.checkpoint_path),
                    device=self.running_device, dtype=self.running_dtype,
                    hidden_size=int(self.config.hidden_size),
                    top_k=int(self.moe_top_k))
            self._moe_whole_layer_only = bool(self._detected_moe_blocks) and all(
                dispatches_whole_layer(b, self._expert_offset_index)
                and not routed_delivery_enabled(b, self._expert_offset_index, self)
                for b in self._detected_moe_blocks)
            if self._moe_whole_layer_only:
                self._moe_slab_capable = False
            self._moe_stager_capable = moe_supports_prefill_stager(_styles_detected, _is_exl3)

            _mem = _psutil.virtual_memory()
            _eff_avail = effective_available_bytes()   # cgroup-aware budget basis
            # RAM arbitration ledger (diagnostic): what is already resident before
            # any expert/prefix cache allocates. On a constrained box this load-time
            # footprint — model non-expert weights, pinned layers, checkpoint
            # buffers, CUDA/PyTorch host context — is what squeezes every cache that
            # sizes itself from "free RAM at my construction point" afterward.
            _snap = ram_snapshot()
            print(f"[Vaayu-RAM] ledger @ cache-sizing: avail={_snap['available'] / 1e9:.2f}GB "
                  f"rss={_snap['rss'] / 1e9:.2f}GB priv_dirty={_snap['private_dirty'] / 1e9:.2f}GB "
                  f"shared_clean={_snap['shared_clean'] / 1e9:.2f}GB swap={_snap['swap'] / 1e9:.2f}GB")

            _geo = self._moe_geometry
            # Ceiling DERIVED, not asserted: the expert arena is pinned before
            # compute_prefix_cache_budget measures what is left, so room for the
            # sessions we intend to guarantee is subtracted first. Measured
            # 2026-08-16 on Qwen3-235B: raising the stale 8.5 GiB literal took
            # the warm wall 36.6 -> 27.3 s with prefix reuse unchanged at 83 %.
            try:
                # The model's OWN KV cost per token (the figure the VRAM plan
                # charges since S15 L-b), not the config formula inlined here
                # before S34: a model whose cache is not a per-layer K/V stack
                # overrides it, and the formula priced one such prefix session at
                # 13x its real size. Unchanged for every model that does not.
                # S35: POOLED entries are full length even where the live cache
                # stores a layer at window length, so this asks the pooled figure.
                _kv_tok = int(self.pooled_kv_bytes_per_token())
            except Exception:
                _kv_tok = 0        # D3: a sizing helper must not become the crash
            _prefix_on = bool(getattr(self, "enable_prefix_cache", False))
            _ceiling = derive_expert_ceiling(
                available_bytes=_eff_avail,
                prefix_sessions=self.prefix_sessions,
                kv_bytes_per_token=_kv_tok,
                max_seq_len=self.max_seq_len or 0,
                prefix_enabled=_prefix_on)
            print(f"[Vaayu-MoE] Expert cache ceiling {_ceiling / 1e9:.2f} GB "
                  f"(derived: available {_eff_avail / 1e9:.2f} GB "
                  f"[host {_mem.available / 1e9:.2f} GB], reserving "
                  f"{self.prefix_sessions if _prefix_on else 0} prefix session(s) of "
                  f"{(_kv_tok * (self.max_seq_len or 0)) / 1e9:.2f} GB each)")
            _expert_budget, _ne_budget, _max_per_layer = compute_expert_budget(
                available_bytes=_eff_avail,
                working_set_bytes=_geo["working_set_bytes"],
                num_moe_layers=_geo["num_moe_layers"],
                expert_bytes=_geo["expert_bytes"],
                moe_top_k=_geo["top_k"],
                moe_num_experts=_geo["num_experts"],
                ceiling_bytes=_ceiling,
            )
            self._non_expert_tensor_cache = LRUTensorCache(_ne_budget)
            print(f"[Vaayu-Cache] Non-expert tensor cache: {_ne_budget / 1e9:.1f} GB budget")
            # Pinned slab arena (zero-clone expert path): the whole cache budget
            # preallocated as fixed slabs sized to the model's largest expert
            # span (derived from the offset index — CLAUDE.md §5). +pool_size
            # extra slabs so in-flight loader threads never starve while the
            # cache is full. Pinned memory is unswappable — footprint equals
            # the budget the cache occupied anyway, but WARN for visibility.
            from .persist.safetensor_model_persister import compute_slab_bytes
            self._expert_slab_arena = None
            _tier_n_uncapped = _tier_n_capped = 0     # S14 P: the row-40 cap's refused slabs
            if not self._moe_slab_capable:
                # This layout's forward never reads the arena — it populates the
                # cache via ExpertRAMCache.put() (clone path). Allocating anyway
                # would pin a second full copy of the expert budget that nothing
                # reads. Skip compute_slab_bytes too: it rescans the whole offset
                # index for a number no one will use.
                _styles = sorted({b.expert_style for b in self._detected_moe_blocks})
                if self._moe_whole_layer_only:
                    # Nothing is cached at all here -- the whole-layer forward
                    # reads the layer, computes it and releases it inside the
                    # call -- so do not promise a clone path that never runs.
                    print(f"[Vaayu-MoE] Expert slab arena: SKIPPED — every MoE "
                          f"block streams its layer WHOLE ({len(self._detected_moe_blocks)} "
                          f"blocks, layout {_styles}), and that forward reads neither "
                          f"the expert RAM cache nor the VRAM one. Freed ~"
                          f"{_expert_budget / 1e9:.1f} GB of pinned RAM; experts are "
                          f"not cached at all on this path.")
                else:
                    print(f"[Vaayu-MoE] Expert slab arena: SKIPPED — expert layout "
                          f"{_styles or ['none detected']} on {self.running_device} "
                          f"does not read the pinned "
                          f"slab arena. Freed ~{_expert_budget / 1e9:.1f} GB of pinned "
                          f"RAM; experts are cached via the clone path instead.")
                _slab_bytes = 0
            else:
                _slab_bytes = compute_slab_bytes(self._expert_offset_index)
            _pin = torch.cuda.is_available()
            _staging_n = 0                      # S1-L1 prefill staging (armed below)
            _staged = 0
            if _slab_bytes > 0:
                # The pow2 clamp existed only because the backing store was ONE
                # pinned allocation, which the caching host allocator charges at
                # the next power of two. The arena is now several exact-pow2
                # chunks, each charged exactly, so there is nothing to clamp
                # away: take the full unclamped count (Plan L; measured
                # 2026-08-07, 9.14GB charged vs 17.18GB for one tensor, every
                # slab kept, H2D unchanged).
                # S1-L1: prefill stages its experts in slabs of their own, on TOP
                # of the loader's landing zone, so neither the cache's budget nor
                # the in-flight reserve pays for them. Derived from the loader width
                # and this box's pinned-RAM allowance, never from the model.
                _staging_n = prefill_staging_slabs(get_expert_pool_size(), _slab_bytes)
                _withheld = get_expert_pool_size() + _staging_n
                _n_slabs = unclamped_slab_count(
                    _expert_budget, _slab_bytes, _withheld)
                # Row 40: a model whose experts total less than the budget must not
                # pin RAM no expert can fill. The cache budget follows automatically
                # (the trim below charges the cache only for the arena's share).
                _n_indexed = count_indexed_experts(self._expert_offset_index)
                _n_capped = cap_slabs_at_indexed_experts(
                    _n_slabs, _n_indexed, _withheld)
                _tier_n_uncapped, _tier_n_capped = _n_slabs, _n_capped
                if _n_capped < _n_slabs:
                    print(f"[Vaayu-MoE] Expert slab arena capped {_n_slabs} -> "
                          f"{_n_capped} slabs: the model indexes only {_n_indexed} "
                          f"experts (+{_withheld} in-flight/staging); the budget's "
                          f"surplus would be pinned RAM no expert can fill (row 40).")
                    _n_slabs = _n_capped
                try:
                    self._expert_slab_arena = SlabArena(_n_slabs, _slab_bytes, pin=_pin)
                except RuntimeError as _slab_err:
                    print(f"[Vaayu-MoE] WARNING: pinned slab alloc failed ({_slab_err}); "
                          f"retrying pageable (H2D will be slower)")
                    try:
                        self._expert_slab_arena = SlabArena(_n_slabs, _slab_bytes, pin=False)
                    except RuntimeError as _pageable_err:
                        # Was silent (H5.5): the arena fell through to None with
                        # nothing printed, so a box with no slab arena at all
                        # looked identical to a healthy one until decode crawled.
                        # Same helper the rejected-degraded path below already
                        # uses -- this is the other way into the same state.
                        self._expert_slab_arena = None
                        print(slab_arena_exhausted_warning(_pageable_err))
                # A chunked arena keeps what it secured when a later chunk fails
                # (E5). Keep the degraded arena only while its cache share still
                # covers the working set; otherwise drop it and retry pageable,
                # which trades bandwidth for capacity rather than thrashing. A
                # degraded arena that is ALREADY pageable has nothing to trade --
                # degraded_arena_decision keeps it unconditionally in that case.
                _arena = self._expert_slab_arena
                if _arena is not None and _arena.n_slabs < _arena.requested_n_slabs:
                    _kept, _why = degraded_arena_decision(
                        _arena.n_slabs, _arena.requested_n_slabs, _slab_bytes,
                        _withheld, _geo["working_set_bytes"], _arena.pin)
                    print(f"[Vaayu-MoE] WARNING: slab arena allocated only "
                          f"{_arena.n_slabs} of {_arena.requested_n_slabs} slabs "
                          f"({_arena.n_slabs * _slab_bytes / 1e9:.2f} of "
                          f"{_arena.requested_n_slabs * _slab_bytes / 1e9:.2f}GB) — {_why}")
                    if not _kept:
                        self._expert_slab_arena = None
                        try:
                            self._expert_slab_arena = SlabArena(
                                _n_slabs, _slab_bytes, pin=False)
                        except RuntimeError as _pageable_err:
                            self._expert_slab_arena = None
                            print(slab_arena_exhausted_warning(_pageable_err))
                if self._expert_slab_arena is not None:
                    _arena = self._expert_slab_arena
                    _chunk_note = ""
                    if _arena.n_slabs < _arena.requested_n_slabs:
                        _chunk_note = (f" — DEGRADED: {_arena.n_slabs} of "
                                       f"{_arena.requested_n_slabs} slabs allocated")
                    print(f"[Vaayu-MoE] Expert slab arena: {_arena.n_slabs} x "
                          f"{_slab_bytes / 1e6:.1f}MB in {_arena.chunk_count} "
                          f"power-of-two chunks "
                          f"({'pinned' if _arena.pin else 'pageable'}, "
                          f"{_arena.charged_bytes / 1e9:.2f}GB "
                          f"charged for {_arena.n_slabs * _slab_bytes / 1e9:.2f}GB "
                          f"of slabs){_chunk_note}")
                    _snap = ram_snapshot()
                    print(f"[Vaayu-RAM] ledger @ post-arena: avail={_snap['available'] / 1e9:.2f}GB "
                          f"rss={_snap['rss'] / 1e9:.2f}GB priv_dirty={_snap['private_dirty'] / 1e9:.2f}GB "
                          f"shared_clean={_snap['shared_clean'] / 1e9:.2f}GB swap={_snap['swap'] / 1e9:.2f}GB")
            if self._expert_slab_arena is not None:
                # Arm prefill staging BEFORE the cache is built and budgeted: a
                # reserved slab leaves the arena's free list, so the cache must be
                # charged for what is actually left (S1-L1).
                _staged = self._expert_slab_arena.reserve_staging(_staging_n)
                if _staged:
                    print(f"[Vaayu-MoE] Prefill expert staging: {_staged} x "
                          f"{self._expert_slab_arena.slab_bytes / 1e6:.1f}MB "
                          f"{'pinned' if self._expert_slab_arena.pin else 'pageable'} "
                          f"slabs reserved ("
                          f"{_staged * self._expert_slab_arena.slab_bytes / 1e6:.0f}MB) "
                          f"— prefill uploads leave page-locked memory instead of "
                          f"pageable clones")
                elif _staging_n:
                    # Never silent: without a staging slab prefill keeps the pageable
                    # clone path, which costs 67-89 us of host stall per expert load.
                    print(f"[Vaayu-MoE] WARNING: prefill expert staging DISABLED — "
                          f"asked for {_staging_n} slabs, the arena had none free. "
                          f"Prefill uploads stay pageable and synchronous.")
                _pre = min(_expert_budget, cache_budget_for_arena(
                    self._expert_slab_arena.n_slabs,
                    self._expert_slab_arena.slab_bytes,
                    get_expert_pool_size() + _staged))
                _reserve = stager_reserve_slabs(
                    stager_capable=getattr(self, "_moe_stager_capable", False),
                    budget_bytes=_pre,
                    slab_bytes=self._expert_slab_arena.slab_bytes,
                    geometry=self._moe_geometry)
                if _reserve > 0:
                    _g = self._moe_geometry
                    _sb = self._expert_slab_arena.slab_bytes
                    print(f"[Vaayu-MoE] Prefill stager reserve: {_reserve} x "
                          f"{_sb / 1e6:.1f}MB slabs ({_reserve * _sb / 1e9:.2f}GB) "
                          f"withheld from the expert RAM cache so the stager stays "
                          f"on pinned slabs (depth {compute_stage_depth(_pre, _g)}, "
                          f"{_g['num_experts']} experts/layer, "
                          f"{(_pre // _sb) // max(1, _g['num_moe_layers'])} "
                          f"resident/layer at full budget)")
                _arena_bytes = cache_budget_for_arena(
                    self._expert_slab_arena.n_slabs,
                    self._expert_slab_arena.slab_bytes,
                    get_expert_pool_size() + _staged + _reserve)
                if _arena_bytes < _expert_budget:
                    # The trim fires whenever the arena's CACHE share is smaller
                    # than the requested budget — which includes the unclamped
                    # case, where the staging addend alone accounts for the gap.
                    # Do not call the arena "clamped" here: it often is not.
                    print(f"[Vaayu-MoE] Expert RAM cache budget trimmed "
                          f"{_expert_budget / 1e9:.2f} -> {_arena_bytes / 1e9:.2f} GB "
                          f"to match the slab arena's cache share (the arena, not "
                          f"the budget, is what binds)")
                    _expert_budget = _arena_bytes
                if _expert_budget <= 0:
                    # A real hardware limit, not a bug to hide (CLAUDE.md §5).
                    # put_slab handles a 0 budget safely, so the failure is
                    # silent otherwise: every expert streams from disk per token.
                    print(f"[Vaayu-MoE] WARNING: Expert RAM cache DISABLED — the "
                          f"{self._expert_slab_arena.n_slabs}-slab arena has nothing "
                          f"beyond the {get_expert_pool_size()} in-flight staging slabs "
                          f"the loader must keep free and the {_staged} reserved for "
                          f"prefill staging and the {_reserve} withheld as the "
                          f"stager reserve, so the cache gets 0 bytes. Every "
                          f"expert streams from disk on every token; expect very slow "
                          f"decode (a real hardware limit on this box, not a bug).")
            self._expert_cache = ExpertRAMCache(
                _expert_budget, max_per_layer=_max_per_layer,
                arena=self._expert_slab_arena,
            )
            # S14 P: RAM the arena cannot use -- the row-40 cap's refused slabs, or
            # the whole budget when every block streams whole -- funds a fixed
            # pinned tier for the non-expert weights that stream every token. 0
            # where the arena binds: those models stream exactly as before.
            from .non_expert_tier import tier_budget
            self._fill_non_expert_tier(tier_budget(
                n_slabs_uncapped=_tier_n_uncapped, n_slabs_capped=_tier_n_capped,
                slab_bytes=_slab_bytes,
                arena_skipped_whole_layer=bool(getattr(self, "_moe_whole_layer_only", False)),
                expert_budget=_expert_budget))

            # Fix #9 (REPORT §2.4): a verify pass routes (draft_tokens+1) positions
            # at once — per-layer unique experts ≈ positions × top_k, so the working
            # set is ~Nx the single-token one. When that cannot fit the expert cache,
            # speculation guarantees thrash and is ~I/O-neutral per accepted token.
            # Warn with the derived numbers and disable — loudly, never silently.
            # S1d: gated on `drafter_model_path` for the same reason as the
            # pre-load check above -- a prompt-lookup proposer's admission is
            # decided from OBSERVED routing by the runtime AdaptiveSpecGate
            # (_build_spec_gate(), built at the start of speculative_generate)
            # instead of this zero-overlap worst case.
            if (self.speculator is not None and self.is_moe and drafter_model_path
                    and getattr(self, '_expert_cache', None) is not None
                    and getattr(self, '_moe_geometry', None) is not None):
                if (not spec_decode_fits(self._moe_geometry, self.draft_tokens,
                                         self._expert_cache.budget_bytes)
                        and os.environ.get("VAAYU_SPEC_FORCE") != "1"):
                    _sws = compute_spec_working_set(self._moe_geometry, self.draft_tokens + 1)
                    print(f"[Vaayu-Spec] WARNING: speculative verify working set "
                          f"{_sws / 1e9:.1f} GB ((draft_tokens={self.draft_tokens}+1) positions × "
                          f"top-{self._moe_geometry['top_k']}) exceeds expert cache budget "
                          f"{self._expert_cache.budget_bytes / 1e9:.1f} GB — speculation would "
                          f"thrash the cache and gains ~nothing per accepted token on this "
                          f"hardware. DISABLING speculative decoding for this MoE model. "
                          f"(Reduce draft_tokens or use a smaller model to re-enable.)")
                    self.speculator = None
                    # Same field the pre-load gate writes: whichever of the two
                    # fires, a reader of env.json or /v1/models gets one answer
                    # in one shape (S1b).
                    _status = getattr(self, "speculative_status", None)
                    if _status is not None:
                        _status["active"] = False
                        _status["refused_because"] = (
                            f"speculative verify working set {_sws / 1e9:.1f} GB "
                            f"((draft_tokens={self.draft_tokens}+1) positions × "
                            f"top-{self._moe_geometry['top_k']}) exceeds the expert "
                            f"cache budget "
                            f"{self._expert_cache.budget_bytes / 1e9:.1f} GB measured "
                            f"after the load")
                    # Hand the drafter's VRAM back to the DRIVER before the
                    # cache is sized below. A plain drop leaves those bytes in
                    # PyTorch's caching-allocator pool, which mem_get_info()
                    # cannot see (the same driver-vs-allocator distinction as
                    # bug 11a, cutting the other way) -- so the expert cache
                    # would silently shrink by the drafter's footprint to hold
                    # memory nothing will ever use.
                    try:
                        import gc
                        gc.collect()
                        torch.cuda.empty_cache()
                    except Exception:
                        pass

            # VRAM-resident expert cache (Fix #7): hot experts skip per-token H2D.
            if torch.cuda.is_available() and str(self.device).startswith("cuda"):
                from .vram_plan import expert_vram_budget_for, warn_tier_lost_to_margin
                _free_vram, _ = torch.cuda.mem_get_info()
                # S42 residency-first: a non-expert transformer layer streams every
                # token (100 % read) and so dominates, per byte, an expert slot it
                # would displace -- UNLESS that displaces a tier still holding one
                # routed working set. Resident any still-streamed non-expert layers
                # here, at the SAME free-VRAM snapshot the tier is sized from, so the
                # thrash gate sees the tier's real size and the budget below shrinks
                # by exactly what this pins.
                _free_vram = self._resident_streamed_nonexpert_layers(_free_vram)
                _vram_budget = expert_vram_budget_for(
                    self._vram_plan, _free_vram,
                    margin_bytes=self._expert_tier_margin_bytes)
                if _vram_budget >= self._moe_geometry["expert_bytes"]:
                    self._expert_vram_cache = ExpertVRAMCache(
                        _vram_budget,
                        track_evicted_keys=bool(getattr(self, "enable_expert_usage", False)),
                    )
                    # D2: the REAL post-pinning ceiling, remembered so each
                    # request's boundary re-base sizes against the PLAN, never
                    # against the budget a previous request left behind.
                    self._expert_tier_planned_budget = _vram_budget
                    print(f"[Vaayu-MoE] Expert VRAM cache: {_vram_budget / 1e9:.1f} GB "
                          f"(~{int(_vram_budget // max(1, self._moe_geometry['expert_bytes']))} "
                          f"experts resident on GPU)")
                elif (_margin_msg := warn_tier_lost_to_margin(
                        budget_bytes=_vram_budget,
                        expert_bytes=self._moe_geometry["expert_bytes"],
                        margin_bytes=self._expert_tier_margin_bytes)) is not None:
                    print(_margin_msg)
                else:
                    print(f"[Vaayu-MoE] WARNING: Expert VRAM cache disabled — free VRAM "
                          f"{_free_vram/1e9:.2f}GB leaves {_vram_budget/1e9:.2f}GB after the "
                          f"{self._vram_plan.reserve_bytes/1e9:.2f}GB reserve and the "
                          f"{self._expert_tier_margin_bytes/1e9:.2f}GB tier margin, under one "
                          f"{self._moe_geometry['expert_bytes']/1e6:.1f}MB expert. Every expert "
                          f"streams per token; expect very slow decode (a real hardware limit, "
                          f"not a bug).")

            # Expert usage histogram (measurement only, ships dark). Rows are
            # indexed by the model's own layer_idx; both dimensions derived (§5).
            if getattr(self, "enable_expert_usage", False) and self.is_moe:
                from vaayu.expert_usage import ExpertUsageTracker
                self._expert_usage = ExpertUsageTracker(
                    n_rows=int(self.config.num_hidden_layers),
                    n_experts=int(self._moe_geometry["num_experts"]),
                    device=self.running_device,
                )
                print(f"[Vaayu-Usage] expert usage histogram ON "
                      f"({self.config.num_hidden_layers} rows x "
                      f"{self._moe_geometry['num_experts']} experts)")

            _ws_gb = _geo["working_set_bytes"] / 1e9
            print(f"[Vaayu-MoE] Expert RAM cache: {_expert_budget / 1e9:.1f} GB budget "
                  f"(~{int(_expert_budget // max(1, _geo['expert_bytes']))} expert slots, "
                  f"max {_max_per_layer}/layer, "
                  f"expert={_geo['expert_bytes']/1e6:.1f}MB, working_set={_ws_gb:.2f}GB)")
            if _geo["working_set_bytes"] > _expert_budget:
                print(f"[Vaayu-MoE] WARNING: working set {_ws_gb:.2f}GB exceeds cache "
                      f"budget {_expert_budget/1e9:.2f}GB — decode will thrash. This "
                      f"model is too large for the expert cache on this hardware; "
                      f"expect low hit rate (a real limit, not a bug).")

            # Persistent executor for expert cache-miss loads, created once here instead
            # of per-layer-per-token inside sparse_forward. get_expert_pool_size() is
            # fixed for the model's lifetime (set once during init_model_io), so a
            # pool sized to it behaves identically to the old per-call
            # min(len(misses), get_expert_pool_size()) cap — .map() only dispatches
            # as many tasks as there are misses regardless of pool size.
            self._moe_executor = ThreadPoolExecutor(max_workers=get_expert_pool_size())
            atexit.register(self._moe_executor.shutdown, wait=False)

            # Dedicated executor for lookahead (Phase B) prefetch so predicted
            # next-layer reads can NEVER preempt on-path decode-miss reads on
            # _moe_executor (CR-2). Small: prefetch is opportunistic, not
            # latency-critical. Derived from the expert pool size, capped low.
            self._stager_executor = ThreadPoolExecutor(
                max_workers=max(1, get_expert_pool_size() // 4))
            atexit.register(self._stager_executor.shutdown, wait=False)

            self._moe_blocks = patch_moe_blocks(
                model=self.model,
                expert_cache=self._expert_cache,
                offset_index=self._expert_offset_index,
                checkpoint_path=str(self.checkpoint_path),
                top_k=self.moe_top_k,
                device=self.running_device,
                dtype=self.running_dtype,
                vaayu_ref=self,
                loader_strategy=self.loader_strategy,
                blocks=self._detected_moe_blocks,
            )
            # S7: one-token decode of a fused non-EXL3 pack-quantized block runs two
            # fused kernels per layer instead of ~14 launches per routed expert. CUDA +
            # triton only; checked against the stock loop on one real expert, at load.
            from .packed_expert_kernels import install_packed_expert_kernels
            install_packed_expert_kernels(self)
            # Lookahead predictor (Task 12): O(1) next-block lookup by layer idx.
            self._moe_block_by_idx = {b.layer_idx: b for b in self._moe_blocks}
            self._lookahead_state = {"hits": 0, "total": 0}
            # Cache-aware routing (advanced-opt #4). Default 0.0 => feature OFF
            # (output byte-identical to plain routing). >0 biases top-k toward
            # resident experts to cut NVMe read volume; enable only after a
            # perplexity A/B (see plan Task 6). Model-agnostic: no geometry here.
            self._cache_bias = float(os.environ.get("VAAYU_CACHE_BIAS", "0.0"))

            # NVMe controller warm-up (Task 7): prime the drive's DRAM cache so
            # token 1 isn't served cold. Fire-and-forget daemon; reads a
            # hardware-sized budget of the first experts' bytes into a throwaway
            # buffer and exits. Disabled with VAAYU_NO_WARMUP=1.
            if (os.environ.get("VAAYU_NO_WARMUP") != "1"
                    and getattr(self, "_expert_offset_index", None) is not None):
                # Hardware constant: NVMe controllers cache on the order of
                # hundreds of MB in on-device DRAM; 512 MB primes it without a
                # meaningful init delay. Property of the drive, not the model.
                _WARMUP_BYTES = 512 * 1024 ** 2
                _warm_ranges = compute_warmup_ranges(
                    self._expert_offset_index, str(self.checkpoint_path), _WARMUP_BYTES)

                def _nvme_warmup():
                    _scratch = bytearray(8 * 1024 ** 2)  # reused per read, discarded
                    _view = memoryview(_scratch)
                    for _shard, _off, _len in _warm_ranges:
                        try:
                            _fd = os.open(_shard, os.O_RDONLY)
                            try:
                                _remaining = _len
                                _pos = _off
                                while _remaining > 0:
                                    _chunk = min(_remaining, len(_scratch))
                                    _n = os.preadv(_fd, [_view[:_chunk]], _pos)
                                    if _n <= 0:
                                        break
                                    _remaining -= _n
                                    _pos += _n
                            finally:
                                os.close(_fd)
                        except OSError:
                            continue  # warm-up is best-effort; never fail init
                    print("[Vaayu-IO] NVMe warm-up complete")

                import threading as _thr
                _thr.Thread(target=_nvme_warmup, daemon=True).start()

            print(f"[Vaayu-MoE] {len(self._moe_blocks)} MoE blocks patched for sparse streaming")

            # S18: the routed fused-3D buffers patch_moe_blocks just allocated came
            # out of the bytes the VRAM tier was sized on. Charge them, before the
            # tier's layer range is derived from its budget below. A no-op for a
            # model with no routed buffer.
            from .routed_fused3d import charge_routed_buffers_to_vram_tier
            charge_routed_buffers_to_vram_tier(self, self._moe_geometry["expert_bytes"])

            # Fix #7 follow-up: when the VRAM budget can't hold one token's
            # full working set, an unrestricted LRU deterministically hits 0%
            # (single-token self-eviction). Restrict to a layer prefix that
            # fits; WARN honestly (CLAUDE.md §5: warn, don't silently degrade).
            self._vram_cacheable_layers = None
            if self._expert_vram_cache is not None and self._moe_blocks:
                _moe_ids = [b.layer_idx for b in self._moe_blocks]
                self._vram_cacheable_layers = compute_vram_layer_range(
                    self._expert_vram_cache.budget_bytes, self._moe_geometry, _moe_ids)
                if self._vram_cacheable_layers is not None:
                    print(f"[Vaayu-MoE] WARNING: VRAM cache budget "
                          f"{self._expert_vram_cache.budget_bytes / 1e9:.1f}GB < per-token "
                          f"working set {self._moe_geometry['working_set_bytes'] / 1e9:.1f}GB — "
                          f"an unrestricted LRU would hit 0% (self-eviction). Restricting "
                          f"VRAM cache to the first {len(self._vram_cacheable_layers)}/"
                          f"{len(_moe_ids)} MoE layers (partial caching).")
        elif self.is_moe:
            print("[Vaayu-MoE] MoE model on non-CUDA device — expert-aware streaming disabled, "
                  "falling back to full-layer loading")
            if getattr(self, "enable_expert_usage", False):
                print("[Vaayu-Usage] WARNING: enable_expert_usage is set but no tracker will be "
                      "built — no VRAM expert cache exists on this device, so there would be "
                      "nothing to join eviction data against.")

        # Dense-only (Task 7 re-scope): MoE now gets the expert-range-scoped
        # warm-up above (~:938); this whole-layer version stays for dense so
        # dense keeps a working (if cruder) warm-up path, per CLAUDE.md §0
        # (dense must keep working; dense perf optimization itself is a
        # deferred future target, not in scope here). Same VAAYU_NO_WARMUP
        # flag as the new mechanism so exactly one warm-up path is active per
        # model type and the flag disables warm-up uniformly.
        if (device.startswith("cuda") and not self.is_moe
                and os.environ.get("VAAYU_NO_WARMUP") != "1"):
            self._warmup_nvme()

        # Cross-turn KV prefix cache (A1). Default off -> byte-identical to
        # today. RAM-backed pool sized from free system memory (hardware).
        # Model-agnostic: applies to MoE and dense alike, so it lives here,
        # after both branches converge, not inside the is_moe block above.
        # Whether it CAN run was decided before cache sizing
        # (_refuse_unsupported_prefix_cache), so the expert ceiling does not
        # reserve RAM for a pool that is never built.
        self._prefix_cache = None
        if getattr(self, "enable_prefix_cache", False):
            _free_ram = effective_available_bytes()
            _pc_budget = compute_prefix_cache_budget(_free_ram)
            self._prefix_cache = self._build_prefix_store(_pc_budget)
            print(f"[Vaayu] cross-turn prefix cache ENABLED: "
                  f"{_pc_budget / 1e9:.2f} GB budget "
                  f"(free RAM {_free_ram / 1e9:.2f} GB - "
                  f"{_PREFIX_CACHE_RAM_RESERVE / 1e9:.2f} GB reserve)")
            if _pc_budget == 0:
                # Budget 0 does NOT disable the cache: store()'s eviction loop
                # keeps at least one entry regardless of budget
                # (`while current_bytes > budget and len(pool) > 1`), so a SINGLE
                # session's cross-turn reuse still works — measured 108s -> 10s
                # TTFT on a 2000-token shared prefix. What a 0 budget costs is
                # CONCURRENCY: the pool degrades to one resident session, so under
                # parallel fan-out (CLAUDE.md §0, multiple session_ids) every
                # concurrent stream but the most recent is evicted. Anything that
                # claims RAM before this point (notably the pinned expert slab
                # arena) shrinks the budget. Warn, don't hide (CLAUDE.md §5).
                print("[Vaayu] WARNING: prefix cache budget is 0 GB — single-session "
                      "reuse still works, but concurrent sessions (parallel fan-out) "
                      "collapse to one resident entry. Free RAM here is below the reserve.")
            else:
                try:
                    _entry = prefix_pool_entry_bytes(self)
                except Exception:
                    _entry = 0     # D3: a sizing helper must not become the crash
                _floor_msg = prefix_floor_warning(
                    _pc_budget, _entry,
                    getattr(self, "prefix_compress", None) is not None)
                if _floor_msg:
                    print(_floor_msg)

        # --- KV disk persistence tier (Subsystem A; ships dark) ---
        self._kv_writer = None
        if getattr(self, "enable_kv_persist", False) and self._prefix_cache is None:
            print("[KV] enable_kv_persist=True ignored: enable_prefix_cache is False")
        elif (getattr(self, "enable_kv_persist", False)
                and getattr(self, "_cache_holds_recurrent_state", False)):
            print("[KV] enable_kv_persist=True ignored: this model has recurrent "
                  "(linear-attention) layers and an on-disk record holds K/V only, "
                  "so a restored turn would run against a state that never saw the "
                  "persisted tokens. The in-RAM prefix cache still works (42-B).")
        elif (getattr(self, "enable_kv_persist", False)
                and getattr(self, "_cache_is_one_length", False)):
            print("[KV] enable_kv_persist=True ignored: this model's KV cache is "
                  "servable at one length only and is not the per-token K/V layout "
                  "an on-disk record holds. The in-RAM prefix cache still works.")
        elif (getattr(self, "enable_kv_persist", False)
                and getattr(self, "_cache_is_windowed", False)):
            print("[KV] enable_kv_persist=True ignored: this model's KV cache stores its "
                  "windowed attention layers at window length (S35), and the on-disk "
                  "writer reads every position off the live cache. The in-RAM prefix "
                  "cache still works.")
        elif getattr(self, "enable_kv_persist", False):
            import shutil
            from .kv_persist import DiskWriter, KvDiskLoader
            persist_dir = getattr(self, "kv_persist_dir", None) or os.path.join(
                os.path.expanduser("~/.cache/vaayu"), "kv")
            os.makedirs(persist_dir, exist_ok=True)
            free = shutil.disk_usage(persist_dir).free
            self._kv_writer = DiskWriter(
                persist_dir, budget_bytes=free // 2,
                sync=getattr(self, "kv_persist_sync", False))
            atexit.register(self._kv_writer.close)
            KvDiskLoader(persist_dir).load_all(
                self._prefix_cache, self.config, self._prefix_cache.budget_bytes,
                writer=self._kv_writer)

        # RAM arbitration ledger (diagnostic), bracketing close: same categorized
        # snapshot as @ cache-sizing / @ post-arena, taken once model construction
        # (including the prefix cache, whether enabled or not) is complete.
        _snap = ram_snapshot()
        print(f"[Vaayu-RAM] ledger @ post-load: avail={_snap['available'] / 1e9:.2f}GB "
              f"rss={_snap['rss'] / 1e9:.2f}GB priv_dirty={_snap['private_dirty'] / 1e9:.2f}GB "
              f"shared_clean={_snap['shared_clean'] / 1e9:.2f}GB swap={_snap['swap'] / 1e9:.2f}GB")
        self._resolve_decode_top_k_auto()

        # S12: replay each resident decoder layer's static one-token decode work as
        # CUDA graphs -- the N=1 token is host-bound. CUDA only; captures nothing here
        # (the first eligible decode tokens do). No knob: self-checked, refuses loudly.
        # The KV spill cache subclass must EXIST before the seams are installed:
        # _install_seams wraps only the FP8DynamicCache subclasses defined when it runs
        # (decode_graphs.py `_install_seams`), and begin_forward replays only a cache
        # whose update carries the seam. Unconditional: the import is cheap.
        from .kv_spill.cache import SpillKVCache  # noqa: F401
        from .decode_graphs import install_decode_graphs
        self._decode_graphs = install_decode_graphs(self)

        # S35-E: lend the part of the VRAM reserve the running request cannot use to
        # the expert VRAM tier. Last, because it takes the tier's budget as it stands
        # after every load-time charge, and needs to know whether decode graphs are in.
        # None -- and silent -- on every load whose reserve is the base floor.
        self._elastic_tier = self._build_elastic_tier()

    def _build_elastic_tier(self):
        """The load's ElasticTier (vaayu/elastic_tier.py), or None: no CUDA, no VRAM
        expert tier, nothing to lend, or a load that is refused the lend (decode
        graphs installed, a speculator loaded, a KV cache preallocated at
        max_seq_len). No knob -- every input is derived."""
        tier = getattr(self, "_expert_vram_cache", None)
        plan = getattr(self, "_vram_plan", None)
        shape = getattr(self, "_vram_shape", None)
        if (tier is None or plan is None or shape is None
                or not torch.cuda.is_available()
                or not str(self.device).startswith("cuda")):
            elastic_tier = None
        else:
            from .elastic_tier import build_elastic_tier
            elastic_tier = build_elastic_tier(
                tier=tier, plan=plan, shape=shape, base_floor=_VRAM_RESERVE_FLOOR_BYTES,
                expert_bytes=self._moe_geometry["expert_bytes"],
                decode_graphs=getattr(self, "_decode_graphs", None) is not None,
                speculator=getattr(self, "speculator", None) is not None,
                kv_preallocated=self.kv_cache_preallocated(),
                driver_free=lambda: torch.cuda.mem_get_info()[0],
                empty_cache=torch.cuda.empty_cache,
                allocated=torch.cuda.memory_allocated,
                on_budget=lambda budget: set_tier_layer_range(self, budget),
                prefill_chunk_size=self.prefill_chunk_size)
        # S50 stage 3: the plan left a windowed + score-materializing load's context to
        # derive larger, on the premise that an elastic tier would lend the raised
        # reserve back for shorter requests. If none was built -- the one theoretical
        # elastic-ineligible windowed load (a speculator, or a KV cache preallocated at
        # max_seq_len) -- the reserve sits unlent and the tier is stuck at its small
        # static base, so say so loudly rather than degrade silently (CLAUDE.md §5).
        if getattr(self, "_stage3_context_raised", False) and elastic_tier is None:
            print(f"[Vaayu-VRAM] WARNING: context was derived to {self.max_seq_len} tokens "
                  f"for a windowed load expecting an elastic expert tier, but no elastic "
                  f"tier was built, so the expert VRAM tier stays at its small static base "
                  f"and short-context decode is slower. Set MAX_SEQ_LEN to cap the context.")
        return elastic_tier

    # if derived class needs to create generation config differently, like Mistrial, this function can be overridden
    def get_generation_config(self):
        # protective on generation config

        try:
            return GenerationConfig.from_pretrained(self.model_local_path)
        except Exception as e:
            return GenerationConfig()

    # a chance to customize tokenizer
    def get_tokenizer(self, hf_token=None):
        if self._tokenizer_class is not None:
            tok_kwargs = {"use_fast": False, "trust_remote_code": True}
            if hf_token is not None:
                tok_kwargs["token"] = hf_token
            return self._tokenizer_class.from_pretrained(self.model_local_path, **tok_kwargs)
        if hf_token is not None:
            return AutoTokenizer.from_pretrained(self.model_local_path, token=hf_token, trust_remote_code=True)
        return AutoTokenizer.from_pretrained(self.model_local_path, trust_remote_code=True)

    def get_use_better_transformer(self):
        return False

    @staticmethod
    def _apply_transformers_compat_patches():
        """
        Apply in-process shims for trust_remote_code models targeting a newer/different
        transformers API than the installed version. Never touches model files on disk.
        """
        # 1. OutputRecorder: some models import from utils.generic but it lives in
        #    utils.output_capturing in transformers ≥5.6.
        try:
            import transformers.utils.generic as _tf_generic
            if not hasattr(_tf_generic, "OutputRecorder"):
                from transformers.utils.output_capturing import OutputRecorder as _OR
                _tf_generic.OutputRecorder = _OR
        except Exception:
            pass

        # 2. ROPE 'default' type: removed from ROPE_INIT_FUNCTIONS in transformers ≥5.6.
        #    Standard RoPE (no scaling, attention_scaling=1.0).
        try:
            from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
            if "default" not in ROPE_INIT_FUNCTIONS:
                def _rope_default(config, device=None, seq_len=None, layer_type=None, **_kw):
                    # Must honour partial rotary — see compute_rope_inv_freq.
                    return compute_rope_inv_freq(config, device), 1.0
                ROPE_INIT_FUNCTIONS["default"] = _rope_default
        except Exception:
            pass

        # 3. compute_default_rope_parameters: transformers ≥5.6 _init_weights calls this on
        #    any RotaryEmbedding with rope_type='default'. Patch PreTrainedModel._init_weights
        #    to inject the method if missing, rather than failing.
        try:
            from transformers.modeling_utils import PreTrainedModel
            import torch as _torch

            _orig_init_weights = PreTrainedModel._init_weights  # plain function in Python 3

            def _patched_init_weights(self_model, module):
                if (
                    "RotaryEmbedding" in type(module).__name__
                    and hasattr(module, "original_inv_freq")
                    and getattr(module, "rope_type", None) == "default"
                    and not hasattr(module, "compute_default_rope_parameters")
                ):
                    def _cdrp(config=None, _m=module):
                        cfg = config if config is not None else _m.config
                        # Must honour partial rotary — see compute_rope_inv_freq.
                        return compute_rope_inv_freq(cfg), 1.0
                    module.compute_default_rope_parameters = _cdrp
                return _orig_init_weights(self_model, module)

            PreTrainedModel._init_weights = _patched_init_weights
        except Exception:
            pass

    def _patch_fp8_quantizer_compat(self, quantization_config):
        """
        Fix FP8 quantizer incompatibilities for models with custom expert containers
        (e.g. MiniMax-M2's MiniMaxM2Experts). Applied in-process before preprocess_model().

        Problem: replace_with_fp8_linear tries to replace the whole experts ModuleList
        with FP8Experts (a batched-weight module). MiniMax-M2's expert structure is
        incompatible with that replacement — both structurally and for Vaayu's per-expert
        weight loading.

        Fix: add "experts" to modules_to_not_convert so the container is preserved.
        Individual nn.Linear inside each expert (w1/w2/w3) are still converted to
        FP8Linear, matching the per-tensor weight_scale_inv keys already on disk.

        Also adds num_experts config alias if missing (some quantizer code accesses
        config.num_experts but MiniMax uses num_local_experts).
        """
        # 1. Preserve expert containers — only replace individual Linear layers inside.
        # We replace the attribute entirely (list() coercion handles tuple/None) rather
        # than appending, to survive both tuple and Pydantic-style config objects.
        try:
            mnc = getattr(quantization_config, "modules_to_not_convert", None)
            if mnc is None:
                quantization_config.modules_to_not_convert = ["experts"]
                print("[Vaayu] FP8 compat: set modules_to_not_convert = ['experts']")
            elif "experts" not in mnc:
                quantization_config.modules_to_not_convert = list(mnc) + ["experts"]
                print(f"[Vaayu] FP8 compat: added 'experts' to modules_to_not_convert → {quantization_config.modules_to_not_convert}")
        except Exception as _e:
            print(f"[Vaayu] FP8 compat: FAILED to update modules_to_not_convert: {_e}")

        # 2. Config alias: some FP8 code accesses config.num_experts; MiniMax uses num_local_experts
        try:
            cfg = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
            if not hasattr(cfg, "num_experts") and hasattr(cfg, "num_local_experts"):
                cfg.num_experts = cfg.num_local_experts
        except Exception:
            pass

        # 3. deep-gemm v1 fails with "Unknown recipe" on some GPUs (e.g. Blackwell) for
        #    certain matrix shapes. Wrap w8a8_fp8_matmul to catch and fall back to Triton.
        self._patch_fp8_deepgemm_fallback()

    def _patch_fp8_deepgemm_fallback(self):
        """
        Patch w8a8_fp8_matmul to catch deep-gemm 'Unknown recipe' RuntimeErrors and
        automatically fall back to the Triton FP8 path. deep-gemm loads successfully on
        SM90+ (passes the capability check) but may have no compiled kernel recipe for
        the model's specific weight tile shapes (seen on Blackwell with deep-gemm v1).
        """
        try:
            import transformers.integrations.finegrained_fp8 as _fp8_mod
            
            # Proactively disable deep-gemm on Blackwell (SM120+) where deep-gemm v1
            # loads successfully but lacks compiled kernel recipes for matrix shapes.
            if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 12:
                print("[Vaayu] FP8 compat: Blackwell GPU detected. Proactively disabling deep-gemm v1 to avoid 'Unknown recipe' crashes.")
                _fp8_mod._deepgemm_available = False
                _fp8_mod.deepgemm_fp8_matmul = None
                return

            _orig_w8a8 = _fp8_mod.w8a8_fp8_matmul

            def _w8a8_with_deepgemm_fallback(A, B, As, Bs, block_size, output_dtype=torch.float32):
                try:
                    return _orig_w8a8(A, B, As, Bs, block_size, output_dtype)
                except RuntimeError as e:
                    if "Unknown recipe" in str(e):
                        print("[Vaayu] deep-gemm 'Unknown recipe' — disabling deep-gemm, retrying with Triton")
                        _fp8_mod._deepgemm_available = False
                        _fp8_mod.deepgemm_fp8_matmul = None
                        return _orig_w8a8(A, B, As, Bs, block_size, output_dtype)
                    raise

            _fp8_mod.w8a8_fp8_matmul = _w8a8_with_deepgemm_fallback
            print("[Vaayu] FP8 compat: patched w8a8_fp8_matmul with deep-gemm 'Unknown recipe' fallback")
        except Exception as e:
            print(f"[Vaayu] FP8 compat: deepgemm fallback patch failed: {e}")

    # Hardware constant, not a model number (CLAUDE.md §5): the flash-attention
    # build this box ships (vllm-flash-attn3) implements the attention-SINK path
    # for Hopper only -- "S aux is currently only supported for Hopper GPUs",
    # raised from the kernel at the first forward, long after the model loaded.
    # Re-test this when the kernel is upgraded; it is the kernel's limit, not the
    # architecture's.
    _FLASH_SINK_CC_MAJOR = 9

    def _flash_refuses_this_model(self, attn_impl: str) -> str | None:
        """Why flash attention cannot run THIS model here, or None if it can.

        Vaayu prefers flash_attention_2 and transformers accepts the request --
        the architecture does support flash -- but acceptance is a check of the
        model class, not of the kernel build in front of it. A model whose
        attention carries sinks (an extra learned logit per head, gpt-oss-20b's
        attention) then loads clean and dies at the first token. Detected off the
        module tree, never from an architecture string.
        """
        if not attn_impl.startswith("flash_attention"):
            return None
        if not any(n.rsplit(".", 1)[-1] == "sinks" for n, _ in self.model.named_parameters()):
            return None
        if not torch.cuda.is_available():
            return None
        cc = torch.cuda.get_device_capability()
        if cc[0] == self._FLASH_SINK_CC_MAJOR:
            return None
        return (f"this model's attention carries sinks and the flash kernel "
                f"supports them on Hopper only (this GPU is sm_{cc[0]}{cc[1]})")

    def init_model(self):
        self._apply_transformers_compat_patches()
        self.model = None
        self._active_attn_impl = None

        if getattr(self, "_forced_attn_impl", None):
            attn_candidates = [self._forced_attn_impl]
        else:
            attn_candidates = []
            try:
                import flash_attn
                attn_candidates.append("flash_attention_2")
            except ImportError:
                pass
            attn_candidates.extend(["sdpa", "eager"])

        if self.get_use_better_transformer() and better_transformer_available:
            try:
                with init_empty_weights():
                    self.model = AutoModelForCausalLM.from_config(
                        self.config, dtype=self.running_dtype, trust_remote_code=True)
                    self.model = BetterTransformer.transform(self.model)
                self._active_attn_impl = "BetterTransformer"
            except Exception:
                del self.model
                clean_memory()
                self.model = None

        if self.model is None:
            _last_exc = None
            for attn_impl in attn_candidates:
                try:
                    with init_empty_weights():
                        # dtype is the one Vaayu will RUN in, not whatever the config
                        # happens to name. `from_config` falls back to `config.dtype`,
                        # which is None for a checkpoint that declares neither `dtype`
                        # nor `torch_dtype` -- gpt-oss-20b is one -- and a None lands on
                        # torch's float32 default. That is not a cosmetic difference:
                        # accelerate's set_module_tensor_to_device casts every injected
                        # tensor to the dtype the skeleton already has, so an fp32
                        # skeleton silently turns Vaayu's bf16 weights back into fp32 --
                        # double the VRAM, uncharged against the pin budget (which is
                        # measured off the file bytes), and flash-attention refuses the
                        # layer outright ("only supports fp16, bf16, and fp8_e4m3").
                        # Every other checkpoint on this box declares bfloat16 and gets
                        # exactly the skeleton it got before.
                        self.model = AutoModelForCausalLM.from_config(
                            self.config, dtype=self.running_dtype,
                            attn_implementation=attn_impl, trust_remote_code=True
                        )
                    _refused = self._flash_refuses_this_model(attn_impl)
                    if _refused:
                        print(f"[Vaayu] attn_impl={attn_impl!r} skipped: {_refused}")
                        del self.model
                        clean_memory()
                        self.model = None
                        continue
                    self._active_attn_impl = attn_impl
                    break
                except Exception as _e:
                    print(f"[Vaayu] attn_impl={attn_impl!r} failed: {_e}")
                    _last_exc = _e
                    if self.model is not None:
                        del self.model
                    clean_memory()
                    self.model = None

        if self.model is None:
            raise RuntimeError(
                "Failed to create model with any attention implementation"
            ) from _last_exc

        print(f"✅ Attention implementation: {self._active_attn_impl}")
        try:
            for mod in self.model.modules():
                if 'Attention' in type(mod).__name__:
                    print(f"   Attention module type: {type(mod).__name__}")
                    break
        except Exception:
            pass

        quantization_config = getattr(self.config, "quantization_config", None)

        if quantization_config is not None:
            quant_method = None
            if isinstance(quantization_config, dict):
                quant_method = quantization_config.get("quant_method")
            else:
                quant_method = getattr(quantization_config, "quant_method", None)
                
            if quant_method == "exl3":
                print("[Vaayu] Skipping AutoHfQuantizer for exl3 (managed by LoaderStrategy)")
            else:
                self.hf_quantizer = AutoHfQuantizer.from_config(quantization_config, pre_quantized=True)
                device_map = self.hf_quantizer.update_device_map(None)
                # FP8 ONLY. The compat below tells the quantizer to leave every
                # `experts` container alone, which is right for replace_with_fp8_linear
                # (it would swap a custom expert container for FP8Experts) and WRONG
                # for any other quantizer that has real work to do inside that
                # container: MXFP4 then never installs its experts module, the model
                # keeps the stock grouped-GEMM forward, the packed weights have no
                # home, and the failure surfaces as a signature mismatch three layers
                # down. Applied unconditionally until 2026-09-21 (A3 task 4).
                if isinstance(self.hf_quantizer, FineGrainedFP8HfQuantizer):
                    self._patch_fp8_quantizer_compat(self.hf_quantizer.quantization_config)
                # MXFP4 preprocess fetches the gpt-oss triton kernels from the HF
                # Hub; point it at the repo-vendored copy so the load works offline.
                if quant_method == "mxfp4":
                    from .offline_kernels import ensure_gpt_oss_kernel_offline
                    ensure_gpt_oss_kernel_offline()
                self.hf_quantizer.preprocess_model(model = self.model, device_map = device_map)

        self.model.eval()
        self.model.tie_weights()

        self._path_remappings = {}
        self.set_layers_from_layer_names()

        # Move buffers to device (not that much GPU memory used)
        for buffer_name, buffer in self.model.named_buffers():
            set_module_tensor_to_device(self.model, buffer_name, self.running_device, value=buffer,
                                        dtype=self.running_dtype)

        if 'rotary_pos_emb' in self.layer_names_dict:
            # for glm keep rotary_pos_emb in gpu
            self.load_rotary_pos_emb_to_device()

        # Row 43: a hybrid model's linear-attention mixers must continue from
        # the state their cache holds across prefill chunks; stock transformers
        # restarts them at every chunk. Zero on every uniform-attention model.
        from .recurrent_state import install_state_continuation
        self._state_continuation_layers = install_state_continuation(self.model)
        if self._state_continuation_layers:
            print(f"[Vaayu] {self._state_continuation_layers} linear-attention "
                  f"mixers continue from cached state across prefill chunks")

        # S3: the same mixers decode through three torch-fallback seams (45
        # launches each per token on Qwen3-Next); put one Triton kernel on each.
        # CUDA + triton only, self-checked on this device; zero elsewhere.
        from .gated_delta_kernels import install_gated_delta_kernels
        fused = install_gated_delta_kernels(self.model, self.running_device, self.running_dtype)
        if any(fused.values()):
            print(f"[Vaayu] fused gated-delta decode kernels on rule={fused['rule']} "
                  f"conv={fused['conv']} norm={fused['norm']} mixers")

    def _apply_missing_buffers(self):
        """Persistent buffers with no checkpoint tensor keep their init values
        silently -- MiniMax-M2.7's EXL3 build routed with a zero bias. Fill them
        from the sidecar scripts/fetch_missing_buffers.py writes; warn about the
        rest. See vaayu/missing_buffers.py."""
        from .missing_buffers import apply_sidecar, missing_persistent_buffers, warn_missing
        missing = missing_persistent_buffers(self.model, self.checkpoint_path, self.layer_names)
        applied = set(apply_sidecar(self.model, self.checkpoint_path, missing))
        warn_missing([n for n in missing if n not in applied])

    def diagnose_attention(self):
        print(f"Configured attention: {self._active_attn_impl}")
        if torch.cuda.is_available():
            print(f"Flash SDP available: {torch.backends.cuda.flash_sdp_enabled()}")
            print(f"Memory-efficient SDP available: {torch.backends.cuda.mem_efficient_sdp_enabled()}")
            print(f"Math SDP available: {torch.backends.cuda.math_sdp_enabled()}")
            print(f"GPU: {torch.cuda.get_device_name()}")
            print(f"Compute capability: {torch.cuda.get_device_capability()}")

    def _resolve_and_map_path(self, target_path):
        import torch
        attr = self.model
        parts = target_path.split(".")
        current_path = ""
        resolved_full_path = ""

        # Attempt standard traversal
        success = True
        for part in parts:
            if hasattr(attr, part):
                attr = getattr(attr, part)
                current_path += ("." if current_path else "") + part
            else:
                success = False
                break
                
        if success:
            return attr

        # If it failed, search the model tree for the final node (e.g. embed_tokens, layers, norm, lm_head)
        target_tail = parts[-1]
        for name, mod in self.model.named_modules():
            if name.endswith(target_tail):
                # Ensure we avoid picking an audio/vision component arbitrarily if language is present
                if "audio" in name or "vision" in name:
                    continue
                # For layers, ensure it's a ModuleList
                if target_tail in ("layers", "blocks") and not isinstance(mod, torch.nn.ModuleList):
                    continue
                
                # Found a replacement! Map it so parameter injection succeeds later
                self._path_remappings[target_path] = name
                return mod
                
        # If absolute failure, return original root (will likely crash later, but preserves legacy fallback)
        return self.model

    def set_layers_from_layer_names(self):
        self.layers = []
        self.layers.append(self._resolve_and_map_path(self.layer_names_dict["embed"]))
        
        layer_list = self._resolve_and_map_path(self.layer_names_dict["layer_prefix"])
        if isinstance(layer_list, (list, tuple, torch.nn.ModuleList)):
            self.layers.extend(list(layer_list))
        else:
            self.layers.append(layer_list)

        self.layers.append(self._resolve_and_map_path(self.layer_names_dict["norm"]))
        self.layers.append(self._resolve_and_map_path(self.layer_names_dict["lm_head"]))

    def load_rotary_pos_emb_to_device(self):
        state_dict = load_layer(self.checkpoint_path, self.layer_names_dict['rotary_pos_emb'])
        self.move_layer_to_device(state_dict)

    def _resolve_decode_top_k_auto(self) -> None:
        """DECODE_TOP_K="auto": apply this checkpoint's cached pick, or measure it
        now. Runs at the end of __init__, once the model is complete; only the
        decode-graph install follows it."""
        if not getattr(self, "_decode_top_k_auto", False):
            return
        from . import decode_top_k_auto
        # Calibration is teacher-forced decode through bare forwards, so it never
        # passes generate()'s keep-awake; give it the same context (row 27, D2).
        with keepawake_for(self):
            self._decode_top_k_status = decode_top_k_auto.resolve(self, self._decode_top_k_budget)
        # Calibration's decode passes are not user traffic, yet the usage histogram
        # recorded them and evicted_keys kept their evictions -- neither store is
        # reset per turn (D3). A failed ladder may have recorded part of a run; a
        # cache hit ran no forward and has nothing to clear.
        if self._decode_top_k_status.get("source") in ("measured", "failed"):
            usage = getattr(self, "_expert_usage", None)
            if usage is not None:
                usage.counts.zero_()
            vram = getattr(self, "_expert_vram_cache", None)
            if vram is not None and vram.evicted_keys is not None:
                vram.evicted_keys.clear()

    def decode_top_k_status(self) -> dict:
        """The active decode expert budget, for /health."""
        return dict(getattr(self, "_decode_top_k_status",
                            {"mode": "off", "value": None, "cost": None, "source": "config"}))

    def _build_moe_geometry(self) -> None:
        """Derive the MoE geometry at the DECODE top_k (row 33 / T2).

        `working_set_bytes` is one decode step by definition, and every expert
        cache budget is derived from it, so a clamped decode k must shrink them
        with it. Prefill is unaffected: it keeps `self.moe_top_k`."""
        self._moe_geometry = None
        if self.is_moe and self._expert_offset_index is not None:
            self._moe_geometry = compute_moe_geometry(
                self._expert_offset_index,
                num_layers=len(self.layers),
                moe_top_k=self._decode_top_k or self.moe_top_k,
                moe_num_experts=self.moe_num_experts,
            )

    # ── MoE detection ────────────────────────────────────────────────────────

    def _detect_moe(self) -> None:
        """Detect Mixture-of-Experts architecture from model config."""
        arch = (getattr(self.config, "architectures", None) or [""])[0]
        # The offset index's field list, not a second one kept here: the two
        # disagreed about `n_routed_experts` and the load went dense, silently (S19 iv).
        from .persist.expert_offset_index import ExpertOffsetIndex
        _count = ExpertOffsetIndex.expert_count_in(self.config)
        self.is_moe = (
            _count is not None
            or "Moe" in arch
            or "MoE" in arch
            or "Mixtral" in arch
        )
        if self.is_moe:
            self.moe_num_experts = _count if _count is not None else 8
            self.moe_top_k = getattr(
                self.config, "num_experts_per_tok",
                getattr(self.config, "top_k", 2)
            )
            _requested = getattr(self, "_requested_decode_top_k", None)
            self._decode_top_k = resolve_decode_top_k(self.moe_top_k, _requested)
            self._decode_top_k_auto = _requested == "auto"
            self._decode_top_k_status = (
                {"mode": "k", "value": self._decode_top_k, "cost": None, "source": "config"}
                if self._decode_top_k < self.moe_top_k else
                {"mode": "off", "value": None, "cost": None, "source": "config"})
            if (isinstance(_requested, int) and not isinstance(_requested, bool)
                    and getattr(self, "_decode_top_k_budget", DEFAULT_DECODE_TOP_K_BUDGET)
                    != DEFAULT_DECODE_TOP_K_BUDGET):
                print('[Vaayu-MoE] note: DECODE_TOP_K_BUDGET only applies to '
                      'DECODE_TOP_K="auto"; ignored for an explicit int')
            print(
                f"[Vaayu] MoE detected: {self.moe_num_experts} experts, "
                f"top-{self.moe_top_k} active per token"
                + (f" (decode clamped to top-{self._decode_top_k})"
                   if self._decode_top_k < self.moe_top_k else "")
            )
            print(
                "[Vaayu] Expert-aware streaming (Phase 3): pending — "
                "currently streams full MoE layer (conservative baseline)"
            )
        else:
            self.moe_num_experts = 0
            self.moe_top_k = 0
            self._decode_top_k = None
            self._decode_top_k_auto = False
            self._decode_top_k_status = {"mode": "off", "value": None, "cost": None,
                                         "source": "config"}
            check_decode_top_k_value(getattr(self, "_requested_decode_top_k", None))
            if getattr(self, "_requested_decode_top_k", None) == "auto":
                print('[Vaayu] note: DECODE_TOP_K="auto" ignored -- not an MoE checkpoint')

    # ── VRAM pinning ─────────────────────────────────────────────────────────

    def _get_vram_pinning_budget(self) -> int:
        """
        VRAM budget available for permanently pinned layers.

        Sourced from self._vram_plan.pinning_budget (vaayu.vram_plan.plan_vram),
        built once at load time from the same reserve the expert VRAM cache
        also subtracts (expert_vram_budget_for) -- see vram_plan.py's module
        docstring for why the two budgets must share one reserve number.

        Reads self._vram_plan directly, NOT via getattr: __init__ always sets
        it (to None or a real VramPlan), so a missing attribute here is a
        genuine bug, not a legitimate "no plan" state -- unlike
        _assert_context_fits's getattr, which is a diagnostic guard bound by
        the D3 rule that a diagnostic must never itself crash. A budget
        computation should fail loudly instead; do not "harmonize" the two.
        """
        if not torch.cuda.is_available():
            return 0
        if not str(self.device).startswith("cuda"):
            return 0
        return self._vram_plan.pinning_budget if self._vram_plan else 0

    def _assert_context_fits(self, n_tokens: int, N: int = 1,
                             expert_giveback_bytes: int = 0,
                             batched_prefill: bool = False,
                             prompt_tokens: int | None = None,
                             prefix_query=None) -> int | None:
        """Admission guard with ONE re-plan after a reclaim (D2 (c)).

        Runs `_assert_context_fits_once`. Only when that REFUSES (VramPlanError)
        does it `gc.collect()` + `empty_cache()` and plan again, once: a request
        that died mid-forward leaves its KV cache in a reference cycle, and the
        server freezes gc after load (utils.py), so nothing else ever collects it
        -- measured: 8.32 GB of dead KV, request 2 refused at max_seq_len=8192,
        and `gc.collect()` returned exactly those bytes. This defends against any
        cyclic retention, not just the one `release_exception_frames` breaks.
        Never on a path that admits (a collection is what the freeze avoids), and
        never a loop: the second refusal stands, its text saying a retry ran and how
        many GiB the reclaim returned (0.00 = nothing was retained, the request
        genuinely does not fit; more = something was holding memory).

        A KV spill DISK refusal (SpillDiskBudgetError) takes the same one retry --
        a dead cache in a cycle also keeps its spill file -- but is worded as disk:
        a `[Vaayu-Spill]` line and the spill-file bytes the collection freed, never
        a VRAM verdict. `prefix_query` is passed through to the disk check
        (`assert_spill_disk_fits`).

        Load-time probes may take the retry path: the width-2 batching probe is
        refused by design, so one gc.collect() + empty_cache() runs at load, before
        the gc freeze, and stays quiet about it (`_admission_probe`, set by `batch._width2_admits`). Harmless."""
        from .vram_plan import SpillDiskBudgetError, VramPlanError
        # Explicit, not `self._assert_context_fits_once`: tests pass non-instance
        # doubles, so a subclass override of the inner plan is deliberately not honoured.
        _args = dict(N=N, expert_giveback_bytes=expert_giveback_bytes,
                     batched_prefill=batched_prefill, prompt_tokens=prompt_tokens,
                     prefix_query=prefix_query)
        try:
            return VaayuBaseModel._assert_context_fits_once(self, n_tokens, **_args)
        except VramPlanError as _first:
            _before = _after = 0
            _measured = False
            # Disk: what the collection frees of the spill files (only a disk
            # refusal reads them; a disk refusal implies a spill I/O engine).
            _spill_io = (getattr(self, "_kv_spill_io", None)
                         if isinstance(_first, SpillDiskBudgetError) else None)
            _disk_before = 0 if _spill_io is None else int(_spill_io.disk_used_bytes())
            import gc
            try:
                if torch.cuda.is_available():
                    _before = int(torch.cuda.memory_allocated())
            except Exception:                       # noqa: BLE001 -- best-effort reclaim
                _before = None
            gc.collect()
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    _after = int(torch.cuda.memory_allocated())
                    _measured = _before is not None
            except Exception:                       # noqa: BLE001 -- best-effort reclaim
                pass
            _gib = max(0, (_before or 0) - _after) / 1024 ** 3 if _measured else 0.0
            _what = (f"reclaimed {_gib:.2f} GiB" if _measured
                     else "could not measure the reclaim")
            _disk_what = ("gc.collect() freed "
                          f"{max(0, _disk_before - int(_spill_io.disk_used_bytes())):,} "
                          "bytes of spill files" if _spill_io is not None
                          else "the spill files gc.collect() freed were not measured")
            # The width-2 batching probe is refused by design at every boot; its
            # retry is not news in the log users mail in (named, not hidden, below).
            if not getattr(self, "_admission_probe", False):
                if _spill_io is not None:
                    print(f"[Vaayu-Spill] admission refused {int(n_tokens)} tokens: the "
                          f"KV_SPILL spill disk budget in KV_SPILL_DIR is short; "
                          f"{_disk_what}; re-checking once.")
                else:
                    print(f"[Vaayu-VRAM] admission refused {int(n_tokens)} tokens; {_what} "
                          f"with gc.collect() + empty_cache() and re-planning once.")
            try:
                return VaayuBaseModel._assert_context_fits_once(self, n_tokens, **_args)
            except SpillDiskBudgetError as again:
                again.args = (str(again) + "\nAdmission was re-checked once after "
                              f"gc.collect() (a dead request's KV cache can hold a "
                              f"spill file; {_disk_what}); the spill-disk refusal "
                              f"stands.",)
                raise
            except VramPlanError as again:
                if not _measured:
                    _verdict = ("The reclaim could not be measured (no CUDA, or "
                                "memory_allocated raised), so whether anything was "
                                "retained is unknown.")
                elif _gib < 0.005:
                    _verdict = "Nothing was retained: this request does not fit the card."
                else:
                    _verdict = "Memory was held and released, and it still does not fit."
                again.args = (str(again) + "\nAdmission was re-planned once after "
                              f"gc.collect() + empty_cache() ({_what}; counts "
                              "memory_allocated only, so cached bytes freed by "
                              f"empty_cache are uncounted and this under-reports); the "
                              f"refusal stands. ({_verdict})",)
                raise

    def _assert_context_fits_once(self, n_tokens: int, N: int = 1,
                             expert_giveback_bytes: int = 0,
                             batched_prefill: bool = False,
                             prompt_tokens: int | None = None,
                             prefix_query=None) -> int | None:
        """Refuse an oversized request HERE, where the prompt length is known.

        Without this, the wall surfaces as an OOM inside the layer loop ~30
        frames away -- exactly the diagnostic failure D3 fixed for RoPE.

        A diagnostic guard, not a source of failure in its own right (D3): it
        must never itself be the thing that crashes. Returns None (does
        not raise) when there is no plan to check against -- CPU, CUDA
        unavailable, or _vram_shape somehow unset -- rather than raising an
        unrelated error in any of those cases.

        Returns the PREDICTED PEAK in bytes when it did check, so a caller that
        passed a giveback can charge itself exactly what admission spent
        (P10) instead of re-deriving `predict_peak_vram` at a second call site
        and risking the two drifting apart. A `None` return therefore means
        "nothing was admitted against a giveback", not "it fits".

        `expert_giveback_bytes` is passed straight to `admission_headroom`; see
        `batch.expert_giveback_bytes` for what the caller owes in exchange.

        `batched_prefill` says the caller runs `batched_generate`'s own chunk
        loop rather than `_chunked_prefill` (todo row 21). The load-time shape
        describes the forward a SINGLE stream runs, and a batch runs neither
        half of it: it sets `prefill_chunk_size = 0` and calls `forward` once
        per chunk (:5573), so lm_head runs on every chunk -- the per-chunk loop,
        not the layer-major branch -- and chunk-major expert retention never
        allocates, because `_chunk_major_gpu` is only created when
        `_chunk_major_n > 1` (moe_patch.py:1787) and only `_chunked_prefill`
        sets that. Charging the load-time form instead is wrong in BOTH
        directions: it over-charges 21-26 % just past a KV doubling, where it
        pairs the largest score buffer with the doubled final capacity (a pair
        the loop never holds at once), and under-charges by up to 1.02 GiB
        mid-bucket, where the loop's full-chunk logits beat the layer-major
        trailing chunk. The second is the dangerous one -- it admits a batch
        whose real peak was never priced. Default False, so every single-stream
        caller keeps today's decision byte for byte.

        `prompt_tokens` is how much of `n_tokens` is prompt. Only the elastic tier
        reads it (S35-E): it grants the request VRAM for its prompt first and for its
        new tokens as they come. None means "all of it at once".

        On a load with an ElasticTier this is more than a guard for a single-stream
        request: admission there also SIZES the expert VRAM tier (it may empty it),
        and its memory readings are not wrapped -- a failed reading is a failed
        admission, because a request must not run on a tier nobody sized.

        On a KV-spill load it also checks the spill DISK budget first (with or
        without CUDA): the request's worst case writes every non-pinned layer's
        KV for its whole context. Short, it evicts pooled entries that hold
        spill files, LRU first -- the entry `prefix_query` (the request's
        `(session_id, ids)`) will be served last or never, see
        `assert_spill_disk_fits` -- and refuses (SpillDiskBudgetError) only if
        that is not enough. And it charges the capped shape without the landing
        buffers SpillIO allocated at load (`spill_admission_shape`).
        """
        assert_spill_disk_fits(self, int(n_tokens), prefix_query)
        plan = getattr(self, "_vram_plan", None)
        shape = getattr(self, "_vram_shape", None)
        if plan is None or shape is None:
            return
        if not torch.cuda.is_available():
            return
        # S35-E: on a load with reserve to lend, a single-stream request is admitted
        # by the elastic tier -- the same rule (the predicted peak may not pass the
        # reserve), checked against driver-free VRAM, and the tier's budget moves with
        # the request. It replaces the evict-and-cap path below for these loads. A
        # batch (N > 1, or a giveback) keeps the static rules.
        _elastic = getattr(self, "_elastic_tier", None)
        if (_elastic is not None and int(N) == 1 and not batched_prefill
                and not expert_giveback_bytes):
            return _elastic.admit(
                int(n_tokens) if prompt_tokens is None else int(prompt_tokens),
                int(n_tokens))
        import dataclasses

        from .vram_plan import (VramPlanError, _too_big_message,
                                 admission_headroom, predict_peak_vram)
        shape = dataclasses.replace(shape, N=int(N))
        if batched_prefill:
            shape = dataclasses.replace(shape, layer_major_prefill=False,
                                        resident_expert_bytes=0)
        try:
            free_vram, _ = torch.cuda.mem_get_info()
        except Exception:
            return
        # Compare against free_vram alone, NOT free_vram + resident.
        # mem_get_info() already reports free VRAM excluding this process's
        # own allocations (verified empirically), and predict_peak_vram's
        # terms are KV + activations + scores + logits -- there is no
        # model-weights term, so `need` is a TRANSIENT, not an absolute peak.
        # Adding resident back in would double-count it and pretend the
        # pinned weights/expert cache are not resident, inflating the
        # admitted budget by exactly that amount.
        #
        # ...but free_vram is not the budget either when a VRAM expert cache
        # exists: it is entitled to everything above the reserve and fills
        # LAZILY, during the very prefill being admitted. See
        # admission_headroom.
        # ...and mem_get_info() is a DRIVER-level call: it cannot see the
        # blocks PyTorch's caching allocator holds reserved-but-unallocated,
        # which are reusable by this very prefill. Measured on Qwen turn 2
        # (bug 11a): driver free 4.09 GiB with 1.57 GiB sitting in that pool,
        # refusing a request needing 4.88 that succeeds when admitted.
        try:
            reusable_pool = (torch.cuda.memory_reserved()
                             - torch.cuda.memory_allocated())
        except Exception:
            reusable_pool = 0      # D3: a diagnostic must never be the crash
        headroom = admission_headroom(
            free_vram=free_vram, plan=plan,
            expert_cache_active=getattr(self, "_expert_vram_cache", None) is not None,
            reusable_pool=reusable_pool,
            expert_giveback_bytes=expert_giveback_bytes)
        shape = spill_admission_shape(self, shape)
        need = predict_peak_vram(shape, int(n_tokens))
        if need <= headroom:
            return need
        # S18: a full VRAM expert tier is not a reason to refuse. The tier fills
        # lazily to its budget, and bytes that became unavailable after it was
        # sized -- this process's own later allocations, or another process's --
        # are in nobody's budget. So with the tier full, free + pool can sit under
        # the reserve and a request the plan advertises would be refused, though it
        # is admitted with the tier empty. The tier is a cache: evict what covers
        # the shortfall, then CAP the tier at what it still holds, so it cannot
        # refill during decode into the bytes just spent (eviction alone would move
        # the OOM from prefill to decode). The reserve clamp in admission_headroom
        # is untouched, so nothing over the reserve is admitted, and a prefill pass
        # cannot refill the tier (it only reads it).
        _tier = getattr(self, "_expert_vram_cache", None)
        _short = need - (int(free_vram) + max(0, int(reusable_pool)))
        _cap = int(plan.reserve_bytes) + max(0, int(expert_giveback_bytes))
        _evictable = int(getattr(_tier, "current_usage", 0) or 0)
        if need <= _cap and 0 < _short <= _evictable:
            _evictable = 0          # tried here: what is left did not come free
            _freed, _capped = 0, None
            try:
                _freed = _tier.evict_until_free(int(free_vram) + _short)
                _free_now, _ = torch.cuda.mem_get_info()
                _pool_now = (torch.cuda.memory_reserved()
                             - torch.cuda.memory_allocated())
                # Both or neither: after empty_cache() the old pool is inside the
                # new free figure, so a new free with the old pool counts it twice.
                free_vram, reusable_pool = _free_now, _pool_now
                headroom = admission_headroom(
                    free_vram=free_vram, plan=plan, expert_cache_active=True,
                    reusable_pool=reusable_pool,
                    expert_giveback_bytes=expert_giveback_bytes)
                if need <= headroom:
                    _capped = cap_tier_after_admission_eviction(self, _tier)
            except Exception:
                pass                # D3: refuse on the readings in hand
            if _capped is not None:
                print(f"[Vaayu-VRAM] admission: evicted {_freed / 1024 ** 3:.2f} GiB of the "
                      f"expert VRAM tier to admit {int(n_tokens)} tokens (predicted peak "
                      f"{need / 1024 ** 3:.2f} GiB) and capped its budget "
                      f"{_capped[0] / 1e9:.2f} -> {_capped[1] / 1e9:.2f} GB: those bytes "
                      f"are no longer free above the reserve.")
                return need
            if _freed:
                print(f"[Vaayu-VRAM] admission: evicted {_freed / 1024 ** 3:.2f} GiB of the "
                      f"expert VRAM tier, and the {int(n_tokens)}-token request still does "
                      f"not fit; refusing it.")
        # The floor the load-time plan actually reserved one of (an expert,
        # for MoE; nothing, for dense) -- NOT a literal 0, or a MoE refusal
        # prints "min_resident=0.00 GiB" even though one expert is resident.
        _moe_geo = getattr(self, "_moe_geometry", None)
        _min_resident = _moe_geo["expert_bytes"] if _moe_geo else 0
        # The budget the message solves its ceiling against is what a request could
        # be admitted on right now: with a tier, the headroom plus what admission
        # would evict for it (above), never past the cap. The bare headroom would
        # understate the ceiling by exactly the bytes the tier gives up (S19 vii).
        _budget = headroom
        if _tier is not None:
            _budget = min(_cap, int(free_vram) + max(0, int(reusable_pool)) + _evictable)
        raise VramPlanError(_too_big_message(
            requested=int(n_tokens), s_max=plan.s_max,
            free_vram=free_vram, shape=shape,
            min_resident=_min_resident, headroom=_budget))

    def planned_kv_bytes_per_token(self) -> "tuple[int, bool, str]":
        """(bytes per token, bucketed, source) the VRAM plan charges for the KV
        cache (S15 L-b). Default: the config-derived figure the plan has always
        used -- KV-bearing layers x KV heads x head_dim x the mode's bytes, against
        a capacity that doubles when the cache is one of Vaayu's ring buffers
        (_kv_cache_is_bucketed). A model whose cache is neither (DeepSeek-V4's
        preallocated compressed cache) overrides this. S35: a layer the cache stores
        at window length is not charged per token -- its ring is
        planned_kv_constant_bytes()."""
        from .batch import kv_bearing_layer_count
        from .vram_plan import kv_bytes_per_token
        from .windowed_kv import per_token_window_discount
        n_heads = self.config.num_attention_heads
        head_dim = getattr(self.config, "head_dim", None)
        if not isinstance(head_dim, int):
            head_dim = self.config.hidden_size // n_heads
        return (kv_bytes_per_token(
                    num_hidden_layers=(kv_bearing_layer_count(self)
                                       - per_token_window_discount(self)),
                    num_key_value_heads=getattr(self.config, "num_key_value_heads", n_heads),
                    head_dim=head_dim, kv_cache_mode=self.kv_cache_mode),
                self._kv_cache_is_bucketed(), "config")

    def kv_cache_preallocated(self) -> bool:
        """Whether this model's KV cache takes its VRAM for max_seq_len when it is
        created, instead of growing with the context. False for every cache Vaayu
        builds; a model that brings its own preallocated cache (DeepSeek-V4)
        overrides this. S35-E: such a load has no reserve a shorter request leaves
        unused on the KV side, so it gets no elastic tier."""
        return False

    def planned_kv_constant_bytes(self) -> int:
        """Bytes the windowed layers' rings hold whatever the context (S35): each
        layer a WindowedKVCache stores at window length keeps ring_tokens(W,
        chunk) positions in VRAM. 0 wherever the window discount does not apply."""
        from .windowed_kv import (kv_windows_of, per_layer_kv_bytes,
                                  per_token_window_discount, ring_tokens)
        if not per_token_window_discount(self):
            return 0
        chunk = max(1, int(self.prefill_chunk_size))
        return per_layer_kv_bytes(self) * sum(
            ring_tokens(w, chunk) for w in kv_windows_of(self).values())

    def pooled_kv_bytes_per_token(self) -> int:
        """Host bytes ONE pooled token costs (S35). A pooled entry is full length
        even where the live cache stores a layer at window length, so the layers
        the VRAM figure leaves out are charged here. Equal to
        planned_kv_bytes_per_token()[0] on every model without windowed layers."""
        from .windowed_kv import per_layer_kv_bytes, per_token_window_discount
        return (int(self.planned_kv_bytes_per_token()[0])
                + per_token_window_discount(self) * per_layer_kv_bytes(self))

    def _kv_cache_is_bucketed(self) -> bool:
        """Whether _create_kv_cache (below) would return a geometric-doubling
        ring buffer -- FP8DynamicCache or its TurboQuantKVCache subclass --
        rather than a plain transformers DynamicCache that holds exactly S
        tokens with no over-allocation (VramShape.kv_capacity_buckets,
        Amendment 1, task-6-brief.md). It has to answer without building one,
        since the real cache is not constructed until
        first use but the VRAM plan (built at load time, see __init__) needs
        the answer before that. Not a guess: it asks the same resolver
        _create_kv_cache does, and fp16 is the one resolved mode that yields a
        plain DynamicCache -- every other (bf16, turboquant, fp8, and an
        unrecognised passthrough, which _create_kv_cache refuses anyway) is a
        bucketed FP8DynamicCache."""
        return resolve_kv_cache_mode(self.kv_cache_mode, self.loader_strategy) != "fp16"

    # --- Dense KV spill, load side (vaayu/kv_spill; spec §6.1-§6.2) ---------------
    # __init__ runs: _kv_spill_gate -> _kv_spill_plan_args (ON) or _kv_spill_off ->
    # pinning (today's, unchanged) -> _kv_spill_finalize (a requested window's KV-spill
    # pinning pass, then ON or OFF) -> the RAM layer cache, its budget through
    # _kv_spill_ram_budget -> _kv_spill_start_io. Every figure is derived from the
    # config, the dtype and the load's own VRAM plan (CLAUDE.md §5).

    def _kv_spill_layout(self) -> "tuple[int, int, int, int]":
        """(n_kv_layers, kv_heads, head_dim, elem_bytes) a dense spill plan is built
        from: the transformer layers in the module tree (the indices pinning and the
        cache use), the config's KV heads and head dim (the same fallback as
        planned_kv_bytes_per_token), and the running dtype's width. The gate's layout
        check proves the plan's KV figure is exactly these."""
        prefix = self.layer_names_dict["layer_prefix"] + "."
        n = sum(1 for name in self.layer_names if name.startswith(prefix))
        n_heads = self.config.num_attention_heads
        head_dim = getattr(self.config, "head_dim", None)
        if not isinstance(head_dim, int):
            head_dim = self.config.hidden_size // n_heads
        kv_heads = getattr(self.config, "num_key_value_heads", n_heads)
        return n, kv_heads, head_dim, torch.finfo(self.running_dtype).bits // 8

    def _kv_spill_probe_cache(self) -> "tuple[bool, str]":
        """(is the plain bf16 ring, the first fact that says not). Off ONE probe
        cache of this load's own: `_cache_is_windowed` and its siblings are set only
        when the prefix cache is on, so they cannot decide this."""
        from .batch import cache_holds_recurrent_state, cache_is_one_length
        mode = resolve_kv_cache_mode(self.kv_cache_mode, self.loader_strategy)
        if mode != "bf16":
            return False, f"kv_cache_mode {self.kv_cache_mode!r} resolves to {mode!r}"
        probe = self._create_kv_cache()
        if type(probe) is not FP8DynamicCache:          # a subclass (windowed, ...) is not
            return False, f"the cache is {type(probe).__name__}"
        if probe.quantize:
            return False, "it quantizes K/V"
        if cache_holds_recurrent_state(probe):
            return False, "it holds recurrent state"
        if cache_is_one_length(probe):
            return False, "it is served at one length only"
        if self.kv_cache_preallocated():
            return False, "it is preallocated at max_seq_len"
        return True, ""

    def _kv_spill_probe_dir(self, kv_spill_dir, need_bytes: int):
        """The spill directory's DirProbe. `~` is expanded; a directory inside the
        model or split checkpoint directory is refused before anything is created
        there (Vaayu never writes into a model directory)."""
        from .kv_spill import gate
        path = os.path.expanduser(kv_spill_dir) if kv_spill_dir else gate.default_spill_dir()
        real = os.path.realpath(path)
        for model_dir in (getattr(self, "model_local_path", None),
                          getattr(self, "checkpoint_path", None)):
            if not model_dir:
                continue
            root = os.path.realpath(str(model_dir))
            if os.path.commonpath([real, root]) == root:
                return gate.DirProbe(False, f"{path} is inside the model directory {model_dir} "
                                            f"(Vaayu never writes into a model directory)",
                                     path, 0, 0)
        return gate.probe_spill_dir(path, need_bytes)

    def _kv_spill_gate(self, *, kv_spill, kv_spill_dir, requested_max_seq_len,
                       drafter_model_path, floor_bytes):
        """Decide dense KV spill for this load (vaayu/kv_spill/gate.py). Returns
        (decision, dir probe or None, need_bytes).

        Inputs are computed LAZILY, in the gate's own order: a load refused by
        KV_SPILL=False, MoE or a non-CUDA device builds no probe cache, and one
        refused by any check before the directory probes no directory -- so those
        loads do no extra work. need_bytes is one cache's worst case: every KV layer
        at the full window (the requested one, else the plan's s_max) plus a verify.
        `floor_bytes` is the floor plan_vram was given."""
        from dataclasses import replace
        from .kv_spill import gate
        plan = self._vram_plan
        inp = gate.SpillGateInputs(
            kv_spill=kv_spill, is_moe=bool(self.is_moe),
            is_cuda=str(self.running_device).startswith("cuda"),
            cache_is_bf16_ring=False, cache_detail="not probed",
            uniform_attention=False, layout_derivable=False,
            prefill_chunk_size=int(self.prefill_chunk_size),
            enable_kv_persist=bool(self.enable_kv_persist),
            drafter_model_path=drafter_model_path,
            requested_max_seq_len=requested_max_seq_len,
            planned_reserve_bytes=int(plan.reserve_bytes), floor_bytes=int(floor_bytes),
            dir_probe=None)
        decision = gate.decide_kv_spill(inp)
        if decision.reason in (gate.REASON_DISABLED, gate.REASON_MOE, gate.REASON_NOT_CUDA):
            return decision, None, 0
        ring, detail = self._kv_spill_probe_cache()
        n, kv_heads, head_dim, elem = self._kv_spill_layout()
        kv_per_token = int(self.planned_kv_bytes_per_token()[0])
        inp = replace(inp, cache_is_bf16_ring=ring, cache_detail=detail,
                      uniform_attention=cache_config_if_non_uniform(self.config) is None,
                      layout_derivable=(n > 0 and kv_per_token
                                        == n * 2 * kv_heads * head_dim * elem))
        decision = gate.decide_kv_spill(inp)
        if decision.reason != gate.REASON_DIR.format(reason="not probed"):
            return decision, None, 0
        window = (requested_max_seq_len if requested_max_seq_len is not None
                  else plan.s_max)
        need = n * (kv_per_token // n) * (int(window) + int(self.draft_tokens) + 1)
        probe = self._kv_spill_probe_dir(kv_spill_dir, need)
        return gate.decide_kv_spill(replace(inp, dir_probe=probe)), probe, need

    def _kv_spill_plan_args(self, *, shape, floor_bytes: int, pool_bytes: int) -> dict:
        """Every plan_kv_spill argument except max_seq_len (finalize_spill's
        derive_kwargs). `shape` is the load's uncapped shape, `floor_bytes` the floor
        plan_vram was given, `pool_bytes` its free VRAM minus the layer slack."""
        n, _kv_heads, head_dim, elem = self._kv_spill_layout()
        row = head_dim * elem
        draft = int(self.draft_tokens)
        return dict(shape=shape, draft_tokens=draft, n_kv_layers=n,
                    kv_layer_bytes_per_token=int(self.planned_kv_bytes_per_token()[0]) // n,
                    pool_bytes=int(pool_bytes), floor_bytes=int(floor_bytes),
                    chunk=max(1, int(self.prefill_chunk_size)), row_bytes=(row, row),
                    tail_keep=draft + 1)

    def _kv_spill_finalize(self, args: dict, *, today, requested_max_seq_len,
                           pinned_bytes: int) -> None:
        """After today's pinning (`pinned_bytes` of it, against `today`), spill ON so
        far. Every transformer layer pinned -> OFF. A default window keeps today's
        pins and finalize_spill derives its window from their count. A requested
        window first runs the KV-spill pinning pass (R25: _init_pinned_layers with
        the spill plan); if that pins nothing, spill only costs (it would spill KV
        that fits) and goes OFF. OFF leaves `today` and the shape in place, so the
        load is exactly today's. ON replaces the plan with the final window, reserve
        and pinning budget -- its reason is REBUILT from those numbers, since it
        reaches env.json as plan_reason -- and the shape with the capped one. Prints
        only when OFF; the ON line waits for SpillIO (_kv_spill_start_io)."""
        from dataclasses import replace
        from .kv_spill.plan import REASON_NO_PIN_GAIN, finalize_spill, plan_kv_spill
        prefix = self.layer_names_dict["layer_prefix"] + "."

        def pinned_indices():
            return frozenset(int(name[len(prefix):]) for name in self.pinned_layer_names
                             if name.startswith(prefix))

        pinned, plan = pinned_indices(), None
        if requested_max_seq_len is not None and len(pinned) < int(args["n_kv_layers"]):
            plan = plan_kv_spill(max_seq_len=int(requested_max_seq_len), **args)
            self._init_pinned_layers(spill_plan=plan, used=int(pinned_bytes))
            if pinned_indices() == pinned:
                self._kv_spill_off(REASON_NO_PIN_GAIN.format(n=len(pinned)))
                return
            pinned = pinned_indices()
        final = finalize_spill(
            plan=plan, requested_max_seq_len=requested_max_seq_len,
            planned_max_seq_len=today.max_seq_len, planned_reserve_bytes=today.reserve_bytes,
            s_max=today.s_max, n_pinned=len(pinned), derive_kwargs=args)
        if not final.on:
            self._kv_spill_off(final.reason)
            return
        plan, shape = final.plan, final.shape
        self._kv_spill_plan = plan
        self._kv_spill_pinned = pinned
        self._kv_spill_order = tuple(sorted(set(range(plan.n_kv_layers)) - pinned, reverse=True))
        self._kv_spill_tail_keep = int(args["tail_keep"])
        gib = 1024.0 ** 3
        pinning = max(0, plan.pool_bytes - final.reserve_bytes)
        how = (f"caller-supplied, validated against S_max={today.s_max}"
               if requested_max_seq_len is not None else
               f"derived with KV spill: the largest multiple of the {plan.chunk}-token "
               f"prefill chunk whose spill reserve at {len(pinned)} pinned layers fits the "
               f"{plan.floor_bytes / gib:.2f} GiB reserve floor (capped at s_max={today.s_max})")
        reason = (f"max_seq_len={final.max_seq_len} ({how}); "
                  f"reserve={final.reserve_bytes / gib:.2f} GiB of which KV cap "
                  f"{shape.kv_vram_cap_bytes / gib:.2f} GiB and spill staging "
                  f"{shape.spill_staging_bytes / gib:.2f} GiB; "
                  f"pinning budget={pinning / gib:.2f} GiB; KV spill ON")
        self._vram_plan = replace(today, max_seq_len=final.max_seq_len,
                                  reserve_bytes=final.reserve_bytes,
                                  pinning_budget=pinning, reason=reason)
        self._vram_shape = shape
        self.max_seq_len = final.max_seq_len

    def _kv_spill_ram_budget(self, budget: int, note: str) -> "tuple[int, str]":
        """The RAM layer cache's budget and log note. The budget is whole: with spill
        ON the host ring is page-locked only while a request spills, and its bytes
        come out of this budget only then (SpillIO.hold_host -> LayerRAMCache.shrink,
        wired in _kv_spill_start_io). Cutting it at load cost Llama-3.3-70B a cached
        layer and +1.36 % decode at ~1k context with nothing spilled (Task 11)."""
        plan = self._kv_spill_plan
        if plan is None:
            return budget, note
        ring = plan.host_ring_bytes()
        return budget, (f"{note}; KV spill host ring {ring / 1e9:.2f} GB comes out of it only "
                        f"while a request spills")

    def _kv_spill_start_io(self, probe, need_bytes: int, *, today,
                           requested_max_seq_len) -> None:
        """Build SpillIO (ring, write area, landing buffers, threads), wire its host
        ring to the RAM layer cache, and print the one ON line. If building fails
        (R26: the mmap, the landing buffers, a thread): a DEFAULT window pinned exactly today's
        layers, so it falls back to OFF -- `today` (the plan pinning ran against), the
        uncapped shape and today's window come back, with a WARNING. A REQUESTED
        window is ON only because the KV-spill pinning pass pinned more than today's
        plan has room for, so that load fails, naming the knob."""
        from .kv_spill import gate
        from .kv_spill.io import SpillIO
        from .kv_spill.plan import WRITE_SLOTS
        plan = self._kv_spill_plan
        # The gate's own margin: a tenth of the filesystem, at least one worst case.
        disk_budget = probe.free_bytes - max(int(gate._FREE_FRACTION * probe.fs_total_bytes),
                                             int(need_bytes))
        try:
            self._kv_spill_io = SpillIO(device=self.running_device, plan=plan,
                                        directory=probe.path, disk_budget_bytes=disk_budget)
        except Exception as e:
            failed = (f"setting up the spill I/O in {probe.path} failed "
                      f"({type(e).__name__}: {e})")
            if requested_max_seq_len is not None:
                raise RuntimeError(
                    f"KV spill: {failed}. The KV-spill pinning pass pinned more layers than "
                    f"today's plan has room for at max_seq_len={self.max_seq_len}, so this "
                    f"load cannot fall back to spill OFF; set KV_SPILL = False and load "
                    f"again.") from e
            self._vram_plan, self._vram_shape = today, plan.shape
            self.max_seq_len = today.max_seq_len
            self._kv_spill_plan = None
            self._kv_spill_pinned, self._kv_spill_order = frozenset(), ()
            self._kv_spill_tail_keep = None
            print(f"[Vaayu-Spill] WARNING: {failed}; this default-window load pinned exactly "
                  f"today's layers, so it falls back to spill OFF with today's plan "
                  f"(max_seq_len={today.max_seq_len})")
            self._kv_spill_off(f"spill I/O setup failed ({type(e).__name__}: {e})")
            return
        # Task 11a: the host ring is page-locked only while a request spills, and its
        # RAM comes out of the RAM layer cache then -- before the pin, evicting the
        # layer used last in the forward first -- and goes back after. A pin failure
        # fails that request (SpillIOError naming KV_SPILL), not this load.
        ram = self.ram_cache
        rank = {name: i for i, name in enumerate(self.layer_names)}

        def lend(nbytes):
            before = ram.budget_bytes
            names, freed = ram.shrink(nbytes, lambda name: rank.get(name, -1))
            return (f"RAM layer cache gave back {len(names)} layer(s) ({freed / 1e9:.2f} GB), "
                    f"budget {before / 1e9:.2f} -> {ram.budget_bytes / 1e9:.2f} GB")

        def give_back(nbytes):
            ram.grow(nbytes)
            return f"RAM layer cache budget back to {ram.budget_bytes / 1e9:.2f} GB"
        self._kv_spill_io.on_hold, self._kv_spill_io.on_release = lend, give_back
        n, n_pinned = plan.n_kv_layers, len(self._kv_spill_pinned)
        shape = self._vram_shape
        gib = 1024.0 ** 3
        self.kv_spill_status.update(on=True, reason=gate.REASON_ELIGIBLE, pinned=n_pinned,
                                    max_seq_len=self.max_seq_len, dir=probe.path)
        print(f"[Vaayu-Spill] ON: dir={probe.path}, pinned={n_pinned}/{n} transformer layers, "
              f"max_seq_len={self.max_seq_len}, "
              f"reserve={self._vram_plan.reserve_bytes / gib:.2f} GiB "
              f"(KV cap {shape.kv_vram_cap_bytes / gib:.2f} GiB, staging "
              f"{shape.spill_staging_bytes / gib:.2f} GiB), host ring "
              f"{plan.host_ring_bytes() / gib:.2f} GiB, disk budget {disk_budget / gib:.1f} GiB")
        # CLAUDE.md §5: a real limit of the geometry is warned, never silent.
        flush = (n - n_pinned) * plan.granularity
        area = WRITE_SLOTS * (plan.chunk + plan.granularity)
        if flush > area:
            print(f"[Vaayu-Spill] WARNING: a decode flush of the {n - n_pinned} spilled layers "
                  f"({flush} positions) is larger than the {area}-position write area, so a "
                  f"decode token can wait for the spill writer (a real limit of this "
                  f"geometry, not a bug)")

    def _kv_spill_off(self, reason: str) -> None:
        self.kv_spill_status.update(on=False, reason=reason)
        print(f"[Vaayu-Spill] OFF: {reason}")

    def _kv_spill_off_without_cuda(self, kv_spill) -> None:
        """A load without CUDA (a CPU device, or CUDA unavailable): the gate needs
        the CUDA plan and never runs. Check the value as the gate does (the same
        ValueError), then print the OFF line with the reason the status already
        carries (`KV_SPILL is False` / `not a CUDA load`, set at the top of
        __init__)."""
        from .kv_spill.gate import check_kv_spill_value
        check_kv_spill_value(kv_spill)
        self._kv_spill_off(self.kv_spill_status["reason"])

    def kv_spill_counters(self, *, new_request: bool = False) -> "dict | None":
        """The spill I/O counters (vaayu/kv_spill/io.py SpillCounters) as a dict, or
        None when spill is OFF.

        new_request=True first zeroes the `spilled_layers` gauge. Only a forward
        sets it, so a request that runs none (refused at admission, a raise in
        prepare) reads 0 rather than the previous request's count."""
        import dataclasses
        io = getattr(self, "_kv_spill_io", None)
        if io is None:
            return None
        if new_request:
            io.counters.spilled_layers = 0
        return dataclasses.asdict(io.counters)

    def _refuse_unsupported_prefix_cache(self):
        """Clear `enable_prefix_cache`, with one WARNING, if this model's cache cannot back it.

        PrefixCacheStore drives to_cpu()/to_device()/resident_bytes() on
        every cache it stores. Vaayu's own cache classes have them; the
        bare transformers DynamicCache that an explicit kv_cache_mode
        "fp16" yields does not ("auto" is bf16 on every loader since
        row 3, 2026-09-11; it was fp16 off EXL3 before), and
        store() would AttributeError. Since lookup() POPS an entry before
        store() can put one back, failing per-turn would silently drain
        the pool. Refuse up front and say why (CLAUDE.md §5: warn, never
        silently degrade). Pre-existing limit of the prefix subsystem,
        not of batched decode -- generate() calls the same store().

        Runs before cache sizing (row 30, 2026-09-19): the expert ceiling
        reserved 3 sessions for a refused cache on Qwen3-Next, 4.83 GB of RAM
        tier, and un-reserving it measured +17.2 % decode tok/s.
        """
        # Recorded whether or not the cache is refused: the KV-only side
        # channels (disk persistence, TurboQuant pooling) read it, and it must
        # be False -- not absent -- when the prefix cache is off entirely.
        self._cache_holds_recurrent_state = False
        self._cache_is_one_length = False
        self._cache_is_windowed = False
        if not getattr(self, "enable_prefix_cache", False):
            return
        from .batch import (cache_holds_recurrent_state, cache_is_one_length,
                            prefix_cache_refusal_reason)
        _probe = self._create_kv_cache()
        self._cache_holds_recurrent_state = cache_holds_recurrent_state(_probe)
        self._cache_is_one_length = cache_is_one_length(_probe)
        # S35: the live cache keeps windowed layers in a ring + host log, which the
        # side channels that read per-position K/V off it cannot follow.
        from .windowed_kv import WindowedKVCache
        self._cache_is_windowed = isinstance(_probe, WindowedKVCache)
        _refusal = prefix_cache_refusal_reason(_probe, self.kv_cache_mode)
        if _refusal is not None:
            print(f"[Vaayu-Prefix] WARNING: cross-turn prefix cache DISABLED — "
                  f"{_refusal}")
            self.enable_prefix_cache = False
        del _probe

    def _create_kv_cache(self):
        """Return a KV cache instance sized and typed for the configured kv_cache_mode."""
        # auto -> bf16 on every loader (resolve_kv_cache_mode). bf16, not fp8: fp8 mode stores
        # an fp8 copy AND the dequantized mirror attention actually reads,
        # measured 3.016 bytes/element against bf16's 2.000. bf16 is lossless,
        # 33.7% smaller, and decodes slightly faster on both on-device models
        # (Plan E RESULTS). KV disk persistence handles this layout too
        # (QUANT_SIG_BF16, no scales).
        mode = resolve_kv_cache_mode(self.kv_cache_mode, self.loader_strategy)

        # None for uniform attention, so those models keep the lazy cache they
        # have today; the real config only for hybrid / sliding-window layouts,
        # which need per-layer cache classes. getattr, because partial stand-ins
        # construct caches too.
        cfg = cache_config_if_non_uniform(getattr(self, "config", None))
        # S35 (47-m4): a layer that attends only its last W positions is stored
        # at window length where the cache can do it (bf16 / fp8). The map is read
        # off the attention modules once per load; {} for every model with no
        # windowed layer, which keeps exactly the cache it had before.
        from .windowed_kv import WindowedKVCache, kv_windows_of
        windows = kv_windows_of(self)
        chunk = int(getattr(self, "prefill_chunk_size", 0) or 0)
        # A POSITION count (the plan's max_seq_len), never bytes and never scaled
        # by batch width: it bounds the capacity the geometric growers may ask for
        # (see FP8DynamicCache._cap_ceiling). None without a plan (CPU loads,
        # partial stand-ins) keeps the unclamped doubling.
        ceiling = planned_cap_ceiling(self)

        if mode == "fp16":
            if self.kv_cache_mode == "fp8":
                print("[Vaayu] FP8 KV cache unavailable (PyTorch < 2.1). Falling back to FP16.")
            return DynamicCache(config=cfg)

        if mode == "bf16":
            # Ring buffer without the fp8 store or the dequantized mirror:
            # 2.0 bytes/element vs 3.016 for fp8 mode, and lossless.
            if getattr(self, "_kv_spill_plan", None) is not None and not windows:
                _n_spill = len(self._kv_spill_order)
                _n_all = _n_spill + len(self._kv_spill_pinned)
                print(f"[Vaayu] KV Cache: bf16 ring buffer with KV spill ON ({_n_spill}/"
                      f"{_n_all} layers may spill to disk past a "
                      f"{self._vram_shape.kv_vram_cap_bytes / 1024 ** 3:.2f} GiB KV cap)")
            else:
                print("[Vaayu] KV Cache: bf16 ring buffer (no quantization, ~33% "
                      "less VRAM than fp8 mode)")
            if windows:
                cache = WindowedKVCache(quantize=False, config=cfg,
                                        windows=windows, chunk=chunk)
            elif getattr(self, "_kv_spill_plan", None) is not None:
                # Dense KV spill ON (vaayu/kv_spill): the non-pinned layers' KV moves
                # to the spill file once it stops fitting the planned cap. The prefix
                # and spill-gate probes run before the plan is set (the plain ring);
                # the speculator's recurrent-state probe runs after and gets this
                # class, which opens no file until a layer spills.
                # `_kv_spill_force` is test-only: those layers spill from token 0.
                from .kv_spill.cache import SpillKVCache
                cache = SpillKVCache(
                    io=self._kv_spill_io, pinned_layers=self._kv_spill_pinned,
                    spill_order=self._kv_spill_order,
                    kv_vram_cap_bytes=self._vram_shape.kv_vram_cap_bytes,
                    grow_step=self.prefill_chunk_size, tail_keep=self._kv_spill_tail_keep,
                    config=cfg, force_spill=tuple(getattr(self, "_kv_spill_force", ())))
            else:
                cache = FP8DynamicCache(quantize=False, config=cfg)
            cache._cap_ceiling = ceiling
            return cache

        if mode == "turboquant" or mode.startswith("turboquant:"):
            bits_total = int(mode.split(":", 1)[1]) if ":" in mode else 4
            # head_dim is not known until the first update(), so quote the
            # index rate only; the norms add 4 bytes per (token, head) on top.
            print(f"[Vaayu] KV Cache: TurboQuant, {bits_total} bits/channel "
                  f"({bits_total / 8:.3f} bytes/element of indices + 4 bytes per "
                  f"token-head of norms, vs bf16's 2.0). LOSSY — see the Plan H "
                  f"RESULTS quality gate.")
            cache = TurboQuantKVCache(bits_total=bits_total, config=cfg)
            cache._cap_ceiling = ceiling
            return cache

        if mode == "fp8":
            # The float8-unavailable fallback is resolved above, not here, so
            # env.json reports the fp16 that actually ran (resolve_kv_cache_mode).
            print("[Vaayu] KV Cache: FP8 quantized (~50% VRAM savings)")
            if windows:
                cache = WindowedKVCache(quantize=True, config=cfg,
                                        windows=windows, chunk=chunk)
            else:
                cache = FP8DynamicCache(config=cfg)
            cache._cap_ceiling = ceiling
            return cache

        # H1: fp8 used to be the FALL-THROUGH, so any unrecognised mode string
        # -- a typo included -- silently got a different cache format than the
        # caller asked for. vram_plan.kv_elem_bytes already refuses the same
        # value, so accepting it here made the planner and the cache disagree
        # about the very same config. Refuse in both places, and say so the
        # same way.
        from .vram_plan import VramPlanError
        raise VramPlanError(
            f"Unknown kv_cache_mode {self.kv_cache_mode!r}. Known: "
            f"['auto', 'bf16', 'fp16', 'fp8'] or 'turboquant[:bits]'. "
            f"Refusing to guess -- an unrecognised mode used to fall through to "
            f"the fp8 cache silently."
        )

    def _install_cpu_resident_embedding(self, tensors=None) -> bool:
        """S14 E: hold the embedding table on the CPU where it would otherwise STREAM.

        `_init_pinned_layers` calls this exactly where phase 1 would leave the
        embedding unpinned -- a pinning budget <= 0, or an embedding larger than
        the budget -- on a CUDA load. A streamed embedding is re-read and
        re-uploaded whole every decode token to serve one row (gpt-oss-20b:
        163 of 482 ms, S14 steps 1-2). Narrowed 2026-09-30 by the user's rule:
        applied to every model, it cost Qwen3-Next decode +1.14 % (8 ABBA arms)
        although its own step is +0.02 ms, so an embedding the budget CAN hold
        stays VRAM-pinned exactly as before.

        The HF module keeps running its OWN forward on a private CPU copy -- a
        scaled subclass still scales -- and `self.layers[0]` becomes a wrapper
        returning its output on the running device. `tensors` are phase 1's
        already-loaded ones (loaded here when None). Returns True when
        installed; on refusal prints why and the embedding keeps streaming.
        """
        from .cpu_embedding import CpuResidentEmbedding, cpu_embedding_eligibility
        name = self.layer_names_dict["embed"]
        module = self.layers[0]
        if tensors is None:
            try:
                tensors = load_from_strategy_or_tied_head(
                    self.loader_strategy, self.checkpoint_path, self.layer_names_dict,
                    name, log_prefix="[Vaayu-Pin] ")
            except Exception as e:
                print(f"[Vaayu-Pin] embedding not CPU-resident (load failed: {e!r}); "
                      f"it streams every token")
                return False
        ok, why = cpu_embedding_eligibility(module, tensors)
        if not ok:
            print(f"[Vaayu-Pin] embedding not CPU-resident ({why}); it streams every token")
            return False
        (src,) = tensors.values()
        # A private copy: the loader hands back views into a rotating pinned
        # buffer that the next load overwrites. running_dtype is exactly what
        # inject_to_gpu would have produced, so the rows are bit-identical.
        weight = torch.empty(tuple(src.shape), dtype=self.running_dtype)
        weight.copy_(src)
        module.weight = torch.nn.Parameter(weight, requires_grad=False)
        # The module's own BUFFERS were moved to the running device by init_model;
        # a buffer-scaled embedding (Gemma3/4 `embed_scale`) would otherwise mix
        # CPU rows with a CUDA scalar and raise on the first forward.
        for _k, _b in list(module._buffers.items()):
            if _b is not None:
                module._buffers[_k] = _b.to("cpu")
        self.layers[0] = CpuResidentEmbedding(module, self.running_device)
        self.pinned_layer_names.add(name)
        print(f"[Vaayu-Pin] embedding CPU-resident: {weight.nbytes / 1e9:.2f} GB host "
              f"RAM, 0 VRAM (the pinning budget cannot hold it)")
        return True

    def _dense_transformer_layer_size(self) -> tuple[int, int]:
        """(bytes of one transformer layer, total transformer layers) for the S43
        embedding-free decision.

        Sizes layer 0 by loading then dropping it -- dense transformer layers are
        homogeneous (the phase-2 comment: "break on budget miss (homogeneous
        size)"), so one layer stands for all. Returns (0, 0) when it cannot size,
        which makes `dense_embedding_frees_vram` decline, so the embedding pins
        exactly as before. The ~0.5 GB read is one-off at load; phase 2 reloads
        layer 0 anyway.
        """
        layer_prefix = self.layer_names_dict["layer_prefix"]
        model_attr = self.model
        for attr_name in layer_prefix.split("."):
            model_attr = getattr(model_attr, attr_name)
        total_layers = len(model_attr)
        if total_layers <= 0:
            return 0, 0
        try:
            tensors = self.loader_strategy.load_from_disk(
                f"{layer_prefix}.0", self.checkpoint_path)
            size = sum(int(t.nbytes) for t in tensors.values())
            del tensors
            return size, total_layers
        except Exception as e:
            print(f"[Vaayu-Pin] S43: could not size a transformer layer ({e!r}); "
                  f"the embedding pins normally")
            return 0, total_layers

    def _init_pinned_layers(self, spill_plan=None, used: int = 0) -> int:
        """
        Pre-load layers into VRAM using two-phase asymmetric pinning. Returns the
        bytes pinned.

        Phase 1 pins shared layers (embed, norm, lm_head) with continue on budget miss.
        On a CUDA load, an embedding phase 1 cannot pin is made CPU-resident instead of streaming (S14 E).
        Phase 2 pins transformer layers 0…N with break on budget miss; only runs when
        max_pinned_layers != 0 (0 = shared-only, -1 = fill budget, N = first N layers).

        With `spill_plan` this is the KV-SPILL PASS (a requested window, R25): it runs
        after today's pass and continues phase 2 only (R27: the shared layers stay as
        today's pass left them). `used` is today's pinned bytes; an already-pinned
        layer is skipped; each transformer layer must pin_fits at one more pin (the
        reserve grows with every pinned layer's full-window KV). It never pins the
        last transformer layer, so spill always has a layer to spill. Its lines say
        "KV-spill pass" and show that limit.
        """
        spill = spill_plan is not None
        tag = "KV-spill pass: " if spill else ""
        layer_prefix = self.layer_names_dict["layer_prefix"]
        if spill:
            _xformer_pinned = sum(1 for n in self.pinned_layer_names
                                  if n.startswith(layer_prefix + "."))
            shared_layers = []
        else:
            budget = self._get_vram_pinning_budget()
            if budget <= 0:
                # S14 E: nothing can be VRAM-pinned, so the embedding would stream
                # every token; hold it on the CPU instead (it costs no VRAM).
                if str(self.running_device).startswith("cuda"):
                    self._install_cpu_resident_embedding()
                return 0
            _xformer_pinned = 0
            shared_layers = [self.layer_names_dict["embed"],
                             self.layer_names_dict["norm"],
                             self.layer_names_dict["lm_head"]]

        # Phase 1: shared layers — continue on budget miss (each has independent size)
        for layer_name in shared_layers:
            try:
                # A tied-weight checkpoint has no lm_head tensor: its shard is
                # EMPTY (bug D1) or, on a fresh split, ABSENT (S10c). Pinning an
                # empty head marks the layer resident while it is still
                # meta-initialized -- uniform-random logits; skipping an absent
                # one streamed it into a FileNotFoundError on the first forward.
                tensors = load_from_strategy_or_tied_head(
                    self.loader_strategy, self.checkpoint_path, self.layer_names_dict,
                    layer_name, log_prefix="[Vaayu-Pin] ")
                if not tensors:
                    # NOT `size == 0`: model.norm legitimately measures 0.00 GB.
                    print(f"[Vaayu-Pin] WARNING: {layer_name} yielded no tensors — refusing to "
                          f"mark it pinned. It would stay meta-initialized and emit garbage "
                          f"(CLAUDE.md §5: warn, never silently degrade).")
                    continue
                size = sum(t.nbytes for t in tensors.values())
                # S43 (M-6): on a streamed dense CUDA load, hold the embedding on
                # the CPU so its VRAM funds MORE resident transformer layers (S41:
                # Llama-3.3-70B decode +9.77 %, bit-identical; freeing 1.957 GiB
                # bought +4 layers). Decided HERE, before the embedding is pinned,
                # because its would-be VRAM is exactly what phase 2 then spends on
                # layers. Gated so a model the budget holds whole (Llama-3.2-1B)
                # keeps the embedding VRAM-pinned (no streaming -> no gain), and MoE
                # is untouched (E-everywhere cost Qwen3-Next +1.14 %).
                if (layer_name == self.layer_names_dict["embed"]
                        and not self.is_moe
                        and str(self.running_device).startswith("cuda")):
                    from .vram_plan import dense_embedding_frees_vram
                    _per_layer, _total = self._dense_transformer_layer_size()
                    if dense_embedding_frees_vram(
                            embed_bytes=size, per_layer_bytes=_per_layer,
                            total_layers=_total, budget=budget) \
                            and self._install_cpu_resident_embedding(tensors):
                        continue
                if used + size > budget:
                    # S14 E: an embedding the budget cannot hold would stream
                    # every token; hold it on the CPU instead.
                    if (layer_name == self.layer_names_dict["embed"]
                            and str(self.running_device).startswith("cuda")
                            and self._install_cpu_resident_embedding(tensors)):
                        continue
                    print(f"[Vaayu-Pin] skip {layer_name}: budget exhausted "
                          f"({used / 1e9:.2f}/{budget / 1e9:.2f} GB)")
                    continue
                self.loader_strategy.inject_to_gpu(
                    self.model, layer_name, tensors,
                    self.running_device, self.running_dtype,
                    self.hf_quantizer, getattr(self, "_path_remappings", {}),
                )
                self.pinned_layer_names.add(layer_name)
                used += size
                print(f"[Vaayu-Pin] pinned {layer_name}: "
                      f"{size / 1e9:.2f} GB  (cumulative {used / 1e9:.2f} GB)")
            except Exception as e:
                print(f"[Vaayu-Pin] skip {layer_name}: {e}")

        # Phase 1.5: Pin MoE router gates permanently in VRAM (MoE models only).
        # Gates are tiny (< 4 MB per layer) but must be in VRAM before the patched
        # MoE forward() can run the router. Detection is header-driven: any tensor
        # key matching r'\.(gate|router)\.weight$' but NOT containing 'experts.' is
        # a router weight. The tighter regex avoids matching gate_proj (MLP projection).
        if self.is_moe:
            import json as _json
            import re as _re
            import struct as _struct
            _gate_re = _re.compile(r'\.(gate|router)\.weight$')
            for shard_name in self.layer_names:
                if not shard_name.startswith(layer_prefix + "."):
                    continue
                shard_path = Path(self.checkpoint_path) / (shard_name + ".safetensors")
                if not shard_path.exists():
                    continue
                try:
                    with open(shard_path, "rb") as _f:
                        _hdr_len = _struct.unpack("<Q", _f.read(8))[0]
                        _hdr = _json.loads(_f.read(_hdr_len))
                    gate_keys = {
                        k for k in _hdr
                        if k != "__metadata__"
                        and _gate_re.search(k)
                        and "experts." not in k
                    }
                    if not gate_keys:
                        continue
                    from safetensors import safe_open
                    gate_tensors = {}
                    with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
                        for k in gate_keys:
                            if k in sf.keys():
                                gate_tensors[k] = sf.get_tensor(k)
                    if not gate_tensors:
                        continue
                    size = sum(t.nbytes for t in gate_tensors.values())
                    if used + size > budget:
                        print(f"[Vaayu-Pin] skip gate {shard_name}: budget exhausted")
                        continue
                    
                    if getattr(self, "_moe_key_remapper", None) is not None:
                        gate_tensors = self._moe_key_remapper.remap_state_dict(gate_tensors)
                        
                    self.loader_strategy.inject_to_gpu(
                        self.model, shard_name, gate_tensors,
                        self.running_device, self.running_dtype,
                        self.hf_quantizer, getattr(self, "_path_remappings", {}),
                    )
                    if not hasattr(self, '_moe_gate_pinned'):
                        self._moe_gate_pinned = set()
                    self._moe_gate_pinned.add(shard_name)
                    used += size
                    print(f"[Vaayu-Pin] pinned gate {shard_name}: "
                          f"{size / 1e6:.1f} MB  (cumulative {used / 1e9:.2f} GB)")
                except Exception as e:
                    print(f"[Vaayu-Pin] gate pin failed for {shard_name}: {e}")

        # Phase 2: transformer layers — break on budget miss (homogeneous size)
        if self.max_pinned_layers != 0:
            effective_max_pinned = -1 if self.is_moe else self.max_pinned_layers
            model_attr = self.model
            for attr_name in layer_prefix.split("."):
                model_attr = getattr(model_attr, attr_name)
            total_layers = len(model_attr)
            from .kv_spill.plan import pin_fits

            for i in range(total_layers):
                if not self.is_moe and effective_max_pinned > 0 and i >= effective_max_pinned:
                    break
                layer_name = f"{layer_prefix}.{i}"
                if spill and layer_name in self.pinned_layer_names:
                    continue
                if spill and _xformer_pinned >= spill_plan.n_kv_layers - 1:
                    print(f"[Vaayu-Pin] {tag}stopped at {layer_name}: the last transformer "
                          f"layer stays streamed, so spill has a layer to spill")
                    break
                try:
                    if self.is_moe and getattr(self, "_expert_offset_index", None) is not None:
                        tensors = self._load_non_expert_strategy(layer_name)
                    else:
                        tensors = self.loader_strategy.load_from_disk(layer_name, self.checkpoint_path)
                    size = sum(t.nbytes for t in tensors.values())
                    # KV-spill pass: the reserve grows with every pinned layer (its KV
                    # stays resident at the full window), so each pin must fit the
                    # weights room LEFT at the pin count after it, not one flat budget.
                    if not (pin_fits(spill_plan, used, size, _xformer_pinned + 1) if spill
                            else used + size <= budget):
                        limit = spill_plan.weights_room(_xformer_pinned + 1) if spill else budget
                        print(f"[Vaayu-Pin] {tag}budget exhausted at {layer_name} "
                              f"({used / 1e9:.2f}/{limit / 1e9:.2f} GB)")
                        break
                    self.loader_strategy.inject_to_gpu(
                        self.model, layer_name, tensors,
                        self.running_device, self.running_dtype,
                        self.hf_quantizer, getattr(self, "_path_remappings", {}),
                    )
                    _is_non_expert_pin = (
                        self.is_moe and getattr(self, "_expert_offset_index", None) is not None
                    )
                    if _is_non_expert_pin:
                        self.non_expert_pinned_layer_names.add(layer_name)
                    else:
                        self.pinned_layer_names.add(layer_name)
                        _xformer_pinned += 1
                    used += size
                    _pin_label = "non-expert-pinned" if _is_non_expert_pin else "pinned"
                    print(f"[Vaayu-Pin] {tag}{_pin_label} {layer_name}: "
                          f"{size / 1e9:.2f} GB  (cumulative {used / 1e9:.2f} GB)")
                except Exception as e:
                    print(f"[Vaayu-Pin] {tag}skip {layer_name}: {e}")

        pinned_xformer = sum(1 for n in self.pinned_layer_names
                             if n.startswith(layer_prefix + "."))
        pinned_shared = len(self.pinned_layer_names) - pinned_xformer
        non_expert_xformer = len(self.non_expert_pinned_layer_names)
        print(
            f"[Vaayu-Pin] {tag}{len(self.pinned_layer_names)} fully-pinned "
            f"({pinned_xformer} transformer + {pinned_shared} shared), "
            f"{non_expert_xformer} non-expert-pinned transformer, "
            f"{used / 1e9:.2f} GB reserved"
        )
        return used

    def _resident_streamed_nonexpert_layers(self, free_now: int) -> int:
        """S42 — resident any still-streamed non-expert transformer layers while the
        expert VRAM tier is thrashing, returning the updated free VRAM.

        Builds S40's measured lever (+15.18 % on DeepSeek-V4). Runs at the
        expert-cache-creation free-VRAM snapshot — the SAME basis the tier is sized
        from — because the tier's real size is only known here, after the pin phase
        and all other post-pin allocations (pin-time free over-states it by a few GB).
        Each pin shrinks the tier by exactly its bytes, so `expert_vram_budget_for`
        below sizes the cache from the reduced free.

        Decision per layer: `residency_first_allows_pin` with budget=0 (phase 2 has
        already spent pinning_budget). It pins only while the tier (free−reserve) is
        below one routed working set AND a VRAM safety margin is kept above the
        reserve — so a model whose tier still holds one working set is left untouched,
        and a model whose non-expert layers already all fit never reaches here.
        Model-agnostic (§5): working set is derived geometry, per-layer size is read
        from the checkpoint; nothing hardcoded. Compute is unchanged → decode stays
        bit-identical.
        """
        if not (self.is_moe and getattr(self, "_expert_offset_index", None) is not None):
            return free_now
        if self._vram_plan is None:
            return free_now
        layer_prefix = self.layer_names_dict["layer_prefix"]
        model_attr = self.model
        for attr_name in layer_prefix.split("."):
            model_attr = getattr(model_attr, attr_name)
        total_layers = len(model_attr)
        resident = self.pinned_layer_names | self.non_expert_pinned_layer_names
        streamed = [f"{layer_prefix}.{i}" for i in range(total_layers)
                    if f"{layer_prefix}.{i}" not in resident]
        if not streamed:
            return free_now
        reserve = int(self._vram_plan.reserve_bytes)
        working_set = int(self._moe_geometry["working_set_bytes"])
        from .vram_plan import residency_first_allows_pin
        pinned_now = 0
        for layer_name in streamed:
            try:
                tensors = self._load_non_expert_strategy(layer_name)
                size = sum(t.nbytes for t in tensors.values())
            except Exception as e:
                print(f"[Vaayu-Pin] residency-first skip {layer_name}: {e}")
                continue
            if not residency_first_allows_pin(
                    used=0, size=size, budget=0,
                    free_vram=int(free_now), reserve=reserve,
                    working_set_bytes=working_set,
                    margin=_RESIDENCY_FIRST_PIN_MARGIN_BYTES):
                break
            try:
                self.loader_strategy.inject_to_gpu(
                    self.model, layer_name, tensors,
                    self.running_device, self.running_dtype,
                    self.hf_quantizer, getattr(self, "_path_remappings", {}),
                )
            except Exception as e:
                print(f"[Vaayu-Pin] residency-first inject failed {layer_name}: {e}")
                break
            self.non_expert_pinned_layer_names.add(layer_name)
            pinned_now += 1
            free_now, _ = torch.cuda.mem_get_info()
        if pinned_now:
            print(f"[Vaayu-MoE] residency-first: pinned {pinned_now} streamed "
                  f"non-expert layer(s) ahead of the expert tier "
                  f"(tier below one {working_set / 1e9:.2f} GB working set); "
                  f"free now {free_now / 1e9:.2f} GB")
        return free_now

    def _prepopulate_ram_cache(self) -> None:
        """Load cacheable layers from NVMe into RAM before the first inference token.

        Runs synchronously in __init__ (no inference, no DDR4 contention). Temporarily
        disconnects the async cache path on loader_strategy so load_from_disk returns
        plain tensors; put_sync() clones them inline and stores in the cache. Reconnects
        after all layers are loaded. Token 1 then gets pure cache hits with no clone
        overhead and no pinned-buffer race.

        For MoE models: skipped entirely. MoE inference uses _load_non_expert_strategy
        (80 MB per layer) which bypasses this cache, so pre-loading full 2.9 GB shards
        wastes ~84 GB of disk reads and ~8.7 GB of RAM with data never accessed.
        """
        if getattr(self, 'is_moe', False):
            print("[Vaayu-Cache] MoE model: skipping RAM cache pre-population "
                  "(expert cache handles active weights; non-expert tensors loaded on-demand)")
            return

        import time as _time
        t0 = _time.perf_counter()

        # Transformer layers not already pinned to VRAM
        prefix = self.layer_names_dict["layer_prefix"]
        cacheable = [
            name for name in self.layer_names
            if name not in self.pinned_layer_names and name.startswith(prefix)
        ]

        # Disable async cache path so load_from_disk returns raw tensors without
        # submitting background clones that would race with put_sync below.
        self.loader_strategy._cache = None
        n_cached = 0

        for layer_name in cacheable:
            if self.ram_cache.current_usage >= self.ram_cache.budget_bytes:
                break
            try:
                tensors = self.loader_strategy.load_from_disk(
                    layer_name, str(self.checkpoint_path))
            except Exception as e:
                print(f"[Vaayu-Cache] pre-pop skip {layer_name}: {e}")
                continue
            if self.ram_cache.put_sync(layer_name, tensors):
                n_cached += 1
            else:
                # put_sync failed = cache full; all remaining layers same size, stop loading.
                break

        elapsed = _time.perf_counter() - t0
        cached_gb = self.ram_cache.current_usage / 1e9
        print(f"[Vaayu-Cache] pre-populated {n_cached} layers "
              f"({cached_gb:.1f} GB) in {elapsed:.1f}s")
        # loader_strategy._cache is reconnected by the caller immediately after return

    def _warmup_nvme(self) -> None:
        import threading

        def _do_warmup():
            warmup_count = min(10, len(self.layer_names))
            warmup_names = self.layer_names[:warmup_count]

            # Use plain file reads — NOT io_uring_read_into.
            # The persistent io_uring ring is not thread-safe for concurrent SQE
            # submission; using it here races with inference and corrupts CQE counts.
            # Plain reads still touch NVMe blocks and prime the controller's internal
            # DRAM cache, which is the only goal.
            # Buffer sized from the actual files being warmed (CLAUDE.md §5: no
            # hardcoded model sizes), so any model's shards fit.
            _max_bytes = 0
            for _n in warmup_names:
                try:
                    _max_bytes = max(_max_bytes, os.path.getsize(
                        str(Path(self.checkpoint_path) / (_n + ".safetensors"))))
                except OSError:
                    pass
            if _max_bytes == 0:
                return
            buf = torch.empty(_max_bytes, dtype=torch.uint8)

            for name in warmup_names:
                path = str(Path(self.checkpoint_path) / (name + ".safetensors"))
                try:
                    with open(path, 'rb') as f:
                        f.readinto(buf.numpy())
                except Exception as e:
                    print(f"[Vaayu] Warm-up aborted on layer {name}: {e}")
                    break

            del buf
            print(f"[Vaayu] NVMe warm-up complete ({warmup_count} layers pre-read)")

        t = threading.Thread(target=_do_warmup, daemon=True)
        t.start()
        self._warmup_thread = t

    # ── Prefill lookahead stager ──────────────────────────────────────────────

    def _prefill_stage_worker(self) -> None:
        """Background thread (prefill only): reads every expert of each MoE
        layer that the RAM expert cache does not already hold, in layer order,
        at most stage_depth layers ahead of the compute loop. During prefill
        routing touches ~all experts (P(unused) ≈ e^-27 for a long prompt), so
        layer L+1's disk needs are known without its router — the consumer
        (sparse_forward) waits on the staged dict instead of issuing its own
        reads, and serves the skipped cached experts from the RAM cache: zero
        duplicate I/O, disk never idles.

        Publishing protocol: self._prefill_staged[layer_idx] is written COMPLETE,
        then self._prefill_stage_events[layer_idx].set(). On any failure the
        event is still set (with a possibly-empty dict) so consumers fall back
        to their own reads instead of deadlocking.
        """
        from concurrent.futures import as_completed
        try:
            for _block in sorted(self._moe_blocks, key=lambda b: b.layer_idx):
                if self._prefill_stop.is_set():
                    return
                self._prefill_stage_sem.acquire()  # cap layers staged ahead
                _layer_name = _block.layer_name
                _shard = str(Path(self.checkpoint_path) / f"{_layer_name}.safetensors")
                _metas_by_e = self._expert_offset_index.index.get(_layer_name, {})
                _arena = self._expert_cache.arena if self._expert_cache is not None else None
                _staged: dict[int, dict] = {}
                _slabs: dict[int, "int | None"] = {}
                # Skip what the RAM cache already holds (spec 2026-12-22 §6.4): the
                # consumer serves those through dispatch's RAM-hit branch, so reading
                # them again is pure duplicate I/O. has() is non-mutating.
                _counts = self._stage_counts
                _to_read = {_e: _m for _e, _m in _metas_by_e.items()
                            if self._expert_cache is None
                            or not self._expert_cache.has(_block.layer_idx, _e)}
                if getattr(self, "_overlap_trace", False):
                    print(f"[VAAYU-OVERLAP] stage_start layer={_block.layer_idx} "
                          f"t={time.perf_counter():.6f} n_experts={len(_to_read)}")
                _resident = len(_metas_by_e) - len(_to_read)
                _counts["skipped_cached"] += _resident
                if _counts["resident_min"] is None or _resident < _counts["resident_min"]:
                    _counts["resident_min"] = _resident
                if _counts["resident_max"] is None or _resident > _counts["resident_max"]:
                    _counts["resident_max"] = _resident
                _futs = {
                    self._moe_executor.submit(stage_read_expert, _shard, _m, _arena): _e
                    for _e, _m in _to_read.items()
                }
                _aborted = False
                for _f in as_completed(_futs):
                    if self._prefill_stop.is_set():
                        _aborted = True
                        for _g in _futs:
                            _g.cancel()
                        break
                    try:
                        _views, _sidx = _f.result()
                        _staged[_futs[_f]] = _views
                        _slabs[_futs[_f]] = _sidx
                        _counts["staged" if _sidx is not None else "pageable"] += 1
                    except Exception as _stage_err:
                        print(f"[Vaayu-MoE] prefill stage read failed "
                              f"layer={_block.layer_idx} expert={_futs[_f]}: {_stage_err}")
                if getattr(self, "_overlap_trace", False):
                    print(f"[VAAYU-OVERLAP] stage_end layer={_block.layer_idx} "
                          f"t={time.perf_counter():.6f}")
                if _aborted:
                    # Drain futures that were already running (cancel() only stops
                    # queued ones) and give every acquired slab back to the arena.
                    for _f, _e in _futs.items():
                        if _e in _slabs:
                            continue
                        try:
                            _views, _sidx = _f.result()
                            if _sidx is not None and _arena is not None:
                                _arena.release(_sidx)
                        except Exception:
                            pass
                    if _arena is not None:
                        for _sidx in _slabs.values():
                            if _sidx is not None:
                                _arena.release(_sidx)
                    return
                self._prefill_staged[_block.layer_idx] = _staged
                self._prefill_staged_slabs[_block.layer_idx] = _slabs
                self._prefill_stage_events[_block.layer_idx].set()
        finally:
            # Never leave a consumer blocked on an event that will not arrive.
            for _ev in self._prefill_stage_events.values():
                _ev.set()

    # ── Strategy helper ───────────────────────────────────────────────────────

    def _load_from_strategy(self, layer_name: str) -> dict:
        """Thin wrapper so ThreadPoolExecutor can call the strategy load.

        Carries the tied-head fallback (bug D1) for the same reason
        `_init_pinned_layers` and `load_layer_to_cpu` do: a checkpoint with
        `tie_word_embeddings` ships no lm_head tensor. A pre-D4 split holds a
        VALID but EMPTY shard for it, so this load SUCCEEDS with `{}` and the
        head is left meta-initialized; a fresh split holds NO shard, so the load
        raises (S10c). `load_from_strategy_or_tied_head` handles both.

        This is the PREFETCH route -- the one the forward takes for any
        non-pinned layer while prefetching is on -- and it was the third path
        with this shape and the only one still unhandled (row 16, 2026-09-07).
        It hid because the head is normally pinned (it is in
        `_init_pinned_layers`' phase-1 list) and so never streams. Measured
        trigger on Llama-3.2-1B: `attn_implementation="sdpa"` charges a
        score-buffer term flash does not, inflating `reserve_bytes` until
        `pinning_budget` is EXACTLY 0 -- nothing pins, the head streams through
        here, and comes back empty. Symptom was logits of std 0.02 against a
        correct 2.21 (uniform noise), while the same checkpoint under
        flash_attention_2 was correct.
        """
        held = _non_expert_tier_hit(self, layer_name)
        if held is not None:
            return held
        tensors = load_from_strategy_or_tied_head(
            self.loader_strategy, self.checkpoint_path, self.layer_names_dict, layer_name)
        # The strategy has a RAM cache of its own (loader_strategy._cache, live on
        # dense models -- is_moe forces its budget to 0). A hit returns with zero
        # disk I/O, so the layer loop must bill it as a cache hit for the same
        # reason _load_non_expert_strategy does; see the comment there.
        if getattr(self, "_layer_from_cache", None) is None:
            self._layer_from_cache = {}
        self._layer_from_cache[layer_name] = self.loader_strategy.cache_hits.get(
            layer_name, False)
        return tensors

    def _load_non_expert_strategy(self, layer_name: str) -> dict:
        """For MoE layers: load only non-expert tensors (~44 MB instead of full layer).

        Results cached in _non_expert_tensor_cache (byte-budgeted LRU).
        After the first token, most non-expert reads are cache hits with no disk I/O.
        On RAM-constrained machines, LRU eviction keeps the working set warm.
        """
        held = _non_expert_tier_hit(self, layer_name)
        if held is not None:
            return held
        # Whether THIS layer's last fetch came from the cache, keyed by layer
        # name so the prefetch thread (which fetches layer i+1 while layer i
        # computes) cannot mis-attribute it. Read by the layer loop below to
        # set LayerTiming.cache_hit: a hit reads nothing from NVMe, and
        # avg_nvme_throughput divides real read time by file_bytes, so a hit
        # reported as a miss inflates the throughput figure -- on both MoE
        # models, from the second token onward.
        if getattr(self, "_layer_from_cache", None) is None:
            self._layer_from_cache = {}
        cache = getattr(self, '_non_expert_tensor_cache', None)
        if cache is not None:
            cached = cache.get(layer_name)
            if cached is not None:
                self._layer_from_cache[layer_name] = True
                return cached
        self._layer_from_cache[layer_name] = False
        from .persist.safetensor_model_persister import load_non_expert_tensors
        from pathlib import Path as _Path
        file_path = str(_Path(self.checkpoint_path) / (layer_name + ".safetensors"))
        result = load_non_expert_tensors(file_path, layer_name, self._expert_offset_index)
        if cache is not None:
            cache.put(layer_name, result)
        return result

    def _fill_non_expert_tier(self, budget_bytes: int) -> None:
        """S14 P: copy what would stream every token into a fixed pinned tier.

        Candidates and order come from tier_candidates; each entry is sized from
        its shard header, so one that does not fit is never read. A tied head
        whose shard is absent or empty is sized from the embedding's header (the
        tied fallback loads the embedding's bytes under the head's name).
        """
        from .non_expert_tier import (NonExpertRamTier, header_tensor_bytes,
                                      tier_candidates, tier_log_lines)
        from .persist.safetensor_model_persister import (load_non_expert_tensors,
                                                         non_expert_ranges)
        names = self.layer_names_dict
        offset_index = getattr(self, "_expert_offset_index", None)
        moe_layers = ({b.layer_name for b in (getattr(self, "_detected_moe_blocks", None) or ())}
                      if offset_index is not None else set())
        resident = set(self.pinned_layer_names) | set(self.non_expert_pinned_layer_names)
        tier = NonExpertRamTier(budget_bytes, pin=torch.cuda.is_available())
        ckpt = Path(self.checkpoint_path)
        for name, kind in tier_candidates(
                self.layer_names, embed=names["embed"], norm=names.get("norm"),
                lm_head=names.get("lm_head"), resident=resident, moe_layer_names=moe_layers):
            path = str(ckpt / (name + ".safetensors"))
            if kind == "non_expert":
                ranges = non_expert_ranges(path, name, offset_index)
                nbytes, count = sum(r[3] for r in ranges), len(ranges)

                def load(p=path, n=name):
                    return load_non_expert_tensors(p, n, offset_index)
            else:
                nbytes, count = header_tensor_bytes(path)
                if count == 0 and name == names.get("lm_head"):
                    nbytes, count = header_tensor_bytes(ckpt / (names["embed"] + ".safetensors"))

                def load(n=name):
                    return load_from_strategy_or_tied_head(
                        self.loader_strategy, self.checkpoint_path, names, n)
            if nbytes <= 0:
                # Nothing to stream and nothing to hold: offering it would print a
                # spurious "0.00 GB/token still stream" warning.
                continue
            tier.offer(name, nbytes, count, load)
        self._non_expert_tier = tier
        for line in tier_log_lines(tier.summary()):
            print(line)

    def _load_tied_lm_head_from_embed(self, layer_name):
        """Load the embedding shard and re-key its tensors as lm_head's."""
        embed_layer_name = self.layer_names_dict['embed']
        # Sometimes layer names are passed with dots depending on the execution context, so strip it for comparison but fetch the exact embed equivalent
        if layer_name.endswith("."):
            embed_layer_name += "."
        load_layer_output = load_layer(self.checkpoint_path, embed_layer_name, self.profiling_mode)

        # Replace the 'model.embed_tokens' prefix with 'lm_head' in the returned state dict
        if self.profiling_mode:
            state_dict, compression_time = load_layer_output
        else:
            state_dict = load_layer_output

        new_state_dict = {}
        for k, v in state_dict.items():
            new_k = k.replace(self.layer_names_dict['embed'], self.layer_names_dict['lm_head'])
            new_state_dict[new_k] = v

        if not new_state_dict:
            # Failing honestly beats degrading silently (CLAUDE.md §5): an
            # unweighted lm_head does not crash, it emits uniform-random
            # logits, which is exactly how bug D1 survived a smoke test.
            raise RuntimeError(
                f"Cannot supply weights for {layer_name}: its shard is empty or missing "
                f"(tied weights) and the embedding shard '{embed_layer_name}' yielded no "
                f"tensors either. The checkpoint split at {self.checkpoint_path} is incomplete.")

        if self.profiling_mode:
            return (new_state_dict, compression_time)
        return new_state_dict

    def load_layer_to_cpu(self, layer_name):
        held = _non_expert_tier_hit(self, layer_name)
        if held is not None:
            return held

        t = time.time()

        # For models with tied weights, the lm_head shard carries no tensors
        # because lm_head is implicitly tied to embed_tokens. Safely fallback to
        # embed_tokens. Both shapes of that count -- an absent shard (raises) and
        # an empty-but-valid one (does NOT raise; see should_use_tied_lm_head).
        _lm_head_name = self.layer_names_dict.get('lm_head')
        try:
            load_layer_output = load_layer(self.checkpoint_path, layer_name, self.profiling_mode)
        except Exception as e:
            if not should_use_tied_lm_head(layer_name, _lm_head_name, None, load_failed=True):
                raise e
            print(f"Failed to load {layer_name}, attempting to use tied weights from {self.layer_names_dict['embed']}. (original error: {repr(e)})")
            load_layer_output = self._load_tied_lm_head_from_embed(layer_name)
        else:
            _loaded = load_layer_output[0] if self.profiling_mode else load_layer_output
            if should_use_tied_lm_head(layer_name, _lm_head_name, _loaded, load_failed=False):
                print(f"{layer_name} shard holds no tensors (tied weights); loading them "
                      f"from {self.layer_names_dict['embed']} instead.")
                load_layer_output = self._load_tied_lm_head_from_embed(layer_name)

        elapsed_time = time.time() - t

        if self.profiling_mode:
            state_dict, compression_time = load_layer_output
            disk_loading_time = elapsed_time - compression_time

            self.profiler.add_profiling_time('load_safe_tensor', disk_loading_time)

            self.profiler.add_profiling_time('compression_time', compression_time)
        else:
            state_dict = load_layer_output

        return state_dict

    def move_layer_to_device(self, state_dict):
        layers = []
        
        # Apply MoE key remapping (checkpoint format -> live model format)
        if getattr(self, "_moe_key_remapper", None) is not None:
            state_dict = self._moe_key_remapper.remap_state_dict(state_dict)
        
        # Apply path remappings to state dict keys so parameter injection succeeds 
        # on architectures heavily wrapped in VLMs (e.g., Gemma4)
        remapped_state_dict = {}
        for param_name, param_tensor in state_dict.items():
            new_param_name = param_name
            for old_path, new_path in getattr(self, "_path_remappings", {}).items():
                if param_name.startswith(old_path):
                    new_param_name = param_name.replace(old_path, new_path, 1)
                    break
            remapped_state_dict[new_param_name] = param_tensor

        for param_name in remapped_state_dict:
            layers.append(param_name)

        _fp8_available = False
        if self.hf_quantizer is not None:
            try:
                from transformers.quantizers.quantizers_utils import get_module_from_name
                from transformers.integrations.finegrained_fp8 import FP8Linear
                _fp8_available = True
            except ImportError:
                pass

        for param_name in layers:
            tensor = remapped_state_dict[param_name]
            if self.hf_quantizer is not None and _fp8_available:
                # _fp8_available is set in the same try that imports both names, so
                # neither can be unbound here -- pylint cannot see that correlation.
                # Suppressed, NOT fixed by hoisting: the imports are optional.
                try:
                    module, _ = get_module_from_name(self.model, param_name)  # pylint: disable=possibly-used-before-assignment
                    is_fp8_module = isinstance(module, FP8Linear)  # pylint: disable=possibly-used-before-assignment
                except Exception:
                    is_fp8_module = False
                target = tensor.to(self.running_device, non_blocking=True) if is_fp8_module \
                    else tensor.to(self.running_device, dtype=self.running_dtype, non_blocking=True)
            else:
                target = tensor.to(self.running_device, dtype=self.running_dtype, non_blocking=True)

            try:
                set_module_tensor_to_device(self.model, param_name, self.running_device, value=target)
            except Exception as e:
                print(f"[Vaayu] Warning: could not inject {param_name}: {e}")

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return layers

    # make GenerationMixin happy
    def can_generate(self):
        return True

    def set_experts_implementation(self, experts_implementation) -> None:
        # Transformers calls this to switch Mixtral between "grouped_mm" / "batched_mm"
        # expert dispatch during decode. Vaayu handles expert dispatch via moe_patch.py,
        # so this is intentionally a no-op.
        pass

    def prepare_inputs_for_generation(
            self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
    ):
        if past_key_values is not None:
            # Capture past length BEFORE normalizing the cache object to None,
            # because Vaayu manages its own KV cache layer-by-layer and does not
            # consume the HF DynamicCache directly.
            past_length = self.get_past_key_values_cache_seq_len(past_key_values)

            # Some generation methods already pass only the last input ID
            if input_ids.shape[1] > past_length:
                remove_prefix_length = past_length
            else:
                # Default to old behavior: keep only final ID
                remove_prefix_length = input_ids.shape[1] - 1

            input_ids = input_ids[:, remove_prefix_length:]

        position_ids = kwargs.get("position_ids", None)
        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1]:]

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and past_key_values is None:
            model_inputs = {"inputs_embeds": inputs_embeds}
        else:
            model_inputs = {"input_ids": input_ids}

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": kwargs.get("use_cache"),
                "attention_mask": attention_mask,
            }
        )
        return model_inputs

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def get_past_key_values_cache_seq_len(self, past_key_values):
        # transformers >= 4.36 returns a DynamicCache object instead of a tuple-of-tuples.
        # Use duck-typing first so this works even if cache_utils failed to import.
        if hasattr(past_key_values, 'get_seq_length'):
            return past_key_values.get_seq_length()
        if cache_utils_installed and isinstance(past_key_values, Cache):
            return past_key_values.get_seq_length()
        return past_key_values[0][0].shape[2]
    def get_sequence_len(self, seq):
        return seq.shape[1]

    def get_rotary_emb(self):
        """Return the model-level rotary embedding module if the architecture exposes one.

        Transformers >= 4.45 computes RoPE once in the top-level model forward and passes
        position_embeddings=(cos, sin) to every decoder layer.  For models that follow this
        pattern the module lives at model.model.rotary_emb.
        """
        try:
            return self.model.model.rotary_emb
        except AttributeError:
            return None

    def _compute_full_position_embeddings(self, position_ids):
        """Compute RoPE (cos, sin) for all positions directly from model config.

        Avoids using the meta-initialized rotary_emb module whose inv_freq buffer
        contains uninitialized CUDA memory after init_empty_weights, which would
        produce garbage / overflowed values and corrupt the hidden states.
        """
        try:
            # Honours partial rotary (rotary_dim < head_dim) — see
            # compute_rope_inv_freq. Emitting a full-head_dim cos/sin here makes
            # apply_rotary_pos_emb rotate dims meant to pass through untouched.
            # And honours rope_scaling: this function is what forward's BATCHED
            # branch computes RoPE with, while every single-stream call goes
            # through _precompute_rope to the model's own rotary module, which
            # applies the scaling. Computing the unscaled formula here made a
            # batched run of a scaled checkpoint decode against frequencies the
            # model never saw — measured 5.89 max|dlogit| against serial on
            # Llama-3.2-1B at N=1 with no padding at all (row 20).
            inv_freq, attention_scaling = compute_rope_params(
                self.config, position_ids.device)
        except AttributeError:
            return None

        inv_freq_expanded = inv_freq[None, :, None].expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()

        with torch.no_grad():
            freqs = (inv_freq_expanded.float() @ position_ids_expanded).transpose(1, 2)
            emb = torch.cat([freqs, freqs], dim=-1)
            cos = (emb.cos() * attention_scaling).to(dtype=self.running_dtype)
            sin = (emb.sin() * attention_scaling).to(dtype=self.running_dtype)
        return cos, sin

    def _precompute_rope(self, position_ids):
        """Return (cos, sin) for every position, or None if this architecture
        computes RoPE inside each decoder layer.

        None is a REAL answer, not a failure: models with no top-level
        rotary_emb expect `get_pos_emb_args` to pass nothing. Precompute
        failure must therefore raise rather than return None — every modern
        decoder layer takes `position_embeddings` as a required argument, so
        returning None on failure surfaces a VRAM exhaustion as
        `...DecoderLayer.forward() missing 1 required positional argument`
        roughly 30 frames away, naming the wrong subsystem (bug D3). The
        handler this replaced printed "RoPE will be computed per-layer"; no
        such per-layer path has ever existed.
        """
        if self.get_rotary_emb() is None:
            return None
        try:
            # Natively bypass init_empty_weights uninitialized buffer by creating a local un-mocked instance.
            # Guarantees perfectly matched dimensionality outputs specific to the framework (e.g. concatenated Llama vs chunked GptOss)
            rotary_emb_cls = type(self.get_rotary_emb())
            # fp32, NOT running_dtype. The module's `inv_freq` is a table of
            # FREQUENCIES, and the angle it produces is freq * position, so a
            # relative error in it grows with the position it multiplies. In bf16
            # (8 mantissa bits) that error is ~1.5e-3, which is invisible at a
            # handful of tokens and is NOT invisible later: measured on
            # gpt-oss-20b 2026-09-21, cos/sin were 0.0039 off stock at position 3
            # (one bf16 ulp) and 0.51 off -- 38 % of full scale -- at position
            # 255, and the model's top-1 token changed. Stock transformers keeps
            # this table in fp32 for every model. The cos/sin THEMSELVES are cast
            # back to the run dtype below, which is what the layers expect.
            real_rotary = rotary_emb_cls(config=self.config).to(
                device=self.running_device, dtype=torch.float32)

            # Provide a dummy sequence tensor; many modern RoPE forwards require x purely for querying .device and .dtype
            dummy_dim = getattr(self.config, "head_dim", None) or self.config.hidden_size // self.config.num_attention_heads
            dummy_x = torch.empty(1, 1, position_ids.shape[1], dummy_dim, device=self.running_device, dtype=torch.float32)

            cos, sin = real_rotary(dummy_x, position_ids)
            return cos.to(self.running_dtype), sin.to(self.running_dtype)
        except Exception as e:
            print(f"Native RoPE instantiation failed ({e}), falling back to manual fallback.")
            try:
                return self._compute_full_position_embeddings(position_ids)
            except Exception as e2:
                # Free what we can so the caller's error path has room to run,
                # then fail honestly (CLAUDE.md §5) with the real cause chained.
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                # Nothing in this message may itself raise: a diagnostic that
                # dies re-creates the very bug it reports (D3).
                _npos = position_ids.shape[1] if position_ids is not None else "unknown"
                raise RuntimeError(
                    f"Could not precompute RoPE position embeddings for "
                    f"{_npos} positions on {self.running_device}. Both the "
                    f"native rotary path (failed: {e}) and the manual computation (failed: "
                    f"{e2}) were exhausted. This is most often VRAM exhaustion — reduce "
                    f"prefill_chunk_size, max_seq_len, or the expert VRAM budget. There is no "
                    f"per-layer RoPE fallback to degrade to."
                ) from e2

    def get_pos_emb_args(self, len_p, len_s):
        # If position_embeddings were pre-computed for the full sequence (new transformers API),
        # slice out just the tokens being processed in this call.
        pos_emb = getattr(self, '_full_position_embeddings', None)
        if pos_emb is not None:
            cos, sin = pos_emb
            return {'position_embeddings': (cos[:, len_p:len_p + len_s], sin[:, len_p:len_p + len_s])}
        return {}

    def get_past_key_value_args(self, past_key_values):
        return {'past_key_values': past_key_values}

    def _protected_pin_bytes(self) -> int:
        """Bytes of weights the reserve floor may not take from the pin budget
        (S15 L-b, user decision 2026-10-01) -- see reserve_floor_bytes.

        0 on a dense load: its floor may still buy context out of pinning (row 8's
        ruling: Llama-3.2-1B context over 19 % decode). On a MoE load the raise
        was meant to land on the expert VRAM cache, never on the weights that
        otherwise stream every token: the shared layers (phase 1 of
        _init_pinned_layers always pins them) plus, when phase 2 runs
        (max_pinned_layers != 0), every layer's non-expert tensors. Read off the
        safetensors headers with the forward's own routed-expert filter
        (r'\\.experts\\.'), so a shared expert counts as non-expert, as the loader
        streams it. File bytes, like the pin planner's own accounting. A TIED
        checkpoint's head is counted at the embedding's bytes (its head shard is
        empty or absent): phase 1 pins a second VRAM copy of the embedding as
        the head, and the plan's own _head_bytes charges it the same.
        DeepSeek-V4: 8.24 GiB."""
        if not getattr(self, "is_moe", False):
            return 0
        import re
        ckpt = Path(self.checkpoint_path)
        d = self.layer_names_dict
        total = sum(_safetensors_tensor_bytes(ckpt / f"{d[k]}.safetensors")
                    for k in ("embed", "norm", "lm_head"))
        if getattr(self.config, "tie_word_embeddings", False):
            total += (_safetensors_tensor_bytes(ckpt / f"{d['embed']}.safetensors")
                      - _safetensors_tensor_bytes(ckpt / f"{d['lm_head']}.safetensors"))
        if self.max_pinned_layers != 0:
            routed = re.compile(r"\.experts\.")
            prefix = d["layer_prefix"] + "."
            total += sum(_safetensors_tensor_bytes(ckpt / f"{n}.safetensors", skip=routed)
                         for n in self.layer_names if n.startswith(prefix))
        return total

    def _attention_modules_by_class(self) -> list:
        """The first `self_attn` of each distinct attention class, in layer
        order -- read off the module tree, not an architecture name (§5)."""
        layers = self.model
        for name in self.layer_names_dict["layer_prefix"].split("."):
            layers = getattr(layers, name)
        seen, found = set(), []
        for layer in layers:
            attn = getattr(layer, "self_attn", None)
            if attn is not None and type(attn) not in seen:
                seen.add(type(attn))
                found.append(attn)
        return found

    def attention_score_cost(self) -> "tuple[float, float, str]":
        """(bytes per score element, bytes per key, source) the VRAM plan
        charges one attention forward (S14 3c).

        flash/sdpa: the kernel table (vram_plan.SCORE_ELEM_BYTES) -- kernel
        constants, unchanged. Eager (and any unknown kernel): MEASURED on this
        load's own attention code (vaayu/eager_attn_cost.py), because eager's
        buffers live in each model's own `eager_attention_forward` and differ
        by model -- 6.0 B/score-element on gpt-oss-20b against 10.0 on the
        Llamas, where the table charged every eager load sdpa's 10.9. Any
        failure falls back to that table value, with the reason, so a failure
        is exactly the behaviour before 3c. Subclasses whose attention is not
        transformers' eager (DeepSeek-V4) override this."""
        from .vram_plan import score_elem_bytes
        impl = self._active_attn_impl
        table = score_elem_bytes(impl)
        if impl in ("flash_attention_2", "sdpa"):
            return table, 0.0, "kernel table"
        try:
            from . import eager_attn_cost
            per_elem, per_key, measured_on = eager_attn_cost.measure_eager_attention_cost(
                self._attention_modules_by_class(),
                rope_fn=self._precompute_rope,
                make_cache=lambda: FP8DynamicCache(quantize=False),
                mask_fn=build_eager_causal_mask,
                device=torch.device(self.running_device),
                dtype=self.running_dtype)
            return per_elem, per_key, f"measured on {measured_on}"
        except Exception as e:
            # D3: the measurement must never fail the load.
            # One line: CUDA OOM / solver errors are multi-line.
            _reason = (str(e).splitlines() or [""])[0][:200]
            return table, 0.0, f"kernel table: measurement failed ({type(e).__name__}: {_reason})"
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def layer_attention_window(layer) -> "int | None":
        """This layer's attention window, or None if it attends everything.

        Read off the attention module, which is where transformers puts it
        (`self.sliding_window = config.sliding_window if layer_type ==
        "sliding_attention" else None`), so any architecture that mixes windowed
        and full layers is covered without naming one.
        """
        window = getattr(getattr(layer, "self_attn", None), "sliding_window", None)
        return int(window) if isinstance(window, int) and window > 0 else None

    def _windowed_mask(self, mask, window: int):
        """`mask` with everything older than `window` keys also masked out.

        transformers builds a SECOND mask for the windowed layers and hands each
        layer the one its type asks for; Vaayu's loop calls the layers itself, so
        it has to do the same or a windowed layer attends its whole history. The
        overlay is transformers' own rule -- attend iff `kv_idx > q_idx - window`
        (`masking_utils.sliding_window_overlay`).

        Cached for the duration of ONE forward: every layer of a given type is
        handed the same mask object, so the overlay is computed once and reused
        across them. The cache key includes the mask OBJECT, not just its shape:
        a batched padding mask (`build_batch_attention_mask`) differs in content
        between requests at identical shape and dtype, and a shape-only key would
        hand request B the overlay built on request A's padding.
        """
        q_len, size = mask.shape[-2], mask.shape[-1]
        key = (window, q_len, size, mask.dtype, str(mask.device))
        cached = getattr(self, "_windowed_mask_cache", None)
        if cached is not None and cached[0] == key and cached[2] is mask:
            return cached[1]
        # Rectangular (S14 3c): both mask builders hand over only the bottom
        # q_len rows, so row r is query position size - q_len + r. A square
        # (q_len == size) is today's arange on both axes, unchanged.
        k_idx = torch.arange(size, device=mask.device)
        q_idx = torch.arange(size - q_len, size, device=mask.device)
        too_old = (k_idx[None, :] <= (q_idx[:, None] - window))[None, None]
        blocked = (False if mask.dtype == torch.bool
                   else torch.finfo(mask.dtype).min)
        out = mask.masked_fill(too_old, blocked)
        self._windowed_mask_cache = (key, out, mask)
        return out

    def get_attention_mask_args(self, full_attention_mask, len_p, len_s, layer=None):
        from .windowed_kv import sdpa_window_mask, window_stored_keys
        window = self.layer_attention_window(layer) if layer is not None else None
        stored = window_stored_keys(self, layer, window, len_p, len_s)
        if full_attention_mask is None:
            # No explicit mask: flash gets the window through the attention
            # module's own `sliding_window` argument. sdpa's implicit causal mask
            # has none, so a windowed layer running more than one query gets an
            # explicit one here (row 47's G4 follow-up, closed by S35).
            if (window is None or len_s <= 1
                    or getattr(self, "_active_attn_impl", None) != "sdpa"):
                return {}
            keys = stored if stored is not None else len_p + len_s
            return {'attention_mask': sdpa_window_mask(
                window, len_s, keys, torch.device(getattr(self, "running_device", "cpu")))}
        if window is not None:
            full_attention_mask = self._windowed_mask(full_attention_mask, window)
        # A layer the cache stores at window length is handed only its last keys
        # (S35); every other layer the whole bottom-right block, as before.
        keys = stored if stored is not None else len_p + len_s
        return {'attention_mask': full_attention_mask[:, :, -len_s:, -keys:]}

    def get_position_ids_args(self, full_position_ids, len_p, len_s):

        return {'position_ids': full_position_ids[:, len_p:len_p + len_s]}


    def run_lm_head(self, layer, seq):
        return layer(seq).float()

    def run_norm(self, layer, seq):
        return layer(seq)

    def run_embed(self, layer, seq):
        """The embedding's output, for architectures that reshape it.

        Mirrors `run_norm` and `run_lm_head`: the layer-major loop calls the
        embedding itself, so a model whose residual stream is not
        `[b, s, hidden]` has nowhere else to say so. DeepSeek-V4 carries
        `hc_mult` copies of the residual and expands here; every other model
        takes this identity default and is unchanged.
        """
        return layer(seq)

    def _chunked_prefill(
        self,
        input_ids: torch.LongTensor,
        attention_mask,
        use_cache: bool,
        output_attentions: bool,
        output_hidden_states: bool,
        return_dict: bool,
        past_key_values=None,
    ):
        chunk_size = self.prefill_chunk_size
        total_len  = input_ids.shape[1]
        n_chunks   = (total_len + chunk_size - 1) // chunk_size
        if n_chunks > 1:
            from .recurrent_state import continuation_refusal
            _refusal = continuation_refusal(
                past_key_values, getattr(self, "_state_continuation_layers", 0))
            if _refusal is not None:
                raise NotImplementedError(f"Chunked prefill refused: {_refusal}")
        print(f"[Vaayu] Chunked prefill: {total_len} tokens → {n_chunks} chunks of {chunk_size}")

        # Layer-major path (MoE): chunks become batch elements of ONE forward, so
        # every expert is read once per prefill instead of once per chunk (a
        # chunk-major 4k prompt otherwise re-reads the full expert set 8x).
        # Falls back to the legacy per-chunk loop for non-MoE, explicit-mask
        # attention, or hidden-state/attention outputs.
        if (getattr(self, 'is_moe', False)
                and self._active_attn_impl in ("flash_attention_2", "sdpa")
                and not output_attentions and not output_hidden_states):
            chunks = [input_ids[0, s:min(s + chunk_size, total_len)]
                      for s in range(0, total_len, chunk_size)]
            self._chunk_major_lens = [int(c.shape[0]) for c in chunks]
            self._chunk_major_n = len(chunks)
            try:
                output = self.forward(
                    input_ids=chunks,        # list of 1-D chunk tensors
                    past_key_values=past_key_values,
                    use_cache=True,
                    return_dict=True,
                )
            finally:
                self._chunk_major_lens = None
                self._chunk_major_n = None
                # Defensive: if an exception unwound mid-layer, moe_patch.py's
                # last-chunk teardown never ran, leaving a stale per-eidx GPU
                # retention dict from an aborted layer. Clear it here too so a
                # later forward can't mistake it for the current layer's cache.
                self._chunk_major_gpu = None
                self._chunk_major_gpu_bytes = 0
            if not return_dict:
                return tuple(v for v in [
                    output.logits,
                    output.past_key_values if use_cache else None,
                    output.hidden_states,
                    output.attentions,
                ] if v is not None)
            if not use_cache:
                output.past_key_values = None
            return output

        output = None

        for start in range(0, total_len, chunk_size):
            end        = min(start + chunk_size, total_len)
            chunk_ids  = input_ids[:, start:end]
            chunk_mask = attention_mask[:, :end] if attention_mask is not None else None

            output = self.forward(
                input_ids=chunk_ids,
                attention_mask=chunk_mask,
                past_key_values=past_key_values,
                use_cache=True,  # must accumulate KV cache across chunks regardless of caller's use_cache
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=True,
            )
            past_key_values = output.past_key_values

            if torch.cuda.is_available():
                # RUNNING high-water mark across the whole prefill, not this
                # chunk's own peak: max_memory_allocated() is one PROCESS-GLOBAL
                # counter, and it is deliberately NOT cleared here. Clearing
                # it per chunk truncated every external measurement of a
                # chunked prefill to its final chunk -- which is how every dense point in
                # scripts/fit_vram_calibration.py's MEASURED table came to be a
                # last-chunk peak (llama-3.2-1b at S=32768: 2.409 GB recorded,
                # 8.13 GB actual). The counter belongs to whoever called
                # torch's peak-stats reset last; the engine must not touch
                # it. (Naming that function literally here would trip the
                # package-wide scan in tests/test_vram_peak_measurement.py.)
                peak = torch.cuda.max_memory_allocated() / 1e9
                print(f"[Vaayu] Chunk [{start}:{end}] done — peak VRAM: {peak:.2f} GB")

        if not return_dict:
            return tuple(v for v in [
                output.logits,
                output.past_key_values if use_cache else None,
                output.hidden_states,
                output.attentions,
            ] if v is not None)
        if not use_cache:
            output.past_key_values = None
        return output

    def _rebase_expert_tier(self, shrink_only: bool = False) -> Optional[int]:
        """D2: re-apply the load-time tier inequality against driver-free VRAM
        measured NOW (the prefill->decode boundary), so the tier fills only into
        what is really free. `ExpertVRAMCache.put` is budget-only and a long
        prefill has spent VRAM the load could not foresee. Returns the budget set,
        or None when it did nothing (no CUDA, or no tier -- dense).

        Deliberately no `empty_cache()` before reading free: the reserved-but-
        unallocated bytes there belong to other streams (the decode graphs') and
        are not reachable by the allocation that fails. Sized against the PLANNED
        ceiling every time, so repeated requests never ratchet the tier down.

        `shrink_only=True` skips the GROW branch (the refund of an outstanding
        cut). The decode-graph belt's make-room passes it: the boundary re-base's
        own `empty_cache()` is what makes MORE free show up on the belt's re-read,
        and a grow there would hand the tier back the very bytes the belt is
        making room for. The boundary keeps the bidirectional behaviour the
        refund machinery is built around."""
        tier = getattr(self, "_expert_vram_cache", None)
        if (tier is None or not torch.cuda.is_available()
                or getattr(self, "_elastic_tier", None) is not None):
            # The elastic tier owns the budget per request (its grant covers the
            # first decode forward); a re-fit here would bypass its callback.
            return None
        from .vram_plan import rebased_tier_budget
        _free = int(torch.cuda.mem_get_info()[0])
        _old = int(tier.budget_bytes)
        _usage = int(tier.current_usage)
        _margin = self._expert_tier_margin_bytes
        _target = rebased_tier_budget(
            free_bytes=_free, tier_usage=_usage,
            planned_budget=self._expert_tier_planned_budget,
            margin_bytes=_margin)
        # RELATIVE: other writers (decode-graph pool charge, admission cap) lower
        # budget_bytes too; only ever refund what THIS re-base took.
        _new = _old
        if _target < _old:
            _new = _target
            self._rebase_cut = getattr(self, "_rebase_cut", 0) + (_old - _target)
            tier.set_budget(_new)
            # Eviction only frees whole 20 MiB segments (partial-free physics):
            # realise them now so the driver sees the bytes.
            torch.cuda.empty_cache()
        elif not shrink_only and _target > _old and getattr(self, "_rebase_cut", 0):
            _give = min(self._rebase_cut, _target - _old)
            _new = _old + _give
            tier.set_budget(_new)
            self._rebase_cut -= _give
        _mib = 1024.0 ** 2
        print(f"[Vaayu-VRAM] tier re-base: driver-free {_free / _mib:.0f} MiB, "
              f"margin {_margin / _mib:.0f} MiB, "
              f"budget {_old / _mib:.0f} -> {_new / _mib:.0f} MiB "
              f"(planned {self._expert_tier_planned_budget / _mib:.0f} MiB)")
        if _new == 0 and _usage == 0 and not getattr(self, "_rebase_warned", False):
            self._rebase_warned = True
            print("[Vaayu-VRAM] WARNING: driver-free VRAM at the prefill->decode "
                  "boundary is below the tier margin and the tier is empty; "
                  "nothing to evict, the tier stays at 0 for this request")
        return _new

    def _admit_prefix_restore(self, prompt_len: int, match_len: int,
                              cap_start: int, n_kv_layers: int, *,
                              compressed: bool) -> bool:
        """Charge a prefix-HIT restore (and its tail prefill) against driver-free
        VRAM, yielding expert-tier bytes for exactly what it needs. True = the
        restore may proceed, False = decline (fall back to a full prefill).

        Priced on what a HIT actually RUNS, from values a peek supplies without
        allocating (`PrefixCacheStore.peek_restore`):

        * the tail prefill -- `prompt_len` total context, RESUMING at
          `min(match_len, cap_start)` done (an entry's `token_ids` run one past
          its cache, and `crop` is length-only with a `min`, so the loop resumes
          at the cache's length) and `cap_start` capacity, under the KV ceiling
          the restored cache will be given. Charging a cold prefill of the whole
          prompt (what this did until 2026-12-07) over-priced the KV by the
          whole matched prefix and declined HITs that fit.
        * the expert retention that tail prefill will take -- the tier's
          PLANNED budget, not its momentarily-capped `budget_bytes`, since the
          refund restores the planned figure before the tail reads an expert.
          It rides `resident_expert_bytes`, which `_peak_transient_bytes`
          already charges as a MAX against the last chunk's logits: the two
          never coexist (retention is dropped at a layer's last chunk call,
          the logits are materialised afterwards in the lm_head).
        * `compressed` only: the rebuild's own peak inside `lookup`, which
          likewise precedes the first tail chunk and so is a MAX, not a sum --
          the entry's full bf16 KV plus `_reconstruct_split`'s per-layer
          intermediates. It is the term that stops a short tail on a huge
          entry from being under-priced. `n_kv_layers <= 0` means the cache
          could not report its KV layers, and the per-layer refinement is
          SKIPPED rather than divided by.

        A no-op (True) with no CUDA, an elastic tier (it owns the budget per
        request) or no plan shape -- a diagnostic never becomes the crash. With
        no tier (a dense load) there is nothing to evict, so DECLINE is the only
        action available: only the rebuild's EXCESS over the prefill already
        admitted upstream is priced, and a zero excess asks for nothing new and
        reads no CUDA at all.

        The budget is capped to the tier's post-eviction usage ONLY after the
        eviction covered the need; a decline leaves the budget alone, because the
        full re-prefill that follows needs its retention budget. The cut is added
        to `_rebase_cut` (relative, like `_rebase_expert_tier`) so the next
        boundary re-base or the refund hook hands it back."""
        # `_adopt_prefix_hit` clamps the match to prompt_len - 1 AFTER admission
        # (a tail of at least one token always runs), so price that: a full-prefix
        # match would otherwise price an empty prefill, i.e. ZERO.
        match_len = min(int(match_len), int(prompt_len) - 1)
        tier = getattr(self, "_expert_vram_cache", None)
        shape = getattr(self, "_vram_shape", None)
        if (shape is None or not torch.cuda.is_available()
                or getattr(self, "_elastic_tier", None) is not None):
            return True
        import dataclasses
        from .vram_plan import predict_peak_vram
        _mib = 1024.0 ** 2
        # D3: a diagnostic must never be the crash. A failed reading or eviction
        # resolves to DECLINE, not admit: declining costs a full re-prefill (slow,
        # safe), admitting on a reading we do not have is the OOM this guard exists
        # to stop. Everything that can raise sits BEFORE the `_rebase_cut` update,
        # and `set_budget` is the last raising call, so a raise in the guard's own
        # code leaves no cut applied and none recorded. (A raise INSIDE `set_budget`
        # is the tier's own to keep atomic; this guard does not claim it.)
        try:
            # Retention rides the term _peak_transient_bytes already keeps for a
            # retained layer, so it arrives as a MAX against the last chunk's
            # logits and nothing in vram_plan has to learn about the tier.
            retention = (0 if tier is None
                         else int(getattr(self, "_expert_tier_planned_budget", 0)))
            # KV spill: without the landing buffers allocated at load, as
            # _assert_context_fits_once charges it (spill_admission_shape).
            prefill_need = int(predict_peak_vram(
                spill_admission_shape(self, dataclasses.replace(
                    shape, N=1,
                    resident_expert_bytes=max(int(shape.resident_expert_bytes),
                                              retention))),
                int(prompt_len),
                start_done=min(int(match_len), int(cap_start)),
                start_cap=int(cap_start),
                cap_ceiling=planned_cap_ceiling(self)))
            # A compressed entry is rebuilt inside `lookup`, BEFORE the first tail
            # chunk -- so its peak is a MAX against the prefill's too, not a sum.
            # It holds the entry's whole bf16 KV plus the transient of
            # `turboquant.reconstruct` for the one K (or V) tensor in hand. Per
            # ELEMENT of that tensor the buffers live at the peak are
            # (turboquant.py): idx `unpack_codes(..).long()` int64 8 B (:198);
            # `out` = codebook.float()[idx] @ rot.T float32 4 B (:199); the
            # unpacked signs `s` float32 4 B (:201, :167-169); `s @ gauss.T`
            # float32 4 B (:203); one more float32 temp for the add / norm
            # product 4 B (:203-204) = 24 B, against bf16's 2 B per element.
            # So the transient is 12x ONE tensor's bf16 size, and one tensor is
            # entry / (2 * n_kv_layers) (K and V per layer). Rounded UP: an
            # over-price declines a HIT that fits, an under-price OOMs one that
            # does not. An unreported layer count drops the transient rather
            # than dividing by it.
            rebuild_need = 0
            if compressed:
                entry_bytes = int(shape.kv_per_token * int(cap_start))
                transient = 0
                if int(n_kv_layers) > 0:
                    # 24 B/element is the DERIVED figure (the widths above) and
                    # it measures SHORT: the real allocator peak is 27.1876
                    # B/elem at n_kv_layers=16 and 29.0949 at 80 (2026-12-09,
                    # docs/2026-12-09-dense-prefix-rebuild-pricing-RESULTS.md),
                    # 13-21 % optimistic, and optimistic is the OOM direction.
                    # The shortfall is not one factor: at fixed n the measured
                    # transient is exactly proportional to the entry, but the
                    # constant RISES with n (the two points fit
                    # entry*(6.678/n + 0.007447)), so a flat multiplier fails at
                    # a layer count neither point covers. Charge 28 B/element
                    # (7/n of the entry, over the measured 6.678/n) PLUS
                    # entry/128 (0.78125 %, over the measured 0.7447 %): each
                    # term dominates its measured counterpart, so the figure is
                    # an over-price at both geometries (+4.8 % headroom each)
                    # and stays one at every n. Settling the true form in n
                    # needs a THIRD dense n_kv_layers and there is no third
                    # dense checkpoint on this box.
                    _bytes_per_elem_peak = 28       # measured floor, not the derived 24
                    _bf16_bytes_per_elem = 2
                    _entry_fraction_divisor = 128   # the n-independent term
                    transient = (-(-entry_bytes * _bytes_per_elem_peak
                                   // (_bf16_bytes_per_elem * 2 * int(n_kv_layers)))
                                 + -(-entry_bytes // _entry_fraction_divisor))
                # KV spill: only the capped share of the entry stays resident.
                # The transient above is NOT capped: it is one layer's K or V
                # tensor, the same size whether or not other layers spilled, so
                # pricing it off the capped figure would under-price (OOM).
                # And the spilled layers' tails, which from_spill_state puts on
                # the device before the resident layers are rebuilt; not the
                # landing buffers, allocated at load (spill_admission_shape).
                resident, tails = entry_bytes, 0
                if shape.kv_vram_cap_bytes > 0:
                    resident = min(entry_bytes, int(shape.kv_vram_cap_bytes))
                    tails = int(spill_admission_shape(self, shape).spill_staging_bytes)
                rebuild_need = resident + transient + tails
            need = max(prefill_need, rebuild_need)
            margin = int(getattr(self, "_expert_tier_margin_bytes", 0))
            try:
                entry = f"{int(shape.kv_per_token * int(cap_start)) / _mib:.0f} MiB"
            except Exception:              # noqa: BLE001
                entry = "unknown"
            # The components, so a logged need can be checked by hand.
            detail = (f"max(prefill {prefill_need / _mib:.0f}, rebuild "
                      f"{rebuild_need / _mib:.0f}) MiB, retention "
                      f"{retention / _mib:.0f} MiB, match {int(match_len)}/"
                      f"{int(prompt_len)}, entry {entry}")
            if tier is None:
                # Tier-less (dense): nothing to evict, so DECLINE is the only
                # action available -- and the only NEW exposure a rebuild adds is
                # its EXCESS over the prefill `_assert_context_fits` already
                # admitted upstream. That upstream check prices the window
                # through `admission_headroom`, which counts the reusable
                # reserved pool; `mem_get_info` is a DRIVER call and cannot see
                # that pool, so pricing the whole `need` here declines a HIT the
                # card is already running: measured on Llama-3.3-70B-exl3, need
                # 3,484,346,172 + margin against a driver-free of only
                # 904,724,480 held down by 15,015,608,320 reserved-but-
                # unallocated bytes -- TTFT 3.685 -> 80.171 s (21.8x) for
                # nothing. A zero excess asks for nothing new and is admitted
                # without reading the driver at all; a real excess carries the
                # same hardware margin as the tier path (the
                # _RESIDENCY_FIRST_PIN_MARGIN_BYTES floor reached through
                # _expert_tier_margin_bytes): same card, same allocator.
                delta = max(0, rebuild_need - prefill_need)
                if delta == 0:
                    return True
                free_now = int(torch.cuda.mem_get_info()[0])
                if delta + margin <= free_now:
                    return True
                print(f"[Vaayu-VRAM] prefix restore declined: no expert tier to "
                      f"evict, rebuild excess {delta / _mib:.0f} MiB + margin "
                      f"{margin / _mib:.0f} MiB over driver-free "
                      f"{free_now / _mib:.0f} MiB ({detail})")
                return False
            target = need + margin
            free_before = int(torch.cuda.mem_get_info()[0])
            if target <= free_before:
                return True
            tier.evict_until_free(target)
            free_after = int(torch.cuda.mem_get_info()[0])
            if free_after < target:
                print(f"[Vaayu-VRAM] prefix restore declined: need {need / _mib:.0f} MiB "
                      f"+ margin {margin / _mib:.0f} MiB, driver-free "
                      f"{free_before / _mib:.0f} -> {free_after / _mib:.0f} MiB after "
                      f"eviction ({detail})")
                return False
            # Cap inline, NOT through cap_tier_after_admission_eviction. `min(before,
            # usage)` is kept: with the tier not full, only the usage left after the
            # eviction satisfies the budget inequality, and a bare set_budget(usage)
            # could RAISE the budget and make the cut negative. The helper's layer-range
            # re-derivation (set_tier_layer_range) is dropped on purpose: this cut is
            # TEMPORARY, and the refund / re-base paths widen the budget with a bare
            # set_budget and never widen the range, so narrowing it here would be
            # permanent (measured: 39/62 layers for the rest of the process, ~4 GB of
            # budget unreachable). What it trades: between the cut and the refund the
            # tier holds a small budget over a full range and self-evicts, as `main`
            # already does at a small budget; the arm measured that window at ~0 ms.
            before = int(tier.budget_bytes)
            after = min(before, int(tier.current_usage))
            tier.set_budget(after)
        except Exception as _e:            # noqa: BLE001
            print(f"[Vaayu-VRAM] prefix restore declined: admission failed with "
                  f"{type(_e).__name__}: {_e}")
            return False
        self._rebase_cut = getattr(self, "_rebase_cut", 0) + (before - after)
        print(f"[Vaayu-VRAM] prefix restore admitted: need {need / _mib:.0f} MiB "
              f"+ margin {margin / _mib:.0f} MiB, driver-free {free_before / _mib:.0f}"
              f" -> {free_after / _mib:.0f} MiB, tier budget {before / _mib:.0f}"
              f" -> {after / _mib:.0f} MiB ({detail})")
        return True

    def _release_failed_forward(self, held, batch, exc=None) -> None:
        """D2 (c): hand back what a forward that is dying still holds on the
        device -- the streamed layer's weights (its `free_from_gpu` sits after the
        compute, so a raise skips it), the hidden states, and the allocator's
        cache. Best-effort and silent on failure: it runs while another error is
        propagating and must never replace it. A no-op on CPU, and on a dense
        model (no tier is touched here; the tier's budget is `_refund_expert_tier`'s).

        The streamed layer's weights are freed on EVERY exit. The gc + empty_cache
        runs only for a memory-class failure (anywhere in `exc`'s cause chain,
        decode_graphs' predicate): a client disconnect (GeneratorExit /
        CancelledError) is routine here, and a gc.collect() per cancellation on a
        gc-frozen server is the cost the freeze exists to avoid."""
        try:
            if held is not None:
                _layer, _moved = held
                self.loader_strategy.free_from_gpu(
                    self.model, _layer, _moved, self.hf_quantizer)
        except Exception as _e:            # noqa: BLE001
            print(f"[Vaayu-VRAM] WARNING: releasing the failed layer's weights "
                  f"raised {type(_e).__name__}: {_e}")
        try:
            # `batch` may be a container the caller owns; harmless, the forward
            # re-raises straight after this. A raise here is reported below as
            # "emptying the allocator", so keep `clear()` to a plain list/dict.
            batch.clear()
            # A private predicate shared across modules on purpose: one definition of
            # "memory-class" for the belt and for this release.
            from .decode_graphs import _is_memory_error
            _seen, _x, _mem = set(), exc, False
            while _x is not None and id(_x) not in _seen and not _mem:
                _seen.add(id(_x))
                _mem = _is_memory_error(_x)
                _x = _x.__cause__ or _x.__context__
            if _mem:
                clean_memory()
        except Exception as _e:            # noqa: BLE001
            print(f"[Vaayu-VRAM] WARNING: emptying the allocator after a failed "
                  f"forward raised {type(_e).__name__}: {_e}")

    def _refund_expert_tier(self) -> Optional[int]:
        """D2: hand the re-base's outstanding cut back at the FIRST prefill pass
        of a new request. Returns the budget set, or None when it did nothing
        (no CUDA, no tier, an elastic tier, or nothing outstanding).

        The cut `_rebase_expert_tier` makes at request N's prefill->decode
        boundary protects N's decode, but left in force it is also the budget
        request N+1's PREFILL runs under -- the one phase that cannot afford a
        half-size tier, since prefill routes ~every expert and every miss is a
        disk read. Measured on MiniMax-M2.7 at 21,551 tokens: refunding only at
        the NEXT boundary (too late) cost warm TTFT 129.22 -> 219.05 s mean over
        six sessions, with budget-vs-TTFT Spearman -0.9856 (pooled RANK
        correlation over all six sessions) and misses -> bytes -> TTFT
        r = 1.000 / 0.997 (Pearson, linear); decode was unaffected. (The
        Pearson -0.9978 quoted in the evidence document is budget-vs-TTFT
        within the five CUT sessions only, n=5 over four distinct budgets, with
        budget confounded with session order: the causal evidence is the
        `8cbad32` control plus warm3's recovery, not either coefficient.)
        Refunding here is `8cbad32`'s proven warm behaviour (full budget through
        every prefill, 6/6 served over eighteen sessions) plus the cold
        protection, since the boundary still cuts afterwards.

        RELATIVE, like `_release_pool`'s refund (decode_graphs.py): on top of the
        budget as it stands NOW, never an absolute `set_budget` to the plan --
        another writer (the decode-graph pool charge, an admission cap) may have
        lowered it since, and an absolute restore would hand back bytes the card
        no longer has (S19 vi).

        LIMITATION: a request with no prefill pass at all -- a 100% prefix hit
        runs its single position as a DECODE pass -- never reaches THIS hook.
        This hook serves library callers; the server's gates cover that case:
        `BatchScheduler._run` (the live gate every served request passes) and
        `EngineHandle.slot()` (public API, no production caller) both call the
        refund before the generation, whether or not a prefill pass follows."""
        tier = getattr(self, "_expert_vram_cache", None)
        _cut = int(getattr(self, "_rebase_cut", 0) or 0)
        if (tier is None or _cut <= 0 or not torch.cuda.is_available()
                or getattr(self, "_elastic_tier", None) is not None):
            return None
        _old = int(tier.budget_bytes)
        _new = _old + _cut
        tier.set_budget(_new)
        self._rebase_cut = 0           # consumed: a second prefill refunds nothing
        _mib = 1024.0 ** 2
        print(f"[Vaayu-VRAM] tier refund: budget {_old / _mib:.0f} -> "
              f"{_new / _mib:.0f} MiB (+{_cut / _mib:.0f} MiB the re-base took, "
              f"returned for this request's prefill)")
        return _new

    def _pool_bytes_per_token(self) -> Optional[float]:
        """Host bytes ONE token of a NEW pooled entry costs, or None when
        neither figure can be had. Derived, never a literal (CLAUDE.md §5).

        Measured first, because it is what the pool actually charges: the
        pool's `measured_bytes_per_token()` is total bytes over total tokens
        across its live entries, so it carries this model's compression and its
        fixed per-layer state at the ratio they really arrive in. The analytic
        figure over-states a compressed pool by ~1.63x (2.000 vs ~1.19
        B/element under PREFIX_COMPRESS=9), which at the pressure point is a
        whole session of needless eviction. It is None exactly when the pool
        holds no tokens -- every request until the first store() -- so the
        fallback is the same analytic per-token KV figure the VRAM plan uses.

        The pool's `fixed_bytes_per_entry()` is deliberately NOT added on top.
        It is None precisely when this method would need it (it is a residual
        of the pool's OWN entries, and an empty pool has none), and when it is
        available the measured rate above has already folded that term in
        proportionally -- adding it there would charge a new entry's fixed
        state twice. What is left is the same prediction error store()'s
        pre-copy eviction carries, `F * (len / mean_len - 1)` for the one fixed
        term F: bounded by ONE such term, not scaling with context, and
        under-predicting only for a shorter-than-average entry."""
        pool = getattr(self, "_prefix_cache", None)
        if pool is None:
            return None
        _rate = pool.measured_bytes_per_token()
        if _rate:
            return float(_rate)
        try:
            _kv = int(self.pooled_kv_bytes_per_token())
        except Exception:          # noqa: BLE001
            return None            # D3: a sizing helper must not become the crash
        return float(_kv) if _kv > 0 else None

    def _rebudget_prefix_pool(self, *, incoming_tokens: int = 0,
                              protect=()) -> Optional[int]:
        """Re-size the cross-turn prefix pool against a LIVE memory basis, and
        make room for the request about to run. Returns the new standing
        budget, or None when it did nothing -- there is no pool to budget, or
        the budget did not move and nothing was evicted. Same
        return-None-when-it-did-nothing shape as `_refund_expert_tier` above
        (spec §7.2), so a caller can tell a real re-budget from a no-op without
        comparing numbers it would have to read back off the pool.

        The bug this closes, measured: the pool's budget is chosen ONCE at load
        (`__init__`'s `compute_prefix_cache_budget(effective_available_bytes())`)
        and nothing re-checks it, so a pool sized while the box was quiet keeps
        holding those bytes after it stops being quiet. In
        `logs/run-2026-12-04T08-38-15Z` a 27,725-token store() copied on top of
        a pool already at budget and the process was SIGKILLed at 28.25 GB of a
        30.06 GB cgroup cap. Task 3 made store() evict BEFORE its host copy;
        this is what tells the pool its room shrank at all.

        THE ADD-BACK. `steady = compute_prefix_cache_budget(basis + pool_cur)`.
        The pool's entries are resident, so a fresh basis already counts them as
        unavailable; sizing the pool from that number alone walks its own budget
        towards zero as it fills -- a pool that, once full, can never be
        refilled. Adding its own bytes back makes the answer stable
        (cap - everything else - reserve) however full it is. Mirror of D2's
        trap: size off MEASURED free, with what the consumer itself holds
        accounted for.

        EVICT ONLY WHEN THE CAP BINDS. `effective_available_bytes()` returns
        plain host-available on an uncapped box, where it moves with page cache
        and every other desktop process. Cutting on that would hand cross-turn
        reuse -- the top TTFT lever for this workload (CLAUDE.md §0) -- to
        noise, for every user who does not run under systemd. So the standing
        budget always tracks the basis (growth is wanted: a bigger box should
        use more), but the request's cut is applied only when there IS a cgroup
        cap and that cap is the binding term (`basis < host available`). The
        host reading is taken BEFORE the basis on purpose: either order is one
        read behind the other, and this one errs towards "binding" while memory
        is being consumed rather than while it is being freed.
        LIMITATION, stated rather than hidden: a FALLING basis still lowers the
        standing budget on an uncapped box, and `set_budget` holds the pool at
        its budget, so a large enough fall evicts there too. What the binding
        test prevents is the per-request cut, which is the part that would fire
        on every request.

        NO REFUND BOOKKEEPING, unlike `_refund_expert_tier` above: each call
        recomputes `steady` from scratch and the pool refills to it through the
        next store(), so there is nothing outstanding to hand back. Idempotent.

        Model-agnostic: the pool is shared by MoE and dense alike, so nothing
        here branches on `is_moe`, the quant format or the compute device, and
        every byte figure is derived."""
        import psutil

        pool = getattr(self, "_prefix_cache", None)
        if pool is None:
            return None
        _host_avail = int(psutil.virtual_memory().available)
        basis = effective_available_bytes()
        pool_cur = pool.resident_bytes()      # NOT under its lock: non-reentrant
        steady = compute_prefix_cache_budget(basis + pool_cur)
        _rate = self._pool_bytes_per_token()
        _cut = int(max(0, int(incoming_tokens)) * _rate) if _rate else 0
        _spill_plan = getattr(self, "_kv_spill_plan", None)
        if _spill_plan is not None:
            # KV spill: the incoming entry's RAM stops growing once its layers
            # spill (resident rings at most the KV cap, plus tails), so a
            # per-token rate over-states a long one. The same bound the floor
            # WARNING uses (prefix_pool_entry_bytes).
            _cut = min(_cut, int(_spill_plan.pooled_entry_bound(
                len(self._kv_spill_pinned), max(0, int(incoming_tokens)))))
            # Its host ring is page-locked only while held (Task 11a). Not held, the
            # basis counts its bytes as free, and a hold during this request adds
            # the ring less what the RAM layer cache evicts for it: shrink(ring)
            # lowers the budget by the ring (below zero if need be) and evicts down
            # to it, but can evict only what is stored. So the hold adds
            # min(ring, budget - usage) when budget >= ring, and ring - usage below
            # that (the whole ring at RAM_CACHE_BUDGET_GB = 0). shrink evicts whole
            # layers, so it may free more: this is an upper bound. Pinned RAM is
            # unreclaimable, so reserve it here, or a hold walks the cgroup into a
            # SIGKILL (spec §4). Held, the basis already counts it: add nothing.
            _io = getattr(self, "_kv_spill_io", None)
            if _io is not None and not _io.host_held:
                _ring, _usage = int(_io.host_bytes), int(self.ram_cache.current_usage)
                _evicted = min(_usage, max(0, _usage - (int(self.ram_cache.budget_bytes)
                                                        - _ring)))
                _cut += max(0, _ring - _evicted)
        _binding = cgroup_cap_bytes() is not None and basis < _host_avail
        _target = max(0, steady - _cut) if _binding else steady
        _old = int(pool.budget_bytes)
        # BYTES, not a count -- the expert tier's `set_budget` returns a count,
        # and a cgroup cap is denominated in bytes. Named so the unit is visible.
        freed_bytes = pool.set_budget(steady, evict_to=_target, protect=protect)
        if steady == _old and not freed_bytes:
            # Did nothing: same return as `_refund_expert_tier` makes on a
            # no-op, and nothing to print either -- at N=1 this hook runs once
            # per request and an unchanged budget is the common case.
            return None
        print(f"[Vaayu-Prefix] pool re-budget: {_old / 1e9:.2f} -> "
              f"{steady / 1e9:.2f} GB (basis {basis / 1e9:.2f} GB, cgroup cap "
              f"binding: {'yes' if _binding else 'no'}, cut {_cut / 1e9:.2f} GB "
              f"for {int(incoming_tokens)} incoming tokens), evicted "
              f"{freed_bytes / 1e9:.2f} GB, pool now "
              f"{pool.resident_bytes() / 1e9:.2f} GB")
        return steady

    @torch.no_grad()
    def forward(
            self,
            input_ids: torch.LongTensor = None,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            inputs_embeds: Optional[torch.FloatTensor] = None,
            labels: Optional[torch.LongTensor] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        if output_attentions:
            # Under transformers 5.x a decoder layer returns only its hidden
            # states -- the weights never leave the attention module -- and the
            # sdpa / flash kernels this engine runs never compute them at all.
            raise NotImplementedError(
                "output_attentions=True is not supported: the decoder layers "
                "this forward calls do not return attention weights")

        _exec_start = time.time()
        self.telemetry.begin_token(self._token_count)

        # Feature B: capture caller-supplied batched mask/positions BEFORE the
        # sdpa branch nulls them. When present, forward builds a per-stream 4D
        # padding+causal mask and uses per-stream positions (left-padded batch).
        _caller_attention_mask = attention_mask
        _caller_position_ids = position_ids

        if self.profiling_mode:
            self.profiler.clear_profiling_time()

            forward_start = time.process_time()
            forward_start_wall = time.time()

        if (self.prefill_chunk_size > 0
                and isinstance(input_ids, torch.Tensor)
                and input_ids.shape[1] > self.prefill_chunk_size):
            # Deliberately NOT gated on an empty past. It was until 2026-09-09,
            # from a 2026-05-31 guard whose own test called the case it excluded
            # a "decode step" -- but decode is q_len == 1 and the length test
            # above already excludes it, whatever the past. What the guard
            # actually caught, once cross-turn prefix caching landed in July,
            # was a SHORT hit leaving a LONG remainder (two agent sessions
            # sharing a system prompt and nothing else), which then ran as one
            # q_len ~= 4000 forward. On sdpa that falls off the fused backends
            # onto the math one and materializes num_heads x q x kv scores:
            # measured 3.07-3.11 GiB against 1.9-2.1 GiB free on MiniMax-M2.7 at
            # ~4.17k tokens, so every request after the first died of OOM.
            # `_chunked_prefill` takes the past and threads it through both of
            # its paths; `compute_chunk_past_lens(chunk_lens, past0)` exists for
            # exactly this. `prefill_chunk_size = 0` remains the off switch, and
            # is what keeps `batched_generate`'s own prefill out of here.
            return self._chunked_prefill(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

        # Chunk-major prefill (Task 11): input_ids is a LIST of 1-D chunk tensors;
        # each becomes a batch element. KV appends per element within each layer,
        # so element j attends over chunks 0..j-1 + itself — same causal semantics
        # as the legacy per-chunk loop, but each layer's experts load only once.
        _chunk_lens = getattr(self, "_chunk_major_lens", None)
        if getattr(self, '_batch_decode_active', False):
            # Feature B: input_ids' leading dim is N independent streams (real
            # batch), not sequential chunks of one sequence — the per-row split
            # below would call layer() once per stream at batch=1 each, while
            # Task 5's mask/position tensors keep their real batch-N shape,
            # silently mismatching inside attention. Keep the whole N-batch
            # tensor as a single element so layer() is called once with its
            # true batch dimension intact.
            batch = [input_ids.to(self.running_device)]
        else:
            batch = [input_ids_unit.to(self.running_device).unsqueeze(0) for input_ids_unit in input_ids]
        n_seq = len(batch[0])
        _seq_total = (sum(_chunk_lens) if _chunk_lens
                      else (input_ids.shape[1] if isinstance(input_ids, torch.Tensor) else 0))

        _past_len_for_pos = (self.get_past_key_values_cache_seq_len(past_key_values)
                             if past_key_values is not None else 0)
        # S35-E: before this pass allocates anything, make sure the request's grant
        # covers the context it leaves behind (one comparison when it does).
        _elastic = getattr(self, "_elastic_tier", None)
        if _elastic is not None:
            _elastic.cover(_past_len_for_pos + int(_seq_total))
        # Create attention mask for the largest input, and position ids to use KV cache
        if self._active_attn_impl in ("flash_attention_2", "sdpa"):
            if getattr(self, '_batch_decode_active', False) and _caller_attention_mask is not None and _caller_attention_mask.dim() == 2:
                from .batch import build_batch_attention_mask
                _q_len = input_ids.shape[1] if isinstance(input_ids, torch.Tensor) else 0
                check_batch_kv_invariant(_caller_attention_mask, _q_len, past_key_values)
                attention_mask = build_batch_attention_mask(
                    _caller_attention_mask, _q_len,
                    dtype=self.running_dtype, device=self.running_device)
            else:
                # sdpa's implicit causal mask is top-left aligned and therefore
                # WRONG whenever this call's queries sit behind past KV --
                # every chunk after the first, and every speculative verify
                # pass. flash is bottom-right aligned and stays on None.
                attention_mask = build_sdpa_causal_mask(
                    self._active_attn_impl,
                    max(_chunk_lens) if _chunk_lens else int(_seq_total),
                    _past_len_for_pos + int(_seq_total),
                    self.running_device)
        else:
            attention_mask = None
        # Bug fix: must use _seq_total (already correctly sums ALL chunks for
        # layer-major list-typed input_ids), not re-derive from input_ids.shape
        # which silently evaluates to 0 for a list, undersizing the RoPE cache
        # to max_seq_len and crashing later chunks with an empty cos/sin slice.
        _pos_range        = compute_pos_range(self.max_seq_len, _past_len_for_pos, _seq_total)
        if self._active_attn_impl not in ("flash_attention_2", "sdpa"):
            # Sized from past+new tokens actually being processed, NOT from
            # _pos_range (which is max(max_seq_len, past+seq_total) -- since
            # max_seq_len is now DERIVED rather than a hardcoded 512, it is
            # frequently >> past+seq_total, and _pos_range never drops below it).
            # get_attention_mask_args only ever reads the bottom-right
            # full_attention_mask[:, :, -len_s:, -len_p-len_s:] block, so sizing
            # the mask any larger than the max (len_p+len_s) seen this forward is
            # pure waste -- and reusing _pos_range for it silently reintroduced
            # the exact 268 MB/12.9 GB transient this branch's comment claims to
            # avoid. _mask_size is that max: for a single (non-chunk-major) call
            # len_p+len_s == _past_len_for_pos+_seq_total exactly; for layer-major
            # chunked prefill, per-chunk len_p+len_s (via compute_chunk_past_lens)
            # is monotonically increasing and tops out at the same total on the
            # last chunk -- so no chunk's slice can ever exceed this size.
            _mask_size = max(1, _past_len_for_pos + _seq_total)
            # ADDITIVE, not boolean. This branch feeds EAGER attention, and every
            # eager_attention_forward in transformers does `attn_weights =
            # attn_weights + attention_mask`. A bool mask adds True == 1.0 to the
            # positions it means to ALLOW and 0.0 to the ones it means to BLOCK,
            # so nothing is masked and every allowed score carries a +1 bias --
            # the model attends to its own future. Latent until gpt-oss-20b,
            # which is the first checkpoint here that cannot take flash or sdpa
            # (it refuses sdpa, and the flash build has no Hopper-free sink path),
            # so this branch had never run on a real model. Measured 2026-09-21:
            # layer-0 attention 26 % off stock, and the model's top-5 came back
            # reordered. dtype is the run dtype, matching the scores it is added
            # to, and the size is past+new (never max_seq_len) as before.
            # Only the [_seq_total, _mask_size] block the layers read, never the
            # square (S14 3c; see build_eager_causal_mask for the measured cost).
            attention_mask = build_eager_causal_mask(
                _seq_total, _mask_size, self.running_dtype, self.running_device)
        # _pos_range is constant (== max_seq_len) unless the generation outgrows it;
        # allocating a fresh GPU arange every token is pure waste. Cache like the
        # RoPE block below.
        if getattr(self, '_batch_decode_active', False) and _caller_position_ids is not None:
            position_ids = _caller_position_ids.to(self.running_device)
        else:
            if getattr(self, '_position_ids_cache_key', None) != _pos_range:
                self._position_ids_cache = torch.arange(
                    _pos_range, dtype=torch.long, device=self.running_device)[None, :]
                self._position_ids_cache_key = _pos_range
            position_ids = self._position_ids_cache

        # Pre-compute RoPE position embeddings for the full sequence length.
        # Transformers >= 4.45 moved this computation to the top-level model forward;
        # each decoder layer now receives position_embeddings=(cos, sin) rather than
        # recomputing them internally.
        #
        # We gate on whether the architecture exposes a top-level rotary_emb (the
        # signal that it uses this new API), but compute the values from the model
        # config rather than calling the meta-initialized module.  After
        # init_empty_weights(), rotary_emb.inv_freq is an uninitialized CUDA tensor
        # (garbage values) which would produce NaN/overflow and corrupt hidden states.
        #
        # _pos_range is constant (== self.max_seq_len) for any generation that doesn't
        # outgrow max_seq_len, but this block used to recompute from scratch (new module
        # instance + H2D transfer + full forward) on every single token regardless. Cache
        # the result keyed on the values it was actually computed from; only recompute
        # when one of them changes (e.g. the rare case of outgrowing max_seq_len).
        _rope_cache_key = (_pos_range, self.running_device, self.running_dtype)
        if getattr(self, '_batch_decode_active', False) and _caller_position_ids is not None:
            # Per-stream positions: never use the shared-arange cache; compute
            # RoPE directly from [N, S] positions (handles the batch dim natively).
            self._full_position_embeddings = self._compute_full_position_embeddings(position_ids)
            self._rope_cache_key = None
        elif getattr(self, '_rope_cache_key', None) != _rope_cache_key:
            self._full_position_embeddings = self._precompute_rope(position_ids)
            self._rope_cache_key = _rope_cache_key

        if use_cache and past_key_values is None:
            past_key_values = self._create_kv_cache()
        all_hidden_states = [[] for _ in range(len(self.layers))] if output_hidden_states else None

        # Capture KV length once before the layer loop. len_p stays constant for the
        # full forward pass — all layers process the same positions. Re-querying
        # get_seq_length() inside the loop would return a growing value as each layer
        # appends its K/V to the cache, causing cos/sin slices to walk off the end of
        # _full_position_embeddings and produce empty tensors (silent position corruption).
        _len_p = past_key_values.get_seq_length() if past_key_values is not None else 0
        # Chunk-major: element j's effective past = past0 + lengths of chunks < j.
        _past_lens = compute_chunk_past_lens(_chunk_lens, _len_p) if _chunk_lens else None

        _io_wait_s = 0.0    # time blocked on future.result() / load_layer_to_cpu
        _gpu_load_s = 0.0   # time spent on move_layer_to_device (CPU→GPU transfer)
        _compute_s = 0.0    # time spent on actual layer.forward() GPU compute
        # Catch-up fold, normally a no-op: this pass's own stall is folded at
        # the END (see `_exec_end` below), which zeroes `_expert_disk_s` there.
        # It is non-zero here only when the PREVIOUS pass raised before reaching
        # that fold, and dropping that stall on the floor would understate the
        # request that failed.
        self._expert_disk_total_s = (getattr(self, "_expert_disk_total_s", 0.0)
                                     + getattr(self, "_expert_disk_s", 0.0))
        self._expert_disk_s = 0.0   # Fix #6: real expert NVMe time this token
                                    # (accumulated by sparse_forward in moe_patch)
        # Baseline for this token's NVMe bytes. The counter itself is monotonic
        # and shared with the server (see note_read_bytes in the persister); we
        # take a window over it rather than resetting it.
        from .persist.safetensor_model_persister import read_bytes as _read_bytes
        self._token_read_bytes_base = _read_bytes()

        # MoE dispatch sub-timing (mask sync / disk load / H2D / object construct / GEMM),
        # gated behind profiling_mode so it's zero-cost when disabled.
        self._moe_profile = (
            # construct_hit/gemm_hit/slots_* split the two phases that run on BOTH
            # sides of a VRAM-cache hit (S3-pre): S3 can only move slots that are
            # not already GPU-resident, so the undivided totals over-read its gate.
            {"mask_sync": 0.0, "disk_load": 0.0, "h2d": 0.0, "construct": 0.0, "gemm": 0.0,
             "route": 0.0, "attach": 0.0, "detach": 0.0, "scatter": 0.0,
             "construct_hit": 0.0, "gemm_hit": 0.0,
             "slots_hit": 0.0, "slots_miss": 0.0}
            if self.profiling_mode and self.is_moe else None
        )

        # MoE: precompute set of shard names that contain MoE experts so we can
        # filter expert tensors out of inject_to_gpu. sparse_forward handles experts.
        # Built once and kept on the model: the blocks are assigned at load.
        _shards = getattr(self, "_moe_shard_names_cache", None)
        if _shards is None or _shards[0] is not self._moe_blocks:
            _shards = self._moe_shard_names_cache = (
                self._moe_blocks,
                frozenset(b.layer_name for b in self._moe_blocks) if self._moe_blocks else frozenset())
        _moe_shard_names = _shards[1]
        _expert_tensor_re = _EXPERT_TENSOR_RE if _moe_shard_names else None

        # Persistent executor: created once, reused every token. The old per-token
        # `with ThreadPoolExecutor(...)` paid thread create/join on every forward.
        # Only layer-weight load futures run here; each is consumed by
        # future.result() at its own layer, so no cross-token leakage.
        if getattr(self, "_fwd_executor", None) is None:
            _exec_workers = 2 if self.is_moe else 4
            self._fwd_executor = ThreadPoolExecutor(max_workers=_exec_workers)
            atexit.register(self._fwd_executor.shutdown, wait=False)
        executor = self._fwd_executor
        with torch.inference_mode():

            # Prefill flag: marks prompt ingestion. Decode-only paths key on it
            # (decode puts, lookahead). Prefill never evicts from the RAM expert
            # cache: its disk reads are kept only while the cache has free room
            # (the dispatch admission path / the fused-EXL3 stager's slab release),
            # and a full cache is left exactly as it was.
            self._moe_prefill_pass = self.is_moe and compute_prefill_pass(
                seq_len=int(_seq_total),
                has_speculator=self.speculator is not None,
                draft_tokens=getattr(self, "draft_tokens", 0) or 0,
            )
            # Snapshot for the per-prefill admission line printed next to the token
            # summary (admitted/declined are deltas across this forward).
            _adm_admits0 = getattr(self._expert_cache, "prefill_admits", 0)
            _adm_declines0 = getattr(self._expert_cache, "prefill_declines", 0)
            # First decode pass after prefill: reset cache stats once so decode
            # hit-rate telemetry excludes prefill's ~100%-miss pollution. (The old
            # guard here tested `_token_count == 0 and shape[1] == 1`, which is
            # unsatisfiable after prefill increments _token_count — it never ran.)
            _already_reset = getattr(self, "_decode_stats_reset", False)
            _reset_now, self._decode_stats_reset = decode_stats_reset(
                is_moe=self.is_moe,
                has_expert_cache=self._expert_cache is not None,
                is_prefill_pass=self._moe_prefill_pass,
                already_reset=_already_reset)
            # D2: a prefill pass while the latch is still set is the FIRST prefill
            # pass of a NEW request (the latch drops right here, and only a
            # boundary crossing could have set it) -- so the outstanding re-base
            # cut goes back BEFORE this prefill reads a single expert. Later
            # prefill passes of the same request see `_already_reset` False.
            if self._moe_prefill_pass and _already_reset:
                try:
                    self._refund_expert_tier()
                except Exception as _e:      # noqa: BLE001 -- best-effort by design
                    # `_rebase_cut` is zeroed only AFTER `set_budget` returns, so a
                    # refund the scheduler's gate swallowed is still outstanding
                    # here; retrying it unguarded would kill the request one layer
                    # later. Same idiom as the scheduler: named, never silent.
                    print(f"[Vaayu-VRAM] tier refund skipped "
                          f"({type(_e).__name__}: {_e}); the request proceeds.")
            if _reset_now:
                self._expert_cache.reset_stats()
                if getattr(self, '_expert_vram_cache', None) is not None:
                    self._expert_vram_cache.reset_stats()
                # D2: once per request, at the prefill->decode boundary.
                self._rebase_expert_tier()

            # Prefill lookahead pipeline: stream upcoming layers' full expert
            # sets while earlier layers compute. Long prompts only (short ones
            # don't route all experts — staging would over-read).
            self._prefill_stager_active = False
            # _moe_stager_capable: only the EXL3 fused forward consumes
            # _prefill_staged. For any other layout — including module-list,
            # which uses the arena but passes staged_layer=None — the stager
            # would read every expert of every layer into memory no consumer
            # ever reads: pure wasted I/O and RAM. See moe_supports_prefill_stager.
            if (self._moe_prefill_pass and self._moe_blocks
                    and getattr(self, "_moe_stager_capable", False)
                    and self._expert_cache is not None
                    and getattr(self, "_moe_executor", None) is not None
                    and compute_stage_gate(int(_seq_total), self._moe_geometry)):
                import threading as _threading
                _depth = compute_stage_depth(
                    self._expert_cache.budget_bytes, self._moe_geometry)
                self._prefill_staged = {}
                self._prefill_staged_slabs = {}
                self._prefill_stage_events = {
                    b.layer_idx: _threading.Event() for b in self._moe_blocks}
                self._prefill_stage_sem = _threading.Semaphore(_depth)
                self._prefill_stop = _threading.Event()
                self._prefill_stager_active = True
                self._staged_consume_count = {}
                # Stager telemetry (spec 2026-12-22 §6.4/§6.8). The worker writes
                # skipped_cached/staged/pageable/resident_*, the fused-EXL3 forward's
                # staged-slab release writes adopted: different keys, GIL-safe.
                self._stage_counts = {"skipped_cached": 0, "staged": 0, "pageable": 0,
                                      "adopted": 0, "resident_min": None,
                                      "resident_max": None}
                _threading.Thread(
                    target=self._prefill_stage_worker,
                    daemon=True, name="vaayu-prefill-stager",
                ).start()
                print(f"[Vaayu-MoE] prefill stager: depth={_depth} layers ahead")

            # ── Seed prefetch: skip pinned layers (already in VRAM) ──────────
            future = None

            def _submit_load(_n):
                # A MoE shard with an expert index loads only its non-expert
                # tensors; sparse_forward reads the routed experts itself.
                if _n in _moe_shard_names and getattr(self, '_expert_offset_index', None) is not None:
                    return executor.submit(self._load_non_expert_strategy, _n)
                return executor.submit(self._load_from_strategy, _n)

            if self.prefetching:
                # Once per forward: which layer to prefetch after each layer. Built
                # only under `self.prefetching`, as both readers in the loop are.
                _next_unpinned = next_unpinned_table(
                    self.layer_names,
                    self.pinned_layer_names | self.non_expert_pinned_layer_names)
                _k = _next_unpinned[0]
                if _k is not None:
                    future = _submit_load(self.layer_names[_k])

            # (len_p, len_s) -> this forward's layer-independent kwargs. A layer may
            # be handed this very dict: never mutate a layer's kwargs in place.
            _kw_base = {}

            # Dense KV spill: once per forward, with its number of new positions -- spill
            # what no longer fits the cap, then start reading the spilled layers. Begun
            # INSIDE the try below, so its `finally` ends it whether the forward
            # finishes, dies in a layer, or dies in either begin (end_forward tolerates
            # a forward that never began).
            from .kv_spill.cache import SpillKVCache
            _spill = past_key_values if isinstance(past_key_values, SpillKVCache) else None
            # S12: on an eligible forward (one token, N=1) each resident decoder layer
            # replays as CUDA graphs; every other forward is stock.
            _dg = getattr(self, "_decode_graphs", None)

            # D2 (c): the streamed layer whose weights this forward has put on the
            # device and not yet taken off it -- (layer, moved_layers), or None.
            # A request that dies mid-layer must hand it back (see the except below).
            _held = None
            # Cancel poll, gated ONCE here: it is the callable only when one is set
            # AND this forward presents more than one query position, else None. A
            # decode token (one position) therefore pays one pointer comparison per
            # layer and no call. The `1` is the definition of a decode step, not a
            # model constant. The poll is a plain callable returning a bool.
            _cancel_poll = getattr(self, "_cancel_check", None)
            if int(_seq_total) <= 1:
                _cancel_poll = None
            try:
                if _spill is not None:
                    _spill.begin_forward(int(_seq_total))
                _dg_on = _dg is not None and _dg.begin_forward(
                    batch=batch, past_key_values=past_key_values,
                    output_hidden_states=output_hidden_states)
                for i, (layer_name, layer) in tqdm(enumerate(zip(self.layer_names, self.layers)),
                                                   desc=f'running layers({self.running_device})',
                                                   total=len(self.layers),
                                                   disable=(self._token_count > 0)):

                    # Loop top is the cleanest abort point: `_held` is still None
                    # (assigned further down), so no weights of this layer are on the
                    # device and no chunk of this layer has written KV. No clock is
                    # read, nothing is counted or allocated on this hot path.
                    if _cancel_poll is not None and _cancel_poll():
                        raise PrefillCancelled(
                            f"prefill cancelled before layer {layer_name} "
                            f"({int(_seq_total)} positions)")

                    _lt_file_bytes = 0
                    _lt_cache_hit = False
                    _lt_header_parse_us = 0
                    _lt_io_submit_us = 0
                    _lt_io_wait_us = 0
                    _lt_tensor_reconstruct_us = 0
                    _lt_gpu_transfer_us = 0
                    _lt_compute_us = 0

                    _non_expert_pinned = self.non_expert_pinned_layer_names
                    _layer_pinned = layer_name in self.pinned_layer_names or layer_name in _non_expert_pinned
                    if _layer_pinned:
                        # ── Pinned (full or non-expert): already in VRAM — zero disk/transfer cost ──
                        _lt_cache_hit = True
                        moved_layers = []
                        # If no future is outstanding, kick off the next non-pinned load
                        # so disk read overlaps with this layer's GPU compute.
                        if self.prefetching and future is None:
                            _k = _next_unpinned[i + 1]
                            if _k is not None:
                                future = _submit_load(self.layer_names[_k])

                    elif self.prefetching:
                        # ── Non-pinned, prefetching ──────────────────────────────
                        if self.profiling_mode:
                            t = time.time()
                        _tl = time.perf_counter()
                        _t = time.time()
                        state_dict = future.result()
                        _io_wait_s += time.time() - _t
                        _lt_io_wait_us = int((time.perf_counter() - _tl) * 1e6)
                        if self.profiling_mode:
                            elapsed_time = time.time() - t
                            self.profiler.add_profiling_time('load_safe_tensor_cpu_wait', elapsed_time)
                        _lt_fpath = str(Path(self.checkpoint_path) / (layer_name + ".safetensors"))
                        _lt_cache_hit = getattr(self, "_layer_from_cache", {}).get(
                            layer_name, False)
                        _lt_disk = _disk_timings_for_layer(_lt_fpath, _lt_cache_hit,
                                                           _lt_io_wait_us)
                        _lt_header_parse_us = _lt_disk["header_parse_us"]
                        _lt_io_submit_us = _lt_disk["io_submit_us"]
                        _lt_io_wait_us = _lt_disk["io_wait_us"]
                        _lt_tensor_reconstruct_us = _lt_disk["tensor_reconstruct_us"]
                        _lt_file_bytes = (0 if _lt_cache_hit else
                                          sum(v.nbytes for v in state_dict.values()))

                        # Submit next non-pinned layer's load BEFORE GPU transfer
                        # so disk read and GPU H2D transfer overlap.
                        future = None
                        if self.profiling_mode:
                            t = time.time()
                        _k = _next_unpinned[i + 1]
                        if _k is not None:
                            future = _submit_load(self.layer_names[_k])
                        if self.profiling_mode:
                            elapsed_time = time.time() - t
                            self.profiler.add_profiling_time('kick_off_load_cpu', elapsed_time)

                        if self.profiling_mode:
                            t = time.time()
                        _tl = time.perf_counter()
                        _t = time.time()
                        _sd = state_dict
                        if _expert_tensor_re is not None and layer_name in _moe_shard_names:
                            _sd = {k: v for k, v in state_dict.items()
                                   if not _expert_tensor_re.search(k)}
                        moved_layers = self.loader_strategy.inject_to_gpu(
                            self.model, layer_name, _sd, self.running_device, self.running_dtype,
                            self.hf_quantizer, getattr(self, "_path_remappings", {})
                        )
                        _gpu_load_s += time.time() - _t
                        _lt_gpu_transfer_us = int((time.perf_counter() - _tl) * 1e6)
                        if self.profiling_mode:
                            elapsed_time = time.time() - t
                            self.profiler.add_profiling_time('create_layer_from_state_dict', elapsed_time)

                    else:
                        # ── Non-pinned, no prefetch ──────────────────────────────
                        _tl = time.perf_counter()
                        _t = time.time()
                        if layer_name in _moe_shard_names and getattr(self, '_expert_offset_index', None) is not None:
                            state_dict = self._load_non_expert_strategy(layer_name)
                        else:
                            state_dict = self.load_layer_to_cpu(layer_name)
                        _io_wait_s += time.time() - _t
                        _lt_io_wait_us = int((time.perf_counter() - _tl) * 1e6)
                        _lt_fpath = str(Path(self.checkpoint_path) / (layer_name + ".safetensors"))
                        _lt_cache_hit = getattr(self, "_layer_from_cache", {}).get(
                            layer_name, False)
                        _lt_disk = _disk_timings_for_layer(_lt_fpath, _lt_cache_hit,
                                                           _lt_io_wait_us)
                        _lt_header_parse_us = _lt_disk["header_parse_us"]
                        _lt_io_submit_us = _lt_disk["io_submit_us"]
                        _lt_io_wait_us = _lt_disk["io_wait_us"]
                        _lt_tensor_reconstruct_us = _lt_disk["tensor_reconstruct_us"]
                        _lt_file_bytes = (0 if _lt_cache_hit else
                                          sum(v.nbytes for v in state_dict.values()))
                        if self.profiling_mode:
                            t = time.time()
                        _tl = time.perf_counter()
                        _t = time.time()
                        _sd = state_dict
                        if _expert_tensor_re is not None and layer_name in _moe_shard_names:
                            _sd = {k: v for k, v in state_dict.items()
                                   if not _expert_tensor_re.search(k)}
                        moved_layers = self.loader_strategy.inject_to_gpu(
                            self.model, layer_name, _sd, self.running_device, self.running_dtype,
                            self.hf_quantizer, getattr(self, "_path_remappings", {})
                        )
                        _gpu_load_s += time.time() - _t
                        _lt_gpu_transfer_us = int((time.perf_counter() - _tl) * 1e6)
                        if self.profiling_mode:
                            elapsed_time = time.time() - t
                            self.profiler.add_profiling_time('create_layer_from_safe_tensor', elapsed_time)

                    # Run layer
                    _held = None if _layer_pinned else (layer, moved_layers)

                    for j, seq in enumerate(batch):

                        if layer_name == self.layer_names_dict['embed']:
                            _tl = time.perf_counter()
                            batch[j] = self.run_embed(layer, seq)
                            _lt_compute_us += int((time.perf_counter() - _tl) * 1e6)
                        elif layer_name == self.layer_names_dict['norm']:
                            #batch[j] = layer(seq[torch.arange(n_seq), batch_eos[j]][:, None])
                            _tl = time.perf_counter()
                            batch[j] = self.run_norm(layer, seq)
                            _lt_compute_us += int((time.perf_counter() - _tl) * 1e6)

                            if output_hidden_states:
                                all_hidden_states[i].append(batch[j])
                        elif layer_name == self.layer_names_dict['lm_head']:
                            # Chunk-major: only the LAST chunk's logits are consumed
                            # (generate() reads [:, -1]); skip the vocab projection
                            # for earlier chunks.
                            if _chunk_lens is not None and j < len(batch) - 1:
                                continue
                            _tl = time.perf_counter()
                            batch[j] = self.run_lm_head(layer, seq)
                            _lt_compute_us += int((time.perf_counter() - _tl) * 1e6)
                        else:

                            if output_hidden_states:
                                all_hidden_states[i].append(seq)

                            len_s = self.get_sequence_len(seq)
                            _lp = _past_lens[j] if _past_lens is not None else _len_p

                            # Three of the four hooks do not depend on the layer:
                            # build their part once per (past length, new length)
                            # and reuse it. The mask hook is still called for every
                            # layer -- it is the one that is told which layer runs
                            # (per-layer windows; DeepSeek-V4's start_pos check).
                            _base = _kw_base.get((_lp, len_s))
                            if _base is None:
                                _base = _kw_base[(_lp, len_s)] = {
                                    'use_cache': use_cache,
                                    **self.get_past_key_value_args(past_key_values),
                                    **self.get_pos_emb_args(_lp, len_s),
                                    **self.get_position_ids_args(position_ids, _lp, len_s),
                                }
                            _mask_args = self.get_attention_mask_args(attention_mask, _lp, len_s,
                                                                      layer=layer)
                            kwargs = {**_base, **_mask_args} if _mask_args else _base

                            # An OOM here is NOT retried (I4, 2026-10-08). The
                            # handler used to empty the CUDA cache and call the
                            # layer again, up to twice. No layer's forward can run
                            # twice: each writes this sequence's cache -- a K/V
                            # append at the layer's current length, a hybrid's
                            # recurrent state, DeepSeek-V4's ring and Compressor --
                            # BEFORE the allocations that fail. A retry that
                            # succeeded answered from a corrupt cache, and the
                            # prefix pool kept it for the session's later turns
                            # (measured through the server, one injected OOM:
                            # Llama-3.2-1B 16 of 34 cache tensors wrong and the
                            # reply text changed; Qwen3-Next and DeepSeek-V4 too).
                            # Raising hands the request to the abort rule: generate()
                            # puts a plain K/V pool entry back, cut to the reused prefix
                            # every layer still holds, and drops a one-length one;
                            # speculative_generate loses the entry; batched_generate's
                            # store-back does not apply the rule yet (todo-backlog #38).
                            try:
                                # Unreachable from __init__ (resolve_use_torch_compile refuses
                                # it, row 48); kept as the landing spot for a step-boundary fix.
                                # Setting the attribute after load still hits the row-48 crash.
                                if self.use_torch_compile:
                                    if self._compiled_layer_fn is None:
                                        self._compiled_layer_fn = torch.compile(
                                            lambda m, x, **kw: m(x, **kw),
                                            mode="reduce-overhead",
                                            fullgraph=False,
                                        )
                                    _tl = time.perf_counter(); _t = time.time(); layer_out = self._compiled_layer_fn(layer, seq, **kwargs); _compute_s += time.time() - _t; _lt_compute_us += int((time.perf_counter() - _tl) * 1e6)
                                else:
                                    _tl = time.perf_counter()
                                    _t = time.time()
                                    layer_out = (_dg.run(layer_name, layer, seq, kwargs) if _dg_on
                                                 else layer(seq, **kwargs))
                                    _compute_s += time.time() - _t
                                    _lt_compute_us += int((time.perf_counter() - _tl) * 1e6)
                            except torch.cuda.OutOfMemoryError as _oom_err:
                                # Nor is the KV cache truncated to make room. This
                                # handler used to halve it (`_oom_seq_len // 2` +
                                # _trim_kv_cache_front) and retry. REMOVED 2026-08-09
                                # -- it was the root cause of two mask/KV mismatches,
                                # both landing on exact `// 2`: F3 Task 6's
                                # unreproduced 1127-vs-1690 (563 = 1127 // 2) and
                                # Plan K's 7770-vs-3885 at N=3 x 7.7k. crop_front
                                # drops the OLDEST tokens, so every survivor's position
                                # shifts against both the caller's attention mask and
                                # the RoPE positions baked into the cached keys, and
                                # the caller is never told. Silently shrinking the
                                # user's context to survive is the degradation
                                # CLAUDE.md §5 forbids, and D3 already settled that a
                                # VRAM wall must raise and name the real levers rather
                                # than fabricate a recovery.
                                raise RuntimeError(
                                    f"CUDA OOM on {layer_name}. Not retried: the layer "
                                    f"had already written this sequence's cache, so a "
                                    f"second run would corrupt it; the KV cache is not "
                                    f"truncated to make room either. Reduce "
                                    f"prefill_chunk_size, the batch width N, the context "
                                    f"length, or the expert VRAM budget."
                                ) from _oom_err
                            new_seq = layer_out[0] if isinstance(layer_out, tuple) else layer_out

                            batch[j] = new_seq

                    # VAAYU_TRACE_ACT: hidden-state health after this layer.
                    # Limited to the first two forward passes (prefill + first
                    # decode step) — enough to localize a defect, and keeps the
                    # log readable instead of n_layers x n_tokens lines.
                    if self._trace_act and self._token_count <= 1:
                        print(f"[VAAYU-ACT] tok={self._token_count} "
                              f"i={i:>3} {layer_name} {act_stats(batch[0])}",
                              flush=True)

                    # Reclaim VRAM — skip for pinned layers (they stay resident)
                    if layer_name not in self.pinned_layer_names and layer_name not in self.non_expert_pinned_layer_names:
                        self.loader_strategy.free_from_gpu(
                            self.model, layer, moved_layers, self.hf_quantizer
                        )
                    _held = None

                    # No per-layer record for a VRAM-resident layer on a forward
                    # that is ELIGIBLE for decode graphs (one token, N=1): every
                    # disk field of such a record is zero. Eligible is not
                    # replayed: a layer the graphs refused, the warm-up token and
                    # the embedding / norm / lm_head run eagerly and lose their
                    # compute_us with it. A streamed layer always records -- its
                    # fields are real disk timings.
                    if not (_dg_on and _layer_pinned):
                        self.telemetry.record_layer(LayerTiming(
                            layer_name=layer_name,
                            file_bytes=_lt_file_bytes,
                            header_parse_us=_lt_header_parse_us,
                            io_submit_us=_lt_io_submit_us,
                            io_wait_us=_lt_io_wait_us,
                            tensor_reconstruct_us=_lt_tensor_reconstruct_us,
                            gpu_transfer_us=_lt_gpu_transfer_us,
                            compute_us=_lt_compute_us,
                            cache_hit=_lt_cache_hit,
                        ))

                    # Prefill only: decode calls this every 32 tokens instead (below) —
                    # per-token empty_cache() defeats the CUDA caching allocator.
                    if self._token_count == 0 and i % 40 == 39:
                        clean_memory()
            except BaseException as _failed:
                # D2 (c): a request that dies mid-forward -- the layer-OOM raise
                # above, a cancellation, anything -- must not leave the device
                # holding what it was using, or the NEXT request is admitted
                # against a card that looks full (measured on the cold cell: "the
                # largest context that fits RIGHT NOW is max_seq_len=8192", from a
                # planned 32768). The exception's traceback keeps this frame's
                # locals alive for as long as anyone holds it, so drop them here.
                # Releases only: the layer is NOT re-run and the KV cache is NOT
                # truncated (I4) -- the original error propagates unchanged.
                seq = layer_out = kwargs = _mask_args = _base = None
                _kw_base.clear()
                # Runs BEFORE the sibling `finally`'s synchronize(), so an async H2D
                # may still be in flight when `clean_memory()` frees. Safe: the
                # caching allocator synchronizes its own events before `cudaFree`.
                self._release_failed_forward(_held, batch, _failed)
                raise
            finally:
                if getattr(self, "_prefill_stager_active", False):
                    self._prefill_stop.set()
                    self._prefill_stage_sem.release()  # unblock a waiting worker
                    self._prefill_stager_active = False
                    # Return every never-consumed staged slab to the arena.
                    # synchronize() first: in-flight async H2D from a partially
                    # consumed layer must finish before its pinned slab is reused
                    # by a CPU-side io_uring write (stream ordering doesn't cover
                    # that).
                    _leftover = getattr(self, "_prefill_staged_slabs", None)
                    if _leftover:
                        # Rebind to a fresh dict BEFORE iterating (single atomic
                        # attribute assignment under the GIL) so the worker
                        # thread's per-layer publish can no longer discover this
                        # dict via self._prefill_staged_slabs once iteration
                        # starts — avoids "dict changed size during iteration"
                        # from a concurrent unlocked publish.
                        self._prefill_staged_slabs = {}
                        _arena = self._expert_cache.arena if self._expert_cache is not None else None
                        if _arena is not None:
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            for _layer_slabs in list(_leftover.values()):
                                for _sidx in _layer_slabs.values():
                                    if _sidx is not None:
                                        _arena.release(_sidx)
                    # One support line per stager prefill: counts only, no prompt text.
                    _sc = getattr(self, "_stage_counts", None)
                    if _sc:
                        print(f"[Vaayu-MoE] prefill stager: skipped_cached={_sc['skipped_cached']} "
                              f"staged={_sc['staged']} pageable={_sc['pageable']} "
                              f"adopted={_sc['adopted']} "
                              f"resident/layer min={_sc['resident_min']} max={_sc['resident_max']}")

                # S12/I1: every forward, eligible or not -- lets a finished request's
                # cache (its GPU KV / linear-attention state) die with the request
                # instead of staying pinned in the runner until the next eligible one.
                if _dg is not None:
                    _dg.end_forward()
                if _spill is not None:
                    _spill.end_forward()

        self.telemetry.end_token()
        self._token_count += 1
        # Decode-phase memory hygiene, throttled: every 32 tokens, host-only —
        # empty_cache() would defeat the CUDA caching allocator (Task 2).
        if self._token_count % 32 == 0:
            if getattr(self, "defer_decode_hygiene", False):
                # A server runs it after the response has been sent
                # (run_deferred_hygiene): ~all of its cost is gc.collect().
                self._decode_hygiene_due = True
            else:
                clean_memory(cuda=False)
        # Chunk-major elements have unequal lengths — only the last chunk's
        # logits exist/matter (see lm_head skip above).
        logits = batch[-1] if _chunk_lens is not None else torch.cat(batch, 0)

        if output_hidden_states:
            # transformers' convention: the embedding output, every decoder
            # layer's output but the last, then the final-norm output. Each
            # decoder layer recorded its INPUT and the norm its OUTPUT; the
            # embedding and lm_head record nothing, so they are dropped BY
            # NAME -- an empty sublist anywhere else must still raise here.
            _unrecorded = (self.layer_names_dict['embed'], self.layer_names_dict['lm_head'])
            all_hidden_states = [torch.cat(h, 0) for name, h in zip(self.layer_names, all_hidden_states)
                                 if name not in _unrecorded]

        _exec_end = time.time()
        _total = _exec_end - _exec_start
        _cache_stats = self.ram_cache.stats() if getattr(self, 'ram_cache', None) is not None else "disabled"
        _expert_cache_stats = self._expert_cache.stats() if self._expert_cache is not None else "n/a"
        _expert_cache_delta = self._expert_cache.delta_stats() if self._expert_cache is not None else "n/a"
        _vram_stats = self._expert_vram_cache.delta_stats() if getattr(self, '_expert_vram_cache', None) else "n/a"
        _expert_disk_s = getattr(self, '_expert_disk_s', 0.0)
        # Fold THIS pass's stall into the monotonic total here, at the end,
        # rather than at the top of the next pass. Folding on entry shifted the
        # server's per-request window by one forward: a request's diff covered
        # the PREVIOUS request's last token plus its own tokens 1..N-1, so a
        # one-token request reported somebody else's stall entirely. `tokens` in
        # requests.jsonl and this total must count the same passes.
        self._expert_disk_total_s = (getattr(self, "_expert_disk_total_s", 0.0)
                                     + _expert_disk_s)
        self._expert_disk_s = 0.0
        _compute_only_s = max(0.0, _compute_s - _expert_disk_s)
        _other_s = _total - _io_wait_s - _gpu_load_s - _compute_s
        _la = getattr(self, "_lookahead_state", None)
        _la_str = (f"  lookahead_acc={_la['hits']}/{_la['total']}"
                   f"={_la['hits']/_la['total']:.0%}" if _la and _la["total"] else "")
        if self._token_count % 32 != 0 and getattr(self, "_rss_kb_last", None) is not None:
            # rss= is sampled: read on the first pass and on every 32nd, the
            # last value is repeated in between. On a 32nd pass a library
            # caller's hygiene (above) has just trimmed the heap, so its sample
            # is the trough; a probe after the sawtooth reads /proc itself.
            _rss_kb = self._rss_kb_last
        else:
            try:
                with open("/proc/self/status") as _rf:
                    _rss_kb = next((int(_l.split()[1]) for _l in _rf if _l.startswith("VmRSS:")), 0)
            except OSError:
                _rss_kb = 0
            self._rss_kb_last = _rss_kb
        _rss_str = f"  rss={_rss_kb / 1e6:.2f}GB"
        from .persist.safetensor_model_persister import read_bytes as _read_bytes
        _bytes_str = format_byte_fields(
            _read_bytes() - getattr(self, "_token_read_bytes_base", 0))
        print(f"[VAAYU-IO] token summary: total={_total:.1f}s  io_wait={_io_wait_s:.1f}s  expert_disk={_expert_disk_s:.1f}s  gpu_load={_gpu_load_s:.1f}s  compute={_compute_only_s:.1f}s  other={_other_s:.1f}s  cache={_cache_stats}  expert_cache={_expert_cache_stats}  this_token={_expert_cache_delta}  vram={_vram_stats}{_la_str}{_rss_str}{_bytes_str}")
        if (self._moe_prefill_pass and self._expert_cache is not None
                and self._expert_cache.arena is not None):
            _ec = self._expert_cache
            print(f"[Vaayu-MoE] prefill RAM admission: "
                  f"admitted={_ec.prefill_admits - _adm_admits0} "
                  f"declined={_ec.prefill_declines - _adm_declines0} "
                  f"cache={_ec.current_usage / 1e9:.2f}/{_ec.budget_bytes / 1e9:.2f}GB")
        if self._moe_profile is not None:
            _mp = self._moe_profile
            print(f"[VAAYU-MOE] layer_totals: mask_sync={_mp['mask_sync']:.3f}s  disk_load={_mp['disk_load']:.3f}s  h2d={_mp['h2d']:.3f}s  construct={_mp['construct']:.3f}s  gemm={_mp['gemm']:.3f}s  route={_mp['route']:.3f}s  attach={_mp['attach']:.3f}s  detach={_mp['detach']:.3f}s  scatter={_mp['scatter']:.3f}s")
            print(f"[VAAYU-MOE] vram_split: slots={_mp['slots_hit']:.0f}hit/{_mp['slots_miss']:.0f}miss  construct_hit={_mp['construct_hit']:.3f}s  gemm_hit={_mp['gemm_hit']:.3f}s")

        if not return_dict:
            return tuple(v for v in [logits,
                                     past_key_values if use_cache else None,
                                     tuple(all_hidden_states) if all_hidden_states is not None else None] if v is not None)
        if self.profiling_mode:
            forward_elapsed_time = time.process_time() - forward_start
            forward_elapsed_time_wall = time.time() - forward_start_wall
            self.profiler.print_profiling_time()


            print(f"total infer process time(including all above plus gpu compute): {forward_elapsed_time:.04f}")
            print(f"total infer wall time(including all above plus gpu compute): {forward_elapsed_time_wall:.04f}")

            self.profiler.clear_profiling_time()


        return CausalLMOutputWithPast(
            loss=None,
            logits=logits,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=tuple(all_hidden_states) if all_hidden_states is not None else None,
        )

    def _trim_kv_cache(self, cache, target_seq_len: int) -> None:
        """Trim KV cache tensors in-place to target_seq_len tokens.

        `crop` FIRST, because every cache class this engine builds implements
        it -- the ring buffers as a length-only update (Fix #8: the retained
        [0:target_seq_len) tokens are already the valid data, no slicing or copy
        needed), and transformers' own DynamicCache over its `.layers`.

        The `key_cache` branch below is the fallback for a cache that predates
        `crop`. It used to be the only non-FP8 branch, and under transformers
        5.5.4 it matched NOTHING: DynamicCache keeps its layers in `.layers` and
        has no `key_cache`, so this method silently did nothing for `fp16` mode
        -- which is every non-EXL3 checkpoint. The one caller is the speculative
        loop's Step 5, so the rejected draft positions simply stayed in the
        cache and every later token was decoded against tokens that were never
        generated. Measured 2026-09-06 on Llama-3.2-1B: the first no-draft round
        after a 10-wide verify already returned a different token than plain
        greedy. Never let this fall through silently again -- a cache that
        cannot be trimmed must raise, because the alternative is wrong text.
        """
        if cache is None:
            return
        from .batch import cache_holds_recurrent_state
        if cache_holds_recurrent_state(cache):
            # Row 41: `crop` here shortens only the KV layers; the recurrent
            # layers keep every verified token. Speculation is refused at load
            # on such a cache (spec_recurrent_refusal); this is the backstop.
            raise TypeError(
                f"{type(cache).__name__} holds recurrent (linear-attention) "
                f"state, which cannot be trimmed back to {target_seq_len} "
                f"tokens: it is a fixed-size summary of everything the layer "
                f"has seen. Speculative decoding must not run on this model.")
        if hasattr(cache, 'crop'):
            cache.crop(target_seq_len)
        elif hasattr(cache, 'key_cache'):
            for i in range(len(cache.key_cache)):
                if len(cache.key_cache[i].shape) >= 3:
                    cache.key_cache[i] = cache.key_cache[i][:, :, :target_seq_len, :]
                    cache.value_cache[i] = cache.value_cache[i][:, :, :target_seq_len, :]
        else:
            raise TypeError(
                f"{type(cache).__name__} cannot be trimmed: it has neither "
                f"`crop` nor `key_cache`. Speculative decoding must drop the "
                f"KV positions its verify pass wrote for rejected draft tokens; "
                f"leaving them in place decodes every later token against "
                f"tokens that were never generated.")

    def _trim_kv_cache_front(self, cache, target_seq_len: int) -> None:
        """Remove the oldest tokens from the KV cache to free VRAM."""
        if cache is None:
            return
        if isinstance(cache, FP8DynamicCache):
            # Ring buffer (Fix #8): valid data starts at index 0, so dropping the
            # oldest tokens requires shifting the retained window down to the
            # front before shrinking the length. Rare (OOM path only), so the
            # one copy-shift here is acceptable.
            cache.crop_front(target_seq_len)
        elif hasattr(cache, 'key_cache'):
            for i in range(len(cache.key_cache)):
                if cache.key_cache[i] is not None and len(cache.key_cache[i].shape) >= 3:
                    cache.key_cache[i]   = cache.key_cache[i][:, :, -target_seq_len:, :]
                    cache.value_cache[i] = cache.value_cache[i][:, :, -target_seq_len:, :]

    def run_deferred_hygiene(self) -> bool:
        """Run the host-memory hygiene that `forward` deferred. True if it ran.

        With `defer_decode_hygiene` set, forward only marks the every-32-token
        `clean_memory(cuda=False)` as due. The owner of the request loop calls
        this once the response is out (the server: after the body is sent,
        under the engine lock). It must not run while a forward is in flight:
        an explicit gc.collect() ignores gc.disable(), which is what keeps a
        collection out of a CUDA-graph capture.
        """
        if not getattr(self, "_decode_hygiene_due", False):
            return False
        self._decode_hygiene_due = False
        clean_memory(cuda=False)
        return True

    # A1 cross-turn prefix cache concurrency invariant: one in-flight request
    # per session id. Two concurrent generate() calls with the SAME session_id
    # would both check out / mutate the same cache object and corrupt each
    # other. Parallel fan-out MUST use distinct session ids. PrefixCacheStore
    # .lookup()'s checkout (Task 4) makes a second concurrent same-id call a
    # miss (full prefill) rather than a corruption, so the failure mode is a
    # perf loss, not wrong output.
    def _keepawake_ctx(self):
        """The keep-awake for one generation (row 27), built once per model.

        Once, not per call: `detect_topology` reads sysfs, and the instance
        carries the re-entrancy depth that lets a nested generate keep the
        spinners the outer one started instead of doubling them.
        """
        ka = getattr(self, "_keepawake_obj", None)
        if ka is None:
            ka = KeepAwake(spinners=getattr(self, "keep_awake", "auto"),
                           pin_threads=getattr(self, "pin_engine_threads", True))
            self._keepawake_obj = ka
        return ka

    def generate(self, *args, session_id=None, cancel_check=None, **kwargs):
        # Row 27: hold the CPU package out of deep idle for the whole
        # generation, prefill included -- prefill is read-heavy too.
        # The poll stays installed for the whole call: the decode forwards the
        # server builds present one position, which forward's gate already
        # excludes. (A library caller passing both `assistant_model` and
        # `cancel_check` can get multi-position verify forwards, which poll.)
        with keepawake_for(self), cancel_poll_installed(self, cancel_check):
            self._batch_decode_active = False
            self._batch_n = 1

            # Fail fast here, where the prompt length is known (Task 8) -- before
            # this can surface ~30 frames deep as an OOM in the layer loop.
            input_ids = kwargs.get("input_ids")
            if input_ids is None and args:
                input_ids = args[0]
            if input_ids is not None:
                # kwargs.get(..., 0): every in-repo caller passes max_new_tokens
                # explicitly. A caller relying on self.generation_config's default
                # instead would under-count here -- HF's own merge of kwargs with
                # generation_config happens deeper inside super().generate(),
                # replicating it here was judged not worth the duplication for a
                # gap no current call site hits.
                # prefix_query: KV spill's disk check keeps the pooled entry the
                # lookup below will serve (assert_spill_disk_fits).
                self._assert_context_fits(
                    input_ids.shape[-1] + kwargs.get("max_new_tokens", 0),
                    prompt_tokens=input_ids.shape[-1],
                    prefix_query=(None if getattr(self, "_prefix_cache", None) is None
                                  else (session_id, input_ids[0].tolist())))

            pc = getattr(self, "_prefix_cache", None)
            if pc is None:
                # S16: seed Vaayu's own cache here too. Called bare, transformers'
                # generate() manufactured a stock DynamicCache that forward used
                # as-is -- kv_cache_mode went inert for every model, and gpt-oss
                # crashed past its 128-token window (HF truncates the sliding
                # layers; Vaayu's eager mask is full length). A caller's cache wins.
                _own_kv = None
                if kwargs.get("past_key_values") is None:
                    kwargs["past_key_values"] = _own_kv = self._create_kv_cache()
                # KV spill: a cache made here that nobody keeps closes its spill
                # file when the request ends (_release_payload: a no-op on any
                # other cache). Kept when the caller asked for it back.
                try:
                    result = super().generate(*args, **kwargs)
                except BaseException:
                    _release_payload(_own_kv)
                    raise
                if _own_kv is not None and not kwargs.get(
                        "return_dict_in_generate",
                        getattr(getattr(self, "generation_config", None),
                                "return_dict_in_generate", False)):
                    _release_payload(_own_kv)
                return result

            # A1 cross-turn reuse. Batch=1 per call (parallel streams = separate
            # calls with distinct session ids).
            ids_list = input_ids[0].tolist()

            # Ask the VRAM guard BEFORE lookup: lookup() pops the entry and, on a
            # compressed one, rebuilds the whole bf16 KV in VRAM. A decline here
            # costs nothing -- no pop, no rebuild, no re-compress. Skipped ONLY on
            # a decline: an m == 0 peek still goes through lookup(), which counts
            # misses / lookup_tokens and the named-session zero-length HIT.
            kv, match_len, declined = None, 0, False
            prompt_len = input_ids.shape[1]
            try:
                # The lock is released between peek_restore and lookup; safe only
                # because the server serves one request at a time
                # (BatchScheduler._run), so nothing mutates the pool in between.
                m, cap_start, n_kv_layers, entry_packed = pc.peek_restore(
                    session_id, ids_list)
            except Exception as exc:
                # A prefix-cache optimisation failing is never a reason to fail
                # the generation: serve it as a full prefill from a fresh cache.
                print(f"[Vaayu-Prefix] WARNING: peek_restore raised {exc!r}; "
                      f"serving session={session_id} as a MISS (full prefill)")
                pc.record_declined_restore(0, counted_hit=False,
                                           prompt_len=prompt_len)
                declined = True
            else:
                if m > 0 and (prompt_len <= 1 or not self._admit_prefix_restore(
                        prompt_len, m, cap_start, n_kv_layers,
                        compressed=entry_packed)):
                    pc.record_declined_restore(m, counted_hit=False,
                                               prompt_len=prompt_len)
                    print(f"[Vaayu-Prefix] RESTORE DECLINED session={session_id} "
                          f"match_len={m}/{prompt_len} — the cached prefix "
                          f"cannot be restored; full prefill")
                    declined = True
            if not declined:
                try:
                    # device= so a compressed entry is rebuilt straight onto the GPU; the
                    # store raises rather than handing back a packed container.
                    kv, match_len = pc.lookup(session_id, ids_list, device=self.running_device)
                    if kv is not None:
                        match_len = self._adopt_prefix_hit(
                            kv, match_len, prompt_len, session_id, ids_list)
                        if match_len == 0:
                            # A zero-length match adopted nothing. Take the MISS
                            # branch so the prefill starts from a fresh cache
                            # (the dropped one's spill file, if any, closes).
                            _release_payload(kv)
                            kv, declined = None, True
                except Exception as exc:
                    # lookup() rebuilds a compressed entry; an OOM or a corrupt
                    # entry there is no reason to fail the request. lookup already
                    # counted the hit, so take it back.
                    print(f"[Vaayu-Prefix] WARNING: lookup raised {exc!r}; "
                          f"serving session={session_id} as a MISS (full prefill)")
                    pc.record_declined_restore(m, counted_hit=True,
                                               prompt_len=prompt_len)
                    _release_payload(kv)      # a cache lookup handed over, if any
                    kv, match_len, declined = None, 0, True
            if kv is None:
                kv = self._create_kv_cache()
                if not declined:
                    print(f"[Vaayu-Prefix] MISS session={session_id} "
                          f"prompt_len={input_ids.shape[1]} — full prefill")
            else:
                print(f"[Vaayu-Prefix] HIT session={session_id} "
                      f"match_len={match_len}/{input_ids.shape[1]} — "
                      f"prefill only {input_ids.shape[1] - match_len} new positions")
            kwargs["past_key_values"] = kv

            resolved_sid = session_id if session_id is not None else _auto_session_id(ids_list)
            try:
                result = super().generate(*args, **kwargs)
            except BaseException:
                # lookup() above POPPED this entry. Without putting it back, an
                # aborted turn -- an SSE client disconnecting mid-stream, a
                # cancellation, an OOM -- drains the pool permanently.
                from .prefix_cache import restore_on_abort
                restore_on_abort(pc, resolved_sid, ids_list, kv, match_len)
                raise
            # `kv` was mutated in place through the forward passes -> holds the full
            # final KV.
            self._persist_and_store(pc, resolved_sid, kv, result[0].tolist())
            return result

    def _build_prefix_store(self, budget_bytes):
        """Construct the RAM prefix pool, honouring prefix_compress."""
        bits = getattr(self, "prefix_compress", None)
        if bits is not None and getattr(self, "_cache_holds_recurrent_state", False):
            print("[Vaayu-Prefix] WARNING: prefix_compress ignored on this model — "
                  "it has recurrent (linear-attention) layers and the packed "
                  "container carries K/V only, so a rebuilt entry would restore a "
                  "state that never saw the pooled tokens. Pooling uncompressed.")
            bits = None
        elif bits is not None and getattr(self, "_cache_is_one_length", False):
            print("[Vaayu-Prefix] WARNING: prefix_compress ignored on this model — "
                  "its KV cache is servable at one length only and is not the "
                  "per-token K/V layout the packed container carries. Pooling "
                  "uncompressed.")
            bits = None
        elif bits is not None and getattr(self, "_cache_is_windowed", False):
            print("[Vaayu-Prefix] WARNING: prefix_compress ignored on this model — "
                  "its KV cache stores the windowed attention layers at window length "
                  "(S35), and the packed container is built from the live cache's "
                  "per-position K/V. Pooling uncompressed.")
            bits = None
        if bits is not None and bits < 9:
            print(f"[Vaayu-Prefix] WARNING: prefix_compress={bits} is below the 9 "
                  f"bits/channel that passes the quality gate on both on-device "
                  f"models (9 bits plus the mixed-precision outlier split; against "
                  f"real decode queries 8 bits measured 0.0934 worst-layer "
                  f"attention-score error on Qwen3-235B and 0.0546 on MiniMax-M2.7, "
                  f"against a 0.05 bar). Restored prefixes will be measurably wrong.")
        # getattr, matching the construction this replaced: callers in tests
        # build partial objects.
        return PrefixCacheStore(budget_bytes,
                                auto_prefix_match=getattr(self, "auto_prefix_match", True),
                                compress_bits=bits)

    def _persist_and_store(self, pc, resolved_sid, kv, token_ids):
        """Persist the finished KV, THEN hand it to the prefix pool.

        Order matters and is locked by test. kv_persist reads kv.key_cache
        directly, while pc.store() may TurboQuant-compress that very same object
        (prefix_compress=). Persisting second would write packed indices into a
        file whose header says bf16 values -- silent garbage on restore.
        kv_persist.to_bytes() does its own .cpu(), so persisting from the
        still-on-GPU cache is fine.
        """
        if self._kv_writer is not None:
            # kv.get_seq_length(), not len(token_ids): the last sampled token is
            # never fed back through a forward pass (generation stops right after
            # sampling it), so it never went through cache.update() -- the cache's
            # true occupied length is exactly len(token_ids) - 1. Using the longer
            # value here indexes one position past what the cache actually holds.
            self._kv_writer.enqueue_append(
                resolved_sid, kv, self.config, token_ids, kv.get_seq_length())
        # The store only, never the enqueue above: a persist failure is a
        # different failure with a different meaning. All three callers reach
        # it through here, which is why the handler lives here.
        try:
            pc.store(resolved_sid, token_ids, kv)
        except Exception as e:      # noqa: BLE001 -- announced, never re-raised
            # The reply was generated and streamed to the user ~130 s ago (D1,
            # logs/run-2026-11-25T07-45-35Z: the park's own device allocation
            # OOM'd here, at ttft_s 133.16, and turned a finished answer into a
            # 500). This is called OUTSIDE generate()'s `except BaseException`,
            # so re-raising also skipped restore_on_abort and dropped the popped
            # entry. Cache housekeeping is not the user's problem.
            #
            # The exception is kept NOWHERE -- not on self, not in the pool, not
            # in a log record. A retained exception holds its traceback, which
            # holds this frame, which holds `kv`: the engine's own
            # `row["error"] = ex` (server/engine.py) would then pin the whole
            # device KV for as long as that row lives.
            print(f"[Vaayu-Prefix] WARNING: could not store session "
                  f"{resolved_sid!r} in the prefix pool ({type(e).__name__}: "
                  f"{e}); the answer already sent is unaffected, and the next "
                  f"turn on this session prefills in full. "
                  f"(a real limit, announced -- not a swallowed error)")
            # Nobody holds `kv` now: close its KV spill file, if it has one.
            _release_payload(kv)
            # No pc.drop(resolved_sid) here, deliberately: there is nothing
            # half-converted to forget (store() raises inside
            # to_cpu()/compress_cache(), both before the lock and before any
            # insertion) and a drop is destructive -- lookup() leaves the entry
            # in the pool on a BORROWED hit and on a recurrent one-length
            # refusal, so dropping by resolved_sid deletes a VALID entry this
            # store never inserted. Guarded by test_prefix_cache.py.

    def _adopt_prefix_hit(self, kv, match_len: int, prompt_len: int,
                          session_id, token_ids) -> int:
        """Take ownership of a prefix-cache HIT. Returns the ADOPTED length:
        the positions the cache holds afterward, which is what every caller
        reports and what the counter behind the wire is corrected to.

        Every caller of PrefixCacheStore.lookup() owes the same three steps, and
        H7 was one caller doing only two of them: generate() cropped the on-disk
        record along with the cache, speculative_generate cropped only the
        cache. Both persist through _persist_and_store, whose enqueue_append
        packs `range(st["nrec"], length)` off the WRITER's own nrec -- so a
        missing truncate leaves the bytes between match_len and the stale nrec
        holding the PREVIOUS turn's data. A corrupted record, undetectable until
        restore. Sharing the sequence is the fix: a fourth caller cannot forget
        a step that is not theirs to remember.

        The session_id guard is deliberate, not an oversight to mirror: with
        session_id=None the store resolves an auto id by HASHING the prompt, so
        each turn is a different record and there is nothing to truncate --
        truncating would crop some unrelated session's file.

        The VRAM guard is NOT asked here. It runs BEFORE `lookup` at the call
        sites (generate, speculative_generate), because `lookup` is what pops
        the entry and rebuilds a compressed one in VRAM -- a guard behind it
        gates an allocation already made. The call sites also decline a
        1-token prompt, where the clamp below would leave 0 positions; so this
        returns >= 1 for any restore it is handed, and 0 only for a zero-length
        match -- or for an entry whose cache holds nothing, which the call
        sites then treat as the MISS it is.
        """
        # decompress_cache and kv_persist.build_cache construct the cache
        # themselves (bypassing _create_kv_cache) and return it compacted to
        # exactly its used positions, so a HIT arrives with no ceiling and its
        # first decode token doubles every layer past the plan's KV. Set it
        # here, whatever built the cache, and before to_device allocates.
        kv._cap_ceiling = planned_cap_ceiling(self)
        kv.to_device(self.running_device)
        if match_len >= prompt_len:
            match_len = prompt_len - 1   # leave >=1 position to run
        kv.crop(match_len)
        # ASK the cache what it kept rather than assuming the crop took. `crop`
        # is length-only with its own `min`, and an entry's `token_ids` run one
        # past its cache (the last sampled token was never fed), so a match
        # that consumes the WHOLE entry lands one position short of what it
        # asked for -- and the clamp above does not notice, because that shape
        # has a prompt LONGER than the match. The forward was always right (it
        # feeds `input_ids[:, kv.get_seq_length():]`); the figures were not, so
        # return the adopted length and hand the difference back to the counter
        # the wire reads (CACHED-TOKENS-ONE-LENGTH-OVERREPORT).
        adopted = int(kv.get_seq_length())
        if adopted < match_len:
            pc = getattr(self, "_prefix_cache", None)
            if pc is not None:
                pc.record_adopted_match(match_len, adopted)
            match_len = adopted
        # `adopted`, not the raw match: the record's next append starts at the
        # truncated boundary, so truncating to a length the cache does not hold
        # would leave the position between them holding the PREVIOUS turn's
        # bytes. Equivalent today -- enqueue_truncate early-returns on
        # `match_len >= nrec` and nrec is already the cache's length -- but it
        # is the contract that makes it equivalent, so state it.
        if self._kv_writer is not None and session_id is not None:
            self._kv_writer.enqueue_truncate(session_id, match_len)
        return match_len

    def _build_spec_gate(self):
        """The runtime speculation gate, or None when it does not apply.

        MoE only: dense verify passes read the same weights at any width,
        which is exactly the property MoE lacks, and P7's 5.57x lives on the
        dense path. VAAYU_SPEC_FORCE=1 skips calibration for the same reason
        it skips the load gates -- it is a measurement hatch.

        Cached on `self._spec_gate` and reused across calls: the design's
        RUN/OFF decision latches for the PROCESS (design doc S2), not per
        request, so a fresh gate on every speculative_generate() call would
        restart CALIBRATE/TRIAL at snapshot 0 every request -- a server doing
        short requests would never accumulate enough drafted tokens to reach
        the trial threshold, so a bad configuration's regression never
        latches off. Rebuilt only if what it was constructed from changed
        (draft_tokens, or the expert cache budget) -- both can move across a
        load, and a stale gate sized for the old numbers would be silently
        wrong.
        """
        if not getattr(self, "is_moe", False):
            return None
        if os.environ.get("VAAYU_SPEC_FORCE") == "1":
            return None
        geo = getattr(self, "_moe_geometry", None)
        cache = getattr(self, "_expert_cache", None)
        if geo is None or cache is None:
            return None
        existing = getattr(self, "_spec_gate", None)
        if (existing is not None
                and existing.draft_tokens == self.draft_tokens
                and existing.budget_bytes == cache.budget_bytes):
            return existing
        from .speculative.adaptive_gate import AdaptiveSpecGate
        return AdaptiveSpecGate(geo, self.draft_tokens, cache.budget_bytes)

    @torch.no_grad()
    def speculative_generate(
        self,
        input_ids: torch.LongTensor,
        max_new_tokens: int = 20,
        streamer=None,
        temperature: float = 0.0,
        session_id=None,
        stopping_criteria=None,
        cancel_check=None,
        **kwargs,
    ) -> torch.LongTensor:
        """
        Custom generation loop using speculative decoding.

        Replaces model.generate() when self.speculator is set.
        The drafter guesses DRAFT_TOKENS candidates; Vaayu verifies all in one
        forward pass and accepts the longest correct prefix.

        Returns:
            generated: (1, prompt_len + new_tokens) tensor of all token IDs
        """
        # Row 27. choose_speculative_target hands stream_generate THIS method
        # whenever a speculator is loaded, so cover it too.
        with keepawake_for(self):
            assert self.speculator is not None, "speculative_generate called with no speculator"

            # Bound before the try: the finally below reads both, so a raise
            # anywhere inside must not find them unassigned.
            _saved_vram_layers = getattr(self, "_vram_cacheable_layers", None)
            _resized_vram_prefix = False
            # Same reason, for the except clause: lookup() POPS the prefix entry
            # and nothing re-inserts it until this method returns, so a raise in
            # between must be able to put it back. None until a HIT or MISS has
            # actually checked an entry out.
            _checked_out = None
            # KV spill with the pool off: the cache this call makes for itself,
            # whose spill file it closes when it returns (the finally below).
            # And on a declined restore, the fresh cache nothing re-parks.
            _own_kv = _declined_kv = None

            try:
                # This loop honours NOTHING about sampling -- say so rather than hand
                # back greedy text under a sampled request's name (CLAUDE.md: warn, do
                # not silently degrade).
                _ignored = speculative_ignored_sampling(temperature, kwargs)
                if _ignored:
                    print(f"[Vaayu-Spec] WARNING: speculative decoding is greedy; "
                          f"{', '.join(_ignored)} IGNORED for this generation. "
                          f"Load without drafter_model_path to use them.")

                # The drafter keeps its KV cache ACROSS draft rounds (Fix #9), which is
                # only correct within one generation: `_drafter_seen` is a length into
                # THIS input_ids. Carried into the next call it slices a different
                # sequence, and the drafter drafts from another prompt's context.
                # Measured: three identical greedy calls in one process returned three
                # different sequences; resetting made them byte-identical.
                self.speculator.reset()

                # S1d: the runtime gate. `speculator` is held locally because an OFF
                # decision sets self.speculator = None -- the same mechanism the load
                # gate uses, so every LATER call takes the ordinary path -- while this
                # call finishes on the suppressed-draft path below.
                speculator = self.speculator
                gate = self._build_spec_gate()
                self._spec_gate = gate

                # P9: size the VRAM cacheable prefix for THIS call's verify width.
                # A verify pass is (draft_tokens + 1) positions through every MoE layer
                # in ONE forward, so its per-layer insert load is the routing union over
                # those positions -- the same quantity P6 sizes for a batch's N streams,
                # and the same bound Fix #9 already applies to admission. The load-time
                # call (:2610) charges one stream's top_k, which under-charges a
                # draft_tokens=3 verify by 4x: MiniMax caches ALL 62 layers while
                # inserting 4x what it is charged for -- exactly the configuration P6
                # measured at a 2.35% hit rate against 48.4% when sized right.
                #
                # Sized ONCE for the whole call, and ONLY when the gate will actually
                # draft. A round the gate refuses is an ordinary 1-wide decode, so the
                # verify-width charge is simply wrong for it -- and a refusal is not a
                # brief phase: `off` latches and this call then finishes on the
                # suppressed-draft path, 1-wide to the end. Measured on Qwen3-235B
                # 2026-09-07, whose gate latches off_union after calibration and never
                # drafts: 65/94 layers -> 16/94 and 0.9740 -> 0.9423 tok/s, -3.25%.
                # The gate's PHASE latches for the process, so it is read once here
                # rather than re-read per round: only the FIRST call of a process can
                # change phase mid-flight, and there this errs to the load-time sizing,
                # which is the status quo. Over-charging a pass that IS wide can only
                # shorten the prefix, the safe direction (a too-long prefix is the
                # failure being fixed). The phase, not `should_draft()`: TRIAL
                # alternates drafting and suppressed legs (row 13, `even-4`), so a
                # call that opens on a suppressed leg still drafts rounds later and
                # its suppressed rounds are over-charged -- the safe direction again.
                #
                # Restored in the finally below: this loop has several returns and had
                # no finally at all, and a leaked verify-sized prefix would shrink
                # caching for every later single-stream call. batched_generate and this
                # path never run together (this one resets _batch_decode_active below);
                # if that ever changes, the combined width is N * (draft_tokens + 1)
                # positions, not the max of the two.
                _vram_c = getattr(self, "_expert_vram_cache", None)
                _will_draft = gate is None or gate.phase in ("trial", "run")
                _geo = getattr(self, "_moe_geometry", None)
                _blocks = getattr(self, "_moe_blocks", None)
                if _will_draft and _vram_c is not None and _geo and _blocks:
                    _positions = (getattr(self, "draft_tokens", 0) or 0) + 1
                    _union = batch_union_per_layer(_geo, _positions)
                    _verify_layers = compute_vram_layer_range(
                        _vram_c.budget_bytes, _geo, [b.layer_idx for b in _blocks],
                        experts_per_layer=_union)
                    if _verify_layers != _saved_vram_layers:
                        self._vram_cacheable_layers = _verify_layers
                        _resized_vram_prefix = True
                        # Once per process: this path runs per REQUEST, and the same
                        # line on every one of them is log spam, not information.
                        if not getattr(self, "_spec_vram_prefix_announced", False):
                            self._spec_vram_prefix_announced = True
                            _n = (len(_blocks) if _verify_layers is None
                                  else len(_verify_layers))
                            print(f"[Vaayu-Spec] a {_positions}-position verify pass "
                                  f"inserts the routing union ({_union}) per MoE layer, "
                                  f"not top_k ({_geo['top_k']}) — VRAM cache restricted "
                                  f"to {_n}/{len(_blocks)} MoE layers while speculating "
                                  f"(was {len(_blocks) if _saved_vram_layers is None else len(_saved_vram_layers)}).")

                self._batch_decode_active = False
                self._batch_n = 1

                # Fail fast here too (Task 8), same entry-point policy as generate().
                # This loop is single-stream (N=1, the default); the per-step verify
                # forward routes draft_tokens+1 positions at once, but that transient
                # is far below a full prefill chunk. The verify pass writes
                # draft_tokens + 1 positions beyond past_len and trims only after,
                # so peak KV is prompt_len + max_new_tokens + draft_tokens + 1,
                # not the total this predicate checks (planned_cap_ceiling adds it).
                # prefix_query: KV spill's disk check keeps the pooled entry the
                # lookup below will serve (assert_spill_disk_fits).
                pc = getattr(self, "_prefix_cache", None)
                kv, ids_list = None, input_ids[0].tolist()
                self._assert_context_fits(
                    input_ids.shape[-1] + max_new_tokens,
                    prefix_query=None if pc is None else (session_id, ids_list))

                if pc is None and getattr(self, "_kv_spill_plan", None) is not None:
                    # forward would make the same cache; made here so the
                    # finally below can close its spill file.
                    kv = _own_kv = self._create_kv_cache()
                if pc is not None:
                    # Guard BEFORE lookup, as in generate(): a decline pops and
                    # rebuilds nothing; lookup() is skipped only on a decline.
                    kv, match_len, declined = None, 0, False
                    prompt_len = input_ids.shape[1]
                    try:
                        # Lock released between peek_restore and lookup; safe only
                        # because the server serves one request at a time
                        # (BatchScheduler._run).
                        m, cap_start, n_kv_layers, entry_packed = pc.peek_restore(
                            session_id, ids_list)
                    except Exception as exc:
                        print(f"[Vaayu-Prefix] WARNING: peek_restore raised "
                              f"{exc!r}; serving session={session_id} as a MISS "
                              f"(full prefill)")
                        pc.record_declined_restore(0, counted_hit=False,
                                                   prompt_len=prompt_len)
                        declined = True
                    else:
                        if m > 0 and (prompt_len <= 1
                                      or not self._admit_prefix_restore(
                                          prompt_len, m, cap_start, n_kv_layers,
                                          compressed=entry_packed)):
                            pc.record_declined_restore(m, counted_hit=False,
                                                       prompt_len=prompt_len)
                            print(f"[Vaayu-Prefix] RESTORE DECLINED "
                                  f"session={session_id} "
                                  f"match_len={m}/{prompt_len} — the cached "
                                  f"prefix cannot be restored; full prefill")
                            declined = True
                    if not declined:
                        try:
                            kv, match_len = pc.lookup(session_id, ids_list,
                                                      device=self.running_device)
                            if kv is not None:
                                # The CLAMPED length, not lookup()'s raw value: that is
                                # what crop() used, so it is what the log line may claim
                                # and what an abort must restore to. Discarding it is how
                                # this path came to print nothing and restore nothing.
                                match_len = self._adopt_prefix_hit(
                                    kv, match_len, prompt_len, session_id, ids_list)
                                if match_len == 0:
                                    # A zero-length match adopted nothing. Take the
                                    # MISS branch for a fresh cache.
                                    _release_payload(kv)
                                    kv, declined = None, True
                        except Exception as exc:
                            # Same fallback as generate(): lookup already counted
                            # the hit, so take it back and prefill in full.
                            print(f"[Vaayu-Prefix] WARNING: lookup raised {exc!r}; "
                                  f"serving session={session_id} as a MISS "
                                  f"(full prefill)")
                            pc.record_declined_restore(m, counted_hit=True,
                                                       prompt_len=prompt_len)
                            _release_payload(kv)
                            kv, match_len, declined = None, 0, True
                    if kv is None:
                        kv = self._create_kv_cache()
                        if not declined:
                            print(f"[Vaayu-Prefix] MISS session={session_id} "
                                  f"prompt_len={input_ids.shape[1]} — full prefill")
                    else:
                        print(f"[Vaayu-Prefix] HIT session={session_id} "
                              f"match_len={match_len}/{input_ids.shape[1]} — "
                              f"prefill only {input_ids.shape[1] - match_len} new positions")
                    _resolved_sid = (session_id if session_id is not None
                                     else _auto_session_id(ids_list))
                    # Only an entry actually checked out is ours to re-park on
                    # an abort; a decline never ran lookup().
                    if not declined:
                        _checked_out = (pc, _resolved_sid, ids_list, kv, match_len)
                    else:
                        _declined_kv = kv     # fresh: its spill file closes on an abort

                # A HIT crops `kv` to match_len < prompt length. generate()'s HIT path
                # gets away with passing the untouched prompt because HF's own
                # generate() loop calls prepare_inputs_for_generation (above), which
                # slices input_ids down to what the cache doesn't already hold. This
                # loop calls forward() directly with no such step, so do it here: feed
                # only the tail beyond kv's current length, or forward() would
                # re-append the already-cached prefix on top of itself.
                prefill_ids = input_ids[:, kv.get_seq_length():] if kv is not None else input_ids

                # Step 1: Prefill — forward() auto-chunks if prefill_chunk_size > 0
                # The cancel poll covers THIS forward only. The verify forwards below
                # present k+1 positions, so they would pass forward's one-position
                # gate: every drafting step would pay a poll per layer, and a cancel
                # would raise out of the loop instead of taking the cooperative
                # stopping_criteria stop it already has.
                with cancel_poll_installed(self, cancel_check):
                    prefill_out = self.forward(
                        input_ids=prefill_ids,
                        past_key_values=kv,
                        use_cache=True,
                        return_dict=True,
                    )
                past_key_values = prefill_out.past_key_values
                # Seed the first new token from prefill logits
                first_token = prefill_out.logits[:, -1].argmax(dim=-1, keepdim=True)
                generated = torch.cat([input_ids, first_token], dim=1)
                tokens_generated = 1

                if streamer is not None:
                    # Put the PROMPT first, exactly as generate() does. A streamer built
                    # with skip_prompt=True (what stream_generate always builds) swallows
                    # its first put() and clears the flag; without this line the call it
                    # eats is `first_token` -- the first GENERATED token -- so streamed
                    # text and the id sink are both short by exactly one token.
                    streamer.put(input_ids.cpu())
                    streamer.put(first_token.cpu())

                eos_ids = self.config.eos_token_id
                if isinstance(eos_ids, int):
                    eos_ids = [eos_ids]
                eos_set = set(eos_ids) if eos_ids else set()

                # The stopping criteria are contracted to run after EVERY generated
                # token (transformers' own loop does), and the server's
                # FirstTokenClock rides that call to stamp ttft_s. The loop below is
                # the only other caller, so a one-token completion (max_new_tokens=1
                # or an EOS first token) would return with the clock never stamped.
                # Call it once for the seeded token. The VERDICT IS DELIBERATELY NOT
                # READ: the branch below returns `generated` whether or not a stop
                # fired, and the loop's own check still guards every later token.
                if stopping_criteria is not None:
                    stopping_criteria(generated, None)

                if first_token.item() in eos_set or tokens_generated >= max_new_tokens:
                    if streamer is not None:
                        streamer.end()
                    if pc is not None:
                        resolved = session_id if session_id is not None else _auto_session_id(ids_list)
                        self._persist_and_store(pc, resolved, kv, generated[0].tolist())
                    return generated

                # Row 13: the gate's break-even was in EXPERT BYTES and nothing
                # timed a clock, so it admitted -- and latched -- a configuration
                # measured at -16% decode (2026-09-07). The gate is pure and reads
                # no clock itself, so the loop measures for it. A per-CALL local:
                # the gate is shared across requests but the delta must not span a
                # request boundary or a prefill.
                _round_mark = None

                while tokens_generated < max_new_tokens:
                    # This loop is hand-written, so transformers' criteria machinery
                    # never runs here: check it ourselves or a cancelled request keeps
                    # drafting and verifying with nobody left to read the tokens.
                    if stopping_criteria is not None and bool(stopping_criteria(generated, None).any()):
                        break

                    # Step 2: Draft K tokens -- unless the gate is still calibrating or
                    # has latched off, in which case this round is an ordinary 1-wide
                    # decode that still produces a token and still shows the gate real
                    # routing.
                    # The proposer's own time is separated from the round's:
                    # a round that drafted NOTHING is the gate's 1-wide baseline,
                    # and the counterfactual it stands for -- speculation off --
                    # runs no proposer at all. Row 13, measured 2026-09-10:
                    # leaving the failed search in that baseline understates the
                    # verify pass's per-position cost by about the search's own
                    # share, which was the entire decision margin on MiniMax-M2.7.
                    _draft_t0 = time.perf_counter()
                    if gate is not None and not gate.should_draft():
                        draft_ids = torch.empty((1, 0), dtype=generated.dtype,
                                                device=generated.device)
                        draft_state = None
                    else:
                        draft_ids, draft_state = speculator.draft(
                            generated, past_key_values, num_tokens=self.draft_tokens
                        )
                    _draft_s = time.perf_counter() - _draft_t0
                    k = draft_ids.shape[1]

                    # Step 3: Verify — one Vaayu pass over [last_token, d_0, ..., d_{k-1}]
                    # past_key_values has prompt+accepted tokens; verify adds k+1 more
                    past_len_before = past_key_values.get_seq_length()
                    verify_input = torch.cat([generated[:, -1:], draft_ids], dim=1)
                    verify_out = self.forward(
                        input_ids=verify_input,
                        past_key_values=past_key_values,
                        use_cache=True,
                        return_dict=True,
                    )
                    verifier_logits = verify_out.logits   # shape: (1, k+1, vocab_size)
                    past_key_values = verify_out.past_key_values

                    # Step 4: Accept/reject longest correct prefix
                    accepted_ids, num_accepted = speculator.verify_and_accept(
                        generated, draft_ids, verifier_logits, draft_state
                    )

                    if gate is not None:
                        # Both call sites fire exactly once per round, at this same
                        # point, so the delta between consecutive marks IS one
                        # round -- the draft, the verify and the accept. The first
                        # mark of a call has no predecessor (the work before it is
                        # the prefill), so that round is dropped.
                        _now = time.perf_counter()
                        _round_s = None if _round_mark is None else _now - _round_mark
                        _round_mark = _now
                        if gate.phase == "calibrate":
                            gate.observe(getattr(self, "_expert_history", {}) or {},
                                         elapsed_s=_round_s)
                        else:
                            # `num_accepted` (Step 4) is 1..k+1 -- it always includes
                            # the bonus/correction token verify_and_accept guarantees
                            # every round. The gate's break-even treats that token as
                            # the "+1" in "1 + accepted" (design doc §2) and wants only
                            # the count of DRAFTED tokens that matched, 0..k.
                            gate.record_round(k, max(0, num_accepted - 1),
                                              elapsed_s=_round_s,
                                              draft_overhead_s=_draft_s)
                        if gate.decided_off() and self.speculator is not None:
                            s = gate.status()
                            if gate.decision == "off_no_routing":
                                # 800467d fixed the same ambiguity for a starved
                                # k-window; this is the other way observed_union_gb
                                # reads 0.0 -- every calibration snapshot's routing
                                # dict was empty, i.e. this forward stopped writing
                                # _expert_history (design doc S8's named risk), not a
                                # real over-budget refusal. Name the cause, don't let
                                # it read as a measured union that happened to be 0.
                                print(f"[Vaayu-Spec] WARNING: no expert routing was "
                                      f"observed during calibration (_expert_history "
                                      f"stayed empty every step) -- this forward is "
                                      f"not writing it, so the gate has no evidence "
                                      f"to size a verify pass against. DISABLING "
                                      f"speculative decoding for this MoE model "
                                      f"rather than guessing: {s}")
                            else:
                                print(f"[Vaayu-Spec] WARNING: DISABLING speculative decoding "
                                      f"for this MoE model on measured evidence: {s}")
                            self.speculator = None
                            status = getattr(self, "speculative_status", None)
                            if status is not None:
                                status["active"] = False
                                status["calibration"] = s
                        elif gate.decision == "run":
                            # Refreshed every round, not written once: with the gate
                            # now cached across calls (Critical 1), a `run` decision
                            # keeps accumulating drafted/accepted after it latches, so
                            # freezing the first generation's numbers here would make
                            # every later report stale.
                            status = getattr(self, "speculative_status", None)
                            if status is not None:
                                status["calibration"] = gate.status()

                    # Step 5: Trim verifier KV back to past_len + num_accepted
                    # (verify pass grew cache by k+1; we only keep num_accepted new positions)
                    self._trim_kv_cache(past_key_values, past_len_before + num_accepted)

                    # Step 6: Sync drafter cache to match accepted length. Skipped
                    # when draft_state is None -- the suppressed-draft path (gate
                    # calibrating, or latched off) never called speculator.draft(),
                    # so there is no drafter-side state to roll back, and a weighted
                    # drafter's rollback_cache (e.g. StandardDrafterDecoder) reads
                    # draft_state unconditionally once its own cache is warm and
                    # crashes on None (PLD's is a no-op `pass`, which is why this was
                    # never reachable through it).
                    if draft_state is not None:
                        speculator.rollback_cache(draft_state, num_accepted)

                    # Step 7: Extend generated sequence (cap at max_new_tokens)
                    remaining = max_new_tokens - tokens_generated
                    if num_accepted > remaining:
                        accepted_ids = accepted_ids[:, :remaining]
                        num_accepted = remaining
                    generated = torch.cat([generated, accepted_ids], dim=1)
                    tokens_generated += num_accepted

                    if streamer is not None:
                        streamer.put(accepted_ids.cpu())

                    accept_rate_str = f"{num_accepted / k:.0%}" if k > 0 else "n/a (no match)"
                    print(f"[Vaayu-Spec] drafted={k} accepted={num_accepted} "
                          f"total_new={tokens_generated}/{max_new_tokens} "
                          f"accept_rate={accept_rate_str}")

                    if accepted_ids[0, -1].item() in eos_set:
                        break

                if streamer is not None:
                    streamer.end()
                if pc is not None:
                    resolved = session_id if session_id is not None else _auto_session_id(ids_list)
                    self._persist_and_store(pc, resolved, kv, generated[0].tolist())
                return generated
            except BaseException:
                # lookup() above POPPED this entry. Without putting it back, an
                # aborted turn -- an SSE client disconnecting, a cancellation,
                # an OOM -- drains the pool permanently, and this is the path
                # EVERY DENSE LOAD takes (use_prompt_lookup="auto" resolves to
                # True for dense, so choose_speculative_target never returns
                # generate there). generate() has had this since I4; this path
                # did not, measured 2026-11-17 as round 3 missing on an entry
                # round 1 stored.
                if _checked_out is not None:
                    from .prefix_cache import restore_on_abort
                    restore_on_abort(*_checked_out)
                _release_payload(_declined_kv)
                raise
            finally:
                if _resized_vram_prefix:
                    self._vram_cacheable_layers = _saved_vram_layers
                _release_payload(_own_kv)

    @torch.no_grad()
    def batched_generate(self, requests, reclaim: bool = False, should_stop=None):
        """Static multi-query batched decode. Yields (stream_id, token_id) live.
        requests: list[vaayu.batch.BatchRequest] (already admitted, or pass raw and
        call plan_batch first). MoE forward is unchanged; batching is this loop
        plus the gated mask/position path in forward (Task 5).

        Contract: callers must fully consume this generator (or explicitly
        call .close() on it). Abandoning it mid-iteration leaves the model in
        batched-decode mode (self._batch_decode_active/_batch_n) until Python
        garbage-collects the generator and runs the finally block below.
        generate()/speculative_generate() defensively reset both flags at
        entry so a leaked flag can't corrupt those call paths, but relying on
        GC timing here is still not clean design.

        `should_stop(i) -> bool` retires row `i` when it returns True: no
        further tokens are sampled or yielded for it, and it stops holding the
        batch open. Consulted once per step per row, cooperatively -- the same
        shape as the server's CancelToken, not a second mechanism. `None` is
        the unhooked behaviour. Without it there is no way to tell a running
        batch that one client has gone, and a disconnect at cap=8000 holds
        every other stream for 8000 steps."""
        # Row 27. A generator, so the context spans the whole iteration and
        # still closes when the body raises (its admission asserts do,
        # routinely). Not reachable through the server today:
        # MAX_BATCH_SIZE = 1 (CLAUDE.md section 8 #3).
        # KV spill plans ONE cache's staging, tails and write area (spec: N=1 only).
        # A generator, so this raises at the first next(), before any work.
        if getattr(self, "_kv_spill_plan", None) is not None:
            raise NotImplementedError(
                "batched_generate is N>1 and KV spill is N=1 only; set KV_SPILL = False")
        with keepawake_for(self):
            from .batch import (sample_step, batch_position_ids, batch_common_prefix,
                                broadcast_cache_rows, slice_cache_row_unpadded,
                                resolve_matched_len,
                                batch_kv_cost, geo_from_model, _VRAM_SAFETY_BYTES,
                                expert_giveback_bytes)
            assert self._active_attn_impl == "sdpa", (
                f"batched_generate requires sdpa attention, got {self._active_attn_impl}")
            N = len(requests)
            device = self.running_device
            # S35-E: a batch runs the static giveback rules below, which read the
            # tier's budget as its load-time entitlement. Take the lend back first.
            _elastic = getattr(self, "_elastic_tier", None)
            if _elastic is not None:
                _elastic.suspend()
            pad_id = self.tokenizer.pad_token_id
            if pad_id is None:
                pad_id = self.tokenizer.eos_token_id

            # Fail fast here, at the real batch width (Task 8): the load-time
            # plan is sized for N=1, and a fan-out of N streams multiplies KV,
            # activations and logits, so admission must re-evaluate rather than
            # assume the load-time answer still holds.
            #
            # P10: and admission must be told what the expert VRAM cache will
            # SURRENDER for this batch, or it charges the batch against a
            # single-stream reserve that no N>1 request at a real agentic context
            # can fit under. Measured 2026-09-07 at ~4.15k tokens: the guard
            # refused N=2 and N=3 on both MoE checkpoints, while 3 of those 4 arms
            # ran fine when forced past it -- and the 4th (MiniMax N=3) OOM'd, so
            # the guard is right to exist and only its budget was wrong.
            # `expert_giveback_bytes` is the ENTITLEMENT above one decode step's
            # working set, which is what blocks admission even on a cold cache;
            # Plan K's eviction below prices resident USAGE and cannot substitute.
            #
            # N=1 claims nothing: that is the path the server runs today and it
            # stays byte-identical.
            _giveback = expert_giveback_bytes(self) if N > 1 else 0
            # `batched_prefill=True`: the loop below is NOT _chunked_prefill, so the
            # load-time shape's layer-major form and chunk-major retention are both
            # wrong for it -- see _assert_context_fits (todo row 21).
            _need = self._assert_context_fits(
                max(len(r.prompt_ids) + r.max_new_tokens for r in requests), N=N,
                expert_giveback_bytes=_giveback, batched_prefill=True)

            # Keep the promise. Admission counted these bytes as no longer belonging
            # to the cache, so the cache must really stop taking them -- for the
            # batch's lifetime, restored in the finally below. Without this the
            # cache regrows into the KV admission just allocated and the OOM moves
            # from prefill to decode, which is strictly worse: later, and after the
            # prefill has already been paid for.
            #
            # `evict_until_free` (Plan K, just below) does NOT do this. It frees
            # bytes once and leaves budget_bytes untouched, so put() keeps admitting
            # experts up to the old entitlement on the very next decode step.
            #
            # Charged at what admission SPENT, not the whole giveback: the surplus
            # is cache the batch can still use, and cache size sets decode
            # throughput (P6). `_need` is None when the guard could not check at all
            # (CPU, no CUDA, no plan) -- nothing was admitted against a giveback
            # then, so nothing may be taken.
            _vram_cache = getattr(self, "_expert_vram_cache", None)
            _saved_budget = None
            if _giveback > 0 and _need is not None and _vram_cache is not None:
                _spend = min(_giveback, max(0, int(_need) - self._vram_plan.reserve_bytes))
                if _spend > 0:
                    _saved_budget = _vram_cache.budget_bytes
                    _vram_cache.budget_bytes = _saved_budget - _spend
                    print(f"[Vaayu-Batch] N={N}: expert VRAM cache budget "
                          f"{_saved_budget / 1e9:.2f} -> "
                          f"{_vram_cache.budget_bytes / 1e9:.2f} GB for this batch "
                          f"(admission spent {_spend / 1e9:.2f} GB of a "
                          f"{_giveback / 1e9:.2f} GB giveback).")

            # Plan K: perform the reclaim this batch was ADMITTED under. Admitting
            # against reclaimable VRAM without reclaiming it just moves the OOM.
            #
            # ONCE, here at the batch boundary, never on the decode path below --
            # a per-step reclaim would re-evict the cache every token, which is
            # Plan H's mistake in a different costume (right mechanism, hot path).
            # Pinned by test.
            #
            # Runs before the prefix lookup's to_device() so the freed VRAM is
            # still free when the reused KV lands on the GPU; reclaiming after it
            # would evict experts to make room for bytes already allocated.
            # batch_kv_cost is the SAME expression plan_batch admitted against --
            # if these two diverge, admission is lying and the gap surfaces as an
            # OOM instead of a deferral.
            if reclaim:
                _vram = getattr(self, "_expert_vram_cache", None)
                if _vram is not None:
                    _target = (batch_kv_cost(requests, *geo_from_model(self))
                               + _VRAM_SAFETY_BYTES)
                    _freed = _vram.evict_until_free(_target)
                    print(f"[Vaayu-Batch] reclaim: freed {_freed / 1e9:.2f} GB of expert "
                          f"VRAM cache for N={N} (free target {_target / 1e9:.2f} GB)")

            pc = getattr(self, "_prefix_cache", None)
            if pc is not None and getattr(self, "_cache_holds_recurrent_state", False):
                # Recurrent (linear-attention) state is fixed-size, batch-1, and
                # keyed to one session's exact token history -- broadcast_cache_rows
                # below only widens the KV buffers (_BUFFER_LISTS), so a lookup hit
                # would leave conv_states/recurrent_states at batch 1 while the KV
                # grew to batch N, raising in the next forward. The store-back side
                # is just as broken: slice_cache_row_unpadded has no notion of a
                # per-row recurrent state to splice out, so every batched store-back
                # would warn "LOST from the pool" (CLAUDE.md §5: warn, don't
                # silently degrade). Not reachable through the server today
                # (MAX_BATCH_SIZE=1), so refusing cleanly is enough -- there is no
                # batched hybrid path to make correct yet.
                print("[Vaayu-Prefix] WARNING: batched_generate does not support "
                      "the cross-turn prefix cache on a model with recurrent "
                      "(linear-attention) state -- skipping both the lookup and "
                      "the store-back for this batch; every stream prefills in "
                      "full.")
                pc = None
            elif pc is not None and getattr(self, "_cache_is_one_length", False):
                # A declared one-length cache (S34) has no per-row K/V buffers to
                # broadcast or splice either, and a lookup hit would pop its entry
                # before that is discovered.
                print("[Vaayu-Prefix] WARNING: batched_generate does not support "
                      "the cross-turn prefix cache on a KV cache that is servable "
                      "at one length only -- skipping both the lookup and the "
                      "store-back for this batch; every stream prefills in full.")
                pc = None
            elif pc is not None and getattr(self, "_cache_is_windowed", False):
                # S35: a hit hands back a ring plus a host log, and
                # broadcast_cache_rows widens only the ring.
                print("[Vaayu-Prefix] WARNING: batched_generate does not support "
                      "the cross-turn prefix cache on a KV cache that stores windowed "
                      "layers at window length -- skipping both the lookup and the "
                      "store-back for this batch; every stream prefills in full.")
                pc = None
            common_ids = batch_common_prefix(requests) if pc is not None else []
            kv, m = (pc.lookup(None, common_ids, device=device)
                     if common_ids else (None, 0))
            if kv is not None:
                # Every stream must keep >=1 token to run, same clamp generate()
                # applies at :3714 and for the same reason.
                m = min(m, min(len(r.prompt_ids) for r in requests) - 1)
            if kv is None or m <= 0:
                kv, m = None, 0
            else:
                # A pool hit arrives compacted to its used positions with no
                # ceiling (the one _adopt_prefix_hit sets on a restored cache; this
                # path does not call it, since it sets the ceiling, moves the cache
                # and crops it itself, for N rows). Without
                # it the first decode position doubles every layer, N rows wide.
                kv._cap_ceiling = planned_cap_ceiling(self)
                kv.to_device(device)
                m = resolve_matched_len(kv, m)
                broadcast_cache_rows(kv, N)
                print(f"[Vaayu-Prefix] BATCH HIT n={N} match_len={m}/"
                      f"{len(common_ids)} — prefilling only the divergent tails")

            tails = [r.prompt_ids[m:] for r in requests]
            max_R = max(len(t) for t in tails)
            input_ids = torch.full((N, max_R), pad_id, dtype=torch.long, device=device)
            tail_mask = torch.zeros((N, max_R), dtype=torch.long, device=device)
            for i, t in enumerate(tails):
                input_ids[i, max_R - len(t):] = torch.tensor(t, device=device)
                tail_mask[i, max_R - len(t):] = 1
            pad_mask = torch.cat(
                [torch.ones((N, m), dtype=torch.long, device=device), tail_mask], dim=1)
            position_ids = batch_position_ids(pad_mask)

            _total_prompt = sum(len(r.prompt_ids) for r in requests)
            self._batch_prefix_stats = {
                "matched": m, "common": len(common_ids),
                "prefill_tokens": _total_prompt,
                "coverage": (N * m / _total_prompt) if _total_prompt else 0.0,
            }

            eos = self.config.eos_token_id
            eos_set = set(eos) if isinstance(eos, (list, tuple)) else {eos}
            stop_sets = [set(r.stop_ids) | eos_set for r in requests]
            active = [True] * N
            produced = [0] * N
            # The ids too, not just the count: the store-back writes one pool entry
            # PER SESSION now, and an entry's token_ids must be what that session
            # will resend next turn -- its prompt plus the answer it got.
            produced_ids: list[list[int]] = [[] for _ in range(N)]

            # P6: re-size the VRAM cacheable prefix for THIS batch width. The
            # load-time call (:2578) runs before any batch exists and charges one
            # stream's top_k, but the N streams share one forward per layer and
            # insert their routing UNION -- measured 1.80x top_k on Qwen at N=3 and
            # 2.06x on MiniMax, which collapsed the cache to 0.1% / 2.4% hit rates
            # against 44.0% / 29.0% at N=1 (docs/2026-09-06-P1-...-RESULTS.md §4).
            # MiniMax is the case with NO load-time restriction at all, because its
            # SINGLE-stream working set fits.
            #
            # Restored in the finally below: a leaked batch-sized prefix would
            # shrink caching for every later single-stream call.
            _vram_c = getattr(self, "_expert_vram_cache", None)
            _geo = getattr(self, "_moe_geometry", None)
            _blocks = getattr(self, "_moe_blocks", None)
            _saved_vram_layers = getattr(self, "_vram_cacheable_layers", None)
            _resized_vram_prefix = False
            if N > 1 and _vram_c is not None and _geo and _blocks:
                _union = batch_union_per_layer(_geo, N)
                _batch_layers = compute_vram_layer_range(
                    _vram_c.budget_bytes, _geo, [b.layer_idx for b in _blocks],
                    experts_per_layer=_union)
                if _batch_layers != _saved_vram_layers:
                    self._vram_cacheable_layers = _batch_layers
                    _resized_vram_prefix = True
                    _n_layers = (len(_blocks) if _batch_layers is None
                                 else len(_batch_layers))
                    print(f"[Vaayu-Batch] N={N}: per-layer expert insert load is the "
                          f"routing union ({_union}), not top_k ({_geo['top_k']}) — "
                          f"VRAM cache restricted to {_n_layers}/{len(_blocks)} MoE "
                          f"layers for this batch (was "
                          f"{len(_blocks) if _saved_vram_layers is None else len(_saved_vram_layers)}).")

            # Feature B: only batched_generate ever sets this. It gates the padding
            # mask / per-stream positions / batched-RoPE branches in forward() (Task
            # 5) — without it, forward() silently falls through to the single-stream
            # path on a padded batch, producing wrong results. Must stay True for
            # every forward() call below (prefill AND decode loop) and must always
            # be cleared on exit, so it never leaks into a later single-stream call.
            self._batch_decode_active = True
            self._batch_n = N
            self.telemetry.reset_batch_overlap()
            past = None   # bound in finally's store-back guard; stays None if the
                           # generator is torn down before the prefill forward returns
            try:
                # Prefill, CHUNKED. Running the whole batch prompt as one forward
                # made long contexts unreachable at any N: measured on MiniMax,
                # N=1 fits at 4k tokens and OOMs at 7 768 (tried 5.79 GiB with
                # 5.13 free), N=3 fits at 2k and OOMs at 4k. The constraint is
                # prefill ACTIVATIONS, scaling with N x context — which is why no
                # admission policy could help there (Plan K Task 3).
                #
                # forward()'s own chunked path is NOT reusable here: its MoE fast
                # path turns chunks INTO batch elements, so it needs the batch
                # dimension this caller is already using. Hence chunking here,
                # where pad_mask and the per-stream positions already exist, with
                # forward's own chunking disabled for each call.
                #
                # Per chunk, with past = m + start and q = end - start:
                #   mask       pad_mask[:, :m + end]      width == past + q
                #   positions  position_ids[:, :m + end]  get_pos_emb_args slices
                #                                         [len_p : len_p + len_s],
                #                                         so positions are absolute
                #                                         from 0, never chunk-local.
                # check_batch_kv_invariant re-checks the mask/KV agreement on every
                # one of these calls.
                #
                # Cost, stated because it is real: the layer-major optimisation that
                # reads each expert once per PREFILL rather than once per chunk is
                # the very trick that cannot compose with a batch, so a batched
                # chunked prefill re-reads the expert set per chunk. That buys the
                # ability to run at all.
                _saved_chunk = self.prefill_chunk_size
                self.prefill_chunk_size = 0
                _step = _saved_chunk if _saved_chunk and _saved_chunk > 0 else max_R
                try:
                    _acc = kv
                    for _start in range(0, max_R, _step):
                        _end = min(_start + _step, max_R)
                        out = self.forward(
                            input_ids=input_ids[:, _start:_end],
                            attention_mask=pad_mask[:, :m + _end],
                            position_ids=position_ids[:, :m + _end],
                            past_key_values=_acc,
                            use_cache=True, return_dict=True)
                        _acc = out.past_key_values
                        # Bind after each SUCCESSFUL chunk, not before the loop: a
                        # chunk that raises must not leave `past` pointing at a
                        # cache the finally-block would then store back as if the
                        # prefill had completed. Binding it as we go still lets the
                        # store-back return the popped pool entry rather than lose
                        # it — store()'s crop plus lookup()'s resolve_matched_len
                        # make a short entry safe, an over-claimed one is what they
                        # exist to handle.
                        past = _acc
                finally:
                    self.prefill_chunk_size = _saved_chunk
                logits = out.logits[:, -1, :]           # right edge aligned by left-pad

                next_tokens = torch.empty((N, 1), dtype=torch.long, device=device)
                for i in range(N):
                    if should_stop is not None and should_stop(i):
                        # Retired before it ever produced: the row must still be
                        # filled, because the batch tensors are rectangular. pad_id
                        # is the same dead-slot value the decode loop uses.
                        next_tokens[i, 0] = pad_id
                        active[i] = False
                        continue
                    tok = sample_step(logits[i], requests[i].temperature, requests[i].top_p)
                    next_tokens[i, 0] = tok
                    yield (i, tok)
                    produced_ids[i].append(int(tok))
                    produced[i] = 1
                    if tok in stop_sets[i] or produced[i] >= requests[i].max_new_tokens:
                        active[i] = False

                while any(active):
                    pad_mask = torch.cat(
                        [pad_mask, torch.ones((N, 1), dtype=torch.long, device=device)], dim=1)
                    position_ids = torch.cat([position_ids, position_ids[:, -1:] + 1], dim=1)
                    out = self.forward(
                        input_ids=next_tokens, past_key_values=past,
                        attention_mask=pad_mask, position_ids=position_ids,
                        use_cache=True, return_dict=True)
                    past = out.past_key_values
                    logits = out.logits[:, -1, :]
                    for i in range(N):
                        if not active[i]:
                            next_tokens[i, 0] = pad_id      # dead slot, masked; static HoL
                            continue
                        if should_stop is not None and should_stop(i):
                            next_tokens[i, 0] = pad_id
                            active[i] = False
                            continue
                        tok = sample_step(logits[i], requests[i].temperature, requests[i].top_p)
                        next_tokens[i, 0] = tok
                        yield (i, tok)
                        produced_ids[i].append(int(tok))
                        produced[i] += 1
                        if tok in stop_sets[i] or produced[i] >= requests[i].max_new_tokens:
                            active[i] = False
            finally:
                # Store-back lives in finally, not after the while loop: lookup()
                # already POPPED the pooled entry, and only store() puts one back.
                # batched_generate is a generator (its own docstring treats early
                # abandonment as real) -- a consumer `break` raises GeneratorExit
                # at the currently-suspended yield, which unwinds straight past a
                # post-loop store-back and permanently deletes the pool's best
                # entry. `past is not None` guards the case where teardown hits
                # before the prefill forward() call returns (nothing to store yet).
                if past is not None and pc is not None:
                    # ONE ENTRY PER SESSION, not one per batch. Until 2026-09-09
                    # this wrote a single entry keyed by a hash of the batch's
                    # COMMON prefix, so every member re-prefilled its whole context
                    # on its next turn. Measured through the server on MiniMax-M2.7,
                    # 2 sessions x 2 turns at ~4.17k tokens with the prefix cache on
                    # (the server's default): aggregate 99.52 s at MAX_BATCH_SIZE=1
                    # against 443.78 s at 2 -- 4.46x SLOWER -- even though batching
                    # WON the cold turn 1.60x (288.8 s against 461.2 s). Turn 2's
                    # hits were 51/4223 and 51/4226 where serial got 4164 and 4167.
                    #
                    # The old comment justified one-entry-per-batch with a
                    # K=7-sessions-against-a-5-slot-pool measurement that showed
                    # ZERO hits when writing N. That is a pool SIZING cliff
                    # (PREFIX_SESSIONS) and belongs to the pool, not to the writer:
                    # seven serial sessions hit it identically. Writing per row is
                    # what makes a batched turn and a serial turn leave the SAME
                    # pool state -- the only behaviour a caller can reason about
                    # when MAX_BATCH_SIZE is a ceiling a batch may or may not reach.
                    #
                    # Each row is spliced, not cropped: tails are left-padded, so
                    # the pad block sits BETWEEN the shared prefix and the row's own
                    # tokens (prefix_store_row's docstring has the layout, and why
                    # storing padding as prefix corrupts the next turn's RoPE).
                    #
                    # try/except Exception (never bare/BaseException -- GeneratorExit
                    # must keep propagating): the cleanup below must run unconditionally
                    # on exit, and a failure here must never replace whatever exception
                    # is already unwinding through this finally (e.g. a CUDA OOM in
                    # decode, where store()'s to_cpu pinned alloc can plausibly fail
                    # again) -- that would be the exact diagnostic-laundering failure
                    # this repo already fixed elsewhere (bug D3). Not re-raising means
                    # the entry is simply lost, which lookup()'s pop already made true
                    # the moment this batch started.
                    #
                    # That swallowing is why this failed SILENTLY for a whole sweep:
                    # slice_cache_row used to clone on-device and OOM'd here at 7.7k
                    # context, so every pool-on cell reported a 1.08x "hit" that was
                    # a full re-prefill. The warning below is the only signal, and it
                    # is worth reading whenever a prefix hit looks too small.
                    try:
                        _have = past.get_seq_length()
                        for _i, _r in enumerate(requests):
                            _ids = list(_r.prompt_ids) + produced_ids[_i]
                            _pad = max_R - len(tails[_i])
                            # The LAST token yielded has no KV yet -- it is written
                            # by the next forward, which a finished or abandoned
                            # generator never makes. Clamp the ids to what the cache
                            # actually backs, rather than storing an entry that
                            # claims a position it cannot serve.
                            _keep = min(len(_ids) - m, _have - m - _pad)
                            if _keep <= 0:
                                continue
                            _ids = _ids[:m + _keep]
                            _one = slice_cache_row_unpadded(
                                past, _i, prefix_len=m, pad_len=_pad,
                                valid_len=m + _keep)
                            pc.store(_r.session_id or _auto_session_id(_ids),
                                     _ids, _one)
                    except Exception as e:
                        print(f"[Vaayu-Prefix] WARNING: batch store-back failed "
                              f"({e!r}) -- lookup() already popped this entry, so "
                              f"it is now LOST from the pool.")
                if _resized_vram_prefix:
                    self._vram_cacheable_layers = _saved_vram_layers
                if _saved_budget is not None:
                    # P10: a leaked reduction would shrink the expert cache for
                    # every later request in this process -- a permanent throughput
                    # loss from one dropped connection, since a client disconnect
                    # unwinds through here as GeneratorExit.
                    _vram_cache.budget_bytes = _saved_budget
                self._batch_decode_active = False
                self._batch_n = 1
