"""On-device: the KV spill cache in the forward path is BITWISE (KV spill, Task 7).

    systemd-run --user --scope -p MemoryMax=28G \
      env SPILL_DENSE_CKPT=/home/a/code/ai-ml/models/Llama-3.2-1B-Instruct \
      venv/bin/python -m pytest tests/test_kv_spill_ondevice.py -v -s

Skipped unless SPILL_DENSE_CKPT names a dense checkpoint. Run it in the
FOREGROUND (a backgrounded GPU job gets reaped).

The load is `AutoModel.from_pretrained(ckpt, kv_spill="auto",
max_pinned_layers=8, delete_original=False, enable_prefix_cache=False)` with
max_seq_len unset: not every transformer layer is pinned, so the gate turns
spill ON. The prefix pool stays OFF (parking / restoring a spill cache is Task
8's). `model._kv_spill_force` (test-only, no __init__ parameter) makes the
named non-pinned layers spill from their first update. "Forced" below is every
layer that is not pinned, read off the load (`_kv_spill_order`), never a layer
count; every other size (crop point, natural-spill cap, ring-growth prompt) is
derived from the load's chunk, flush granularity and plan, so the file runs
unchanged on another dense checkpoint (Task 10 re-runs it on the 70B).

The bar, from the user: forced-spill output is BITWISE identical -- logits
compared with torch.equal, never with a tolerance -- to the same load
unforced, and to a spill-OFF load (today's output). Every arm first proves its
premise from the spill I/O counters: a forced arm wrote and read spill bytes,
an unforced arm moved none. Without that, a cache that never spills would pass
every equality trivially.

The spill triggers covered: forced from token 0 (prefill, decode, verify
bursts and their crops, a crop BELOW the written watermark called outside
inference mode as the engine's callers do), the cap controller spilling layers
that already hold data in the middle of a request, and a resident ring growing
across a grow_step boundary during decode while decode graphs replay.

ONE model alive at a time: `_Loads` tears the previous load down (warm-up
thread joined, SpillIO closed, references dropped, gc, empty_cache) and checks
nothing is left on the device before the next load, so a reference load never
plans against VRAM another model holds.

Task 8 adds the prefix pool (`enable_prefix_cache=True` loads, plain and
PREFIX_COMPRESS=9), all forced: a prefix HIT is bitwise against a no-pool replay
of the same tree (tests/test_prefix_hit_bitwise_gate.py's bar); a request that
dies inside a spilled layer's read puts back an entry that serves the resent
turn bitwise as a turn that never died, and with a cold run's ids; a
cross-session borrow gets the owner's spilled positions on a file of its own,
gives a cold run's ids, and leaves the owner's next HIT bitwise; and with the
pool off every request (finished or aborted) closes its spill file.
"""
import dataclasses
import functools
import gc
import os
import sys
import time

import pytest
import torch

CKPT = os.environ.get("SPILL_DENSE_CKPT")

pytestmark = pytest.mark.skipif(
    not CKPT,
    reason="on-device: set SPILL_DENSE_CKPT to a dense checkpoint directory to run it")

STEPS = 64                 # one-token forwards after the prefill
GRAPH_STEPS = 8
CROP_STEPS = 16
CROP_TO = 37               # a position below the written watermark, inside a flush block
PROMPT_TOKENS = 700        # about two prefill chunks at the default 512
GROW_MARGIN = 4            # the ring-growth prompt ends this many positions short of 2 chunks
GROW_STEPS = 16            # ... and decodes past that boundary

_UNCHUNKED = "PREFILL_CHUNK_SIZE=0 (unchunked prefill)"

_BLOCK = '''def scale_{i}(values, factor):
    """Return every value multiplied by factor, then shifted by {i}."""
    out = []
    for value in values:
        out.append(value * factor + {i})
    return out


'''
_TAIL = "# The next function follows the same pattern exactly.\ndef scale_{i}("

# What each load passes on top of the common arguments.
_KINDS = {
    "on": dict(kv_spill="auto", use_prompt_lookup=False),
    "on_lookup": dict(kv_spill="auto", use_prompt_lookup=True),
    "off": dict(kv_spill=False, use_prompt_lookup=False),
    "unchunked": dict(kv_spill="auto", use_prompt_lookup=False, prefill_chunk_size=0),
    # Task 8: the prefix pool on. "pool" speculates (the server's dense path).
    "pool": dict(kv_spill="auto", use_prompt_lookup=True, enable_prefix_cache=True),
    "pool_gen": dict(kv_spill="auto", use_prompt_lookup=False, enable_prefix_cache=True),
    "pool_compress": dict(kv_spill="auto", use_prompt_lookup=True, enable_prefix_cache=True,
                          prefix_compress=9),
}


def _load(kind):
    from vaayu import AutoModel
    print(f"\n[t7] loading {kind}: {_KINDS[kind]}")
    kw = dict(max_pinned_layers=8, delete_original=False, enable_prefix_cache=False)
    kw.update(_KINDS[kind])
    return AutoModel.from_pretrained(CKPT, **kw)


class _Loads:
    """At most one model alive. get(kind) tears down a load of another kind first."""

    def __init__(self):
        self.kind, self.model = None, None

    def get(self, kind):
        if self.kind != kind:
            self.close()
            free, total = torch.cuda.mem_get_info()
            print(f"[t7] before {kind}: allocated={torch.cuda.memory_allocated()} B, "
                  f"driver free {free / 2**30:.2f}/{total / 2**30:.2f} GiB")
            self.model, self.kind = _load(kind), kind
            m = self.model
            print(f"[t7] {kind}: kv_spill_status={m.kv_spill_status} "
                  f"max_seq_len={m.max_seq_len} attn={m._active_attn_impl} "
                  f"speculator={type(m.speculator).__name__ if m.speculator else None} "
                  f"decode_graphs={m._decode_graphs is not None}")
        return self.model

    def close(self):
        m, self.model, self.kind = self.model, None, None
        if m is None:
            return
        # The load's NVMe warm-up thread holds the model until it has read its
        # layers (measured: a model torn down before it finishes survives del + gc).
        t = getattr(m, "_warmup_thread", None)
        if t is not None:
            t.join()
        io = getattr(m, "_kv_spill_io", None)
        if io is not None:
            io.close()
        del m, io, t
        gc.collect()
        # cuBLAS keeps one workspace per (handle, stream) for the life of the process,
        # allocated through the caching allocator: measured 8,519,680 B per stream a
        # load ran a matmul on (the RoPE precompute, the decode-graph capture
        # stream), still allocated after the model is gone. Process state, not a
        # model's: clear it so the check below can demand exactly zero.
        torch._C._cuda_clearCublasWorkspaces()
        # Same for turboquant's parameter caches (rotation, Gaussian, codebook per
        # (dim, seed, device)): a PREFIX_COMPRESS load's first rebuild puts them on
        # the device for the life of the process (measured: 26,624 B on Llama-1B).
        from vaayu import turboquant
        for cache in (turboquant._ROT_CACHE, turboquant._GAUSS_CACHE,
                      turboquant._CODEBOOK_CACHE):
            cache.clear()
        # Same for exllamav3's per-device scratch cache (`g_tensor_cache`): an EXL3
        # load's pinned linears take a (1, in_features) fp16 buffer from it
        # (loader_strategy.build_exl3_qmatrix), kept for the life of the process
        # unless dropped -- exllamav3's own loader calls drop_all() after a load;
        # Vaayu's does not. Measured on Llama-3.3-70B: 73,728 B = (1, 28672) +
        # (1, 8192) fp16, the whole residue, after the model was gone. Only touched
        # when exllamav3 is already imported: a non-EXL3 load never imports it.
        _exl3_tensor = sys.modules.get("exllamav3.util.tensor")
        if _exl3_tensor is not None:
            _exl3_tensor.g_tensor_cache.drop_all()
        torch.cuda.empty_cache()
        left = torch.cuda.memory_allocated()
        assert left == 0, (f"{left} bytes still allocated on the device after teardown: the "
                           f"next load would plan against another model's VRAM")


@pytest.fixture(scope="module")
def loads():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    out = _Loads()
    yield out
    out.close()


def _spill_on(model):
    st = model.kv_spill_status
    assert st["on"], f"KV spill is not ON for this load: {st}"


def _forced(model):
    """Every transformer layer that is not pinned."""
    layers = tuple(sorted(model._kv_spill_order))
    assert layers and not set(layers) & set(model._kv_spill_pinned)
    return layers


def _prompt_ids(model, exact=None):
    """About PROMPT_TOKENS tokens of Python, or exactly `exact` tokens. Two prefill
    chunks either way, the second one partial."""
    tok = model.tokenizer
    want = PROMPT_TOKENS if exact is None else exact
    body, i = "", 0
    while True:
        body += _BLOCK.format(i=i)
        ids = tok(body + _TAIL.format(i=i + 1), return_tensors="pt")["input_ids"]
        if ids.shape[1] >= want:
            break
        i += 1
    if exact is not None:
        ids = ids[:, :exact]
    chunk = model.prefill_chunk_size
    assert chunk < ids.shape[1] < 2 * chunk, (ids.shape[1], chunk)
    return ids.to(model.running_device)


class _Arm:
    """Sets `_kv_spill_force` for one arm and checks its premise from the spill I/O
    counters on exit: a forced arm moved bytes both ways and spilled exactly the
    forced layers; a natural arm (nothing forced, cap lowered) moved bytes both
    ways and spilled some non-pinned layers; any other arm moved none."""

    def __init__(self, model, force, natural=False):
        self.model, self.force, self.natural = model, tuple(force), natural

    def __enter__(self):
        c = self.model._kv_spill_io.counters
        self.w0, self.r0 = c.write_bytes, c.read_bytes
        self.model._kv_spill_force = self.force
        return self

    def __exit__(self, exc_type, *_):
        self.model._kv_spill_force = ()
        if exc_type is not None:
            return False
        c = self.model._kv_spill_io.counters
        wrote, read = c.write_bytes - self.w0, c.read_bytes - self.r0
        print(f"[t7] arm force={self.force} natural={self.natural}: spill wrote {wrote} B, "
              f"read {read} B, spilled_layers={c.spilled_layers}")
        if self.force or self.natural:
            assert wrote > 0 and read > 0, (
                f"the arm moved no spill bytes (wrote {wrote}, read {read}): the spill "
                f"cache is not in the forward path")
            if self.force:
                assert c.spilled_layers == len(self.force), (c.spilled_layers, self.force)
            else:
                assert 0 < c.spilled_layers <= len(_forced(self.model)), c.spilled_layers
        else:
            assert wrote == 0 and read == 0, (
                f"the unforced arm spilled (wrote {wrote}, read {read}); the comparison "
                f"would not be forced against unforced")
        return False


def _prefill(model, ids):
    """Through `_chunked_prefill`, as generate and speculative_generate prefill."""
    out = model.forward(input_ids=ids, past_key_values=None, use_cache=True, return_dict=True)
    # A chunked prefill returns its LAST chunk's logits only.
    assert out.logits.shape[1] == ids.shape[1] - model.prefill_chunk_size, out.logits.shape
    return out


def _step(model, kv, tok):
    return model.forward(input_ids=tok, past_key_values=kv, use_cache=True, return_dict=True)


def _ring_caps(kv):
    return [t.shape[-2] for t in kv.key_cache]


def _manual_greedy_logits(model, ids, steps, record=None):
    """Prefill (two chunks) + `steps` one-token greedy forwards. Every logit row,
    copied to the host: the prefill's last chunk, then one row per step. `record`
    (a dict) receives the cache's type and its ring capacities after the prefill
    and at the end."""
    with torch.no_grad():
        out = _prefill(model, ids)
        rows = [out.logits[0].cpu()]
        kv, logits = out.past_key_values, out.logits[:, -1]
        if record is not None:
            record.update(type=type(kv), caps_prefill=_ring_caps(kv))
        for _ in range(steps):
            out = _step(model, kv, logits.argmax(-1, keepdim=True))
            kv, logits = out.past_key_values, out.logits[:, -1]
            rows.append(logits[0].cpu())
        if record is not None:
            record.update(caps_end=_ring_caps(kv), len_end=kv.get_seq_length())
    return rows


def _crop_then_continue(model, ids):
    """Prefill, a (draft_tokens + 1)-position verify-shaped forward, crop back
    draft_tokens (the verify trim), then CROP_STEPS one-token forwards."""
    draft = int(model.draft_tokens)
    with torch.no_grad():
        out = _prefill(model, ids)
        rows = [out.logits[0].cpu()]
        kv = out.past_key_values
        n0 = kv.get_seq_length()
        first = out.logits[:, -1].argmax(-1, keepdim=True)
        wide = torch.cat([first, ids[:, 1:1 + draft]], dim=1)   # drafts that will be rejected
        out = model.forward(input_ids=wide, past_key_values=kv, use_cache=True, return_dict=True)
        rows.append(out.logits[0].cpu())
        model._trim_kv_cache(kv, n0 + 1)
        assert kv.get_seq_length() == n0 + 1
        logits = out.logits[:, 0]
        for _ in range(CROP_STEPS):
            out = _step(model, kv, logits.argmax(-1, keepdim=True))
            kv, logits = out.past_key_values, out.logits[:, -1]
            rows.append(logits[0].cpu())
    return rows


def _crop_below_watermark_then_continue(model, ids):
    """Prefill, then `_trim_kv_cache(kv, CROP_TO)` called OUTSIDE inference mode,
    as every engine caller of crop runs (the forward made the cache inside it),
    then CROP_STEPS one-token forwards. Returns (rows, bytes the crop reloaded)."""
    from vaayu.kv_spill.cache import SpillKVCache
    with torch.no_grad():
        out = _prefill(model, ids)
    rows = [out.logits[0].cpu()]
    kv = out.past_key_values
    if isinstance(kv, SpillKVCache) and kv.spilled_layers:
        g = model._kv_spill_io.plan.granularity
        # Premise: below every spilled layer's written watermark, inside a block,
        # so the crop drains, re-reads a block and writes part of it into the tail.
        assert CROP_TO < min(kv._submitted.values()) and CROP_TO % g, (kv._submitted, g)
    c = model._kv_spill_io.counters
    r0 = c.read_bytes
    assert not torch.is_inference_mode_enabled()
    model._trim_kv_cache(kv, CROP_TO)
    reloaded = c.read_bytes - r0
    assert kv.get_seq_length() == CROP_TO
    tok = ids[:, CROP_TO:CROP_TO + 1]
    with torch.no_grad():
        for _ in range(CROP_STEPS):
            out = _step(model, kv, tok)
            kv, logits = out.past_key_values, out.logits[:, -1]
            rows.append(logits[0].cpu())
            tok = logits.argmax(-1, keepdim=True)
    return rows, reloaded


def _assert_rows_equal(ref, got, what):
    assert len(ref) == len(got)
    for n, (a, b) in enumerate(zip(ref, got)):
        assert a.shape == b.shape and a.dtype == b.dtype, (what, n, a.shape, b.shape)
        if not torch.equal(a, b):
            diff = (a.double() - b.double()).abs()
            raise AssertionError(
                f"{what}: logit row {n} (0 = prefill) is not bitwise equal: "
                f"{int((a != b).sum())} elements differ, max |diff| {float(diff.max())}")


def _generate(model, ids, lookup):
    """The server's generation path for this load: speculative_generate when a
    speculator is loaded, else generate (choose_speculative_target)."""
    if lookup:
        return model.speculative_generate(input_ids=ids, max_new_tokens=STEPS)
    return model.generate(input_ids=ids, max_new_tokens=STEPS, use_cache=True,
                          do_sample=False)


# --- the tests ------------------------------------------------------------------

# Task 11a: the host ring is page-locked only while a request spills, and its RAM
# comes out of the RAM layer cache then. FIRST in the file on purpose: its load is
# fresh, so "after load" really is (nothing has spilled yet), and the load's
# `[Vaayu-Cache]` line is captured.

_NOISE = 4 * 2 ** 20       # allocator noise in an RssAnon difference


def _ring_state(model):
    """(arena bytes resident, held, cache budget, cache usage, process RssAnon B)."""
    from tests.test_kv_spill_io import _rss_kib, resident_bytes
    io, rc = model._kv_spill_io, model.ram_cache
    rc._clone_pool.submit(lambda: None).result()        # every clone queued so far landed
    return (resident_bytes(io._arena.tensor.data_ptr(), io.host_bytes), io.host_held,
            rc.budget_bytes, rc.current_usage, _rss_kib("RssAnon") * 1024)


def _fmt(tag, st):
    a, held, b, u, rss = st
    return (f"[t11a] {tag}: arena resident {a} B, held={held}, RAM cache budget {b} B, "
            f"current_usage {u} B, RssAnon {rss} B")


def test_the_host_ring_is_held_only_while_a_request_spills(loads, capsys):
    """After load the ring is mapped, not resident, and the RAM layer cache has its
    whole budget. The cache is then made exactly full (budget = what it holds, as
    Llama-3.3-70B's is at load), so the hold must evict. A forced request holds
    the ring (resident = its bytes, budget lowered by them, usage within budget);
    the next, unforced request releases it (nothing resident, budget back) and
    the cache refills.

    Process RssAnon over the hold may exceed its pre-hold value by at most one
    cached layer plus whatever the ring needs beyond everything the cache holds.
    The layer: the forward's seed prefetch is submitted before begin_forward, so
    on a cache hit it holds the first cached layer's tensors while the hold runs;
    that layer is evicted only when the whole cache goes. The excess: on
    Llama-3.2-1B's default window the ring (1.08 GB) is larger than all its
    cached layers (0.97 GB); where the cache holds at least the ring (Llama-3.3-70B:
    0.47 GB against 34 layers) the excess is 0 and the bound is one layer. Plus
    4 MiB of allocator noise, as test_kv_spill_io's ring test allows (measured
    2026-12-24: 77,824 B over the two terms at the hold)."""
    import re
    model = loads.get("on")
    load_out = capsys.readouterr().out
    _spill_on(model)
    io, rc = model._kv_spill_io, model.ram_cache
    (budget_line,) = [ln for ln in load_out.splitlines()
                      if ln.startswith("[Vaayu-Cache] RAM layer cache budget")]
    (on_line,) = [ln for ln in load_out.splitlines() if ln.startswith("[Vaayu-Spill] ON")]
    with capsys.disabled():
        print(f"\n[t11a] load: {budget_line}\n[t11a] load: {on_line}")
    ring = io.host_bytes
    assert budget_line.endswith(f"; KV spill host ring {ring / 1e9:.2f} GB comes out of it "
                                f"only while a request spills"), budget_line
    assert "taken out" not in budget_line
    st0 = _ring_state(model)
    a0, held0, b0, u0, _ = st0
    cached = {name: sum(t.nbytes for t in ts.values()) for name, ts in rc.cache.items()}
    layer = max(cached.values())
    with capsys.disabled():
        print(_fmt("after load", st0) + f"; {len(cached)} cached layers, largest {layer} B, "
              f"host ring {ring} B")
    assert a0 == 0 and not held0, "the load pinned or touched the host ring"
    assert cached and u0 == sum(cached.values()) <= b0
    assert f"{b0 / 1e9:.1f} GB" in budget_line, "the cache's budget is not the load's figure"

    ids = _prompt_ids(model)
    # A fresh load's first request grows RssAnon once (one-time native allocations;
    # measured 2026-12-24 on this load: +699 MB over it, with the same cache
    # contents and the ring never held), which is not the hold's: warm up.
    with _Arm(model, ()):
        _generate(model, ids, lookup=False)
    at_hold = []
    real_hold = io.hold_host

    def hold():
        was = io.host_held
        real_hold()
        if not was and io.host_held:                  # the transition, measured in place
            at_hold.append(_ring_state(model))
    io.hold_host = hold
    real_lend, lend_ms = io.on_hold, []

    def lend(nbytes):                                 # the hold's cost beside the pin
        t0 = time.perf_counter()
        note = real_lend(nbytes)
        lend_ms.append((time.perf_counter() - t0) * 1e3)
        return note
    io.on_hold = lend
    rc.budget_bytes = u0                              # exactly full
    try:
        pre = _ring_state(model)
        with _Arm(model, _forced(model)):
            _generate(model, ids, lookup=False)
        st1 = _ring_state(model)
        held_out = capsys.readouterr().out
        with _Arm(model, ()):
            _generate(model, ids, lookup=False)
        st2 = _ring_state(model)
        with _Arm(model, ()):
            _generate(model, ids, lookup=False)
        st3 = _ring_state(model)
        released_out = capsys.readouterr().out
    finally:
        del io.hold_host
        io.on_hold = real_lend
        io.release_host()
        rc.budget_bytes = b0
    bound = max(0, ring - u0) + layer + _NOISE
    held = [ln for ln in held_out.splitlines() if "host ring held" in ln]
    released = [ln for ln in released_out.splitlines() if "host ring released" in ln]
    with capsys.disabled():
        print(_fmt("pre-hold (cache made full)", pre))
        for st in at_hold:
            print(_fmt("right after the hold", st))
        print(_fmt("after the forced request (held)", st1))
        print(_fmt("after the next, unforced request (released)", st2))
        print(_fmt("after one more unforced request", st3))
        print("[t11a] log: " + " | ".join(held + released))
        print(f"[t11a] RAM cache lend (shrink: clone drain, eviction, malloc_trim) "
              f"{', '.join(f'{ms:.1f}' for ms in lend_ms)} ms")
        print(f"[t11a] RssAnon over the hold: {at_hold[0][4] - pre[4]:+d} B at the hold, "
              f"{st1[4] - pre[4]:+d} B after the request; bound {bound} B = ring beyond the "
              f"cache {max(0, ring - u0)} B + one cached layer {layer} B + {_NOISE} B")
    assert len(at_hold) == 1 and len(held) == 1 and len(released) == 1, (held, released)
    m = re.fullmatch(r"\[Vaayu-Spill\] host ring held: (\d+\.\d\d) GB pinned in (\d+\.\d) ms "
                     r"\(RAM layer cache lend (\d+\.\d) ms\); "
                     r"RAM layer cache gave back (\d+) layer\(s\) \((\d+\.\d\d) GB\), budget "
                     r"(-?\d+\.\d\d) -> (-?\d+\.\d\d) GB", held[0])
    assert m and m.group(1) == f"{ring / 1e9:.2f}", held[0]
    # The line's lend figure times on_hold, which here is the test's own timer around
    # the real lend: it can only be larger (to the line's 0.1 ms rounding).
    assert len(lend_ms) == 1 and float(m.group(3)) + 0.05 >= lend_ms[0], (held[0], lend_ms)
    gave = int(m.group(4))
    assert gave == min(len(cached), -(-ring // layer)), (gave, ring, layer)
    assert re.fullmatch(rf"\[Vaayu-Spill\] host ring released in \d+\.\d ms; RAM layer cache "
                        rf"budget back to {u0 / 1e9:.2f} GB", released[0]), released[0]
    for st in (at_hold[0], st1):                      # held
        a, h, b, u, rss = st
        assert h and a == ring, "the held ring is not all resident"
        assert b == u0 - ring and u <= max(0, b)
        assert rss - pre[4] <= bound, f"RssAnon grew {rss - pre[4]} B over the hold"
    a, h, b, u, _ = st2                               # released
    assert not h and a == 0 and b == u0
    assert u > st1[3], "the cache did not refill after the release"
    assert st3[3] == u0, "the cache is not back to what it held before the hold"


def test_a_real_pin_failure_fails_that_request_naming_the_knob_and_the_next_runs(loads):
    """A REAL cudaHostRegister failure at hold time (the range is registered
    already, so the hold's own register fails): the forced request raises
    SpillIOError naming KV_SPILL through the engine's generate path, the RAM layer
    cache gets its budget back, and the next requests -- unforced, then forced
    (which holds now) -- run and give the same ids as before the failure."""
    from vaayu.kv_spill.io import SpillIOError
    model = loads.get("on")
    _spill_on(model)
    io, rc = model._kv_spill_io, model.ram_cache
    ids = _prompt_ids(model)
    with _Arm(model, ()):
        ref = _generate(model, ids, lookup=False).cpu()     # also releases a held ring
    assert not io.host_held
    b0 = rc.budget_bytes
    cudart = torch.cuda.cudart()
    ptr = io._arena.tensor.data_ptr()
    assert cudart.cudaHostRegister(ptr, io.host_bytes, 0) == cudart.cudaError.success
    model._kv_spill_force = _forced(model)
    try:
        with pytest.raises(SpillIOError, match="KV_SPILL") as exc:
            _generate(model, ids, lookup=False)
    finally:
        model._kv_spill_force = ()
        assert cudart.cudaHostUnregister(ptr) == cudart.cudaError.success
    print(f"\n[t11a] pin failure: {type(exc.value).__name__}: {exc.value}")
    assert not io.host_held and rc.budget_bytes == b0
    with _Arm(model, ()):
        unforced = _generate(model, ids, lookup=False).cpu()
    with _Arm(model, _forced(model)):
        forced = _generate(model, ids, lookup=False).cpu()
    assert io.host_held
    _ids_equal(ref, unforced, "unforced request after a pin failure")
    _ids_equal(ref, forced, "forced request after a pin failure")


@pytest.mark.parametrize("lookup", [True, False])
def test_forced_spill_greedy_ids_match_with_and_without_prompt_lookup(loads, lookup):
    model = loads.get("on_lookup" if lookup else "on")
    _spill_on(model)
    assert (model.speculator is not None) == lookup, model.speculative_status
    ids = _prompt_ids(model)
    drafted = []
    if lookup:
        orig = model.speculator.draft

        def counting_draft(*a, **kw):
            d, s = orig(*a, **kw)
            drafted.append(int(d.shape[1]))
            return d, s
        model.speculator.draft = counting_draft
    try:
        with _Arm(model, ()):
            ref = _generate(model, ids, lookup).cpu()
        with _Arm(model, _forced(model)):
            got = _generate(model, ids, lookup).cpu()
    finally:
        if lookup:
            del model.speculator.draft
    print(f"[t7] lookup={lookup}: {ref.shape[1] - ids.shape[1]} new tokens; "
          f"drafted per round {drafted}")
    if lookup:
        assert sum(drafted) > 0, "prompt lookup drafted nothing: no verify pass was exercised"
    if not torch.equal(ref, got):
        n = min(ref.shape[1], got.shape[1])
        diff = (ref[:, :n] != got[:, :n]).nonzero()
        at = int(diff[0, 1]) - ids.shape[1] if diff.numel() else n - ids.shape[1]
        raise AssertionError(f"greedy ids differ (lookup={lookup}): lengths {ref.shape[1]} / "
                             f"{got.shape[1]}, first difference at new token {at}")


def test_forced_spill_logits_are_bitwise_equal(loads):
    from vaayu.kv_spill.cache import SpillKVCache
    model = loads.get("on")
    _spill_on(model)
    ids = _prompt_ids(model)
    rec = {}
    with _Arm(model, ()):
        ref = _manual_greedy_logits(model, ids, steps=STEPS)
    with _Arm(model, _forced(model)):
        got = _manual_greedy_logits(model, ids, steps=STEPS, record=rec)
    assert rec["type"] is SpillKVCache
    _assert_rows_equal(ref, got, "forced vs unforced spill")


def test_forced_spill_crop_then_continue_is_bitwise(loads):
    model = loads.get("on")
    _spill_on(model)
    ids = _prompt_ids(model)
    with _Arm(model, ()):
        ref = _crop_then_continue(model, ids)
    with _Arm(model, _forced(model)):
        got = _crop_then_continue(model, ids)
    _assert_rows_equal(ref, got, "crop then continue, forced vs unforced")


def test_forced_spill_crop_below_the_watermark_outside_inference_mode_is_bitwise(loads):
    """A prefix-HIT or abort crop goes below what a spilled layer has written: the
    crop drains, re-reads a block and writes into the tail the forward made."""
    model = loads.get("on")
    _spill_on(model)
    ids = _prompt_ids(model)
    with _Arm(model, ()):
        ref, ref_reload = _crop_below_watermark_then_continue(model, ids)
    with _Arm(model, _forced(model)):
        got, reloaded = _crop_below_watermark_then_continue(model, ids)
    print(f"[t7] crop to {CROP_TO}: forced arm reloaded {reloaded} B, unforced {ref_reload} B")
    assert ref_reload == 0 and reloaded > 0
    _assert_rows_equal(ref, got, "crop below the watermark then continue, forced vs unforced")


def test_natural_mid_request_spill_is_bitwise(loads, monkeypatch):
    """The cap controller, not a force, spills layers that already hold KV: the cap
    is lowered for one arm so chunk 1 fits resident and chunk 2 does not."""
    from vaayu.kv_spill.cache import SpillKVCache
    model = loads.get("on")
    _spill_on(model)
    ids = _prompt_ids(model)
    with _Arm(model, ()):
        ref = _manual_greedy_logits(model, ids, steps=STEPS)
    plan, chunk = model._kv_spill_io.plan, model.prefill_chunk_size
    n = plan.n_kv_layers
    # Chunk 1 projects n rings of one grow_step; chunk 2 projects two grow_steps each
    # plus one layer's growth transient. Halfway between the two: chunk 1 runs
    # resident and the controller spills at chunk 2, layers holding chunk 1's KV.
    cap = (n * chunk + n * 2 * chunk) // 2 * plan.kv_layer_bytes_per_token
    begins = []
    orig = SpillKVCache.begin_forward

    def spy(self, n_new):
        orig(self, n_new)
        # A spilled layer keeps its length: what it held when the controller took it.
        begins.append((int(n_new), self.spilled_layers,
                       {i: self._seq_len[i] for i in self.spilled_layers}))
    monkeypatch.setattr(SpillKVCache, "begin_forward", spy)
    shape0 = model._vram_shape
    model._vram_shape = dataclasses.replace(shape0, kv_vram_cap_bytes=cap)
    try:
        with _Arm(model, (), natural=True):
            got = _manual_greedy_logits(model, ids, steps=STEPS)
    finally:
        model._vram_shape = shape0
        monkeypatch.undo()
    print(f"[t7] natural spill at cap {cap} B: forwards {[(b[0], b[1]) for b in begins[:3]]}")
    (n1, spilled1, _), (n2, spilled2, held2) = begins[0], begins[1]
    assert n1 == chunk and spilled1 == (), "premise: chunk 1 ran resident"
    assert spilled2 and set(spilled2) <= set(_forced(model)), spilled2
    assert held2 == {i: chunk for i in spilled2}, ("premise: each layer spilled holding "
                                                   "chunk 1's KV", held2)
    _assert_rows_equal(ref, got, "natural mid-request spill vs unspilled")


def test_decode_graphs_still_replay_on_pinned_layers(loads):
    model = loads.get("on")
    _spill_on(model)
    dg = model._decode_graphs
    assert model.speculator is None, "decode graphs run only without a speculator"
    assert dg is not None and not dg._disabled
    ids = _prompt_ids(model)
    # Warm (and capture) on an unforced request first, so the forced request's
    # decode tokens are replays.
    with _Arm(model, ()):
        _manual_greedy_logits(model, ids, steps=GRAPH_STEPS)
    replays0, refused0 = dg.stats["replays"], dg.stats["refused"]
    with _Arm(model, _forced(model)):
        _manual_greedy_logits(model, ids, steps=GRAPH_STEPS)
    replays, refused = dg.stats["replays"] - replays0, dg.stats["refused"] - refused0
    print(f"[t7] decode graphs over the forced request: {replays} replays, {refused} "
          f"refusals; stats {dict(dg.stats)}")
    assert not dg._disabled
    assert refused == 0, f"decode graphs refused {refused} layer(s) under forced spill"
    assert replays == GRAPH_STEPS * len(model._kv_spill_pinned), replays


def test_a_ring_growing_during_decode_replays_graphs_bitwise(loads):
    """A pinned layer's resident ring crosses a grow_step boundary in the middle of
    decode while its graphs replay; compared with the same arm with graphs off."""
    model = loads.get("on")
    _spill_on(model)
    dg = model._decode_graphs
    assert model.speculator is None and dg is not None and not dg._disabled
    chunk = model.prefill_chunk_size
    ids = _prompt_ids(model, exact=2 * chunk - GROW_MARGIN)
    assert GROW_STEPS > GROW_MARGIN
    with _Arm(model, ()):                           # warm the graphs
        _manual_greedy_logits(model, ids, steps=GRAPH_STEPS)
    rec = {}
    replays0, refused0 = dg.stats["replays"], dg.stats["refused"]
    with _Arm(model, _forced(model)):
        got = _manual_greedy_logits(model, ids, steps=GROW_STEPS, record=rec)
    replays, refused = dg.stats["replays"] - replays0, dg.stats["refused"] - refused0
    model._decode_graphs = None                     # forward reads it per call
    try:
        with _Arm(model, _forced(model)):
            ref = _manual_greedy_logits(model, ids, steps=GROW_STEPS)
    finally:
        model._decode_graphs = dg
    pinned = sorted(model._kv_spill_pinned)
    grew = [(rec["caps_prefill"][p], rec["caps_end"][p]) for p in pinned]
    print(f"[t7] ring growth during decode: pinned caps {grew[0]} at len {rec['len_end']}; "
          f"{replays} replays, {refused} refusals")
    assert all(a < rec["len_end"] <= b for a, b in grew), ("premise: grew during decode", grew)
    assert refused == 0 and not dg._disabled
    assert replays == GROW_STEPS * len(pinned), replays
    _assert_rows_equal(ref, got, "ring growth during decode, graphs on vs off")


def _forced_on_logits(loads):
    from vaayu.kv_spill.cache import SpillKVCache
    model = loads.get("on")
    _spill_on(model)
    chunk = model.prefill_chunk_size
    out = {}
    for name, ids, steps in (("prompt", _prompt_ids(model), STEPS),
                             ("grow", _prompt_ids(model, exact=2 * chunk - GROW_MARGIN),
                              GROW_STEPS)):
        rec = {}
        with _Arm(model, _forced(model)):
            out[name] = _manual_greedy_logits(model, ids, steps=steps, record=rec)
        assert rec["type"] is SpillKVCache, rec["type"]
    return out, sorted(model._kv_spill_pinned)


def _off_logits(loads):
    from vaayu.vaayu_base import FP8DynamicCache
    model = loads.get("off")
    st = model.kv_spill_status
    assert not st["on"] and model._kv_spill_plan is None, st
    prefix = model.layer_names_dict["layer_prefix"] + "."
    pinned = sorted(int(n[len(prefix):]) for n in model.pinned_layer_names
                    if n.startswith(prefix))
    chunk = model.prefill_chunk_size
    out = {}
    for name, ids, steps in (("prompt", _prompt_ids(model), STEPS),
                             ("grow", _prompt_ids(model, exact=2 * chunk - GROW_MARGIN),
                              GROW_STEPS)):
        rec = {}
        out[name] = _manual_greedy_logits(model, ids, steps=steps, record=rec)
        assert rec["type"] is FP8DynamicCache, rec["type"]
    return out, pinned


def test_forced_spill_logits_equal_a_spill_off_load(loads):
    """The user-facing bar: spill ON gives today's output. ON's resident rings grow
    by grow_step, OFF's double, and spilled layers return landing views: strides
    differ, the values may not. Twice: the ~700-token prompt, and a prompt that
    decodes across a two-chunk boundary (ON's rings grow by a chunk there, OFF's
    double)."""
    got, pinned_on = _forced_on_logits(loads)
    ref, pinned_off = _off_logits(loads)
    assert pinned_on == pinned_off, ("the two loads pinned different layers", pinned_on,
                                     pinned_off)
    for name in ("prompt", "grow"):
        _assert_rows_equal(ref[name], got[name], f"forced spill ON vs spill OFF load ({name})")


def test_an_unchunked_prefill_loads_spill_off(loads):
    """R31: PREFILL_CHUNK_SIZE=0 refuses spill at the gate, with that reason."""
    model = loads.get("unchunked")
    st = model.kv_spill_status
    assert st["on"] is False and st["reason"] == _UNCHUNKED, st
    assert model._kv_spill_plan is None and model._kv_spill_io is None


# --- Task 8: the prefix pool, aborts, borrows and release with spill ON --------

NEW_TOKENS = 16            # the gate's tail for the append / continuation shapes
_EXTRA = ("\n\n# Call every function above once and print what it returns.\n"
          "for fn in (scale_0, scale_1, scale_2):\n"
          "    print(fn([1, 2, 3], 2))\n")
_OTHER = ('''class Counter:
    """Count how often each word appears in a stream of lines."""

    def __init__(self):
        self.counts = {}

    def feed(self, line):
        for word in line.split():
            self.counts[word] = self.counts.get(word, 0) + 1
        return self

    def top(self, n):
        return sorted(self.counts.items(), key=lambda kv: -kv[1])[:n]


''')


def _text_ids(model, text):
    ids = model.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
    return ids.to(model.running_device)


def _pool(model):
    pc = model._prefix_cache
    assert pc is not None, "this load has no prefix pool"
    return pc


def _pool_clear(model):
    """Drop every pooled entry (drop releases a spill file)."""
    pc = _pool(model)
    for sid in list(pc._pool):
        pc.drop(sid)


def _spill_fds(model):
    """Open fds on files in this load's spill directory."""
    root = os.path.realpath(model._kv_spill_io.directory) + os.sep
    out = []
    for fd in os.listdir("/proc/self/fd"):
        try:
            link = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if link.startswith(root):
            out.append(link)
    return out


class _Recorder:
    """Keeps every forward's logits (on the host) while installed on `model`."""

    def __init__(self, model):
        self.model, self.rows = model, []

    def __enter__(self):
        real = self.model.forward

        @functools.wraps(real)
        def forward(*a, **k):
            out = real(*a, **k)
            self.rows.append(out.logits[0].detach().cpu())
            return out
        self.model.forward = forward
        return self

    def __exit__(self, *_):
        del self.model.forward
        return False


class _FailOnce:
    """The next acquire of `layer` (a spilled layer's read) raises, once."""

    def __init__(self, model, layer):
        self.io, self.layer, self.fired = model._kv_spill_io, int(layer), False

    def __enter__(self):
        real = self.io.acquire

        def acquire(layer_idx):
            if not self.fired and int(layer_idx) == self.layer:
                self.fired = True
                raise RuntimeError(f"injected spill read failure on layer {layer_idx}")
            return real(layer_idx)
        self.io.acquire = acquire
        return self

    def __exit__(self, *_):
        del self.io.acquire
        return False


def _turn(model, ids, lookup, session_id=None):
    """One request on the engine path this load serves through."""
    if lookup:
        return model.speculative_generate(input_ids=ids, max_new_tokens=STEPS,
                                          session_id=session_id)
    return model.generate(input_ids=ids, max_new_tokens=STEPS, use_cache=True,
                          do_sample=False, session_id=session_id)


def _ids_equal(ref, got, what):
    ref, got = ref.cpu(), got.cpu()
    if not torch.equal(ref, got):
        n = min(ref.shape[1], got.shape[1])
        diff = (ref[:, :n] != got[:, :n]).nonzero()
        at = int(diff[0, 1]) if diff.numel() else n
        raise AssertionError(f"{what}: ids differ (lengths {ref.shape[1]} / {got.shape[1]}, "
                             f"first difference at position {at})")


@torch.no_grad()
def _walk(model, ids, kv, steps=STEPS):
    """tests/test_prefix_hit_bitwise_gate.py's walk: greedy, feeding whatever
    positions the cache does not hold. (logit rows, positions fed per forward)."""
    rows, fed, cur = [], [], ids
    for _ in range(steps + 1):
        have = kv.get_seq_length()
        fed.append(int(cur.shape[1] - have))
        out = model.forward(input_ids=cur[:, have:], past_key_values=kv, use_cache=True,
                            return_dict=True)
        rows.append(out.logits[0, -1].cpu())
        cur = torch.cat([cur, out.logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    return rows, fed


@pytest.mark.parametrize("extra_tokens,whole_entry", [
    (0, False), (NEW_TOKENS, False), (NEW_TOKENS, True),
], ids=["resend", "append", "continuation"])
def test_prefix_hit_with_spill_is_bitwise_vs_no_pool_replay(loads, extra_tokens, whole_entry):
    """The gate's bar on a forced spill cache: both arms build the head with ONE
    forward over turn 1 and differ only in the pool round trip (to_cpu, pop,
    to_device, crop), so equality is achievable by construction."""
    model = loads.get("pool")
    _spill_on(model)
    pc = _pool(model)
    forced = _forced(model)
    ids1 = _prompt_ids(model)
    with torch.no_grad():
        seed = int(_prefill(model, ids1).logits[0, -1].argmax())   # unforced: just the token
    ids2 = ids1
    if extra_tokens:
        extra = _text_ids(model, _EXTRA)[:, :extra_tokens].clone()
        if whole_entry:
            extra[0, 0] = seed
        elif int(extra[0, 0]) == seed:
            extra[0, 0] = (seed + 1) % model.config.vocab_size
        ids2 = torch.cat([ids1, extra], dim=1)
    n1 = ids1.shape[1]
    want = n1 - 1 if extra_tokens == 0 else n1

    # HIT: head -> store -> lookup -> adopt -> walk.
    _pool_clear(model)
    with _Arm(model, forced):
        with torch.no_grad():
            out = _prefill(model, ids1)
        head = out.past_key_values
        assert int(out.logits[0, -1].argmax()) == seed
        model._persist_and_store(pc, "s1", head, ids1[0].tolist() + [seed])
        entry = pc._pool["s1"]
        assert entry.spilled and entry.nbytes == head.resident_bytes(), "premise: a spilled entry"
        restored, match = pc.lookup("s1", ids2[0].tolist(), device=model.running_device)
        assert restored is head, "a checkout hands back the pooled cache itself"
        assert set(restored.spilled_layers) == set(forced)
        match = model._adopt_prefix_hit(restored, match, ids2.shape[1], "s1", ids2[0].tolist())
        assert match == want and restored.get_seq_length() == match, (match, want)
        hit_rows, hit_fed = _walk(model, ids2, restored)
    restored.release_spill()
    # Reference: head -> crop -> walk, the pool out of the way.
    with _Arm(model, forced):
        with torch.no_grad():
            ref_kv = _prefill(model, ids1).past_key_values
        ref_kv.crop(match)
        ref_rows, ref_fed = _walk(model, ids2, ref_kv)
    ref_kv.release_spill()
    print(f"[t8] prefix HIT ({extra_tokens}, whole_entry={whole_entry}): match {match}, "
          f"fed {hit_fed[:3]}..., spilled {sorted(forced)}")
    assert hit_fed[0] == ids2.shape[1] - match
    assert ref_fed == hit_fed
    _assert_rows_equal(ref_rows, hit_rows, "prefix HIT vs no-pool replay, forced spill")


@pytest.mark.parametrize("lookup", [True, False])
def test_abort_mid_spilled_forward_restores_a_correct_entry(loads, lookup):
    """Turn 2 (a HIT on turn 1's entry) dies inside a spilled layer's read in its
    prefill. The entry goes back at a length every layer holds, and the resent
    turn 2 is BITWISE (ids and logits) the turn 2 of an arm that never died and
    the turn 2 of an arm with nothing spilled. The failing layer is the middle
    forced layer (layer 12 on Llama-3.2-1B, 44 on Llama-3.3-70B)."""
    model = loads.get("pool" if lookup else "pool_gen")
    _spill_on(model)
    pc = _pool(model)
    forced = _forced(model)
    layer = sorted(forced)[len(forced) // 2]
    ids1 = _prompt_ids(model)
    extra = _text_ids(model, _EXTRA)

    def turn1():
        _pool_clear(model)
        out1 = _turn(model, ids1, lookup, "s")
        return out1, torch.cat([out1, extra], dim=1)

    with _Arm(model, forced):                         # the arm that never dies
        _, ids2 = turn1()
        with _Recorder(model) as rec:
            clean = _turn(model, ids2, lookup, "s")
    clean_rows = rec.rows
    with _Arm(model, forced):
        out1, ids2b = turn1()
        assert torch.equal(ids2b, ids2), "premise: turn 1 is deterministic"
        before = pc._pool["s"]
        # What turn 2 adopts: the whole entry, cropped to what its cache holds.
        # (A speculative turn's cache can hold MORE than its token_ids -- the
        # last round's verify keeps every accepted position before the
        # max_new_tokens cap trims `generated` -- so neither figure alone.)
        keep = min(len(before.token_ids), before.cache.get_seq_length())
        with _FailOnce(model, layer) as fail, pytest.raises(RuntimeError, match="injected"):
            _turn(model, ids2, lookup, "s")
        assert fail.fired
        entry = pc._pool["s"]
        lengths = entry.cache.kv_layer_lengths()
        print(f"[t8] abort on layer {layer} (lookup={lookup}): entry back at "
              f"{len(entry.token_ids)} tokens, layer lengths {sorted(set(lengths))}, "
              f"spilled {entry.cache.spilled_layers}")
        assert set(lengths) == {keep} and len(entry.token_ids) == keep, (lengths, keep)
        assert entry.spilled and entry.cache.spill_disk_bytes() > 0
        with _Recorder(model) as rec:
            resent = _turn(model, ids2, lookup, "s")
    resent_rows = rec.rows
    _ids_equal(clean, resent, "resent turn 2 vs the arm that never died")
    _assert_rows_equal(clean_rows, resent_rows, "resent turn 2 vs the arm that never died")
    # The same two turns on the same load with NOTHING spilled (the arm checks that
    # it moved no spill bytes). Not a cold run: a cold run is no reference for a HIT
    # (repo memory pool_vs_replay_exact_bar). Measured on Llama-3.3-70B, main as
    # well: the HIT and a cold run of this turn 2 part at generated token 25, where
    # the cold run's top-2 margin is an exact bf16 tie (0.0000), spill or not.
    with _Arm(model, ()):                             # unforced: spill moves no bits
        _, ids2u = turn1()
        assert torch.equal(ids2u, ids2), "turn 1 forced vs unforced"
        with _Recorder(model) as rec:
            unforced = _turn(model, ids2, lookup, "s")
    _ids_equal(unforced, resent, "resent turn 2 vs the same turn with nothing spilled")
    _assert_rows_equal(rec.rows, resent_rows,
                       "resent turn 2 vs the same turn with nothing spilled")
    _pool_clear(model)


def _entry_file(entry):
    c = entry.cache
    st = getattr(c, "spill_state", None)
    return st.file if st is not None else c._file


@pytest.mark.parametrize("kind", ["pool", "pool_compress"])
def test_cross_session_borrow_copies_spilled_segments(loads, kind):
    """Another session's prompt shares the owner's first prefill chunk: the
    borrower gets a COPY on a spill file of its own and its cold run's ids;
    the owner's entry (file and bytes) is untouched and its next HIT is bitwise
    the HIT of an arm with no borrow. The borrowed prefix is exactly one prefill
    chunk, so the borrower's tail is the very forward a cold run's second chunk
    is (same rows, same cache contents)."""
    model = loads.get(kind)
    _spill_on(model)
    pc = _pool(model)
    assert (pc.compress_bits is not None) == (kind == "pool_compress")
    forced = _forced(model)
    chunk = model.prefill_chunk_size
    ids1 = _prompt_ids(model)
    other = _text_ids(model, _OTHER)
    assert int(other[0, 0]) != int(ids1[0, chunk]), "premise: the match stops at the chunk"
    ids_b = torch.cat([ids1[:, :chunk], other], dim=1)
    assert chunk < ids_b.shape[1] < 2 * chunk, ids_b.shape
    extra = _text_ids(model, _EXTRA)

    with _Arm(model, forced):                         # no borrow
        _pool_clear(model)
        out1 = _turn(model, ids1, True, "own")
        with _Recorder(model) as rec_a:
            own_a = _turn(model, torch.cat([out1, extra], dim=1), True, "own")
    with _Arm(model, forced):                         # borrow, then the owner's HIT
        _pool_clear(model)
        out1b = _turn(model, ids1, True, "own")
        assert torch.equal(out1b, out1), "premise: turn 1 is deterministic"
        e_own = pc._pool["own"]
        f_own = _entry_file(e_own)
        disk_own = f_own.allocated_bytes
        assert e_own.spilled and disk_own > 0
        borrows = pc.borrows
        bor = _turn(model, ids_b, True, "bor")
        assert pc.borrows == borrows + 1, "premise: the borrower borrowed"
        assert pc._pool["own"] is e_own and _entry_file(e_own) is f_own
        assert f_own.allocated_bytes == disk_own, "the borrow changed the owner's file"
        f_bor = _entry_file(pc._pool["bor"])
        assert f_bor is not None and f_bor is not f_own and f_bor.allocated_bytes > 0
        with _Recorder(model) as rec_b:
            own_b = _turn(model, torch.cat([out1, extra], dim=1), True, "own")
    print(f"[t8] borrow ({kind}): owner file {disk_own} B untouched; borrower file "
          f"{f_bor.allocated_bytes} B")
    _ids_equal(own_a, own_b, "owner's next HIT, borrow vs no borrow")
    _assert_rows_equal(rec_a.rows, rec_b.rows, "owner's next HIT, borrow vs no borrow")
    with _Arm(model, forced):                         # the borrower, cold
        _pool_clear(model)
        cold = _turn(model, ids_b, True, "bor")
    _ids_equal(cold, bor, f"borrower vs a cold run ({kind})")
    _pool_clear(model)


@pytest.mark.parametrize("lookup", [True, False])
def test_pool_off_requests_release_their_spill_files(loads, lookup):
    """R32: with the pool off nobody keeps a request's cache, so the request
    closes its spill file when it ends -- finished or aborted."""
    model = loads.get("on_lookup" if lookup else "on")
    _spill_on(model)
    assert model._prefix_cache is None
    forced = _forced(model)
    layer = sorted(forced)[len(forced) // 2]
    io = model._kv_spill_io
    ids = _prompt_ids(model)
    gc.collect()
    base_fds, base_used = set(_spill_fds(model)), io.disk_used_bytes()
    made, real = [], model._create_kv_cache
    model._create_kv_cache = lambda: made.append(real()) or made[-1]
    try:
        for n in range(3):
            with _Arm(model, forced):
                _turn(model, ids, lookup)
            assert len(made) == n + 1, "premise: the request made its own cache"
            assert made[-1].spilled_layers and made[-1]._file is None, (
                "a finished request left its spill file open")
            assert set(_spill_fds(model)) <= base_fds and io.disk_used_bytes() <= base_used
        with _Arm(model, forced), _FailOnce(model, layer) as fail:
            with pytest.raises(RuntimeError, match="injected"):
                _turn(model, ids, lookup)
        assert fail.fired and len(made) == 4
        assert made[-1]._file is None, "an aborted request left its spill file open"
        assert set(_spill_fds(model)) <= base_fds and io.disk_used_bytes() <= base_used
    finally:
        del model._create_kv_cache
    print(f"[t8] pool off (lookup={lookup}): 4 requests, spill fds {len(_spill_fds(model))} "
          f"(baseline {len(base_fds)}), disk used {io.disk_used_bytes()} B")
