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
count.

The bar, from the user: forced-spill output is BITWISE identical -- logits
compared with torch.equal, never with a tolerance -- to the same load
unforced, and to a spill-OFF load (today's output). Every arm first proves its
premise from the spill I/O counters: a forced arm wrote and read spill bytes,
an unforced arm moved none. Without that, a cache that never spills would pass
every equality trivially.

ONE model alive at a time: `_Loads` tears the previous load down (SpillIO
closed, references dropped, gc, empty_cache) and checks nothing is left on the
device before the next load, so a reference load never plans against VRAM
another model holds.
"""
import gc
import os

import pytest
import torch

CKPT = os.environ.get("SPILL_DENSE_CKPT")

pytestmark = pytest.mark.skipif(
    not CKPT,
    reason="on-device: set SPILL_DENSE_CKPT to a dense checkpoint directory to run it")

STEPS = 64                 # one-token forwards after the prefill
GRAPH_STEPS = 8
CROP_STEPS = 16
PROMPT_TOKENS = 700        # about two prefill chunks at the default 512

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
}


def _load(kind):
    from vaayu import AutoModel
    print(f"\n[t7] loading {kind}: {_KINDS[kind]}")
    return AutoModel.from_pretrained(CKPT, max_pinned_layers=8, delete_original=False,
                                     enable_prefix_cache=False, **_KINDS[kind])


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
        io = getattr(m, "_kv_spill_io", None)
        if io is not None:
            io.close()
        del m, io
        gc.collect()
        # cuBLAS keeps one workspace per (handle, stream) for the life of the process,
        # allocated through the caching allocator: measured 8,519,680 B per stream a
        # load ran a matmul on (the RoPE precompute, the decode-graph capture
        # stream), still allocated after the model is gone. Process state, not a
        # model's: clear it so the check below can demand exactly zero.
        torch._C._cuda_clearCublasWorkspaces()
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


def _prompt_ids(model):
    tok = model.tokenizer
    body, i = "", 0
    while True:
        body += _BLOCK.format(i=i)
        ids = tok(body + _TAIL.format(i=i + 1), return_tensors="pt")["input_ids"]
        if ids.shape[1] >= PROMPT_TOKENS:
            break
        i += 1
    chunk = model.prefill_chunk_size
    # Premise: exactly two prefill chunks, the second one partial.
    assert chunk < ids.shape[1] < 2 * chunk, (ids.shape[1], chunk)
    return ids.to(model.running_device)


class _Arm:
    """Sets `_kv_spill_force` for one arm and checks its premise from the spill I/O
    counters on exit: a forced arm moved bytes both ways, an unforced arm none."""

    def __init__(self, model, force):
        self.model, self.force = model, tuple(force)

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
        print(f"[t7] arm force={self.force}: spill wrote {wrote} B, read {read} B, "
              f"spilled_layers={c.spilled_layers}")
        if self.force:
            assert wrote > 0 and read > 0, (
                f"the forced arm moved no spill bytes (wrote {wrote}, read {read}): the "
                f"spill cache is not in the forward path")
            assert c.spilled_layers == len(self.force), (c.spilled_layers, self.force)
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


def _manual_greedy_logits(model, ids, steps):
    """Prefill (two chunks) + `steps` one-token greedy forwards. Every logit row,
    copied to the host: the prefill's last chunk, then one row per step."""
    with torch.no_grad():
        out = _prefill(model, ids)
        rows = [out.logits[0].cpu()]
        kv, logits = out.past_key_values, out.logits[:, -1]
        for _ in range(steps):
            out = _step(model, kv, logits.argmax(-1, keepdim=True))
            kv, logits = out.past_key_values, out.logits[:, -1]
            rows.append(logits[0].cpu())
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
    model = loads.get("on")
    _spill_on(model)
    ids = _prompt_ids(model)
    with _Arm(model, ()):
        ref = _manual_greedy_logits(model, ids, steps=STEPS)
    with _Arm(model, _forced(model)):
        got = _manual_greedy_logits(model, ids, steps=STEPS)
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
    assert replays > 0, "no decode graph replayed during the forced-spill request"


def _forced_on_logits(loads):
    model = loads.get("on")
    _spill_on(model)
    ids = _prompt_ids(model)
    with _Arm(model, _forced(model)):
        return _manual_greedy_logits(model, ids, steps=STEPS), sorted(model._kv_spill_pinned)


def _off_logits(loads):
    model = loads.get("off")
    st = model.kv_spill_status
    assert not st["on"] and model._kv_spill_plan is None, st
    prefix = model.layer_names_dict["layer_prefix"] + "."
    pinned = sorted(int(n[len(prefix):]) for n in model.pinned_layer_names
                    if n.startswith(prefix))
    return _manual_greedy_logits(model, _prompt_ids(model), steps=STEPS), pinned


def test_forced_spill_logits_equal_a_spill_off_load(loads):
    """The user-facing bar: spill ON gives today's output. ON's resident rings grow
    by grow_step, OFF's double, and spilled layers return landing views: strides
    differ, the values may not."""
    got, pinned_on = _forced_on_logits(loads)
    ref, pinned_off = _off_logits(loads)
    assert pinned_on == pinned_off, ("the two loads pinned different layers", pinned_on,
                                     pinned_off)
    _assert_rows_equal(ref, got, "forced spill ON vs spill OFF load")
