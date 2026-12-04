"""PREFILL-CANCEL task 2: the cancel poll in the layer loop.

These run the REAL `VaayuBaseModel.forward` over a stand-in model (CPU, no
checkpoint), so they pin behaviour, not source text.
"""
import pytest
import torch

import vaayu.vaayu_base as vb
from tests.test_s33_host_edits import _Cache, make, run


class _Poll:
    """A poll that counts its calls and answers True from call number `true_at` on."""

    def __init__(self, true_at=None):
        self.true_at, self.calls = true_at, 0

    def __call__(self):
        self.calls += 1
        return self.true_at is not None and self.calls >= self.true_at


def test_a_cancel_mid_prefill_raises_before_the_next_layer_runs():
    m = make(n_dec=3)
    m._cancel_check = _Poll(true_at=3)   # embed, layers.0 polled False/False; layers.1 polled True
    with pytest.raises(vb.PrefillCancelled) as err:
        run(m, new=7)
    assert len(m.dec[0].calls) == 1
    assert m.dec[1].calls == [] and m.dec[2].calls == []
    assert "layers.1" in str(err.value)


def test_a_cancel_on_the_first_layer_raises_with_no_layer_run():
    m = make(n_dec=3)
    m._cancel_check = _Poll(true_at=1)
    with pytest.raises(vb.PrefillCancelled):
        run(m, new=7)
    assert [d.calls for d in m.dec] == [[], [], []]


def test_a_decode_step_never_polls_even_when_cancelled():
    m = make(n_dec=3)
    poll = _Poll(true_at=1)
    m._cancel_check = poll
    run(m, new=1)
    assert poll.calls == 0
    assert [len(d.calls) for d in m.dec] == [1, 1, 1]


def test_the_poll_runs_once_per_layer_on_a_multi_query_forward():
    m = make(n_dec=3)
    poll = _Poll()
    m._cancel_check = poll
    run(m, new=7)
    assert poll.calls == len(m.layer_names)


def test_an_unchunked_long_prefill_is_still_cancellable():
    m = make(n_dec=3)
    m.prefill_chunk_size = 0
    m._cancel_check = _Poll(true_at=2)
    with pytest.raises(vb.PrefillCancelled):
        run(m, new=64)


def test_no_cancel_check_leaves_the_forward_bit_identical():
    # One commit holds one binary, so the bar is that the two no-poll spellings
    # agree exactly. The real before/after bar is the bitwise prefix and dense gates.
    absent = make(n_dec=3)
    assert not hasattr(absent, "_cancel_check")
    explicit = make(n_dec=3)
    explicit._cancel_check = None
    a, b = run(absent, new=7), run(explicit, new=7)
    ta = a[0] if isinstance(a, (tuple, list)) else getattr(a, "logits", None)
    tb = b[0] if isinstance(b, (tuple, list)) else getattr(b, "logits", None)
    assert torch.equal(ta, tb)
    assert [len(d.calls) for d in absent.dec] == [len(d.calls) for d in explicit.dec] == [1, 1, 1]


def test_a_cancel_on_a_chunk_major_prefill_is_honoured():
    # The shape the measured 76.6 s MiniMax prefill ran: `input_ids` is a LIST of
    # 1-D chunk tensors and `_seq_total` comes from `_chunk_major_lens`, set as
    # `_chunked_prefill` sets them. NOTE: a list with `_chunk_major_lens` None
    # falls to `_seq_total`'s `else 0` branch and silently disables the poll; that
    # is not production-reachable (`_chunked_prefill` sets the lens before it calls
    # `forward`, and the batched paths pass tensors), so no code handles it.
    m = make(n_dec=3)
    chunks = [torch.zeros(4, dtype=torch.long), torch.zeros(3, dtype=torch.long)]
    m._chunk_major_lens = [int(c.shape[0]) for c in chunks]
    m._chunk_major_n = len(chunks)
    m._cancel_check = _Poll(true_at=3)
    with pytest.raises(vb.PrefillCancelled) as err:
        vb.VaayuBaseModel.forward(
            m, input_ids=chunks, past_key_values=_Cache(0), use_cache=True,
            return_dict=True)
    assert len(m.dec[0].calls) == len(chunks)   # layers.0 ran once per chunk element
    assert m.dec[1].calls == [] and m.dec[2].calls == []
    assert "layers.1" in str(err.value)
    assert "7 positions" in str(err.value)


def test_the_dying_forward_hands_back_what_it_held():
    m = make(n_dec=3, pinned=[])         # nothing pinned: every layer is streamed, so `_held` can be set
    m._cancel_check = _Poll(true_at=3)
    seen = []
    m._release_failed_forward = lambda held, batch, exc=None: seen.append((held, exc))
    with pytest.raises(vb.PrefillCancelled) as err:
        run(m, new=7)
    assert len(seen) == 1
    assert seen[0][0] is None            # the abort point holds nothing, though layers.0 streamed one before it
    assert len(m.dec[0].calls) == 1 and m.dec[1].calls == []   # streamed layers did run before the cancel
    assert seen[0][1] is err.value       # the original exception, unchanged


class _Writes:
    """A decoder layer shaped like a real one: appends this chunk's K/V."""

    def __init__(self, idx, heads, head_dim):
        self.layer_idx, self.heads, self.head_dim = idx, heads, head_dim
        self.calls = 0

    def __call__(self, seq, past_key_values=None, **kwargs):
        self.calls += 1
        kv = torch.zeros((1, self.heads, seq.shape[1], self.head_dim))
        past_key_values.update(kv, kv, self.layer_idx)
        return (seq + 1.0,)


# Two contrasting attention geometries (CLAUDE.md section 5): kv heads x head dim.
GEOMETRIES = {"qwen3-next-like": (2, 256), "minimax-like": (8, 128)}


@pytest.mark.parametrize("geometry", sorted(GEOMETRIES))
def test_a_cancelled_forward_wrote_kv_only_for_the_layers_that_ran(geometry):
    heads, head_dim = GEOMETRIES[geometry]
    m = make(n_dec=3)
    for i in range(3):
        m.layers[1 + i] = m.dec[i] = _Writes(i, heads, head_dim)
    m._cancel_check = _Poll(true_at=4)   # layers.0 and layers.1 ran; layers.2 must not
    cache = vb.FP8DynamicCache(quantize=False)
    with pytest.raises(vb.PrefillCancelled):
        vb.VaayuBaseModel.forward(
            m, input_ids=torch.zeros(1, 7, dtype=torch.long),
            past_key_values=cache, use_cache=True)
    assert [d.calls for d in m.dec] == [1, 1, 0]
    assert cache._seq_len[0] == 7 and cache._seq_len[1] == 7
    assert len(cache._seq_len) == 2      # no slot was ever allocated for the layer that never ran


# ── task 3: plumbing the poll from the server to the model ───────────────────────

import inspect

from transformers.generation.utils import GenerationMixin

from vaayu.prefix_cache import PrefixCacheStore
from vaayu.server.engine import CancelToken, EngineHandle
from tests.test_cancellation import _req
from tests.test_server_engine import FakeModel
from tests.test_speculative_prefix_reuse import _FakeSpecModel


def _generate_model():
    """A bare VaayuBaseModel on the prefix-off path of the REAL `generate`."""
    model = vb.VaayuBaseModel.__new__(vb.VaayuBaseModel)
    model.running_device = "cpu"
    model._prefix_cache = None
    model._assert_context_fits = lambda *a, **k: None
    model._create_kv_cache = lambda: None
    return model


def _poll_fn():
    return False


def test_generate_sets_and_clears_the_cancel_check(monkeypatch):
    seen = []
    monkeypatch.setattr(
        GenerationMixin, "generate",
        lambda self, *a, **k: seen.append(getattr(self, "_cancel_check", None)) or [[0]])
    model = _generate_model()
    vb.VaayuBaseModel.generate(model, input_ids=torch.zeros((1, 3), dtype=torch.long),
                               max_new_tokens=2, cancel_check=_poll_fn)
    assert seen == [_poll_fn]
    assert model._cancel_check is None


def test_generate_clears_the_cancel_check_when_the_generation_raises(monkeypatch):
    def boom(self, *a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(GenerationMixin, "generate", boom)
    model = _generate_model()
    with pytest.raises(RuntimeError):
        vb.VaayuBaseModel.generate(model, input_ids=torch.zeros((1, 3), dtype=torch.long),
                                   max_new_tokens=2, cancel_check=_poll_fn)
    assert model._cancel_check is None


def test_cancel_check_is_not_forwarded_to_super_generate(monkeypatch):
    seen = []
    monkeypatch.setattr(GenerationMixin, "generate",
                        lambda self, *a, **k: seen.append(dict(k)) or [[0]])
    vb.VaayuBaseModel.generate(_generate_model(),
                               input_ids=torch.zeros((1, 3), dtype=torch.long),
                               max_new_tokens=2, cancel_check=_poll_fn)
    assert len(seen) == 1 and "cancel_check" not in seen[0]


class _SpyForwardSpecModel(_FakeSpecModel):
    """Records, at each forward call, whether the poll is installed and how wide it is."""

    def __init__(self, pc):
        super().__init__(pc)
        self.polls_seen = []   # (n_positions, getattr(self, "_cancel_check", None))

    def forward(self, input_ids, **kw):
        self.polls_seen.append((input_ids.shape[1], getattr(self, "_cancel_check", None)))
        return super().forward(input_ids, **kw)


def test_speculative_generate_scopes_the_cancel_check_to_the_prefill_forward():
    model = _SpyForwardSpecModel(PrefixCacheStore(budget_bytes=10 ** 9))
    prompt = torch.tensor([[1, 2, 3, 4, 5]])
    vb.VaayuBaseModel.speculative_generate(model, prompt, max_new_tokens=3,
                                           cancel_check=_poll_fn)
    assert model.polls_seen[0] == (5, _poll_fn), "the prefill forward must see the poll"
    assert len(model.polls_seen) > 1, "premise: a decode loop ran"
    assert getattr(model, "_cancel_check", None) is None


def test_a_speculative_verify_forward_never_sees_the_poll():
    model = _SpyForwardSpecModel(PrefixCacheStore(budget_bytes=10 ** 9))
    prompt = torch.tensor([[1, 2, 3, 4, 5]])
    vb.VaayuBaseModel.speculative_generate(model, prompt, max_new_tokens=4,
                                           cancel_check=_poll_fn)
    verifies = model.polls_seen[1:]
    assert verifies, "premise: at least one verify forward ran"
    assert all(p is None for _, p in verifies)


def test_speculative_generate_clears_the_cancel_check_when_prefill_raises():
    class Dying(_SpyForwardSpecModel):
        def forward(self, input_ids, **kw):
            raise vb.PrefillCancelled("layers.0")

    model = Dying(PrefixCacheStore(budget_bytes=10 ** 9))
    with pytest.raises(vb.PrefillCancelled):
        vb.VaayuBaseModel.speculative_generate(
            model, torch.tensor([[1, 2, 3]]), max_new_tokens=3, cancel_check=_poll_fn)
    assert getattr(model, "_cancel_check", None) is None


def test_build_generate_kwargs_installs_the_cancel_check_beside_the_criteria():
    t = CancelToken()
    kw = EngineHandle(FakeModel()).build_generate_kwargs(_req(), [1, 2, 3], cancel=t)
    assert "stopping_criteria" in kw
    assert kw["cancel_check"]() is False
    t.cancel()
    assert kw["cancel_check"]() is True


def test_build_generate_kwargs_omits_it_with_no_cancel():
    kw = EngineHandle(FakeModel()).build_generate_kwargs(_req(), [1, 2, 3])
    assert "cancel_check" not in kw


def test_cancel_check_is_a_bound_event_method_not_a_lambda_frame():
    t = CancelToken()
    kw = EngineHandle(FakeModel()).build_generate_kwargs(_req(), [1, 2, 3], cancel=t)
    assert kw["cancel_check"] == t._event.is_set


def test_batched_generate_never_receives_a_cancel_check():
    # run_batch reads only .get(...) keys out of build_generate_kwargs and never splats it.
    from vaayu.batch import BatchRequest
    assert "cancel_check" not in {f.name for f in __import__("dataclasses").fields(BatchRequest)}
    src = inspect.getsource(EngineHandle.run_batch)
    assert "**kwargs" not in src
    assert "cancel_check" not in src
