"""The clamp that turns a process-wide counter diff into a per-request
`cached_tokens`, and the figure it produces measured against the positions the
adopted cache actually holds. No checkpoint, no GPU, no server."""
import pytest
import torch

from vaayu.server.engine import GenerationResult, cached_prompt_tokens


def test_a_full_match_leaves_one_position_to_run():
    # documentation/server.md:303-305: the engine always re-runs at least the
    # last prompt token, and _adopt_prefix_hit (vaayu_base.py:7652-7653) clamps
    # to prompt_len - 1 for that reason. Reporting the raw 7517 would make
    # Rudra's `prompt_tokens - cached_tokens` read 0 new positions, which is
    # never true, and price that turn's prefill at zero.
    assert cached_prompt_tokens(7517, 7517) == 7516


def test_a_partial_match_is_reported_unchanged():
    # The clamp must not fire here: 4631 positions really were reused and
    # 4839 - 4631 = 208 really were prefilled.
    assert cached_prompt_tokens(4631, 4839) == 4631


def test_a_miss_is_zero():
    assert cached_prompt_tokens(0, 11750) == 0


def test_a_declined_restore_reads_zero_with_no_special_case():
    # CACHED-TOKENS: record_declined_restore (prefix_cache.py:322-334) already
    # subtracts `matched` back out of the counter, so the diff IS 0 on a
    # decline. Asserted, not assumed.
    from vaayu.prefix_cache import PrefixCacheStore
    pc = PrefixCacheStore(budget_bytes=1 << 20)
    before = pc.matched_tokens
    pc.hits += 1
    pc.matched_tokens += 4631          # what lookup() counts
    pc.record_declined_restore(4631)   # what the declined adopt takes back
    assert cached_prompt_tokens(pc.matched_tokens - before, 4839) == 0


def test_a_diff_wider_than_the_prompt_cannot_overclaim():
    # CACHED-TOKENS: the counter is process-wide (engine.py:500-508). A
    # concurrent library caller in the same process makes the diff exceed this
    # request's prompt. The wire must never claim more cached positions than
    # the prompt has.
    assert cached_prompt_tokens(99_999, 4839) == 4838


@pytest.mark.parametrize("prompt_tokens", [0, 1])
def test_a_short_prompt_never_reports_a_negative_count(prompt_tokens):
    # prompt_tokens - 1 is 0 or -1 here. _adopt_prefix_hit declines a 1-token
    # prompt outright (`prompt_len <= 1`), so the honest answer is 0 -- not a
    # negative token count on the wire.
    assert cached_prompt_tokens(1, prompt_tokens) == 0


def test_generation_result_defaults_the_count_to_none():
    # 19 existing test fakes build GenerationResult without it; None also IS
    # the batched path's honest answer (the counter is batch-wide under N>1),
    # so the default is not a convenience.
    r = GenerationResult(text="hi", prompt_tokens=3, completion_tokens=2,
                         finish_reason="stop")
    assert r.cached_tokens is None


# ── the reported figure against the positions actually served ───────────────
#
# CACHED-TOKENS-ONE-LENGTH-OVERREPORT. The clamp above is the LAST step of the
# reported figure, not the only one. `matched_delta` comes off the store's
# `matched_tokens`, which counts the RAW match, and `_adopt_prefix_hit`'s crop
# can land the cache one position SHORT of that: an entry's `token_ids` run one
# past its cache (the last sampled token was never fed), `crop` is length-only
# with a `min`, and the `prompt_tokens - 1` clamp above does not fire when the
# prompt is longer than the entry. So a match that consumes the WHOLE entry is
# reported one position too high, on every cache class -- not only the
# one-length ones, which merely serve nothing else.
#
# The oracle is the adopted cache's own length. Never the counter: the counter
# is the thing under test.

def _wire_and_served(prompt, cache, stored_ids):
    """`(reported cached_tokens, positions the adopted cache holds)` for one
    turn, driven through the real `PrefixCacheStore` and the real
    `VaayuBaseModel._adopt_prefix_hit` as an unbound method."""
    from types import SimpleNamespace

    from vaayu.prefix_cache import PrefixCacheStore
    from vaayu.vaayu_base import VaayuBaseModel

    pc = PrefixCacheStore(budget_bytes=1 << 30)
    pc.store("sid", list(stored_ids), cache)
    before = pc.matched_tokens
    kv, m = pc.lookup("sid", list(prompt))
    assert kv is not None, "premise: this turn must be a HIT"
    model = SimpleNamespace(running_device="cpu", _kv_writer=None,
                            _prefix_cache=pc)
    VaayuBaseModel._adopt_prefix_hit(model, kv, m, len(prompt), "sid",
                                     list(prompt))
    return (cached_prompt_tokens(pc.matched_tokens - before, len(prompt)),
            kv.get_seq_length())


def _uniform_cache(fed):
    """A real `FP8DynamicCache` holding `fed` positions, as the pool holds one
    after a turn: `cache_is_one_length` is False for it, so this is the plain
    dense/MiniMax shape, not the recurrent one."""
    from transformers.models.llama.configuration_llama import LlamaConfig

    from vaayu.batch import cache_is_one_length
    from vaayu.vaayu_base import FP8DynamicCache

    cfg = LlamaConfig(num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=2, hidden_size=8)
    cache = FP8DynamicCache(quantize=False, config=cfg)
    for layer in range(2):
        cache.update(torch.zeros(1, 2, fed, 4), torch.zeros(1, 2, fed, 4), layer)
    assert cache.get_seq_length() == fed
    assert not cache_is_one_length(cache), "premise: the plain cache shape"
    return cache


def _declared_cache(fed):
    """The other kind: a cache servable at exactly one length (S34). The
    sibling fake is the STORE's view of one; adoption also calls `to_device`."""
    from tests.test_one_length_cache import _DeclaredCache

    class _Adoptable(_DeclaredCache):
        def to_device(self, device):
            pass

    return _Adoptable(fed=fed)


@pytest.mark.parametrize("make", [_uniform_cache, _declared_cache],
                         ids=["uniform", "one-length"])
@pytest.mark.parametrize("prompt", [[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5]],
                         ids=["continuation", "minimal-extend"])
def test_a_whole_entry_match_reports_only_the_positions_it_kept(make, prompt):
    """The shape the bug lives in: the match consumes the whole entry and the
    prompt is strictly longer, so neither the entry's own length nor the clamp
    corrects the raw count. Reporting 4 of a 3-position cache told the client
    one fewer new position than the engine prefilled."""
    wire, served = _wire_and_served(prompt, make(3), stored_ids=(1, 2, 3, 4))
    assert served == 3, "premise: the crop left the cache at its own length"
    assert wire == served, (
        f"reported {wire} cached positions of a cache holding {served}")


@pytest.mark.parametrize("make", [_uniform_cache, _declared_cache],
                         ids=["uniform", "one-length"])
def test_an_exact_resend_still_reports_the_clamped_count(make):
    """The neighbouring shape, which was already right: here the prompt is not
    longer, so `prompt_tokens - 1` fires and lands on the same number. Guards
    against a fix that double-subtracts."""
    wire, served = _wire_and_served([1, 2, 3, 4], make(3), stored_ids=(1, 2, 3, 4))
    assert (wire, served) == (3, 3)


def test_a_partial_match_is_untouched_by_the_correction():
    """A match that stops short of the entry crops exactly, so the raw count is
    already the served count and nothing may be taken back."""
    wire, served = _wire_and_served([1, 2, 3, 9, 9], _uniform_cache(3),
                                    stored_ids=(1, 2, 3, 4))
    assert (wire, served) == (3, 3)
