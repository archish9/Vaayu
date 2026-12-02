"""The clamp that turns a process-wide counter diff into a per-request
`cached_tokens`. Pure -- no model, no GPU, no server."""
import pytest

from vaayu.server.engine import GenerationResult, cached_prompt_tokens


def test_a_full_match_leaves_one_position_to_run():
    # documentation/server.md:520-521: the engine always re-runs at least the
    # last prompt token, and _adopt_prefix_hit (vaayu_base.py:7505-7507) clamps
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
    # CACHED-TOKENS: the counter is process-wide (engine.py:479-487). A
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
