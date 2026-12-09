"""Wire-format models. Pure -- pydantic only, no torch, no model."""
import pytest
from pydantic import ValidationError

from vaayu.server.schemas import (ChatCompletionRequest, ChatCompletionResponse,
                                  Choice, PromptTokensDetails, ResponseMessage, Usage,
                                  make_completion_id)


def _req(**over):
    base = {"model": "vaayu", "messages": [{"role": "user", "content": "hi"}]}
    base.update(over)
    return ChatCompletionRequest(**base)


def test_minimal_request_parses_and_max_tokens_defaults_to_none():
    r = _req()
    # None, NOT a number: the cap is resolved later against the model's derived
    # window (stopping.resolve_max_tokens). A default here would be a literal.
    assert r.max_tokens is None
    # None, not False: "the server decides" (ServerConfig.default_stream, which
    # is True here). An explicit false in the request still wins.
    assert r.stream is None
    assert r.messages[0].role == "user"


def test_unknown_openai_fields_are_ignored_not_rejected():
    # Real clients send fields we do not implement (logit_bias, user, ...).
    # 422-ing on those breaks every off-the-shelf agent.
    r = _req(logit_bias={"1": 2}, user="agent-7", presence_penalty=0.3)
    assert r.model == "vaayu"


def test_vaayu_extras_are_declared_and_optional():
    r = _req(session_id="agent-7-turn-3")
    assert r.session_id == "agent-7-turn-3"
    assert _req().session_id is None
    assert _req().drafter_model_path is None
    assert _req().kv_cache_mode is None


def test_stop_accepts_a_string_or_a_list_and_normalises_to_a_list():
    assert _req(stop="```").stop == ["```"]
    assert _req(stop=["```", "</tool_call>"]).stop == ["```", "</tool_call>"]
    assert _req().stop == []


@pytest.mark.parametrize("field,bad", [
    ("temperature", -0.1), ("temperature", 2.1),
    ("top_p", -0.1), ("top_p", 1.1),
    ("top_k", -1),
    ("max_tokens", 0), ("max_tokens", -5),
])
def test_out_of_range_sampling_values_are_rejected(field, bad):
    with pytest.raises(ValidationError):
        _req(**{field: bad})


def test_n_is_refused_by_the_route_not_the_schema():
    # A pydantic validator answers 422; OpenAI answers 400, so `app.py` refuses
    # `n != 1` itself (tests/test_server_app.py). The schema must still parse it.
    assert _req(n=3).n == 3


@pytest.mark.parametrize("value,verdict", [
    (None, "accept"), ("auto", "accept"), ("none", "unenforced"),
    ("required", "refuse"), ("AUTO", "refuse"), ({}, "refuse"),
    ({"type": "function", "function": {"name": "f"}}, "refuse"),
    (5, "refuse"), (True, "refuse"), (["auto"], "refuse")])
def test_classify_tool_choice(value, verdict):
    from vaayu.server.schemas import classify_tool_choice
    assert classify_tool_choice(value) == verdict


def test_empty_messages_is_rejected():
    with pytest.raises(ValidationError):
        ChatCompletionRequest(model="vaayu", messages=[])


def test_tool_definitions_parse():
    r = _req(tools=[{
        "type": "function",
        "function": {"name": "read_file",
                     "description": "Read a file",
                     "parameters": {"type": "object",
                                    "properties": {"path": {"type": "string"}}}},
    }])
    assert r.tools[0].function.name == "read_file"


def test_completion_ids_are_unique_and_prefixed():
    a, b = make_completion_id(), make_completion_id()
    assert a.startswith("chatcmpl-") and b.startswith("chatcmpl-")
    assert a != b


def test_response_serialises_with_the_openai_field_names():
    resp = ChatCompletionResponse(
        id="chatcmpl-x", created=1, model="vaayu",
        choices=[Choice(index=0,
                        message=ResponseMessage(role="assistant", content="hello"),
                        finish_reason="stop")],
        usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5))
    d = resp.model_dump(exclude_none=True)
    assert d["object"] == "chat.completion"
    assert d["choices"][0]["message"]["content"] == "hello"
    assert d["usage"]["total_tokens"] == 5
    # tool_calls is absent, not null, when there are none.
    assert "tool_calls" not in d["choices"][0]["message"]


def test_openai_user_is_the_session_id_fallback():
    # OpenAI-native clients tag streams with `user`, never with Vaayu's
    # `session_id`. Dropping it silently cost them exact prefix matching with
    # no way to tell from the response.
    assert _req(user="agent-7").session_key == "agent-7"


def test_an_explicit_session_id_wins_over_user():
    # `user` is a stable END-USER id; session_id names one conversation. When
    # both arrive the narrower one is the right pool key.
    assert _req(user="alice", session_id="agent-7-turn-3").session_key == "agent-7-turn-3"


def test_session_key_is_none_when_neither_is_sent_so_auto_match_runs():
    assert _req().session_key is None
    assert _req(user="").session_key is None, "an empty user is not a session"


def test_content_array_of_text_parts_is_flattened_to_a_string():
    # OpenAI wire allows content as a list of parts; langchain_openai emits it
    # when a message is assembled from several blocks (system prompt + memory).
    # A text-only server renders one string, so the parts concatenate in order.
    r = _req(messages=[{"role": "system", "content": [
        {"type": "text", "text": "block one\n"},
        {"type": "text", "text": "\nblock two"},
    ]}])
    assert r.messages[0].content == "block one\n\nblock two"


def test_content_plain_string_still_passes_through():
    r = _req(messages=[{"role": "user", "content": "hi"}])
    assert r.messages[0].content == "hi"


def test_content_none_still_allowed_for_a_tool_call_message():
    r = _req(messages=[{"role": "assistant", "content": None}])
    assert r.messages[0].content is None


def test_non_text_content_part_is_refused_not_silently_dropped():
    # This server is text-only; an image part must fail loudly, naming it.
    with pytest.raises(ValidationError, match="image_url"):
        _req(messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "http://x/y.png"}},
        ]}])


def test_usage_carries_cached_tokens_at_the_openai_path():
    # The exact JSON path langchain_openai 1.4.2 maps to
    # usage_metadata.input_token_details.cache_read (chat_models/base.py:4168
    # non-streaming, :4222 streaming). A flat key would reach nothing.
    u = Usage(prompt_tokens=7517, completion_tokens=555, total_tokens=8072,
              prompt_tokens_details=PromptTokensDetails(cached_tokens=7516))
    d = u.model_dump(exclude_none=True)
    assert d["prompt_tokens_details"]["cached_tokens"] == 7516


def test_a_zero_cached_count_survives_exclude_none():
    # CACHED-TOKENS (D4): a real cold cache miss legitimately reports zero, so
    # exclude_none must drop the block only when the whole nested model is None.
    # A vanishing key on a miss is indistinguishable from a server that does
    # not send the field at all.
    d = Usage(prompt_tokens=11750, completion_tokens=1, total_tokens=11751,
              prompt_tokens_details=PromptTokensDetails(cached_tokens=0)
              ).model_dump(exclude_none=True)
    assert d["prompt_tokens_details"] == {"cached_tokens": 0}


def test_usage_omits_the_details_entirely_when_unknown():
    # CACHED-TOKENS (D4): an unattributable count must be absent, not zero and
    # not null, so a client cannot mistake "unknown" for "no cache hit".
    d = Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5
              ).model_dump(exclude_none=True)
    assert "prompt_tokens_details" not in d


def test_a_response_with_cached_tokens_still_parses_under_extra_ignore():
    # Usage keeps extra="ignore", so a strict-ish client round-tripping the
    # response must not 422 on the new nested block.
    resp = ChatCompletionResponse(
        id="chatcmpl-x", created=1, model="vaayu",
        choices=[Choice(index=0,
                        message=ResponseMessage(role="assistant", content="hello"),
                        finish_reason="stop")],
        usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5,
                    prompt_tokens_details=PromptTokensDetails(cached_tokens=2)))
    again = ChatCompletionResponse(**resp.model_dump(exclude_none=True))
    assert again.usage.prompt_tokens_details.cached_tokens == 2
