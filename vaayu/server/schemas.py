"""OpenAI-compatible request/response models, plus Vaayu's own optional extras.

Pure pydantic: no torch, no model, no I/O.

`extra="ignore"` throughout is deliberate. Off-the-shelf agent clients send
fields this server does not implement (logit_bias, presence_penalty, user, ...);
rejecting those with a 422 would break every one of them. Fields Vaayu DOES
honour are declared explicitly, so an ignored field is genuinely unimplemented
rather than merely unnamed.
"""
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def make_completion_id() -> str:
    return "chatcmpl-" + uuid.uuid4().hex[:24]


# ── request ──────────────────────────────────────────────────────────────────

class ToolCallFunction(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    arguments: str          # JSON-encoded string, per the OpenAI wire format


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    type: Literal["function"] = "function"
    function: ToolCallFunction


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: str
    content: str | None = None
    name: str | None = None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None

    @field_validator("content", mode="before")
    @classmethod
    def _flatten_content(cls, v):
        """Accept OpenAI's array-of-parts content, not only a bare string.

        The OpenAI wire format allows `content` to be a string OR a list of
        parts (`[{"type": "text", "text": "..."}]`); langchain_openai and
        other clients emit the list form when one message is assembled from
        several blocks (a system prompt plus a memory block, say). A text-only
        server still renders ONE string through the chat template, so the text
        parts are concatenated in order -- exactly the string the bare form
        would have carried. A non-text part (image, audio) is refused with a
        422 that names the part, not silently dropped: this server is text.
        """
        if v is None or isinstance(v, str):
            return v
        if isinstance(v, list):
            parts: list[str] = []
            for part in v:
                if isinstance(part, str):
                    parts.append(part)
                elif (isinstance(part, dict) and part.get("type") == "text"
                      and isinstance(part.get("text"), str)):
                    parts.append(part["text"])
                else:
                    kind = part.get("type") if isinstance(part, dict) else type(part).__name__
                    raise ValueError(
                        "message content parts must be text; this server does "
                        f"not accept a {kind!r} part")
            return "".join(parts)
        return v


class FunctionDef(BaseModel):
    model_config = ConfigDict(extra="ignore")
    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None


class ToolDef(BaseModel):
    model_config = ConfigDict(extra="ignore")
    type: Literal["function"] = "function"
    function: FunctionDef


class StreamOptions(BaseModel):
    model_config = ConfigDict(extra="ignore")
    include_usage: bool = False


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str
    messages: list[ChatMessage] = Field(min_length=1)

    # None means "omitted" -- resolved later against the model's DERIVED context
    # window by stopping.resolve_max_tokens. A numeric default here would be
    # exactly the literal cap this server exists to remove.
    max_tokens: int | None = Field(default=None, gt=0)

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    top_k: int = Field(default=0, ge=0)
    stop: list[str] = Field(default_factory=list)
    n: int = 1
    seed: int | None = None
    # None means "the server decides" (ServerConfig.default_stream). OpenAI's
    # own default is false; this server's is streaming, because a non-streaming
    # request sends nothing until the last token and an uncapped one on a slow
    # checkpoint outlives every client's patience.
    stream: bool | None = None
    stream_options: StreamOptions | None = None

    tools: list[ToolDef] | None = None
    tool_choice: Any = None

    # OpenAI's own end-user tag. Declared, not ignored, because it is the only
    # per-stream id an off-the-shelf client sends -- see `session_key`.
    user: str | None = None

    # ── Vaayu extras. Optional; OpenAI clients never send them. ──
    session_id: str | None = None
    # None means "use the server default" (ServerConfig.enable_thinking).
    enable_thinking: bool | None = None
    kv_cache_mode: str | None = None
    drafter_model_path: str | None = None

    @property
    def session_key(self) -> str | None:
        """The prefix-cache session for this turn, or None to auto-match.

        `session_id` wins: it names one conversation. `user` is OpenAI's stable
        END-USER id, so two concurrent conversations from one user share a pool
        entry and evict each other -- a real cost, but a smaller one than the
        silent drop it replaces, which cost exact matching with no way to tell.
        """
        return self.session_id or self.user or None

    @field_validator("stop", mode="before")
    @classmethod
    def _normalise_stop(cls, v):
        if v is None:
            return []
        if isinstance(v, str):
            return [v]
        return v


def classify_tool_choice(value) -> str:
    """How the server treats a request's `tool_choice`: "accept" (None, "auto":
    what it does anyway), "unenforced" ("none": accepted but not honoured) or
    "refuse" (anything else -- it cannot force or constrain a tool call).
    Exact, case-sensitive match; never inspects a dict's contents, never raises.
    """
    if value is None or (isinstance(value, str) and value == "auto"):
        return "accept"
    if isinstance(value, str) and value == "none":
        return "unenforced"
    return "refuse"


# ── response ─────────────────────────────────────────────────────────────────

class ResponseMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: Literal["assistant"] = "assistant"
    content: str | None = None
    tool_calls: list[ToolCall] | None = None


class Choice(BaseModel):
    model_config = ConfigDict(extra="ignore")
    index: int = 0
    message: ResponseMessage
    finish_reason: str


class PromptTokensDetails(BaseModel):
    model_config = ConfigDict(extra="ignore")
    # Required, not optional: the outer Usage.prompt_tokens_details is the one
    # that is suppressed (set to None and dropped by exclude_none). If this
    # field were optional too, None could serialise as an empty {} -- a shape
    # no client expects.
    cached_tokens: int


class Usage(BaseModel):
    model_config = ConfigDict(extra="ignore")
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    # Optional on purpose (CACHED-TOKENS / D4): the count comes from process-wide
    # prefix-cache counters, so it is attributable to one request only while the
    # server runs one request at a time. A count that cannot be attributed is
    # carried as None, and exclude_none then drops the whole block rather than
    # sending a number that would be wrong.
    prompt_tokens_details: PromptTokensDetails | None = None


class ChatCompletionResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[Choice]
    usage: Usage | None = None
    # Vaayu extra: the session the prefix cache actually keyed on. Echoed so a
    # client can see that the id it meant to pin was the id that was used.
    session_id: str | None = None


class Delta(BaseModel):
    model_config = ConfigDict(extra="ignore")
    role: Literal["assistant"] | None = None
    content: str | None = None
    tool_calls: list[ToolCall] | None = None


class ChunkChoice(BaseModel):
    model_config = ConfigDict(extra="ignore")
    index: int = 0
    delta: Delta
    finish_reason: str | None = None


class ChatCompletionChunk(BaseModel):
    model_config = ConfigDict(extra="ignore")
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChunkChoice]
    usage: Usage | None = None
    # On every chunk, not just the first: a client that reconnects or drops the
    # opening frame can still tell which session it is reading.
    session_id: str | None = None
