# Speculative decoding

Normally each pass through the model yields one token, which is expensive when weights
stream from disk. With speculative decoding a cheap proposer guesses several tokens, the
model checks them in one pass, and the correct prefix is kept. The result is the same as
normal greedy decoding.

## Two proposers

| proposer | setting | cost | best for |
|---|---|---|---|
| small draft model | `DRAFTER_MODEL_PATH` | VRAM | general text and code |
| prompt lookup | `USE_PROMPT_LOOKUP` | none | output that repeats the prompt, such as code edits |

The draft model must have the same vocabulary size as the main model; use one from the same
family. If both are set, the draft model is used.

`DRAFT_TOKENS` (default `5`) is the number of guesses per step.

## Dense and MoE

On dense models prompt lookup is on by default. On MoE models it is off, because each
checked position needs its own experts and it does not always pay. How to try it, and how to
read the result, is in [server reference, turning it on](server.md#turning-it-on).

## When it does not run

- the request uses sampling (`temperature` above 0) or `stop` strings;
- the model has recurrent (linear-attention) layers;
- the draft model's vocabulary differs, or it does not fit beside an MoE model.

The log lines starting `[Vaayu-Spec]` and `GET /v1/models` say what is happening.

Source: `vaayu/speculative/`.
