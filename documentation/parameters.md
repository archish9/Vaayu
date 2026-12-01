# Parameter reference (Python library)

The supported way to use Vaayu is the [server](server.md), configured in
`vaayu/server/config.py`. This page is for calling the engine from Python, and explains
what the main parameters do. For which ones to change, see the [tuning guide](TUNING.md).

```python
from vaayu import AutoModel

model = AutoModel.from_pretrained(
    "/path/to/your-model",
    kv_cache_mode="auto",
    max_pinned_layers=-1,
    prefill_chunk_size=512,
    use_prompt_lookup=True,
    draft_tokens=15,
)

inputs = model.tokenizer("What is the capital of India?", return_tensors="pt", padding=False)
ids = inputs["input_ids"].cuda()

out = model.generate(ids, max_new_tokens=20, use_cache=True)   # a tensor of token ids
print(model.tokenizer.decode(out[0]))

# When a drafter or prompt lookup is active:
# out_ids = model.speculative_generate(ids, max_new_tokens=512)
```

**Library defaults differ from server defaults.** The ones that matter most:

| library argument | library default | server setting | server default |
|---|---|---|---|
| `max_pinned_layers` | `0` | `MAX_PINNED_LAYERS` | `-1` |
| `enable_prefix_cache` | `False` | `ENABLE_PREFIX_CACHE` | `True` |
| `use_prompt_lookup` | `False` | `USE_PROMPT_LOOKUP` | `"auto"` |
| `kv_cache_mode` | `"auto"` | `KV_CACHE_MODE` | `"auto"` |
| `prefill_chunk_size` | `512` | `PREFILL_CHUNK_SIZE` | `512` |
| `draft_tokens` | `5` | `DRAFT_TOKENS` | `5` |

## The cost of a token

```
token_time = (bytes streamed / NVMe bandwidth) + GPU compute time
```

Pinning means fewer layers are streamed, quantization makes each one smaller, and
speculative decoding gets more tokens out of each pass.

## Model path

A local Hugging Face checkpoint directory (or repo id). The architecture comes from
`config.json`, and the weight format (plain safetensors or EXL3) from the safetensors
headers. On first load the checkpoint is split into per-layer files under
`splitted_model/`, once. EXL3 shrinks the bytes read per token several times over; see
[quantization](quantization_and_strategies.md).

## `kv_cache_mode`

Precision of the KV cache, which lives in VRAM and grows with context.

| value | behaviour |
|---|---|
| `"auto"` | resolves to `"bf16"` on every checkpoint. Recommended |
| `"bf16"` | ring buffer holding K/V in the model's own dtype |
| `"fp16"` | transformers' plain `DynamicCache`. The prefix cache is disabled |
| `"fp8"` | still available, but larger than `bf16`: it keeps a dequantized mirror beside the fp8 store |

## `max_pinned_layers`

Layers loaded into VRAM at startup and never re-read from disk.

| value | behaviour |
|---|---|
| `0` | shared layers only (embedding, norm, `lm_head`) |
| `-1` | fill the remaining VRAM budget. Recommended |
| `N` | shared layers plus the first N transformer layers, still capped by the budget |

On MoE models this pins the non-expert part of each layer; experts go to the expert
cache. Startup lines beginning `[Vaayu-Pin]` show what was pinned. See
[architecture, pinning](architecture.md#4-asymmetric-layer-pinning).

## `max_seq_len`

The context to plan VRAM for. Leave it `None` to derive the largest that fits. See
[tuning, `max_seq_len`](TUNING.md#3c-max_seq_len).

## `prefill_chunk_size`

Long prompts are processed in chunks of this many tokens. Smaller chunks use less peak
VRAM but need more passes over the model. `0` disables chunking, which risks running out
of memory on long prompts (and breaks some windowed-attention models). Keep `512` on a
16 GB GPU.

## Generation length and prompt length

- `max_new_tokens` is an argument to `generate()` / `speculative_generate()`. The server
  has no such setting: omit `max_tokens` and it uses the rest of the context window.
- Prompt truncation in library use is done by your tokenizer call (`max_length`).

## Speculative decoding

A cheap proposer guesses several tokens; the model checks them all in one pass and keeps
the longest correct prefix.

| argument | what it does |
|---|---|
| `drafter_model_path` | a small model kept in VRAM that proposes tokens. Its vocabulary must match the target's. Measured 5.57× on a streamed 70B-class dense model |
| `use_prompt_lookup` | proposes by finding the last few tokens earlier in the context. No VRAM. Measured 1.94× on the same model; useful when output repeats the prompt, such as code edits |
| `draft_tokens` | proposals per round. Roughly 5–8 with a drafter, 10–15 with prompt lookup on dense models |

The speculative path is greedy: the server sends a request that asks for sampling or stop
strings down the ordinary path.

On **MoE** models, a drafter whose verify pass does not fit the expert cache is refused at
load. Prompt lookup is off by default and, if enabled, a runtime gate decides whether it
pays. Read [turning it on](server.md#turning-it-on) first.

## Other arguments

`enable_prefix_cache`, `prefix_compress`, `enable_kv_persist` and `prefix_sessions` are
covered in the [tuning guide](TUNING.md). The remaining server settings are in the
[server reference](server.md#3-configuration-reference).
