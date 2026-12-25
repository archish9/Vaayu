# Tuning guide

**The server's defaults are already chosen for speed.** If you only set `MODEL_PATH`, you
are fine. Read on if you run several agent sessions, need a particular context size, or
want more speed from an MoE model.

Settings go in `vaayu/server/config_local.py`; restart after changing them. The full list
is in the [server reference](server.md#3-configuration-reference).

| your situation | do this |
|---|---|
| one agent, defaults | nothing |
| several sessions, warning `prefix pool over capacity` | [`PREFIX_COMPRESS = 9`](#2-prefix_compress) |
| turns should survive a restart | [`ENABLE_KV_PERSIST = True`](#3-enable_kv_persist) |
| MoE model, and output may differ slightly | [`DECODE_TOP_K = "auto"`](#5c-decode_top_k) |

To get recommendations for your model and workload without loading it:

```bash
source venv/bin/activate
MODEL_PATH=/path/to/your-model K_SESSIONS=3 TOKENS_PER_SESSION=8000 python tune_advisor.py
```

For a better estimate, load the model once, copy the figure from the line
`cross-turn prefix cache ENABLED: X.XX GB budget`, and add `POOL_BUDGET_GB=X.XX`.
That line is the budget **at load**, which is a good starting point and not a fixed
property of the server: while it runs, the pool is re-sized against live free memory on
every request, so the amount it actually holds moves up and down around that figure.
Use it to get advice out of `tune_advisor.py`; read `/health` for what the pool is
authorised to hold now.

---

## 1. `ENABLE_PREFIX_CACHE`

**Default `True`. Leave it on.** It reuses the previous turn's work and processes only
what is new. Time to first token in recorded tests fell from 91 s to 9.6 s at 2k-token
sessions that would otherwise have been recomputed; gains for a single session are
smaller. It does nothing for unrelated requests.

## 2. `PREFIX_COMPRESS`

**Default `None`. Set `9` when your sessions no longer fit the cache.**

It packs cached entries to about 0.6× their size, so about 1.6× more sessions fit. It adds
under a second to each turn's time to first token and does not affect decode speed. Packed entries are slightly
lossy.

The cache fails sharply: one session too many and reuse drops to **zero**, not partway.
The log warns `prefix pool over capacity`.

Use `9`; lower values fail the quality check and warn. Some architectures cannot use it
(linear-attention layers, a cache allocated up front, windowed attention); on those it is
ignored and the load log prints `prefix_compress ignored on this model`.

A restore is admitted against VRAM before the packed entry is rebuilt, so a hit that does not fit
falls back to a full prefill without having paid for the rebuild. That ordering only matters
with `PREFIX_COMPRESS` set; unset, nothing is rebuilt. Every install gets the pricing change:
a restore is charged for the prompt's unmatched tail, resuming from the entry's size, instead
of a cold prefill of the whole prompt. Charging the whole prompt is what used to decline hits
that fitted, and what used to evict the expert tier to cover a prefill the hit never runs.
There is no new setting for this.

On a dense model there is no expert cache to evict, so the only thing the check can do is
fall back. It therefore charges just the part the context check did not already cover: how
much more VRAM rebuilding the packed entry takes than the prefill it replaces. Measured on
both dense checkpoints here, that excess was zero in three of four cases and 330 MiB in the
fourth, with room to spare every time — the check only bites when free VRAM is genuinely
short. Charging the whole rebuild instead would have turned a working 8,000-token hit on a
70B model into a full prefill: 80.2 s to first token instead of 3.7 s.

## 3. `ENABLE_KV_PERSIST`

**Default `False`.** Writes the cache to disk (`~/.cache/vaayu/kv`, or `KV_PERSIST_DIR`)
so a session survives a restart; a recorded restore cut time to first token from 27.6 s
to 3.0 s. It can use up to half the free space of that disk. Ignored on the same model
types as above.

## 3b. `prefix_sessions`

`PREFIX_SESSIONS`, **default `3`**, is how many full-length sessions Vaayu reserves RAM
for before giving the rest to the MoE expert cache. It does not limit how many you open.

Set `1` only if you run one session at a time with contexts of a few thousand tokens;
recorded gain about 6 %. With two sessions at 7.4k tokens it was 9 % **slower**.

The longest chain the pool can hold at your setting is advertised live as
`safe_prefix_chain.pooled_concurrency.tokens_per_session` on `/health` and `/v1/models`
— with `chains_at_full_length` beside it, how many full-length chains fit right now.
Both move with free memory; `safe_prefix_chain.tokens` (the servable window) does not.
See [the server reference](server.md#safe_prefix_chain-how-long-a-context-can-be-re-served).

## 3c. `max_seq_len`

`MAX_SEQ_LEN`, **default `None`**: Vaayu picks the largest context that fits.

- A **smaller** value may free memory for caches. On some models and attention types it
  frees nothing.
- A **larger** value takes memory from pinned layers. Too large and the server refuses to
  start, naming the maximum.

On models where the memory reserved for long requests is large, Vaayu lends the unused part
to the expert cache while shorter requests run. This is automatic.

## 3d. `KV_SPILL`

`KV_SPILL`, **default `"auto"`**. It helps a **dense model bigger than VRAM**, one whose layers
stream from disk: the KV cache of the unpinned layers moves to the SSD, so more layers stay in
VRAM, or the context grows. Measured through the server on Llama-3.3-70B EXL3 under a 28 GiB
memory cap, spill on against off on the same build
(`docs/2026-12-23-KV-SPILL-ACCEPTANCE-RESULTS.md`; negative means spill is faster):

| `MAX_SEQ_LEN = 32768` | ~1k tokens | 16k | 32k |
|---|---|---|---|
| decode time per token (two runs) | −29.7 % / −28.9 % | −19.3 % / −18.9 % | +1.9 % / −1.2 % |
| cold time to first token | −12 % | −8 % | ~0 |
| next turn's time to first token, prefix HIT | | −22 to −24 % | −62 to −63 % |

At 32k there is **no decode gain**: a boot's disk read rate settles at one of two levels,
which swings 32k by about 2.5 % either way (both runs pooled: +0.35 % cold, −0.03 % warm).
With `PREFIX_COMPRESS = 9` the 16k prefix-HIT turn is −25.8 %. With `MAX_SEQ_LEN` unset, spill
pins the same 20 layers as `False` at the same speed (~1k decode −0.05 %) and grows the window
from 8,192 to 28,160 tokens: a 27,968-token request was served where spill off refuses anything
over 8,192. Spill writes to the SSD, about 21 GiB per hour at the 32k setting (15.5 GiB per hour
with `PREFIX_COMPRESS = 9`). A test rig that imitated spill measured MoE models losing or
gaining nothing, so spill is **always off for MoE**. `KV_SPILL_DIR` (default
`~/.cache/vaayu/kv-spill`) **must be on an SSD, not tmpfs**. To turn it off, set
`KV_SPILL = False`. It is also forced off when `MAX_BATCH_SIZE > 1`, with a weighted
`DRAFTER_MODEL_PATH`, with `ENABLE_KV_PERSIST`, and with `PREFILL_CHUNK_SIZE = 0`. Every load
logs one `[Vaayu-Spill]` line saying `ON` or `OFF` and why (two with `MAX_BATCH_SIZE > 1`: the
server's, naming the batch width, then the engine's `KV_SPILL is False`), `env.json` records the
same under `kv_spill`, and each `requests.jsonl` row carries the request's spill reads, writes
and waits.

Spill keeps a buffer in RAM for its disk reads and writes (the `host ring` in the `ON`
line). It is locked in RAM only while a request spills. For that time it borrows its size
from the RAM layer cache, which gives up the layers it would use last; at the first request
that does not spill the buffer is released and the cache reads those layers back. A request
that never spills leaves the RAM layer cache whole. `[Vaayu-Spill] host ring held` and
`released` lines in the log mark each change.

## 4. `kv_cache_mode`

`KV_CACHE_MODE`, **default `"auto"`. Leave it.** `"auto"` and `"bf16"` are the same.
`"fp8"` uses about 1.5× *more* VRAM than `bf16`. `"fp16"` turns the prefix cache off.
`"turboquant"` failed its quality check; do not use it.

## 5. Settings to leave alone

- `MAX_PINNED_LAYERS = -1`. Keeps as many layers in VRAM as fit.
- `PREFILL_CHUNK_SIZE = 512`. Smaller values slow the first token.
- `MAX_BATCH_SIZE = 1`. See [server reference](server.md#63-concurrency).
- `ENABLE_EXPERT_USAGE`. Diagnostics only.

For speculative decoding see [making it faster](server.md#speculative-decoding).

## 5b. `keep_awake` and `pin_engine_threads`

`KEEP_AWAKE = "auto"` and `PIN_ENGINE_THREADS = True`. **Leave both on.**

While generating, a low-priority loop on each efficiency core stops the CPU from sleeping
between disk reads. Recorded decode gain: up to 23 % on a streamed MoE, 1–3 % elsewhere. It
costs power, not speed. Turn `KEEP_AWAKE` off only to save power. CPUs without separate
performance and efficiency cores skip it and say so.

## 5c. `decode_top_k`

MoE models only. Using fewer experts per token is faster but **changes the output**.

- `None` (default): exact model behaviour.
- `"auto"`: on first load Vaayu measures how many experts it can drop within
  `DECODE_TOP_K_BUDGET` (default 3.5 % perplexity), and remembers the result.
- A number: not recommended, because the safe value differs by model.

The first `"auto"` load took 6 to 26 minutes in recorded tests, and the server does not
answer during it. Recorded gains were 8–23 %. `/health` shows the choice. To measure again,
delete `decode_top_k_auto.json` in the model's `splitted_model/` directory.

## Things that are automatic

Decode CUDA graphs, where the CPU holds the embedding, and buffered or direct disk reads
are decided at load and have no setting. The log says what was chosen. See
[architecture](architecture.md).
