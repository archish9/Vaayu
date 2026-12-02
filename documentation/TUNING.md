# Vaayu Tuning Guide — what to set, and when

Every knob below is off or conservative by default. This page says which ones to
turn on for which workload, and — just as important — which ones do nothing today
so you don't waste time on them.

**Don't want to read this?** Run the advisor. It derives everything from your
model's config and your machine, and prints the settings to copy:

```bash
source venv/bin/activate
K_SESSIONS=3 TOKENS_PER_SESSION=8000 python tune_advisor.py
```

Load the model once first and read the real pool budget off the startup line
`[Vaayu] cross-turn prefix cache ENABLED: X.XX GB budget`, then pass it as
`POOL_BUDGET_GB=X.XX`. Without it the advisor guesses from free RAM before load,
which overstates the budget several-fold and under-recommends compression.

---


> **Running the server?** These knobs are all set in `vaayu/server/config.py` — the server
> takes no CLI flags. See [**server.md §3**](server.md#3-configuration-reference) and
> [**vaayu/server/README.md**](../vaayu/server/README.md).
> The server's defaults differ from the library's on purpose: `max_pinned_layers` is `-1`
> (not `0`) and `enable_prefix_cache` is on (not off), because a server holds one model for
> its whole life and should fill the box. Getting the first one wrong costs **13x** on
> A small dense model, **2.0x** on a streamed MoE and **1.27x** on a large (70B) dense model, measured — the gain
> scales with how much of the model fits in the pinning budget.
>
> The dense **RAM** layer cache is likewise derived from TOTAL RAM rather than momentary
> free RAM, so a server's throughput is reproducible: the old form swung a large (70B) dense model
> between 0.167 and 0.232 tok/s (**38 %**) purely on what else was running at boot.
> Override with `RAM_CACHE_BUDGET_GB`. MoE is unaffected — its experts live in the
> **pinned** expert RAM cache, a different and scarcer resource.

## The 30-second version

```python
model = AutoModel.from_pretrained(
    MODEL_PATH,
    enable_prefix_cache=True,     # yes, almost always
    enable_kv_persist=True,       # yes, if turns should survive a restart
    prefix_compress=None,         # 9 only when the pool is over budget — see below
    kv_cache_mode="auto",         # leave alone
    max_pinned_layers=10,         # leave alone
    prefill_chunk_size=512,       # leave alone
)
```

The only decision that usually matters is `prefix_compress`.

---

## 1. `enable_prefix_cache` — turn it on

**Default:** `False`. **Set it to `True`** if consecutive requests share a prefix
(same system prompt, mostly-unchanged files) — i.e. any agent loop.

This is the single largest lever in the engine. It reuses the previous turn's KV
and prefills only the diverged tail. Measured **TTFT 91 s → 9.6 s** at 2k-token
sessions, and **332 s → 9.8 s** at 8k.

Those two figures are the *over-budget* case — sessions that would otherwise be
recomputed from scratch. An ordinary single-session second turn on a **streamed**
MoE gains less, because the reused prefill still routes ~every expert per layer:
measured on a second streamed MoE, a full hit is worth **−6.6 % of TTFT at 2.7k tokens** and
**−53 % at 7.4k**. The benefit grows with context; it is never negative. Keep it on.

It does nothing if your requests are unrelated to each other; the cache cannot hit
what it has never seen.

## 2. `prefix_compress` — the one real decision

**Default:** `None` (off). **Set it to `9`** when your concurrent sessions no
longer fit the RAM pool.

Pooled KV is TurboQuant-packed on the way into the pool and rebuilt on the way
out — once per turn, never per decoded token. Decode throughput is unaffected
(measured the second streamed MoE 0.86 → 0.86, a streamed MoE 1.53 → 1.56 tok/s).

**When it pays.** Only when **≥2 sessions** together exceed the pool budget:

| situation | setting | why |
|---|---|---|
| 1 session, any length | `None` | the pool always keeps one entry regardless of budget — already cached |
| sessions fit uncompressed | `None` | pure cost (~0.45 s/turn at 2k), no benefit |
| **sessions don't fit, but fit at 9 bits** | **`9`** | **the case it exists for — measured 34× TTFT** |
| don't fit even compressed | `9`, plus reduce load | compression widens the range ~1.65×, it does not remove the wall |

**The failure mode is a cliff, not a slope.** A pool one session short of what you
need evicts each session before its revisit, so reuse collapses to **zero**, not to
a fraction. Measured: bf16 scored 0/4 and 0/3 hits in the two over-budget tests,
never a partial score. This is why the crossover matters more than it looks.

**Use 9, not 8.** At 8 bits both models fail the quality bar against real decode queries
(the second streamed MoE 0.0934, a streamed MoE 0.0546, against 0.05). Anything below 9 prints a warning. 9 is also
the highest the quantizer goes — `bits_total=10` does not exist — so there is no setting
above this one.

**How 9 bits is made to hold up.** The original gate (2026-08-02) could not use real
queries: the persisted KV format stores keys and values but not queries, so the bar was
scored with a K-row query *proxy*. A 2026-09-06 re-run with **real** post-RoPE decode
queries at a ~4.16k-token context found that proxy is 2.5–13.7× optimistic on
A second streamed MoE, where uniform 9-bit packing **failed**. It is not a long-context effect: it
failed at every context length from 256 to 4096.

The engine therefore does not pack uniformly. It keeps each layer's **8 highest-variance
channels** in the cache's own dtype and packs only the remaining 120 — a mixed-precision
outlier split, on by default whenever `prefix_compress` is set:

| model | forward | uniform 9-bit | **what ships: 9 bits + 8 exact channels** |
|---|---|---|---|
| a second streamed MoE | fused EXL3 | 0.0683 — **over the 0.05 bar** | **0.0281 — under it** |
| a streamed MoE | module-list | 0.0428 — under | **0.0263 — under** |
| bytes/element | | 1.156 (0.578×) | **1.211 (0.605×)** |

That costs about 11 % of the saving and is what makes `prefix_compress=9` usable on a
fused-EXL3 model at all. There is no knob for it: the channel count is a swept parameter
whose sweep is non-monotonic, and at head_dim 128 the neighbouring values cost *more than
bf16* because a 124-wide residual cannot be bit-packed.

One thing this still does not say: **nobody has shown that failing this bar degrades
generated text.** The bar is a deliberately strict proxy for quality, and a 256-token
coherence check passed even at the far worse 4-bit setting.

**What it does not do:** shrink VRAM for the *in-flight* session. The live cache is
always bf16. If a single session's KV won't fit in VRAM, this cannot help — that
needs attention over compressed keys, which is not built.

Full measurements are summarised above; the raw arms live in this repo's working notes
(local working notes, not tracked in the repo).

## 3. `enable_kv_persist` — on, unless disk is precious

**Default:** `False`. Writes the KV to `~/.cache/vaayu/kv` so a session survives a
process restart. Measured **TTFT 27.6 s → 3.0 s** on a restored session. Costs disk
(~130 MB per 700-token the second streamed MoE session) and a little CPU. `kv_persist_sync=False`
(the default) is the faster, production-shaped choice.

Not compatible with `kv_cache_mode="turboquant"` — the writer refuses that layout
and says so. It works fine with `prefix_compress`.

## 3b. `prefix_sessions` — leave it at 3 unless you run ONE agent at short context

(The longest chain the pool can hold at your setting is advertised live as `safe_prefix_chain.tokens` on `/health` and `/v1/models`; see `documentation/server.md`.)

**Default:** `3`. It is not a limit on how many sessions you may open — it is how many
full-length sessions the engine reserves RAM for **before** the MoE expert cache claims
what is left:

    expert cache ceiling = available RAM − 3.5 GiB − (prefix_sessions × max_seq_len × KV bytes/token)

(On a hybrid model, `resident_bytes()` also charges the ~40 MB/session recurrent state that
travels with a pooled entry since 42-B; the formula above omits that term. Immaterial today —
at 8k tokens it is ~0.24 GB against the 1.61 GB/session the KV term alone reserves — but the
two no longer agree exactly.)

So lowering it hands RAM to the expert cache, which is the decode bottleneck on a streamed
MoE. On a second streamed MoE the default reservation is **4.74 GB** of a ~20.7 GB budget; at
`prefix_sessions=1` that falls to 1.58 GB and the expert cache grows 12.26 → 15.42 GB.

**It reserves nothing on a model whose prefix cache cannot run.** A model loaded with
`kv_cache_mode="fp16"` prints `cross-turn prefix cache DISABLED` at load. The expert cache
then gets that RAM, and `prefix_sessions` has no effect.

**A hybrid model pays the reservation again since 42-B.** Until then a hybrid with recurrent
(linear-attention) layers, such as a hybrid (linear-attention) MoE, was refused at load and reserved nothing: on
that model 4.83 GB of expert cache had been held for a pool that could not exist, and
returning it measured **+17.2 % decode tok/s** (2026-09-19). 42-B made cross-turn reuse work
on hybrids, so the reservation is live on them once more, at that same 4.83 GB — budget for
it on a hybrid exactly as you would on any other model.

**Measured on a second streamed MoE, through the server, prefix cache on** (`prefix_sessions=1` vs the
default 3):

| workload | effect of `prefix_sessions=1` |
|---|---|
| one session, 2.7k-token context, two turns | **+5.7 %** wall (decode +6.1 %, TTFT −9.2 %) |
| four sessions, 2.7k-token context | +1.9 % |
| two sessions, **7.4k-token context** | **−8.9 %** |

The last row is the one to take seriously, and it is why the default stays at 3. Cross-turn
reuse does **not** degrade gracefully: one session past the pool's capacity it goes to
**zero**, because each recomputed session's re-store cascade-evicts the ones before it. At
7.4k tokens the second turn's prefix match fell from **7422 of 7517 tokens to 44**, and TTFT
went from 25.0 s back to 51.3 s — which costs far more than the extra expert cache pays.

**Set `prefix_sessions=1` only if all of these hold:** one agent session at a time, contexts
of a few thousand tokens, and no need for a second session's turn-2 to be fast. Then it is
worth about +6 %.

**How to tell you got it wrong** — the engine says so itself, at load and at run time:

    [Vaayu] cross-turn prefix cache ENABLED: 2.03 GB budget (free RAM 5.79 GB - 3.76 GB reserve)
    [Vaayu] WARNING: prefix pool over capacity — evicting under budget pressure. Budget 2.04 GB holds 3 sessions

If that WARNING appears, your reuse is gone, not reduced. **Do not trust `prefix_hit` in
`requests.jsonl` for this** — it is `True` even for a 1-token match, so it reads as a HIT in
exactly the runs where reuse has collapsed. Read the `[Vaayu-Prefix] HIT … match_len=X/Y`
line instead: what matters is X, not that it says HIT. `prefix_match_tokens`, beside
`prompt_tokens` in `requests.jsonl`, shows the same X.

**Hybrid-attention models (e.g. a hybrid (linear-attention) MoE).** Since 42-B these reuse prefixes
too, with one restriction that follows from how they work: their
linear-attention layers keep a fixed-size summary of everything they have seen
rather than a per-token history, so an entry can only be resumed at exactly the
point it was stored. A turn that resends the whole previous turn and appends to
it (the agent loop's shape) is served; a turn that diverges in the middle of the
stored context takes a full prefill, as it did before. The engine counts those
as `recurrent_partial` in the prefix stats line. A different session CAN check
out such an entry when it consumes the whole thing — `borrowed` only latches
when part of it is left behind, which cannot happen on a recurrent entry — but
there is no partial-prefix *copy*, since the recurrent state has no "first N
tokens" to lend. On a hybrid, the original owner does not get the entry back
after that hand-off, so under parallel fan-out this behaves as entry hand-off
between sessions rather than sharing. Both `enable_kv_persist` and
`prefix_compress` are ignored on it, with a warning at load.

## 3c. `max_seq_len` — what lowering it buys

**Default:** `None` (derive). Whether a shorter context returns VRAM depends on what sets the
reserve. The reserve is `max(predicted peak, reserve floor)`, and the floor depends on the
attention implementation:

- **Flash loads (flash_attention_2):** the floor is the 3.5 GiB base floor, and on the
  on-device MoE models the reserve already sits **on it** at the derived context. Requesting
  4096 returns **zero** VRAM and does not lift the `Restricting VRAM cache to the first
  65/94 MoE layers` warning (row 31, 2026-09-12; that was measured on flash loads).
- **Score-materializing loads (sdpa, and eager: the windowed-attention MoE and a fixed-cache streamed MoE on the server
  default; dense included):** the floor is the reserve that gives flash-parity context. A
  requested `max_seq_len` below flash parity caps that parity, so the floor falls and the
  difference goes back to pinning and the expert cache (since S15 L-b, 2026-10-01). Above
  flash parity the floor does not move; a longer request (up to `S_max`) is still planned
  and its larger reserve comes out of pinning and the expert cache. The floor is also never
  allowed to take the pin budget an MoE load's non-expert weights need (`protected pin demand`
  in the load log).
  The windowed-attention MoE is the eager example. Through 2026-10-10 its floor was priced at the full-length KV
  cost of its cache, which held `None` at 33,213 tokens with a large static expert VRAM tier
  (184 experts, 8k decode 60.1 ms/token). **Since S50 (2026-10-13) an elastic the windowed-attention MoE load
  derives context instead of protecting that static tier:** the full-length-parity pricing is
  dropped, so `None` derives **~39,420 tokens** (+19 %) with a small static base (~27 experts)
  and the elastic tier lends the rest up for shorter requests — 8k decode **~45 ms/token**,
  logits bit-identical to stock (64/64). The derived context is backed off from the raw
  planner maximum (~40,956) by a 0.30 GiB admission margin so the full window stays serviceable
  (without it the advertised context was refused at its own full window: predicted peak 11.09
  GiB vs 11.05 GiB free with the tier emptied, plus a permanent foreign-GPU-process tax). A
  longer `MAX_SEQ_LEN` (up to `S_max`) is still allowed and costs the static base further. A
  MoE load whose
  floor is already held at the 3.50 GiB base by that protection gets **nothing** back from
  a shorter context: a fixed-cache streamed MoE today (its 8.24 GiB protected demand exceeds the 7.82 GiB
  above the base floor; requests of None / 32,768 / 16,384 / 4,096 all plan floor 3.50,
  reserve 3.50, pin 7.80 GiB).

**The expert VRAM tier follows the running request (since 2026-10-10).** On a load whose VRAM
reserve is larger than the 3.5 GiB base floor — A windowed-attention MoE today, because eager attention needs
a large prefill buffer at the full window — that reserve is sized for a request at `max_seq_len`,
and a shorter request cannot use most of it. The engine lends the unused part to the expert VRAM
tier while that request runs, and takes it back before a longer one can need it. Measured on
A windowed-attention MoE (decode, median ms/token, static tier → sized to the request, `max_tokens` omitted on
both): **56.7 → 39.6 at 2k, 58.2 → 44.4 at 8k, 71.0 → 55.0 at 16k** (with `max_tokens=64` on both:
56.0 → 39.4, 56.9 → 43.9, 70.3 → 54.2). At 30.7k there is nothing left to lend when `max_tokens` is
omitted, and the request gets what the static tier gives it (86.8 against 86.5); with
`max_tokens=64` it is lent a little (84.8 → 81.0). A growing session — 8 turns appending
from 7,000 to 11,550 tokens, 150 new tokens each, served by the prefix cache — spent **71.6 s → 54.4 s**
to first token and in decode over its turns 2–8 (−24 %; wall time 72.4 → 55.2 s). Token ids are
identical to the static tier's in every one of those runs, and logits stay bit-identical to stock
transformers.

It also changes what a longer `MAX_SEQ_LEN` costs. With `MAX_SEQ_LEN=40442` the static tier is a
handful of experts (18 on the run below), and every request paid for that; with the tier sized to
the request, only a request near the full window does: decode 40.2 / 45.0 / 56.2 / 86.5 ms/token
at 2k / 8k / 16k / 30.7k against 77.9 / 84.0 / 93.6 / 109.8 with the static tier, and two requests
at 40,374 + 68 tokens decoded at 120 ms/token on both, with 30–70 MB of the card left (that thin
margin is the 40,442-token plan's own, with or without this).

There is no setting for it. It works with `max_tokens` set or omitted: with it omitted, the
request is granted context in steps of four prefill chunks (2,048 tokens on the default chunk)
and the grant is extended before the forward that would pass it. `MAX_SEQ_LEN` caps the context
exactly as before. A load whose reserve already sits on the base floor has nothing to lend and
nothing changes for it — on this box that is a hybrid (linear-attention) MoE, a streamed MoE and a fixed-cache streamed MoE at their
derived context (their load logs show `reserve=3.50 GiB`), and the dense models, which have no
expert tier. Raising `MAX_SEQ_LEN` on those three does not turn it on either. The tier stays static on
a load with decode graphs (a streamed MoE and a fixed-cache streamed MoE run with them), with speculative decoding (a
drafter or prompt lookup), or with a KV cache allocated for `max_seq_len` up front (a fixed-cache streamed MoE's), and
the load log then says `elastic expert tier OFF:` and why; a load whose reserve sits only a little
above the floor (a hybrid (linear-attention) MoE at `MAX_SEQ_LEN=131072`: 0.37 GiB) has too little to lend and prints
nothing.

What it costs: a partly evicted tier does not hand its VRAM back to the driver (PyTorch returns
memory in whole 20 MiB units that are entirely free), so when a request needs more of the reserve
than the tier leaves, the tier is **emptied** before that request's prefill and refills as it
decodes. That one request's time to first token is higher. At 16k, the first request after an 8k
one took 30.05 s to its first token and the second 23.71 s, against 27.2 s with the static tier.
At 8k with `max_tokens` omitted a cold request took 12.89 s against 11.31 s static — and 8.57 s
when the same request set `max_tokens=64`, because its smaller grant needed no flush. A request
whose grant reaches about 32,250 tokens — every prompt of 30,720 tokens or more when `max_tokens`
is omitted — is lent nothing and runs the static plan: at most the static tier, the static plan's
admission check (tolerating what a filled tier occupies beyond its bytes, up to 6 % of it), and the
same prefill eviction as without this feature. And the card runs fuller: the tier holds what the
running request does not need. During a 16k request driver-free VRAM went as low as 0.49 GiB (about
4 GiB with the static tier); two 30.7k requests with `max_tokens=64` in a row — the second one lent
to, with the tier already full — went down to 0.11 GiB (0.62 GiB static), at the same peak of
allocated memory as a full-window request under `MAX_SEQ_LEN=40442` with the static tier. No run ran
out of memory, but something else that starts on the GPU in the middle of a request has that much
less room.

In the log: `[Vaayu-VRAM] elastic expert tier ON: up to 5.27 GiB of the 8.77 GiB reserve ... is
lent to the expert VRAM tier` at load, and `[Vaayu-VRAM] elastic tier: granted N of M tokens; tier
budget a -> b GB (~n experts)` whenever the budget moves by an expert or more — followed by
`; flushed x GB` when the tier was emptied, and by `(the static plan)` when nothing was lent.

What a shorter context *does* do is shrink the same RAM reservation `prefix_sessions` scales —
and only as the product. `prefix_sessions=1 × 8192` and `prefix_sessions=2 × 4096` are
**literally the same configuration**. So if you want more expert cache, use §3b's table and
decide how many sessions you are giving up; halving the context is just another way of paying
the same price, and it also refuses prompts you may actually want to send.

## 4. `kv_cache_mode` — leave on `"auto"`

`auto` selects bf16 (2.000 bytes/element, lossless) for EXL3 models. The
alternatives:

| value | verdict |
|---|---|
| `"auto"` | **use this** |
| `"bf16"` | same thing, explicitly |
| `"fp8"` | **worse than bf16** — stores an fp8 copy *and* a full-size dequantized mirror, 3.016 B/elem, i.e. ~1.5× more VRAM than no quantization at all |
| `"turboquant"` | **do not use.** Failed its quality gate by 2–7× at the 4-bit default, and reconstructs the whole prefix every decode step: +0.28 s/token at 8k, **+1.49 s/token at 32k**. Kept only as the substrate for `prefix_compress`. |

## 5. Knobs that currently do nothing

Recorded so nobody spends an afternoon on them:

- **`VAAYU_CACHE_BIAS`** — proven inert. `cache_aware_topk` lives in a router
  branch no model reaches under transformers 5.5.4; a call-count probe measured
  **0 calls on both on-device models**. The engine warns when you set it.
- **Batched decode** — `plan_batch` collapses to N=1 on a 16 GB card. Built,
  correct, never batches.
- **Expert pinning** — never built. Measurement refuted it: eviction share is
  linear in N and always 2–4× below the pin's cost, on both models.
- **`use_torch_compile`** — refused at load with a warning, on every device. On
  CUDA its `reduce-overhead` cudagraphs crashed the first generation ("accessing
  tensor output of CUDAGraphs that has been overwritten by a subsequent run") on
  a hybrid (linear-attention) MoE and on a small dense model: the engine replays one compiled callable per
  layer with no step boundary. Without cudagraphs it ran, but 24–35 % slower on
  a hybrid (linear-attention) MoE.
- **`VAAYU_LOOKAHEAD`** — deliberately disabled; raises on use.

## 5b. `keep_awake` / `pin_engine_threads` — leave both on

Streamed decode sleeps on disk reads — roughly 800 read completions per token on
A second streamed MoE — and every one of them wakes a CPU out of a deep idle state. On this
box that state is `C2_ACPI`, whose declared exit latency is **127 µs**, and decode
leaves the CPU only ~7.5 % busy, so the package keeps falling back into it.

Vaayu holds the package shallow for the duration of a generation: a `SCHED_IDLE`
busy loop on each detected E-core (`keep_awake`), plus P-core placement for the
engine's own threads (`pin_engine_threads`). `SCHED_IDLE` runs only when a CPU
would otherwise be idle, so the loop never takes time from the engine — it costs
power, not throughput.

Measured through the server at its default configuration, one request at a time,
greedy, identical outputs in every arm:

| model | off | on | decode |
|---|---|---|---|
| a second streamed MoE (fused-EXL3 MoE) | 0.9229 tok/s | **1.1363** | **+23.1 %** |
| a streamed MoE (module-list MoE) | 1.7405 | 1.7625 | +1.3 % |
| a large (70B) dense model (streamed dense) | 0.2745 | 0.2824 | +2.9 % |
| a small dense model (fully VRAM-pinned) | 111.7 | 111.2 | none — it reads no disk |

Directly visible in the kernel's own counters over one the second streamed MoE request: C2 residency
1.142 s → 0.492 s, wakes 1.74 M → 1.22 M.

**Turn `keep_awake` off only to save power**, and expect to pay up to ~23 % of
decode for it on a heavily streamed MoE. Set it to an integer to run fewer
spinners: one E-core buys +3.6 % where all eight buy +12.4 % (prefix cache off),
so the win is the package leaving deep idle, not the individual core.

**On a CPU with no P/E split Vaayu declines and prints a warning** rather than
guessing: every core a spinner could take there is an SMT sibling of one the
engine wants, and that arrangement measured **27 % slower** on a streamed MoE.

### Root-only alternatives (they cover the whole machine, not just Vaayu)

Neither is needed when `keep_awake` is on, and both require privileges Vaayu does
not have or want:

- **PM QoS** — `sudo sh -c 'exec 3<>/dev/cpu_dma_latency; echo -n -e "\x00\x00\x00\x00" >&3'`
  holds the whole system at a 0 µs wake-latency target for as long as that file
  descriptor stays open. `/dev/cpu_dma_latency` is mode 0600 on this box.
- **Disable the deep state** — `sudo cpupower idle-set -d 2` disables `C2_ACPI`
  (check the numbering with `cpupower idle-info` first). Persists until re-enabled.

Both raise idle power across the machine. The spinner is the scoped version of the
same idea: it is active only while a generation is running.

## 5c. `decode_top_k` — set `"auto"` on an MoE model, unless output must be exact

MoE models route each token to several experts. Routing to fewer of them at decode is a large speed
lever — and the only **lossy** knob Vaayu has: output changes, greedy ids diverge. How much quality it
costs is a property of the model, and it is **not predictable** from expert count or top-k (a 10 % cut
cost a hybrid (linear-attention) MoE 1.47 % perplexity; a 12.5 % cut cost a streamed MoE 6.34 %). So do not guess a number.

**Set `DECODE_TOP_K = "auto"`.** On the first load of a checkpoint Vaayu measures it on a built-in code text and a prose passage: it tries fewer experts one step at a time and keeps the fastest setting whose perplexity cost stays within `DECODE_TOP_K_BUDGET` (default `0.035` = 3.5 %) on **both** texts. If no fixed expert count fits, it tries a per-token cutoff instead, which drops an expert only on tokens where it carries little weight. The result is cached next to the checkpoint's split files, so every later load applies it instantly.

| model | pick at 3.5 % | decode tok/s | perplexity cost (worse of code and prose) | one-time first load |
|---|---|---|---|---|
| a hybrid (linear-attention) MoE | fixed k = 8 of 10 | **+23.1 %** | +3.43 % | ≈ 6.5 min |
| a streamed MoE | cutoff p = 0.90 | **+8.4 %** | +2.25 % | ≈ 26 min |
| a second streamed MoE | fixed k = 7 of 8 | **+11.2 %** (one sample) | +3.40 % | ≈ 21 min |

These picks were measured by `"auto"` itself on 2026-09-14; your checkpoint's pick is the one its load log prints. **While the first load measures, the server is not reachable** — like a long load.
Watch `server.log` for one `DECODE_TOP_K=auto:` line per trial and a final WARNING naming the pick and its
cost (or a line saying no setting fits the budget, when none does); afterwards `/health` → `decode_top_k` reports it.

- **Tighter quality needs:** lower `DECODE_TOP_K_BUDGET` (at 0.02 a hybrid (linear-attention) MoE picks k = 9, +17.0 % for
  +1.47 %). A changed budget re-measures on the next load.
- **Output must match the model exactly** (evaluation, reproducibility): leave `DECODE_TOP_K = None`.
- **The budget is a perplexity budget.** Perplexity moves long before text visibly degrades; a short
  read of one generation is not a quality check.
- **To force a re-measure:** delete `decode_top_k_auto.json` from the checkpoint's `splitted_model/` directory.
- Dense models ignore the setting (with a note in the log).

## 6. Knobs to leave alone unless you have a reason

- **`max_pinned_layers=10`** — how many transformer layers stay resident in VRAM.
  Raising it competes with the expert cache and the KV cache for the same 16 GB.
- **`prefill_chunk_size=512`** — chunked prefill granularity. Measured TTFT
  differences between 128 and 512 were within noise at ~440-token prompts.
- **Speculative decoding** (`drafter_model_path`, `use_prompt_lookup`) — prompt
  lookup only helps when output copies the prompt. For novel code generation the
  n-gram hit rate is ~0, so it is off in the benchmarks.
- **`enable_expert_usage`** — diagnostics only, for expert-routing investigations.

## 7. Working out your own numbers

The advisor does this for you, but the arithmetic is simple enough to check:

```
KV bytes per token = layers × 2 × kv_heads × head_dim × bytes_per_element
    bf16                = 2.000 B/elem
    prefix_compress=9   = (head_dim-8)×9/8/head_dim + (4 + 2×8)/head_dim
                        ≈ 1.211 B/elem  (0.605×)   [8 channels kept exact]

sessions that fit = pool_budget / (tokens_per_session × bytes_per_token)
```

Worked example, a streamed MoE (62 layers, 8 KV heads, head_dim 128) with a 4.2 GB pool:

| | bf16 | 9-bit |
|---|---|---|
| per 8k-token session | 1,937 MiB | 1,173 MiB |
| sessions that fit | **2** | **3** |
| total token ceiling | 17.8k | 29.4k |

So three 8k sessions need compression; two do not.

**The pool budget is not free RAM.** It is computed at model-load time *after* the
expert RAM cache has taken its share. On the development box, 23 GB free before
load became **3.5–5.4 GB** of actual pool across six runs. Always read the real
figure from the startup line rather than estimating.

## 8. Harnesses

- **`tune_advisor.py`** — what to set, for your model and workload. No weights, no
  GPU, runs in seconds.
- **`test_generate.py`** — single-turn code-generation benchmark. Reports TTFT and
  decode throughput. Deliberately does **not** set `prefix_compress`: one session,
  one turn, nothing to reuse.
- **`test_multiturn.py`** — K interleaved sessions × 2 rounds, and the harness that
  proves prefix caching works. It **asserts** the final-round hit count and exits
  non-zero if the budget failed to keep sessions resident, so it doubles as a gate.
  Raise `K_SESSIONS`, or the system-prompt size, to push the pool over budget and
  watch the cliff.

## Decode CUDA graphs (no knob)

Decode graphs are always on where they apply (see `architecture.md` §7) and have no
setting: they change no output bit and refuse themselves, with a WARNING, wherever they
cannot be trusted. Two log lines can appear once decode starts (not at load): `decode
graphs: pool … charged to the expert VRAM tier (a -> b GB)`, printed at the first forward
after the first captures on a model with an expert VRAM tier (engaged; the tier is that
much smaller), or its no-tier variant `decode graphs: pool … GB, within the free VRAM
above the load-time reserve` on a dense or otherwise tier-less model; and `WARNING: decode
graphs refused for …` / `… DISABLED …` (some or all layers decode eagerly, with the
reason). Two more WARNINGs are printed at load, not once decode starts: `decode graphs not
installed: model device … is not the current CUDA device …` (a device mismatch) and,
since the M4 fix, `decode graphs not installed: <ExcType>: <message>; decode runs
eagerly` (the runner's own construction — e.g. capturing its anchor graph — raised; the
model load still succeeds). **No line at all is a third, silent outcome, not a bug**: a
model whose KV cache is not one of Vaayu's own seamed cache classes — A fixed-cache streamed MoE's
`DeepseekV4Cache` today — is never eligible for decode graphs in the first place, and
nothing is logged either way. The same is true with the prefix cache OFF
(`enable_prefix_cache=False`, the library default): `generate()` falls through to
transformers' own generation and its plain `DynamicCache`, never a seamed Vaayu one, so
decode graphs are never eligible there either. See `architecture.md` §7 for the
eligibility conditions.

## Embedding and non-expert residency (no knob)

Nothing to set. On a CUDA load the embedding table moves to host RAM only when the VRAM
pinning budget cannot hold it, and then only the rows a forward needs are uploaded; on a MoE
model, non-expert weights the VRAM budget cannot hold are kept in pinned host RAM that the
expert arena cannot use. That RAM also bounds the cross-turn prefix-cache pool, but only
while non-expert weights still stream (any load whose VRAM budget cannot hold them; a windowed-attention MoE
before S14 3c: pool 8.06 GB). Since 3c the windowed-attention MoE streams nothing, keeps the full pool
(12.81 GB measured vs 8.06 GB before). Both are bit-identical to the old path.

What the load log tells you:

- `[Vaayu-VRAM] attention cost: X B/score-element + Y KiB/key (source; kernel table Z)` --
  what the VRAM plan charges one attention forward. flash/sdpa: `kernel table`. Eager:
  `measured on <AttentionClass>`, the load's own attention code measured at load. If it
  says `kernel table: measurement failed (...)`, the plan fell back to the conservative
  table value, and that load's context and pinning are what they were before the
  measurement existed; the reason is on the line. A model may charge its own derived cost
  instead (a fixed-cache streamed MoE: `1.00 B/score-element + 0.0 KiB/key (DSA indexer)`, from its config).
- `[Vaayu-VRAM] KV cost: X KiB/token (bucketed|exact; source)` -- what the plan charges one
  token of KV. The config figure, or a model's own measurement of its cache (a fixed-cache streamed MoE:
  6.7 KiB/token, exact, measured on the meta device).
- `[Vaayu-VRAM] protected pin demand: X GiB (...)` -- the MoE non-expert weights the reserve
  floor may not take. It prints on flash MoE loads too, where the floor is the base floor
  and the line changes nothing.
- `[Vaayu-Pin] embedding CPU-resident: X GB host RAM, 0 VRAM (the pinning budget cannot
  hold it)` — the embedding did not fit the VRAM pinning budget (e.g. when another
  process holds VRAM) and is held in host RAM instead of streaming — normal. `embedding
  not CPU-resident (...)` names why an unusual embedding keeps streaming.
- `[Vaayu-Cache] Non-expert RAM tier: K of N entries ...` — K entries no longer stream.
- `[Vaayu-Cache] WARNING: ... GB/token of non-expert weights still stream` — some non-expert
  weights still stream every token. Causes: the VRAM pinning budget or `max_pinned_layers`
  leaves layers unpinned, and the tier only holds what fits in RAM the expert arena cannot
  use (an arena that takes all the RAM, typical for very large MoE checkpoints, leaves it
  empty). Those weights are read from disk every token.

## Buffered or direct disk reads (no knob)

Nothing to set. At load the engine chooses between reading the checkpoint through the
kernel's page cache (buffered) and bypassing it (O_DIRECT), and prints which:

- `[Vaayu] Limited RAM (X GB free). Using O_DIRECT to avoid wasteful page cache copies.`
- `[Vaayu] Sufficient RAM detected (X GB free). Disabling O_DIRECT to leverage page cache for N% of model.`

Buffered is chosen only when the page cache could hold 40 % of the checkpoint in the RAM
that is really left for it: the free RAM, minus 8 GiB for the OS and the engine's own
buffers, minus what the engine's own RAM cache will take — on a MoE checkpoint the expert
RAM cache (every expert on disk, or all the remaining RAM if they do not fit), on a dense
checkpoint the RAM layer cache (`RAM_CACHE_BUDGET_GB`; by default total RAM minus 16 GiB).
`env.json` records the result as `storage.o_direct`.

Why it matters: before 2026-10-04 the expert cache was not subtracted, so a MoE checkpoint a
little over twice the free RAM was read buffered although the expert cache then left the
page cache almost nothing. Measured on a hybrid (linear-attention) MoE (48 GB checkpoint, 27 GiB free, 16 GB
VRAM): the page cache served 1-3 % of the bytes read, and a prefix-HIT agent turn took
22.4 s against 17.9 s with O_DIRECT (-20 %; -17 % with the RAM budget held equal), same
output tokens. The dense layer cache was not subtracted either until 2026-10-07: on
A large (70B) dense model (41 GB checkpoint, 27 GiB free) the rule said "50 % cacheable" and went
buffered, but the layer cache then took 16 GB and ~17 GB of layers streamed per token through
what was left; the page cache served at most 0.6 % of the bytes read, and decode took 2.48
s/token against 1.96 with O_DIRECT (-21 %, TTFT -21 %), same output tokens. If a load of a
large model prints the `Sufficient RAM` line and decode feels slow, check the free RAM at
load: the choice is made once, from that number.
