# MoE expert-aware streaming

A Mixture-of-Experts layer has many experts, but each token uses only a few. Reading the
whole layer would waste most of the disk bandwidth, so Vaayu reads only what is used.

## How a layer runs

1. The router, kept in VRAM, picks the experts for the current tokens.
2. Experts already cached (in VRAM or RAM) are used directly.
3. Missing ones are read from their exact byte ranges on disk.
4. The experts run, and their results are combined.
5. Experts for the next layer may be fetched in the background.

While a prompt is being read, experts loaded from disk are kept in the RAM cache only
if it has free room, and nothing is evicted to make room; a cache that is already full
is left as it was.

An index of where each expert lives is built from the file headers on first load.

## Supported layouts

The layout is detected from the model's structure and files, not from its name:

- one tensor per expert (EXL3 or not);
- experts exposed as a list of separate modules;
- one tensor per projection holding all experts. Vaayu reads only the routed experts if a
  load-time check proves that gives identical results; otherwise it loads the whole layer
  and prints `routed fused-3D delivery OFF` with the reason.

For int4 pack-quantized experts, special GPU kernels are used when they pass their own
load-time check.

Not every layout is currently tested on real hardware. If you see wrong output from an MoE
model, please [report it](server.md#logs-and-reporting-problems).

## What to look for

| log | meaning |
|---|---|
| `[Vaayu-MoE] MoE detected: ...` | recognised as MoE |
| `expert_cache=Nhit/Mmiss hit_rate=X%` | cache effectiveness per token |
| `[Vaayu-MoE] prefill RAM admission: admitted=N declined=M cache=U/BGB` | per prompt read: how many disk-loaded experts the RAM cache kept, and how full it is ([fields](log_reference.md#moe-prefill-lines)) |
| `[Vaayu-MoE] prefill stager: skipped_cached=... pageable=...` | fused-EXL3 models only: how the prompt read's background expert staging went; `pageable` above 0 is correct but slower ([fields](log_reference.md#moe-prefill-lines)) |
| `WARNING` mentioning kernels or delivery | a faster path was refused; output is still produced by the standard path |

Source: `vaayu/moe_patch.py`, `vaayu/persist/`.
