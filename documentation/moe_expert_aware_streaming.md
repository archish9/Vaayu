# MoE expert-aware streaming

A Mixture-of-Experts layer has many experts, but each token uses only a few. Reading the
whole layer would waste most of the disk bandwidth, so Vaayu reads only what is used.

## How a layer runs

1. The router, kept in VRAM, picks the experts for the current tokens.
2. Experts already cached (in VRAM or RAM) are used directly.
3. Missing ones are read from their exact byte ranges on disk.
4. The experts run, and their results are combined.
5. Experts for the next layer may be fetched in the background.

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
| `WARNING` mentioning kernels or delivery | a faster path was refused; output is still produced by the standard path |

Source: `vaayu/moe_patch.py`, `vaayu/persist/`.
