# How Vaayu works

For readers who want to understand the engine. Nothing here needs configuring.

## 1. Layer streaming

A model is a stack of layers run in order for every token. Vaayu keeps what fits in memory
and loads the rest from the NVMe SSD just before use, then frees it. While the GPU computes
one layer, a background thread reads the next.

Weights are read into reusable pinned (page-locked) host buffers and copied from there to
the GPU, which avoids allocating memory for every layer. The reads are done by
`vaayu_rust`, a native `io_uring` extension.

## 2. Loaders

The weight format is detected from the file headers. EXL3 has its own loader; everything
else goes through a standard safetensors loader, with transformers' quantizers for formats
it supports. Each loader knows how to read, place and free a layer. See
[quantization](quantization_and_strategies.md).

On first load the checkpoint is split into one file per layer under `splitted_model/`.

## 3. What is decided at load

Vaayu measures free memory and the model's own dimensions, then plans how much VRAM to
reserve for the context and attention, what to pin, and how large the caches are.

## 4. Asymmetric layer pinning

Pinned layers stay in VRAM and are never read again. Shared parts (embedding, final norm,
output head) are pinned first, then transformer layers while they fit. On MoE models the
non-expert part of each layer is pinned. If the embedding does not fit, it stays in host
RAM and only the needed rows are sent to the GPU. Weights that still stream may be held in
host RAM when there is room.

## 5. Speculative decoding

A cheap proposer (a small model, or n-grams from the prompt) guesses several tokens. The
full model checks them in one pass and keeps the correct prefix. See
[speculative decoding](speculative_decoding_and_moe.md).

## 6. Mixture-of-Experts

Only the experts the router picks are read, and popular ones are cached. See
[MoE streaming](moe_expert_aware_streaming.md).

## 7. Caches

| cache | holds |
|---|---|
| KV cache (VRAM) | attention state for the current request |
| prefix cache (RAM, optionally disk) | KV of earlier turns, per session |
| layer cache (RAM, dense) | layers that did not fit in VRAM |
| expert cache (RAM and VRAM, MoE) | recently used experts |

Models with windowed attention layers keep only the window of those layers' KV in VRAM.

## 8. Decode CUDA graphs

Where safe, the fixed GPU work of a decode step is recorded once and replayed, saving CPU
time. Results are compared against the normal path before being trusted; a layer that does
not match runs normally and the log says why. There is no setting.

## 9. Disk reads

At load Vaayu chooses between reading through the operating system's page cache and
bypassing it (`O_DIRECT`), depending on how much RAM is really left. The log says which.
