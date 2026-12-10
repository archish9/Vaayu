# MFlashKV and Vaayu: feasibility, integration design, and Linux validation

**Decision as of 2026-12-10.** MFlashKV could carry active attention keys and values (KV) between an SSD and Vaayu. Shipping that capability requires a new cache implementation and a measured change to Vaayu’s VRAM plan. Adding the library to the installer, moving parked session files, or copying a tensor to SSD leaves the live GPU allocation in place. **No Vaayu run in this investigation demonstrated extra resident weights, a working GPU-to-SSD path, or an inference speedup with MFlashKV.** The first useful end-to-end experiment is exact KV offload on streamed dense Llama-3.3-70B. MiniMax-M2.7 tests a different benefit: additional resident experts.

| Evidence | Revision or environment | What was established |
|---|---|---|
| Vaayu source | `5a91b064c1b94a2ab94e434979078f1fa2069694` | Cache ownership, server entry point, memory planning, weight placement and existing tests |
| MFlashKV source | `3bcbf26cca40efcdc13659608851bdfb58d89649` | Transfer contract, CUDA and Ascend backends, Linux controller ownership, build and packaging |
| Local execution | Darwin arm64, CPU | Queue behavior under a simulated transport, exact CPU attention after repacking a real Vaayu cache, planner and embedding tests |
| Recorded Vaayu results | Tracked handoff and task archive | Historical NVIDIA boot budgets and residency counts. The raw GPU runs were not repeated for this review. |
| MiniMax paper | PDF bundled with the pinned MFlashKV revision | Authors’ model architecture and cluster measurements. Their benchmark used MiniMax-M4. |

The local checkout is spelled `Intregrations/MFlashKV` and is gitignored by Vaayu. The upstream links below are pinned so the evidence is accessible in a fresh Vaayu clone. [Reviewed upstream tree][upstream] · [MiniMax paper][paper] · [Vaayu architecture](documentation/architecture.md)

**Jump to** [transport](#what-the-released-transport-actually-does) · [VRAM arithmetic](#weight-pinning-arithmetic) · [integration design](#proposed-integration-and-distribution) · [completed checks](#verification-already-completed) · [Linux runbook](#linux-validation-runbook) · [shipping decision](#5-decide-whether-to-ship)

## What the paper did

The problem is timing. In sparse attention the model selects historical blocks at each layer. An SSD fetch that starts only when attention needs a block puts storage latency directly on the decode path. The M4 system changes both the model and when it schedules the read.

1. **Select early.** For layer ℓ, a trained indexer uses the pre-MoE hidden state of layer ℓ−2 with layer ℓ’s own projections. It selects the top 128 historical blocks that attention actually consumes. Selection overlaps the earlier MoE block. Fetches can overlap layer ℓ−1. The current token’s main KV is still computed from layer ℓ’s own input. Layers 0 and 1 keep KV in GPU high-bandwidth memory (HBM). Adapting the model is part of the paper’s quality result.
2. **Make a miss one page.** The active index stays in HBM. Learned four-to-one pooling and FP4 storage, including scales, reduce it to 18 bytes per token per layer. Separately, the attention payload stores a shared 256-byte FP8 KV vector per token. Sixteen tokens fill one 4,096-byte page. The 16-token correspondence is specific to this representation.
3. **Reserve destinations before issuing reads.** One GPU-wide exact least-recently-used pool serves multiple layers and requests. The planner deduplicates selections, retains hits, reserves a slot for each distinct miss, and emits both the storage request list and the block table attention will consume. Prefill selections near the end of the prompt warm the decode pool. Sink blocks and the recent local window remain resident.
4. **Treat prefill and decode differently.** Active prefill restores matched history and index data to HBM before computing. Decode holds the active index and a bounded working set, fetches missing historical pages per layer, and writes completed blocks back. The transport handles only the reads and writes handed to it.

The published experiment used three prefill instances, 16 decode data-parallel attention ranks with expert-parallel MoE, and 32 SSDs across four nodes at queue depth 1,024. It replayed 429 recorded agent sessions containing 51,225 requests, with ten replicas and simulated speculative acceptance. At 1,152 concurrent sessions the authors report 47.6K output tokens/s, 17.1 ms median time per output token and 0.8% of decode-rank time stalled on KV reads. Across the comparisons summarized in the paper, the authors report 1.5–1.8× the output throughput of Janus and 48–52% lower latency per output token. These numbers describe that cluster and workload. The tracked source contains the transport and examples. The review found no trained M4 selector, global cache planner, or end-to-end M4 serving implementation there. [Paper §§4–8][paper] · [Transport design][design]

## What the released transport actually does

An `IoLink` connects an accelerator to one NVMe submission/completion queue pair. The caller chooses the link, storage block and destination. Each `IoRequest` transfers **one 4 KiB page** and contains a block ID relative to the link’s first block, an absolute device buffer address and a registration key. Local CUDA and Ascend use a zero key. CUDA RoCE uses the key covering the caller’s registered payload. The operation is read or write for the entire submit call.

An `IoBatch` gives a link its request array, device count, capacity and results. The reviewed ABI uses 24-byte requests and 64-byte, 64-byte-aligned result entries. Account for those arrays separately from payloads. A link appears once per execution and belongs exclusively to that execution through finish. Concurrent writes need distinct destination blocks; overlapping read destinations need ordering. The caller owns the allocations and registrations. [Shared descriptors][batch] · [API and ownership][api]

| Stage | Behavior and caller obligation |
|---|---|
| Submit | The accelerator reads the device count and issues up to `depth − 1` requests. A zero count leaves that link idle. An over-capacity count is rejected within the result-array bounds. |
| Independent work | The first wave can run while the application computes. A CUDA wave’s timeout starts at publication, so time between submit and finish spends the first wave’s timeout budget. |
| Finish | The accelerator drains the first wave, then issues and retires any remaining waves. At depth 256, a 300-page batch has waves of 255 and 45. Later waves do not get the full overlap interval between calls. |
| Consumption | Host enqueue success only establishes that the kernel was enqueued. Wait for the stream or an ordered dependency and inspect every result. Keep descriptors, counts, payloads and registrations valid until completion and cleanup. Graph replay can change requests and counts between executions. |

Results are `Pending`, `Success`, `NvmeError` (with NVMe status type/code), `TransportError`, or `NotCompleted`. Command IDs associate out-of-order completions with their original slots. A failed wave can leave earlier successes intact and later requests unsubmitted. In CUDA a transport fault can also occur while acknowledging the completion queue after individual results were recorded. Check link health as well as per-page status. Writes set NVMe Force Unit Access in command construction. That provides no application-level commit protocol for a history spread over many pages. [CUDA scheduler][scheduler] · [NVMe wire format][nvme] · [Error semantics][api]

| Backend | Data path | Requirements and limits |
|---|---|---|
| Local CUDA | GPU warp writes the NVMe submission queue and rings the SSD’s memory-mapped doorbell. The SSD DMA address points at a target staging slot. On reads the finish kernel scatters staged data to caller buffers using 16 warps and Hopper-generation bulk-copy instructions. | Linux x86-64, C++17, appropriate CUDA compiler and GPU access to the mapped doorbell. Both CUDA connection paths check compute capability major ≥9. DRAM staging is the default. Local HBM staging also checks GPU identity and incoming-write ordering, and requires SSD peer DMA. |
| CUDA RoCEv2 | A GPU-controlled NIC queue pair publishes commands over RDMA, reads an SQ word to order writes, then rings the target doorbell. The client registers payload buffers and exchanges endpoint data with the SSD host. | Supported NIC, DOCA GPUNetIO verbs, libibverbs/libmlx5, peer memory and compatible endpoints. Keep endpoint files private because they contain access keys. This is a separate deployment to qualify. |
| Ascend 950 AIV | One accelerator worker owns a UDMA queue to a local CPU URMA endpoint. It reads NVMe completions and fetches successful pages into registered symmetric HBM. | Linux AArch64, CANN/Bisheng, matching ACLSHMEM/HCCP and URMA support. The reviewed initiator uses depth 256 and DRAM target staging. The example uses two ACLSHMEM ranks. |

CUDA defaults to **fused** reads. Local finish snapshots the completion queue and copies candidate slots before validating the snapshot. A failed request may already have modified its destination. With RoCE, fused completion posts completion and payload reads together. The **pipelined** policy fetches confirmed successes after observing their completions. Keep a destination private until the finish dependency and status checks succeed. Release graph references before closing links. Local links close individually; the RoCE context owns its links and registrations. If cleanup returns `-EOWNERDEAD`, the owning process must exit before the target is stopped. [Local CUDA implementation][local] · [RoCE implementation][roce] · [Ascend protocol][ascend] · [Lifecycle contract][api]

## How Vaayu spends memory

**The active KV cache, parked prefix cache and weight caches have different owners.** Changing which one pays for a byte determines whether that byte can become a permanent model weight.

| Resource | Current Vaayu behavior | Consequence |
|---|---|---|
| Active full-attention KV | Server default `KV_CACHE_MODE="auto"` resolves to the BF16 ring. Each layer’s update appends on its device and returns K and V through the full used length. FP8 mode retains a dequantized mirror and is charged about 3.016 bytes per element against BF16’s 2.0. | A storage copy alone leaves the GPU tensors live. Exact offload must release the original backing storage and supply valid tensors at the attention call. |
| Parked sessions | The uncompressed prefix pool moves KV to CPU. The compressed path stores packed data on CPU and rebuilds on restore. Optional `ENABLE_KV_PERSIST`, off by default, writes per-session files with geometry, format, session ID and committed record count. Startup restores compatible files within a RAM budget. | Moving parked files can change host capacity or restore latency. It does not reduce the active-KV reservation used for weight pinning. |
| Sliding windows and recurrent state | Eligible windowed layers keep a bounded GPU ring and older history in a host log. Hybrid models can have layers with recurrent state in place of standard K/V. Vaayu derives KV-bearing layers and prices qualifying rings separately. | Derive offloadable bytes from the actual cache layout. Moving an existing host log to SSD cannot reclaim those bytes again from VRAM. |
| Dense weights | The server loads a checkpoint through `AutoModel.from_pretrained`. At load, Vaayu budgets for the context, pins shared weights and as many whole transformer layers as fit, then streams the rest from model files via host RAM. Native weight reads can use `vaayu_rust` and `io_uring`. | Reclaimed budget buys a whole layer only when it crosses that layer’s size and the pin limit permits it. Weight file offsets and MFlashKV raw namespace blocks are different address spaces. |
| MoE weights | Vaayu can pin the non-expert part of a transformer layer. Routed experts use RAM and VRAM caches. The expert VRAM tier is sized after pinning from remaining free memory, less reserve and margin. | Report fully resident layers, resident non-expert portions, resident expert bytes, and actual weight reads separately. “Experts cached across 46 layers” describes coverage, not 46 fully pinned layers. |

Vaayu already reduces active storage for supported windows. Its current TurboQuant mode reconstructs a layer for attention and the tuning guide records a failed quality check for that live mode. Compression of a parked prefix is a separate operation. A future backend should preserve each checkpoint’s existing attention and cache semantics. [Live cache and loader](vaayu/vaayu_base.py) · [Windowed KV](vaayu/windowed_kv.py) · [Prefix store](vaayu/prefix_cache.py) · [Session persistence](vaayu/kv_persist.py) · [Tuning](documentation/TUNING.md)

### Weight-pinning arithmetic

For the default full-attention BF16 geometry, valid KV payload at batch one is `positions × KV-bearing layers × 2 × KV heads × head dimension × 2 bytes`. The first factor of two counts K and V. Vaayu’s actual plan also accounts for allocated capacity, attention implementation, prefill shape, transients and supported layout-specific costs. At load it computes:

```text
reserve        = max(predicted peak at the chosen context, reserve floor)
pinning budget = max(0, free VRAM − reserve − layer slack)
```

A smaller KV term can leave the same reserve if the floor binds. With automatically derived context it can also buy a longer context. A lower steady-state decode allocation is spendable on permanent weights only if cold prefill, prefix restore and other enabled phases still fit. [VRAM planner](vaayu/vram_plan.py) · [Geometry fixtures](tests/test_vram_plan.py)

| Model, BF16 batch one | KV bytes per position | 8,192 positions | 16,384 positions | 32,768 positions |
|---|---:|---:|---:|---:|
| MiniMax-M2.7, 62 KV layers, 8 heads, dimension 128 | 253,952 | 1.9375 GiB | 3.875 GiB | 7.75 GiB |
| Llama-3.3-70B, 80 KV layers, 8 heads, dimension 128 | 327,680 | 2.5 GiB | 5 GiB | 10 GiB |

These are calculated payloads. They exclude growth slack, temporary tensors, indices, descriptors and staging. At 32,768 positions, **one layer in either model holds 128 MiB**, equivalent to 32,768 tightly packed 4 KiB pages. Eight layers held exclusively on SSD require **1 GiB of historical reads per ordinary single-token forward** for exact full attention under these assumptions. The same byte total does not guarantee the current tensor layout packs each token into a contiguous page. Page packing, partial appends, and tail writes need their own design. Speculative verification can amortize one forward across several accepted tokens.

**MiniMax-M2.7.** One archived 32k flash-attention boot records 8.56 GiB reserved, including 7.75 GiB of KV, and a 4.26 GiB pinning budget. Three shared modules and all 62 non-expert transformer portions were pinned. A 3.3 GB expert VRAM cache covered the first 46 of 62 MoE layers. At this operating point the 3.50 GiB reserve floor places an **upper bound of about 5.06 GiB** on additional pinning budget even if the variable KV charge disappeared. Staging and other peak consumers can lower that number. For this run the opportunity is more expert residency. A separate historical trace attributed 2.62 GB of reads/movement per generated token to streamed experts; it predates this experiment and is not an MFlashKV throughput estimate. [Recorded boot](todo-backlog.md) · [Workload and measurement context](HANDOFF-RUDRA-CONTEXT-2026-11-24.md)

**Llama-3.3-70B.** A recorded run pinned 20 of 80 transformer layers. A separate CPU-embedding experiment freed 1.957 GiB and allowed four additional transformer layers to stay resident, with bit-identical output and a recorded 9.77% decode improvement. This is evidence that Vaayu can convert a real budget reduction into additional dense layers. The saved bytes in that experiment came from the embedding. Neither the layer count nor the speed change predicts an SSD-KV result. [Dense embedding policy](vaayu/vaayu_base.py) · [Historical dense residency](HANDOFF-RUDRA-CONTEXT-2026-11-24.md)

## Proposed integration and distribution

**First candidate: exact, layer-wise active KV for streamed dense inference.** The forward pass knows the next layer. A backend could hold a selected layer’s complete history on SSD, stage it on an ordered CUDA stream, present the existing K/V layout to attention, and reuse the GPU buffer after its final consumer. This route preserves the model’s read set and needs no retraining. The engineering question is whether the attainable residency gain pays for the new KV traffic, including contention with weight transfers. An exact CPU-backed offload control, if implemented, would isolate the value contributed by MFlashKV itself.

**Model-specific sparse fetch is a separate project.** MoE routing selects weights, not historical attention positions. The M4 paper’s selector cannot be inferred from MiniMax-M2.7’s expert routing. Vaayu’s DeepSeek-V4 implementation has an indexer on qualifying layers, but it uses the current layer’s hidden state and constructs a view containing compressed history before sparse attention. A selective backend would require exact mapping of these selections to storage pages and a corresponding gather path. Its preallocated cache has its own accounting. [DeepSeek-V4 attention](vaayu/model_code/deepseek_v4/modeling_deepseek_v4.py) · [Model-specific cache accounting](vaayu/vaayu_deepseek_v4.py)

| Implementation boundary | Work required |
|---|---|
| Native binding | Expose local link lifetime, stream-ordered submit/finish, per-page status and fault state. Retain tensor storage until DMA, graph and attention users retire. Propagate errors through the request path. |
| Page ownership | Map session, generation, layer, K/V, head and token range to allocated blocks. Handle partial pages, append, reuse, aliasing and cancellation. Cross-session reuse must never expose stale data. Keep the existing session-file format independent unless durable raw-block recovery is explicitly implemented. |
| Live cache | Implement append, read, crop/rollback, prefix park and restore. Return the exact tensor dtype, positions, values and shapes expected by the active backend. Use bounded staging. An SSD-backed copy only pays when the original GPU allocation can actually be released. |
| Memory planning | Update load-time reserve and request admission with the backend’s real peak, including restore, prefill, destination buffers, in-flight copies, metadata and graph pools. Reuse one reserve for dense pinning and expert sizing. Derive geometry at load. |
| Serving | Thread an explicit optional backend through server config, model load, cache construction and request execution. Make unsupported configurations explicit. Preserve the existing server path on ordinary CUDA and CPU installs. No MFlashKV server switch exists at the reviewed revision. |
| Packaging and operations | Upstream supplies an MIT license with notice retention, a CUDA static library and a separate Linux kernel module. Pin the upstream revision, retain its notices, match caller and library depth/ABI, and test the built distribution in a clean environment. Provision the controller separately from ordinary package installation. |

The main Vaayu code points are `create_app` for load configuration, `_create_kv_cache` for runtime storage, `planned_kv_bytes_per_token` and `plan_vram` for budgeting, `_init_pinned_layers` for actual placement, `_admit_prefix_restore` for restore peaks and `_persist_and_store` for end-of-turn persistence. Current packaging uses setuptools and has no MFlashKV dependency. [Server loader](vaayu/server/app.py) · [Engine](vaayu/vaayu_base.py) · [Planner](vaayu/vram_plan.py) · [Package](setup.py) · [Upstream license][license]

## Verification already completed

| Check | Observed result | Scope |
|---|---|---|
| Portable C++17 queue probe | The actual Ascend protocol ran against a simulated transport at depth 256. Three hundred reads completed as 255 + 45, with completions supplied in reverse order within each wave and command IDs near wrap. | Host protocol logic. The mock marked one destination byte per successful page. |
| Fault and boundary cases in that probe | An invalid block starting wave two preserved 255 successes. An injected NVMe error in wave one yielded 254 successes, one NVMe error and 45 unsubmitted. Counts of zero and greater than capacity issued zero waves. Write-command construction set Force Unit Access. | Error bookkeeping and command construction. No hardware writes or payload-integrity benchmark. |
| Vaayu CPU cache | An actual BF16 Vaayu ring held K/V of shape `[1, 8, 8192, 128]` each. Copying to 8,192 in-memory pages and reconstructing produced identical CPU scaled-dot-product attention output for the test query. The original ring still owned 33,554,432 bytes. | Tensor round trip only. It used no MFlashKV transport. |
| Existing Vaayu tests | `tests/test_vram_plan.py` and `tests/test_dense_embedding_frees_vram.py` returned **174 passed, 1 skipped** on the Mac. | CPU suite in a local environment with PyTorch 2.13.0 and Transformers 5.16.1. Vaayu pins Transformers 5.5.4. |

To reproduce the CPU tensor check from the Vaayu root in a configured Python environment, use the following independent control. The 4 KiB pages here are in-memory tensors.

```python
import torch
from vaayu.vaayu_base import FP8DynamicCache

rng = torch.Generator().manual_seed(7)
def sample(shape):
    return torch.randn(shape, generator=rng).to(torch.bfloat16)

cache = FP8DynamicCache(quantize=False)
shape = (1, 8, 8192, 128)
k, v = cache.update(sample(shape), sample(shape), 0)
pages = [x.view(torch.uint8).reshape(-1, 4096).clone() for x in (k, v)]
restored = [p.view(torch.bfloat16).reshape_as(x) for p, x in zip(pages, (k, v))]
q = sample((1, 8, 1, 128))
attention = torch.nn.functional.scaled_dot_product_attention
assert all(torch.equal(x, y) for x, y in zip((k, v), restored))
assert torch.equal(attention(q, k, v), attention(q, *restored))
assert sum(p.shape[0] for p in pages) == 8192
assert sum(x.untyped_storage().nbytes()
           for x in (cache.key_cache[0], cache.value_cache[0])) == 33_554_432
```

The outstanding evidence is a real CUDA transfer, a working Vaayu active-cache backend, and a matched server measurement demonstrating additional resident weights. All Linux stages below are **pending**.

## Linux validation runbook

The first target is **local CUDA with DRAM staging**. It is the shortest upstream path applicable to the reference machine and avoids assuming that GPU-HBM peer DMA works. A supported remote RoCE target is an alternative when local controller ownership is unavailable, but requires its own transport tests. Ascend needs separate qualification only if an Ascend product path is proposed.

### 1. Inventory the host and isolate the target

Collect this information on the actual Linux host before modifying any controller. Run the Python command in Vaayu’s environment. `nvme list` requires nvme-cli and suitable permissions.

```bash
uname -srmo
getconf PAGESIZE
nvidia-smi -L
nvidia-smi topo -m
nvcc --version
nvcc --list-gpu-code
python -c 'import torch, transformers; print(torch.__version__, transformers.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))'
lspci -Dnnk
lsblk -o NAME,PATH,TYPE,PKNAME,SIZE,MODEL,SERIAL,FSTYPE,MOUNTPOINTS
nvme list
findmnt
swapon --show
```

Record GPU/driver, actual compute capability, kernel, matching kernel build tree, CUDA toolkit, PCI topology, SSD BDF (PCI address), serial, namespace geometry, all mounts, and the backing devices for OS, swap, Vaayu checkpoints, split shards and logs. The reported reference GPU is an RTX 5060 Ti, which NVIDIA lists as compute capability 12.0. A historical Vaayu note labels it SM 8.9; the live device query settles what this run uses. The CUDA source’s major-version check is only the first condition. A real read must also exercise GPU registration of the mapped SSD doorbell and queues. [NVIDIA capability table](https://developer.nvidia.com/cuda/gpus) · [CUDA local setup][localhost]

**Controller boundary.** The reviewed target owns the entire controller exclusively. It uses namespace 1, checks serial and PCI identity, requires a 4,096-byte Linux kernel page, and accepts NVMe PCI vendors `0x1e3b`, `0x144d` or Huawei `0x19e5`. It validates controller queue capabilities and namespace LBA format. The normal Linux driver loses access to *all* namespaces on that controller during takeover. A second partition on the checkpoint SSD provides no isolation. If the only controller serves the OS or live model files, record **local hardware test blocked** and stop this path. Use a dedicated disposable device for write testing. A raw write can overwrite partition tables, file contents or filesystem metadata. [Target initialization][targetc] · [Target configuration][target]

### 2. Build the pinned transport and establish a verified read

Use the reviewed MFlashKV checkout. For a fresh Linux workspace, obtain it separately:

```bash
git clone https://github.com/MiniMax-AI/MFlashKV.git MFlashKV-src
cd MFlashKV-src
git checkout --detach 3bcbf26cca40efcdc13659608851bdfb58d89649
git rev-parse HEAD
```

From the MFlashKV root, select an architecture supported by both the **observed GPU and installed nvcc**. The example below is for a verified SM 12.0 host whose compiler lists `sm_120`. Upstream’s build defaults to `sm_90`; its stated toolkit minimum does not establish support for compiling every newer architecture.

```bash
make -j cuda-local ARCH=sm_120 DEPTH=256
make target TRANSPORT=local
```

**Read oracle.** Before takeover, record one known, in-range 4 KiB block from the whole test namespace and keep its bytes on another controller. Pick a nonuniform block so a zero-filled transfer would fail comparison. In the commands below, set `NS_DEVICE` to the verified whole namespace, `BLOCK_ID` to its decimal 4 KiB block offset, and `RUN_DIR` to a fresh private directory on other storage. The namespace, block, BDF and serial are operator inputs; this review did not identify a live device.

```bash
sudo dd if="${NS_DEVICE:?verified test namespace required}" bs=4096 \
  skip="${BLOCK_ID:?known block required}" count=1 status=none > "${RUN_DIR:?}/reference.bin"
test "$(wc -c < "$RUN_DIR/reference.bin")" -eq 4096
sha256sum "$RUN_DIR/reference.bin"
```

After the host owner verifies the isolated controller, quiesces every namespace, unmounts filesystems, disables its swap, records its native binding and unbinds that controller with automatic rebinding suppressed, load the target. Set `SSD_BDF` and `SSD_SERIAL` to the independently verified pair and `GPU` to the tested CUDA ordinal. The three QIDs below permit three separate example processes. A closed local QID is reusable after target reinitialization.

```bash
sudo insmod target/mflashkv_target.ko bdfs="${SSD_BDF:?}" serials="${SSD_SERIAL:?}" \
  queue_count=3 queue_depth=256
sudo build/cuda-local/sm_120/d256/read --local "${GPU:?}" 0 1 "$BLOCK_ID" "$RUN_DIR/read.bin"
cmp "$RUN_DIR/reference.bin" "$RUN_DIR/read.bin"
```

**Pass:** the module, link open, example, close and byte comparison all succeed. The example captures submit/finish into a CUDA graph, waits on its stream and checks the page result. A successful build or the existence of `/dev/mflashkv_target` alone does not verify doorbell access.

**Write/read gate, disposable media only.** Designate a separate in-range scratch block approved for overwrite. Generate a new 4,096-byte pattern and use fresh QIDs. This test destroys the prior contents of that scratch block.

```bash
dd if=/dev/urandom of="$RUN_DIR/pattern.bin" bs=4096 count=1 status=none
sudo build/cuda-local/sm_120/d256/write --local "$GPU" 0 2 "${SCRATCH_BLOCK:?}" "$RUN_DIR/pattern.bin"
sudo build/cuda-local/sm_120/d256/read --local "$GPU" 0 3 "$SCRATCH_BLOCK" "$RUN_DIR/readback.bin"
cmp "$RUN_DIR/pattern.bin" "$RUN_DIR/readback.bin"
```

**Teardown is part of the test.** Close all links, then run `sudo target/target_ctl stop 0`. Only after STOP succeeds, unload the module, restore the recorded native binding and confirm the original controller identity and namespace enumeration. A failed STOP requires keeping the active module and mappings in place for recovery. If the client reports `-EOWNERDEAD`, terminate that owning process before attempting STOP. Preserve kernel and userspace errors by stage. [Upstream examples and restoration][upstream] · [Target lifecycle][target]

### 3. Test the transport at Vaayu-sized transfers

The supplied CUDA examples exercise one page. A multi-page native harness is **additional work**. Use deterministic per-block patterns, disjoint scratch ranges and individually checked results. Run read-only cases first. Start from a freshly provisioned target after the previous QIDs have been consumed.

| Test | Workload | Evidence to retain |
|---|---|---|
| Wave boundaries | At depth 256 issue 0, 1, 254, 255, 256 and 300 pages. Exercise wrap, changing counts on graph replay, and distinct buffers for each request. | Correct result per slot, byte equality for every successful page, no out-of-range result writes. |
| Partial failure | Reject an out-of-range request in a later wave and a count above capacity. Exercise timeout/fault handling under controlled conditions. Inspect fused destinations only after status checks. | Earlier successes preserved, unsubmitted pages identified, no failed page reaches attention, faulted links retired cleanly. |
| Sustained reads and writes | Sweep batch size and link count using contiguous and scattered pages. Compare fused and pipelined reads. Include 32–128 MiB layer-sized reads, small tail writes, append/read mixes, and simultaneous checkpoint weight streaming. | Useful bytes/s, page IOPS, median and tail completion latency, queue depth, CPU load, GPU staging bytes, SSD errors and total wall time. Record traffic separately per controller. |
| Lifetimes and cleanup | Replay with fresh input lists; cancel after submit; repeat close, worker restart and target reinitialization. Exercise graph and eager paths the binding intends to support. | No premature buffer reuse, stale page exposure, leaked claims or unbounded VRAM/host growth. A fresh client can read verified data after proper reinitialization. |

**Decision after the microbenchmark:** compare time to deliver the missing KV for a layer with the measured time available before that layer consumes it. The first wave is the only wave enjoying the full submit-to-finish gap. A fast sequential bandwidth number cannot establish decode overlap. If the native path fails a correctness check, stop before integrating it with attention.

### 4. Establish Vaayu baselines and qualify the candidate server

Use the project’s normal supported Linux environment and record the exact checkpoint revision, quantization, CUDA/PyTorch/Transformers versions and config. From the Vaayu root run:

```bash
python -m pytest -q tests/test_vram_plan.py tests/test_dense_embedding_frees_vram.py \
  tests/test_prefix_hit_bitwise_gate.py
DENSE_CKPT="${LLAMA_1B_CKPT:?}" python -m pytest -q -s tests/test_dense_gate.py
DENSE_CKPT="${LLAMA_70B_CKPT:?}" python -m pytest -q -s tests/test_dense_gate.py
```

The small dense checkpoint supplies a correctness control. The streamed 70B checkpoint provides a real layer-residency opportunity. Available checkpoints must be checked on the host. If support is claimed for fused EXL3 MoE, also run `tests/test_fused_exl3_gate.py` with `FUSED_EXL3_CKPT` set to the appropriate checkpoint. For a MiniMax-M2.7 claim run its actual module-list path. A skipped checkpoint gate provides no on-device result.

**Candidate prerequisite:** build the optional binding and active KV backend described above. The existing tests exercise stock Vaayu. Give the candidate tests an explicit way to select its backend and verify through page counters that the requests actually reached it. At the reviewed commit there is no working candidate command.

Run baseline and candidate in fresh server processes with identical checkpoint, explicit context, cache dtype, attention kernel, prefill chunk, prompt/tail tokens, output length, sampling, speculation, graph policy, prefix policy and host memory cap wherever the two paths support them. Record any necessary difference and include a matching control. Alternate repeat runs to expose warm caches and changes in free VRAM. Use the actual HTTP server, started by `python -m vaayu.server` with the model path in `vaayu/server/config_local.py`. Record `GET /health`, `GET /v1/models`, and real completions through `POST /v1/chat/completions` with a session identifier (`user` is accepted). Verify that the advertised context can be used. [Server endpoints](documentation/server.md) · [Dense checkpoint gate](tests/test_dense_gate.py)

| Scenario | What must be demonstrated |
|---|---|
| Cold long prefill and decode | At the same context, including near the advertised ceiling, return correct logits/token IDs and complete generation. Force actual SSD misses. Measure peak at load, prefill, first decode and steady decode. |
| Prefix hit, extension and crop | Identical prior turn, crop and appended tail in both arms. Compare raw K/V bytes and matched-shape logits. Exact resend and a continuation both work. Comparing different prefill shapes alone can confound BF16 rounding. |
| Speculation, cancellation and restart | For supported modes, verify rollback of rejected draft positions, cancellation with I/O in flight, request isolation and a successful subsequent request. Restart must obey the backend’s declared persistence or invalidation semantics. |
| Capacity and pressure | Repeat long requests with a warm weight tier, multiple sessions and the supported host memory cap. Verify bounded driver and allocator peaks, no OOM or stranded staging allocations, and honest admission near the limit. |
| Portability and packaging | Install the built artifact into a clean environment. Exercise enabled and disabled paths, ordinary CPU/CUDA use without a target, unavailable driver/device, unsupported cache layouts and ABI mismatch. Explicitly record the supported combinations. |

### 5. Decide whether to ship

Keep a result row per run with revision, model, hardware, config, advertised context, prompt/output lengths and cold/warm state. Record **actual resident transformer counts and weight bytes** after placement. On MoE distinguish non-expert pins, resident expert bytes, tier coverage and hit rate. Include free and peak device memory, PyTorch allocated/reserved bytes, backend staging and native allocations, host memory, weight/KV read and write bytes, time to first token, decode time per output token and end-to-end wall time. Retain request results, startup pin logs, `env.json` and kernel errors. Vaayu’s `peak_vram_gb_process` is a process high-water mark; use separate processes or synchronized measurements around each phase for phase comparisons. [Log field definitions](documentation/log_reference.md)

**Ship the configurations that demonstrate the requested outcome:** correct outputs and session behavior at the same supported context, successful teardown and recovery, and a measured increase in usable resident weights through the worst supported phase. Publish the corresponding time-to-first-token and decode trade-off. If residency improves while latency regresses, report both and make the capacity-versus-latency decision explicitly. If the only gain is lower host RAM, a lower number on the planner line, or a shorter supported context, the requested weight-residency benefit remains unproven.

[upstream]: https://github.com/MiniMax-AI/MFlashKV/tree/3bcbf26cca40efcdc13659608851bdfb58d89649
[paper]: https://github.com/MiniMax-AI/MFlashKV/blob/3bcbf26cca40efcdc13659608851bdfb58d89649/docs/MFlashKV-MiniMax.pdf
[design]: https://github.com/MiniMax-AI/MFlashKV/blob/3bcbf26cca40efcdc13659608851bdfb58d89649/DESIGN.md
[batch]: https://github.com/MiniMax-AI/MFlashKV/blob/3bcbf26cca40efcdc13659608851bdfb58d89649/include/mflashkv/batch.hpp
[api]: https://github.com/MiniMax-AI/MFlashKV/blob/3bcbf26cca40efcdc13659608851bdfb58d89649/API_IOLINK.md
[scheduler]: https://github.com/MiniMax-AI/MFlashKV/blob/3bcbf26cca40efcdc13659608851bdfb58d89649/src/cuda/batch_kernels.cu
[nvme]: https://github.com/MiniMax-AI/MFlashKV/blob/3bcbf26cca40efcdc13659608851bdfb58d89649/include/mflashkv/nvme.hpp
[local]: https://github.com/MiniMax-AI/MFlashKV/blob/3bcbf26cca40efcdc13659608851bdfb58d89649/src/cuda/local.cuh
[localhost]: https://github.com/MiniMax-AI/MFlashKV/blob/3bcbf26cca40efcdc13659608851bdfb58d89649/src/cuda/local_host.cc
[roce]: https://github.com/MiniMax-AI/MFlashKV/blob/3bcbf26cca40efcdc13659608851bdfb58d89649/src/cuda/batch.cuh
[ascend]: https://github.com/MiniMax-AI/MFlashKV/blob/3bcbf26cca40efcdc13659608851bdfb58d89649/src/ascend/queue_protocol.hpp
[target]: https://github.com/MiniMax-AI/MFlashKV/blob/3bcbf26cca40efcdc13659608851bdfb58d89649/target/README.md
[targetc]: https://github.com/MiniMax-AI/MFlashKV/blob/3bcbf26cca40efcdc13659608851bdfb58d89649/target/mflashkv_target.c
[license]: https://github.com/MiniMax-AI/MFlashKV/blob/3bcbf26cca40efcdc13659608851bdfb58d89649/LICENSE
