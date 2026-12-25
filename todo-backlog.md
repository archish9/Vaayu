# TODO BACKLOG — Vaayu

**CLEARED 2026-10-14 at the USER's request.** This file formerly held the parked backlog (44 numbered items), the
ARCHIVE of every closed `todo.md` row, the sequences S1…S51, and the **SETTLED — DO NOT RE-OPEN** list of refuted perf
ideas. All of it was removed on 2026-10-14 when the USER narrowed active work to a single item (N>1 batching).

**Nothing was lost — this file is git-tracked.** The complete prior contents are in the repo history:

```
git log -p -- todo-backlog.md     # the backlog, archive and SETTLED list
git log -p -- todo.md             # every closed row with its numbers and verdicts
```

The last pre-clear state is `main` at `07b5279` (2026-10-14). **Before proposing any perf work, read the old
SETTLED — DO NOT RE-OPEN list from that git history** — it records ideas already built and refuted, each with the
number that killed it, so they are not re-attempted.

Active work lives in `todo.md`. If an item from the old backlog needs re-opening, recover its text from git and add
it to `todo.md`.

---

## Closed investigations, 2026-12-10

- [x] Assessed MFlashKV for Vaayu weight residency. At 32,768 positions the BF16 planner gives 7.75 GiB of MiniMax-M2.7 KV and 10 GiB of Llama-70B KV. In a recorded MiniMax boot all 62 non-expert portions were already pinned. With the 8.56 GiB reserve and 3.50 GiB floor the theoretical extra pin budget is at most 5.06 GiB at fixed settings. Parked prefixes already live on CPU. Exact per-layer SSD offload needs an active-cache implementation, peak-aware admission, and device testing on a compatible target. No MFlashKV resident-weight gain has been measured. Detail in `docs/2026-12-10-mflashkv/vaayu-feasibility.md`.

- [x] Reviewed MFlashKV at `3bcbf26`. The checkout supplies accelerator-driven 4 KiB NVMe transfers. The bundled MiniMax-M4 paper additionally relies on a trained two-layer lookahead selector, a page-aligned model layout, and a shared HBM cache planner. Vaayu's optional session-file persistence has no MFlashKV call site. A host simulation of the actual Ascend queue protocol completed 300 reads in waves of 255 and 45 and exercised partial failure and count rejection. Accelerator operation and Vaayu performance remain unmeasured. Source references and reproducible probe in `docs/2026-12-10-mflashkv/`.

## ARCHIVE — rows closed 2026-12-25 (moved from `todo.md`)

### `[x] MFLASHKV-SSD-KV` — full text as it stood when closed 2026-12-25 (built on branch `kv-spill` from `d4bcca1`; merged to `main` 2026-12-25 by fast-forward to `75b1104`; its 9 open `[bug]` items stay in `todo.md`)

## [ ] MFLASHKV-SSD-KV — carry active attention KV between the SSD and Vaayu, to buy resident weights. **HIGH PRIORITY, the USER's call 2026-12-21. THE GATE IS LIFTED 2026-12-21: `T6` CLOSED CLEAN (the `stream` flag moves zero token ids on dense Llama-3.2-1B, reproduced twice — see `[x] STREAMING-ADVERT`), so this row is UNBLOCKED and is the next item.** The scope the user stated: **implement it and TEST IT, with and against, because whether it helps THIS workload is unknown** — MFlashKV is theory on this box until a measured arm says otherwise

**WORK ORDER #2 (USER 2026-12-22): build AFTER `QWEN36-PREFILL-REREAD` (#1) merges, from current `main`; re-check every plan anchor. Ready to build: design approved, plan `docs/superpowers/plans/2026-12-22-dense-kv-spill.md`. Brief: `docs/2026-12-22-NEXT-THREE-WORK-ORDER.md` item 2.**


**THE GATE, in the user's words:** "close T6 completely without any bugs and only then work on mflashkv".
So: T6 first; if T6 finds an id divergence, that bug is fixed and closed before this row is opened. When
T6 closes clean and the user asks what is next, **the answer is this row** — they will then state what
they want done with MFlashKV, so do NOT pre-design it here.

**MEASURED 2026-12-22 — SUPERSEDES the arithmetic below ("THE NUMBER THAT DECIDES IT") and the "it is a
byte-for-byte wash" argument made in-session, which was WRONG for dense.** Best-case oracle on the REAL
server (`docs/2026-12-22-mflashkv-oracle/`: `driver.py` boots `python -m vaayu.server` under
`systemd-run --user --scope -p MemoryMax=28G`; `launcher.py` wraps `VaayuBaseModel.forward`). MFlashKV
itself cannot run here (ONE NVMe controller, it hosts `/`), so the oracle reads the KV bytes the offload
would cost with plain 4 MiB `O_DIRECT` reads (2 threads, another model's files, same drive) on every
decode forward, on top of the pins a minimal reserve buys (`MAX_SEQ_LEN=4096` -> reserve = 3.50 GiB
floor). Bytes per token = `reserve_arm - 3.50 GiB`. Generous arm = reads overlap the whole forward (+PCIe
copy = "H"); strict arm = in-process, last n streamed layers gated by a forward pre-hook on their own
chunk, 4-layer read-ahead, PCIe copy the compute stream waits on (`hook_waits` fired 60/40 per forward).
Held equal: prefix pool OFF, prompt lookup OFF, greedy, flash_attention_2, bf16 KV; MoE prompts vary per
request (repeated prompts fake a warm tier). Win bar fixed beforehand: >= 5 % faster than today.
- **Llama-3.3-70B (dense): WIN.** today (32k plan, 5 layers pinned) **4.217 s/token** (4 requests, 2 boots,
  drift < 0.5 %). Ceiling with ALL reservation freed and no reads (20 pinned) **2.994 (-29.0 %)**. 16k plan
  (15 pinned, = the elastic gain for a 16k request) **3.407 (-19.2 %)**. KV-on-SSD at a 32k context
  (7.48 GiB/token): generous+PCIe **3.584 (-15.0 %)**, strict **3.859 (-8.5 %, stall 0.75 s/token)**. At a
  16k context (2.48 GiB/token): generous+PCIe 3.142, strict 3.371 (-1.1 % vs the 16k plan). At a 4k
  context with 60 layers offloaded anyway (0.94 GiB/token, strict) 3.22 = +8 % over keeping that KV in
  VRAM (2.98): spill only the KV that does not fit beside the maximal pins. Why the "wash"
  argument failed: +2.66 GB of drive reads per token cost the max-pin arm only 1 % (3.000 -> 3.030) — the
  dense weight stream leaves drive time idle.
- **Qwen3.6-35B-A3B (fused-EXL3 MoE): NO, nothing to free.** reserve = **3.50 GiB floor** at 4k, 32k AND
  128k (KV 0.08 / 0.62 / 2.50 GiB inside it); pinning budget 10.80 GiB and expert tier 9.46 GB identical;
  warm decode 0.043-0.044 s/token in all three.
- **MiniMax-M2.7 (module-list MoE): NO.** today 0.380 s/token (tier 3.05 GB); all reservation freed (tier
  8.49 GB) 0.3745 (**-1.4 %, below the bar** — consistent with the SETTLED tier refutation); KV-on-SSD
  generous+PCIe (5.06 GiB/token) **1.1465 = 3.0x SLOWER**.
- **The MFlashKV LIBRARY is not what won:** plain CPU-issued reads from regular files on the shared drive
  produced the Llama gain, so a native Vaayu SSD-KV tier (existing io_uring path, a regular file) needs no
  kernel module, no root, no dedicated drive. **UNMEASURED and owed by any build:** TTFT/prefill (KV writes
  + chunk-major re-reads), staging VRAM + pinned-host ring (ESTIMATED ~0.1 s/token, which would bring strict
  32k near the bar), per-token append, prompt lookup ON, better-than-strict prefetch.
- Ledger hygiene: no `[bug]` found. The box's `vaayu.service` was stopped for the run and left stopped.

**DESIGN CHOSEN 2026-12-22 (the USER's pick: "go with max pins plus spill"; NOT built yet).** Doc:
`docs/superpowers/specs/2026-12-22-dense-kv-spill-design.md` (gitignored — this paragraph is the durable
copy). Shape: an ELIGIBLE DENSE model loads with maximal pins (the layout the 3.50 GiB floor gives), keeps
today's `MAX_SEQ_LEN`, and spills KV to an anonymous `O_DIRECT` file on the NVMe ONLY when it stops fitting
beside those pins — non-pinned layers only, last layer first, progressively as the context grows (S4H
showed spilling KV that fits costs +8 %); each forward streams spilled layers back strict-style (layer
order, <= 4 ahead, 2 reader threads = the measured setting). Rejected: the MFlashKV library (cannot run
here, not what won), elastic+SSD (equal or slower at every context, two mechanisms), RAM spill (displaces
RAM-cached weights onto the same drive; arithmetic), static spill (+8 %). Startup gate (logged
`[Vaayu-Spill] ON/OFF: reason`): dense AND requested `max_seq_len` above what the floor holds AND >= 1
streamed layer AND plain bf16 ring (not windowed/one-length/preallocated/recurrent) AND
`ENABLE_KV_PERSIST`/`PREFIX_COMPRESS` off AND usable spill dir (not tmpfs, not rotational, O_DIRECT works,
space). Knob `KV_SPILL="auto"|False` + `KV_SPILL_DIR`. Load rule: the reserve holds the PINNED layers' KV at
`max_seq_len` + transients + staging (pinned KV never spills — decode graphs), so expect ~19 pinned on
Llama-70B at 32k, not 20. **New fact measured for the doc (boot `L70-DEFAULT`, 2026-12-22T07:27Z): the
shipped default `MAX_SEQ_LEN=None` already loads Llama-70B at `max_seq_len=8192`, reserve 3.50 GiB (KV
2.50), 20+3 pinned, 34 RAM-cached = the P placement** — so a default-config user already has max-pin speed
at an 8k window. **USER DECISIONS after the builder check (2026-12-22):** (Q1) with spill ON, `None`
re-derives the LARGEST context at which today's default pin count (20) still fits beside staging
(ESTIMATE ~29.8k on Llama-70B, capped at `s_max` 32,768) — same short-context speed, bigger window, the
advertised `safe_prefix_chain.tokens` grows; (Q2) spill is OFF when a weighted `DRAFTER_MODEL_PATH` is set
(stacking with the 5.57x drafter is a later item); (Q3) spill COEXISTS with `PREFIX_COMPRESS` (the user's
own config sets 9): compress only resident layers, spilled layers stay in the file. Acceptance (server
defaults + `MAX_SEQ_LEN=32768`, ABBA, spill OFF vs ON): decode >= 5 % faster at ~1k, not slower at
16k/32k, cold TTFT and warm HIT turn <= 5 % slower, bitwise ids/logits under forced spill; PLUS a
default-config arm (same pins, decode not slower, larger window served) and a `PREFIX_COMPRESS=9` HIT arm;
spill GiB written reported. STOP and do not ship on any miss. Doc APPROVED by the user 2026-12-22.

**BUILD PLAN (written 2026-12-22, `docs/superpowers/plans/2026-12-22-dense-kv-spill.md`; the build runs in a
fresh session, branch `kv-spill`, subagent-driven; on-device steps need `vaayu.service` stopped by the user):**
- [x] T1 capped KV term in `vram_plan.py` (`VramShape.kv_vram_cap_bytes` / `spill_staging_bytes`, `_kv_bytes_at_capacity`) + compressed-restore pricing — **DONE 2026-12-23, `920dd37`**: `_kv_bytes_at_capacity` routes `_kv_term_bytes` + both `predict_peak_vram` branches; cap 0 = byte-identical (implementer: 20,000 random uncapped shapes equal to HEAD); `_admit_prefix_restore` caps the compressed KV term, transient still from the full entry. Controller re-ran `pytest tests/test_kv_spill_vram_shape.py tests/test_vram_plan.py tests/test_admission_tier_eviction.py tests/test_prefix_restore_decline.py -q` = **347 passed**; implementer full suite 5151 passed / 94 skipped / 0 failed (= floor 5140 + 11 new; controller re-runs the suite at T10). Review: 0 Critical / 0 Important. Carried: `_largest_s_within_budget` loops forever on a capped shape above its plateau (unreachable today; bounded in T2).
- [x] T2 `vaayu/kv_spill/plan.py` — `SpillPlan`, `derive_default_context` (Q1 floor-bound window), `pin_fits`, `finalize_spill` — **DONE 2026-12-23, `e364efd` + test fix `61bc23b`**: constants READER_THREADS 2 / READ_WINDOW 4 / N_LANDING 2 / WRITE_SLOTS 4 / IO_ALIGN 4096; `reserve_for` fixed point (n=0 priced with a 1-byte cap, since 0 = uncapped), `kv_vram_cap` = max(closed form, pinned KV), `region_positions` = cap rounded to the flush granularity; `_largest_s_within_budget` doubling bounded at 2**31 positions (a capped shape plateaus and hung it). Synthetic anchors (no head bytes): llama-70b@32768 pinned 20 → KV cap 3,217,522,688 B, staging 277,905,408 B, host ring 545,783,808 B (hand-checked by the controller). Controller re-ran `pytest tests/test_kv_spill_plan.py -q` = **63 passed**; implementer full suite 5208 / 94 / 0 before the test fix. Review: 1 Important (cap tightness untested; mutation-proven fixed), 0 open.
- [x] T3 `vaayu/kv_spill/gate.py` — `decide_kv_spill` (10 ordered refusals incl. MoE / drafter / KV_PERSIST) + `probe_spill_dir` (no tmpfs, no rotational, O_DIRECT round-trip, space) — **DONE 2026-12-23, `32eb21c`**: ordered refusals with the plan's exact reason strings; `probe_spill_dir` refuses tmpfs/ramfs (mountinfo fstype), rotational (sysfs, partition → parent disk), a failed O_DIRECT round trip, or free − max(10 % of fs, need) < need; `O_TMPFILE|O_DIRECT` verified working on this box's ext4 (mkstemp+unlink fallback tested by forcing). Controller re-ran `pytest tests/test_kv_spill_gate.py -q` = **48 passed**; implementer full suite 5262 / 94 / 0. Review: 0 Critical / 0 Important.
- [x] T4 `vaayu/kv_spill/io.py` — anonymous O_DIRECT `SpillFile` (head-major regions) + `SpillIO` (2 readers, 4-ahead pinned ring, 2 VRAM landing buffers, async writes); SIGKILL leaves no bytes — **DONE 2026-12-23, `58727e7` + fix `afa0229`**: head-major aligned regions, anonymous fd; reader threads `preadv` only, every CUDA record/wait on the caller thread; reads never cover an in-flight write; pinned host ring = `mmap` + `cudaHostRegister` because torch's pinned allocator rounds to the next power of two (measured 128 MiB → ~254 MiB) — so host bytes equal `host_ring_bytes()` EXACTLY (tested on CUDA); write area byte-allocated so a whole decode flush never waits (`write_wait_s` counts any wait). **Review found and the fix closed a reproduced permanent DEADLOCK** (reader slot theft under a 10 ms wake delay; turn counter; regression test fails 11/12 on the old code) plus write-slot blocking on decode-flush tokens and a stored-exception re-raise that would pin frames under the frozen gc. Controller re-ran `pytest tests/test_kv_spill_io.py tests/test_kv_spill_gate.py -q` twice = **88 passed** each (CUDA tests ran); implementer full suite 5302 / 94 / 0. SIGKILLed child leaves no bytes (tested).
- [x] T5 `vaayu/kv_spill/cache.py` — `SpillKVCache` (progressive last-first spill, chunk-step growth, crop across the written watermark, copy_prefix / park / detach); bitwise vs the plain ring — **DONE 2026-12-23, `7b6cb3d` + fix `058aa2f`**: per spilled layer `used` (= `_seq_len`, kept live so base crop / `kv_layer_lengths` / the pool's ragged crop-to-min see true lengths), `submitted` (multiple of G, written watermark) and a VRAM tail holding exactly `[submitted, used)`; a verify crop never goes below `submitted` (no drain, no host sync); a deeper crop drains that layer's writes then reloads via `read_sync`. Bitwise vs `FP8DynamicCache(quantize=False)` on bits (`view(int16)`), seeded random ops (512-chunks, single tokens, verify bursts, deep crops, abort mid-forward then ragged crop), CPU + CUDA under a 100M-cycle GPU backlog; implementer's 16 mutants all caught. Reviewer's own CPU+CUDA probes (controller spill of an under-full ring, crop to `submitted`/0, owner + `copy_prefix` borrower interleaved, 1300-position spilled update) all bitwise equal. **Fix round closed 3 Importants:** (1) the planner's KV cap priced no ring-growth transient, so the controller warned "runs over the cap" in the last ~5 % of every long window — ruling R17 prices ONE ring transient (`cap_positions·kvL` when not every layer is pinned) inside `kv_vram_cap`/`reserve_for` (spec §6.2/§6.3; must hold on any geometry); 70B@32768 with 20 pins unchanged (floor-dominated: reserve 3,758,096,384, cap 3,217,522,688); synthetic derived default 38,400 → 36,864 (1B 284,160 → 243,200); new full-window walk at the planner cap asserts no WARNING and no pinned spill; (2) a crop failing part-way left an earlier layer silently returning wrong K/V (reproduced) — `_seq_len` now cropped per layer right after its reload; (3) `from_spill_state` now takes ownership of the state's file (twice on one state shared regions). Controller re-ran `pytest tests/test_kv_spill_cache.py tests/test_kv_spill_plan.py tests/test_kv_spill_io.py -q` = **160 passed** (CUDA ran); implementer full suite **5359 passed / 94 skipped / 0 failed**.
- [x] T6 engine load wiring (gate → plan → spill-aware pin loop → finalize → RAM budget minus host ring → `[Vaayu-Spill]` line; batched_generate refuses) — **DONE 2026-12-23, `e01cebf` + fixes `c065319`, `f06777b`**: gate inputs computed lazily in gate order (a MoE / `kv_spill=False` / non-CUDA load builds no probe cache and runs no dir probe; the re-review rebuilt `main`'s pin loop and ran it beside HEAD's pass 1 on 5184 CPU stand-ins — pins and stdout byte-identical); spill floor = the same `_derive_floor` `plan_vram` uses; default window: today's pins, then the window re-derived at the floor; RAM layer cache gives up the host ring (0.47 GB on 70B, 34 → 33 cached layers); `plan_reason` rebuilt from final numbers; `SpillIO.close()` in server `_teardown`. **Review found and the fixes closed:** a requested window could pin every layer under spill room, then go OFF and restore a plan below the pinned bytes (admission then refused the upper window) — now TWO-PASS: pass 1 is today's pinning byte for byte, a KV-spill pass adds TRANSFORMER layers only, never the last one, and pins-nothing → OFF `spill would not pin more layers than today` with today's plan object (this also stops spill turning ON with no pin gained, e.g. `max_pinned_layers=0`); a pin-rule test that could not fail on an off-by-one toward OOM (mutant now fails 12); a `SpillIO` failure on a default-window load now falls back to OFF (requested window still fails loudly), and a half-built `SpillIO` releases its page-locked arena and threads. **On-device (rustdesk 148 MiB present on the GPU, judged against a same-conditions OFF load):** 1B unset → `OFF: every transformer layer is pinned (nothing streams)`; 70B unset OFF baseline → 20 pinned, 8192; 70B unset auto → `ON: ... pinned=20/80 transformer layers, max_seq_len=28160, reserve=3.50 GiB (KV cap 2.30 GiB, staging 0.22 GiB), host ring 0.44 GiB, disk budget 320.8 GiB`; 70B `max_seq_len=32768` → pass 1 pins 5 (`budget exhausted at model.layers.5 (3.47/3.72 GB)`), KV-spill pass to 19, `ON: ... pinned=19/80 ..., reserve=3.74 GiB (KV cap 2.50 GiB, staging 0.26 GiB)` (without spill that window reserves 10.98 GiB). Controller re-ran the 6 spill test files = **300 passed** and the full suite on `c065319` = **5430 passed / 94 skipped / 0 failed**; implementer full suite on `f06777b` 5438 / 94 / 0. Carried to T8: the prefix-pool floor WARNING sizes an entry as every layer in RAM (`prefix cache budget 3.16 GB is below ONE full-length entry (9.23 GB)` at 28160) — spilled layers live on disk. Carried to T9: move `kv_spill`/`kv_spill_dir` to `SERVER_EXPOSED`; batching hint must say no when spill is ON.
- [x] T7 runtime wiring (`_create_kv_cache`, forward begin/end hooks) + on-device forced-spill BITWISE on Llama-1B — **DONE 2026-12-23, `ceb1dfe` + fix `3d6a57b`**: a spill-ON load builds a `SpillKVCache` per request; every forward calls `begin_forward(new positions)` / `end_forward()` inside the same `try`/`finally` as the decode-graph hooks. **On-device, Llama-3.2-1B, `max_pinned_layers=8` (spill ON `pinned=8/16`, `max_seq_len=131072`), every comparison `torch.equal` on bits: forced spill of the 8 non-pinned layers vs unforced — prefill rows (721-token prompt, 2 chunks; 209 rows of the last chunk) and 64 decode steps; vs a SPILL-OFF load (plain `FP8DynamicCache`); greedy ids with and without prompt lookup; crop then continue through `_trim_kv_cache`; crop BELOW the written watermark (re-read 524,288 B) then 16 steps; NATURAL cap-triggered spill mid-request (5 layers spilled at chunk 2, 7,864,320 B written, 483,983,360 B read); a resident ring growing 1024 → 1536 during decode with decode graphs on vs off; decode graphs replay on pinned layers (exactly steps × 8 pinned, 0 refusals).** A one-ulp K mutant turns the logit tests red (21,502,041 elements differ). **Review found and the fix closed:** a crop below the watermark raised `Inplace update to inference tensor outside InferenceMode` (tails are born inside the forward's inference mode; the prefix HIT crop and `restore_on_abort` run outside it) — the reload now writes under `inference_mode`, bitwise; `PREFILL_CHUNK_SIZE=0` divided by zero on every request — the gate now refuses `PREFILL_CHUNK_SIZE=0 (unchunked prefill)`; both begins moved inside the `try`; the load line says `KV spill ON`. Controller re-ran the on-device file = **10 passed** (82.5 s) and the 4 CPU spill files = **254 passed**; implementer full suite **5473 passed / 104 skipped / 0 failed**, dense gate 1B 8 passed. Banked, not reachable: the server passes no `kv_spill` until T9; the prefix pool is T8.
- [x] T8 prefix pool / `PREFIX_COMPRESS` coexistence / disk-budget admission / abort + borrow — **DONE 2026-12-23, `8fa132c` + round-0 fix `fc326b1`**: a pooled entry carries `spilled`; a spilled cache is charged its resident bytes (spilled layers stay on disk) and `measured_bytes_per_token` skips spilled entries; every non-checkout pop / eviction / drop / `restore_on_abort` drop releases the spill file (identity guard: never the cache being stored), and every engine path that drops a live spill cache releases it (pool off, store raised, abort, declined restore) — the server's frozen gc cannot be relied on; `PREFIX_COMPRESS` packs only the resident layers and the file moves into the `CompressedKV` (`spill_state`); a compressed BORROW copies onto a new file (owner untouched), a checkout takes the file over and hands it back on failure; disk-budget admission evicts pooled spilled entries LRU first, then refuses naming `KV_SPILL`, the need, free bytes, budget and dir; admission no longer charges the landing buffers allocated once at load (R33); the pool floor WARNING and the per-request pool re-budget cut both use `SpillPlan.pooled_entry_bound` = min(all layers, KV cap + tails) — the first figure (pinned layers only) UNDER-stated a full-window entry whose cap keeps some non-pinned layers resident (R37). **On-device, Llama-3.2-1B forced spill, controller re-run at `fc326b1`: `tests/test_kv_spill_ondevice.py` 19 passed (224.98 s)** — prefix HIT logits bitwise vs a no-pool replay [resend match 720 fed 1 / append 721/16 / continuation 721/16]; abort with a read failure injected on layer 12 → entry restored with every layer at one length, resent turn bitwise the turn that never died, ids = a cold run [speculative / generate]; cross-session borrow [plain / compressed]: owner's file object and 2,148,007,936 allocated B unchanged, borrower gets its own file, ids = cold, owner's next HIT bitwise; pool OFF: 3 finished + 1 aborted request leave 0 spill fds and 0 B. Six of the new on-device tests also pass on `a22fd55` once their new `spilled`-flag premise is removed — they are regression guards; the new behaviour is shown by the compressed borrow, the pool-off release and 58 CPU tests in `tests/test_kv_spill_pool.py` (mutants without the identity guard / without the engine releases / without R37's min() each fail). Controller full suite at `fc326b1` **5531 passed / 113 skipped / 0 failed (451.36 s)**; dense gate 1B 8 passed. Review (opus): spec ✅, 0 Critical / 0 Important, 7 Minor → final fix wave (bugs filed below). NOT measured on the 70B (T10/T11): R33's margin, the floor WARNING figure, the disk charge per entry (1B books a whole region per spilled layer, 2.15 GB against ~12.9 MB written — the safe direction). Banked: the server passes no `kv_spill` until T9; the `/health` chain estimate still prices a spill entry at the all-layer rate → T9.
  - [x] (kv-spill, T8 review m1+m2) a spill DISK refusal is relabelled as a VRAM refusal: `assert_spill_disk_fits` raises `VramPlanError` inside `_assert_context_fits_once`, so the retry wrapper (`vaayu_base.py:4768-4808`) prints `[Vaayu-VRAM] admission refused … re-planning once` and appends "Nothing was retained: this request does not fit the card." — the wrong cause, in the log users mail. Its advice "Free disk space there" cannot help before a reload (the budget is a load-time snapshot). Fix in the final wave: a distinct error subclass the wrapper passes through, or the disk check outside the retry. — **FIXED `365993a` (final-review m2: `SpillDiskBudgetError`, worded as a spill-disk refusal naming `KV_SPILL_DIR`)**
  - [bug] (kv-spill, T8 review m6, library-only) `generate` with the pool off releases its own spill cache unless `return_dict_in_generate` is in kwargs or in `self.generation_config` (`vaayu_base.py:8191-8194`); a caller-passed `generation_config=` that sets it gets back `past_key_values` whose spill file is closed.
  - [bug] (kv-spill, T8 review m5, very low probability) `_persist_and_store` and `restore_on_abort` release `kv` whenever `store()` raises, even after store inserted it (only `_warn_over_capacity`, a print, can raise there) → a closed file would sit in the pool. Fix: release only when the pool does not hold this object.
  - [bug] PRE-EXISTING on `main`, not spill-specific (found by T8): `speculative_generate` trims the KV to `past_len + num_accepted` (Step 5, `vaayu_base.py:8848-8850`) BEFORE capping `num_accepted` at `remaining` (Step 7, `:8863-8867`), so a final round can pool more positions than its `token_ids` (seen 788 vs 785). Adoption crops it correctly; `peek_restore`'s `cap_start` counts the extra few positions. Harmless today.
  - Final-wave minors (not bugs): a compressed borrow copies the owner's whole spill file `[0, submitted)` under the pool lock, not the m matched positions (`kv_spill/cache.py:61-77`; the plain borrow copies `min(m, …)`) — a TTFT/disk cost on the `PREFIX_COMPRESS` borrow path; the R32 on-device test asserts `<=` its start baseline, not `== 0` (`tests/test_kv_spill_ondevice.py:891/901/907`); one write failure is reported twice (m7).
- [x] T9 server knobs `KV_SPILL="auto"` / `KV_SPILL_DIR` + docs + `requests.jsonl` `kv_spill` block (MAX_BATCH_SIZE>1 forces OFF) — **DONE 2026-12-23, `0e99208` + round-0 fix `5272341`**: `config.py` `KV_SPILL = "auto"` (True = "auto", False = off) and `KV_SPILL_DIR = None` (`~/.cache/vaayu/kv-spill`), with the cost of getting it wrong stated as ORACLE numbers (70B @32768: 4.217 s/token without; 2.994 ceiling with all KV freed; 3.859 strict 32k spill — `docs/2026-12-22-MFLASHKV-ORACLE-RESULTS.md`; "same speed at the default window" written as NOT measured); `ServerConfig.kv_spill/kv_spill_dir`, passed in `__main__.py` and `app.py`'s `from_pretrained` (MAX_BATCH_SIZE > 1 passes False and prints `[Vaayu-Spill] OFF: MAX_BATCH_SIZE > 1 (spill is N=1 only)`; env.json names that cause); `requests.jsonl` rows carry `kv_spill` {read_gb, write_gb, stall_s, write_wait_s per request; spilled_layers gauge zeroed when a request opens} on all three engine paths, null on a refused row and with spill off; env.json `kv_spill` = the load's status (ON/OFF and why); a spill load advertises batching `helps: false` without the width-2 dry-run; `/health`'s pooled-chain estimate prices a spill entry by `SpillPlan.pooled_entry_bound`; docs: server README, `documentation/server.md` §3 rows, `TUNING.md` §3d, `log_reference.md` (`kv_spill` field + `[Vaayu-Spill]` lines); `kv_spill`/`kv_spill_dir` moved to `SERVER_EXPOSED` in the reachability test. Controller full suite at `5272341` **5562 passed / 113 skipped / 0 failed (453.65 s)**. Review (sonnet): spec ✅, 0 Critical / 0 Important, 5 Minor → final fix wave (below). **§8:** knob yes (`KV_SPILL`, `KV_SPILL_DIR`); plumbed yes (grep: `__main__.py:39-40`, `app.py` `from_pretrained` kwargs); reachable in the server's actual mode (N=1) yes — through the server on device it is first exercised by T10's 70B dense gate and T11.
  - [x] (kv-spill, T9 review m5) with `MAX_BATCH_SIZE > 1` the server replaces an INVALID `KV_SPILL` value (e.g. `"off"`) with False, so the gate's `ValueError` never fires; the same config raises at width 1 (`vaayu/server/app.py` `from_pretrained` kwargs). Final wave. — **FIXED `365993a` (final-review m9: the same `ValueError` at every batch width)**
  - [bug] PRE-EXISTING on `main`, not spill (found by T10 on Llama-3.3-70B): Vaayu's EXL3 loader never empties exllamav3's process-wide `g_tensor_cache`. `loader_strategy.build_exl3_qmatrix` (`vaayu/persist/loader_strategy.py:421`) takes a (1, in_features) fp16 buffer per pinned-linear shape, kept for the life of the process; exllamav3's own loader calls `drop_all()` after a load (`exllamav3/model/model.py:713`). It measured 73,728 B left after a 70B teardown: harmless for a one-model server, a small leak for any in-process reload. The on-device test teardown drops it (`02efc93`). Fix: drop it after the engine's load as exllamav3 does, once it is verified that no pinned module keeps reading the buffer after `drop_all` (exllamav3 says modules keep their refs).
  - [x] Final-wave doc minors (T9 review): `documentation/server.md` ~:136-138 and the server README ~:290 describe `ratio_source: analytic_unpacked` / `tokens_per_session` without the spill-load meaning (R38: `pooled_entry_bound`); the README batching-hint section omits "a spill load answers `helps: false`"; `TUNING.md` §3d and the README `KV_SPILL` row say "one `[Vaayu-Spill]` line" — a CPU load prints none, MAX_BATCH_SIZE > 1 prints two (the engine's own `KV_SPILL is False` follows the server's line); on a MoE/CPU/drafter load with MAX_BATCH_SIZE > 1 the batch width is named as the reason though spill would be off anyway (one sentence in `log_reference.md`). — **FIXED `d91b289` (final-review m8)**
- [x] T10 gates: full suite, dense gate x2, fused-EXL3, MoE plan lines identical to `main`, prefix-HIT bitwise, 70B forced-spill bitwise — **DONE 2026-12-23** (product code unchanged since `5272341`; T10 commits are test-only: `02efc93`, `9a031a3`). **Suite** at `5272341`: 5562 passed / 113 skipped / 0 failed (453.65 s); skips 94 → 113 = the 19 on-device spill tests. **Dense gate** (`DENSE_CKPT=`): Llama-3.2-1B 8 passed in 6.10 s, `[Vaayu-Spill] OFF: every transformer layer is pinned (nothing streams)`, ppl 11.90; Llama-3.3-70B through the server app with the default `kv_spill="auto"` 8 passed in 188.96 s, `[Vaayu-Spill] ON: ... pinned=20/80 transformer layers, max_seq_len=28160, reserve=3.50 GiB (KV cap 2.30 GiB, staging 0.22 GiB), host ring 0.44 GiB, disk budget 320.7 GiB`, ppl 8.87, no pool-floor WARNING (T6 had one). **Fused-EXL3 gate** Qwen3.6-35B 3 passed in 23.32 s, `OFF: MoE model`, ppl 5.98. **MoE plan lines vs `main` (`d4bcca1`)**: MiniMax-M2.7 133/133 `[Vaayu-VRAM]`/`[Vaayu-Pin]` lines identical (reserve 8.56 GiB, pinning 4.25 GiB), Qwen3.6-35B 88/88 identical over 4 boots (reserve 3.50 GiB, pinning 10.81 GiB), both print `OFF: MoE`; the only other diffs are live RAM/RSS and the OFF line. **Prefix-HIT bitwise (R39)**: the CPU gate runs in the suite; on device, `test_prefix_hit_with_spill_is_bitwise_vs_no_pool_replay` [resend/append/continuation] passed on the 70B. **70B forced spill** (`SPILL_DENSE_CKPT=` 70B, `max_pinned_layers=8` → ON pinned=8/80, max_seq_len=32768, all 72 non-pinned layers forced): run 2 of `tests/test_kv_spill_ondevice.py` (detached unit, 2:32:08) passed 17 of 19, including greedy ids with and without prompt lookup and logits bitwise (spill wrote 226,492,416 B, read 14,094,434,304 B, spilled_layers=72), crop, natural mid-request spill, borrow plain/compressed and pool-off release. Two findings along the way: (1) run 1's teardown left 73,728 B on the device: allocator history put all of it in exllamav3's process-wide `g_tensor_cache` ((1,28672)+(1,8192) fp16 from `loader_strategy.build_exl3_qmatrix`), pre-existing and not spill. The teardown now drops it (R43, `02efc93`); every later kind switch reported `allocated=0 B`. (2) Both abort tests failed only their bar `ids equal to a cold run`. A diagnostic (generate path, 70B) showed forced vs unforced spill bitwise in ids and all logit rows on both the HIT and the cold path. HIT vs cold part at generated token 25, where the cold run's top-2 margin is an exact bf16 tie (0.0000), and `main` reproduces it bit for bit. The **USER chose** to replace that bar with an unforced control: same turns, same load, nothing spilled, bitwise ids AND logits (`9a031a3`). Re-run: 1B whole file 19 passed (227.49 s); 70B abort tests 2 passed (2298.64 s), unforced arms `wrote 0 B, read 0 B`.
- [x] T11a lazy host ring (USER chose 2026-12-24 after T11's miss): page-lock the ring only while a forward spills or reads; take its RAM from the RAM layer cache at that moment (evict the last-used cached layer BEFORE pinning) and give it back at the first forward that does not spill (`cudaHostUnregister` + `MADV_DONTNEED`; the cache refills on later misses). Premise measured 2026-12-24 on this GPU: 470 MiB register 74–80 ms, release ~14 ms, RSS returns. Plan Task 11a; then re-run T10 gates + T11 P1/P2/P3.
  - [x] Code — `e565d7d` (lazy ring: `LayerRAMCache.shrink/grow`, `SpillIO.hold_host/release_host`, `begin_forward` holds/releases, pin failure fails that request naming `KV_SPILL`), `b96138d` (fix 1: the pool re-budget reserves what a hold adds beside the cache while unheld; lend timed in the hold line), `a37a96f` (fix 2: that reserve is `ring − evicted`, so a RAM cache budget below the ring — incl. `RAM_CACHE_BUDGET_GB=0` — reserves the whole ring). Task review (opus) 0 Critical / 0 Important + 2 ⚠️ gaps confirmed → 2 fix rounds, both re-reviews clean; 10 minors deferred to the final wave.
  - [x] Gates at `a37a96f` (controller re-ran): full suite **5621 passed / 115 skipped / 0 failed** (455.89 s); on-device spill file 1B **21 passed** (269.32 s); 70B **21 passed** (11403 s; the 70B hold `0.55 GB pinned in 82.8 ms (RAM layer cache lend 16.4 ms)`, 2 cached layers given back, release 14.9 ms, RssAnon −348 MB at the hold); dense gate 1B 8 passed (ppl 11.90), 70B 8 passed (spill ON 20/80, RAM cache 34 layers, ppl 8.87); fused-EXL3 Qwen 3 passed (ppl 5.98); MoE plan lines vs `main` under the SAME conditions: MiniMax 133/133, Qwen 88/88 identical (T10's MiniMax 4.25 vs 4.29 GiB was a 0.14 GiB GPU co-tenant on that day's main boot).
  - [x] **P2b (the missed bar) — HOLDS.** kvacc-P2b 04:09→04:30 UTC 2026-12-24, ABBA: 1k decode OFF 2.458/2.459, ON 2.462/2.453 → **−0.05 %** (was +1.36 %); 1k TTFT −0.08 %; decode GB/token 9.8072 on all 4 boots (ON was 10.1844); ON loads 34 cached layers like OFF; window 8,192 → 28,160; near-window 27,904+64 served 200 (TTFT 298.45 s, 6.397 GiB spilled); text identical.
  - [x] **P1c (32k config) — ONE BAR MISSES: 32k decode.** (P1b was cut off by the machine going down at 09:09 UTC, 3/5 boots, unused.) kvacc-P1c 11:39→13:48 UTC 2026-12-24, ABBA + warm boot, pins OFF 5/5 ON 20/20, text identical. ON vs OFF: 1k decode **−29.67 %**, 16k decode **−19.26 %**, cold TTFT −11.85 / −8.02 / +0.63 %, 16k warm HIT TTFT −24.03 %, 32k warm TTFT −63.47 % — but **32k decode +1.92 % cold (OFF 3.944/3.968, ON 4.045/4.018) and +1.52 % warm**, within-arm spread 0.6–0.7 %, order −0.002 → the bar "not slower than OFF beyond run-to-run noise" MISSES. The old P1 (build `5272341`) had −2.55 % there. OFF did not drift (3.957 → 3.956); ON did (3.856 → 4.032), with the same bytes, VRAM, spill reads and 4564 weight reads; only the weight-read rate fell 4.58/4.53 → 4.33/4.35 GB/s.
  - [x] Build A/B (kvacc-B1, 14:31→15:14 UTC): spill ON, 32k cold, fresh boots, OLD `5272341` vs NEW `a37a96f`, OLD,NEW,NEW,OLD, 119 MiB GPU in use before every boot → NEW decode **+1.01 %** (3.6145 → 3.651), TTFT +0.27 %, weight-read rate −0.6 %. So **T11a costs ~1 % of 32k decode**, cause not established; the other ~3.6 pp of the ON-32k drift is UNEXPLAINED. A fresh boot decodes 32k at 3.61 s/token vs 3.84–4.03 at the end of the P1 sequence, so box state matters at 32k.
  - [x] P3b (`PREFIX_COMPRESS=9`) — HOLDS: 16k warm HIT TTFT **−25.78 %**, wall −19.42 %, text identical (compression did not fire, as in P3).
  - [x] Bounded investigation (USER 2026-12-24). **Part 1, mechanism A/B** (kvacc-M1, fresh boots, 32k cold): NEW 3.613–3.655 (4 boots), OLD 3.612/3.617, EARLY (held at load, never released) 3.689/3.655, HUGE (`MADV_HUGEPAGE`, 518 MiB really huge) 3.653/3.654 → no mechanism, no fix; the late-pin hypothesis was false (OLD also pins after the cache fill). **Part 2, P1 repeat** (kvacc-P1d, `a37a96f`, 119 MiB GPU before every boot): 1k −28.86 %, 16k −18.94 %, **32k cold −1.20 %, 32k warm −1.58 %**, text identical. FINDING: a 32k ON boot's weight-read rate lands at ~4.55 or ~4.33 GB/s whatever the build (P1 4.58/4.53 → −2.55 %; P1c 4.33/4.35 → +1.92 %; P1d 4.55/4.33 → −1.20 %; OFF steady 6.06–6.14); P1c+P1d pooled 32k cold **+0.35 %**, warm **−0.03 %**; per-boot ON-32k spread 5 %; what sets the level is not established.
  - [x] **USER 2026-12-25: 32k bar counted as HELD** against the measured run-to-run noise ("Go with it" on the controller's recommendation: three runs −2.55 / +1.92 / −1.20 %, same-build pool +0.35 % cold / −0.03 % warm; 77/77 requests on 2026-12-24 completed, 0 errors / tracebacks / OOM). Kernel move (CVE-2026-64017, 6.17.0-35 → ≥7.0.0-28) recommended separately, user's call.
  - [x] Final whole-branch review (opus, `d4bcca1..2895156`, stability-first per the USER: "stable, don't crash mid way, correct, fast"), then ONE fix wave + one scoped re-review (incl. the `KV_SPILL` docs' "NOT measured" → measured acceptance numbers), then re-run suite + on-device gates; never merge or push without asking. — **DONE 2026-12-25**: Ready to merge — Yes, 0 Critical / 0 Important / 9 Minor; ONE fix wave fixed all 9 (`365993a` m1–m7 + m9: own prefix entry protected from the disk check and its file not double-charged, disk refusal worded as disk, RAM-cache clone submitted inside the lock, unregister rc checked, spill dir re-created once on ENOENT, CPU-load OFF line, unknown-rotational WARNING, invalid `KV_SPILL` refused at every batch width; `d91b289` m8 docs + measured numbers); scoped re-review (opus): m1–m9 ADDRESSED, no new Critical/Important. Controller at `d91b289`: full suite **5648 passed / 115 skipped / 0 failed** (449 s); on-device 1B 21 passed; dense 1B 8 (ppl 11.90) / 70B 8 (ppl 8.87, spill ON 20/80); fused-EXL3 Qwen 3 (ppl 5.98); MoE plans vs `main` `d4bcca1` MiniMax 133/133 identical, Qwen 88/88 identical (two alternating pairs; a first branch boot showed expert cache ceiling 11.42 vs 11.41, reproduced as boot noise: branch run 1 vs run 2 differ on that same line). 70B on-device spill file **21 passed** (3 h 09 m). Default config re-checked (P2c ABBA + P2cm mirrored): 1k decode −0.30 % / +1.08 %, order-balanced pool **+0.40 %**, bytes/token 9.8072 on all 8 boots, near-window served; P2c's 20 s TTFT spike hit BOTH arms in boots 3–4, did not reproduce in P2cm (TTFT +2.54 %) → environmental.
  - [bug] (kv-spill, final re-review, MY dispatch error) the `KV_SPILL` docs overclaim `PREFIX_COMPRESS=9`: `vaayu/server/config.py:354-359`, the README `KV_SPILL` row and `documentation/TUNING.md` §3d (~:121-124) present "−25.8 % at 16k" and "15.5 GiB/hour" as that knob's effect, but compression never fired in P3/P3b (evicted 0.00 GB) and 15.5 GiB/h was a 16k-only workload vs 21 GiB/h for P1's 1k+16k+32k mix. Fix: label 15.5 GiB/h as a 16k-only workload and say compression did not fire in the −25.8 % run (docs-only, 3 files). Surfaced to the USER at branch finish.
  - [bug] (kv-spill, final re-review, only when CUDA is already broken) after m4's failed `cudaHostUnregister`, `release_host` (`vaayu/kv_spill/io.py:643-649`) still sets `_host_held = False`, prints "host ring released", and calls `on_release`, so the RAM layer cache grows back beside a still-locked ring (one ring, 0.51 GiB on 70B/32k) until the next hold. Fix: on a failed unpin keep held and skip on_release.
  - [bug] (kv-spill, final re-review) m5's spill-dir re-creation (`vaayu/kv_spill/io.py:84-86`) prints nothing and does not re-run the load-time dir checks (tmpfs / rotational / free space); a vanished mount whose mount-point dir remains would spill onto the root fs unchecked. Fix: one notice + compare `st_dev` with the device seen at load.
  - [bug] (kv-spill, final re-review, no raising path found) `peek_spill_reuse` runs unguarded inside admission (`vaayu/vaayu_base.py:1742-1744`), unlike `peek_restore`/`lookup` which callers wrap so a prefix-cache failure never fails the generation. Only on the short-disk path. Fix: wrap like the others.
  - [bug] (kv-spill, test hygiene) `tests/test_kv_spill_io.py::test_sigkilled_child_leaves_no_spill_bytes` measures the whole `/` filesystem's usage, so it failed once in the fix wave's full suite while that agent wrote ~11 MB to the same disk; it passed 3/3 alone and in the controller's idle-disk suite. Fix: measure the spill dir's own bytes, or tolerate unrelated writes.
- [!] T11 acceptance A/B on Llama-70B (32k config + default config + PREFIX_COMPRESS=9 arms) vs spec §7.4 bars; ship or STOP — **MEASURED 2026-12-23, ONE BAR MISSED → NOT SHIPPED; BLOCKED on the USER's choice of fix / stop.** Through the real server, build `e82654c` (product = `5272341`), 28G scope, ABBA OFF,ON,ON,OFF (+ a discarded warm boot in P1), `KV_SPILL=False` vs `"auto"`, 64 greedy tokens, 38/38 requests 200, 0 tracebacks/OOM. **P1 `MAX_SEQ_LEN=32768`** (pins OFF 5 / ON 20): decode 1k 3.462→2.507 s/tok **−27.59 %**, 16k 3.987→3.233 **−18.91 %**, 32k 3.957→3.856 **−2.55 %**; cold TTFT 1k −11.33 %, 16k 177.9→163.1 s −8.33 %, 32k 358.4→355.4 s −0.82 %; warm HIT TTFT 1k −26.88 %, 16k 4.787→3.748 s −21.71 % (wall −18.87 %), 32k 11.59→4.53 s −60.90 %; spill written 9.754 GiB per boot = 21 GiB/hour. **P3 `PREFIX_COMPRESS=9`, 16k:** warm HIT TTFT 5.516→4.145 s −24.85 %, wall −18.91 % (compression did NOT fire: the pool evicted 0.00 GB, one session). Greedy text identical across every boot (the server exposes no ids; ids+logits bitwise = T10). **P2 default config (`MAX_SEQ_LEN` unset): pins 20 = 20, window 8,192 → 28,160, a 27,968-token request served (200, no OOM) — but ~1k decode 2.444 → 2.477 s/tok, +1.36 % SLOWER: BAR MISSED.** Cause in bytes: the spill host ring (0.47 GB, sized for the full window, allocated at load, idle at 1k: 0 B spilled) is charged against the RAM layer cache budget per spec §4/§6.2, so the cache pre-populates 33 layers instead of 34 → 9.8072 → 10.1844 GB read per token (+0.3772 = exactly one more streamed layer), identical in both boots of each arm. Spec §8 kill condition #4 (default window costs short-context decode) HIT, via a lost RAM-cached layer, not a lost pin. Options (the USER picks): stop; a lazy ring (allocate at the first spill, take it from the layer cache then, give it back after; ~6 h on-device re-validation); spill only with `MAX_SEQ_LEN` set (reopens a closed decision); accept +1.36 %. Run dirs `docs/2026-12-23-kv-spill-acceptance/boots/P{1,2,3}-*`; RESULTS `docs/2026-12-23-KV-SPILL-ACCEPTANCE-RESULTS.md`. §8 reach: knob `KV_SPILL="auto"`/`KV_SPILL_DIR` (config.py:354/359); plumbed (app.py:929-930); reachable at N=1 defaults (P2 ran ON at the default config); unreachable for MoE, `MAX_BATCH_SIZE>1`, a weighted drafter, `ENABLE_KV_PERSIST`, `PREFILL_CHUNK_SIZE=0`, non-CUDA, and models that pin every layer.

**THE INVESTIGATION IS ALREADY WRITTEN — read it FIRST and do not redo it:** `MFlashKV.md` at the repo
root (273 lines, decision as of 2026-12-10, grandfathered under CLAUDE.md §7). It carries the transport
contract, the backend matrix, the VRAM arithmetic, what has already been verified, a five-stage Linux
runbook and the shipping decision. Its own verdict: **no Vaayu run in that investigation demonstrated
extra resident weights, a working GPU-to-SSD path, or any speedup.** Local checkout
`Intregrations/MFlashKV` (gitignored, spelling is upstream's), pinned upstream
`3bcbf26cca40efcdc13659608851bdfb58d89649`.

**THE USER'S PLAN, recorded 2026-12-21:** store KV at **BF16** rather than compressed, "because we have
more space now" on SSD, and measure with and without. **That is sound for the ACTIVE cache this row is
about, and it is a DIFFERENT CACHE from the parked 9-bit question below** — `MFlashKV.md:53` and `:58`
make the split: active KV, parked prefix pool and weight caches have different owners, and moving parked
files "does not reduce the active-KV reservation used for weight pinning".

**TWO HARD FACTS MEASURED ON THIS BOX 2026-12-21, before any planning:**
1. **ONE NVMe controller exists** — `/dev/nvme0` with `nvme0n1p1` + `p2`, nothing else (`ls /dev/nvme*`).
   `MFlashKV.md:164` is this repo's own STOP RULE: the target takes the WHOLE controller exclusively, the
   normal Linux driver loses ALL namespaces on it during takeover, "a second partition on the checkpoint
   SSD provides no isolation", and if the only controller serves the OS or live model files, **record
   local hardware test blocked and stop this path.** That is this box. **So step 1 of the feature is a
   second, disposable NVMe device, ahead of any design work.**
2. **The GPU PASSES the capability check** — `nvidia-smi --query-gpu=compute_cap` reports **12.0** on the
   RTX 5060 Ti, against both CUDA paths' `major >= 9`. The "SM 8.9" in the historical note is WRONG;
   `MFlashKV.md:162`'s instruction to settle it with a live query was right. Hardware is not the blocker;
   the single controller is.

**THE NUMBER THAT DECIDES IT, and both inputs are already ours.** `MFlashKV.md:81`: at 32,768 positions
one layer holds **128 MiB**, and eight layers held only on SSD need **1 GiB of historical reads per
single-token forward** for exact full attention. Against CLAUDE.md §5's measured drive — **~7.1 GB/s at
2 readers, FALLING to ~5.15 at 8** — that is roughly **140-200 ms added per token** before contention
with weight streaming. MiniMax's measured token is ~493 ms, so it is a large fraction of it; on the fast
dense paths it would dominate. **ARITHMETIC, NOT A MEASUREMENT** — stated as such — and it is the same
conclusion `MFlashKV.md:226` reaches, which is why `:3` picks streamed dense Llama-3.3-70B as the first
experiment: the per-token budget there is largest. **An exact CPU-backed offload control is the arm that
isolates what MFlashKV itself contributes.**

**WHAT IT MUST NOT BE READ AS:** a capacity win alone is not the requested outcome. `MFlashKV.md:257`:
if the only gain is lower host RAM, a lower planner line, or a shorter supported context, **the
weight-residency benefit remains unproven.**

**TWO LIVE ROWS IT TOUCHES, so neither is re-derived mid-build:**
- `[bug] SIGNAL-STOP-IGNORED`'s tripwire becomes relevant again. D3 ruled out "uninterruptible native
  call" AGAINST EVIDENCE on the current I/O path; a GPU-issued NVMe wait is exactly that shape. A stop
  over 10 s with no long prefill in flight re-opens that row.
- `todo-backlog.md`'s parked `[bug] HARD-HANG / CVE-2026-64017`. Canary after any long run:
  `journalctl -b -k | grep blk_mq_submit_bio` must stay empty.

**PARKED, DELIBERATELY, AT THE USER'S INSTRUCTION 2026-12-21 — do NOT fold it into this row and do NOT
act on it now: the 9-bit prefix-pool question.** Today's T6 side-measurement showed that at
`temperature: 0` the delivered answer depends on prefix COVERAGE (nonce triples, `warm1 == warm2`
byte-identical, `cold != warm`, first divergence char 117 / char **30** of a 200-token reply), on a stock
configuration with `DECODE_TOP_K` off, speculation inactive, batching off and 0 evictions. Two candidate
mechanisms are UNDISTINGUISHED: (a) the pooled-KV 9-bit pack — `/health` reports `compress=9b` with one
pack per request while `config.py` ships `PREFIX_COMPRESS = None`, so `None` resolves to 9 bits; (b) a
numerical residue from the cached head positions being computed at a different GEMM row count, which
`sdpa_prefix_hit_bug` in repo memory records as investigated and NOT a defect. **One source read decides
it: does a prefix HIT hand the model dequantised 9-bit K/V or exact bf16?** Consequences if it is (a):
`DECODE_TOP_K`'s comment asserts "**every other default preserves the model's output exactly**", which
would then be FALSE, and `PREFIX_COMPRESS`'s comment documents capacity only, no output cost, against
CLAUDE.md §8's rule. Either way the knob owes one line and `None`'s resolved value should be stated.
**The USER ruled: leave this row alone for now; if MFlashKV does not work out, come back to it.** It also
matters to MFlashKV's OWN acceptance design — `MFlashKV.md:248` already warns that comparing different
prefill shapes "can confound BF16 rounding", and this is that confound, sized: it is not a last-bit
nuisance, it rewrites the answer from character 30. Knowing the baseline's behaviour is what lets a
future session tell "the SSD backend changed the answer" from "prefix reuse always changes the answer".

## ARCHIVE — rows closed 2026-12-22 (moved from `todo.md`)

### `[x] QWEN36-PREFILL-REREAD` — full text as it stood when closed 2026-12-22 (built and accepted on branch `moe-prefill-ram-cache`; merged to `main` 2026-12-22 by fast-forward to `3e932a5`)

## [~] QWEN36-PREFILL-REREAD — Qwen3.6-35B (fused-EXL3) re-reads EVERY expert (24.44 GB) from NVMe on each prefill of >= 64 new tokens, whatever the RAM expert tier holds; and its multi-turn follow-ups never hit the prefix cache. **ROOT-CAUSED 2026-12-22, investigation only, no code changed.** Repro `docs/2026-12-22-qwen36-prefill-reread/` (boot `BASE`), detail `docs/2026-12-22-QWEN36-PREFILL-REREAD-RESULTS.md`.
- **WORK ORDER #1 (USER 2026-12-22).** Scope is NOT Qwen-only: rule 1 lives in `_dispatch_expert_misses` (`moe_patch.py:2899`), shared by module-list (`:1880`, `:2071`), fused (`:2370`, `:2518`) and fused-EXL3 (`:3281`); the whole-layer forward (`:2187`) has its own path and needs its own check; the stager is fused-EXL3 only. The build must cover all of them, plus sub-64-token prompts (16 reserved staging slabs, not cache slabs). Open: whether ANY geometry gate is needed (free-space-only zero-copy admission may be safe everywhere — must be MEASURED on MiniMax), and the multi-chunk gap. Full brief: `docs/2026-12-22-NEXT-THREE-WORK-ORDER.md` item 1.
- **What 24.44 GB is:** 40 layers x 256 experts x 2.386 MB = 24.43 GB = the WHOLE expert set (2.386 MB = 10.74e9 B / 4,501 experts, measured).
- **Measured (real server, user's config_local, `main` `93bec26`):** prompts of 333 / 344 / 567 tokens and an IDENTICAL 333-token prompt repeated each read **24.44 GB** on the first forward with RAM-tier lookups `0 hit / 0 miss`; TTFT flat **3.84 s** at 333 and 567 tokens (24.44 GB / 3.8 s = 6.4 GB/s, disk-bound). Below the gate (61-token prompts, MFlashKV oracle boots): **4.94 GB re-read on every request** for the same prompt; RAM-tier usage after a 10.74 GB cold prefill = **0.00 GB**.
- **The RAM is already paid for:** the slab arena is allocated and pinned at load (9,064-9,878 slots = 21.69-23.63 GB = 88.5-96.5 % of all experts, boot-dependent), but steady state uses about half (7.5-10.9 GB).
- **Root cause (two rules from the experts >> RAM era):** (1) prefill never inserts into the RAM expert cache — `vaayu/moe_patch.py:2997-2999` ("transient load, never cached"), also `:2765`, `vaayu_base.py:6938-6940`; (2) the prefill stager reads every expert of every layer from NVMe without asking the cache, and the consumer prefers the staged copy — `vaayu_base.py:5438` (`for _e, _m in _metas_by_e.items()`), `moe_patch.py:2960-2962`; it starts at `seq_len * top_k >= 2 * num_experts` (`vaayu_base.py:1343`) = **64 tokens** here, so a prefix-HIT suffix triggers it too.
- **Second finding — prefix MISS on every normal follow-up (MOVED to its own row `[ ] HYBRID-PREFIX-MISS`, work order #3):** Qwen3.6's generation prompt ends in `<think>\n`, but its template re-renders an assistant turn WITHOUT the think block, so the stored entry (prompt + generated) is never wholly consumed; a recurrent entry is served only by a whole-entry match (`vaayu/prefix_cache.py:114-125`). Measured: r3 `MISS ... prompt_len=567 — full prefill` with r1's entry stored (budget 1.85 GB). **Corrects the 2026-11 backlog note** ("NO HIT EVER OCCURS ... Nothing is stored"), which blamed only a 0.65 GB pool budget. NOT verified: the `recurrent_partial` counter for r3.
- **Consequence:** on Qwen3.6 every agent turn re-prefills the whole context AND re-reads 24.44 GB.
- **Fix direction (NOT built, NOT measured):** model-agnostic — when `_moe_geometry` says the expert set mostly fits the arena, the stager reads only uncached experts and prefill admits into FREE slots only (never evicts: a 10,240-expert layer-order sweep through ~9,000-9,900 LRU slots would thrash, memory `oracle_arm_and_lru_threshold`). MiniMax (experts >> RAM) keeps today's behaviour under the same rule. **ESTIMATE:** disk per prefill 24.44 -> ~0.9-2.8 GB; TTFT on a >= 64-token request 3.84 -> ~1.3-2.1 s (floor = 24.44 GB H2D at the measured 19.5 GB/s = 1.25 s, plus kernels). The prefix-miss half needs its own design. **Next step: an oracle arm to price it before any build** (user's call).
- **§8:** both would sit on the default server path (prefix cache ON, stager automatic, N=1) — reachable with no knob if built.
- **ORACLE MEASURED 2026-12-22 (same day), the fix direction PAYS and is BIT-IDENTICAL.** ABBA OFF1/ON1/ON2/OFF2 on the real server (monkeypatch only, `oracle_launcher.py`): stager skips cached experts + adopts its slabs into the RAM tier only when nothing is evicted. **Steady ~360-token prefill TTFT 3.869 -> 1.407 s (−63.6 %, 2.75x)**, disk per prefill 24.44 -> ~3.1-3.7 GB, near the 1.25 s H2D floor; first (filling) request −4.5 %; **1,807-token (4-chunk) prompt only 4.609 -> 3.585 s (−22.2 %)** — GPU-side, disk 0.0 s, cause NOT established (candidate: chunk-major retention capped by the expert VRAM tier budget, `moe_patch.py:3434-3447`, overflow re-uploads per chunk). **Decode 60.7 -> 55.2 ms/token (−9 %)**, RAM hit rate 88.8 -> 95.8 %. **Last-position logits sha1 equal on all 218 forwards** in every pair incl. the null OFF1/OFF2; all texts identical. RSS +0.21 GB (arena pre-allocated). Arms repeat within ±0.03 s. Stager path only (>= 64 new tokens). Detail: RESULTS doc §7. **Next (user's call):** design + build the real change (model-agnostic gate on `_moe_geometry` vs arena; MiniMax must keep today's behaviour), and/or investigate the multi-chunk gap and the prefix-miss half.
- **DESIGN SESSION 2026-12-22 — BOTH OPEN QUESTIONS SETTLED BY MEASUREMENT** (monkeypatch probes, real server, 28G scope, FOREGROUND, `main` `a36c893` = product code of `93bec26`; probes + detail `docs/2026-12-22-prefill-ram-cache/` `RESULTS.md`):
  - **Q1 — NO GEOMETRY GATE NEEDED.** MiniMax-M2.7 with free-space-only, zero-copy, never-evicting admission in `_dispatch_expert_misses`' prefill branch: two mirrored blocks (ABBA `MOFF1,MON1,MON2,MOFF2` + BAAB `MON3,MOFF3,MOFF4,MON4`), 5 prompts each (R1 = first request after boot, 1,778 tok; 64 decode tokens). **Last-position logits sha1 equal on all 265 forwards in every pair**, incl. the nulls and across blocks. **Pooled 8 arms: TTFT 22.129 -> 22.131 s (+0.01 %), decode 0.9955 -> 0.9964 tok/s (+0.08 %).** The single ABBA block read +0.24 % / −0.27 %, the mirrored block −0.22 % / +0.44 %: a middle-position effect, not the code. Admission filled the whole cache once (992 = 62 layers x 16 cap) during R1's prefill, then declined every time (66,157-66,165 no room, 0 no free slab).
  - **Q2 — the multi-chunk gap is NOT a re-read or re-upload; the retention-cap candidate is REFUTED.** Qwen3.6, boots QA (counts), QB (+ synced per-MoE-call timing), QC (`PREFILL_CHUNK_SIZE=2048`): tier budget at prefill **9.37 GB**, tier FULL, serving ~49 % of routed experts with no upload; max chunk-major retention per layer **0.27-0.37 GB**, never near the cap; chunk calls #2-#4 upload only newly routed experts (696 / 332 / 37). Calls #2-#4 still cost **550-710 ms of MoE time each** (~80 us per routed-expert visit). One chunk vs four on the same prompt: L1 2.756 vs 3.725 s, C4 (2,035 tok) 3.010 vs 4.036 s -> **~1.0 s is chunk count, ~1.3 s is token-proportional.** Moved to its own row `[ ] MOE-PREFILL-PER-CHUNK-COST` (outside work order #1).
  - Side numbers (ON arms, Qwen3.6): steady ~360-token TTFT 1.43-1.45 s; residual disk per prefill 3.4-3.9 GB, set by the per-layer cap (223 of 256 -> >= 33 uncached/layer); stager pageable fallbacks 1,086-1,397 per boot; sub-64-token repeat (G1again, 28 tok) reads 0.29-0.30 GB with admission ON (no OFF arm for it this session).
  - **APPROACH PICKED BY THE USER (2026-12-22): A, "build it that way with the stager reserve".** One rule for every per-expert MoE forward: during a prefill pass an expert read into an arena slab is ADOPTED by the RAM cache iff, atomically under the cache lock, the key is absent, `usage + reservations + slab <= budget` and the layer is under `max_per_layer` — zero copy, NEVER evicts, no geometry gate, no knob; else today's path byte for byte. Applied in `_dispatch_expert_misses`' prefill branch (module-list, fused non-EXL3, fused-EXL3 below the 64-token gate, routed whole-layer) and in the fused-EXL3 stager (skip `has()` experts; offer each staged slab to the cache at release). **Stager reserve** withheld from the cache budget at load when the stager can run: `R = (depth+1) x max(0, E - floor(B/N))` slabs (Qwen3.6: 105 slabs = 0.25 GB = 1.2 %; MiniMax 0). Whole-layer fallback mode caches nothing in either phase -> unchanged. No arena (CPU) -> unchanged.
  - **DESIGN DOC APPROVED (user, 2026-12-22):** `docs/superpowers/specs/2026-12-22-moe-prefill-ram-cache-design.md` (acceptance: Qwen3.6 steady ~360-token TTFT >= 60 % faster than `main`, decode code effect <= +1 %, sha1 equal every forward incl. null; MiniMax ABBA+BAAB sha1 equal, pooled TTFT/decode within ±0.5 %; full suite + fused-EXL3 gate + dense gate both Llamas + prefix-HIT bitwise gate). **Plan written:** `docs/superpowers/plans/2026-12-22-moe-prefill-ram-cache.md`. Two planning calls added to the spec: the lock-free room check also counts the per-layer cap (MiniMax's cap binds before its budget, 992 vs ~1,026 slabs, so a budget-only check would pin + lock every MiniMax miss -- unmeasured by Q1); R clamped so the cache never drops below one decode step's working set. Finding: the first fill is uneven BY CONSTRUCTION (`max_per_layer` 223 is sized on `expert_bytes`, the cache charges `slab_bytes`: 223 x 40 = 8,920 > 8,855 slabs, so layer 39 gets what is left) -- so stager `pageable` ~0 is NOT the acceptance expectation; the stager line logs per-layer residency min/max to explain it. **USER DECISION 2026-12-22: build as approved and MEASURE FIRST** -- no even per-layer prefill cap now; if acceptance shows the reserve does not cut stager `pageable` (read against the logged residency min/max), file the even cap (`floor(budget_slabs / N)` per layer during prefill: 218 on Qwen3.6, 16 = today's cap on MiniMax) as its own item with those numbers. **Build in a fresh session** (subagent-driven, user's standing preference):
    - [x] T0 branch `moe-prefill-ram-cache` + suite floor (collected count, `0 failed`) -- **DONE 2026-12-22:** branch from `main` `82ddccf` (worktree `.claude/worktrees/moe-prefill-ram-cache`; `git diff --stat a36c893 HEAD -- vaayu/` empty). Floor, controller-run FOREGROUND-equivalent on the branch: collect-only **5046**; `pytest -q -x --ignore=vaayu_rust` = **4952 passed, 94 skipped, 0 failed** in 420.72 s -- equal to the CURRENT floor line.
    - [x] T1 `ExpertRAMCache` non-evicting admission primitive (`has_room` / `reserve_room` / `adopt_reserved` / `cancel_reservation` / `try_adopt`), tests over 3 geometries x 2 cache modes -- **DONE 2026-12-22 (`05d5dbe`):** 5 methods + `_insert_adopted`; `put_slab`/`acquire_slab`/eviction untouched; `tests/test_expert_cache_admission.py` **42 passed** (re-run by the controller); task review clean (3 Minor parked: duplicated room check in `reserve_room`/`try_adopt`, per-key double reservation handled by adopt's False, cap-vs-budget concurrency case).
    - [x] T2 `_dispatch_expert_misses` prefill admission (`_admit_prefill_expert`) on all 4 per-expert forwards; update the 3 arena old-rule tests; whole-layer fallback pinned unchanged -- **DONE 2026-12-22 (`f3e3198` + `0ad3b5a`):** `_admit_prefill_expert` + `_admit = arena and prefill and has_room(layer)` once per visit, misses pinned only when admitting, decode branch untouched; new `tests/test_prefill_admission_dispatch.py` **89 passed** (controller re-run; 4 forward builders, geometry axis Qwen3-Next/MiniMax/Qwen3.6-like on module-list + routed, mutants killed); 10 old-rule tests renamed + split into full-cache / free-room cases, none deleted (4 named + 4 `test_fused_nonexl3_chunk_retention.py` + 2 `test_modulelist_async_h2d.py`); implementer full suite 5055 passed / 94 skipped / 0 failed (controller re-runs at T6). Review: 1 Important (spec §8 geometry axis) fixed in round 1; 6 Minor parked for the final review / T5.
    - [x] T3 fused-EXL3 stager skips `has()` experts + `try_adopt` at the staged-slab release; abort never adopts -- **DONE 2026-12-22 (`d44e25d`):** worker drops `has()` experts and counts `skipped_cached/staged/pageable/resident_min/max` into `_stage_counts`; release site `try_adopt`s each staged slab after the stream sync, releases only declined ones; abort + teardown unchanged (never adopt). `tests/test_prefill_stager_adopt.py` 19 new; controller re-ran the 4 stager files: **33 passed**. Implementer full suite 5110 / 94 / 0. Review clean, 8 Minor parked (2 handed to T5: decline counter mixes release-site declines; overlap trace `n_experts` counts the layer total).
    - [x] T4 `stager_reserve_slabs` (Qwen3.6 = 105, MiniMax 0, working-set clamp) + load wiring + load line -- **DONE 2026-12-22 (`fce7345`):** pure `stager_reserve_slabs(*, stager_capable, budget_bytes, slab_bytes, geometry)` = `(depth+1) * max(0, E - B//N)` clamped to `max(0, B - ceil(working_set/slab))`; wired inside the arena block from the pre-reserve budget, arena size unchanged, load line `Prefill stager reserve: ...` when R > 0, R added to the DISABLED warning. `tests/test_stager_reserve.py` 14 new (Qwen3.6 sizing = **105**, 3 geometries); controller re-ran the step-4 files: **97 passed**. Implementer full suite 5124 / 94 / 0. Review clean, 4 Minor parked. Load print first exercised on device (T7).
    - [x] T5 telemetry (stager line, admission line) + `log_reference.md` + `moe_expert_aware_streaming.md` -- **DONE 2026-12-22 (`b19f3e5`):** `[Vaayu-MoE] prefill stager: skipped_cached= staged= pageable= adopted= resident/layer min= max=` printed in the stager teardown only when the stager ran; `[Vaayu-MoE] prefill RAM admission: admitted= declined= cache=used/budgetGB` next to the token summary on prefill + arena forwards only (`declined` = locked refusals only, by ruling; lock-free `has_room` skips uncounted); token summary format untouched; `orphan_slab` text names both pinning callers; old-rule flag comment rewritten; `documentation/log_reference.md` "MoE prefill lines" + `moe_expert_aware_streaming.md` rule sentence and rows. Test `test_admission_counters_move_only_in_prefill` (4 cases) re-run by controller: pass. Review clean, 3 Minor parked.
    - [x] T6 gates: full suite, fused-EXL3 gate, dense gate both Llamas, prefix-HIT bitwise gate -- **DONE 2026-12-22 at `3c9eb71`, all controller-run:** suite **5222 collected, 5128 passed, 94 skipped, 0 failed** (401.69 s; = floor 4952 + 176 new); fused-EXL3 gate (Qwen3.6, 29G scope, FOREGROUND) **3 passed, ppl 5.98**, its load printed `Prefill stager reserve: 78 x 2.4MB slabs` (gate budget 21.82 GB: 3 x (256 - 230)), second prefill `skipped_cached=9123 staged=1036 pageable=81 adopted=0 resident/layer min=114 max=231`; dense gate Llama-3.2-1B **8 passed, ppl 11.90** (6.4 s), Llama-3.3-70B **8 passed, ppl 8.87** (170.6 s) -- 8 not 6: `main` collects 8 too, file untouched on the branch, so the "6" in the plan/gates table is a stale count; prefix-HIT bitwise gate **4 passed**. Every run imported `vaayu` from the worktree.
    - [x] T7 on-device acceptance: Qwen3.6 ABBA (>= 60 % steady TTFT, sha1 equal incl. null, decode <= +1 %), MiniMax ABBA+BAAB (sha1 equal, pooled ±0.5 %); harness copy takes `--repo`, config_local md5 checked in both trees -- **PASSED 2026-12-22, every criterion** (boots `docs/2026-12-22-prefill-ram-cache/accept/boots/`; `main` = detached worktree at `82ddccf`, branch = product code `3c9eb71`; config_local md5 `26ea0f4d` equal in all 3 copies; every `launcher.out` shows `vaayu.__file__` under its own tree). **Qwen3.6 ABBA** (q1_main, q2_branch, q3_branch, q4_main): last-position logits sha1 equal on **306/306** outer forwards for all 4 cross pairs and both nulls, 14/14 texts identical; steady P2-P5 TTFT **3.880 -> 1.409 s (-63.68 %)**, bar >= 60 %; first-forward read on steady prompts **24.44 -> 3.15 / 3.20 GB** (bar <= 4); G1again read **1.35 -> 0.31 / 0.32 GB**; decode **60.18 -> 56.49 ms/token (-6.14 %)**, bar <= +1 %. Decode is measured as (wall_s - ttft_s) / (tokens - 1), the oracle's metric (it reproduces 60.74 -> 55.28). `requests.jsonl` `decode_tok_s` is (tokens - 1) / wall_s (`engine.py:673`), so it INCLUDES prefill and is not a decode metric; load log `Prefill stager reserve: 93 x` / `96 x` = 3 x (256 - B//N) with B//N 225 / 224 printed in the same line (the plan's 105 used B = 8,855 from an earlier boot; B follows free RAM at load); stager `pageable` **745 / 620 per boot** (P1 86 / 67, then 12-109 per prefill, resident/layer min rising 111 -> 187, max 227 = cap) against **1,376** for the design probe QA on the same prompt set (QB 1,397, QC 1,086), a **46-55 % cut**. Step 6: the reserve DOES cut pageable, so per the user's measure-first decision NO even-cap item is filed. The rest is explained: the reserve is sized at B//N residents per layer, and layers below that miss more. Admission: warm 1,912, P1 6,828 / 6,805, then the cache is full (21.34 / 21.29 GB) and admits 0. Peak RSS is flat (25.78 / 25.75 vs 25.87 / 25.56 GB). **MiniMax ABBA + BAAB** (m1_main, m2_branch, m3_branch, m4_main | m5_branch, m6_main, m7_main, m8_branch): sha1 equal on **265/265** forwards, every boot against m1 (so every pair, nulls and cross-block included), 5/5 texts; pooled 8-arm TTFT **22.086 -> 22.080 s (-0.03 %)**, decode **521.65 -> 522.67 ms/token (+0.20 %)** (design metric decode_tok_s -0.08 %), bar +/-0.5 %; per block TTFT +0.35 % ABBA / -0.40 % BAAB, i.e. the position effect (middle minus ends +0.38 %), not the code; no `Prefill stager reserve` line in any of the 8 load logs; admission `admitted=992` (62 x 16 per-layer cap) in R1, then `admitted=0` for R2-R5 in all 4 branch boots; peak RSS 15.22 GB in every boot.
    - [x] T8 BUILD-RESULTS + close row + §8 answers -- **DONE 2026-12-22:** `docs/2026-12-22-prefill-ram-cache/BUILD-RESULTS.md` written; final whole-branch review (opus) 0 Critical / 0 Important / 7 Minor, one fix wave (`1493cf8` docs + comment + trace print, `6202f85` +12 tests), scoped re-review clean; suite at `6202f85` **5234 collected, 5140 passed, 94 skipped, 0 failed** (controller-run); row closed, full text archived.

## ARCHIVE — rows closed 2026-12-21 (moved from `todo.md`)

### `[x] NON-STREAMING-SILENCE` — full text as it stood when closed 2026-12-21

## [ ] NON-STREAMING-SILENCE — **Rudra's real traffic is 92 % `stream: false` (65 of 71 rows), so Vaayu's SSE chunk heartbeat is INERT on it BY CONSTRUCTION and such a request is wire-silent for its whole wall time. Worst MEASURED: 805.5 s — 13 min 25 s on one request. FILED 2026-12-21, MEASURE-ONLY, no Vaayu code written.** Deliberately **NOT a `[bug]`**: the server is correct — a non-streaming response is ONE JSON body and cannot carry a keepalive — and the lever is Rudra's. Same precedent as the closed `RUDRA-WINDOW-OVERSHOOT-33381`

**WHERE THE NUMBERS COME FROM, and they were already on disk** (nothing was run for this row):
`logs/run-2026-12-20T14-36-16Z` — the LIVE `vaayu.service` boot, pid **283021**, started
**2026-12-20 20:06:13 IST** in `system.slice/vaayu.service` with `MemoryMax=30064771072` (28 GiB),
MiniMax-M2.7 EXL3, `max_seq_len` 32768, `flash_attention_2`, `PREFIX_COMPRESS=9`, `PREFIX_SESSIONS=3`,
`env.json` commit `c9c11d5` — and `git diff c9c11d5..6fe4e4c` touches `todo.md`/`todo-backlog.md` ONLY, so
that boot's engine code IS `main`. It carries D7's stage-B unitbox run plus the 2026-12-21 probe rows.

**THE SPLIT.** 71 rows: **65 `stream: false`, 6 `stream: true`** — and **4 of those 6 are the 2026-12-21
refusal probes**, so **Rudra made exactly TWO streamed requests in 18 hours**.

**THE SILENCE, over the 65 non-streaming rows** (`wall_s`, which for a non-streaming row IS the silent
window — first byte of the response is the last): **median 66.6 s, p90 254.2 s, max 805.5 s**; **36 rows
over 60 s, 6 over 300 s, 3 over 600 s**. The five worst, each one request:

| wall_s | session | prompt_tokens | ttft_s | tokens | finish |
|---|---|---|---|---|---|
| **805.5** | `7dc786d2e23c-architect` | 2,563 | 31.6 | 1,500 | stop |
| 626.1 | `7dc786d2e23c-clarify` | 1,723 | 27.7 | 1,164 | stop |
| 601.4 | `7dc786d2e23c-t1-a1-1` | 6,193 | 55.6 | 1,054 | stop |
| 486.5 | `5c2f61157ef7-architect` | 1,863 | 27.6 | 889 | stop |
| 471.9 | `7dc786d2e23c-t1-tester` | 8,606 | 25.8 | 850 | stop |

The wall is DECODE, not prefill — 805.5 s on 1,500 tokens after a 31.6 s TTFT is **0.516 s/token**, i.e.
MiniMax's measured decode floor, not a defect. **The long PROMPTS are non-streaming too** (ptok 24,850
ttft 38.67 wall 58.2; ptok 22,161 ttft 137.15 wall 215.57), so the silence is not confined to one role.

**WHAT IT COST IN THIS RUN: NOTHING, and that is stated first so the row is not read as a live failure.**
Zero rows cancelled, zero `abandoned_queued`, zero errors but the four deliberate probes; the 805.5 s
request served `finish: stop` with all 1,500 tokens. Rudra tolerated it.

**WHY IT IS FILED ANYWAY.** This is the exact mechanism behind the perceived-death reports in repo memory
(`rudra_perceived_death_stream_false`: `stream:false` uncapped -> **369-602 s** silent answers, read as
"vaayu keeps dying"). **805.5 s is 1.34x the worst of those**, measured on today's engine. And the ledger
under-counted it: `[bug] RUDRA-RUN-TELEMETRY`'s third bullet says *"Rudra still has at least one
non-streaming call path"* — it is the DOMINANT mode, 65 of 71.

**CLAUDE.md §8 reach — Vaayu has NO wire lever, said plainly rather than engineered around.** A
non-streaming response is a single JSON body; there is nowhere to put a keepalive without breaking it.
So the options are: **(a) HAND BACK** — Rudra sets `stream: true` on the architect / clarify / tester /
`t1-a1-*` paths; **zero Vaayu code**, and the heartbeat already shipped (2026-11-23) covers it the moment
they do. **(b) A VAAYU-SIDE ADVISORY** — advertise a recommended streaming mode beside the existing
batching hint, or WARN at admission when a request's predicted wall exceeds the keepalive horizon; small,
reaches the server, but it needs the knob question answered (§8.1) and warns an operator who is not the
one choosing `stream`. **(c) CLOSE as Rudra's**, recording the numbers here and nothing else.
**No option is chosen — that is the USER's call and it is what this row is waiting on.**

**HOW IT WOULD BE REFUTED (one measurement, Rudra-side):** read Rudra's non-streaming read timeout. If it
sits comfortably above ~900 s, this costs a user nothing today and the row closes with (c). Their
inter-chunk timeout (600 s in the measured runs, 300 s default, `src/rudra/config/schema.py`) does **NOT**
govern here — there are no chunks on a non-streaming call.

**IT ALSO BOUNDS `[~] SSE-PREFILL-HEARTBEAT`'s pending acceptance:** see that row.

### `[x] STREAMING-ADVERT` — full text as it stood when closed 2026-12-21

## [~] STREAMING-ADVERT — advertise the derived streaming recommendation on both surfaces, and make Rudra's IN-GRAPH calls stream. **DESIGN APPROVED by the USER 2026-12-21.** The chosen answer to `[ ] NON-STREAMING-SILENCE`, and the first item through a deliberate policy change: **an engine fact the client needs arrives as ADVERT DATA, not as a handoff document** (user's instruction, 2026-12-21 — three numbers have already been hardcoded Rudra-side from past handoffs: `DEFAULT_OUTPUT_RESERVE = 1024` at `summary_cutoff.py:90`, `timeout: 300` / `test_timeout: 600` at `config/schema.py:409`/`:433`)

**DESIGN (self-contained, written to be built COLD in a fresh session):**
`docs/superpowers/specs/2026-12-21-streaming-advert-and-rudra-stream-design.md`, written at Vaayu `7996649`
/ Rudra `e8e3221`. **`docs/` is gitignored (§7), so this row carries the load-bearing facts.**

**WHAT THE CHANNEL ALREADY IS, so nobody rebuilds it:** Vaayu publishes `batching: {helps,
recommended_client_concurrency, reason}` — already a CLIENT-POLICY field — via `batching_hint_payload`
(`app.py:627-643`) on `/v1/models` (`:1049`) and as `batching_hint` on `/health` (`:1018`); Rudra
consumes it generically in `src/rudra/llm/batching.py` (one startup probe, ordered defensive key paths,
a `*_source` tag so a wrong path is falsifiable from `meta.json`, serial fallback on every failure
class). **This work extends that channel. It does not invent one.**

**THE PREMISE THAT MUST BE SETTLED FIRST, and it contradicts Rudra's own documented model.** Rudra says
an in-graph `.invoke` streams for free, inheriting the graph run manager's streaming handler
(`src/rudra/llm/stream.py:1-29`), and streams the out-of-graph calls explicitly because they inherit none
(`stream_out_of_graph: bool = True`, `schema.py:177`). **Vaayu's wire refutes the first half:** in
`logs/run-2026-12-20T14-36-16Z` the only TWO streamed requests came from the BARE run-id sessions
(`5c2f61157ef7`, `7dc786d2e23c`) — the out-of-graph calls, working as designed — while **every
role-suffixed session (`-architect`, `-clarify`, `-review`, `-t1-tester`, `-t1-a1-1`) arrived
`stream: false`**, including the 43 ordinary `tool_calls` turns. Cause NOT established; three candidates
in the doc §5. **`stream_tokens: bool = False` (`schema.py:127`) is the suspect**, set by `--stream`
(`cli.py:1482`) and resolved at **TWO** sites, `cli.py:1587` AND `cli.py:1801`; its own comment prices the
risk — "unmeasured against D6's 32B floor" (`schema.py:121-126`).
**CORRECTION recorded so it is not re-derived: there is NO per-path `stream` argument in Rudra at all.**
An earlier description in this session ("flip `stream: true` on the architect / clarify / tester paths")
was inferred from Vaayu's session ids, never read from Rudra's source, and is WRONG.

**VAAYU HALF — specified, small, no forward touched.** One `streaming` block on BOTH surfaces, modelled
line-for-line on `batching_hint_payload` (total, never raises, stable key set — `/health` is the support
artifact users mail in): `keepalive_s` = the live `sse_keepalive_s` (`config.py:134` = 10; dataclass
`app.py:154`; plumbed `__main__.py:55`; consumed `app.py:1207`), `recommended` = true exactly when
`keepalive_s > 0` (0 means keepalive OFF, `app.py:1479-1498`), and a derived `reason` naming that a
non-streaming response is one JSON body and cannot carry a heartbeat. **DELIBERATELY EXCLUDED: the
engine's measured pace** — a client-visible latency promise is a second decision with its own evidence
bar. **§8, answered not assumed: (1) NO KNOB** — it reports configuration that already has one
(`SSE_KEEPALIVE_S`); **(2)** nothing new to plumb; **(3)** reachable at N=1, both surfaces are
unconditional GETs; **(4)** nothing banked IF Rudra's consumer lands in the same work — an unread field
is decoration, so say which it is.

**ANTI-GOALS (any one means it failed even if green):** the string `rudra` anywhere in Vaayu's advert or
config (§5 — the engine must not assume one client); a field no consumer reads; a `recommended: true`
that a `keepalive_s == 0` server cannot honour; flipping a Rudra flag on a guess about where
`stream: false` comes from.

**HOW IT IS REFUTED:** Rudra's non-streaming read timeout sitting comfortably above ~900 s with nobody
watching the socket → the silence costs nothing and `NON-STREAMING-SILENCE` closes with option (c), this
row unbuilt. Check before building.

**TASKS**
- [x] **T1 — DONE 2026-12-21, MEASURE ONLY, no code either side. CAUSE (a) CONFIRMED: `--stream` flips
  the wire, so the Rudra lever IS `stream_tokens`.** Two arms against the LIVE server (pid 283021,
  MiniMax-M2.7 EXL3, `max_seq_len` 32768, `SSE_KEEPALIVE_S` 10), each a scaffolded user-style project
  rendered from `scripts/baseline_project/config.toml.template` with `base_url
  http://127.0.0.1:9999/v1`, `context_tokens 16384`, `timeout 900` (**the template's own default is
  `localhost:8000` — wrong port for this box, it must be overridden**), same prompt, same role,
  `--auto --plan` so nothing is written and no shell runs, binary
  `/home/a/code/ai-ml/agent/RudraAnvil/.venv/bin/rudra` (the PATH `rudra` is a STALE pipx install).
  **ONE VARIABLE: `--stream`.**

  | arm | flag | session | `stream` | `prompt_tokens` | `ttft_s` | wire |
  |---|---|---|---|---|---|---|
  | A | none | `7d60f49f5231-clarify` | **false** | 1,231 | 24.600 | `wire: null` |
  | B | `--stream` | `e0f58397ee1a-clarify` | **true** | 1,231 | 1.408 | `heartbeats_sent` 0, `max_silence_s` 3.887 |

  **`prompt_tokens` is 1,231 in BOTH arms** — the same in-graph `clarify` call, so the flag is the only
  difference. Both rows read `finish: cancelled` because each arm was stopped as soon as its arrival
  landed: **the experiment needs NO generation at all, because `arrivals.jsonl` carries `stream` at
  request RECEIPT** (that is why it cost ~2 min of GPU instead of the ~30 min a full `--plan` would).
  **DO NOT read arm B's 1.408 s TTFT as a streaming win** — arm A primed the prefix pool with the same
  1,231-token prompt, so B is a prefix HIT; it is not a measured effect of streaming and nothing here
  prices latency. `heartbeats_sent: 0` on B is CORRECT, not a miss: its 1.408 s TTFT never reached the
  10 s keepalive, so there was no silence to bridge.
  **T4/T5 are UNBLOCKED, and the lever is named:** `stream_tokens` (`schema.py:127`), set by `--stream`
  (`cli.py:1482`) and resolved at BOTH `cli.py:1587` and `cli.py:1801`.
  **A FALSE COMMENT IN RUDRA, found by this arm and worth fixing in the same work:** `schema.py:121-126`
  says `stream_tokens` "changes only what the trace shows -- the chunk shape every parse loop depends on
  is unchanged". **The first clause is FALSE: it also flips `stream` on the wire**, which is the whole
  of this row. The second clause is untouched by this measurement. And `llm/stream.py:1-29` is right
  about the MECHANISM (an in-graph `.invoke` streams only via an inherited streaming handler) while its
  implication that in-graph calls are therefore covered holds ONLY under `--stream`.
  **Cost note still owed before T5 flips a default:** that same comment prices `stream_tokens` as
  "unmeasured against D6's 32B floor" — price it or accept it explicitly; this arm did not.
- [x] **T2 — DONE 2026-12-21. `streaming_payload(config)` at `app.py:646`, published under the SAME key
  `streaming` on BOTH surfaces** — `/health` `app.py:1063`, `/v1/models` `app.py:1100`. **Spelling call,
  stated: one key `streaming` on both**, following `safe_prefix_chain`'s precedent (it is published under
  one identical key at `:1029`/`:1087`); the `batching` / `batching_hint` split (`:1059`/`:1094`) is the
  anomaly and was NOT renamed. Three keys, always: `recommended` = `keepalive_s > 0`, `keepalive_s` = the
  live `sse_keepalive_s` as configured, `reason` derived (the on-case names the live cadence; a distinct
  off-case string). Total, never raises — `None`, a missing attribute, `sse_keepalive_s=None`,
  a non-numeric value and a bare `object()` all yield the keepalive-OFF answer with the full key set.
  **`recommended` is HONOURABLE, verified at source, not reasoned:** both heartbeat sites
  (`app.py:1663`, `:1726`) yield `_chunk(..., delta={"content": ""})` — an empty-content data CHUNK, not
  an SSE comment — and both are gated on `keepalive_s > 0`, so a `0` server never advertises a heartbeat
  it cannot send. **The engine's measured pace is DELIBERATELY ABSENT** (a client-visible latency promise
  is a second decision with its own evidence bar). Tests: new `tests/test_streaming_advert.py`, **22
  tests**, RED first and SEEN — `ImportError: cannot import name 'streaming_payload' from
  'vaayu.server.app'`. **Suite 4952 passed / 94 skipped / 0 failed in 397.42 s, collect-only 5046**,
  re-run by the controller (not a subagent-reported line), reconciled as the floor **4930 / 94 / 0 in
  409.87 s, collect-only 5024** re-established on this box at `2585b45` BEFORE any code changed, **+22**,
  every one of them in the single new file. (That floor settles the ledger's two competing lines: the
  **4930 / 5024** D7 line of 2026-12-20 matches HEAD; the **4840 / 4934** line in the floor paragraph is
  STALE — reconciled by collected count, not assumed.) **§8, all four answered: (1) NO KNOB** — it reports
  configuration that already has one (`SSE_KEEPALIVE_S`); `vaayu/server/config.py` is not in the diff.
  **(2)** nothing new to plumb (`__main__.py:55` already populates it; `app.state.config` is set at
  `:985`). **(3) REACHABLE** at N=1 — both surfaces are unconditional GETs, proved live by T3.
  **(4) BANKED, SAID PLAINLY: no consumer reads the field yet.** It is on the wire and correct, but
  until T4 lands Rudra-side it is decoration. **Anti-goals verified, not assumed:** no client's name
  anywhere in the change (`{ git diff; cat tests/test_streaming_advert.py; } | grep -in rudra` → CLEAN),
  no new knob, no `recommended: true` a `keepalive_s == 0` server cannot honour, no extra field.
- [x] **T3 — DONE 2026-12-21, ACCEPTED ON THE LIVE WIRE.** Both surfaces return the block with
  `keepalive_s` **10.0**, equal to the running server's configured `SSE_KEEPALIVE_S = 10`
  (`config.py:134`; `config_local.py` md5 `26ea0f4ddb0c240ddeffca9f7318684b` overrides only `MODEL_PATH`,
  `ATTN_IMPLEMENTATION`, `MAX_SEQ_LEN`, `PREFIX_COMPRESS` — no keepalive override, and
  `/proc/<pid>/environ` carried none), key set `['keepalive_s','reason','recommended']`, the two blocks
  byte-identical:
  `{"recommended": true, "keepalive_s": 10.0, "reason": "streamed: a heartbeat chunk every 10 s of silence, including through the queue and prefill windows. Non-streaming: the reply is one JSON body, which cannot carry a heartbeat, so the whole wall time is wire-silent."}`
  **COST ONE ROUND TRIP, RECORD IT: the 19 h server (pid 283021) could NOT serve this** — a running
  process loaded `app.py` before the edit existed, and both surfaces measurably lacked the key
  (`/health` keys were `batch, batching_hint, decode_top_k, max_seq_len, model, prefix_cache,
  queue_depth, queued, safe_prefix_chain, status, vram_free_gib, vram_total_gib`). **The USER restarted
  `vaayu.service` for this** (new pid 1000034, started 15:51:04 IST against an `app.py` mtime of
  15:49:03, so the new process demonstrably loaded the T2 code; MiniMax-M2.7 EXL3, `max_seq_len` 32768,
  prefix cache fresh at `0hit/0miss`). **Any future wire-shape acceptance on this box needs the same
  restart, and the restart is the USER's call.** **Dense / fused-EXL3 gates NOT reachable, with the diff
  as the argument:** `git diff --stat` is **`vaayu/server/app.py | 53 +++…`, one file, 52 insertions /
  1 deletion** — one pure function plus two route-body dict entries. No forward, no loader, no VRAM
  plan, no generation path is touched, so those gates have nothing to re-prove; not skipped silently,
  and no GPU was spent on them.
- [x] **T4 — DONE 2026-12-21, Rudra `bb31ca2` ("read the server's streaming advert off the startup
  probe"), and it is the ONE commit of the four that is PUSHED (`origin/main` = `bb31ca2`).** Shipped as
  specified: `STREAMING_KEY_PATHS` in `llm/batching.py`, new `EndpointHints` fields + `*_source`, and a
  `meta_batching_block` row. Absent block → prior behaviour byte-identical. Built by a prior Rudra
  session; RE-VERIFIED at their HEAD rather than rebuilt.
- [x] **T5 — DONE 2026-12-21, Rudra `186e476` + `103f487` + `f0b9675`, all THREE UNPUSHED at the user's
  standing rule (they push).** Suite **4488 passed / 4 skipped (157.22 s)**, `ruff check` + `ruff format
  --check` clean, measured by the building session at each commit; the floor it started from was
  **4467 / 4** at `bb31ca2`, re-measured rather than inherited (the 4424/4452 figures this ledger once
  quoted were STALE, as the handoff warned).
  - `186e476` — honours the advert: `stream_advert(hint)` + `resolve_stream_tokens(cfg, role, adverts)`
    in `llm/batching.py`, threaded through `SubagentContext`, `planner_agent` and both `cli.py`
    resolution sites; **`--stream` became three-state** (`--stream/--no-stream`, default `None`) so an
    explicit OFF can beat an advert. Precedence, the USER's choice: **user wins, the advert decides only
    the silent case.** A `recommended: true` from a server whose `keepalive_s` is `0.0` is IGNORED.
    The false comment at `schema.py:121-126` corrected — **first clause retracted with T1's numbers,
    SECOND clause preserved verbatim** per the design's anti-goal.
  - `103f487` — the default flip, in its own commit so it reverts alone.
  - `f0b9675` — §8a debuggability: the run archive now records `stream_tokens`, plus two doc pages the
    flip falsified.
  - **CORRECTION to this row's own scope, found while building: there are FOUR default sites, not the
    `schema.py:127` + two `cli.py` sites named above.** `schema.py`'s field, `schema.py`'s `DEFAULTS`
    dict, `loader.py`'s `.get("stream_tokens", ...)` fallback, and **`config/template.py:63`, which was
    the only one shipping the key LIVE and uncommented** — the generated user config would have pinned
    `false` at layer 3 and silently beaten the flipped builtin. Flipping three of four would have been a
    no-op for every new project. Default-ON siblings in that template are commented out
    (`# stream_out_of_graph`, `# window_from_server`), and `stream_tokens` now matches them.
  - **THE FLIP SHIPPED BEFORE T6 RAN, knowingly.** The risk was stated to the user before the commit and
    they chose to ship. **REVERT LEVER, corrected — "revert `103f487` alone" is WRONG** and was said
    once in-session before being re-read: with the default back to `false`, an unset user against a
    server advertising `recommended: true` STILL streams, because `186e476` honours the advert in the
    silent case. The real levers are an explicit `stream_tokens = false` / `--no-stream`, or reverting
    **both** `186e476` and `103f487`.
  - The "unmeasured against D6's 32B floor" note: **ACCEPTED, not priced** — recorded as such in the
    commit rather than left implicit.

  **PRE-GATHERED FOR THE RUDRA SESSION, 2026-12-21, read-only at Rudra `e8e3221` (= their HEAD, clean
  tree) with the Vaayu half committed at `56a4ffe`. Nothing Rudra-side was edited. Every anchor below was
  re-grepped at that revision; two of them are NEW facts this row did not carry:**
  - **T4 CANNOT reuse `_read_by_paths`.** It returns the first value passing `_is_ceiling`
    (`llm/batching.py:137-139`), whose docstring is "A usable ceiling is a positive int -- not a bool,
    float, or string" and which tests `isinstance(value, int) and not isinstance(value, bool)`. The new
    block's two useful fields are a **bool** (`recommended`) and a **float** (`keepalive_s`, 10.0 on the
    wire), so BOTH are rejected by that gate. `_walk` (`:126-134`) IS type-agnostic and reusable; the
    existing `_read_concurrency` (`:117-123`) shows the other precedent — a direct hardcoded path
    `body["data"][0]["batching"]["recommended_client_concurrency"]` inside a bare `except`. Pick one of
    those two shapes, not `_read_by_paths`.
  - **The probe GETs `/v1/models` ONLY** (`_models_url`, `:111-114`; `read_endpoint_hints`, `:155-188`),
    never `/health`. The block is published on both, so T4 reads the `/v1/models` copy:
    `data[0].streaming.{recommended,keepalive_s,reason}`.
  - Shapes to extend, confirmed present: `EndpointHints` frozen dataclass (`:58-74`, fields
    `concurrency / max_seq_len / ceiling_source / safe_window / safe_window_source / answered`) and
    `meta_batching_block` (`:77-94`, one row per endpoint, "numbers and a source, never a key").
  - **T5 HAS TWO DEFAULT SITES, NOT ONE — this row named only the first.** `stream_tokens: bool = False`
    at `config/schema.py:127` AND `"stream_tokens": False` at `config/schema.py:417`, inside the
    `DEFAULTS` dict (`:391`) under its `"agent"` section. Flip one without the other and they disagree.
  - The false comment is at `config/schema.py:121-126` as filed (verified: "It changes only what the
    trace shows -- the chunk shape every parse loop depends on is unchanged"), and `--stream`
    (`cli.py:1482`) still resolves at exactly the two sites `cli.py:1587` and `cli.py:1801`
    (`stream_tokens=True if stream else None` at both). `cli.py:1582-1585` additionally records that
    `--stream` was once a DEAD flag that "set verbose and nothing else".
  - **Precedent for honouring a server advert already exists in their config:** `window_from_server: True`
    in the same `DEFAULTS["agent"]` block (`schema.py:196`, second site `:424`), consumed at
    `context/budget.py:313` and recorded in the run archive at `state/archive.py:301`. T5's `recommended`
    handling should follow that shape rather than invent one. The two-site pattern is their CONVENTION,
    not an anomaly: `stream_out_of_graph` sits at `:177`/`:423` too.
  - **T4's REACH is real but PER-PROVIDER GATED — found 2026-12-21 while writing the handoff, and it
    would have bitten.** The chain exists: `agent/main_agent.py:28` imports `resolve_endpoint_hints`,
    `meta_batching_block` and `ceiling_silence_notices`, and `resolve_endpoint_hints`
    (`llm/batching.py:206-237`) calls `read_endpoint_hints` (`:156-187`) through its `fetch` default.
    **But `:228` skips the probe entirely unless `entry.reads_batching_hint`**
    (`llm/providers.py:109`, default False). Both relevant entries set it True — `"openai_compatible"`
    (`:260-262`) and `"vaayu"` (`:285-287`) — and `"openai"` sets it False (`:310`), so the field reaches
    production on this box's own provider and is correctly inert elsewhere. A T4 that added a field
    without checking this gate could have shipped an unreachable one.
  - Test homes that already exist, so T4 does not invent a file: `tests/llm/test_batching_hint.py`,
    `tests/llm/test_batching_resolve.py`, `tests/state/test_meta_batching.py`. `read_endpoint_hints`
    takes a `_transport` seam (`httpx.MockTransport`), so no T4 test needs a live server.
  - **THE PASTE-READY HANDOFF PROMPT IS WRITTEN:**
    `docs/2026-12-21-streaming-advert-T4-T5-RUDRA-HANDOFF.md` (185 lines, §7 so gitignored — the facts
    above are the durable copy). It is self-contained by design so the Rudra session never opens a Vaayu
    file, which is this row's own policy. It also carries the ORDERING FINDING below.
  - **ORDERING FINDING, 2026-12-21: T6 should precede T5's default flip, not follow it as this task list
    has them.** T5 makes every in-graph call stream; T6 is the check that ids are identical streamed and
    not. If T6 fails after T5 ships, every answer in the tree changed and T5 reverts. T6 is Vaayu-side
    (a pure wire property) and needs a dense-1B server, i.e. another `vaayu.service` restart — the USER's
    call. The handoff tells the Rudra session to land T4 freely and to ASK before T5's flip ships.
- [x] **T6 — DONE 2026-12-21, PASS. The `stream` flag moves ZERO token ids on dense Llama-3.2-1B.**
  Greedy (`temperature: 0`), coverage held equal, **256 generated tokens** per arm
  (`finish_reason: length`), **reproduced in two independent trials**. The back-stop behind T5's
  already-shipped default flip HOLDS — no revert lever is needed, and nothing in Rudra's tree changed
  by virtue of streaming. Evidence
  `docs/2026-12-21-T6-stream-vs-nonstream-ids-RESULTS.md` + `docs/t6-stream-ids-2026-12-21/`
  (rig, id-differ, and every reply/sha/usage per arm); server-side
  `logs/run-2026-12-21T13-33-38Z/requests.jsonl` under `t6-trialC_pooloff-*` / `t6-trialD_pooloff-*`.

  **THE PASSING ARMS, and why they are the ones that count:** pool OFF
  (`ENABLE_PREFIX_CACHE = False`, `/health` -> `prefix_cache: disabled`), flash, speculation ON,
  dense-1B, two prompts x {stream, nostream} x 2 reps interleaved after a discarded prime.
  **`match=0 hit=False` on ALL 20 requests**, so coverage is equal at zero by construction, not by
  assumption. Trial C p1 `6783f93ab474a728` / p2 `6d5c47f32be5cd35`, trial D p1 `a91b12613458d22a` /
  p2 `9e13cb5e73707d23` — identical across all four arms AND the prime, ids compared elementwise with
  the checkpoint's own tokenizer.

  **FIVE arms were run, 25 requests; the pool-ON arms could NOT measure the flag** — see the new row
  `[ ] PREFIX-HIT-NONDETERMINISM-DENSE`, which is where that went. Matrix: A (pool ON, flash, spec ON)
  p2 differs x4 at index 0 · B (pool ON, flash, spec **OFF**) p2 differs x4 at 8/142/194 · **C, D (pool
  OFF) p2 IDENTICAL x4** · E (pool ON, **sdpa**) p2 differs x4 at 20/99. p1 was identical x4 in every
  arm.

  **METHOD NOTES worth keeping (each cost a step):**
  - **No `logprobs` in this server** (`grep logprobs vaayu/server/*.py` is empty), so the id oracle is a
    tokenizer pass over the reply with the checkpoint's own tokenizer. Nothing else is available.
  - **Trap 5 is TRUE and now sourced:** `resolve_use_prompt_lookup` (`vaayu_base.py:1702`) returns
    `not is_moe`, so dense resolves `"auto"` -> True; the boot's own `env.json` says
    `speculative = {requested: "prompt_lookup", active: true, refused_because: null}`. `generate()` is
    never entered and the `[Vaayu-Prefix] HIT/MISS` print is unreachable — `requests.jsonl` IS the
    coverage oracle.
  - **Speculation can be switched off WITHOUT a restart:** a non-empty `stop` sets `stop_strings`
    (`engine.py:780`), `speculative_ignored_sampling` lists it (`vaayu_base.py:1286`), and
    `choose_speculative_target` then returns `model.generate` (`vaayu_base.py:1334`) while staying
    greedy. An impossible stop string is a free speculation A/B. Used for arm B.
  - **The two arms really are different code**, so this task was not vacuous: stream =
    `e.prepare()` + `_sse()` + `StreamingResponse` (`app.py:1207-1261`), non-stream =
    `engine.generate()` (`engine.py:874`); both ask `choose_speculative_target` per request, so the
    residual difference is the `streamer` kwarg.
  - **Priming the pool is NOT sufficient** to hold coverage equal on this checkpoint, which is what
    trap 3 prescribed. `prefix_match_tokens` was pinned equal (69/69/69/69) and p2 still diverged. Only
    taking the pool out of the path worked.
  - `config_local.py` was edited twice and **restored byte-for-byte** (md5
    `dde126f8bacae12293f3d1e0034cf309`); three restarts, all run by the user.
- [x] **T7 — DONE 2026-12-21. `[ ] NON-STREAMING-SILENCE` CLOSES, repaired at SOURCE, not with option
  (c).** The refutation never fired (Rudra was not sitting comfortably above ~900 s with nobody
  watching): T5 shipped the default flip so Rudra's in-graph calls now stream, which makes Vaayu's SSE
  chunk heartbeat REACHABLE on traffic that was 92 % `stream: false` (65 of 71 rows, worst measured
  805.5 s wire-silent). T6 then proved the flip costs no token ids. The server was always correct —
  one JSON body cannot carry a keepalive — so nothing was built Vaayu-side beyond the advert (T2/T3).
**BUILD DISCIPLINE, the USER's stated condition for approving this:** the session that wrote the design
does NOT implement it — a FRESH session builds it (`fresh_session_per_row`), subagent-driven
(`prefer_subagent_driven_execution`), GPU work FOREGROUND. Every `file:line` above is exact at Vaayu
`7996649` / Rudra `e8e3221` ONLY — re-read, never inherit.


Full text as it stood at close. The live verdict is the `[x]` row in `todo.md`.

## [~] WINDOW-CONTRACT-085-GAP — Rudra shipped R1/R2/R6, so D7's ORIGINAL blocker is gone; but the advert is consumed one factor of 0.85 off D5's contract, and **the advert publishes a CONCURRENCY figure under a CAPABILITY label — which is Vaayu's, and is the biggest of the three defects.** Found 2026-12-19 by reading Rudra at `3910a40`. **V-C and V-B CLOSED the same day. V-D is now the ONE remaining Vaayu item, with V-A folded into it as its binding term; approach C was chosen and REFUTED the same day, approach D is designed and is NEXT TO WORK — it is NOT gated on Rudra.** DESIGN: `docs/superpowers/specs/2026-12-19-V-D-stable-chain-advert-design.md` (self-contained, written to be executed from a FRESH session)

**Handoff written and handed over:** `agent/RudraAnvil/HANDOFF-VAAYU-WINDOW-CONTRACT-2026-12-19.md` (Rudra repo
root, tracked — Rudra's `docs/*` and `TODO*` are gitignored; the user commits it there). Self-contained, every
number labelled OBSERVED / MEASURED / COMPUTED.

**Rudra's side is DONE and default-on** (verified against `/home/a/code/ai-ml/agent/RudraAnvil`, `main`
`3910a40`, 109 commits past the `cba6fff` of the 2026-11-25 fact audit): **R1** = OPEN-193
(`context/budget.py::safe_window_for` + `llm/factory.py:149`, `window_from_server = True` at
`config/schema.py:192`); **R2** = OPEN-191 (`summary_max_tokens = 250`, `schema.py:168`); **R6** = OPEN-190/200
(`output_caps = True`, `schema.py:159`, routed via `extra_body`). So the `[!]` on RUDRA-CTX-COMPACTION's D7 is
lifted — **but D7 must NOT run until the contract below is fixed on both sides**, or it measures a conservative
read of the contract and credits the ceiling raise for it.

**The defect.** Handoff §22 (`HANDOFF-RUDRA-CONTEXT-2026-11-24.md:2031`) asked for
`context_tokens = min(tokens / 0.85, 27,800)`. Rudra ships `context_tokens = tokens` — **neither half**.
`grep -rnE "0\.85|1\.176" src/` finds only CSS; `grep -rnE "27800|27,800"` over `src/` and `Documentation/`
finds **zero**. Consequences:
- **Gap 1, the missing `/0.85`:** the compaction trigger lands at `0.85 x chain`, not ON the chain, so ~15 %
  of the advertised pooled chain is never used. Rudra's, per D5 DECISION 1 (the 0.85 is Rudra's constant and
  must not move onto Vaayu's box).
- **Gap 2, the missing cold clamp:** §19.1/§22.5's 27,800 is unapplied. Rudra's justification is honest and
  quoted in the handoff (`schema.py:186`: "verified live against Vaayu that a long COLD first request at the
  advertised window is served") — **but that verification was taken under Gap 1**, so it covers `0.85 x advert`,
  not `advert`.
- **THEY CANCEL TODAY, and that is the load-bearing finding:** fixing Gap 1 alone raises the max chain by
  `1/0.85` past the largest cold request ever measured to serve, with no bisection behind that figure. The
  handoff asks for both or neither.

**OBSERVED 2026-12-19 (V-C, DONE) — the field had NEVER been read off the wire by either side before this**
(`grep -rl safe_prefix_chain logs/` was empty across every run dir). `GET /v1/models` and `GET /health` agree:
`tokens` **19,990**, `binding_constraint` `prefix_pool_capacity`, `derived_from` = `max_seq_len` 32768,
`prefix_sessions` 3, `pool_budget_bytes` **9,219,481,728**, `pooled_kv_bytes_per_token` 253,952.0,
`compress_bits` 9, `packing_ratio` 0.6053693614883593, `ratio_source` **measured**, `fixed_bytes_per_entry`
null. Internally consistent: `9219481728 / 3 / (253952 x 0.60537) = 19,990`. Server state at the reading:
`204hit/1miss/19evict hit_rate=100% … cap_evict=44`, process uptime `1-02:08:05`.

**MY OWN PRE-MEASUREMENT FIGURE WAS WRONG AND THE ERROR IS THE FINDING.** This row first carried a COMPUTED
**≈28,360**, derived from `logs/run-2026-12-13T12-42-44Z`'s 13.08 GB pool budget. The arithmetic was right and
the instant was wrong: `53e721a` (elastic prefix pool, 2026-12-08) re-sizes the pool budget **every request**
against a live cgroup basis, so a load-time budget is not the advert. **Same PID, same boot, same config:
13.08 GB at load (2026-12-18T02:40:38Z, that server's own log) → 9.22 GB 26 h later. The advert moved
28,360 → 19,990, −29.5 %, with no restart.**

**[bug] V-D, PROMOTED OUT OF V-C AND THE BIGGEST OF THE THREE DEFECTS — IT IS VAAYU'S.** D5 DECISION 3 computes
the advert per GET so it can never be stale, and that works: Vaayu is truthful at the instant of every GET.
**But the client latches it once.** Rudra resolves `endpoint_hints` "ONCE at run start … `build_model` must not
probe it" (`llm/factory.py:100-106`) and bakes the window into `profile.max_input_tokens`. So per-GET freshness
on Vaayu's side becomes, on Rudra's side, whatever the pool was worth at the second Rudra started — held for
the whole run. **Same server, same config: a run started fresh latches ~28,360; one started 26 h later latches
19,990. A 42 % spread on the number that sets Rudra's compaction trigger, tool-result eviction and recall.**
D5's own anti-goal named this class ("advertising a number that is itself stale … the same class of lie this
row exists to kill"); D5 closed it one hop upstream and it reappeared one hop downstream.

**AND THE CEILING RAISE LARGELY DID NOT REACH RUDRA.** At the warm advert Rudra's trigger is
`0.85 x 19,990 = 16,992` — **+3.7 %** over the `0.85 x 16384 = 13,926` that forced the measured 1125 s
compaction block. **Vaayu raised `MAX_SEQ_LEN` 16,384 → 32,768 against a VRAM limit; the advert is bound by
`prefix_pool_capacity`, which is a HOST-RAM limit. The raise relieved the wrong constraint.** `max_seq_len`
32,768 is not within 12 k of binding on this reading.

**Do not hard-code 19,990, 28,360 or anything between them.**

**Tasks — Vaayu owns two of the three defects**
- [x] **V-C — DONE 2026-12-19, and it destroyed the premise rather than confirming it.** One read-only GET
      against the server already up on 9999 (no boot needed, nothing disturbed): **19,990**, not the computed
      28,360 — see the OBSERVED block above, which carries the whole `derived_from` payload. It bought three
      things the premise did not survive: the real number, the **[bug] V-D** latch defect, and the finding that
      the ceiling raise reached Rudra's trigger as +3.7 %. Cost: one `curl`.
- [x] **V-B — DONE 2026-12-19, both sites corrected in place with V-C's observed figure.**
      `vaayu/server/config_local.py` (the pool-FLOOR comment): the stale "6.6 GiB at 27,853" is replaced by the
      observed range — one entry is ~3.1 GiB at 19,990 and ~4.4 GiB at 28,360 at 0.6054 packing — plus an
      explicit note that BOTH halves of the old claim were wrong (Rudra reads the advert, not `max_seq_len`,
      and ships no `/0.85`) and a "do NOT re-derive this from `MAX_SEQ_LEN`; read the field" line.
      **md5 MOVED `caae6ccf7fd13745458e96b3e3909b79` -> `26ea0f4ddb0c240ddeffca9f7318684b`** (comment-only; no
      knob changed, `MAX_SEQ_LEN`/`ATTN_IMPLEMENTATION`/`PREFIX_COMPRESS` byte-identical), and **all 18 md5
      references across `todo.md` (3) and `todo-backlog.md` (15) were repointed**, each carrying the old hash,
      so the D3 verification sheet's restore target is not left naming a hash that no longer exists.
      `docs/superpowers/specs/2026-11-25-D7-verify-ceiling-design.md`: its single discriminator keyed on
      "near 27.8 k" — **an arm that was never reachable**, so as written the run could only ever return "the
      ceiling raise bought nothing". Restated against what Rudra actually reads, with four arms (13.9 k = advert
      never adopted, 17.0 k = adopted warm, 24.1 k = adopted fresh, 20.0 k/28.4 k = the division shipped) and
      an instruction to read `/v1/models` at the START AND END of the run, since otherwise a pool that moved
      mid-run is not separable from the arms.
      ORIGINAL TASK TEXT: `config_local.py:81` and
      `docs/superpowers/specs/2026-11-25-D7-verify-ceiling-design.md:90` both predict Rudra compacting at
      `0.85 x 32,768 = 27,853`, i.e. they assume Rudra reads `max_seq_len`. **That stopped being true when D5
      shipped (2026-12-02)** and the host-RAM pool-floor arithmetic in that `config_local.py` comment is keyed
      to it. Vaayu's error. Correct both in place, with the real number from V-C.
- [x] **V-D step 0 — approach C CHOSEN then REFUTED, same day (2026-12-19). Kept so it is not re-proposed.**
      C was: rename the leaf `tokens` -> `observed_tokens` so Rudra's two key paths miss and `safe_window_for`
      falls through to `int(max_seq_len x 0.75)` = 24,576. **Refuted by Rudra's OWN archives**, which neither
      side had looked at (`grep -rl safe_prefix_chain logs/` only covered VAAYU's logs):
      `agent/RudraAnvil/scripts/out/open203/evidence/`, three real runs 2026-12-17, all `max_seq_len: 32768`,
      all `safe_window_source: "data.0.safe_prefix_chain.tokens"`, all `concurrency: 1`, latched
      **28,355 / 25,101 / 24,787** — every one AT OR ABOVE C's 24,576, so C would have LOWERED the window and
      made compaction fire EARLIER. And `live-postfix-run1/usage.json` at the 25,101 window shows
      **`compactions: 0` in all four roles** (coder 18 calls / 157,800 input tok; run wall 5,021 s) — there was
      nothing to buy. C would also have MEASURED nothing: `scripts/measure_baseline.py:270` defaults
      `context_tokens` to 16,384 and `effective_context_tokens` returns `min(declared, advertised)`, so
      `min(16384, 24576)` = 16,384 and both arms are identical.
      **Three of my own numbers were wrong and are corrected here:** the "+23 %" was computed off 19,990, an
      IDLE-server reading that was never a run-start value; the "ceiling raise bought Rudra +3.7 %" is wrong —
      against the observed run-starts the trigger is 21,069-24,102 vs the 13,926 baseline, i.e. **+51 % to
      +73 %**, so the raise largely DID reach Rudra; and the "42 % spread" spanned a load-time estimate and an
      idle reading, where the real observed run-start spread is 24,787 -> 28,355 = **14 %**.
- [x] **V-D, approach D — BUILT, ACCEPTED ON DEVICE AND MERGED 2026-12-19: `--no-ff` `a7182d7` on `main` (3 commits `f1695d2`, `a3a143c`, `b557b8f`; branch deleted; NOT pushed).** Design:
      `docs/superpowers/specs/2026-12-19-V-D-stable-chain-advert-design.md` (self-contained; the C design
      `2026-12-19-V-D-advert-stability-design.md` carries a SUPERSEDED banner).
      **The defect, restated correctly:** `safe_prefix_chain.tokens` is
      `pool_budget // prefix_sessions // (pooled_kv_bytes_per_token x packing_ratio)` — a CONCURRENCY figure
      ("the length at which all `PREFIX_SESSIONS` chains fit at once") published under a CAPABILITY label
      (`documentation/server.md:73`, "how long a context can be served repeatedly"). **PROVED by reading
      `vaayu/prefix_cache.py`: the pool never truncates and never refuses a chain** — `store()` (:281) inserts
      "at the REAL size" with no size check against the budget anywhere in it; `_evict_to_locked` (:354) evicts
      whole ENTRIES; `set_budget` (:381) "keeps at least one entry at any budget, **budget 0 included**". So
      chain length is bounded by `max_seq_len` and nothing else, and the budget decides only HOW MANY sessions
      keep reuse. COMPUTED at 153,739 B/token: a 19,990 chain = 3.07 GB (3 fit in today's 9.22 GB budget),
      24,576 = 3.78 GB (2), 32,768 = 5.04 GB (1). The published number understates the capability by **64 %**
      and inherits all of the budget's volatility for no mechanical reason.
      **THE FIX:** publish the two facts separately — field 1 `tokens = min(max_seq_len, cold_first_request_limit)`,
      boot-stable because neither term is per-request; field 2 the live concurrency figure, documented as
      unlatchable. **No wire break** (both of Rudra's key paths keep working and its latch becomes CORRECT), no
      reserve, no re-opened `53e721a` OOM. They must land TOGETHER — field 1 alone silently deletes the
      host-RAM pressure signal from `/health`, which is the support artifact users mail in.
      **V-A IS FOLDED IN AS THE BINDING TERM, not a separate item:** COMPUTED `0.85 x 32,768` = 27,853 against a
      cold maximum of **27,802 measured** — 51 tokens over — so a capability advert of plain `max_seq_len`
      walks a client past the cold limit. The cold limit must be DERIVED (no `27800` literal, CLAUDE.md §5);
      D5 deliberately refused a cold term for exactly that reason, so the field only exists if it derives.
      **The ONE open question is ANSWERED — step 1 RAN 2026-12-19, MEASURE ONLY (see the STEP 1 block below).**
      It was, as written: what happens to a cold request just
      ABOVE the measured limit — a clean 400, or an OOM kill? "27,800 is the largest cold request measured to
      serve. It is NOT a ceiling: no N was bisected" (`HANDOFF-RUDRA-CONTEXT-2026-11-24.md:1875`; the four cells
      served at 27,802 tok, ttft 166.64/163.03/160.57/163.60 s, `:1881`, **peak VRAM 15.03-15.09 GB on a 16 GB
      card**, `:1890` — "That is thin"). Clean 400 -> the advert may sit close and be re-derived cheaply; a
      kill -> it needs margin and a conservative derivation.
      **COST CAVEAT on probing it:** `_assert_context_fits`'s refusal path runs `gc.collect()` +
      `empty_cache()` (`vaayu_base.py:4563` docstring) and the server freezes gc after load — so bisection is
      NOT free. Honest shapes: the no-retry inner `_assert_context_fits_once`; a boot-time derivation ("cold"
      is a once-per-boot condition, so it cannot go stale the way D5 DECISION 3 feared); or a cached figure with
      invalidation. **Precedent:** `batch.py:502` (`_width2_admits`) already dry-runs the real admission guard
      to derive an advertised hint.
      **STEP 1 — DONE 2026-12-19, on a fresh boot, and it answered NEITHER of the two offered answers:
      a cold request above 27,802 is not refused with a 400 and is not killed — IT SERVES, to the top of the
      window.** OBSERVED (PID 1232344, run dir `logs/run-2026-12-19T14-46-17Z`, Vaayu `66b0f60`): the server's
      FIRST request, prompt **32,607 tokens**, `max_tokens` 16 (so admission saw 32,623), **HTTP 200**,
      `prefix_hit false` / `cached_tokens 0`, finish `stop`, **ttft 176.68 s**, wall 180.75 s, device VRAM peak
      **15,797 MiB of 16,311 MiB with a minimum of 54 MiB free** at the prefill->decode transition, process peak
      15.143 GB, RSS 19.20 GB, cgroup `memory.peak` 20.06 GB of the 30.06 GB cap, server alive after. No
      `admission refused` line, no re-plan, no OOM. **So 27,800 was the largest N ever TRIED, exactly as
      `HANDOFF-RUDRA-CONTEXT-2026-11-24.md:1875` warned.** Detail: `docs/2026-12-19-V-D-step1-cold-limit-RESULTS.md`;
      artifacts `docs/2026-12-19-V-D-step1-cold-limit-probe/`.
      **AND THERE WAS NEVER A 400 TO FIND:** the only length refusal is `resolve_max_tokens`
      (`vaayu/server/stopping.py:29`, fires at `prompt_len >= max_seq_len`; OBSERVED last boot at 33,381 tokens);
      `VramPlanError` is in NO 400 bridge (`app.py:1145/1240/1692` list only `ContextTooLong`,
      `TemplateLacksToolSupport`, `NoChatTemplate`), so an admission refusal would be a 500 — and it cannot fire
      in the band anyway, because `admission_headroom` = `min(free + pool, plan.reserve_bytes)` and
      `reserve = max(predict_peak_vram(shape, max_seq_len), floor)`.
      **STEP 2 IS SETTLED BY ARITHMETIC AND IT KILLS THE MARGIN: field 1 is `max_seq_len`, with NO cold term.**
      The live `VramShape` was reconstructed and reproduces the logged plan exactly (`predict_peak_vram(32768)`
      = **8.5613 GiB** vs logged `reserve=8.56 GiB`; KV term 7.75 vs 7.75). On it: the **KV capacity bucket is
      already 32,768 at any S >= 16,385**, so 27,802 -> 32,768 costs only **+0.286 GB** (trailing-chunk logits,
      flash scores are 0), the curve is a 512-period sawtooth of amplitude `chunk x vocab x 4 B` = 409 MB (29,000
      predicts MORE than 32,000), and **every chunk boundary from 16,896 up predicts the same flat 8.5613 GiB**.
      Consequence, COMPUTED: `_largest_s_within_budget(shape, reserve - margin)` gives 32,768 at a 0 margin but
      **16,825 at 54 MiB**, 16,702 at 148 MiB, 16,627 at 205 MiB, 16,560 at 256 MiB — i.e. ANY positive margin
      lands far BELOW the 24,787-28,355 real runs latch, tripping this row's own falsifier through the margin
      policy rather than through a kill. **Do not put a margin inside the advertised length.** The only other
      derivation is vacuous: `min(max_seq_len, plan.s_max)` is always `max_seq_len` (`plan_vram` raises when
      `chosen > s_max`). **So V-A's clamp is NOT needed — the `27,800` literal is superseded by measurement, and
      anti-goal A1 (`0.85 x 32,768 = 27,853` over a 27,802 cold maximum) is REFUTED on this box.**
      **THE CONDITION THAT SURVIVES, and a new gap:** the probe ran with NO foreign GPU tenant and ended prefill
      with **54 MiB** free, while the server tolerates a foreign process up to `exclusive_gpu_min_mib = 256` MiB
      and the 27,802 cells ran with rustdesk at 148 MiB. **A tolerated tenant is bigger than the measured slack**
      — so "the top serves cold" holds under exclusivity and is untested under a tolerated tenant. Goes in the
      §7.2 documentation claims; the policy gap is filed separately, not fixed in V-D.
      **THREE PREMISES OF THE DESIGN ARE WRONG, corrected in the RESULTS doc:** (a) §2.3 fact 1's "this box is
      UNCAPPED, `cgroup_cap_bytes()` returns None" is WRONG for the SERVER — it runs in
      `/system.slice/vaayu.service` with `memory.max = 30,064,771,072`, which its own `env.json` records; the
      `None` was read from a shell. A's rejection rests on that premise. (b) §2.3 fact 3's COMPUTED "a cold run
      latches ~8,200" is WRONG: OBSERVED on this fresh boot, before any request, the advert was **27,127**
      (pool budget 12,513,419,264 B, packing 0.60546875, `ratio_source` **analytic**). The volatility finding
      stands and is now bracketed on one config: **27,127 fresh vs 19,990 after 26 h**. (c) 27,802 as a cold
      maximum, as above.
      **THE "REPEATEDLY" HALF IS MEASURED TOO (same boot, same session, no restart):** the identical
      32,607-token prompt re-sent immediately returned **200** with `cached_tokens` **32,606**,
      `prefix_hit true`, **ttft 2.66 s** (66x the cold 176.68 s), wall 6.04 s, device peak 15,774 MiB /
      **77 MiB** free, 3.15 GB of expert reads against 134.32 GB cold. The restore guard priced it at the top:
      `prefix restore admitted: need 10909 MiB + margin 205 MiB, driver-free 76 -> 11886 MiB, tier budget
      3012 -> 0 MiB (... match 32606/32607, entry 7897 MiB)`. **So both halves of
      `documentation/server.md:73`'s "served repeatedly" now hold at `max_seq_len`.**
      **ONE ACCOUNTING INCONSISTENCY, for field 2:** the same boot prints `Expert cache ceiling 9.13 GB
      (derived: available 25.73 GB [host 25.73 GB], reserving 3 prefix session(s) of 8.32 GB each)` — and
      8.32 GB is exactly `32,768 x 253,952 B`. The LOAD already reserves three FULL-LENGTH chains while the
      ADVERT publishes a 19,990-27,127 chain: the same disagreement this row exists to kill, from a third side.
      **BUILT 2026-12-19 — steps 2-6 of §7.1, one commit `f1695d2` on `feat/v-d-stable-chain-advert`
      (NOT merged, NOT pushed).** Field 1 `tokens` = `max_seq_len` (boot-stable; `binding_constraint` is
      `max_seq_len` on every branch now); field 2 `pooled_concurrency` = `{tokens_per_session,
      chains_at_full_length, prefix_sessions, state}` in the SAME object, so it is plumbed by construction
      through `app.py:988` (`/v1/models`) and `app.py:1042` (`/health`) — **both line numbers DRIFTED from the
      design's 952/1006, as §0 warns.** The four degenerate reasons moved from `binding_constraint` to
      `pooled_concurrency.state`, so nothing is lost; its key set never varies, like `derived_from`'s.
      **No knob**, stated not assumed (§8 q1). Docs rewritten in the same commit:
      `documentation/server.md` (the whole advert section, plus the §6.4 client guidance), `TUNING.md`,
      `vaayu/server/README.md` — all four §7.2 claims present, including that exceeding `tokens` is a 400
      while exceeding the pool's capacity refuses nothing and only costs a displaced session its reuse.
      **9 new tests, watched RED first**, among them the one that cannot pass on the old shape (`tokens`
      invariant under a budget move, concurrency not), parametrized over MiniMax-like and Qwen3.6-35B-like
      KV geometries DERIVED from their configs; the 20 old tests that encoded the old semantics now assert
      them against `pooled_concurrency`. **No `27800` literal (grep).** Suite **4898 passed / 94 skipped /
      32 failed** against a clean-tree baseline of **4889 / 94 / 32** taken on the same box with the server
      up — the SAME 32 CUDA-tier tests (`test_prefill_reads_vram_tier.py` 25, `test_routed_fused3d_tier.py`
      6, `test_fused_packed_prefill_branch.py` 1), which pass in isolation and fail only under whole-suite
      VRAM contention with the running server; `+9` is exactly this change's new tests. The dense gate was
      NOT run: nothing outside `vaayu/server/app.py` changed.
      **The MERGED tree was NOT re-run, and the reason is recorded rather than glossed:** `git diff
      feat/v-d-stable-chain-advert main` is EMPTY — the merge commit's tree is byte-identical to the branch
      tip the 4898/94/32 run covered, so that run IS the merged-tree verification. A merged-tree run was
      attempted and returned **307** CUDA failures across 20 files; the cause is environmental and was
      measured, not assumed: after the acceptance requests the live server holds **15,438 MiB of 16,311**
      (209 MiB free), against the ~5.6 GB free that the 32-failure baseline was taken at. **Lesson for the
      next session: run the suite BEFORE firing long requests at the live server, or restart it first — its
      caching allocator does not give the VRAM back between requests.**
      **HANDOFF: amended before the code landed (§7.5), then REPLACED by a standalone document at the user's
      request** — `agent/RudraAnvil/HANDOFF-VAAYU-STABLE-ADVERT-SHIPPED-2026-12-19.md` (Rudra repo root,
      **COMMITTED there 2026-12-19 as `6f7e610` on their `main`, not pushed**; the user shares it), and
      `HANDOFF-VAAYU-WINDOW-CONTRACT-2026-12-19.md` was reverted to its committed state so there is one file
      per topic. The new document carries the measurement, the field shapes, the two corrections, and ONE ask:
      **Rudra should DELETE `COLD_FIRST_REQUEST_TOKENS = 27800`** (`src/rudra/context/budget.py:176`) once
      field 1 is live, which its own interim comment pre-authorised. Rudra shipped BOTH halves of §5 at
      `1fe050b`, so today `min(advert, 27800)` would hold its trigger at 27,800 while 32,607 is measured to
      serve; dropping the literal gives window 32,768 / trigger 27,853. **The amendment is UNCOMMITTED in
      the Rudra repo — the user commits it there.**
      **ON-DEVICE ACCEPTANCE PASSED 2026-12-19** (PID 1290822 on the branch; artifacts
      `docs/2026-12-19-V-D-acceptance/`). §8 bar 1: `/v1/models` and `/health` agreed at both readings and
      `tokens` was **32,768** before and after a request that moved `pool_budget_bytes`
      (13,085,736,960 -> 13,086,056,448). That move was 0.002 %, so a pressure arm followed — three
      28,413-token requests took the budget **13.086 -> 11.948 GB (-8.7 %)** and `tokens_per_session`
      **28,369 -> 25,902 (-8.7 %)** while `tokens` stayed **32,768** at every one of the four readings.
      Bar 2: the **32,607-token cold first request served AGAIN on the shipped code** — HTTP 200,
      `cached_tokens 0`, wall 181.04 s against 180.86 s on the probe boot, i.e. a SECOND independent cold
      cell, not a re-reading of the first. Bar 5: `grep -rn "27800\|27,800" vaayu/ --include=*.py` empty.
      Note for the record: this boot's own `tokens_per_session` of 28,369 sits inside the 24,787-28,355 band
      Rudra's real runs latched — the band approach C would have LOWERED.
      **A new `[bug]` row came out of step 1:** `TOP-OF-WINDOW-SLACK-UNDER-A-TOLERATED-TENANT` (54 MiB of
      slack at the peak against a 256 MiB tolerated foreign GPU tenant). Pre-existing, gates nothing,
      documented rather than fixed.
      **FALSIFIER, stated in advance:** if the probe shows an above-limit cold request is OOM-killed, the
      derived limit needs margin and `min(max_seq_len, cold_limit)` may land BELOW the 24,787-28,355 that real
      runs already latch successfully — in which case D shrinks the advertised window versus the status quo and
      must be re-argued, not shipped.
      **Approaches A and B rejected/deferred, with reasons, so they are not re-litigated:** A (a `floor_tokens`
      field) — `cgroup_cap_bytes()` returns **None** on this box, so there is no cap to derive a floor from, and
      the only floor Vaayu truly guarantees is the one-entry rule, which across 3 sessions is near zero.
      B (reserve + protect via `set_budget(..., protect=)`) — viable LATER, needs a measured reserve size that
      does not exist, and re-introduces in protected form the bytes `53e721a` shipped in order to give back
      after a fixed-budget pool was cgroup-OOM-SIGKILLed at 28.25 GB of a 30.06 GB cap
      (`logs/run-2026-12-04T08-38-15Z`). **D does not require B and makes it optional**, because D's stability
      comes from construction rather than from a promise.

**Not Vaayu's to fix, tracked so it is not dropped:** Gaps 1 and 2 are Rudra's, asked for in the handoff's §5
with the explicit condition that they land together. Rudra may also answer the handoff's §7 — whether a
pool-capacity number should drive the compaction trigger at all, given one compaction MEASURED at 372/385/368 s
against a COMPUTED ~177 s for simply taking the prefix miss at ~24 k positions.

**Stop rule — SATISFIED AND DISCHARGED 2026-12-20; D7 then RAN under it.** It read: *do not run D7 until
Gaps 1+2 land on Rudra's side AND V-D approach D has shipped. V-C has observed the advert (DONE), but the
observation is what produced V-D, so observing it is no longer sufficient. Running it before either measures
the wrong contract.* **Both sides landed:** V-D approach D was merged on Vaayu as `--no-ff` **`a7182d7`**
(live `/health` and `/v1/models` serve `safe_prefix_chain.tokens` **32768** with `binding_constraint`
`max_seq_len`), and Rudra deleted `COLD_FIRST_REQUEST_TOKENS` at **`5c78452`** ("delete
COLD_FIRST_REQUEST_TOKENS; advert is now boot-stable (OPEN-214)" — `safe_window_for` now takes
`int(32768/0.85) = 38,550`, caps it at the advertised 32,768 and triggers compaction at 27,852), which is
Gap 1 applied and Gap 2 superseded by measurement rather than left unapplied. **Both commit ids verified by
`git log` in their own repos 2026-12-21**, not carried from a report.
**D7 ran 2026-12-20 and the contract half is CONFIRMED END-TO-END on the wire:** a real Rudra run recorded
`env.window_from_server: True`, `safe_window: 32768` and `safe_window_source:
data.0.safe_prefix_chain.tokens`, against the prior Mac run's `safe_window: 26215` at the same `max_seq_len`.
See the CLOSED `RUDRA-CTX-COMPACTION` verdict below for what D7 measured and what it did not.

**THIS ROW STAYS `[~]`, and only for its Rudra-side residue — every Vaayu task in it is `[x]`.** What is
still open is the handoff's §7 question (whether a pool-capacity number should drive the compaction trigger
at all), which is Rudra's to answer and has had no reply. Nothing here blocks any Vaayu work, and no Vaayu
work is planned against it.

**D7 did NOT close this (checked 2026-12-21, correcting a claim made in session).** The new handoff
(`agent/RudraAnvil/HANDOFF-VAAYU-WINDOW-SERVABLE-2026-12-21.md`, committed in Rudra at `84cd4da`) answers
whether Rudra READS the advert — it does, `window_from_server: true` — but §7's question is a POLICY question
and is still unanswered: *should a pool-capacity number drive the compaction trigger at all, or only Rudra's
expectation of prefix reuse, with compaction driven by the request-size limit?* D7 supplies evidence that
BEARS on it without settling it, and Rudra should have these three before answering:
1. **A pool-capacity number is a moving target.** Same budget, different lengths: stage A logged *"Budget
   10.65 GB holds 2 session(s) at this session's measured 5.04 GB"*, the unitbox run *"Budget 10.60 GB holds
   7 session(s) at ... 1.45 GB"* (`server.log:9488`). So `chains_at_full_length: 2` is a WORST CASE, and a
   trigger pinned to it is pinned to the wrong end of a 3.5x range.
2. **Exceeding capacity DISPLACES, it does not refuse** (arm 2d, three distinct full-length sessions, zero
   refusals, occupancy held at two entries, `evict` +3 for +3 stores). The displaced session re-prefills in
   full next turn — reuse CYCLES rather than erroring.
3. **The pool was never the binding constraint on real traffic**: 240/242 and 18/19 rows hit, and the run
   reached 24,850 tokens.

---

## [ ] RUDRA-WINDOW-OVERSHOOT-33381 — **RUDRA'S TO FIX, handed back 2026-12-20. Tracked here so it is not dropped; Vaayu's refusal was verified CORRECT at source and needs no change. NOT a Vaayu bug, so this is not a `[bug]` row**

**OBSERVED at source** (re-verified 2026-12-21 by reading the file, not the report):
`logs/run-2026-12-18T02-40-19Z/requests.jsonl` row index **206** of 242, ts **2026-12-19T09:57:56+00:00**,
session `0ae8093b5118-t1-a1-1`, `error.type` **`ContextTooLong`**, `prompt_tokens` **null** (as on every
refused row), message verbatim: *"prompt is 33381 tokens but this model's derived context window is 32768
tokens, leaving no room to generate. Shorten the prompt by at least 614 tokens."*

**Vaayu's side is clean and closed:** correct class, exact arithmetic (613 over the window, 614 to leave room
for one output token), an actionable remedy, `wall_s 0.0` before any GPU work, and the server survived.
**CORRECTION to `…-RESULTS.md` §6 finding 3, caught by Task 12 re-reading the rows:** it says *"the next
request on that session served four minutes later"* — **both halves are wrong.** Session
`0ae8093b5118-t1-a1-1` has NO further row in that file at all; the next row (idx 207, 2026-12-19T10:02:08Z,
**4 min 12 s** later) is a DIFFERENT session id, `0ae8093b5118-t1-a1-**2**`, and it finished **`cancelled`**,
not served. The next row to serve normally is idx 208 at 10:05:10Z (**7 min 14 s** later), session
`7dbd1981ebbd-t1-a1-1`, 5,075 prompt tokens, `tool_calls`. The survival claim stands; the recovery detail as
written does not. The refusal fires in `resolve_max_tokens`
(`vaayu/server/stopping.py:29`) at `prompt_len >= max_seq_len`, so **the advertised window is a hard wall with
no soft landing below it** — V-D step 1 established there is no 400 path anywhere between 27,803 and 32,767.

**The overshoot is Rudra's:** it was told 32,768 (`safe_window_source: data.0.safe_prefix_chain.tokens`) and
assembled 33,381. **Not reproduced by D7** — neither stage-B run carries a single error row, and the heavier
unitbox seed peaked at 24,850 tokens. **Also handed back in the same document: Rudra's own evidence records no
DECLARED context** — no `context_tokens` key and no `16384` anywhere in its evidence dirs, `32768` appears only
as `max_seq_len`/`safe_window`, and `env.window_from_server` defaults `True` (`config/schema.py:196`) so it
proves the switch is on, not which ceiling bound. The only record of the declared value for the valid arm is
the `declared-config.json` D7 wrote **by hand**. That is a Rudra instrumentation gap, not a Vaayu one.

**Where the ask lives:** `docs/2026-12-20-D7-window-servable-RUDRA-HANDOFF.md` §5 and §6.
**Close this row when** Rudra reports its assembly clamps to the advertised window (and, separately, records
the declared ceiling in its run metadata). **No Vaayu work is required or planned.**

## [ ] MAX-TOKENS-CLAMP-IS-SILENT-TO-THE-CLIENT — the server grants `min(max_tokens, max_seq_len - prompt_len)` and tells the caller nothing. **Found 2026-12-20 by D7 arm 3; LATENT — no known client trips it today, so it is filed rather than scheduled**

**MEASURED (D7 arm 3, `logs/run-2026-12-20T08-48-30Z`, rows copied to
`docs/2026-12-20-D7-artifacts/arm3/run-dir/requests.jsonl`):** at a 32,400-token prompt a `max_tokens: 2000`
ask was granted `cap: 368` and the answer came back 368 tokens with `finish_reason: "length"`. Full ladder,
one boot, same ask each time:

| prompt | `max_tokens` | `cap` granted | tokens | finish |
|---|---|---|---|---|
| 30,000 | 2000 | 2000 | 1336 | stop |
| 31,500 | 2000 | **1268** | 1268 | length |
| 32,400 | 2000 | **368** | 368 | length |

**Mechanism, read at source:** `vaayu/server/stopping.py:27-37` — `budget = max_seq_len - prompt_len`, and a
requested value returns `min(requested, budget)`. Correct arithmetic; the defect is that it is SILENT. The
server records the granted value as `cap` in `requests.jsonl`, so Vaayu's own telemetry has it, but nothing
on the wire carries it. A client sees a short answer with `finish_reason: "length"` and cannot distinguish
"the model stopped early" from "you asked for 2,000 and were given 368".

**Why it is LATENT and not scheduled (CLAUDE.md §8 reach):** it never bit in either real Rudra run —
`cap == max_tokens` on all 19 tempconv rows and all 48 unitbox rows. Rudra's asks at long context are small:
the longest real row was prompt 24,850 with an 800-token ask, **7,918 tokens of headroom**. So this is
reachable in principle by any client and unreached in practice by the only client there is.

**The open question, which is a DESIGN decision and not a bug fix:** should the clamp be surfaced, and where?
Candidates, none chosen: a field in `usage` beside the existing counters; a distinct `finish_reason`; a
response header; or "no — `requests.jsonl` is enough, and a client that cares should read `max_seq_len` off
the advert and do its own arithmetic". The last is defensible and would close this row with no code.

**Re-open / schedule condition:** any client row where `cap < max_tokens`, or a second client with a
long-context, large-`max_tokens` shape. Until then this costs a user nothing.

## [ ] PINNED-PARK-BYTES — the pinned park's byte figure: **MECHANISM MEASURED 2026-12-02**, kept open at the USER's call, ready to close on their word
The pinned host
allocator rounds every allocation up to the **next power of two**: an isolated probe (no checkpoint)
shows a pinned `torch.empty` of 28,497,920 B consuming **33,554,432 B** of `RssShmem`, reproducible at
1/2/3/4 allocations, pageable control 0; and `124 x 33,554,432 = 4,160,749,568` is the per-entry
`d_shmem` the pinned arm shows TO THE BYTE on 7 of 8 parks (124 = 62 MiniMax layers x
`key_cache`/`value_cache`, derived from `config.json`; 2,048 B per token per layer-tensor = 8 kv-heads
x 128 x 2 B bf16). **Both rivals this row carried are refuted.** (a) "transient double allocation":
the delta is persistent, byte-exact, and read from per-request `memory.stat` AFTER the request
completed, not from a 1 Hz sample. (b) "capacity length": `next_pow2(used)` coincides with
capacity-length only while `capacity/2 < used < capacity`, so a SHORT entry separates them 8x — the
warm 1,500-token park steps `shmem` by **520,093,696 B = 124 x next_pow2(1,515 x 2,048)** (`pin` pos 1
t+55 s; pos 4 the same total across two samples) against the 4,160,749,568 B capacity predicts for ANY
entry. **No non-power-of-2 `MAX_SEQ_LEN` arm is needed** — an earlier note claiming one was is wrong.
The 32 k arithmetic (`124 x next_pow2(42.09 MiB)` = 8.32 GB vs used-length 5.48 GB) closes the old
"unexplained ~2.8 GB" but is arithmetic on a pre-fix run; both MEASURED confirmations are at 16 k.
Same class as repo memory `misplaced_feature_audit` F0 (pow2 pinned-alloc waste), different site.
Nothing to build — this is a bookkeeping item. Re-open condition: n/a, it is live until closed.

**Why it is still here at all:** nothing to build — it is a bookkeeping item, carried out of HOST-RAM-CEILING when that row closed 2026-12-02 so it would not be buried in the archive. Close it whenever you are satisfied; the measurement is done.

Evidence: `docs/superpowers/specs/2026-12-02-D1-task4-hit-restore-RESULTS.md` (gitignored; this row is the durable copy). Raw artifacts: `.superpowers/sdd/2026-12-02-D1-task4-abba/`.

## ARCHIVE — rows closed 2026-12-20 (moved from `todo.md`)

**Why this section exists (CLAUDE.md §6).** D7 ran on 2026-12-20 and closed `RUDRA-CTX-COMPACTION`. Its
CLOSING VERDICT, with every number, stays in `todo.md`; the text below is the row **exactly as it stood
before the close** — the premise, the 2026-11-24 kernel table, the cost laws and the ownership split — none
of which is repeated in the verdict. Read the verdict in `todo.md` for what the row concluded, and this copy
for what it was built on. Detail: `docs/2026-12-20-D7-window-servable-RESULTS.md` (gitignored, §7).

Also archived here: `PREFIX-POOL-SESSION-IDS-VS-PREFIX-SESSIONS`, an OBSERVATION opened and closed the same
day. It is deliberately **not** a `[bug]` row — the premise behind filing it was refuted by the same run's
own data.

### [x] PREFIX-POOL-SESSION-IDS-VS-PREFIX-SESSIONS — OBSERVATION, closed 2026-12-20 as NOT A DEFECT (full text)

**What was observed, and it is real.** On the 2026-12-18 boot there were **81 distinct session ids** in
`logs/run-2026-12-18T02-40-19Z/requests.jsonl` against `PREFIX_SESSIONS = 3`
(`vaayu/server/config.py:403`), and `[Vaayu-Prefix] WARNING: prefix pool over capacity` fired **once** in
242 requests. The plan that produced D7 expected a pool-capacity defect here, and D7's spec §8 said to check
whether D1's fix already covered it before opening anything.

**The premise is REFUTED by that same run's own data** (OBSERVED, re-verified at source 2026-12-21 by
counting the rows, not by reading a report):
- `prefix_hit` true on **240 of 242 rows**;
- `prefix_match_tokens > 1000` on **178 rows**.

**Reuse did not collapse; it worked nearly everywhere.** The reason 81 ids are harmless is that they are
**per-ROLE and run SEQUENTIALLY** — the sample reads `0ae8093b5118-t1-a1-1`, `1920272f312a-architect`,
`5c2f61157ef7-breakdown`, `5c2f61157ef7-clarify` — so Rudra mints an id per subagent role, only a few are
live at any moment, and three slots suffice. **D7's stage B shows the same shape at smaller scale, MEASURED
on its own 48 rows: 12 distinct sessions, `prefix_hit` true on 48 of 48, `prefix_match_tokens > 1000` on 41,
the top five matches 22,157 / 10,967 / 10,873 / 10,723 / 10,337, and zero refusals.**

**Why no row was opened, and why D1 was not the place to look.** There is nothing to fix. **D1 was
HOST-RAM-CEILING** — unpinning the parked prefix pool — and the budget work is the **elastic prefix pool**
(`53e721a`); neither bears on slot count, so neither check would have answered the question. D7's spec §8
pointed at D1 and that pointer was wrong; the question is answered by the hit-rate data instead.

**CAVEAT, which is the whole reason this is archived rather than deleted:** the harmless verdict rests on
**sequential role execution, a property of Rudra today and not a guarantee**. **RE-OPEN CONDITION: a workload
that runs roles CONCURRENTLY** — then three slots start to bind and this must be re-measured. Handed to Rudra
as §8 of `docs/2026-12-20-D7-window-servable-RUDRA-HANDOFF.md` with that condition stated.

**The `RUDRA-CTX-COMPACTION` row follows VERBATIM, its pre-close `[~]` marker and every stale pointer in it
included — the live state of the row is the CLOSED verdict in `todo.md`, never this copy.**
## [~] RUDRA-CTX-COMPACTION — **D7 IS IN FLIGHT 2026-12-20. The `WINDOW-CONTRACT-085-GAP` stop rule is SATISFIED on both sides — V-D merged `a7182d7` (live `/health` serves `safe_prefix_chain.tokens 32768`, `binding_constraint max_seq_len`) and Rudra deleted `COLD_FIRST_REQUEST_TOKENS` at `5c78452` (`safe_window_for` → `int(32768/0.85)=38,550` → capped 32,768, trigger 27,852).** D7 is re-scoped to the ONE question that can still refute something — **is the window SERVABLE warm, with the pool populated?** The old wall-clock-against-4,690 s protocol is declared UNTESTABLE: the baseline run dir is pruned off disk, it straddled the 2026-11-24 config change, and no scenario on hand compacts (six archived Rudra runs, `compactions: 0`, peaks ~10 k/call). Design `docs/superpowers/specs/2026-12-20-D7-window-servable-design.md`, plan `docs/superpowers/plans/2026-12-20-D7-window-servable.md`. **PREVIOUS MARKER `[!]`, reason kept for the record: R1 LANDED 2026-12-19 (Rudra `3910a40`, OPEN-193), so the original blocker is GONE — but this row STAYS `[!]`, re-blocked on `WINDOW-CONTRACT-085-GAP` above: Rudra consumes the advert one factor of 0.85 off the contract, so D7 would measure a conservative read and credit the ceiling raise for it. Unblocked by Rudra's handoff §5 (Gaps 1+2, together) plus V-C observing the advert. Previous reason, for the record: its only remaining task (D7) waited on Rudra shipping R1, which was gated on D2; re-marked `[~]` -> `[!]` 2026-12-08 per CLAUDE.md §6.** A 78-min Rudra stress run on MiniMax-M2.7 spends **19 % of its wall clock on context compaction forced by `MAX_SEQ_LEN=16384`**. The ceiling can DOUBLE: flash's `S_max` is 32768 (measured on device 2026-11-24) at sdpa-16384's budget profile

**BUILD DOC for this row's remaining task (self-contained):** `docs/superpowers/specs/2026-12-20-D7-window-servable-design.md` — **MEASURE ONLY, no engine code**, approved 2026-12-20. **Its predecessor `2026-11-25-D7-verify-ceiling-design.md` is SUPERSEDED for the protocol** (its §0 box state and §8 traps still apply); that doc's "BLOCKED until Rudra ships R1, which is gated on D2" is spent — R1 shipped `3910a40`, D2 closed 2026-11-27. The new protocol is three arms at rungs 30,000 / 31,500 / 32,400 on one boot (warm pool-fits uncapped, eviction pressure, `max_tokens = 2000` Rudra-shaped), then one off-box Rudra arm at `RUDRA_BASELINE_CONTEXT_TOKENS=32768`. **~2.5 h of box time, booked by the user.**

**Handoff to Rudra:** `HANDOFF-RUDRA-CONTEXT-2026-11-24.md` (repo root, at the user's explicit request —
self-contained: both cost laws, the 1125 s decomposition, the 7 ranked Rudra asks with prices, Vaayu's own
build list V1-V5, the NOT-building table, 8 questions and a reply section Rudra fills in and sends back).
**Rudra replied TWICE (§9/§10, §11.9) and Vaayu answered twice (§11, §12). BUILD GATE LIFTED for V0.**
Rudra's §11.9: R1 is **held** pending V0 (owner-approved); its 502s match Vaayu's OOM kills to within
3-4 s and `ff20cbb4bfa5` is Rudra's own session id for Vaayu's named orphan — the OOM diagnosis is
confirmed from both sides. Rudra's stream-chunk timeout is 600 s / 300 s default, so Vaayu's 17.66 s
silences CANNOT trip it and the heartbeat cadence defect stays unprioritised. `cached_tokens` confirmed
zero-parse on `langchain_openai` 1.4.2 (`chat_models/base.py:4168,4222`). R2 now, R3 is the direction
with no date. Vaayu's §12 settled the non-streaming request as the **AGENTS.md summariser** (bare
session id, completion at 11:58:42 IST = Rudra's own `close()` time, 140 tokens, `tools: 0`) and found
[bug] EMPTY-BREAKDOWN-STOP. **§15 (posted after the A/B) tells Rudra the OOM is root-caused and was
Vaayu's, that the mitigation is live, and that R1 stays held for a NEW reason — COLD-FIRST-LONG-PREFILL-OOM
rather than host RAM. The release signal for R1 changed: it is now "a cold long first request is safe",
not "V0 landed".**
**Earlier state, for the record:** Vaayu's §11 carries three
corrections (the two OOM kills, the one orphaned request per run, and "42/42 no crash" as survivorship
bias), the refutation of Rudra's `stream: false` theory for the compaction calls (all three streamed:
324/328/326 chunks — but max silence 16.96 / 17.66 s against a 10 s keepalive), the `cached_tokens`
decision, and the request that **Rudra HOLD R1 until HOST-RAM-CEILING is fixed**. **Nothing builds until
Rudra answers §11.8 (Q9-Q13).** Build order now: V0 (memory) -> R6+R2 (Rudra wiring) -> V3
(`cached_tokens`) -> R1 -> V1 (verify ceiling) -> R5/R3.

**Evidence:** `logs/run-2026-11-24T03-22-54Z` (42 requests, snapshot kept at
`/tmp/.../snap`). Rudra ran off-box (`client.forwarded: true`), so only Vaayu's own telemetry was
available — no prompt text, by design (`logs-are-a-support-artifact`).

**What the run actually costs (non-overlapping, 4690 s span, server 97 % busy, strictly serial, N=1):**

| block | s | share |
|---|---|---|
| decode, normal turns (0.504 s/token) | 2220 | 47 % |
| decode, 3 compaction summaries (~600 tok each) | 885 | 19 % |
| prefill, new-position compute (6.70 ms/position) | 763 | 16 % |
| prefill, fixed per request (16.4 s x 41) | 672 | 14 % |
| idle (Rudra think/tool time) | 150 | 3 % |

**Two cost laws, both fitted on this run (rms 2.1 s over 41 requests):**
- `TTFT = 12.8 s (per-request expert disk read) + 3.6 s (first chunk's 256-expert visit) + 6.70 ms x new_positions`
- `decode = 0.504 s/token` flat (exp_disk 0.270 + compute 0.200), `gb_tok` 2.62 of a 4.40 GB working set,
  expert cache 25 % RAM / 29 % VRAM. **At the floor** — consistent with `minimax-vram-tier-refuted` (2026-10-16)
  and ATTN-AB (flash's 2.4x bigger tier moved `gb_tok` 0.08 %).

**`prefill_chunk_size` is NOT a lever — checked and discarded.** 88 new positions cost the same 3.6 s as a
full 512 chunk, which looks per-chunk, but 23 chunks cost 81.6 s not 23 x 3.6 + tokens: the per-chunk floor is
paid ONCE because module-list chunk retention already works (row 45). Only the 3.6 s is chunk-count-bound.

**The compaction block.** 3 requests, ptok 11750 / 10123 / 7465, `prefix_match_tokens = 7`, `finish = stop`,
out 555 / 595 / 595, wall 372 / 385 / 368 s = **1125 s**. Each is preceded by a chain that had grown to
14340 / 12818 / 10172 tokens against `cap = max_seq_len - prompt_tokens`, and followed by a shorter chain that
also matches 7 — the summarize-then-restart signature. Inferred from shape, not from text.
With the 7 other full-miss requests the full-miss block is **39 % of busy time**; 42 % of all prompt positions
sent (113911 of 269083) were re-prefilled.

**The lever this row exists for — and ATTN-AB already named it.** That row closed `sdpa` as 2.2 % FASTER than
`flash_attention_2` on decode, measured `reserve_gib` 8.77 vs 4.69 (−4.08 GiB), and said: *"Flash's real
advantage is the LARGER DERIVED CONTEXT at the same reserve, which this probe deliberately did not measure
(`MAX_SEQ_LEN` pinned). If that pin is ever removed, re-open the choice."* **This run is that case.** The
4.08 GiB sdpa charges as score buffer (48 heads x 512 chunk x 16384 keys x 10.9 B/elem = 4.09 GiB, which is
most of the 8.77 GiB reserve's 4.89 GiB non-KV half) is worth ~17250 tokens of KV at the measured
248 KiB/token. Raising `MAX_SEQ_LEN` on `sdpa` cannot be paid for: `pinning_budget` is 4.04 GiB against a
`protected pin demand` of 3.26 GiB, so +2.18 GiB of KV (16384 -> 25599) would push non-expert weights back
onto the stream.

**MEASURED ON DEVICE 2026-11-24 — five boots, both kernels.** A boot costs ~30 s (experts stream on
demand, so the plan line lands 15 s in), so this is cheap to redo. `config_local.py` was restored
byte-identical afterwards (md5 9492216337655e0781ce2a110369fd38).

| arm | kernel | `MAX_SEQ_LEN` | got | `S_max` | reserve GiB | pinning GiB | expert RAM GB | expert VRAM GB | MoE cache | prefix GB |
|---|---|---|---|---|---|---|---|---|---|---|
| run 08-13 | sdpa | 16384 | 16384 | 26111 | 8.77 (KV 3.88) | 4.15 | 9.92 | 3.21 | 45/62 | 12.47 |
| A | sdpa | unset | **8192** | 26620 | 4.79 (KV 1.94) | 8.22 | 16.16 | 7.56 | all 62 | 6.21 |
| B | flash | unset | **8192** | **32768** | 3.50 (KV 1.94) | 9.52 | 16.23 | 8.95 | all 62 | 6.19 |
| C | flash | 16384 | 16384 | 32768 | 4.69 (KV 3.88) | 8.33 | 9.99 | 7.69 | all 62 | 12.21 |
| D | flash | 32768 | 32768 | 32768 | 8.56 (KV 7.75) | **4.45** | 9.12 | 3.53 | 49/62 | 13.09 |
| E | sdpa | 26620 | **REFUSED** (`VramPlanError`, exit 3) | — | — | — | — | — | — | — |

- **flash's ceiling is 32768; sdpa's is ~26.1-26.6 k.** Neither is the model's limit — `position_limit` is
  `max_position_embeddings` = 196608, so both come out of `solve_max_seq_len`, i.e. both are VRAM-bound.
  flash's lands exactly on a 512-token chunk boundary (64 x 512) and did not move across three boots;
  sdpa's lands mid-period and DRIFTS with free VRAM — arm E pinned the 26620 arm A had just derived and
  the next boot refused it. That refusal exits 3, and `RestartPreventExitStatus=3` in `vaayu.service`
  leaves the unit `failed` with no auto-restart: **a too-large `MAX_SEQ_LEN` takes the box down until a
  human runs `systemctl start`.** Pin a chunk boundary, not an `S_max` read off an earlier boot.
- **flash at 32768 costs what sdpa costs at 16384** (arm D vs the 08-13 run): pinning 4.45 vs 4.15 GiB —
  both clear the 3.26 GiB protected floor — expert VRAM 3.53 vs 3.21 GB, 49/62 vs 45/62 layers cached.
  **2x the context ceiling for flash's measured +2.2 % decode and nothing else.**
- **CORRECTION, this paragraph used to say "on `sdpa` the context cannot be raised AT ALL". That was
  wrong.** The planner does not stop at the 0.78 GiB of slack over the protected floor: it pays the larger
  score buffer and KV out of the expert VRAM tier, which sits ABOVE that floor. sdpa validates to ~26.1 k.
  The real sdpa penalty is the smaller, drifting ceiling plus less budget at any shared context — arm C vs
  the 08-13 run, same 16384: reserve 4.69 vs 8.77 GiB, pinning 8.33 vs 4.15, expert VRAM 7.69 vs 3.21 GB
  with no partial-caching restriction at all. (That bigger tier is NOT a speed claim — ATTN-AB measured it
  moving `gb_tok` 0.08 %, and `minimax-vram-tier-refuted` settled it.)
- **NEW RISK at 32768, absent at 16384:** one full-length prefix entry is 32768 x 248 KiB = 7.75 GiB, so the
  13.09 GB prefix budget holds ~1.7 of them where 12.47 GB held ~3.2 at 16384. With `PREFIX_SESSIONS=3` the
  pool can now go over capacity and evict — which the 03-22 run was proved NOT to be doing (no capacity
  warning). Watch `[Vaayu-Prefix] WARNING: prefix pool over capacity`; compress-on-evict (Plan I, 9-bit) is
  the existing mitigation and needs >= 2 sessions over budget to engage.

**Ownership split — neither side alone clears the block (1125 s).** Vaayu owns the CEILING: a prompt over
`max_seq_len` is `ContextTooLong` -> 400 (`server/stopping.py:29`), so Rudra cannot opt out of compacting.
Rudra owns the APPROACH to the ceiling and the PRICE of each compaction; at any ceiling, chains still grow
(~1806 tokens/turn here) and compaction still fires. Estimated on this run: Vaayu alone (3 compactions -> 1)
saves ~750 s; Rudra alone (summary output capped ~250 tok instead of 555-595, and summarising a WINDOW
instead of the whole 7.5-11.8 k history) saves ~627 s; both together leave ~166 s, i.e. **~959 s of 1125 s
(85 %)**. They are not additive — each shrinks what the other can still save.

**Tasks**
**Measured 2026-11-24 (evidence this row's premise rests on, not an open task).** Plan line read on both kernels, `MAX_SEQ_LEN` unset and pinned (table above).
      flash loads on MiniMax (`✅ Attention implementation: flash_attention_2`, 0.00 B/score-element);
      its `S_max` is **32768** against sdpa's 26111-26620. Note the UNSET derivation is 8192 on BOTH
      kernels — `plan_vram` derives "largest context whose predicted peak fits the reserve FLOOR", so
      unsetting `MAX_SEQ_LEN` HALVES today's context. The ceiling must be pinned, not derived.
- [~] **PIN IS LIVE 2026-11-24** — `config_local.py` now `ATTN_IMPLEMENTATION = "flash_attention_2"` +
      `MAX_SEQ_LEN = 32768` (the kernel is NAMED, not `None`: a silent fall back to sdpa would pair this pin
      with sdpa's 26620 and exit 3). Boot `logs/run-2026-11-24T10-45-20Z`: flash active, 0.00 B/score-element,
      `max_seq_len=32768` validated against `S_max=32768`, reserve 8.56 GiB (KV 7.75), **pinning 4.12 GiB**
      over the 3.26 GiB protected floor, expert VRAM 3.2 GB restricted to 44/62 layers (the old sdpa-16384
      run: 3.21 GB, 45/62 — so the tier is UNCHANGED and none of flash's freed VRAM went to it), prefix
      12.92 GB, loaded in 18.0 s. `/v1/models` advertises `max_seq_len: 32768`. **The re-run is what is left.**
      Pin margin: this boot solved 32768 with pinning 4.12 vs arm D's 4.45 GiB at 12.71-12.72 GiB free VRAM,
      so the headroom really is under one 512-token chunk — see the config comment.
- [ ] Re-run the same
      Rudra scenario. At 32768 the three chains that compacted (14340 / 12818 / 10172 prompt tokens plus
      ~600 out) never reach the cap, so the prediction is the WHOLE 1125 s block goes, not two thirds:
      −1125 s + 68 s of flash decode tax (6159 tokens x 2.2 % x 0.504 s) = **−1057 s of 4690 s, −22 %
      wall clock.** -> verify: zero requests with `prefix_match_tokens <= 10` and `finish=stop` and
      `tokens > 400`; no prefix-pool-over-capacity warning; decode within +3 % of 0.504 s/token.
- [ ] **Blocker on the Rudra side, and it is the whole ownership point:** Vaayu raising the ceiling changes
      nothing unless Rudra's own compaction trigger follows it. Vaayu already advertises `max_seq_len` on
      `/health` and `/v1/models` (`server/app.py:670,723`) and Rudra queried `/v1/models` 3x in the 03-22
      run — so confirm Rudra reads that field rather than a hardcoded 16 k before crediting this row with
      the −22 %.

**Stop rule:** do not re-open the MiniMax expert VRAM tier (SETTLED 2026-10-16, reconfirmed by ATTN-AB from
the opposite direction). This row is about CONTEXT, not about the tier.

## ARCHIVE — the 15 closed rows removed from `todo.md` 2026-12-10, VERBATIM

**Why this section exists.** The USER asked for `todo.md` to hold only pending work, so every closed
row was removed from it. The text below is those rows exactly as they stood in `todo.md` at `d3e3bd6`,
and for most of them it is **the only copy of the CLOSING VERDICT** — the dated archive sections
further down this file hold each row's *pre-close* problem statement, written before it was fixed, and
do NOT carry the verdict, the commit or the numbers. So eleven of these rows now appear TWICE in this
file: the problem below its old dated heading, the verdict here. Four of them
(`PREFIX-RESTORE-UNGATED-ON-DENSE`, `PREFILL-CANCEL-SERVES-500`, `MIDSTREAM-ERROR-SERVES-HTTP-200`,
`ELASTIC-TIER-MINIMAX`) had no archived row of their own in any dated section — two of them are
MENTIONED in other rows' bodies (`PREFILL-CANCEL-SERVES-500` and `MIDSTREAM-ERROR-SERVES-HTTP-200`
appear in the SIGNAL-STOP-IGNORED and 2026-12-07 archives), but their own text was nowhere, so this is
its only copy outside `git log -p -- todo.md`.

Rows, in the order they stood in `todo.md`: `[bug] FIELDS-ACCEPTED-UNREAD`, `DOCS-README-REWRITE`, `[bug] PREFIX-RESTORE-UNGATED-ON-DENSE`, `[bug] CACHED-TOKENS-ONE-LENGTH-OVERREPORT`, `[bug] PREFILL-IGNORES-CANCEL`, `[bug] PREFILL-CANCEL-SERVES-500`, `[bug] MIDSTREAM-ERROR-SERVES-HTTP-200`, `[bug] PREFIX-HIT-DECOMPRESS-BEFORE-GUARD`, `[bug] BUDGET-GUARD-SHORT-CIRCUITS-ON-EFF`, `CACHED-TOKENS`, `SAFE-WINDOW-ADVERT`, `[bug] SAFE-PREFIX-CHAIN-UNCOMPRESSED-OPTIMISTIC`, `ELASTIC-TIER-MINIMAX`, `OOMD-KILL`, `SVC-REGRESSION`.

---

## [x] [bug] FIELDS-ACCEPTED-UNREAD — **Closed 2026-12-10, FIXED and MERGED to `main` as `--no-ff` `be4a977`** (12 commits `d315ff5..8d6c2bd`, branch deleted, NOT pushed; suite **4900 passed / 94 skipped / 0 failed** and collect-only **4994** on the MERGED tree, `config_local.py` md5 unchanged). The server now READS the four fields it declared and ignored: `n != 1`, a constraining `tool_choice` and an out-of-range `seed` (`[-2**63, 2**64-1]`, torch's own limit) are refused with a **400** + a `requests.jsonl` refusal row; `tool_choice: "none"`, per-request `kv_cache_mode` and per-request `drafter_model_path` are NAMED on the wire (body `warnings` array + one SSE `: warning`) instead of swallowed; and `seed` is HONOURED. **Two premises this row asserted were WRONG and are withdrawn:** `n` was never unread (a pydantic validator already refused it with a 422, so `documentation/server.md`'s old line was TRUE — four fields, not five; the user ruled to keep the move to a 400 for the error-body shape and the missing refusal row), and the on-device acceptance's "two `seed: 42` requests return identical ids" is FALSE as written — not a seeding bug: all 48 pre-draw RNG states are identical, but request 2 is a prefix-cache HIT and request 1 a cold MISS, so 48/48 probability vectors differ; with `ENABLE_PREFIX_CACHE=False` both are bitwise identical. **The user ruled DOCUMENT-THE-LIMIT, NOT BYPASS** (a declined restore costs a cold prefill; a HIT is 7.0 s against 82.3 s cold on the 70B), so the page now promises only that the same seed starts the same draws and that two seeded requests match only when the model does the same work for both. The review also caught that an unbounded `seed` had created a NEW client-reachable **500** (`ValueError: Overflow when unpacking long long`) on the frame Rudra reads as non-transient — fixed in the route, not with a pydantic bound. **Still parked, named here so they are not dropped (§6):** `_note_if_never_admitting` can no longer fire under all-seeded traffic, and a seeded head burns the whole `batch_wait_s` window — both unreachable at `MAX_BATCH_SIZE = 1`, re-open with backlog #37. Also banked: the batch-exclusion half runs zero instructions at the shipped default (unit tests are its only coverage). Full text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-10". Detail: `docs/2026-12-09-seed-divergence-ROOTCAUSE.md`, `docs/2026-12-09-fields-accepted-unread-acceptance/`.


## [x] DOCS-README-REWRITE — README is a short overview; detail lives in `documentation/`, checked page by page against the code (2026-12-01)
Docs-only plus comment-only edits to `vaayu/server/config.py`; no knob or plumbing (CLAUDE.md §8: n/a).
- [x] README.md: what Vaayu is / does / how it works / must-knows / tested models / quick start / doc links (keeps the strings `tests/test_docs_reporting.py` checks)
- [x] new `documentation/README.md` (index), `parameters.md` (library args), `log_reference.md` (run-log fields); history pages to `documentation/history/`
- [x] user pages rewritten in plain language; private tailnet IP/host names removed from `remote-access.md` (still in git history)
- [x] claims fixed against code: DELETE_ORIGINAL default, AUTO_PREFIX_MATCH scope (`prefix_cache.lookup()`), no EAGLE option, `generate()` returns a tensor,
  markerless tool calls stream as `content`, prefill heartbeat is a CHUNK, `/v1/models` key is `speculative`, ignored request fields, session_id in examples
- [x] verified: links/anchors 0 broken; `test_docs_reporting` + `test_docs_speed_knobs` assertions pass via a stdlib shim (no pytest on the Mac); install/start NOT run on device
- [x] [bug] server accepts request fields it never reads — **PROMOTED 2026-12-09 to its own row `[~] [bug] FIELDS-ACCEPTED-UNREAD` above** (it is a serving defect, and the bullet under-counted: FIVE fields, not four — `n` was missing)
- [ ] [bug] `tune_advisor.py` defaults `MODEL_PATH` to a developer-machine path; the docs pass it explicitly
- [ ] stale text outside `documentation/`: `install.sh` header (`uv venv` makes `.venv`, service installer expects `venv`), `setup.py` description


## [x] [bug] PREFIX-RESTORE-UNGATED-ON-DENSE — **Closed 2026-12-09, FIXED. Option (A) BUILT, unit-pinned against the four measured arms, and ACCEPTED ON DEVICE 4/4 with ZERO declines.** Both halves are shut: half (2) (the `lookup` + `_adopt_prefix_hit` `try/except` at both call sites, with `record_declined_restore(m, counted_hit=True, …)`) on 2026-12-08; half (1) — dense's unpriced compressed rebuild — today.

**WHAT SHIPPED, in `_admit_prefix_restore` (`vaayu/vaayu_base.py:6279`).** (1) `tier is None` is gone from the early return; the other three clauses (no shape, no CUDA, an elastic tier) are kept. `_vram_shape` is assigned at `3165`, INSIDE `if device.startswith("cuda") and torch.cuda.is_available():` at `2942`, so a shape implies a CUDA run device and dropping the clause adds **no CPU-compute exposure** — checked, not assumed. (2) A tier-less load prices the **DELTA**, `max(0, rebuild_need - prefill_need)`, and DECLINES when it plus the margin exceeds driver-free VRAM: with no tier there is nothing to evict, so decline is the only action available. (3) `retention` is **0 by construction** on that path, never read off a tier — exact, because a dense load's `_expert_tier_planned_budget` IS 0, and it keeps "a dense load reaches for no tier figure" true. (4) A **zero delta returns True without reading the driver at all**: nothing new is being asked for, so a margin free VRAM cannot cover must not decline it. (5) **MARGIN DECISION, as this row required it be stated: a non-zero delta carries the FULL hardware margin, 214,748,364 B** — `tier_margin_bytes(injection_bytes=0, …)` falling back to `_RESIDENCY_FIRST_PIN_MARGIN_BYTES` (`vaayu_base.py:746`), computed by RUNNING the repo's own code on a dense index, not read off a doc. Same card and allocator as the tier path, and one code path instead of a second constant. The two sibling `_elastic_tier` early returns (`6239` `_rebase_expert_tier`, `6503` `_refund_expert_tier`) are UNTOUCHED — they are tier BUDGET operations, meaningless without a tier.

**THE OBVIOUS FORM WAS NOT BUILT, AND A MUTANT PROVES THE TESTS CATCH IT.** Letting the body compare `need = max(prefill_need, rebuild_need)` + margin against `torch.cuda.mem_get_info()[0]` DECLINES the 70B's working prefix HIT: 3,484,346,172 + 214,748,364 = 3,699,094,536 against a driver-free of only **904,724,480**, because PyTorch held **15,015,608,320** reserved-but-unallocated and `mem_get_info` is a DRIVER call that cannot see it — bug 11a's trap one level down, which `_assert_context_fits` routes around via `admission_headroom`. Mutated the shipped line to `delta = need` and re-ran: **5 failures, including `test_a_tier_less_load_admits_every_measured_dense_arm[t2-cross]`**, printing `rebuild excess 3323 MiB + margin 205 MiB over driver-free 863 MiB`. Second mutant (margin → 0): fails the boundary test, moves no arm's verdict. Both reverted, `vaayu_base.py` diffed byte-identical to pre-mutant.

**ALSO FIXED IN THE SAME COMMIT, because (A) makes it load-bearing: the rebuild TRANSIENT no longer under-prices the real peak.** The derived 24 B/element measured SHORT — **27.1876 B/elem at `n_kv_layers`=16, 29.0949 at 80** — i.e. optimistic, the OOM direction, on both measured dense geometries. **A flat multiplier was REJECTED ON EVIDENCE, not taste:** the measured ratio RISES with `n` (1.1328 at 16, 1.2123 at 80; the two points fit `entry*(6.678/n + 0.007447)`), so even a 1.25× factor already fails at `n`=126, a real dense size. **Shipped instead: 28 B/element (7/n of the entry) PLUS entry/128** — each term dominates its measured counterpart, so the charge over-prices at both geometries and stays an over-price at every `n`, without claiming a two-point fit is a law. **ROUTE TAKEN, as the row required saying: raised the constant per the measurement AND added an n-independent term — not a blanket margin.** Measured on device it over-prices the real allocator peak by **+4.83 % at all four arms** (456,104,960 → 478,121,472 and 890,200,576 → 933,172,992 at n=16; 59,169,280 → 62,026,752 and 240,156,160 → 251,761,152 at n=80), where the old 24 B form was BELOW the measured peak on **all four** (ratios 0.8828 / 0.8828 / 0.8249 / 0.8249). **The true form in `n` stays UNSETTLED and is not claimed** — it needs a third dense `n_kv_layers`, and there is no third dense checkpoint on this box (§5).

**THE TRANSIENT RAISE IS SHARED ARITHMETIC, SO IT TOUCHES MoE TOO — SAID PLAINLY, AND NOT GATED ON DEVICE.** The term lives in the one guard both paths run, so on ANY load with a tier a compressed prefix HIT is now charged more: the rise is `entry*(1/n + 1/128)`, which against the old `entry*(1 + 6/n)` is **+2.18 % on MiniMax-like n=62**, +1.89 % at n=80, +5.11 % at n=16. **This box's live config reaches it** — `config_local.py` sets `PREFIX_COMPRESS = 9` with a MiniMax `MODEL_PATH`. The direction is the SAFE one (over-price, so decline-or-evict rather than OOM) and on a tiered load the ordinary consequence is that the guard evicts a little more expert tier before admitting, not a refusal; but a BORDERLINE MoE HIT that previously admitted could now decline, costing a full prefill. **NOT measured on device: no MiniMax arm was run for this change**, and no standing gate can cover it — `tests/test_fused_exl3_gate.py` sets `enable_prefix_cache=False` (verified in source at `:132`) so no HIT reaches the guard there, and `tests/test_dense_gate.py` never passes `prefix_compress`. What would settle it: one MiniMax-M2.7 two-turn compressed-HIT arm under the 28 GiB cap, comparing the `[Vaayu-VRAM] prefix restore admitted` line's `need` and tier cut against `main`'s. Un-run here because this row's scope and its user decision were the DENSE hole; the exposure is recorded rather than discovered later.

**ON-DEVICE ACCEPTANCE: 4/4 ARMS ADMITTED, `declined_lines` EMPTY on every arm.** Rig: the validated 2026-12-09 probe plus ONE pass-through counter on `torch.cuda.mem_get_info`, recorded per guard call — needed because the new branch admits SILENTLY, so a passing arm would otherwise prove only "nothing broke": **0 reads = returned before any driver read, 1 read = priced a non-zero excess**. Artifacts `docs/2026-12-09-dense-prefix-delta-acceptance/` (`README-ACCEPTANCE.txt`, the four arms, four `server-run-dir-*` copies because `logs/` is pruned). Every figure below was read off the arms' own `result.json` by the controller, not taken from a report.

| arm | `tier_present` | driver-free at admit | excess | guard driver reads | turn-2 HIT `ttft_s` |
|---|---|---|---|---|---|
| t1 (1B, cap 32,766) | false | 10,748,559,360 | 0 | **0** | 0.2649 |
| t1-cross (1B, cap 63,951) | false | 8,900,968,448 | **345,954,960** | **1** | 0.5264 |
| t2 (70B, cap 1,986) | false | 3,028,942,848 | 0 | **0** | 3.1373 |
| t2-cross (70B, cap 8,061) | false | **986,972,160** | 0 | **0** | 3.6510 |

**`t1-cross` is the arm that proves the new code is LIVE and not inert** — pre-change the guard read the driver ZERO times there; here it priced 345,954,960 + 214,748,364 = 560,703,324 against 8,900,968,448 and admitted. **`t2-cross` is the arm the change was written FOR:** delta 0, so it reads nothing and the HIT lands in **3.6510 s** against the 80.171 s the wrong form would have cost. Pre-change references on the same arms (2026-12-09): 0.533 s and 3.685 s — **both preserved**. All three premise oracles hold on all four arms: a `[Vaayu-Prefix] HIT session=…` line, `requests.jsonl` `prefix_hit: true` on turn 2 (`false` on turn 1), `decompressions` 0 → 1; plus `verdicts_all_from_original` true and `engine_prefix_hit_counter_rose` true. cgroup `oom_kill 0` on every arm; the 70B arms peaked 26.78 / 26.75 GiB against the 28 GiB cap.

**LIMIT, STATED RATHER THAN HIDDEN: the DECLINE itself is UNEXERCISED ON DEVICE.** No dense geometry on this box produced an excess big enough to exhaust driver-free — t1-cross, the only non-zero-excess arm available, cleared the bar by 8.34 GB — so the `return False` branch and its `[Vaayu-VRAM] prefix restore declined: no expert tier to evict …` print rest on the unit tests alone. That is CONSISTENT with the measurement that chose option (A): the pricing path fires only when free VRAM is genuinely short. Second limit: the live guard's own `transient` / `rebuild_need` / `need` were never PRINTED on any arm (it prints only on a decline), so the live figures above are recomputed from the shipped constants and bounded against the measured allocator peaks.

**§8, ANSWERED UP FRONT, NOT ASSUMED. NO NEW KNOB.** `PREFIX_COMPRESS` already exists (`vaayu/server/config.py:386`, default `None`), is plumbed (`__main__.py:33` → `app.py:63` → `app.py:772` → `from_pretrained`) and is documented (`vaayu/server/README.md:139`) — all four re-verified in source today. **Reachable in the server's real one-at-a-time mode:** all four arms ran through `server.app.create_app` over real HTTP, and the dense HIT site is `speculative_generate`'s lookup at `7999` (dense resolves `use_prompt_lookup="auto"` → True, `1702-1727`, so `generate`'s site at `7606` is dead on dense, and `batched_generate`'s at `8427` is N>1 and deliberately unwired). **Nothing banked.** `documentation/TUNING.md` gained the dense paragraph IN THE SAME COMMIT. Measured cost of a wrong decline, for the record: TTFT 0.533 → 10.875 s on the 1B (20.4×) and 3.685 → 80.171 s on the 70B (21.8×).

**EVIDENCE, all re-run FOREGROUND by the controller at this tree.** Suite **4840 passed, 94 skipped, 0 failed** in 388.25 s; collect-only **4934** = the 4829 / 4923 floor measured at `919bf23` + **11**, every one of them in `tests/test_admission_tier_eviction.py` (4 `…admits_every_measured_dense_arm`, 4 `…rebuild_charge_covers_the_measured_peak_on_every_arm`, 3 single-case). Six cgroup/basis tests **52 passed**. `config_local.py` md5 `26ea0f4ddb0c240ddeffca9f7318684b (was `caae6ccf7fd13745458e96b3e3909b79` until 2026-12-19, when V-B corrected a stale comment in it; comment-only, no knob moved)` UNCHANGED. Dense gates: 1B **8 passed, 7.18 s, ppl 11.90**; 70B-exl3 **8 passed, 170.15 s, ppl 8.87**, causality max|d| `0.000e+00` — both exactly at their floors. **TDD red verified first-hand** by running the new tests against `HEAD:vaayu/vaayu_base.py`: **6 failed, 148 passed** — the 3 parametrizations of the re-pinned rebuild test plus `…prices_only_the_rebuilds_excess`, `…decline_touches_no_tier_state`, `…covers_the_measured_peak…[t1-cross]`. **The four `…admits_every_measured_dense_arm` cases PASS at HEAD too** (the pre-change guard no-op'd to True): they are the no-regression half, and mutation — not a red run — is what makes them bite. The suite's trailing `ResourceWarning: unclosed file …/sessions/*.log` is PRE-EXISTING, not this change. Full pre-close text of this row: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-09".

**TWO TESTS RENAMED, one because this change made its name a lie.** `test_a_dense_model_admits_without_reading_cuda` claimed dense never touches the driver; after this change it passed only BECAUSE the excess is 0 at its cell. Renamed `test_a_dense_restore_that_asks_for_nothing_new_reads_no_cuda`, and its premise is now **ASSERTED** so it cannot go vacuous. Also `test_restore_is_a_noop_without_a_tier` → `test_restore_without_a_tier_is_a_noop_for_an_uncompressed_entry` (body unchanged — its call is `compressed=False`, so there is no rebuild and no excess).

**STILL PARKED, NOT DROPPED (CLAUDE.md §6).** Minors **(c)** a raising peek counted as a `decline`; **(d)** the peek→lookup TOCTOU (library-only; the server is one-at-a-time under `BatchScheduler._run`); **(e)** `n_kv_layers <= 0` dropping the transient (unreachable by construction today); **(f)** `_bf16_bytes_per_elem = 2` a literal where `shape.elem_bytes` is one attribute away; **(j)** the guard tests omitting the n=10 fused-EXL3 shape; and the counter-ordering minor (a raise from `_select_locked` BEFORE `lookup` increments `hits` would drive two counters low on a path nothing has ever hit). Full text of each is in `todo-backlog.md`'s "ARCHIVE — rows closed 2026-12-09". **Re-open condition:** any of them on a path a user actually reaches, or — for (j) — when the fused-EXL3 prefix-HIT path gets on-device coverage at all; that COVERAGE HOLE (the fused-EXL3 gate runs with `enable_prefix_cache=False`) is recorded in the floor section above and is NOT closed by this work.

## [x] [bug] CACHED-TOKENS-ONE-LENGTH-OVERREPORT — Closed 2026-12-08, FIXED, offline TDD, confirmed on device at the wire BEFORE and AFTER. **The row's own scope was WRONG and is corrected: this was never one-length-only.** The over-report needs only (1) a match that consumes the WHOLE pooled entry and (2) a prompt strictly longer than it, so `_adopt_prefix_hit`'s `prompt_len - 1` clamp never fires — no cache class appears in either condition. A stored entry always holds `len(token_ids) - 1` positions (the last sampled token was never fed) and `crop` is length-only with its own `min`, so (1) asks for one position more than exists and silently gets the shorter cache. A one-length / recurrent entry is served by NOTHING BUT a whole-entry match, which is why the row found it there; an ordinary entry hits it whenever the next prompt carries the previous reply in full. **So the row's "non-one-length caches (dense, MiniMax) are unaffected", and the same sentence in `vaayu/server/README.md` and `documentation/server.md`, were all REFUTED** — measured as the same +1 on a real `FP8DynamicCache` with `cache_is_one_length` False. **On-device wire arm (Llama-3.2-1B, real server app, prefix cache on, `auto_prefix_match=False`, two turns on one session id, turn 1 allowed to FINISH at `max_tokens=96` / `finish_reason: stop`; stored entry 66 ids / cache holds 65, raw match 66, `prompt_tokens` 81):** before, wire `cached_tokens` **66** and `HIT match_len=66/81 — prefill only 15 new positions` against 65 served; after, **65** and `match_len=65/81 — prefill only 16 new positions`, 16 being the truth. The existing dense gate never saw it because `GREEDY_TOKENS = 8` cuts the reply mid-text and the match then stops one short of the entry (57 of 58). **Reachability, tokenizer-only (no weights):** Llama-3.2-1B's template reproduces the stored entry verbatim (match 61 of 61 stored, prompt 76) so the shape is reachable on DENSE; Qwen3.6-35B stops at 18 of 38 and MiniMax-M2.7 at 45 of 64, and on Qwen3.6, being one-length, the store would REFUSE such a turn as a recurrent partial miss rather than over-report it. Neither of those two was booted. **The fix, one correction at the source reaching all FIVE reported surfaces:** `_adopt_prefix_hit` ASKS the cache what it kept after `kv.crop` (`adopted = kv.get_seq_length()`), hands the difference back to the store's counter via the new `PrefixCacheStore.record_adopted_match(matched, adopted)` (beside `record_declined_restore`, the existing precedent; `hits` and `declines` do not move, only the token count) and RETURNS the adopted length; `enqueue_truncate` gets the adopted length too (equivalent today — it early-returns on `match_len >= nrec` and `nrec` is already the cache's length — but it is the contract that makes it equivalent). Surfaces: wire `cached_tokens`, `requests.jsonl` `prefix_match_tokens`, `new_positions` (and `stallwatch.py`, which reads it), `matched_fraction`, and BOTH `[Vaayu-Prefix] HIT … prefill only N new positions` lines. **The forward was always right** — the engine prefills `input_ids[:, kv.get_seq_length():]` — so only the figures moved and the bitwise gate holds the ids. **Ten new tests, all offline, 6 of their assertions seen to FAIL against the unfixed `vaayu_base.py` + `prefix_cache.py`:** `tests/test_cached_tokens.py` +7 (the wire figure against the adopted cache's own length, through the real store and the real `_adopt_prefix_hit`, over BOTH cache kinds × continuation / minimal-extend, plus exact-resend ×2 and a partial match); `tests/test_prefix_hit_bitwise_gate.py` +1, a THIRD shape `continuation` — **its two shapes were both blind to this**, its `_turns` having deliberately forced turn 2's first new token AWAY from the sampled one with a comment calling the collision "a reason that is not a defect", and its own `assert restored.get_seq_length() == match` then fails 64 vs 65; `tests/test_speculative_prefix_reuse.py` +1 for the HIT LOG LINE on the whole-entry shape through the real `speculative_generate` (the path a dense load always takes); `tests/test_prefix_restore_decline.py` +1, plus its `_Kv` fake REPAIRED — its `crop` recorded the call but never moved `seq_len`, so the fake claimed 10 positions after a crop to 11 and the honest new answer (10) broke the old clamp assertion. **`tests/test_one_length_cache.py` already asserted both numbers and was GREEN** (`matched == 4`, then `got.get_seq_length() == 3`): the discrepancy was written down and nothing tied it to a reported figure. **Verification:** suite **`4745 passed, 94 skipped, 0 failed in 395.11s`** (floor `4735` / 394.10s), collect-only **4839** against a floor of **4829** re-measured in a clean worktree at `d705e06` (+10 exactly); `config_local.py` md5 `26ea0f4ddb0c240ddeffca9f7318684b (was `caae6ccf7fd13745458e96b3e3909b79` until 2026-12-19, when V-B corrected a stale comment in it; comment-only, no knob moved)` unchanged; `test_dense_gate.py` 8 passed on Llama-3.2-1B (6.26 s, ppl 11.90) and 8 passed on Llama-3.3-70B-exl3 (183.06 s, ppl **8.87**), all three prefix figures identical to the 2026-12-02 record (cold 0, continuation 57/74, exact replay 49/50); `test_fused_exl3_gate.py` 3 passed on Qwen3.6-35B (23.99 s — that gate boots with `enable_prefix_cache=False`, so it is a MoE smoke here, not a test of this fix); MiniMax-M2.7 NOT booted (module-list forward untouched; its cache class is covered offline). **CLAUDE.md §8:** (1) **no knob** — a reported count is correctness, not policy, so nothing in `vaayu/server/config.py`; (2) nothing new to plumb, the corrected counter is the one `engine._prefix_matched()` already reads and both response builders already ship; (3) **reachable at N=1, the server's only mode, and MEASURED there** (the before/after arm is the real server over the wire) on dense and by construction on any one-length / recurrent model; (4) banked: `run_batch`'s call site is N>1 and worth zero today, the counter being process-wide, as the closed CACHED-TOKENS row already recorded. **Docs corrected** (claims this change falsified): `vaayu/server/README.md` and `documentation/server.md` (known-bug sentence replaced by the behaviour, the "recurrent-only" scope dropped, stale `vaayu_base.py:7507` → `:7653`), `cached_prompt_tokens`' docstring (same pointer, and the clamp re-described as the BACKSTOP it now is — it still covers process-wide inflation), `prefix_cache.py`'s `stats()` "NOTE on precision" (it said `saved` over-reports by at most 1 per hit; it now over-reports by nothing), and the stale pointers in `tests/test_cached_tokens.py` and `tests/test_dense_gate.py`. **Left undone, deliberately:** no standing ON-DEVICE gate for this shape — the dense gate's `GREEDY_TOKENS = 8` is a cost decision for the 70B and the shape needs a reply that finishes, so the offline tests carry the oracle and the wire arm is the one-off proof; and the sibling row `SAFE-PREFIX-CHAIN-UNCOMPRESSED-OPTIMISTIC` was NOT taken, because this fix needed no Qwen3.6 boot to share. Full text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-08". Detail: `docs/2026-12-08-CACHED-TOKENS-ONE-LENGTH-OVERREPORT-RESULTS.md`; inputs `docs/2026-12-08-CACHED-TOKENS-ONE-LENGTH-INPUTS.md`.

## [x] [bug] PREFILL-IGNORES-CANCEL — Closed 2026-12-04. A cancel raised during PREFILL was invisible until the prefill step ENDED, so `systemctl stop` took one whole prefill (41 s measured) and a 159.6 s step could blow past the unit's `TimeoutStopSec=120` into a SIGKILL that killed a live request with no row. **FIXED and PROVEN ON DEVICE: whole stop **1.299 s** (31.6x), `cancel_honoured_at_s - cancel_detected_at_s` **0.284 s**, `arrivals` 2 = `requests` 2, in-flight row `finish: cancelled` / `cancel_reason: shutdown`, TTFT 78.067 s at 13,033 tokens vs 76.6 s / 13,064 — all four PASS criteria met in one in-flight `sudo systemctl stop vaayu` on MiniMax-M2.7 EXL3 (`logs/run-2026-12-04T16-33-35Z`).** The cancel was caught between two layers: `PrefillCancelled: prefill cancelled before layer model.layers.51 (13000 positions)`. **The fix:** one poll (**11.1 ns**, measured) as the first statement of the layer-loop body in `VaayuBaseModel.forward` — the single point both `_chunked_prefill` branches and an unchunked long prefill all pass through — gated to multi-position forwards so decode pays only a pointer compare, raising `PrefillCancelled(BaseException)`, plumbed as `cancel_check=` via `cancel_poll_installed` from `build_generate_kwargs` as a bound `cancel._event.is_set`; plus `cancel_honoured_at_s` on the row and `finish: cancelled` on both routes. Branch `prefill-cancel`, 11 commits. Suite 4651 passed / 94 skipped / 0 failed, collect-only 4745; gates prefix-bitwise 3, dense 1B 8 (ppl 11.90), dense 70B-exl3 8 (ppl 8.87, `pinned=20/80 streamed=60`), fused-EXL3 Qwen3.6-35B 3 (ppl 5.98). **§8:** no knob (correctness, not policy); plumbed on both generation entry points; reachable at N=1 on both routes, the server's only mode; `run_batch` never stamps `cancel_honoured_at_s` (N>1 only, so worth zero today) is the one banked edge. **Expected, not a defect:** `PrefillCancelled` is a `BaseException` and Starlette catches only `Exception`, so each in-flight request on a stop logs an uvicorn ASGI traceback plus a dispatcher WARNING; the dispatcher survives. **This is the mechanism `[bug] SIGNAL-STOP-IGNORED` was opened for — see the cross-reference in that row.** Full text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-04".

## [x] [bug] PREFILL-CANCEL-SERVES-500 — Closed 2026-12-07, FIXED on both routes, commit `4c271bc`. The row's central claim was INFERRED; it REPRODUCED. **MEASURED through real uvicorn + real starlette + the real route (only the engine faked, and only to raise the real exception from the real method): `stream: false` served `HTTP/1.1 500 Internal Server Error` with uvicorn's own PLAIN-TEXT body — not even Vaayu's JSON error shape — plus `connection: close` and one `ERROR: Exception in ASGI application` traceback per request.** Chain re-verified at `21e4397`: `PrefillCancelled(BaseException)` `vaayu_base.py:1864` (one raiser, `:6823`); starlette **1.6.0** `middleware/errors.py:165` catches `except Exception`, `:180` `if not response_started`; uvicorn **0.52.3** `httptools_impl.py:425-431` catches `except BaseException` then 500s an unstarted response (`h11_impl.py:419-423` identical, so the impl choice is irrelevant). **ONE LEDGER DEFECT FOUND AND CORRECTED: the row said the non-streaming `raise` is at `app.py:1144`; the bare `raise` was at `1142`, and the propagation ORIGINATES at `raise error`, `app.py:1097`.** Every other link held. **THE FIX:** both routes branch on `PrefillCancelled` inside the `except BaseException` clause they already had (lazy import + `isinstance`, the pattern `engine.py:950`/`:1208` uses, so the server surface gains no module-level `vaayu_base` import), and ONE mapping `_prefill_cancel_status(meter)` reads the reason off the meter: `client_disconnected`/`stream_closed` → **499 `client_closed_request`** (the exact code and wording the dropped-job tail already returns; nobody reads that socket), everything else — `shutdown` and an unlabelled `None` included — → **503 `server_shutting_down` with `Retry-After: 5`** (the `QueueFull` precedent). Non-streaming returns it and does NOT re-raise (the dispatcher handled its own copy in another task and still logs the WARNING naming the layer, so this frame's copy is an error payload off `job.out`, not a cancellation of this ASGI task); streaming cannot be given a status — the headers left with the keepalive chunk — so it yields one error frame with the same message and type, then `data: [DONE]`. `_error_event` split into `_message_event(message, kind)`, output byte-identical. **`PrefillCancelled` STAYS a `BaseException`** — nothing demoted it, so its docstring's argument holds, and the engine-level tests asserting it still propagates out of `generate`/`stream` are untouched and pass. **MEASURED AFTER, same probe:** 503 + `retry-after: 5` + JSON on `shutdown`; 499 with NO `Retry-After` on `client_disconnected`; error frame then `[DONE]` on both streaming arms (curl exit 0, was 18); **ZERO `Exception in ASGI application` lines (was one per request)**; dispatcher alive; `/health` 200. **WITH RUDRA'S OWN CLIENT STACK** (openai 2.53.0 + langchain-openai 1.4.2 from `RudraAnvil/.venv`, read-only): before — `openai.InternalServerError: Internal Server Error` (no reason) and, streaming, `httpx.RemoteProtocolError: peer closed connection without sending complete message body`, **which is OUTSIDE the openai exception hierarchy, so a client catching `openai.APIError` never caught it**; after — `openai.InternalServerError: Error code: 503 - {...'type': 'server_shutting_down'}` and `openai.APIError: the server is shutting down; this request was cancelled during prefill, before any output`. **(b) REFUTED from the sources** (uvicorn catches BaseException either way, so converting to `CancelledError` keeps the 500 and the traceback and loses the layer/position message); **(c) ARGUED AGAINST, not assumed away**: of the three reasons that reach a running prefill (`app.py:215`), only `shutdown` has a reader — and that reader is Rudra on `stream: false` with an uncapped wait — for whom 500 means "your request faulted the server", the body carries no machine-readable reason, and an orderly stop files a crash traceback per in-flight request into the bundle users mail in. **ANSWERS ONE OF `MIDSTREAM-ERROR-SERVES-HTTP-200`'s THREE OPEN QUESTIONS BY MEASUREMENT: `langchain_openai` and the bare openai SDK DO surface a mid-stream SSE `error` frame, as `openai.APIError`** — so the accepted trade ("a client that ignores the frame sees a clean empty 200") does not materialise for the client Vaayu serves. That row's other two questions (which other post-header bridges can fire, whether Rudra reads `finish`) stayed OPEN at the time of writing; BOTH were answered and the row CLOSED the same day — see `[x] [bug] MIDSTREAM-ERROR-SERVES-HTTP-200` below. **§8:** (1) **NO KNOB** — a status code is not a tunable and a server configurable to lie about a shutdown would be worse, so nothing in `vaayu/server/config.py` and nothing owed in `vaayu/server/README.md` (a configuration reference); (2) nothing to plumb — the only POST route (`app.py:949`) and `_sse`, its only production caller; (3) **reachable at N=1 on BOTH routes, verified not inherited**: the probe's traceback runs `_dispatch_loop → _run → _run_serial(members[0]) → engine.generate`, the path every N=1 request takes, and the status was served over a real socket; (4) **nothing banked** — an N>1 member the engine never entered arrives as `("dispatch_error", ex)` with `engine_owns_the_row` False and takes the same branch, writing the `cancelled` row before returning the status; untested on device only because `batched_generate` is not wired in. **INVARIANT KEPT:** the route writes no second row (pinned by a test that spies on `_refusal_row` — the only way the route could break `arrivals == requests`); the on-device 2 = 2 of 2026-12-04 stands as the device-side proof. **Evidence:** suite **4660 passed, 94 skipped, 0 failed** in 392.94 s, collect-only **4754** (= floor 4651 + 9 new tests, 4745 + 9), all 9 FAILING before the fix (`RuntimeError: This portal is not running`, the BaseException unwinding the TestClient portal — the regression class itself); dense gate `DENSE_CKPT=models/Llama-3.2-1B-Instruct` [sic — needs the ABSOLUTE path, see the floor section] **8 passed in 6.36 s, ppl 11.90**, which boots the real server app and so covers the edited file; the 70B dense arm, the fused-EXL3 gate and the prefix-bitwise gate were **deliberately NOT run** — the diff touches the route's error mapping only, no forward, no MoE path, no KV/prefix/staging infra. **LIMIT, stated:** every wire number above came from a FAKE engine raising the real exception; a real `systemctl stop` with a 13k-token prefill in flight on `stream: false` would confirm the 503 end to end and costs one boot (the 2026-12-04 run covered the STREAMING half only, `logs/run-2026-12-04T16-33-35Z/server.log:350`). Tests: `tests/test_cancellation.py` (36 now, was 27). Docs: `documentation/server.md` §6.7 + the troubleshooting table (`503 server_busy` vs `503 server_shutting_down` vs `499`). Full text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-07"; detail: `docs/2026-12-07-PREFILL-CANCEL-SERVES-500-RESULTS.md`. **FOLLOW-UP, SAME DAY, `f17a281` — THE FIX HAD A REGRESSION IN IT AND MEASUREMENT CAUGHT IT BEFORE ANY RUN DID.** `openai` 2.53.0 raises a stream `error` frame as a **bare `openai.APIError`** (`_streaming.py:78`) with no `status_code`, and `APIError.__init__` coerces the body's `code` to `Optional[str]` (`_exceptions.py:73-76`), which a status reader skips. Run against Rudra's OWN classifier (`rudra/llm/retry.py`, `is_transient`, in `RudraAnvil/.venv`): the frame came out `status_of` **None → IS_TRANSIENT False**, where the truncated stream it replaced raised `httpx.RemoteProtocolError` → **True** (their `"remoteprotocol"` hint, added for exactly that drop) — so **the cleaner stream would have ENDED a Rudra run the cut transport survived.** Fixed by putting the status where an SSE frame can carry one, the MESSAGE TEXT: `the server is shutting down (503); ...` / `client closed the connection (499); ...`. Measured after: streaming `status_of` **503 → IS_TRANSIENT True**; non-streaming unchanged at 503 / True with `retry_after_of` **5.0** off our `Retry-After`; the 499 stays non-transient, which is correct. The digits are LOAD-BEARING and pinned by `test_the_status_travels_inside_the_message_too` + the helper's docstring. The durable fix is RUDRA's, one line (`"apierror"` in `_TRANSIENT_NAME_HINTS`), asked for in `HANDOFF-RUDRA-CONTEXT-2026-11-24.md` **§24**; Vaayu does not wait on it. Suite after: **4662 passed, 94 skipped, 0 failed**, collect-only **4756**.

## [x] [bug] MIDSTREAM-ERROR-SERVES-HTTP-200 — Closed 2026-12-07, FIXED. **The gather's hypothesis HELD; the row's own HEADLINE did not, and measurement found the real, larger defect in the OPPOSITE direction.** The row read *"a client checking status codes reads success and gets nothing"*. **No client in this stack reads success.** Measured on a real socket (real uvicorn over `create_app(engine=<FakeEngine subclass>)`; TestClient cannot see it — the behaviour lives in uvicorn's `run_asgi`) and classified by Rudra's OWN venv and OWN classifier (`RudraAnvil/.venv`: openai 2.53.0, langchain-openai 1.4.2; `rudra/llm/retry.py` `status_of`/`is_transient`), `stream` sent explicitly: **class A (`except Exception` frame) and the `server_busy` frame both raised `openai.APIError` with `status_code` UNSET → `status_of` None → IS_TRANSIENT **False**, while the IDENTICAL exception on the NON-streaming route served `HTTP/1.1 500` → `openai.InternalServerError`, `status_code=500` → IS_TRANSIENT **True**.** So **the streaming route was turning a RETRYABLE failure into a FATAL one**, and — the inversion — the shape that WAS retried is the broken one: the tail's truncated transport raised `httpx.RemoteProtocolError`, outside the openai hierarchy, which Rudra retries by class name (`"remoteprotocol"`). The cleaner the wire shape, the more fatal the client's reading of it. Same trap `f17a281` caught for `PrefillCancelled` four commits earlier and left unfixed for the other two 5xx bridges. **CLASS C CONFIRMED AND MEASURED** (it was UNMEASURED and the row never mentioned it): the block after `_sse`'s `finally` — the leftover-content chunk, the tool-call chunk, the `Usage` construction, the final `finish_reason` chunk — had **no handler**, so a raise there served content chunks and then **nothing**: no error frame, no `[DONE]`, **curl exit 18**, plus one `ERROR: Exception in ASGI application` per request. Injected two ways, both at the real call sites: `tool_calls=[object()]` → pydantic refuses at `app.py:1700`; `prompt_tokens=None` + `include_usage` → `TypeError` at `:1708`. **CLASS D IS UNREACHABLE WITH A LISTENING CLIENT — established from the code, as the hypothesis predicted.** All SIX `put(None)` sites read: five put an `("error"|"dispatch_error"|"final", …)` item FIRST (`scheduler.py:294`, `:327` — **so a `stop()` with a request queued is class A, not D** — `:577`, `:594`, `engine.py:1501`), so the route reaches `raise payload` (`app.py:1501`/`:1504`) or `final`; the sixth, `scheduler.py:391`, is `_form` dropping a job whose token is already cancelled, and a QUEUED job's token is cancelled by exactly one thing, `_watch_disconnect` (`app.py:215`) — `engine.cancel_all()` iterates `_live_cancels`, set only at `generate`/`stream`/`run_batch` ENTRY, so a shutdown cannot reach a queued job; `request.is_disconnected()` (starlette 1.6.0, `requests.py:328-340`) is a non-blocking peek that sets its flag only on a real `http.disconnect`, so it cannot false-positive; and `EngineHandle.stream` always raises (`engine.py:1141`) or yields `("final", …)` (`:1170`). Measured for the record: class D is **indistinguishable from a healthy stream at both clients** (no exception, same chunk count), which is why it must stay unreachable. **THE FIX, two halves.** (1) The tail gets **its own bridge**, `app.py:1686-1775`: wrapped in `try / except Exception` → one `internal_error` frame then `[DONE]`. Deliberately NOT moved inside the main `try` — the `finally` owns `cancel.cancel()` and the row-ownership write and both must still run where they do; `Exception` only, because a `BaseException` there is `GeneratorExit`/`CancelledError` and yielding to a gone client is what the clause above refuses too. (2) **`_error_event(ex, kind, status=None)`** writes the status the NON-streaming route returns for the same exception into the MESSAGE TEXT — `QueueFull` → `(503)`, `except Exception` → `(500)`, the tail → `(500)` — because an SSE frame carries no status and openai coerces the body's `code` to a string. **The 400 bridge gets NO digits**: 400 is not retryable and `status_of` scans the prose for exactly the transient codes, so a transient-looking number on a permanent failure is the inverse bug; output byte-identical when `status` is omitted, pinned by a test. **MEASURED AFTER, same probe + same client stack:** all four arms **curl exit 0**, error frame + `[DONE]`, `openai.APIError` with `status_of` **500 / 503 / 500 / 500** → **IS_TRANSIENT True on every one**, content that preceded a tail failure still delivered, and **ZERO `Exception in ASGI application` lines** (was one per class-C request). **NOT FIXED, STATED:** a tail failure does **not** amend the row — the engine wrote it from its own `finally` (`engine.py:1226`) before the tail ran, recording the generation (which DID finish) as a success, so a tail failure lives on the WIRE and in the server log, never in `requests.jsonl`; documented in `documentation/server.md` §6.8 rather than papered over. Also: `status_of` substring-scans, so an exception whose own text contains a transient code can decide the status before our digits — every such code is transient so a 5xx frame still reads retryable, but a `ContextTooLong` saying "8500 tokens" would read 500 at the `invalid_request_error` bridge (pre-existing, Rudra-side, and that bridge is unreachable from the route, which refuses with a real 400 before responding). The durable client-side fix is still RUDRA's one line (`"apierror"` in `_TRANSIENT_NAME_HINTS`), already asked for in `HANDOFF-RUDRA-CONTEXT-2026-11-24.md` §24. **§8:** (1) **NO KNOB** — a wire shape is not a tunable and a server configurable to report a retryable failure as fatal would be worse than the bug; nothing in `vaayu/server/config.py`, nothing owed in `vaayu/server/README.md` (a configuration reference); (2) nothing to plumb — the change is inside `_sse` and `_error_event`, and `_sse`'s only production caller is the one POST route (`app.py:949`); (3) **reachable at N=1 on the streaming route, the server's only mode and its default (`DEFAULT_STREAM = True`)** — verified over a real socket, every arm running `_dispatch_loop → _run → _run_serial(members[0])`; (4) **nothing banked** — an N>1 member arrives as `("dispatch_error", ex)` and takes the same bridge by construction; untested on device only because `batched_generate` is not wired in. **Evidence:** floor re-established FOREGROUND first at `3f88f80` (code identical to `f17a281`, `git diff f17a281..HEAD -- tests/ vaayu/` EMPTY): **4662 passed, 94 skipped, 0 failed** in 395.27 s, collect-only **4756**. After: **4669 passed, 94 skipped, 0 failed** in 394.78 s, collect-only **4763** (= floor + 7), **6 of the 7 new tests FAILING before the fix** (the seventh is the guard pinning the no-status frame byte-identical); dense gate `DENSE_CKPT=/home/a/code/ai-ml/models/Llama-3.2-1B-Instruct` **8 passed in 6.56 s, ppl 11.90, `attn=flash_attention_2`**, which boots the real server app and so covers the edited file; the 70B dense arm, the fused-EXL3 gate and the prefix-bitwise gate **deliberately NOT run** — the diff touches the streaming route's error mapping only, no forward, no MoE path, no KV/prefix/staging infra. **LIMIT:** every wire number came from a FAKE engine raising a real exception at the real call site; no model was loaded for the wire arms. **FOUR LEDGER DEFECTS FOUND AND CORRECTED:** (i) the loop's exits were cited `:1480`/`:1505` — the only `break`s are **`:1484`** and **`:1507`**, and `:1480` is a comment line; (ii) the tail is `:1665-1719`, not `-1720`; (iii) **`DENSE_CKPT=models/Llama-3.2-1B-Instruct`, written RELATIVE in the closed `PREFILL-CANCEL-SERVES-500` row and in the floor section, cannot work — there is no `models/` under the repo, so transformers reads it as a Hub repo id and the gate ERRORS with `404 … huggingface.co/models/Llama-3.2-1B-Instruct/resolve/main/config.json`. Cost one run; the floor section now demands the ABSOLUTE path**; (iv) the enumeration's "FOUR classes" undercounts — there are **SIX** post-header bridges, because `QueueFull` (`:1564`) and the three prepare errors (`:1582`) are separate typed frames with different types and different correct client responses. Tests: `tests/test_server_app.py` (+7). Docs: `documentation/server.md` §6.8 + a troubleshooting row. Full pre-close text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-07"; detail: `docs/2026-12-07-MIDSTREAM-ERROR-SERVES-HTTP-200-RESULTS.md`; the gather it verified: `docs/2026-12-07-MIDSTREAM-ERROR-INPUTS.md`.

<!-- full pre-close text: todo-backlog.md, "ARCHIVE — rows closed 2026-12-07", PREFIX-HIT-DECOMPRESS-BEFORE-GUARD -->
## [x] [bug] PREFIX-HIT-DECOMPRESS-BEFORE-GUARD — Closed 2026-12-07, FIXED on branch `prefix-hit-decompress-before-guard` (`7113bbe`, `44b9693`, `e8765a6`, `07ea280`, `465d8c0`, `81a2c29`, `6baa511`; empty marker commits `9f01d2b` offline gates, `3c79b22` on-device arm — `docs/` is gitignored). **MERGED to `main` 2026-12-08 as `--no-ff` merge commit `23fb158`; suite green on the merged tree (`4730 passed, 94 skipped, 0 failed in 392.34 s`), branch deleted. NOT pushed — `main` is 16 commits ahead of `origin/main`.** **The row's headline (an OOM inside `lookup`) was never reproduced; the real, measured defect was a DOUBLE COUNT that made the guard decline HITs that fitted.** Verified at the on-device arm on MiniMax-M2.7 EXL3, `PREFIX_COMPRESS=9`, `MAX_SEQ_LEN=32768`, `flash_attention_2`, `max_tokens=8`, greedy (warm-up 20,052 tok, turn N 13,438 tok, turn N+1 20,064 tok). Detail: `docs/2026-12-07-PREFIX-HIT-DECOMPRESS-RESULTS.md`, design `docs/superpowers/specs/2026-12-07-prefix-hit-decompress-before-guard-design.md`.

**THE DEFECT.** `lookup(device=cuda)` rebuilt a compressed entry's bf16 KV in VRAM BEFORE `_admit_prefix_restore` ran, so the entry's bytes were subtracted from the `driver-free` the guard read while the `need` it compared against still contained the full KV — counted TWICE. Found from existing logs (`logs/run-2026-12-04T08-38-15Z`: ZERO OOMs, FOUR declines, each a false decline costing a full prefill, TTFT 114.5–163.1 s, where a 13.4k-of-20k HIT sat in the pool). Second defect: `need` priced a COLD prefill of the whole prompt, but a HIT prefills only the tail, resuming from the entry's capacity.

**THE FIX (two halves).** (1) HOIST: `peek_restore` (non-destructive, shares `_select_locked` with `lookup`, so selection and the one-length refusal cannot disagree) -> guard -> `lookup` only if admitted; a decline never pops the entry, so `restore_on_abort` has nothing to put back and the decompress+recompress a decline used to cost is gone. A raising `peek` falls back to MISS rather than killing the request (both `generate` and `speculative_generate`). `lookup` is skipped ONLY on a decline, via `record_declined_restore`, so `misses`/`lookup_tokens`/`recurrent_partial_misses` and `requests.jsonl`'s `prefix_hit` stay correct. (2) RE-PRICE: `predict_peak_vram` takes `start_done`/`start_cap`/`cap_ceiling` so the walk starts at the entry's capacity; `_admit_prefix_restore(prompt_len, match_len, cap_start, n_kv_layers, *, compressed)` prices `need = max(tail-prefill need, rebuild need)`, CHARGES EXPERT RETENTION (module-list retention is live on MiniMax while `shape.resident_expert_bytes` is 0 there; carried as a max via `dataclasses.replace`), and for a compressed entry the rebuild's own peak `entry + ceil(6*entry/n_kv_layers)`, the 6 DERIVED from 24 B/element of live buffers in `turboquant.reconstruct` (`turboquant.py:198-204`: int64 idx 8 + three float32 buffers at 4 + one float32 temp at 4) over bf16's 2 B. **That derivation supersedes the design's "two layers' worth, ~128 MiB" and the first build's `1 + 2/n` factor, which under-priced by ~4 layers (~6.5 % at n=62, ~40 % at n=10) and was caught in review; it is read from code, NOT measured on a GPU.** Over-prices, never under-prices (settled: K held while V rebuilds is absorbed by the whole-entry term).

**MEASURED, before vs after (one run per arm; `first_content_s` is the wire clock, `ttft_s` is null in `arm.json`).** BEFORE (`main` `0168858`), turn N+1: `prefix restore declined: need 8449 MiB + margin 205 MiB, driver-free 3305 -> 7439 MiB after eviction (entry 3255 MiB)` -> full prefill, **114.15 s**, reply 'Sure'. AFTER (branch): `prefix restore admitted: need 8899 MiB + margin 205 MiB, driver-free 3232 -> 11166 MiB, tier budget 2387 -> 0 MiB (max(prefill 8899, rebuild 3570) MiB, retention 2389 MiB, match 13432/20064, entry 3255 MiB)` -> HIT, **48.33 s**, 'understood'. ORACLE (`main` with the guard forced to admit): 49.42 s, 'understood'. **2.36x, 65.8 s saved on the request under test.** Warm-up 111.31 / 109.26 / 111.71 s and turn N 78.67 / 77.60 / 79.58 s (before / after / oracle) — no regression on the paths that must not move. The 'Sure' vs 'understood' difference is the lossy 9-bit round trip (the oracle reproduces 'understood'), not the reorder. **The mechanism, read off the logs:** free-after-eviction was 7439 MiB on `main` against 11166 on the branch, a 3727 MiB gap with a 3255 MiB entry — on `main` the rebuilt KV was already resident when the guard ran so eviction could not reach it; 7439 + 3255 = 10694 against 11166, the un-allocated rebuild accounts for ~87 % of the gap (residual 472 MiB). The design's prediction held in both directions: `need` ROSE (8899 vs 8449, retention now charged) and it admitted anyway because the hoist raised free VRAM by far more. No OOM / Traceback in any arm's `server.log`.

**§8 ANSWER, SPLIT BY CONFIGURATION (the trap is saying "reachable" without the split).** NO KNOB — an allocation order is not a tunable and `PREFIX_COMPRESS` is not what was wrong; nothing added to `vaayu/server/config.py`, nothing to plumb. Reach:
| half | `PREFIX_COMPRESS = 9` (this box, `config_local.py:98`) | `PREFIX_COMPRESS = None` (SHIPPED default, `config.py:384`) |
|---|---|---|
| the hoist | the whole win — the double count and the false declines go | **INERT** — `store()` leaves the entry host-resident (`to_cpu()`), `lookup` returns a host cache, and `to_device` already ran AFTER the guard; the goal was already met |
| the re-pricing (+ retention) | reachable | **reachable** — less needless tier eviction |
**A fresh clone gets the PRICING fix only.** The on-device numbers above are `PREFIX_COMPRESS=9` numbers and do NOT stand in for a default-configuration claim; the default-config path was covered offline only (bitwise gate below). Moving the shipped default to 9 is explicitly NOT part of this row and needs its own quality and TTFT evidence. Reach by call site: `generate` and `speculative_generate` both go through `_adopt_prefix_hit` and the guard, both N=1, the server's only mode (live gate is `BatchScheduler._run`). **`batched_generate` is a BANKED GAP:** it calls neither `_adopt_prefix_hit` nor the guard (its own comment says it handles decline/crop/truncate its own way), and it is N>1 — an N>1-only win is worth ZERO through the server today. Unblocks when the server wires batching in.

**SUITE AND GATES (FOREGROUND, at `81a2c29`).** Full suite `4725 passed, 94 skipped, 0 failed in 391.90 s` (floor `4669 / 94 / 394.21 s` at `0168858`, +56); collect-only `4819` (floor 4763); dense gate `DENSE_CKPT=/home/a/code/ai-ml/models/Llama-3.2-1B-Instruct` 8 passed, ppl 11.90, `flash_attention_2`; `tests/test_prefix_hit_bitwise_gate.py` 3 passed, no skips. **That bitwise gate is CPU and in-process (tiny `LlamaConfig`, `hidden_size=64`, UNCOMPRESSED `PrefixCacheStore`, no checkpoint): it proves the reorder left the UNCOMPRESSED restore bitwise unchanged — the shipped default's path — and says nothing about a compressed HIT or fused-EXL3.** (An earlier design draft wrongly attributed `enable_prefix_cache=False` to it; that flag is at `tests/test_fused_exl3_gate.py:133`, which is why the fused-EXL3 prefix-HIT path has never run on device — a real hole, not this row's.) Deletions in Task 4 (the adopt-level decline tests, whose path no longer exists) were reviewed one by one; net +56 tests.
**ON-DEVICE BARS (the ledger records all six met; the results doc itemises five, listed here):** (1) before-arm declines, after-arm admits and serves; (2) 2.36x on the request under test; (3) after-arm text matches the oracle ('understood', 3 tokens) — TEXT ONLY, see limits; (4) warm-up and turn N unchanged; (5) no OOM/Traceback. Final state verified after the arm: `config_local.py` md5 `caae6ccf…`, branch back at `9f01d2b`.

**WHAT IS AND IS NOT PROVEN.** Proven: the double count was real and is gone on a live MiniMax request; the guard now admits a HIT that fits and still prices the tail, retention and rebuild; nothing moved on the warm-up/turn-N paths; the uncompressed restore is bitwise unchanged offline. NOT proven: (a) **ONE run per arm, no repeats**; (b) **bar 3 met on decoded text and token count only** — generated ids are not on the wire or in `requests.jsonl`, so the design's ids-identical bar was not reachable and a 3-token greedy match is weaker; (c) **the oracle arm printed NO guard lines by construction** (its patch returns True before the guard body) — it proves output equivalence, not pricing; (d) the OOM variant was never reproduced, so the guard's true-positive (a decline that is RIGHT) is untested on device; (e) the 24 B/element rebuild peak is derived from code, not measured; (f) MiniMax only — Qwen3.6-35B fused-EXL3 prefix-HIT has never run on device and `PREFIX_COMPRESS=None` was not run on device; (g) the `peek` -> `lookup` gap across two lock acquisitions is a non-issue only in the one-at-a-time mode; (h) design §5.6's refund interaction is deliberately out of scope. Also: REQUIRE_SESSION_ID is on, so the warm-up carried session `arm-warm` (a no-id attempt got HTTP 400, kept at `before-attempt0-400-missing-session/`); the before-arm's turn N was itself a 33-token HIT on the warm-up entry (shared chat-template header), admitted on both trees. TDD order slipped on Tasks 1, 2 and the fix to 2 (RED runs are genuine but came after the code); Task 3's RED was lost to a rate-limit kill and is a POST-HOC reconstruction (27 failures over the 7 new tests); Task 3's fix round was test-first.

**CLOSED CONSERVATISM (was listed here as known; `6baa511` removed it).** The caller used to pass `compressed=pc.compress_bits is not None`, which over-priced a rebuild for a store whose entries are pooled UNCOMPRESSED because compression is REFUSED per model for a recurrent or one-length cache (`vaayu_base.py:7424-7432`). `6baa511` made `peek_restore` report THAT entry's own packed state and the guard now reads it, so the conservatism is gone — do not re-file it. Still true: `cap_start` is an UPPER BOUND on a borrowed hit (exact only for a checked-out entry) — do not "correct" it downward; `peek_restore`'s docstring says so (`prefix_cache.py:151-153`).

**DEFERRED MINORS (re-triaged 2026-12-08 by an opus whole-branch re-review; none is a silent-failure risk; the three the fix wave had already closed are struck, and M2 is closed because the real load site reads `FP8DynamicCache._GROWTH` directly at `vaayu_base.py:3047`).** Task 1: M1 mid-file import of `_prefill_chunks` in `tests/test_vram_plan.py` should move to the top; M2 nothing asserts `shape.kv_growth_factor == FP8DynamicCache._GROWTH` (both 2 today); M3 the two test geometries differ mainly in `kv_per_token`, weak for the capacity-walk test; M4 the defaults-equality test is tautological for `_prefill_chunks`. Task 2: the hybrid test's entry is not actually one-length so it exercises no real hybrid refusal; mid-file imports in `tests/test_prefix_peek_match.py`. Task 4: no test pins `matched_tokens == 0` on a decline; the speculative decline test omits the `lookup_tokens` check `generate`'s makes; the peek/decline block is duplicated across the two call sites (file's existing style); the pre-existing `m == 0` adopt-returns-0 path sets `declined = True`, suppressing the MISS print and discarding the popped `kv` without re-parking (predates this row, behaviour unchanged). Dropped as settled: Task 2's `recurrent_partial_misses` coverage IS asserted (`tests/test_one_length_cache.py:118`, `tests/test_prefix_cache.py:587/605/623`).

## [x] [bug] BUDGET-GUARD-SHORT-CIRCUITS-ON-EFF — **CLOSED 2026-12-10, FIXED, TEST-ONLY, MERGED to `main` as `--no-ff` `660eaa3`** (branch deleted, NOT pushed; full text in `todo-backlog.md`'s 2026-12-10 archive, detail `docs/2026-12-10-BUDGET-GUARD-SHORT-CIRCUITS-ON-EFF-RESULTS.md`). `_guard_problems`' `if _calls_eff(arg): continue` is GONE: a bare `effective_available_bytes()` call is now classified as a `basis` source in the same `sources`/`kinds` machinery as the pool add-back (new `SANCTIONED_ORIGINS` + `_is_origin_call`, a ZERO-ARGUMENT call — which is why the two live `int(available_bytes)` sites are untouched), so the basis must be the argument's only sanctioned ORIGIN rather than merely present, and the Add shape check reads each term's kind through `_kind()` so `basis + pool` stays the only accepted Add. **All three of the row's probes reproduced first on the unfixed guard** — probe 1 (`+ psutil…available`) was already caught, probes 2 (`+ _host_free()`) and 3 (`* 3 + mystery`) returned `[]`; both are now rejected by name. **+4 tests** (3 negatives — the third is `basis + _host_free()`, the same hole in the basis-NAME form — plus one false-positive bar, `test_the_guard_accepts_a_bare_basis_call`), **all 3 negatives OBSERVED failing before the fix** (`3 failed, 17 passed`), and one mutant per fix edit fails at least one new test (A short-circuit restored → 2; B origin check neutered → 2; C Name-only shape → the positive), so none is decoration. **FALSE-POSITIVE BAR PASSED:** the fixed guard over real `vaayu_base.py` gives `problems == []`, `checked` ≥ 1 on all six helpers, and still ACCEPTS the elastic pool's `basis + pool_cur` (`53e721a`, line 6661) — no production call site is flagged, no production code was changed, and the fix was not loosened. Suite **4904 passed / 94 skipped / 0 failed (391.96 s)** against the 4900/94 floor, collect-only **4994 → 4998 (+4 = tests added)**, `config_local.py` md5 unchanged. Dense gates NOT run and WHY: no production file changed, so they would re-measure an unchanged engine for GPU time. **§8: no knob** (a meta-test's strictness is not operator policy), **nothing to plumb**, **reachability N/A** — ships no user-visible behaviour and gates nothing today, every live call site was already clean; its value is protective, because the elastic prefix pool leans on this guard harder than before. **Neither banked nor shipped: a test hardening, no user-facing win claimed.**

## [x] CACHED-TOKENS — Closed 2026-12-02. Standard OpenAI field `usage.prompt_tokens_details.cached_tokens` is on the wire on BOTH response paths: `cached_tokens = max(0, min(matched_after - matched_before, prompt_tokens - 1))` (`engine.py:162`, `cached_prompt_tokens`). The `- 1` is load-bearing (`_adopt_prefix_hit`, `vaayu_base.py:7505-7507` always re-runs the last prompt token), so the wire value EQUALS `requests.jsonl` `prefix_match_tokens` on a partial match and is exactly 1 LOWER on a full match. That EQUAL could be 1 too high: bug row `CACHED-TOKENS-ONE-LENGTH-OVERREPORT`, **CLOSED FIXED 2026-12-08** — and this sentence used to scope it to "a one-length cache (recurrent / gated-delta models)", which the fix REFUTED: the shape needs only a whole-entry match plus a longer prompt, and it was proven and fixed on DENSE. MiniMax-M2.7 EXL3 on device: non-streaming MISS 0/4001, HIT 3997/4034; streaming MISS 23/4001 (shared template header), HIT 3997/4034; `prefix_match_tokens` 0, 3997, 23, 3997 all EQUAL the wire value; `prompt_tokens - cached_tokens` = 4001, 37, 3978, 37 agrees with the engine's logged new-position counts, but that is NOT independent corroboration: the log line's count is itself `input_ids.shape[1] - match_len` (`vaayu_base.py:7352-7354`, `:7704-7706`), computed from the same `match_len` the wire value is clamped from, so the equality holds by construction and only confirms the clamp is applied consistently; the independent oracle, `kv.get_seq_length()` after `_adopt_prefix_hit`, was not used (it would have caught `CACHED-TOKENS-ONE-LENGTH-OVERREPORT`); `test_prefix_hit_bitwise_gate.py` 3 passed (ids unmoved). DENSE (`test_dense_gate.py` 8 passed on Llama-3.2-1B 7.14 s and Llama-3.3-70B-exl3 170.58 s): exact replay = FULL match, prompt 50 / cached 49 on both (clamp proven on device), cold turn cached 0 with the block PRESENT, partial HIT 57/74 (1B) and 58/74 (70B); a dense HIT does not report 0, so no `prefix-cache-dense-reach` bug. **CLAUDE.md §8:** (1) NO KNOB, standard wire field, always on; (2) plumbed through both builders (`app.py:981` non-streaming, `:1407` streaming, which needs `stream_options.include_usage`, and Rudra sends `stream_usage=True`); (3) reachable at N=1, the server's only mode (every batch of one runs `_run_serial`, `scheduler.py:498-502`, at any `MAX_BATCH_SIZE`); (4) NOT reachable in a genuine multi-member batch: the counter is process-wide, so the batched producer reports nothing and the block is ABSENT rather than wrong; unblock = per-stream prefix counters, which do not exist. A real cold `cached_tokens: 0` IS sent. Rudra: `new_positions = prompt_tokens - cached_tokens`, `langchain_openai` 1.4.2 maps it to `usage_metadata.input_token_details.cache_read` (zero parsing); handoff §21. Unblocks R5 then R3 evidence (42 % of prompt positions in the 78-min run were re-prefill, 113,911 of 269,083). No token-count endpoint, no `new_positions` field (both sides declined). Full text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-02".

## [x] SAFE-WINDOW-ADVERT — Closed 2026-12-02. The server advertises `safe_prefix_chain` on BOTH `/health` (`safe_prefix_chain.tokens`) and `/v1/models` (`data[0].safe_prefix_chain.tokens`): the longest pooled CHAIN, in TOKENS, that the prefix pool can hold across `PREFIX_SESSIONS` concurrent sessions. **The unit is a CHAIN, not a window**: the client either compacts directly when its chain reaches `min(tokens, 27,800)`, or, if it keeps deriving a trigger from `window x 0.85`, sets `window = min(tokens / 0.85, 27,800)` so that fraction lands ON the advertised chain — the 27,800 in both is D2's independent cold clamp, below. Either way neither machine holds the other's constant; that was the central design decision. Derivation: `tokens = min(max_seq_len, pool_budget / PREFIX_SESSIONS / packed bytes per token)`, where packed bytes/token = `pooled_kv_bytes_per_token()` x a packing ratio that is ANALYTIC from the packer's layout (`packed_bytes_per_element`, `vaayu/kv_compress.py:73`) and refined by the pool's MEASURED bytes/token once an entry exists (`PrefixCacheStore.measured_bytes_per_token`, `vaayu/prefix_cache.py:273`; measured is trusted ONLY on a compressed pool, because on an uncompressed cache `pooled_kv_bytes_per_token()` is exact per token by construction, whereas the measured figure folds in fixed per-entry overhead that a short pool misweights; NOT because of ring-buffer capacity: `store()` calls `cache.to_cpu()`, which compacts to the used length, and the pooled `_Entry.nbytes/used` measured 1.0000x at 0/1/5/30 decode appends while the live cache read 1.0000/1.9802/1.9048/1.5385x). **Measured on device, MiniMax-M2.7 EXL3, 2026-12-02, one boot:** cold `tokens` 24,468 / warm **24,476**, both `binding_constraint: prefix_pool_capacity`; `packing_ratio` 0.60546875 analytic -> 0.6052707194333996 measured, agreeing to **0.033 %** (so the open 0.61-vs-0.55 question is settled: ~0.605, and the 0.55 in the old row did not reproduce); `pool_budget_bytes` 11,286,630,400 (log: `cross-turn prefix cache ENABLED: 11.29 GB budget (free RAM 15.04 GB - 3.76 GB reserve)`); `pooled_kv_bytes_per_token` 253,952.0; `prefix_sessions` 3; `compress_bits` 9; `max_seq_len` 32,768; `tokens` moved only 8 across the analytic->measured flip; no over-capacity warning, no `VramPlanError`. **That 24,476 is ONE SAMPLE of a budget derived from free RAM at load, and must NEVER be hard-coded**: it is `min(32,768, 11,286,630,400 / 3 / (253,952.0 x 0.6052707))`, and the pool budget moves with free RAM every boot. A constant pinned at design time would have been wrong on this very boot: the design doc's own arithmetic predicted ~27,792 from an assumed 12.82 GB budget, and the live budget was 11.29 GB. 24,476 sat 100 tokens BELOW Rudra's hand-written interim threshold of `max_seq_len x 0.75` = 24,576, so their interim was slightly too high on this boot (one-sample observation; do not generalise). **CAVEAT:** the measured ratio came from a single entry of 3,018 token ids (prompt 3,002 plus completion, which the reported ratio 0.6052707194333996 fixes exactly), and `measured_bytes_per_token` carries fixed per-layer overhead, so a larger or multi-session pool could shift it slightly. It is BOUNDED, with a known direction: `measured = ((N-1)*analytic + chan)/N`, so it approaches the analytic figure from below as entries lengthen and can never exceed `analytic + chan/N` (about 0.0005 % here). **D2's 27,800-token cold-first-request clamp (handoff §19.1) is UNCHANGED and INDEPENDENT: apply the LOWER of the two.** On this boot the pool binds first, but a larger pool budget can push the advertised chain past 27,800 (up to the 32,768 window), and then the cold clamp binds on a first request. `binding_constraint` has six values: `prefix_pool_capacity`, `max_seq_len`, `prefix_pool_below_one_session`, `prefix_cache_disabled`, `pooled_kv_cost_unknown`, `underived`. Under `pooled_kv_cost_unknown` and `underived` the reported `tokens` is NOT a derived bound but the hard window ("no advice available"); under `prefix_cache_disabled` and `prefix_pool_below_one_session` the window IS the correct answer. `ratio_source` has three values: `analytic`, `measured`, `analytic_unpacked` (ratio uncomputable -> 1.0, the uncompressed worst case). `derived_from` always carries the same keys, None where unknown. **CLAUDE.md §8:** (1) NO KNOB, derived like `max_seq_len`'s own advertisement and computed per GET so it cannot go stale (stated, not assumed); (2) plumbed at both sites, `vaayu/server/app.py:770` (`/health`) and `:824` (`/v1/models`), helper `safe_prefix_chain_payload` at `:499`; (3) reachable at N=1, the server's only mode: two plain GETs, no engine path, no batch dependence; (4) nothing banked. **Evidence:** full suite 4527 passed, 94 skipped, 0 failed in 379.32 s; dense gate `DENSE_CKPT=` Llama-3.2-1B-Instruct 8 passed in 7.27 s, ppl 11.90, and Llama-3.3-70B-exl3-4.5bpw 8 passed in 171.33 s, ppl 8.87 (the gate has 8 tests now; the 6 in older rows is stale; the 70B wall time is longer than the earlier 93.20 s because the gate grew from 6 tests to 8; the 8-test gate ran 170.58 s on 2026-12-02 (`[x] CACHED-TOKENS` row), so 171.33 s is +0.44 % against the current gate's own recent figure, not a regression); the fused-EXL3 gate was NOT run (nothing here touches the fused-EXL3 forward). Handoff §22 WRITTEN in `HANDOFF-RUDRA-CONTEXT-2026-11-24.md` and awaits Rudra. Docs: `documentation/server.md`, `vaayu/server/README.md`. Tests: `tests/test_safe_prefix_chain_advert.py`. Full pre-close text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-02".

## [x] [bug] SAFE-PREFIX-CHAIN-UNCOMPRESSED-OPTIMISTIC — Closed 2026-12-08, FIXED, offline TDD, confirmed ON DEVICE on the real model and the real pool. **The row's SCOPE was RIGHT** (unlike the sibling row that closed the same day) and the inputs doc's wider reading is also right without adding a branch: a recurrent cache is pooled uncompressed under BOTH `PREFIX_COMPRESS=9` (dropped by `_build_prefix_store`, `vaayu_base.py:7532-7564`) and the shipped `None` (never set) — measured, a default Qwen3.6-35B boot reported `prefix_compress requested=None`, `store compress_bits=None`, i.e. the analytic path reached with no drop and no warning — so both readings land in the same `bits is None` arm and ONE fix covers them. **The mechanism:** `store()` charges an uncompressed entry `cache.resident_bytes()` (`prefix_cache.py:257`), which is the KV buffers PLUS `conv_states.nbytes + recurrent_states.nbytes` per recurrent layer (`vaayu_base.py:2262-2268`), while the advert priced an entry at `tokens × pooled_kv_bytes_per_token()` (`vaayu_base.py:4849-4856`), which is KV ONLY — so it omitted a fixed per-entry cost once per session and over-stated `tokens`. Direction OPTIMISTIC, as filed. **SIZE, now measured, on the real Qwen3.6-35B-A3B-EXL3 config:** 30 linear-attention layers × (`conv_states` (1,8192,4) bf16 = 65,536 B + `recurrent_states` (1,32,128,128) bf16 = 1,048,576 B) = **33,423,360 B per entry = 1,632 tokens of KV**, against `pooled_kv_bytes_per_token` **20,480** (10 KV-bearing layers off the REAL module tree — `kv_bearing_layer_count` returns 10, not the config depth 40; a stub with no tree returns 40 and inverts the sign of the whole finding, so the tree is load-bearing). `mamba_ssm_dtype: float32` is in the config but the modeling code never reads it: the state is bf16, checked not assumed. **ON DEVICE (real server app, prefix cache ON, one real turn):** entry 46 ids → 45 positions, `nbytes` 34,344,960 = 921,600 KV + **33,423,360** residual, equal to the cache's own state over 30 layers, and `fixed_bytes_per_entry` reported exactly that; `pooled_kv_bytes_per_token` 20,480.0, identical to the offline figure. **THE OTHER TWO COMPRESSION-DROP BRANCHES ARE EXACT, MEASURED, so the trigger is recurrent state alone:** an ordinary `FP8DynamicCache` gaps **0 B** offline AND on a real Llama-3.2-1B load (67 positions × 32,768 = 2,195,456 = `nbytes`, residual 0); a non-recurrent WINDOWED cache (real `WindowedKVCache`, chunked prefill, 1,500 tokens, 12 of 24 layers windowed) gaps **0 B**; the declared one-length case (DeepSeek-V4) is **NOT MEASURED and said so** — its `resident_bytes` is in the checkpoint's own modeling code and both are absent from disk. The KV side is exact to the byte everywhere runnable, so SAFE-WINDOW-ADVERT's "exact per token by construction" HOLDS — what was wrong was reading per-token exactness as per-ENTRY exactness. **BEFORE/AFTER, both arms run on the real code (the BEFORE arm with the fix stashed, not computed):** offline at `PREFIX_SESSIONS=3`, window 32,768 — budget 2.0 GB advert 32,552 vs true 30,920, 0.6 GB 9,765 vs 8,133, 0.2 GB 3,255 vs 1,623, each **over by exactly 1,632 tokens** (5.01 % / 16.71 % / 50.14 % of the advert); after, 0 over at every budget and one more token does not fit (corrected, not made pessimistic). On device, same real model/pool/entry at window 4,096 and budget **OVERRIDDEN on the live pool** (stated, not passed off as the boot's figure): 0.2 GB pre-fix **3,255** vs post-fix and true **1,623**. **REACHABILITY — the defect is real, the CORRECTION IS INERT ON THIS BOX, measured and not hidden:** Qwen3.6-35B's own boot under `MemoryMax=29G` logs `cross-turn prefix cache ENABLED: 0.00 GB budget (free RAM 3.71 GB - 3.76 GB reserve)` at RSS 26.4 GB, so the advert returns `prefix_pool_below_one_session` and the capacity branch is never evaluated. That branch needs `budget / PREFIX_SESSIONS < max_seq_len × 20,480 B` — below **2.013 GB** at sessions 3 / window 32,768, against 7.85-13.04 GB logged on other models — so it is unreachable at today's defaults **for want of host RAM, not because the arithmetic was right**, and reachable on a roomier host (the gate records `S_max=131072`, derived default ~66k) or at a raised `PREFIX_SESSIONS` (16 binds at 7.85 GB). **THE FIX, two edits, derived, no model literal:** (1) new `PrefixCacheStore.fixed_bytes_per_entry(kv_bytes_per_token)` beside `measured_bytes_per_token` (the existing precedent) — the residual of this pool's OWN entries against the caller's per-token figure, `max` across entries (one model per process; a short entry measures it least reliably), floored at 0 so a too-large per-token figure cannot read as a credit that WIDENS a chain, `None` on an empty pool, using `len(token_ids) - 1` positions (the sibling row's fact, confirmed to the byte on device); (2) `safe_prefix_chain_payload` charges it on the `bits is None` arm — `pool_tokens = (budget // sessions - fixed) // per_token` — and reports `derived_from["fixed_bytes_per_entry"]`, mapping an empty pool's `None` to 0 only when the model holds NO recurrent state, so the one genuinely optimistic case (`null`) is advertised rather than silently zeroed, and self-corrects on the next GET because the payload is recomputed per GET (the `null` → 33,423,360 transition was observed across one turn on device). The COMPRESSED arm is deliberately untouched — the measured bytes/token already folds the term in and compression is dropped on every cache carrying one, guarded by test not assumption. **FOURTEEN new tests, all offline, every new assertion seen to FAIL first:** `tests/test_prefix_cache.py` +5 (`None` on an empty pool, 0 on an ordinary cache, equal to the state on a REAL hybrid cache, `max` across entries, never negative) with a `_hybrid_cache` fixture that runs transformers' own `Qwen3NextGatedDeltaNet` to produce the state because its shape is the mixer's to decide — 0.03 s; `tests/test_safe_prefix_chain_advert.py` +9 including the control that a pool with NO fixed cost keeps the exact analytic answer (guards against over-correcting), the `null`-not-0 case, `prefix_pool_below_one_session` when the term exceeds a session, totality when the pool cannot answer, no double-subtraction on a compressed pool, and **`test_the_advert_never_exceeds_what_the_real_pool_can_hold`** end-to-end over the REAL store and a REAL recurrent cache on TWO geometries (CLAUDE.md §5), asserting the chain fits a session's share AND that one more token does not. The suspect premise `test_uncompressed_pool_uses_the_exact_analytic_cost` (`:89`) is KEPT with its claim corrected in place: "exact" is per token, not per entry. **Verification:** suite **`4759 passed, 94 skipped, 0 failed in 390.86s`** (floor `4745`/393.90s), collect-only **4853** against floor **4839** (**+14 exactly**), `config_local.py` md5 `26ea0f4ddb0c240ddeffca9f7318684b (was `caae6ccf7fd13745458e96b3e3909b79` until 2026-12-19, when V-B corrected a stale comment in it; comment-only, no knob moved)` unchanged; gates all at floor — `test_dense_gate.py` 8 passed on Llama-3.2-1B (6.29 s) and 8 passed on Llama-3.3-70B-exl3 (180.06 s, ppl **8.87**, all three prefix figures identical to the record: cold MISS, continuation 57/74, exact replay 49/50), `test_fused_exl3_gate.py` 3 passed on Qwen3.6-35B (23.64 s, ppl **5.98**); MiniMax-M2.7 NOT booted — module-list forward untouched and its cache carries no recurrent state, covered by the dense on-device control plus the offline ordinary-cache control, both residual exactly 0. **CLAUDE.md §8:** (1) **no knob** — an advertised capacity is correctness, not policy, the same answer and reason as SAFE-WINDOW-ADVERT's own "derived like `max_seq_len`'s advertisement"; (2) nothing new to plumb, both routes call the one helper — `app.py:920` (`/health`) and `:974` (`/v1/models`), re-read at HEAD — so the corrected `tokens` and the new key reach the wire by construction, verified in the real payload on device; (3) **reachable as a code path at N=1**, two plain GETs, no engine path — **but the correction is INERT on this box today** for the RAM reason above, and the 1,632-token figure comes from the real model and pool with the budget overridden, which is how it is stated; (4) **banked, not silently banked** — what unblocks it is a boot where the pool budget binds below `max_seq_len` on a recurrent model. **Docs corrected** (claims this change falsified): `documentation/server.md` and `vaayu/server/README.md` — the `tokens` formula now carries the fixed term, `derived_from` is **eight** keys not seven, the sample payload shows the key, and both pages say what it means and when it is 0 vs `null`; `safe_prefix_chain_payload`'s docstring now separates per token from per entry. **Anchor drift found at HEAD:** SAFE-WINDOW-ADVERT's `app.py:770`/`:824` call sites are now `:920`/`:974` and its helper `:499` is now `:615`. Full text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-08". Detail: `docs/2026-12-08-SAFE-PREFIX-CHAIN-UNCOMPRESSED-OPTIMISTIC-RESULTS.md`; inputs `docs/2026-12-08-SAFE-PREFIX-CHAIN-INPUTS.md`.

## [x] ELASTIC-TIER-MINIMAX — **CLOSED 2026-12-07, REFUTED on its own stated axis. D8 of 8 is DONE; the Rudra handoff build-out has no unblocked feature left (D7 waits on Rudra's R1).** The row existed to stop an **admission ratchet** (claimed pre-D2: tier 3.21 -> 2.81 GB over 42 requests, cached layers 45 -> 39 of 62) — not decode, which is SETTLED twice (H2D 31.5 % of a token, ceiling ~12 %; flash's 2.4x bigger tier moved `gb_tok` 0.08 %). **That ratchet does not happen on `main`: 28 consecutive requests with `max_tokens` OMITTED produced ZERO `capped its budget` events, and the expert VRAM tier sat at its planned budget on all 27 logged `tier re-base` lines — `budget 2951 -> 2951 MiB (planned 2953 MiB)`, first to last.** The constant −2 MiB is the decode-graph pool charged to the tier **by design** (`decode_graphs.py:821`, logged `pool 0.00 GB charged to the expert VRAM tier`; refunded only on disable, `:872`) — not a leak. **D2's per-request re-base (`vaayu_base.py:6219`) is what closed the ratchet**, and the only cap event anywhere in `logs/` is pre-D2 (`2026-11-24T10:52:51`, `3.17 -> 3.11 GB`; the log behind the 42-request figure, `run-2026-11-24T03-22-54Z`, is GONE from disk — that number was never re-verifiable). **The tier was full and working, so zero caps is not an empty-tier artifact:** `expert_vram_hit_rate` **0.196-0.452, mean 0.293** (arm 1), 0.279-0.292 (arm 2), `expert_ram_hit_rate` 0.186-0.298, `gb_per_token` 8.6-16.0, peak process VRAM 7.22-9.30 GB / **13.89 GB**. **Run:** one boot at `main` `0485b88`, `config_local.py` untouched (md5 `caae6ccf…` before AND after), MiniMax-M2.7 EXL3 / `flash_attention_2` / `MAX_SEQ_LEN=32768`; load tier **3.1 GB (~348 experts) restricted to the first 43/62 layers**, `5.06 GiB of the reserve stays unlent`. Arm 1 = 25 x ~1,501 tokens uncapped (server `cap` 31,266-31,267, so **32,768 admitted every time**), TTFT 24.6-26.9 s; arm 2 = 3 x 21,552 tokens uncapped (`cap` 11,216), TTFT 160.5 / 161.0 s; all cancelled after 8 content chunks (`finish: cancelled`, `cancel_reason: stream_closed`, 10-21 tokens). 27 of 28 rows logged — `d8c-l02` finished on the client (167.6 s) but was not flushed before teardown. The ONLY thing that zeroed the tier was the prefix-restore admission, refunded in the same millisecond (`need 8413 MiB … tier budget 2951 -> 0`, then `tier refund: 0 -> 2951`) — D2 working. **WHY THE PRIZE WAS NOT THERE EITHER (the mechanism, from the capped run `run-2026-11-27T11-32-46Z`): the elastic tier's premise is INVERTED on this model.** At 1,500-token prompts driver-free at the prefill->decode boundary is 3,084-8,562 MiB and the tier keeps its **full planned 2,703 MiB**; at 21,550 tokens driver-free is ~1.2 GB and the re-base cuts it to 989-1,057 MiB (**−63 %**). So the requests whose reserve is idle **already get the whole tier**, and the slow requests have **nothing to lend** — and `5.06 GiB` is an accounting figure, not a deliverable one: measured driver-free on a short request was **3.34 GB**, so a realisable lend is ~3.1 GB, inside the settled decode bound. **The decode-graph blocker is therefore never reached, which also means D2 KEEPS ITS SEAT** — an `ElasticTier` disables `_rebase_expert_tier` for every request (`vaayu_base.py:6238-6242`), i.e. it would have traded a released cold-OOM guard (R1) for a prize now measured at zero. **LIMIT, stated not hidden:** every request was cancelled after 10-21 tokens, so this proves *no ratchet under uncapped admission with SHORT generations, tier full*. **RE-OPEN CONDITION:** a run of FULL-LENGTH generations (no cancel, ~70 min GPU at 15 requests) showing a surviving cap — `_old` below `planned − pool charge` and falling. **§8:** no code changed, so no knob, nothing plumbed, nothing banked; the suite floor was deliberately NOT re-established (the rule binds before changing CODE) and the live floor is `4651 passed, 94 skipped, 0 failed` (collect-only 4745) at `726c74b` (corrected 2026-12-07 — this verdict first cited 4617 at `6e8b798`, which `726c74b` descends from). **SETTLED — DO NOT RE-OPEN:** *"enable the elastic expert tier on MiniMax to stop the admission ratchet"* — killed by **0 cap events over 27 uncapped requests at a 29 % tier hit rate**. **FOR RUDRA (answers the deferred §11.4/Q8-4):** on `main` an uncapped request costs the expert VRAM tier **nothing measurable**, so **R6 drops from requirement to nicety** for tier-stability reasons (it keeps its other justification: a cap is what leaves window for the reply, bounding `cap` at 31,266 rather than the client's intent). Vaayu need not advertise a recommended `max_tokens` ceiling to protect the tier. Evidence: `docs/2026-12-07-D8-C-ratchet-remeasure-RESULTS.md`, `logs/run-2026-12-07T05-53-38Z/`, probe + raw JSON in `docs/superpowers/specs/2026-12-07-D8-C-artifacts/`.

Full pre-close text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-07".

## [x] OOMD-KILL — Vaayu SIGKILLed mid-session by systemd-oomd; shipped as a systemd service — **CLOSED 2026-12-04, all five items verified.** Verdict: the service holds. Under ~16 min of three-session MiniMax load the unit hit its own `MemoryMax=28G` and was cgroup-OOM-killed (`CONSTRAINT_MEMCG`, `oom_memcg=/system.slice/vaayu.service`, `status=9/KILL`, anon 16.75 GiB + pinned shmem 10.12 GiB = 26.95 GiB of 28 GiB), **`systemd-oomd` killed nothing, no `user.slice` process died, and `Restart=always` was serving again 12 s later.** The remaining over-commit is `SVC-REGRESSION` Bug 2's, not this row's. Full text moves to `todo-backlog.md`

Full text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-04".

## [x] SVC-REGRESSION — the systemd service's two regressions: Bug 1 FIXED + verified on-device 2026-11-02; **Bug 2 (host-RAM elastic prefix pool, merged `53e721a`) CLOSED 2026-12-09 — ON-DEVICE ACCEPTANCE RAN, BOTH ARMS PASS.** Full text in `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-09"

**Verdict, one sustained MiniMax-M2.7 run at `ce068e8` under a 28 GiB cap** (`systemd-run --user -p MemoryMax=28G`,
server AND both driver arms in ONE cgroup; `memory.max` read back 30,064,771,072, byte-identical to `vaayu.service`'s
`MemoryMax=28G`, which stayed `disabled`/`inactive`). Run `logs/run-2026-12-09T04-47-31Z`; `logs/` is pruned so every
artifact is copied to `docs/2026-12-09-BUG2-ACCEPTANCE-artifacts/`. Detail:
`docs/2026-12-09-SVC-REGRESSION-BUG2-ACCEPTANCE-RESULTS.md`.
**ARM 1** (`docs/2026-12-04-sustained-load-driver.py` UNCHANGED, 10:17:52→11:28:01 IST, 353 turns): `memory.events`
`oom_kill` **delta 0** (`low/high/max/oom/oom_kill/oom_group_kill` all 0 before, after each arm and at teardown);
`memory.current` **peak 28.098 GB = 93.46 %** of the 30.065 GB cap, **1.966 GB headroom**; `NRestarts=0`;
`stalls.log` 21 armed / **0 dumps**. The prompt ladder reproduces the 2026-12-04 control turn for turn
(3413…20027, 19871, **27725**, 27530, 27530), and **at the control's fatal 27,725-token request the cut fired
(`binding: yes, cut 4.26 GB for 27725 incoming tokens, evicted 3.06 GB`) and the request COMPLETED** (ttft 154.5 s),
then two more 27,530-token turns — where the control was SIGKILLed inside `store()`. BOTH shrink paths fired and the
standing-budget one did as much work as the cut: 3.08 GB evicted at `binding: no` (budget following a falling basis)
then 3.06 GB by the cut; budget 12.69→9.89→7.87→5.24→4.41→**6.72** GB, elastic both ways. **Reuse IMPROVED, not lost:**
at 20k tokens control match 0 / ttft 116.5 s vs this run match 13,403 / **46.8 s** (2.5×) — the pre-fix pool was over
capacity and cascade-evicting; reuse is lost only at 27.5k, where the control had already lost it and then died. Final
pool stats `22hit/1miss/3evict hit_rate=96% … borrow=8 cap_evict=3`, 0 `RESTORE DECLINED`. Both designed warnings fired
once each (`prefix pool shrunk to 5.10 GB … 2 session(s) kept`; `prefix pool over capacity … holds 1 session(s)`).
**LIMIT of arm 1, stated:** the driver's uncapped growth law walls into `max_seq_len` at turn 16, so turns 16–353 are
clean `400 ContextTooLong` (0.2–11.5 s) and **the real pressure ends at ~22 min, not 70**; the peak is inside that
window. Byproduct: over the 52.9-minute refusal spin `memory.current` crept **+1.366 GB** (23.850→25.215) with no
request succeeding (ever-larger refused prompts, allocator-retained, released at the next real request).
**ARM 2 (`max_tokens` OMITTED, `docs/2026-12-09-omitted-max-tokens-arm.py`, same boot, warm pool).** Premise confirmed
on the wire, not assumed: every row records `prompt_tokens + cap == 32768 == max_seq_len` exactly (1079+31689,
17384+15384). **The cut asked 0.17 GB on a 1,079-token request**; the pre-fix formula
(`len(prompt_ids) + (j.cap or 0)`) would have asked the full window = **5.04 GB, one whole full-length entry — a 29.6×
over-cut** in the normal coding-agent shape that four task reviews missed. The cut is prompt-proportional and nothing
else: 0.17 GB/1,079 tok and 2.67 GB/17,384 tok are both **153.7 kB/token** = the pool's own measured rate
(`packing_ratio` 0.6054 × 253,952 B, `ratio_source` now `measured`). Reuse survives it: whole-entry re-match served in
**0.55–0.60 s against 22.89 s cold (41×)**. `cap_evict` did not move in arm 2 because the basis RECOVERED to
8.84–11.85 GB, **not** because the pool was empty — `prefix_pool_bytes` was 4.23–7.24 GB throughout, which is the
condition the criterion attaches to that read. One 400 in arm 2 is the driver's own sizing (38,984 > 32,768 tokens).
**LEVER STOP RULE — MEASURED, PASS:** peak `resident_bytes()` **8.179 GB** minus one full-length entry
(32,768 × 153,754 B = **5.038 GB**) = **3.141 GB**, above the ~2 GB stop line, so the pool IS a sufficient consumer and
the row does NOT re-decide the shape. (Derived estimate was ~6.2 GB — measured it is about half. The shrink actually
delivered 6.14 GB across arm 1's two events, more than the single-point lever, because the budget fell repeatedly.)
**FROZEN-`gc` CHECK — FINDING FILED, against the CRITERION, not the code.** A dedicated probe was needed because inside
arm 1 every eviction is masked by the prefill of the request the cut made room for: with the server idle the cap was
tightened to 22 GiB and ONE 1,079-token whole-entry HIT sent → `evicted 4.23 GB` while cgroup `anon` fell only
**0.676 GB** and `memory.current` 0.677 GB (1 s sampling). **The literal criterion FAILS by 3.55 GB. Its premise is
REFUTED:** with the cap restored, re-growing the pool by **+2.507 GB** (`prefix_pool_bytes` 0.498→3.005) moved cgroup
`anon` by **+0.001 GB** — the freed pages were retained by the allocator and REUSED at zero cgroup cost, which cyclic
garbage behind a frozen `gc` could not be. Corroborated: arm 1's `memory.current` fell 28.098→21.583 GB while still
serving 27.5k turns, and at rest cgroup `anon` (8.77 GB) exceeds `resident_bytes()` (7.24 GB) by only **1.53 GB**,
which bounds ALL non-pool anon. **Restate the criterion as "a shrink must make its bytes available to the next store
without growing the cgroup"** — what was measured — not "a shrink must lower RSS", which a lazily-trimming allocator
never satisfies and which would have read here as a defect. This is the only finding; no code change is implied.
**Floors re-measured at `ce068e8` before the arms:** suite **`4819 passed, 94 skipped, 0 failed in 425.46s`**;
collect-only **4913** = 4819+94 (**the row's 4908 was stale**: 4814+94 at `67fb2a3`); `config_local.py` md5
`26ea0f4ddb0c240ddeffca9f7318684b (was `caae6ccf7fd13745458e96b3e3909b79` until 2026-12-19, when V-B corrected a stale comment in it; comment-only, no knob moved)` unchanged after the run; the six cgroup/basis files **52 passed** (**not 49** — the
fix wave added 3: 16+12+3+2+3+16), `test_scheduler_prefix_rebudget_hook.py` 7 passed; dense gate 1B **8 passed, ppl
11.90** and 70B-exl3 **8 passed in 171.42s, ppl 8.87**, both `flash_attention_2`, 70B `pinned=20/80 streamed=60`.
**Open rows touched:** `[bug] PEEK-KEY-COUPLED-AND-UNTESTED` re-open condition (a) **NOT met** —
`grep -c "re-budget skipped"` over the whole `server.log` = **0**, the hook never hit its best-effort `except`;
`[bug] BUDGET-GUARD-SHORT-CIRCUITS-ON-EFF` untouched (pre-existing, test-only). §8 unchanged (no knob ×3; plumbed at
`BatchScheduler._run` and measured there — every served request produced a hook line). §9: no Rust, no PyPI.
Teardown: `stop` honoured in **1.588 s**, unit inactive, no server process, GPU back to the desktop's 488 MiB.

- [ ] **SVC-REGRESSION-IDS-IDENTICAL, deferred acceptance criterion: generated ids identical to a pre-`801dcd0` run.** Needs a
  fixed-prompt greedy A/B against a pre-`801dcd0` checkout, i.e. a second MiniMax boot of hours; not checkable from any run
  folder (no ids/completion text by the support-artifact rule). Deferred by the user 2026-12-08, STILL DEFERRED after the
  2026-12-09 acceptance run. WEAK bar: eviction policy changes WHICH prefix is reused, not the arithmetic. **The 2026-12-09
  run raised NO quality doubt** (22 HIT / 1 MISS / 0 `RESTORE DECLINED`, whole-entry matches served in 0.55–0.60 s, both
  dense ppl figures unmoved at 11.90 / 8.87), which is the row's own re-open condition, so it stays parked.


---

## ARCHIVE — rows closed 2026-12-10 (moved from `todo.md`)

## [x] [bug] BUDGET-GUARD-SHORT-CIRCUITS-ON-EFF — `tests/test_budget_sites_cgroup_aware.py`'s AST guard stops examining a sizing-helper argument the moment it finds ONE `effective_available_bytes()` call anywhere inside it, so any other term beside it is never checked. **PRE-EXISTING, found 2026-12-08 by the `feat/host-ram-elastic-prefix-pool` final whole-branch review; filed, NOT fixed. It gates nothing today** — every live call site is clean (`test_vaayu_base_budget_reads_go_through_effective_available` passes) — but this branch leans on that guard harder than before, because the pool add-back deliberately widened it to accept `basis + pool_cur`.

**Mechanism, read off the code 2026-12-08:** `_guard_problems` runs `if _calls_eff(arg): continue`, and `_calls_eff` is `_calls(node, "effective_available_bytes")`, i.e. "contains such a call ANYWHERE in the subtree" — not "is such a call". So the per-name origin analysis below it, and the `basis + pool` Add shape check, are both skipped for the whole argument.

**MEASURED, not assumed** (the reviewer's stated example is actually CAUGHT, so the row says what is really wrong). Run against `_guard_problems`:
- `compute_prefix_cache_budget(effective_available_bytes() + psutil.virtual_memory().available)` → **caught** (`reads .available directly`). The raw-`.available` check runs BEFORE the `_calls_eff` short-circuit, so this exact shape is not the hole.
- `compute_prefix_cache_budget(effective_available_bytes() + _host_free())` → **`[]`, passes unexamined.**
- `compute_prefix_cache_budget(effective_available_bytes() * 3 + mystery)` → **`[]`, passes unexamined.**

So the hole is: anything that is not an `.available` ATTRIBUTE read — another helper call, a bare name, a scaling of the basis — rides in free beside a basis call. The guard's own negative tests (`test_the_guard_still_rejects`) never cover this because every one of their expressions omits the basis call or uses `.available`.

**Fix when picked up:** make the short-circuit require the basis to be the argument's only sanctioned ORIGIN rather than merely present — e.g. treat a bare `effective_available_bytes()` call as a `basis` source in the same `sources`/`kinds` machinery the pool add-back already uses, so `basis + pool` is the only Add accepted and a third term is rejected. Add negative cases for the two shapes above. Test-only change; no production code.

**CLOSED 2026-12-10, FIXED test-only** — the fix shipped is the one this row proposed: the short-circuit now classifies a bare basis call as a `basis` source instead of skipping the argument. Verdict and numbers in `todo.md`'s closed row; detail in `docs/2026-12-10-BUDGET-GUARD-SHORT-CIRCUITS-ON-EFF-RESULTS.md`.

## [x] [bug] FIELDS-ACCEPTED-UNREAD — the server DECLARES four request fields it never reads — and a fifth, `n`, that it DID already refuse, with the wrong status code and no refusal row. **The row's own opening count was WRONG and is corrected below: FOUR, not five.** **Promoted 2026-12-09 out of the closed `DOCS-README-REWRITE` row's leftover bullet: it is a serving defect, not a docs task. USER DECISION TAKEN BEFORE ANY CODE.** This is a CLAUDE.md §8 failure already shipped — fields plumbed into the schema, reachable by every client, inert on the serving path.

**THE FACTS, as they stand after the mid-build correction below.** `ChatCompletionRequest` declares the fields; **FOUR** of them are declaration-only — read NOWHERE, in `schemas.py` or on the serving path (re-checked at `1ad871d`: `seed`, `tool_choice`, `kv_cache_mode` and `drafter_model_path` appear in `schemas.py` only at their declarations, lines 111/120/130/131, and that file's only validators are `_flatten_content`, `_normalise_stop` and `_only_one_choice`). The fifth, `n`, was ALREADY refused — see its bullet:
- `seed` (`vaayu/server/schemas.py:111`) — `grep -rn '\bseed\b' vaayu/server/*.py` outside `schemas.py` is **EMPTY**. NOT cosmetic, because **sampling IS live**: `engine.py:709-715` sets `do_sample=True` + `temperature`/`top_p`/`top_k` whenever `temperature > 0`. So a sampled request is unreproducible and the client cannot tell. Request-path seeding does not exist anywhere in `vaayu/` — `manual_seed`/`torch.Generator` appear ONLY in kernels and quantisers (`gated_delta_kernels.py:298/313/324`, `packed_expert_kernels.py:945`, `routed_fused3d.py:280-281`, `turboquant.py:51/69/81`) — so honouring it is NEW behaviour, not a re-wire.
- `tool_choice` (`schemas.py:120`, typed `Any`) — same grep, EMPTY. It has real behavioural meaning (`"none"`, `"required"`, `{"type":"function","function":{"name":…}}`) and tools ARE supported, so a client that DEMANDS a tool call is served whatever the model felt like.
- `n` (`schemas.py:110`) — **PREMISE CORRECTED 2026-12-09, mid-build, by the Task 1 implementer: `n` was NOT part of this bug, and the controller's claim that it was is WITHDRAWN.** `vaayu/server/schemas.py:153-160` at `1ad871d` held `@field_validator("n")` `_only_one_choice`, which raised on `n != 1`, so FastAPI already answered **422**. `n: 3` was NEVER silently ignored and `documentation/server.md:213` ("only `1` is accepted") was **TRUE**. The controller's grep looked for READERS on the serving path and excluded `schemas.py`; a pydantic validator is enforcement INSIDE `schemas.py`, so a four-field bug was promoted to five. **So the bug is the FOUR fields the original bullet named.** What `n` DID have, which is smaller and real: the 422 carries FastAPI's `{"detail": [...]}` body instead of Vaayu's `{"error": {...}}` shape, so an OpenAI SDK misparses it; and pydantic rejects BEFORE the route, where `write_arrival` lives (`app.py:1010-1020`), so an `n` refusal produced NO arrival record and NO `requests.jsonl` refusal row — invisible in a mailed `logs/run-*/`. **USER RULED 2026-12-09, after the correction was put to them: KEEP the 400** (the pick they had already made), and carry the validator's own explanatory sentence into the 400 message so the reasoning is not lost. Cost if wrong, as stated to them: a wire-visible status change on a field nobody reported broken.
- `kv_cache_mode` (`schemas.py:130`) and `drafter_model_path` (`schemas.py:131`) — read ONLY as SERVER config (`app.py:38/39` dataclass, `:765/:766` into `from_pretrained`, `__main__.py:25/26`, `envinfo.py:76/498/507`). The PER-REQUEST field is never read.

**THE USER'S THREE PICKS, 2026-12-09, taken before any code:**
1. **`seed` — HONOUR it.** Stated cost if wrong: transformers **5.5.4**'s `generate()` takes **no** `generator` kwarg (signature read: `inputs, generation_config, logits_processor, stopping_criteria, prefix_allowed_tokens_fn, synced_gpus, assistant_model, streamer, negative_prompt_ids, negative_prompt_attention_mask, custom_generate, kwargs`; `GenerationConfig.generator` absent), so honouring means seeding the **PROCESS** RNG (`torch.manual_seed`) immediately before the model call. That is global state, exact only for a request that runs ALONE — hence the batching clause below.
2. **`n != 1`, and a CONSTRAINING `tool_choice` — 400.** (For `n` this REPLACES a 422, per the correction above — re-affirmed by the user 2026-12-09 once that was known.) Refuse `"required"`, any dict (`{"type":"function",…}` and any other shape), and any non-str/non-dict value. Stated cost if wrong: it breaks a client that sends the field harmlessly. Judged acceptable because OpenAI SDKs default `n=1` and `tool_choice=None`, and a client that REQUIRES a tool call would rather fail than be served prose.
3. **per-request `kv_cache_mode` / `drafter_model_path` — WARN, serve on.** Both are load-time settings; a per-request value can never be honoured. `tool_choice: "none"` also warns (suppressing a tool call is a prompt-render decision, not built) — and **only when `req.tools` is non-empty**, since with no tools `"none"` is satisfied trivially. `"auto"` is silent: it IS what the server does.

**DESIGN DECISIONS ALREADY SETTLED (so the build does not re-litigate them):**
- **Validation lives in the ROUTE, not pydantic.** A `@model_validator` makes FastAPI answer **422**; OpenAI answers **400**. Use the existing `_error(400, …, "invalid_request_error")` (`app.py:406`) in `chat_completions` (`app.py:984-985` — the brief's `:949` had DRIFTED), beside the `MissingSessionId` refusal, and file a `_refusal_row` the same way so the refusal lands in `requests.jsonl`.
- **The ignored-fields notice is a MODULE-LEVEL function in `engine.py`, not an `EngineHandle` method.** It inspects the request only and needs nothing off the model. A method would have to be added to the two fakes that implement `notice_if_speculation_skipped` (`tests/test_server_app.py:57`, `tests/test_s33_host_edits.py:471`) or it would silently no-op in them — the §8 trap one level down. A function sidesteps that entirely.
- **ONE SSE `: warning` line, a real LIST in the body.** `_sse`'s `warning` parameter stays a single string (joined with `" | "`), which keeps the "ONE per request, not per span" invariant at `app.py:1370` and leaves its five existing test callers' signatures alone; `app.py:1277`'s `body["warnings"] = [warning]` becomes the actual list, since two notices can now fire for one request. Safe for `logs.note_if_warning`'s env.json harvest (it dedupes on the EXACT message and drops the newest past 200): the text is request-INDEPENDENT — **field NAMES only, no values, no ids** — so it dedupes to one entry however many requests carry it. That also satisfies the standing log rule (users mail `logs/run-*/`): a user-supplied `kv_cache_mode` string is never echoed.
- **A seeded request is NEVER batched.** `MAX_BATCH_SIZE` is a real config knob (`config.py:358`, default 1), so `engine.run_batch` IS reachable and one sampling call there serves every member — a seeded member's draw could not be its own. `scheduler._form` (`scheduler.py:377`) truncates the waiting window at the FIRST job carrying a seed, so a seeded job becomes head and runs alone on the next formation. Head-of-line and the contiguous-slice contract `select_width` depends on are both preserved, and the seed is then exact under ANY `MAX_BATCH_SIZE` instead of "exact unless batched".
- **`seed` is applied at the two SERIAL `build_generate_kwargs` call sites** (`engine.py:878` non-streaming, `engine.py:1047` streaming), immediately after the kwargs are built and before the worker thread starts. `torch.manual_seed` is process-global, so seeding on the asyncio frame covers the `_work`/`_pump` thread. The third call site (`engine.py:1305`, `run_batch`) is deliberately NOT seeded — the `_form` rule above means no seeded job can reach it.

**TRAPS, read or measured, that this build must not step in:**
1. **Defaults must not fire the warning.** `temperature=0.0`, `top_p=1.0`, `top_k=0`, `n=1`, `stop=[]`, `tool_choice=None` are what every OpenAI SDK sends. `speculative_ignored_sampling`'s docstring (`vaayu_base.py:1261-1273`) exists for exactly this reason. A warning on every request is worse than silence.
2. **`seed=0` is a legitimate seed.** Test `None` vs `0` separately; a truthiness check is the bug.
3. **`tool_choice` is `Any`** — it can arrive as a string OR a dict OR anything. The classifier must not raise on a dict.
4. **The non-streaming `warnings` array is written as `[warning]`** (`app.py:1277`) — one element. Check for a test pinning its length before widening it.
5. **`enable_thinking`, `user`, `session_id`, `stream_options` are READ** — do not sweep them into the ignored list.

**CLAUDE.md §8, answered up front:**
1. **Knob? NO.** A server configurable that changes which declared fields are honoured would be worse than the bug it hides. Nothing lands in `vaayu/server/config.py`; `vaayu/server/README.md` needs no new entry. STATED, not assumed.
2. **Plumbed?** `seed` → process RNG at `engine.py:878`/`:1047`; the 400 → the route at `app.py:984`; the warning → the route, then the SSE `: warning` comment (`app.py:1466`) and the body's `warnings` array (`app.py:1277`).
3. **Reachable in the server's actual mode? ALMOST all of it — CORRECTED 2026-12-09 by the final whole-branch review, which caught this answer stating a falsehood.** `app.py`'s single POST route is the only entry; the live one-at-a-time gate is `BatchScheduler._run` → `_run_serial` (NOT `EngineHandle.slot()`, which has no production caller — nothing is gated on it). **REACHABLE at the shipped default:** all three 400 refusals (`n`, `tool_choice`, `seed`), the ignored-fields warning on BOTH response shapes, and the `seed` seeding itself. **NOT REACHABLE at the shipped default — BANKED, not shipped:** the batch-exclusion half, i.e. `scheduler._form`'s truncation of the candidate window at the first seeded job. It sits PAST `_form`'s `if not self.batching_enabled or len(self._waiting) < 2: return self._waiting[:1]`, and `batching_enabled` requires `max_batch_size > 1` AND `_active_attn_impl == "sdpa"`, against a `MAX_BATCH_SIZE` default of **1**. So it executes zero instructions as shipped and **unit tests are its only coverage**. WHAT UNBLOCKS IT: an operator setting `MAX_BATCH_SIZE > 1` on an sdpa load — i.e. backlog #37, the parked batching retest. It was built anyway, deliberately and with the user's picks in hand, because without it `run_batch` would silently serve one sampling call to several seeded members, and "seed is exact unless you turned batching on" is a worse contract than "seed is exact, and a seeded request runs alone".
4. **`documentation/server.md` §4 is corrected on this branch** — twice: once to describe the new behaviour, then again after the on-device measurement below proved the first `seed` claim false, plus the final review's catch that a NON-INTEGER value is a pydantic **422**, not the 400 the page promised.

**TASKS** (offline TDD is enough to prove a field is read and a warning fires; one dense arm is the only on-device need):
- [x] re-establish the floors at `1ad871d` BEFORE touching code (below), then TDD each piece test-first
- [x] `n != 1` → 400 `invalid_request_error` + `_refusal_row`; tests for `n=1` silent, `n=3`, `n=0`
- [x] `tool_choice` classifier (str/dict/other) → 400 for `"required"`/any dict/any other type; `None` and `"auto"` silent; `"none"` warns only with `tools`
- [x] ignored-fields notice as a module-level function in `engine.py`; fires on `tool_choice: "none"`(+tools), `kv_cache_mode`, `drafter_model_path`; NEVER on a defaults-only request; names fields, never values
- [x] route collects BOTH notices → one joined `: warning` line, `body["warnings"]` a real list; test two notices on one request through both response shapes
- [x] `seed` honoured at `engine.py:878` and `:1047`; test `seed=0` vs `None` distinctly; test the batch path is NOT seeded
- [x] `scheduler._form` truncates the window at the first seeded job; test a seeded head runs alone and a seeded second member is not batched
- [x] `documentation/server.md:205-216` rewritten: `n` line corrected, the "no effect" sentence replaced by what each field now does
- [x] wire proof on the FakeEngine-over-real-uvicorn pattern (TestClient cannot see uvicorn's own behaviour): the 400s and the warnings on a real socket
- [x] ON DEVICE, FOREGROUND, one model at a time: two `temperature=0.7, seed=42` requests on dense Llama-3.2-1B (`/home/a/code/ai-ml/models/Llama-3.2-1B-Instruct`, seconds not minutes) return IDENTICAL ids; and a third with a different seed differs. **RAN, AND THIS ACCEPTANCE AS WRITTEN FAILED — see the verdict below. The engine is not at fault; the acceptance criterion was.** Run inside `systemd-run --user --scope -p MemoryMax=28G -p MemorySwapMax=0`; copy `logs/run-*/` out IMMEDIATELY (`logs/` is pruned)
- [x] re-run the floors + both dense gates; a sub-0.5 pp ppl move is one draw's noise, not a regression

**FLOORS at `1ad871d`, measured FOREGROUND 2026-12-09:** suite **4840 passed, 94 skipped, 0 failed (388.25 s)**; collect-only **4934**; the six cgroup/basis tests (the five `tests/*cgroup*` plus `tests/test_rebudget_prefix_pool.py`) **52 passed**; `vaayu/server/config_local.py` md5 **26ea0f4ddb0c240ddeffca9f7318684b (was `caae6ccf7fd13745458e96b3e3909b79` until 2026-12-19, when V-B corrected a stale comment in it; comment-only, no knob moved)** (must not change); dense gates **1B 8 passed 7.18 s ppl 11.90**, **70B-exl3 8 passed 170.15 s ppl 8.87 causality 0.000e+00**. Known pre-existing and NOT this row's: the suite tail's `ResourceWarning: unclosed file .../sessions/*.log`.

**VERDICT — 2026-12-09. BUILT, REVIEWED AND MEASURED; the four unread fields are read, and the one thing this row PROMISED that the hardware refused is documented instead of faked.** Branch `fix/fields-accepted-unread`, 9 commits `d315ff5..2f6c2dc` off `1ad871d`, built task-by-task with a fresh implementer and a fresh reviewer per task (7 tasks, 1 fix round on the seed task, 1 final whole-branch review on opus: 0 Critical, 2 Important, both fixed).

**WHAT SHIPPED.** (1) `n != 1` → **400** `invalid_request_error` + a `requests.jsonl` refusal row, label `UnsupportedN`, carrying the deleted validator's own sentence ("Concurrency is 1 on this hardware — N>=2 at long context is a settled refusal, not a missing feature") so that reasoning is not lost. (2) A constraining `tool_choice` → 400, label `UnsupportedToolChoice`, through ONE classifier `vaayu.server.schemas.classify_tool_choice` returning `"accept"` (`None`, `"auto"`) / `"unenforced"` (`"none"`) / `"refuse"` (everything else, every dict included; `True` refuses, since `bool` is an `int`) — one notion of "constraining", so the 400 and the warning cannot disagree. (3) An out-of-range `seed` → 400, label `UnsupportedSeed`. (4) `notice_if_fields_ignored(req)`, a MODULE-LEVEL function in `vaayu/server/engine.py` (deliberately not an `EngineHandle` method: two test fakes implement `notice_if_speculation_skipped`, and a method would have silently no-opped in them — the §8 trap one level down), naming `tool_choice: "none"` (only with `tools`), per-request `kv_cache_mode` and per-request `drafter_model_path`, surfaced in the non-streaming body's `warnings` array (now a real LIST, since two notices can fire) and as ONE joined SSE `: warning` comment (`_sse`'s signature deliberately NOT widened, preserving its "ONE per request" invariant and leaving seven existing test callers alone). (5) `seed` HONOURED by `seed_if_requested(req)` → `torch.manual_seed` at the two SERIAL `build_generate_kwargs` call sites, with `scheduler._form` truncating the candidate window at the first seeded job so a seeded request runs alone.

**THE `seed` BUG THE REVIEW CAUGHT, and why its fix is shaped as it is.** `seed: int | None` had NO bounds, and `torch.manual_seed` accepts only **`[-2**63, 2**64-1]`** — verified by RUNNING all four boundary values on the installed torch 2.11.0+cu130: `2**64`, `-2**63-1` and `10**30` each raise `ValueError: Overflow when unpacking long long`. That raise sat inside `generate`/`stream`'s outer `try`, so it reached the 500 `internal_error` bridge — the frame Rudra's classifier reads as NON-transient, i.e. it ENDS the run. A client seeding with `random.getrandbits(128)` hits it, and before this branch the field was inert, so the fix had created a new client-reachable 500. **Fixed in the ROUTE with a 400 + refusal row, NOT with a pydantic `Field(ge/le)` bound** — a bound answers 422 with FastAPI's `{"detail": […]}` and writes no refusal row, because pydantic rejects before the route where `write_arrival` lives, which is exactly the defect the user ruled against for `n`. The limit is commented as a torch/C-type limit, not a model number (§5).

**THE PREMISE THIS ROW GOT WRONG, withdrawn in full.** The row opened claiming FIVE unread fields and that `documentation/server.md:213` was FALSE. Both wrong: `schemas.py:153-160` held `@field_validator("n") _only_one_choice`, so `n != 1` already raised and FastAPI already answered **422**, and that page line was TRUE. FOUR fields, not five. The Task 1 implementer disproved it by reading the file at base and escalated rather than ruling; the user was asked and ruled to keep the move to a 400 anyway, for the error-body shape and the missing refusal row. Detail in the `n` bullet above.

**THE ON-DEVICE ACCEPTANCE FAILED AS WRITTEN, AND THE ROOT CAUSE IS NOT A SEEDING BUG.** Two `seed: 42` requests on dense Llama-3.2-1B through the real server (temperature 0.7, `max_tokens` 48, `stream: true` explicit, same prompt) returned DIFFERENT ids from the first token: `[16384, 19587, 17301, …]` vs `[44, 1662, 10027, …]`. A draw-site probe settled it: **all 48 pre-draw RNG states are identical dict-for-dict** across the two requests (cuda seed 42, offset `0 → 192`, strictly `+4` per draw, cpu md5 constant, ZERO `exponential_` calls), yet **48/48 probability vectors differ**. Request 2 is served as a **prefix-cache HIT** (`match_len=42/43`, prefill only 1 new position) while request 1 is a cold MISS — a DIFFERENT computation — so at temperature 0.7 the same uniform draw crosses a different cumulative boundary (draw 0: r1 top `(791, 0.375790)` → id 16384; r2 top `(791, 0.405918)` → id 44). **CONTROL ARM, `ENABLE_PREFIX_CACHE=False`: all 48 probs md5 equal, all 48 draws equal, both 48-id lists identical, same text.** Four hypotheses were killed with evidence, including the controller's own leading one (that something consumed extra RNG — the offsets refute it), position-in-process perturbation of the forward (with the cache off, request 2 is bitwise identical to request 1 at all 48 steps; position costs latency only, ttft `0.335 → 0.022 s`), the recorded "dense goes through the greedy speculative path" trap (the logged stack at EVERY draw is `streaming.py:103:_run → vaayu_base.py:7687 → utils.py:2543:generate → utils.py:2791:_sample`), and a wrong-device generator. Also FALSIFIED: the premise that a distinct `session_id` forces a MISS — `AUTO_PREFIX_MATCH=True` matches anyway. `tests/test_prefix_hit_bitwise_gate.py` still passes, so the pool moves ZERO bits; the residue is the prefill row count, which that gate's own docstring already documents. Detail: `docs/2026-12-09-seed-divergence-ROOTCAUSE.md`.

**USER RULED on the trade, with both costs stated: DOCUMENT THE LIMIT, DO NOT BYPASS.** A seeded request does **NOT** decline prefix restore. The rejected option was real and half-built — the decline branch already exists at `vaayu/vaayu_base.py:7642`/`:7652` and its streaming twin `:8035`/`:8047`, and the control arm proves it would work — and was rejected on cost: a declined restore means a cold prefill, this project has measured a prefix HIT at **7.0 s against 82.3 s cold** on the 70B, and the agent Vaayu powers re-sends largely overlapping context every iteration, which is precisely the case a bypass forfeits. **Cost of the ruling, as stated to the user:** a client wanting reproducibility across repeated identical requests cannot have it and must set `ENABLE_PREFIX_CACHE = False` itself, giving up the server's main TTFT lever. **So the shipped promise, now on the page, is: the same `seed` starts the same sequence of draws, and two seeded requests match only when the model does the same work for both — sending the same request twice usually does NOT, because the second reuses the first's work.** RE-VERDICT: under that corrected claim all three acceptance points are MEASURED and hold.

**TWO BEHAVIOUR CHANGES TO SHARED INFRASTRUCTURE, PARKED BUT NOT DROPPED (§6).** Both are consequences of `_form`'s seeded truncation and both are unreachable at `MAX_BATCH_SIZE = 1`; re-open either if backlog #37 (the batching retest) ever turns batching on. (a) **`_note_if_never_admitting` can no longer fire under all-seeded traffic** — the seeded early returns skip `_formation_attempts += 1`, which is honest ("no formation was attempted") but means an operator at `MAX_BATCH_SIZE > 1` whose client always seeds pays sdpa's 2-4 % forever and is never told, the exact situation that notice was written for. (b) **A seeded head still burns the whole `batch_wait_s` window** in `_coalesce`, which runs BEFORE `_form`, waiting for company it can never batch with — a pure TTFT cost, structural for every seeded request once batching is on.

**ALSO PARKED, with rulings:** no `try/except ValueError` around `torch.manual_seed` as belt-and-braces against a future torch whose range differs (§2 — the installed range was verified by running all four boundaries; re-open on a torch upgrade that moves them); `tool_choice: "none"` is warned about and NOT honoured, so the tools are still rendered and the model may emit a call a client forbade (user-ruled WARN-and-serve; the known client sends neither `tool_choice` nor `seed`, so the blast radius is nil today); `classify_tool_choice`'s redundant-but-defensive `isinstance` check; and the final review's note that `extra="ignore"` still silently drops OTHER OpenAI fields (`parallel_tool_calls`, `response_format`, `logprobs`) — the same §8 class as this row, outside its four named fields, and a candidate for a follow-up row.

**EVIDENCE, re-run by the controller itself at `2f6c2dc` rather than quoted from a subagent:** suite **4899 passed, 94 skipped, 0 failed (391.21 s)**; collect-only **4993**; `vaayu/server/config_local.py` md5 **26ea0f4ddb0c240ddeffca9f7318684b (was `caae6ccf7fd13745458e96b3e3909b79` until 2026-12-19, when V-B corrected a stale comment in it; comment-only, no knob moved)** UNCHANGED; `git status` clean. That is **+59 tests** over the 4840/4934 base floor. Dense gates: 1B **8 passed, 6.32 s, ppl 11.90**; 70B-exl3 **8 passed, 172.03 s, ppl 8.87, causality 0.000e+00** — both exactly on their stated figures, well inside the 0.5-0.7 pp single-draw noise. A real-socket wire probe (real uvicorn, real app, `FakeEngine`, raw httpx, `stream` explicit on every request) passed **20/20**, and the controller MUTATION-TESTED it on a copy: inverting one expected status and swapping one accept case to a refused value produced **11 FAIL lines and exit 1**, so it can genuinely fail. Artifacts: `docs/2026-12-09-fields-accepted-unread-acceptance/` and `docs/2026-12-09-seed-divergence/`.

**OUT OF SCOPE, deliberately:** `tune_advisor.py`'s developer-machine `MODEL_PATH` default and the stale `install.sh` header / `setup.py` description (the other two leftover bullets — pick-up-and-go, neither a serving defect); honouring `tool_choice: "required"` by constrained decoding; per-stream seeding inside a real batch.

## ARCHIVE — rows closed 2026-12-09 (moved from `todo.md`)

**`SVC-REGRESSION` closed 2026-12-09: Bug 2's ON-DEVICE ACCEPTANCE ran, BOTH ARMS PASS.** Verdict and
numbers are in the one-line row in `todo.md`'s closed list; detail
`docs/2026-12-09-SVC-REGRESSION-BUG2-ACCEPTANCE-RESULTS.md`, artifacts (copied out of the pruned
`logs/`) `docs/2026-12-09-BUG2-ACCEPTANCE-artifacts/`, arm-2 driver
`docs/2026-12-09-omitted-max-tokens-arm.py`. The row's text below is as it stood at close, with its
own stale figures left in place and corrected in the `todo.md` verdict: the suite floor is 4819/94/0
(matches), **collect-only is 4913, not 4908** (4908 = 4814+94, measured at `67fb2a3` before the fix
wave), and the **six cgroup/basis files are 52 tests, not 49** (the fix wave added 3). Its deferred
sub-item `SVC-REGRESSION-IDS-IDENTICAL` STAYS OPEN and lives on as its own row in `todo.md`.

## [x] SVC-REGRESSION — the OOMD-KILL systemd service cured oomd and introduced TWO new bugs — Bug 1 FIXED + VERIFIED ON-DEVICE 2026-11-02 (both arms); Bug 2 BUILT + MERGED to `main` 2026-12-08 as `--no-ff` `53e721a` (host-RAM elastic prefix pool, 15 commits, suite 4819/94/0 on the merged tree, NOT pushed) — ON-DEVICE ACCEPTANCE IS THE ONLY THING LEFT, user-driven, two arms (see WHAT UNBLOCKS THE ROW below)

**Full brief (self-contained: evidence, fix plans, tests, §8/§9):**
`docs/2026-11-02-SVC-REGRESSION-restart-loop-and-cgroup-throttle-BRIEF.md`

**Provenance:** Rudra's report `vaayu-backend-stall-bugreport.md` (repo root), runs D (2026-10-28) + E (2026-11-01/02),
MiniMax-M2.7 over Tailscale. Report claims "one bug, three surfaces" — **wrong, two independent bugs**, both created by
the 2026-11-01 service deployment. The oomd kill itself IS fixed: oomd never touched `vaayu.service` on Nov 1–2, no
cgroup OOM, peak 12.7 G vs `MemoryMax=28G`.

- [~] **Bug 2 — cgroup-aware ("dynamic") budgeter — CODE MERGED to `main` 2026-11-22 (`801dcd0..b051c03`, 5 commits);
  ON-DEVICE ACCEPTANCE STILL PENDING (user-driven).** STOP-RULE MOOT (see 2026-11-22 update below). Design:
  `docs/superpowers/specs/2026-11-22-dynamic-cgroup-aware-budgeter-design.md`. Plan:
  `docs/superpowers/plans/2026-11-22-cgroup-aware-budgeter.md`. All 4 tasks + a final-review fix wave, each
  subagent-reviewed clean; 20/20 off-device cgroup tests green.
  `[x]` T1 `effective_available_bytes()` reader (`vaayu/cgroup_limits.py`: `max(0,min(host,cap−unreclaimable))`, cap=min
  over leaf+ancestors of min(memory.high,memory.max), no-op when uncapped; trap `reclaimable=file−shmem`) + 12-case unit
  matrix · `[x]` T2 wire 3 vaayu_base sites (spec-preload :3061, expert ceiling+budget :3220/:3230, prefix :3662) +
  AST guard · `[x]` T3 wire O_DIRECT `_should_use_direct_io` + flip test · `[x]` T4 envinfo `host.cgroup_memory_cap_bytes`
  + `host.effective_available_bytes` + shared `cgroup_cap_bytes()` · `[x]` fix wave: dense RAM layer cache
  (`vaayu_base:~2995`) also routed through the basis (final-review Important), O_DIRECT log prints effective basis.
  **ACCEPTANCE FAILED 2026-12-04 — THE BUG IS REPRODUCED ON DEMAND, in ~16 min.** Criterion was "no cgroup OOM
  over a sustained run"; a cgroup OOM kill happened, kernel-named `oom_memcg=/system.slice/vaayu.service`,
  `CONSTRAINT_MEMCG`, `code=killed, status=9/KILL`, 14:34:36 IST. **At the kill: `anon-rss` 16.75 GiB +
  `shmem-rss` 10.12 GiB + `file-rss` 80 MiB = 26.95 GiB against the 28 GiB cap**, then an order-0 `GFP_KERNEL`
  charge failed. `shmem-rss` 10.12 GiB IS the pinned expert arena, resident **~1.75 GB above its own 9.12 GB
  budget**, and pinned shmem is unreclaimable with no swap. Planned budgets that boot summed ~22.4 GB
  (expert 9.12 + prefix pool 12.82 + non-expert 0.5). **WHY THE MERGED FIX DID NOT HOLD:**
  `effective_available_bytes()` works — `env.json` recorded `cgroup_memory_cap_bytes` 28.00 GiB and
  `effective_available_bytes` 15.44 GiB — but it is consulted **ONCE, AT LOAD**, when `cap − unreclaimable` was
  looser than host-free, so it returned the host value; nothing re-checks the cap as the pinned arena and the
  prefix pool grow into it later. That is exactly the "make it dynamic/elastic" generalisation the user asked
  for 2026-11-22, and it is now a measured requirement rather than a design preference.
  Evidence: `docs/2026-12-04-sustained-run-RESULTS.md`, `logs/run-2026-12-04T08-38-15Z`.
  **TWO of the four closed off-device 2026-12-04 by Claude** (command sheet: `docs/2026-12-04-ONE-RUN-RUNBOOK.md`):
  dense gate `tests/test_dense_gate.py` FOREGROUND **both** Llama ckpts — 1B `8 passed in 6.65s` **ppl 11.90**
  `pinned=16/16 streamed=0`, 70B-exl3 `8 passed in 172.02s` **ppl 8.87** `attn=flash_attention_2`
  `pinned=20/80 streamed=60` (streamed-dense really ran; guards the O_DIRECT flip) · full suite floor
  `4617 passed, 94 skipped, 0 failed` at `6e8b798` = `main`.
  **TWO DEFECTS IN THIS ACCEPTANCE LIST, found 2026-12-04 — do not score the run against it as written.**
  (a) *"no token above ~2 s" CANNOT be met on MiniMax and never could*: it was written 2026-11-02 against a
  `MemoryHigh` reclaim throttle, `MemoryHigh` was removed from the unit 2026-11-19, and MiniMax decodes at
  **130-200 s/token at rss ~10.78 GB, far UNDER the cap** (`logs/run-2026-11-21T10-26-17Z`) — the model's
  streaming floor, not a stall. Restated: `memory.events` `oom_kill` delta **0** and `memory.current` clear of
  `MemoryMax=28G`. A 130 s token is a PASS. (b) *"generated ids identical to a pre-fix run" is NOT checkable from
  any run folder*: by the support-artifact rule a folder carries no completion text, and `requests.jsonl` has no
  token-id or hash field (`reqlog.write_row` — checked). It needs a fixed-prompt greedy A/B against a
  pre-`801dcd0` checkout, a second MiniMax boot of hours. **Recommend deciding it separately, not bundling it.** This removes the OOM + over-commit; it does NOT change MiniMax's 130 s/token (model floor —
  separate, see `docs/handoff/2026-11-22-vaayu-rudra-slow-decode-handoff.md`).
  **[x] RESIDUAL — FIXED 2026-12-08** (`00b03e2`, host-RAM elastic prefix pool Task 6): the pinned expert buffer pool
  (`vaayu/persist/safetensor_model_persister.py:510`) now sizes from `effective_available_bytes()`, not HOST
  `available − 27GB`, and the log says `effective avail`. The 27 GB reserve literal is unchanged (hardware constant).
  **This paragraph's old "collapses it to ~1 buffer" claim was FALSE and is corrected here rather than left to be
  re-inherited:** `_EXPERT_POOL_N = 8` (`:194`), and `max(0.5, 26.7 − 27.0) = 0.5` GB →
  `int(0.5 × 1024 / 8.5) = 60` → `min(8, 60) = **8**` buffers — the kill run's own line reads
  `n=8 … total=67.8MB (avail=26.7GB)`, and the effective basis gives 8 too. So the behaviour on this box does not
  change, but because the 0.5 GB floor dominates, NOT because the pool was ever one buffer. It matters on a capped
  box with more RAM than its cap. Guarded by `tests/test_expert_pool_cgroup_aware.py` (a flip test at host 60 GiB vs
  effective 28 GiB, where the two bases give 8 against 1) plus a scoped AST check on `init_model_io`. Original (now partly stale) TASK:
  `docs/2026-11-02-SVC-REGRESSION-bug2-cgroup-aware-budgets-TASK.md`. Budgets derive from HOST free RAM with **zero
  cgroup awareness**, so they sum to ~26 GB against the unit's `MemoryHigh=26G` → RSS walks into the cap → kernel
  throttles into direct reclaim with no swap. Stalled tokens: `total=170.8s compute=170.3s io_wait=0.0s
  expert_disk=0.2s rss=25.24GB` (and 179.5 s / 28.7 s @ `rss=25.84GB`) vs healthy `total=0.5s rss=15.26GB`. **NOT
  disk** — kills the report's hypothesis. Explains Surface A: first ~10 chunks land, then RSS hits the cap and token
  time blows past the client's 300 s timer; tokens >300 s are **cancelled before logging**, so 179.5 s is a CENSORED
  max. `SSE_KEEPALIVE_S` worked fine (client ignores SSE comments) — not implicated.
  - **STOP RULE: do not build until `/sys/fs/cgroup/system.slice/vaayu.service/memory.events`' `high` is shown
    climbing during a live >10 s token.** Flat ⇒ TASK is void, re-probe prefix-cache compress-on-evict / a CPU-side
    cache op inside `compute`. **Verified 2026-11-02: that cgroup directory does not exist while the unit is
    stopped** (counters are per-cgroup and die with it) ⇒ the probe needs a live sustained run and the Bug 1 → Bug 2
    order is FORCED, not a preference. `compute` is where BOTH a reclaim stall and a slow Python cache op land, so
    the counter is what discriminates; `rss`-at-cap only correlates.
  - **Fix (ONE scalar, 4+1 sites — not 4 fixes).** All budgets funnel one "available bytes" into pure helpers:
    `derive_expert_ceiling` (`vaayu_base.py:3221`→`:377`), `compute_expert_budget` (`:3231`→`:402`),
    `compute_prefix_cache_budget` (`:3662`→`:812`), `spec_preload_refusal` (`:3061`→`:313`). **Do not touch the
    helpers** — they are correct given their input; the input is the bug. New reader `effective_available_bytes()`:
    cgroup v2 only (`/proc/self/cgroup` = `0::/path`; box is `cgroup2fs`), `cap = min(memory.high, memory.max)`
    skipping `max`, basis = `min(host avail, cap − unreclaimable − headroom)`, **no-op (host value) when uncapped,
    v1, `cap >= MemTotal`, or unreadable**. 5th site: the buffered-vs-O_DIRECT "can page cache hold 40 % of the
    checkpoint" decision (`config.py:258-266`) takes the same basis — page cache is charged to OUR cgroup, and S29
    measured 21 % on dense for getting that wrong.
  - **TRAP (worth ~9 GB).** `unreclaimable = current − file` is WRONG: **pinned memory shows as RssShmem**, cgroup
    v2 counts `shmem` INSIDE `file`, and the pinned expert arena is 9.12 GB — counting it reclaimable shrinks the
    basis to near nothing. With no swap, shmem is unreclaimable. Use `reclaimable = file − shmem`,
    `unreclaimable = current − reclaimable`. Inverse trap: do NOT deduct raw `current` either (a 144 GB stream keeps
    page cache at the cap forever). Headroom DERIVED from the measured 0.3–1.8 GB first-request native-malloc growth.
  - **Arithmetic checks out:** today basis 26.76 GB (host) → caches 11.27 + 12.35 = 23.6 + ~4 footprint = 27.6 > 26
    cap ⇒ throttle. Fixed: 26 − 4 − ~2 = ~20 GB → ~24 GB total < 26 cap, still ~92 % of the cgroup = **max resources
    WITHOUT the cliff**.
  - **NOT the fix:** raising/removing `MemoryHigh` (High throttles, Max KILLS — and High is what keeps oomd off the
    desktop); a smaller model (**REJECTED by user 2026-11-02**); a `--headless` reinstall (real but SEPARATE policy,
    do not bundle); touching the four sizing helpers.
  - **§8: no knob** — respecting one's own cap is correctness, not policy; reaches the server every load at N=1.
    `envinfo` should record cap + effective basis in `env.json`. **§9: no Rust, no PyPI.**
  - **Acceptance (all four):** `high` delta **0** over a run that previously climbed · no token above ~2 s ·
    **generated ids identical** to a pre-fix run (caches are exact; sizing must not move output) · dense decode not
    regressed (guards the O_DIRECT flip). Gates: `test_dense_gate.py` on BOTH Llama checkpoints, FOREGROUND; suite
    floor `1 failed, 4131 passed, 92 skipped`.
  - **UPDATE 2026-11-21/22 — the failure mode FLIPPED from throttle to KILL; `high`-climb STOP RULE is now MOOT, and
    the budgeter root is RE-CONFIRMED + GENERALISED to "make it dynamic/elastic" (user, 2026-11-22).** `MemoryHigh`
    was REMOVED from the unit 2026-11-19 (its throttle hung `/health`); only `MemoryMax=28G` remains, a HARD ceiling.
    So the original stop rule (build only once `memory.events` `high` climbs during a live >10 s token) can NEVER be
    met — there is no `MemoryHigh` to climb. The over-commit it was guarding is REAL and now KILLS instead of
    throttling: box journal shows the service **cgroup-OOM-KILLED twice on 2026-11-21** (14:39 + 15:55 IST,
    `oom_memcg=/system.slice/vaayu.service`, `total-vm:145GB`, `status=9/KILL`), `Restart=always` relaunched each.
    That is exactly the cgroup-unaware over-commit this Bug 2 describes (budgeter sums host-free, ignores the 28 G
    cap). **Separately** — and NOT this bug — when the restarted process survived, the 2026-11-21 Rudra "clarify"
    stress run (`logs/run-2026-11-21T10-26-17Z/`) decoded at **130–200 s/token at `rss≈10.78 GB`, well UNDER the
    cap**, so that stall is the model's streaming/arena-size floor (≈11 GB arena, expert hit-rate 9–56 %), NOT a
    reclaim throttle. Rudra read the resulting >300 s wire silence as "Vaayu crashing" (it was `200 OK`,
    `finish=cancelled`, client closed the stream). Self-contained cross-team writeup (safe to share with Rudra):
    `docs/handoff/2026-11-22-vaayu-rudra-slow-decode-handoff.md`.
    **User decision 2026-11-22:** proceed with THIS Bug 2 fix (`effective_available_bytes()` cgroup-aware basis),
    but GENERALISE it — the budgeter must be **dynamic/elastic**: size the expert arena (and VRAM tier) to
    `min(host-free, cgroup cap) − unreclaimable − headroom`, using the MAX available on a bigger end-user box
    (automatically grows the arena → higher hit-rate → faster) and never exceeding the real hard limit. Smaller model
    still REJECTED for now (MiniMax is the deliberate stress target); user's belief "large-runs-crash-free ⟹
    small-runs-easily" CONFIRMED (a 39/52 G model fits with headroom → crash-free AND fast). The fix removes the OOM
    kills and the over-commit; it does NOT by itself drop MiniMax's 130 s/token on this 28 G box — only a model that
    fits does. Rudra-side item (its own timeout + data-chunk heartbeat handling) is spelled out in the handoff doc.
    **STOP RULE for the elastic-prefix-pool shrink (2026-12-08, UNRESOLVED — only an on-device run can settle it):** the shrink
    lever is `PrefixCacheStore.resident_bytes() − one full-length entry`, and `decode.prefix_pool_bytes` in `requests.jsonl` now
    reports it per request. The derived estimate is ~6.2 GB, never measured. **If the handed-back sustained run measures the
    lever under ~2 GB, the pool is not a sufficient consumer and this row re-decides the shape** (spec §7.6) rather than
    building the shrink anyway.
    **SHIPPED 2026-12-08 (`24fef79`; branch `feat/host-ram-elastic-prefix-pool`, `0944d89..00b03e2`) — host-RAM elastic prefix pool;
    OFF-DEVICE HALF CLOSED, ON-DEVICE ACCEPTANCE PENDING (user), same status as `SSE-PREFILL-HEARTBEAT`.** Four parts:
    `PrefixCacheStore.set_budget(new, *, evict_to, protect)` (own `cap_evictions` counter + latch); `store()` now predicts ->
    makes room -> copies -> inserts; `_rebudget_prefix_pool()` re-reads a live basis, adds the pool's own resident bytes
    back, and cuts for the incoming request only when a cgroup cap binds; hook at `BatchScheduler._run` (the live
    one-at-a-time gate; `EngineHandle.slot()` has no production caller). `00b03e2` also sizes the pinned expert buffer pool
    from the cgroup basis (inert here: `_EXPERT_POOL_N=8`, 0.5 GB floor dominates; the RESIDUAL bug above said "~1 buffer",
    wrong, it is 8). §8: no knob x3 (cadence once per request; floor structural >=1 entry; cut derived from the incoming prompt
    and the pool's own rate). §9: no Rust. Verified 2026-12-08: suite `4814 passed, 94 skipped` (391.74s), collect-only 4908,
    `config_local.py` md5 `caae6ccf...` unchanged, six cgroup files `49 passed`, dense gates 1B ppl 11.90 (6.45s) and
    70B-exl3 ppl 8.87 (176.55s), 8 passed each. Basis call 61 us median capped, 101 us live. Detail:
    `docs/2026-12-08-SVC-REGRESSION-BUG2-RESULTS.md`.
    **FIX WAVE 2026-12-08 after the final whole-branch review (APPROVE WITH FIXES), 8 items, all off-device.** The one that
    mattered: **the per-request cut asked for a FULL WINDOW whenever the client omitted `max_tokens`.** The gate summed
    `len(j.prompt_ids) + (j.cap or 0)`, and `stopping.resolve_max_tokens` returns `max_seq_len - prompt_len` on an omitted
    `max_tokens` — "the NORMAL case for a coding agent" by its own docstring — so the sum was exactly `max_seq_len` for ANY
    prompt length: on this box (`MAX_SEQ_LEN=32768`, `PREFIX_COMPRESS=9`, ~144 kB/token pooled) a **~4.7 GB cut, one whole
    full-length entry, on a 500-token request.** That inverts spec Goal 3 / §6 (a short request must not pay for a long one)
    and disabled the first of §9 risk 1's three mitigations — the one load-bearing against anti-goal 1, reuse collapse, which
    Plan I / row 31 price at 25.0 → 51.3 s TTFT, not a proportional cost. **FIX: price the PROMPT only**
    (`incoming_tokens = sum(len(j.prompt_ids) for j in members)`); the generated tail is backstopped where its size is
    actually known, in `store()`'s phase 2 at the real measured entry size right before the host copy, and the headroom the
    gate buys is for the PREFILL, which is prompt-sized. **The acceptance driver could never have exposed it:**
    `docs/2026-12-04-sustained-load-driver.py` sends `max_tokens: 8`, so every request it makes takes the small-cut regime
    and the full-window path is unreached. Pinned by
    `tests/test_scheduler_prefix_rebudget_hook.py::test_the_cut_prices_the_prompt_only_not_the_permitted_window`, which takes
    its premise from the real resolver and FAILS (verified) with the `cap` term restored. Also in the wave: `protect` now
    protects the key the pool would actually SERVE via a new `PrefixCacheStore.peek_key` over `_select_locked` (it was the raw
    `session_key`, which is `None` for an unnamed turn while the pool keys it under `_auto_session_id(ids)`, so `protect` was
    `{None}` and the cut evicted by pure LRU — spec §4 anti-goal 2; reachable only with `REQUIRE_SESSION_ID=False`, the
    default server refuses unnamed requests with 400, cost is TTFT not correctness); `_rebudget_prefix_pool` returns `None`
    when the budget did not move and nothing was evicted (spec §7.2's shape, was `steady` unconditionally); the
    uncapped-basis-below-resident eviction path now HAS a test (`cap_evictions > 0`, deliberate — a falling `psutil`
    `available` is real foreign demand, since that figure already counts reclaimable page cache as available) and the two
    tests that asserted "evicts nothing" were renamed `…evicts_nothing_for_the_cut`, because that claim is false in general;
    `documentation/server.md` corrected (the `safe_prefix_chain` budget is re-sized on EVERY served request, so the advertised
    chain now moves WITHIN a boot, not only boot to boot) plus `cap_evict=N` added to its only-when-non-zero counter table,
    and `documentation/TUNING.md`'s `POOL_BUDGET_GB` pointer demoted to a starting point; `store()`'s docstring now says a
    failing copy after phase 2 can leave the pool with ZERO entries (the ≥1 rule is transiently breakable on that one path);
    two test hardenings (the persister-pool negative test now runs the REAL check body, and the expert-pool flip test pins
    `_EXPERT_POOL_N = 8` so its "host would give 8" premise cannot go vacuous, with that premise now asserted rather than
    commented). **`ENABLE_PREFIX_CACHE = True` is the SERVER default** (`vaayu/server/config.py:300`): every server user is on
    this path, and the "off by default" framing is true only of the engine/library default (`vaayu_base.py:2597`).
    **Minor 7 DEFERRED, not fixed:** two tests patch module-global `torch.empty` / `psutil.virtual_memory`
    (`tests/test_expert_pool_cgroup_aware.py`, `tests/test_direct_io_cgroup_aware.py`); correctly undone by `monkeypatch` and
    harmless under single-threaded pytest, a hazard only if a parallel runner (`pytest-xdist`) is ever adopted. Re-open then.
    **CORRECTIONS to this row's own text above (verified against `logs/run-2026-12-04T08-38-15Z`):** the basis was NOT
    "consulted once at load and returned host"; it never memoizes and equalled host-free (16.58 GB) because the cgroup held
    nearly everything, and the arena was resident BEFORE the pool sized, so no double-spend. Real cause: standing pool
    authorisation + each request's own transient vs a cap that binds later. Pool held ~9.3 GB (not 12.82) at the kill, THREE
    entries (so Task 3's floor did not bind); pinned load-time = arena 9.34 + staging 2048+32 MB + buffer pool 68 MB = 11.49 GB
    vs shmem 10.87 at the kill, the arena did NOT grow ("~1.75 GB above budget" is wrong); cgroup test files are 21, not 20.
    **LIMITS:** N>1 could peak at `budget + 2 x incoming` (unreachable, `batched_generate` not wired); the cut prices the
    request's own entry, not the ~3.4 GB transient (27.85 GB peak vs ~24.4 GB standing), so if the run still nears the cap the
    reserve is the next lever; prediction error is `F*(len/mean_len - 1)` with F=33,423,360 B (1,632 tokens KV,
    Qwen3.6-35B) — bounded by ONE F only when UNDER-predicting, while OVER-prediction grows linearly in `len/mean_len`
    (~0.5 GB for a 32k store against a 2k-mean pool) and over-prediction is the direction that evicts needlessly; the
    old "bounded by one term, does not scale with context" gloss was wrong that way (corrected 2026-12-08; the same
    wrong gloss is still in `vaayu_base.py`'s `_pool_bytes_per_token` docstring, outside the fix wave's allowed scope);
    uncapped box: a falling basis still lowers the standing budget (deliberate); empty pool + recurrent: first cut
    under-prices ~33 MB once. `tests/test_multiturn.py` does NOT exist (deleted `5affe1b`); pool gates are
    `test_prefix_cache.py`, `test_prefix_cache_capacity_warning.py`, `test_prefix_cache_budget.py`,
    `test_prefix_floor_warning.py`, `test_prefix_restore_on_abort.py`.
    **WHAT UNBLOCKS THE ROW (user-driven):** ONE sustained three-session MiniMax run under `vaayu.service` with
    `docs/2026-12-04-sustained-load-driver.py` UNCHANGED (divergent heads, no growth cap `120+40*len(convo[s])`: reached 27,725
    tokens, killed at turn 23 in ~16 min, so the 2026-12-04 run IS the pre-fix control, no extra boot; capping the chain would
    weaken the pressure under test). PASS = `memory.events` `oom_kill` delta 0 and `memory.current` clear of `MemoryMax`;
    a 130 s token is a PASS. The run must ALSO settle (a) the lever stop rule above (`resident_bytes()` minus one full-length
    entry; est ~6.2 GB; under ~2 GB => pool not a sufficient consumer, row re-decides) and (b) the frozen-`gc` check: `gc`
    is frozen after load, so an evicted entry still reachable from an exception traceback is cyclic garbage whose bytes do
    not return; a shrink must lower RSS by roughly what `cap_evict` reports; if not, FILE A FINDING, not a silent pass.
    **SECOND ARM REQUIRED (added 2026-12-08 by the fix wave): one arm with `max_tokens` OMITTED.** The driver sends
    `max_tokens: 8`, so it exercises only the small-cut regime and could not have exposed the full-window cut above; an
    omitted `max_tokens` is also the normal Rudra/coding-agent shape. Method is the repo's own
    `uncapped-admission-probe-method` note: omitting `max_tokens` makes the resolved cap `max_seq_len - prompt_len`, so
    admission asks the FULL window at any prompt length — a cheap probe, and count CONTENT chunks because heartbeats are
    chunks too. Read `cap_evict` in `/health`'s `prefix_cache` string TOGETHER WITH `requests.jsonl`'s `prefix_hit` and
    `decode.prefix_pool_bytes`, so the cut's REUSE cost is observable and not just its safety: `cap_evict` rising while
    `prefix_hit` falls is the cut paying for safety in reuse, which is exactly anti-goal 1. `cap_evict == 0` is a refutation
    of pressure ONLY if `decode.prefix_pool_bytes` shows the pool was non-empty at the time.
  - [ ] **SVC-REGRESSION-IDS-IDENTICAL, deferred acceptance criterion: generated ids identical to a pre-`801dcd0` run.** Needs a
    fixed-prompt greedy A/B against a pre-`801dcd0` checkout, i.e. a second MiniMax boot of hours; not checkable from any run
    folder (no ids/completion text by the support-artifact rule). Deferred by the user 2026-12-08. WEAK bar: eviction policy
    changes WHICH prefix is reused, not the arithmetic. Re-open only if the on-device run shows a quality doubt.
**Live note, not a task — no longer blocks `OOMD-KILL` item 3** — that block was "a server in a boot loop cannot be profiled", and
  Bug 1 is fixed + verified on-device (2026-11-02), so the sustained repro carrying Bug 2's probe is now RUNNABLE.
  It is the next action and belongs to the user (Rudra drives the load). **REJECTED as the fix** (user, 2026-11-02):
  "serve a smaller model" — 16 GB VRAM + 32 GB RAM must be used to the max and MiniMax-M2.7 is a deliberate stress
  target.

---

### `[bug]` PREFIX-RESTORE-UNGATED-ON-DENSE — full pre-close text, moved from `todo.md` 2026-12-09 when half (1) shipped. Its parked minors (c)(d)(e)(f)(j) and the counter-ordering minor live HERE now; each keeps its full text below, and the re-open condition is in the closed row's last paragraph in `todo.md`.

## [bug] PREFIX-RESTORE-UNGATED-ON-DENSE — the prefix-restore guard no-ops when there is no expert tier, and `pc.lookup` has no fallback, so a compressed entry's VRAM rebuild is priced NOWHERE on a dense model and a raise inside the rebuild is an HTTP 500 with the hit already counted. **Found 2026-12-08 by an opus whole-branch RE-REVIEW of `prefix-hit-decompress-before-guard` (run after that branch merged as `23fb158`); filed, not fixed. PRE-EXISTING — verified against `git show 0168858`: both halves behaved identically before that branch, which neither introduced nor closed them.**

**THE TWO HALVES, both verified in source.** (1) `_admit_prefix_restore` returns `True` before pricing anything when `tier is None or shape is None or not torch.cuda.is_available() or _elastic_tier is not None` (`vaayu/vaayu_base.py:6324-6327`; byte-identical at `0168858:6297-6299`). A dense model has NO expert tier (that is why dense is exempt from the tier work at all), so on dense the guard is a total no-op — and dense DOES pool compressed entries, because compression is refused only for a recurrent or one-length cache (`vaayu_base.py:7424-7432`) and Llama is neither. With `PREFIX_COMPRESS=9` a dense prefix HIT therefore rebuilds the entry's bf16 KV in VRAM with its `entry + ceil(6*entry/n_kv_layers)` transient charged to nothing. (2) `pc.lookup(...)` sits OUTSIDE the peek's `try` at both call sites (`vaayu_base.py:7485` in `generate`, `:7844` in `speculative_generate`), so a raise there — which is where the rebuild happens — propagates out of the prefix optimisation and fails the request, after `lookup` already counted the hit.

**WHY IT IS NOT URGENT (scoped honestly, not dismissed).** Dense is still bounded IN ARITHMETIC by `_assert_context_fits`, which prices the planned window, so the live trigger is fragmentation rather than a straightforward over-commit; and the shipped `PREFIX_COMPRESS` default is `None` (`vaayu/server/config.py`), under which `store()` leaves the entry host-resident and no rebuild happens at all. So this bites a box that has turned compression on — which is exactly this box (`config_local.py:98`).

**THE FIX THE RE-REVIEW PROPOSES (small, and it makes an API the branch already kept live).** Wrap `lookup` + `_adopt_prefix_hit` in the peek's own `try/except` at both call sites and, on a raise, call `pc.record_declined_restore(m, counted_hit=True, prompt_len=prompt_len)` — that `counted_hit=True` branch is the one `lookup` already counted the hit for, and it has NO production caller today (verified: all four production calls pass `counted_hit=False`, `vaayu_base.py:7469/7476/7828/7836`). Pricing the dense rebuild is the larger half and needs its own decision: either give the guard a no-tier pricing path (it has `shape` but no tier budget to cut) or decide that `_assert_context_fits` plus the `None` default is enough and say so in the row.

**LIVE MINORS FROM THE SAME RE-REVIEW, carried here so none is dropped (full report was `/tmp/.../prefix-hit-rereview-report.md`, gone with the scratchpad; 0 Critical, 2 Important, 12 Minor, verdict "with fixes").** (a) **`tests/test_admission_tier_eviction.py:778-792` does not pin the clamp** — `test_a_full_prefix_match_is_priced_as_a_one_token_tail` asserts only `needs[0] > 0` and `needs[0] == needs[1]`, and a WRONG clamp of `prompt_len - 2` clamps both arms to `P-2` and passes; the clamp is the fix for the `need == 0` regression and deserves a test naming the value, e.g. `assert needs[0] == _tail_need(shape, m, HIT_PROMPT_LEN, HIT_PROMPT_LEN - 1, HIT_PROMPT_LEN - 1)` (this is the Minor the branch parked at its ledger line 506; the re-review reproduced it by reading and says FIX IT). (b) **`vaayu_base.py:6321` `start_done` should be `min(match_len, cap_start)`** — `entry.token_ids` is one longer than the cache's used length, so on a normal continuation `match_len == cap_start + 1` while the real loop resumes at `cap_start` (`crop` is length-only and takes a `min`, `:2057-2058`; the tail fed is `input_ids[:, kv.get_seq_length():]`, `:7880`). **The re-review's stated DIRECTION for this one was WRONG and did not reproduce** — it claimed an UNDER-charge of the logits term by ~`vocab * 4`. Measured on all three guard-test geometries with `predict_peak_vram` (2026-12-08, controller's own run): the unclamped figure is HIGHER, by 89,292 / 267,878 / 357,172 B on the qwen3next-like / minimax-like / gptoss-like shapes. Mechanism: `start_done = cap_start + 1` makes EVERY chunk's modelled `needed` one token larger, so it over-prices by about one token's KV (`kv_per_token` 253,952 on the minimax-like shape). So the `min` REMOVES a small over-price rather than fixing an under-charge: a fidelity fix in a function whose docstring promises to replay the loop, and it slightly LOWERS the priced need. (c) **a raising peek is counted as a `decline`** (`:7469`, `:7828` pass `record_declined_restore(0, counted_hit=False)`), so `stats()`'s `declined=N` conflates "VRAM said no" with "the peek blew up"; misses and `lookup_tokens` are right, only the signal is muddied. (d) **NEW peek->lookup TOCTOU** — the lock is released between them, which is a non-issue in the server's one-at-a-time mode (`BatchScheduler._run`) and is commented as such, but on `main` the guard held the rebuilt cache and COULD not price the wrong entry; a library caller with two threads in `generate` now can. Cheap close: after `lookup`, treat `match_len != m` as a MISS. (e) **`n_kv_layers <= 0` drops the rebuild transient**, which is the unsafe direction — UNREACHABLE today (`peek_restore` returns `compressed=True` only inside the `isinstance(cache, CompressedKV)` branch, where `n_kv_layers` and `cap_start` are 0 only together and `cap_start == 0` makes `entry_bytes == 0`), so `test_an_unreported_kv_layer_count_skips_the_rebuild_refinement` pins a combination production cannot produce; either put the reachability argument in the comment or use `CompressedKV.num_layers` as the fallback so the branch is unreachable by construction. (f) `_bf16_bytes_per_elem = 2` at `:6371` is a literal — correct (`compress_cache` refuses a quantized cache, `kv_compress.py:229-233`) but `shape.elem_bytes` is one attribute away. (g) `vaayu_base.py:8273`'s comment still says `_adopt_prefix_hit` "handles decline/crop/truncate its own way" — it no longer handles a decline. (h) `tests/test_kv_capacity_ceiling_reach.py:569`'s `_admit_prefix_restore=lambda *a, **k: True` stub is now unreachable and reads as coverage that no longer exists. (i) **`documentation/TUNING.md:53-54` documents only the INERT half** — the hoist, which does nothing at the shipped `PREFIX_COMPRESS=None`; the RE-PRICING, the half a fresh clone actually gets and the end of `evicted 4502 MiB to admit a 9 MiB entry`, is nowhere user-facing. (j) the guard tests run at `kv_layers` 12 / 62 / 24 and omit the **n=10 fused-EXL3 shape** (Qwen3.6-35B, on disk) that the old factor under-priced ~40 % — `test_vram_plan.py` has `_qwen36_like()`, the guard tests do not; CLAUDE.md §5's two-geometry rule is met either way, so this is tidiness.

**UPHELD BY THE RE-REVIEW, do not re-open.** The rebuild factor `6` derived from `turboquant.reconstruct`'s dtype widths rather than measured on a GPU: the re-reviewer re-derived 24 B/element independently, found the two candidate larger moments (16 and ~21 B/elem) both below it, confirmed the intermediates are simultaneously live and the per-layer unit right, matched it to the arm's own log (`entry 4857 MiB`, n=62 -> `rebuild 5327 MiB`), and checked the ceil identity `-(-e*24//(4n)) == -(-6e//n)` over 20k cases. It over-charges ~7 % because the intermediates span `dim - m`, not `dim`. Keep the "derived, not measured" caveat; a GPU measurement would add little. Also upheld: retention-as-`max` composes correctly with its `moe_patch.py` premise; the resumed clamp matches `_ensure_capacity:1946-1949`; `_prefill_chunks` is byte-identical at its defaults; telemetry at `engine.py:602/636` is preserved byte-for-byte.

**PARTLY FIXED 2026-12-08 on branch `prefix-restore-rereview-fixes` (`27c0c63`, `38dd450`, `7d58517`, `8e53460`), scoped re-review APPROVED (0 Critical, 0 Important, 2 Minor).** Fixed: **half (2)** — `lookup` + `_adopt_prefix_hit` now sit in their own `try/except` at BOTH call sites, with `record_declined_restore(m, counted_hit=True, prompt_len=...)` taking the counted hit back and `declined = True` sending the request down the MISS branch from a fresh cache; one test per call site asserts `hits` and `matched_tokens` return to their start while `misses` and `declines` each rise by one (that `counted_hit=True` branch now HAS a production caller). Also fixed: **(a)** the full-prefix test now pins `_tail_need(..., P-1, P-1)` and fails under a `- 2` clamp (`1640163110 != 1625387923`); **(b)** `start_done=min(match_len, cap_start)` with a new `match_len == cap_start + 1` test, which the old cells could not reach (`HIT_MATCH_LEN == HIT_CAP_START == 13403`); **(g)** the stale `batched_generate` comment; **(h)** the dead `_admit_prefix_restore` stub (its line is **79**, not the re-review's 569 — the file is 161 lines) plus the `PrefixCacheStore` import it orphaned, `_adopt_prefix_hit` reading only `_vram_plan` / `running_device` / `_kv_writer`; **(i)** `documentation/TUNING.md` now says the hoist is inert without `PREFIX_COMPRESS` and names the pricing as the half every install gets. The first draft of that paragraph claimed a hit that fits is "no longer declined" and "no longer evicts more of the expert tier than the entry needs" — BOTH overclaims (the pricing deliberately rounds up, and the measured arm still took the tier `2387 -> 0 MiB`), tightened the same day to what the logs support.

**[x] MEASURED 2026-12-09 — half (1) is a REAL hole on ONE of this box's two dense geometries, and `_assert_context_fits` is NOT a bound. AWAITING THE USER DECISION (A) or (B); nothing built, nothing under `vaayu/` or `tests/` touched.** Evidence `docs/2026-12-09-dense-prefix-rebuild-pricing-RESULTS.md`, artifacts `docs/2026-12-09-dense-prefix-rebuild-artifacts/` (4 arms `t1`, `t1-cross`, `t2`, `t2-cross`, with both server run folders copied out because `logs/` is pruned). Every figure re-run by the controller against the repo's own `predict_peak_vram`, not taken on a subagent's word. **Llama-3.2-1B (16 layers, `kv_per_token` 32,768, `max_seq_len` 65,536, `head_bytes` 525,336,688): the extremal scan CROSSES at `cap_start` 59,338 (90.5 % of range, excess +2,960 B), reaching +279,214,992 B (266 MiB) at the top of range; a REAL served two-turn HIT at `cap_start` 63,951 measured an allocator delta of 2,985,746,944 B = 1.0362x `rebuild_need` and 302,982,544 B (289 MiB) ABOVE the `prefill_need` 2,682,764,400 that admission priced.** **Llama-3.3-70B-exl3 (80 layers, `kv_per_token` 327,680, `max_seq_len` 8,192, `head_bytes` 788,278,076): NO crossover in range — margin −589,782,844 B (−562.5 MiB) at the worst point, and the real HIT at `cap_start` 8,061 measured 2,881,584,640 B = 1.0148x `rebuild_need`, 602,761,532 B (575 MiB) UNDER what admission priced.** The discriminator is derivable at load time: in the extremal case `prefill_need` goes FLAT once a one-token tail drives capacity to `cap_ceiling` (1B from `cap_start` ~32,771, 70B from ~6,144) while `rebuild_need` keeps growing, so a crossing exists iff roughly `(6/n_kv_layers)*kv_per_token*max_seq_len` exceeds `head_bytes` + one token of logits — 805 MB vs 525 MB on the 1B (crosses), 201 MB vs 788 MB on the 70B (does not). **A long-context, few-layer dense load crosses; a short-context, many-layer one does not.** The row's FRAGMENTATION-not-over-commit claim SPLITS: the ordering half (admission bounds the rebuild) is measured FALSE, the consequence half stands — in all four arms `driver_free` was byte-identical before and after and `peak_reserved == reserved_before`, so PyTorch's already-reserved pool absorbed the whole rebuild and nothing OOMed, **conditionally on pool state**. **§8: reachable (all four arms ran through `server.app.create_app` over real HTTP; the dense HIT site is `speculative_generate`'s lookup at `7999`), and NO NEW KNOB either way** — `PREFIX_COMPRESS` already exists, is plumbed and is documented (`server/README.md:139`). Exposure: a fresh install ships `None` (no rebuild at all); THIS box sets 9 but with a MoE `MODEL_PATH`, which has a tier and is already guarded — the exposed configuration is dense `MODEL_PATH` + `PREFIX_COMPRESS` set + a geometry past the flattening point. Measured cost of a wrong decline: TTFT 0.533 -> 10.875 s on the 1B (20.4x) and 3.685 -> 80.171 s on the 70B (21.8x). **Option (A) would have ADMITTED the 1B's crossing request anyway** (`rebuild_need` 2.881 GB vs `driver_free_at_admit` 8.819 GB), so a pricing path fires only when free VRAM is genuinely short. Anchors RE-VERIFIED at `f0807fc`, and several in the paragraphs below have DRIFTED: the tier-less early return is **`vaayu_base.py:6326-6328`** (not 6324-6327), the rebuild arithmetic **`6368-6378`** with `need = max(...)` at **6378**, `pc.lookup(` at **7606** (`generate`) / **7999** (`speculative_generate`) / **8427** (`batched_generate`, N>1, unwired per §8), and the compression refusal is **`_build_prefix_store`, `7652-7667`, with THREE refusals (recurrent / one-length / windowed), not the two at `7424-7432` this row claimed** — that line number is `_crop_cache`'s recurrent refusal, a different function. Reach facts re-established in source AND measured: dense resolves `use_prompt_lookup="auto"` -> True (`resolve_use_prompt_lookup`, `1702-1727`); the guard's no-op fires on `tier is None` ALONE, with `_vram_shape` PRESENT on dense (that block is gated on CUDA at `2942`, not on `is_moe`) — the oracle wrapper recorded `tier_present=false, shape_present=true, cuda=true` in all four arms; and `tests/test_dense_gate.py` cannot exercise this at all, because its fixture never passes `prefix_compress` and the `ServerConfig` default is None (`app.py:63`).

- [ ] [bug] **NEW, from the same measurement, and OPEN WHATEVER IS DECIDED ABOUT HALF (1): the guard's rebuild TRANSIENT term under-prices the real peak, and the shortfall is GEOMETRY-DEPENDENT.** `vaayu_base.py:6375` models 24 B per bf16 element (derived from `turboquant.reconstruct`'s dtype widths). Measured: **27.1876 B/elem at `n_kv_layers`=16** (ratio 1.132818 / 1.132816 at `cap_start` 32,766 / 63,951) and **29.0949 / 29.0941 B/elem at `n_kv_layers`=80** (ratio 1.212288 / 1.212254 at `cap_start` 1,986 / 8,061). At fixed `n_kv_layers` the measured transient is EXACTLY proportional to `entry_bytes` (six significant figures across a 2-32x size range); the constant moves with layer count. This REFINES the earlier re-review's upheld derived-not-measured caveat **in the UNSAFE direction** — the model is optimistic, not the ~7 % pessimistic that argument suggested. The retained part is exact by contrast: `allocated_after − allocated_before == kv_per_token * cap_start` with **diff 0** in all four arms. **Stop rule: a two-point fit over `n` is NOT a law** (`measured ~= entry*(6.678/n + 0.007447)` fits both points and is unfalsifiable on two); settling the form needs a THIRD `n_kv_layers`, and there is no third DENSE checkpoint on this box (§5: the dense targets are the 70B and Llama-3.2-1B). Cheapest honest route to a third point: run the same probe on MiniMax-M2.7 (62 KV layers) or Qwen3.6-35B (40) purely to read the ratio — a different forward, so it prices nothing on its own. Matters only where the rebuild is priced at all: on a load WITH a tier today, or on every dense load if (A) is chosen.
- [ ] **USER DECISION 2026-12-09: option (A) — give the tier-less guard a pricing path, DECLINE-only (no tier means nothing to evict).** Build this in a FRESH session (standing rule: one row per session). **THE OBVIOUS FORM IS WRONG AND WOULD REGRESS THE 70B — this was caught against the four measured arms before any code was written, and the corrected form is the one to build.**
  - **WRONG:** drop `tier is None` from `vaayu_base.py:6326-6328` and let the body run as-is, i.e. compare `need = max(prefill_need, rebuild_need)` + `margin` against `torch.cuda.mem_get_info()[0]`. Replayed against the arms' own recorded `driver_free_at_admit`: `t1` ADMIT, `t1-cross` ADMIT, `t2` ADMIT, **`t2-cross` DECLINE** — `need` 3,484,346,172 + margin 214,748,364 = 3,699,094,536 against driver-free of only **904,724,480**, because PyTorch held **15,015,608,320** reserved-but-unallocated and `mem_get_info` is a DRIVER call that cannot see it. That is bug 11a's trap one level down (`_assert_context_fits`' own comment names it and routes around it via `admission_headroom`). It would turn a working 70B prefix HIT into a full prefill: **TTFT 3.685 -> 80.171 s, 21.8x**, for nothing.
  - **CORRECT:** on a tier-less load price only the part `_assert_context_fits` did NOT already price — the **delta**, `max(0, rebuild_need - prefill_need)`. `prefill_need` was already admitted upstream through `admission_headroom`, which does account for the reusable reserved pool; the only NEW exposure the rebuild adds is its excess over that. Replayed against the same four arms: `t1` delta 0 -> ADMIT, `t1-cross` delta **198,611,856** + margin = 413,360,220 vs 8,819,376,128 -> ADMIT, `t2` delta 0 -> ADMIT, `t2-cross` delta 0 -> ADMIT. **No regression on any measured arm, and it still fires when free VRAM is genuinely short — which is the whole point.**
  - Build inputs already gathered: guard is `_admit_prefix_restore`, def `vaayu_base.py:6279`, early return `6326-6328`; the three `tier.` uses the change must make conditional are `tier.evict_until_free(target)` **6384** and `before = tier.budget_bytes` / `after = min(before, tier.current_usage)` / `tier.set_budget(after)` **6412-6414** (note `before`/`after` are read again AFTER the `try` at **6418** and in the admitted print **6420-6424**, so a tier-less path must return before reaching them — structurally identical to the existing early `return True` at **6382-6383**). On a dense load `retention = _expert_tier_planned_budget = 0` (so `resident_expert_bytes` stays 0, matching the live shape) and `margin = _expert_tier_margin_bytes` = **214,748,364 B (204.8 MiB)** — NOT zero: it is `tier_margin_bytes(injection_bytes=0, ...)` falling back to the hardware floor `_RESIDENCY_FIRST_PIN_MARGIN_BYTES` (`vaayu_base.py:746`, `int(0.20 * 1024**3)`), because `largest_injection_group_bytes` returns 0 for a dense load's empty expert offset index. Decide explicitly whether the delta carries that full hardware margin or its own, and say which.
  - **Gate it where it can actually fail.** `tests/test_dense_gate.py` CANNOT cover this: its fixture never passes `prefix_compress` and the `ServerConfig` default is None (`app.py:63`), so no rebuild exists. A new gate needs `prefix_compress=9` on a dense load, and the crossing regime only exists on a long-context/few-layer geometry — Llama-3.2-1B at `cap_start` past **59,338** is the only on-device case (the 70B has NO crossover in range, margin −562.5 MiB at the worst point, so it can only prove the no-regression half). Reuse the validated probe at `docs/2026-12-09-dense-prefix-rebuild-artifacts/probe.py` (one `DPR_CKPT` env var) rather than writing a new rig. A unit test must ALSO pin the delta form against the `t2-cross` numbers, or the wrong form above passes.
  - **§8: no new knob** (stated, not assumed). `PREFIX_COMPRESS` already exists (`server/config.py:386`), is plumbed (`__main__.py:33` -> `app.py:63` -> `app.py:772`) and is documented (`server/README.md:139`). Reachable in the server's real one-at-a-time mode: the dense HIT site is `speculative_generate`'s lookup at **7999**. `documentation/TUNING.md` already names the MoE pricing; it should gain the dense sentence in the same commit.

**SUPERSEDED BY THE MEASUREMENT ABOVE — kept because it is the row's original framing.**

**STILL OPEN AFTER THAT WAVE.** **Half (1)** — the `tier is None` early return, i.e. dense's unpriced compressed rebuild — needs the USER decision and is the reason this row stays open. Minors **(c)**, **(d)**, **(e)**, **(f)** and **(j)** stay parked as filed. One NEW Minor from the scoped re-review, parked: on a raise the call sites subtract peek's `m` unconditionally, which is right only because `lookup` increments `hits` before any rebuild (`prefix_cache.py:177-178`) — a raise from `_select_locked` itself, before that increment, would drive `hits` and `matched_tokens` BELOW their true values. Peek ran the same `_select_locked` moments earlier without raising, so it is close to unreachable, and no test covers the ordering. **Ruling: park it** — a snapshot-and-compare would add a lock round trip and a branch to a path that cannot be reached today (CLAUDE.md §2). **Cost if wrong: two counters drift low on a path nothing has ever hit; serving is unaffected.** Also recorded, both UNVERIFIED by the reviewer and neither investigated here: the `except` blocks hold the exception's traceback frames (and so the failed rebuild's locals) until the block exits, which may matter because `gc` is frozen after load (`dead-request-kv-cyclic-garbage`); and if `_adopt_prefix_hit` raises before its `enqueue_truncate`, the on-disk KV record for that session is left untruncated and the following full prefill appends against a stale record.

**RE-OPEN / CLOSE CONDITION.** Close half (2) with the two `try/except` wraps plus a test per call site. Half (1) needs a USER decision on whether a tier-less guard should price at all; until then this row is the record that dense's compressed rebuild is unpriced. Nothing here is a regression, so nothing here gates a merge.

## ARCHIVE — rows closed 2026-12-08 (moved from `todo.md`)

## [bug] SAFE-PREFIX-CHAIN-UNCOMPRESSED-OPTIMISTIC — on a pool where `_build_prefix_store` drops compression (recurrent / one-length / windowed caches), the `safe_prefix_chain` advert may EXCEED what the pool can hold; UNMEASURED. **Found 2026-12-02 by the D5 final whole-branch review; filed, not fixed.**
`safe_prefix_chain_payload` (`vaayu/server/app.py`) trusts `measured_bytes_per_token()` only on a compressed pool, so on an uncompressed pool it uses `pooled_kv_bytes_per_token()` alone. But a pooled entry's `resident_bytes()` ALSO charges the recurrent/conv state (`vaayu/vaayu_base.py:2240-2241`), which `pooled_kv_bytes_per_token()` does NOT, and compression is dropped exactly on the recurrent models, so the analytic path omits a real fixed per-entry cost (three entries' worth at `PREFIX_SESSIONS=3`). Direction: OPTIMISTIC (advert above true capacity). Size: unknown, there is no on-device coverage of the uncompressed advert path. The guard's old rationale (ring-buffer capacity inflating `nbytes`) was FALSE and is replaced; this gap is the real one it uncovered. Would settle it: an on-device run on a model where compression is dropped (e.g. Qwen3.6-35B via `FUSED_EXL3_CKPT`), comparing the advertised `tokens` to the pool's actual capacity (`PrefixCacheStore` stats after filling `PREFIX_SESSIONS` entries).

**PRE-GATHERED INPUTS, 2026-12-08 at `ee73f11` — `docs/2026-12-08-SAFE-PREFIX-CHAIN-INPUTS.md`. RE-VERIFY EVERY ANCHOR AT HEAD.** Anchors: the advert is `vaayu/server/app.py:615-701` (`pool_tokens` at `:694`); `pooled_kv_bytes_per_token` is `vaayu/vaayu_base.py:4849-4856` and was READ — it is **KV only**, so the row's mechanism holds; `resident_bytes` has **DRIFTED to `vaayu_base.py:2262-2268`** (this row says `:2240-2241`); the compression drop is `vaayu_base.py:7532-7551` (three branches: recurrent, one-length, windowed); offline coverage is `tests/test_safe_prefix_chain_advert.py`, 16 tests, of which `:89` `test_uncompressed_pool_uses_the_exact_analytic_cost` is the one whose "exact" premise is under question (it passes because its fake pool has no recurrent state). **SCOPE QUESTION TO SETTLE FIRST, UNVERIFIED:** the measured figure is consulted only inside `if bits is not None` (`app.py:684`) and the shipped default is `PREFIX_COMPRESS = None` (`config.py:384`), so on a DEFAULT boot every model takes the analytic path — which suggests the trigger is "an uncompressed pool on a model whose cache charges recurrent state", wider than this row's "where compression is DROPPED" and reached without `PREFIX_COMPRESS` being set at all. It follows from two files read side by side; nothing was run. Settle it before writing the fix, because it decides whether the fix must cover the `bits is None` branch too — **the sibling row just closed on exactly this kind of scope error** (`CACHED-TOKENS-ONE-LENGTH-OVERREPORT` was filed as one-length-only and the bug was general). **TRY OFFLINE FIRST:** a hybrid `FP8DynamicCache(quantize=False, config=<Qwen3NextConfig>)` (already used in `tests/test_one_length_cache.py`) charges a recurrent state, so summed `resident_bytes()` against `sessions * tokens * pooled_kv_bytes_per_token()` may size the gap with no GPU; the Qwen3.6-35B boot is the fallback, and it needs its own boot because `test_fused_exl3_gate.py` runs with `enable_prefix_cache=False`. Floors at `ee73f11`: suite `4745 passed, 94 skipped, 0 failed in 393.90s`, collect-only `4839`, `config_local.py` md5 `26ea0f4ddb0c240ddeffca9f7318684b (was `caae6ccf7fd13745458e96b3e3909b79` until 2026-12-19, when V-B corrected a stale comment in it; comment-only, no knob moved)`, gates dense-1B 8 / dense-70B 8 / fused-EXL3 3.

### CACHED-TOKENS-ONE-LENGTH-OVERREPORT — full text (closed FIXED 2026-12-08; the closing verdict is FIRST, then the row VERBATIM as it stood in `todo.md` at close. Read the verdict's scope correction before the row: the row's "on a one-length cache" headline and its "non-one-length caches (dense, MiniMax) are unaffected" were both REFUTED by the fix's measurements, and its "To settle it" paragraph — a Qwen3.6-35B boot — was never needed)

## [x] [bug] CACHED-TOKENS-ONE-LENGTH-OVERREPORT — Closed 2026-12-08, FIXED, offline TDD, confirmed on device at the wire BEFORE and AFTER. **The row's own scope was WRONG and is corrected: this was never one-length-only.** The over-report needs only (1) a match that consumes the WHOLE pooled entry and (2) a prompt strictly longer than it, so `_adopt_prefix_hit`'s `prompt_len - 1` clamp never fires — no cache class appears in either condition. A stored entry always holds `len(token_ids) - 1` positions (the last sampled token was never fed) and `crop` is length-only with its own `min`, so (1) asks for one position more than exists and silently gets the shorter cache. A one-length / recurrent entry is served by NOTHING BUT a whole-entry match, which is why the row found it there; an ordinary entry hits it whenever the next prompt carries the previous reply in full. **So the row's "non-one-length caches (dense, MiniMax) are unaffected", and the same sentence in `vaayu/server/README.md` and `documentation/server.md`, were all REFUTED** — measured as the same +1 on a real `FP8DynamicCache` with `cache_is_one_length` False. **On-device wire arm (Llama-3.2-1B, real server app, prefix cache on, `auto_prefix_match=False`, two turns on one session id, turn 1 allowed to FINISH at `max_tokens=96` / `finish_reason: stop`; stored entry 66 ids / cache holds 65, raw match 66, `prompt_tokens` 81):** before, wire `cached_tokens` **66** and `HIT match_len=66/81 — prefill only 15 new positions` against 65 served; after, **65** and `match_len=65/81 — prefill only 16 new positions`, 16 being the truth. The existing dense gate never saw it because `GREEDY_TOKENS = 8` cuts the reply mid-text and the match then stops one short of the entry (57 of 58). **Reachability, tokenizer-only (no weights):** Llama-3.2-1B's template reproduces the stored entry verbatim (match 61 of 61 stored, prompt 76) so the shape is reachable on DENSE; Qwen3.6-35B stops at 18 of 38 and MiniMax-M2.7 at 45 of 64, and on Qwen3.6, being one-length, the store would REFUSE such a turn as a recurrent partial miss rather than over-report it. Neither of those two was booted. **The fix, one correction at the source reaching all FIVE reported surfaces:** `_adopt_prefix_hit` ASKS the cache what it kept after `kv.crop` (`adopted = kv.get_seq_length()`), hands the difference back to the store's counter via the new `PrefixCacheStore.record_adopted_match(matched, adopted)` (beside `record_declined_restore`, the existing precedent; `hits` and `declines` do not move, only the token count) and RETURNS the adopted length; `enqueue_truncate` gets the adopted length too (equivalent today — it early-returns on `match_len >= nrec` and `nrec` is already the cache's length — but it is the contract that makes it equivalent). Surfaces: wire `cached_tokens`, `requests.jsonl` `prefix_match_tokens`, `new_positions` (and `stallwatch.py`, which reads it), `matched_fraction`, and BOTH `[Vaayu-Prefix] HIT … prefill only N new positions` lines. **The forward was always right** — the engine prefills `input_ids[:, kv.get_seq_length():]` — so only the figures moved and the bitwise gate holds the ids. **Ten new tests, all offline, 6 of their assertions seen to FAIL against the unfixed `vaayu_base.py` + `prefix_cache.py`:** `tests/test_cached_tokens.py` +7 (the wire figure against the adopted cache's own length, through the real store and the real `_adopt_prefix_hit`, over BOTH cache kinds × continuation / minimal-extend, plus exact-resend ×2 and a partial match); `tests/test_prefix_hit_bitwise_gate.py` +1, a THIRD shape `continuation` — **its two shapes were both blind to this**, its `_turns` having deliberately forced turn 2's first new token AWAY from the sampled one with a comment calling the collision "a reason that is not a defect", and its own `assert restored.get_seq_length() == match` then fails 64 vs 65; `tests/test_speculative_prefix_reuse.py` +1 for the HIT LOG LINE on the whole-entry shape through the real `speculative_generate` (the path a dense load always takes); `tests/test_prefix_restore_decline.py` +1, plus its `_Kv` fake REPAIRED — its `crop` recorded the call but never moved `seq_len`, so the fake claimed 10 positions after a crop to 11 and the honest new answer (10) broke the old clamp assertion. **`tests/test_one_length_cache.py` already asserted both numbers and was GREEN** (`matched == 4`, then `got.get_seq_length() == 3`): the discrepancy was written down and nothing tied it to a reported figure. **Verification:** suite **`4745 passed, 94 skipped, 0 failed in 395.11s`** (floor `4735` / 394.10s), collect-only **4839** against a floor of **4829** re-measured in a clean worktree at `d705e06` (+10 exactly); `config_local.py` md5 `26ea0f4ddb0c240ddeffca9f7318684b (was `caae6ccf7fd13745458e96b3e3909b79` until 2026-12-19, when V-B corrected a stale comment in it; comment-only, no knob moved)` unchanged; `test_dense_gate.py` 8 passed on Llama-3.2-1B (6.26 s, ppl 11.90) and 8 passed on Llama-3.3-70B-exl3 (183.06 s, ppl **8.87**), all three prefix figures identical to the 2026-12-02 record (cold 0, continuation 57/74, exact replay 49/50); `test_fused_exl3_gate.py` 3 passed on Qwen3.6-35B (23.99 s — that gate boots with `enable_prefix_cache=False`, so it is a MoE smoke here, not a test of this fix); MiniMax-M2.7 NOT booted (module-list forward untouched; its cache class is covered offline). **CLAUDE.md §8:** (1) **no knob** — a reported count is correctness, not policy, so nothing in `vaayu/server/config.py`; (2) nothing new to plumb, the corrected counter is the one `engine._prefix_matched()` already reads and both response builders already ship; (3) **reachable at N=1, the server's only mode, and MEASURED there** (the before/after arm is the real server over the wire) on dense and by construction on any one-length / recurrent model; (4) banked: `run_batch`'s call site is N>1 and worth zero today, the counter being process-wide, as the closed CACHED-TOKENS row already recorded. **Docs corrected** (claims this change falsified): `vaayu/server/README.md` and `documentation/server.md` (known-bug sentence replaced by the behaviour, the "recurrent-only" scope dropped, stale `vaayu_base.py:7507` → `:7653`), `cached_prompt_tokens`' docstring (same pointer, and the clamp re-described as the BACKSTOP it now is — it still covers process-wide inflation), `prefix_cache.py`'s `stats()` "NOTE on precision" (it said `saved` over-reports by at most 1 per hit; it now over-reports by nothing), and the stale pointers in `tests/test_cached_tokens.py` and `tests/test_dense_gate.py`. **Left undone, deliberately:** no standing ON-DEVICE gate for this shape — the dense gate's `GREEDY_TOKENS = 8` is a cost decision for the 70B and the shape needs a reply that finishes, so the offline tests carry the oracle and the wire arm is the one-off proof; and the sibling row `SAFE-PREFIX-CHAIN-UNCOMPRESSED-OPTIMISTIC` was NOT taken, because this fix needed no Qwen3.6 boot to share. Full text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-08". Detail: `docs/2026-12-08-CACHED-TOKENS-ONE-LENGTH-OVERREPORT-RESULTS.md`; inputs `docs/2026-12-08-CACHED-TOKENS-ONE-LENGTH-INPUTS.md`.

## [bug] CACHED-TOKENS-ONE-LENGTH-OVERREPORT — on a one-length cache the wire `cached_tokens` (and `requests.jsonl` `prefix_match_tokens`, and the `[Vaayu-Prefix] HIT ... prefill only N new positions` line) over-report the positions actually served by EXACTLY 1 whenever the new prompt is strictly longer than the stored entry. **Found 2026-12-02 by the D4 final whole-branch review; filed, not fixed. PRE-EXISTING, not introduced by D4: the counter and the log line carried the +1 before D4, which inherited it onto the wire.** **"Fixing needs an on-device run" was WRONG and is withdrawn (2026-12-08): it reproduces on CPU with no checkpoint in under a second.** Driving the real `PrefixCacheStore` and the real `cached_prompt_tokens` against `tests/test_one_length_cache.py`'s `_DeclaredCache` (4 ids stored, 3 fed): a `[1,2,3,4,5,6]` continuation reports wire `cached_tokens` 4 while 3 positions were served (client's `new_positions` 2, truth 3); `[1,2,3,4,5]` the same; the `[1,2,3,4]` exact-resend is correct because `cached_prompt_tokens`' `min(delta, prompt_tokens - 1)` clamp bites there — so the row's reasoning was right and only its GPU conclusion was wrong. **A currently PASSING test already asserts both numbers** — `test_a_declared_entry_serves_a_prompt_that_contains_all_of_it` asserts `matched == 4` and then `got.get_seq_length() == 3`; nothing ties that to the reported figure. So this is an offline TDD fix in one sitting, and a device run is optional confirmation.

**PRE-GATHERED INPUTS (read FIRST, 2026-12-08):** `docs/2026-12-08-CACHED-TOKENS-ONE-LENGTH-INPUTS.md` — gathered on `main` at `dc900f2` so the next session starts warm. It carries the CPU reproduction above, every anchor re-read at that commit, and the drift: this row's `prefix_cache.py:117-126` is now `:121-128`, `vaayu_base.py:7506-7508` (the `kv.crop`) is now **`:7651`**, the `crop` `min` at `:2030-2031` is now **`:2058`**, and `engine.py:162` (`cached_prompt_tokens`) is now **`:180-201`**. **FIVE reported surfaces, not this row's three:** the wire field, `prefix_match_tokens`, plus `new_positions` (`engine.py:628`) and `matched_fraction` (`:630`) — all four off the one counter `pc.matched_tokens` (`engine.py:640-643`) — and separately the TWO `prefill only N new positions` log lines (`vaayu_base.py:7514`, `:7888`), which compute from `_adopt_prefix_hit`'s PRE-crop return and so need their own fix. Downstream: `stallwatch.py:70`. **A worry chased and KILLED, do not re-chase it:** `_adopt_prefix_hit` also hands the pre-crop `match_len` to `enqueue_truncate` (`vaayu_base.py:7653`), but `_kv_writer` is left `None` on a recurrent or one-length model (`vaayu_base.py:3946-3956`), so there is no writer on exactly the models this bug needs. **Also pre-answered:** §8 (no knob — a reported count is correctness, not policy; reachable at N=1 but ONLY on a one-length/recurrent model, so a fresh clone sees it only when it loads one; `run_batch`'s call site is N>1 and worth zero today), and the note that `cached_prompt_tokens`' docstring (`engine.py:197`) and `vaayu/server/README.md:328` BOTH cite a stale `vaayu_base.py:7507` for the one-position clamp, which now lives at `:7650`. Floors at `dc900f2`: suite `4735 passed, 94 skipped, 0 failed in 394.10s`, collect-only 4829, `config_local.py` md5 `26ea0f4ddb0c240ddeffca9f7318684b (was `caae6ccf7fd13745458e96b3e3909b79` until 2026-12-19, when V-B corrected a stale comment in it; comment-only, no knob moved)`. **Free pairing:** compression is dropped for recurrent OR one-length caches (`vaayu_base.py:7535-7546`) and `cache_is_one_length` is true for any recurrent cache (`batch.py:653-667`), so Qwen3.6-35B satisfies this row AND `SAFE-PREFIX-CHAIN-UNCOMPRESSED-OPTIMISTIC` — one boot measures both, if you take the optional device run at all.

Mechanism (read from source 2026-12-02). When `cache_is_one_length(entry.cache)` (**`batch.py:653`** — corrected 2026-12-02 by the fix-wave re-review, which caught a wrong pointer: `vaayu_base.py:2026-2031` is `KV.crop`, not this predicate, though that IS where the `min` below lives; a recurrent / gated-delta linear-attention model, or DeepSeek-V4's declared pre-allocated window), `PrefixCacheStore.lookup` serves an entry only when the match consumes the WHOLE entry (`prefix_cache.py:117-126`), and such an entry's cache holds `fed = len(token_ids) - 1` positions (the invariant in that comment block). `lookup` adds the full `m` to `matched_tokens`; `_adopt_prefix_hit` then calls `kv.crop(match_len)` (`vaayu_base.py:7506-7508`), and `crop` takes a `min` against the cache's length (`vaayu_base.py:2030-2031`, `self._seq_len[i] = min(self._seq_len[i], max_length)`), so with a prompt longer than the entry the cache lands at `m - 1`, not `m`, and the forward prefills `prompt_len - (m - 1)` positions. Wire: `cached_tokens = m` (`engine.py:162`, `cached_prompt_tokens`) while `m - 1` positions were served. Rudra's `new_positions = prompt_tokens - cached_tokens` reads one too LOW; ~6.70 ms of prefill per turn goes unattributed.

LIVE, not hypothetical: `Qwen3.6-35B-A3B EXL3` (recurrent gated-delta linear attention, fused-EXL3 forward) is on disk today. DeepSeek-V4's one-length window is the other shape, but that checkpoint is ABSENT since the 2026-11-17 audit.

Costs precision, not the headline guarantee: the exact-replay full-match case stays correct (`cached = pt - 1`, served `pt - 1`), so `new_positions` can still never read 0. Non-one-length caches (dense, MiniMax) are unaffected.

**To settle it:** one request through the server on `Qwen3.6-35B-A3B EXL3` (the `FUSED_EXL3_CKPT` gate's checkpoint, `tests/test_fused_exl3_gate.py`), a second request whose prompt strictly extends the first, comparing the wire `cached_tokens` against `kv.get_seq_length()` immediately after `_adopt_prefix_hit`. That is the genuinely independent oracle; the log line's count is computed from the same `match_len` and cannot see this. **Fix shape (unbuilt):** report the post-crop length, not `m`, i.e. read the served count off the adopted cache. **Priority:** low; fix before R5 attribution is trusted to the single position on Qwen3.6.

## ARCHIVE — rows closed 2026-12-07 (moved from `todo.md`)

### PREFIX-HIT-DECOMPRESS-BEFORE-GUARD — full text (closed FIXED 2026-12-07; the closing verdict is FIRST, then the row VERBATIM as it stood in `todo.md` at close, including the design-phase `STARTED` block whose "two layers' worth" rebuild bound was superseded by the build)

## [x] [bug] PREFIX-HIT-DECOMPRESS-BEFORE-GUARD — Closed 2026-12-07, FIXED on branch `prefix-hit-decompress-before-guard` (`7113bbe`, `44b9693`, `e8765a6`, `07ea280`, `465d8c0`, `81a2c29`, `6baa511`; empty marker commits `9f01d2b` offline gates, `3c79b22` on-device arm — `docs/` is gitignored). **MERGED to `main` 2026-12-08 as `--no-ff` merge commit `23fb158`; suite green on the merged tree (`4730 passed, 94 skipped, 0 failed in 392.34 s`), branch deleted. NOT pushed — `main` is 16 commits ahead of `origin/main`.** **The row's headline (an OOM inside `lookup`) was never reproduced; the real, measured defect was a DOUBLE COUNT that made the guard decline HITs that fitted.** Verified at the on-device arm on MiniMax-M2.7 EXL3, `PREFIX_COMPRESS=9`, `MAX_SEQ_LEN=32768`, `flash_attention_2`, `max_tokens=8`, greedy (warm-up 20,052 tok, turn N 13,438 tok, turn N+1 20,064 tok). Detail: `docs/2026-12-07-PREFIX-HIT-DECOMPRESS-RESULTS.md`, design `docs/superpowers/specs/2026-12-07-prefix-hit-decompress-before-guard-design.md`.

**THE DEFECT.** `lookup(device=cuda)` rebuilt a compressed entry's bf16 KV in VRAM BEFORE `_admit_prefix_restore` ran, so the entry's bytes were subtracted from the `driver-free` the guard read while the `need` it compared against still contained the full KV — counted TWICE. Found from existing logs (`logs/run-2026-12-04T08-38-15Z`: ZERO OOMs, FOUR declines, each a false decline costing a full prefill, TTFT 114.5–163.1 s, where a 13.4k-of-20k HIT sat in the pool). Second defect: `need` priced a COLD prefill of the whole prompt, but a HIT prefills only the tail, resuming from the entry's capacity.

**THE FIX (two halves).** (1) HOIST: `peek_restore` (non-destructive, shares `_select_locked` with `lookup`, so selection and the one-length refusal cannot disagree) -> guard -> `lookup` only if admitted; a decline never pops the entry, so `restore_on_abort` has nothing to put back and the decompress+recompress a decline used to cost is gone. A raising `peek` falls back to MISS rather than killing the request (both `generate` and `speculative_generate`). `lookup` is skipped ONLY on a decline, via `record_declined_restore`, so `misses`/`lookup_tokens`/`recurrent_partial_misses` and `requests.jsonl`'s `prefix_hit` stay correct. (2) RE-PRICE: `predict_peak_vram` takes `start_done`/`start_cap`/`cap_ceiling` so the walk starts at the entry's capacity; `_admit_prefix_restore(prompt_len, match_len, cap_start, n_kv_layers, *, compressed)` prices `need = max(tail-prefill need, rebuild need)`, CHARGES EXPERT RETENTION (module-list retention is live on MiniMax while `shape.resident_expert_bytes` is 0 there; carried as a max via `dataclasses.replace`), and for a compressed entry the rebuild's own peak `entry + ceil(6*entry/n_kv_layers)`, the 6 DERIVED from 24 B/element of live buffers in `turboquant.reconstruct` (`turboquant.py:198-204`: int64 idx 8 + three float32 buffers at 4 + one float32 temp at 4) over bf16's 2 B. **That derivation supersedes the design's "two layers' worth, ~128 MiB" and the first build's `1 + 2/n` factor, which under-priced by ~4 layers (~6.5 % at n=62, ~40 % at n=10) and was caught in review; it is read from code, NOT measured on a GPU.** Over-prices, never under-prices (settled: K held while V rebuilds is absorbed by the whole-entry term).

**MEASURED, before vs after (one run per arm; `first_content_s` is the wire clock, `ttft_s` is null in `arm.json`).** BEFORE (`main` `0168858`), turn N+1: `prefix restore declined: need 8449 MiB + margin 205 MiB, driver-free 3305 -> 7439 MiB after eviction (entry 3255 MiB)` -> full prefill, **114.15 s**, reply 'Sure'. AFTER (branch): `prefix restore admitted: need 8899 MiB + margin 205 MiB, driver-free 3232 -> 11166 MiB, tier budget 2387 -> 0 MiB (max(prefill 8899, rebuild 3570) MiB, retention 2389 MiB, match 13432/20064, entry 3255 MiB)` -> HIT, **48.33 s**, 'understood'. ORACLE (`main` with the guard forced to admit): 49.42 s, 'understood'. **2.36x, 65.8 s saved on the request under test.** Warm-up 111.31 / 109.26 / 111.71 s and turn N 78.67 / 77.60 / 79.58 s (before / after / oracle) — no regression on the paths that must not move. The 'Sure' vs 'understood' difference is the lossy 9-bit round trip (the oracle reproduces 'understood'), not the reorder. **The mechanism, read off the logs:** free-after-eviction was 7439 MiB on `main` against 11166 on the branch, a 3727 MiB gap with a 3255 MiB entry — on `main` the rebuilt KV was already resident when the guard ran so eviction could not reach it; 7439 + 3255 = 10694 against 11166, the un-allocated rebuild accounts for ~87 % of the gap (residual 472 MiB). The design's prediction held in both directions: `need` ROSE (8899 vs 8449, retention now charged) and it admitted anyway because the hoist raised free VRAM by far more. No OOM / Traceback in any arm's `server.log`.

**§8 ANSWER, SPLIT BY CONFIGURATION (the trap is saying "reachable" without the split).** NO KNOB — an allocation order is not a tunable and `PREFIX_COMPRESS` is not what was wrong; nothing added to `vaayu/server/config.py`, nothing to plumb. Reach:
| half | `PREFIX_COMPRESS = 9` (this box, `config_local.py:98`) | `PREFIX_COMPRESS = None` (SHIPPED default, `config.py:384`) |
|---|---|---|
| the hoist | the whole win — the double count and the false declines go | **INERT** — `store()` leaves the entry host-resident (`to_cpu()`), `lookup` returns a host cache, and `to_device` already ran AFTER the guard; the goal was already met |
| the re-pricing (+ retention) | reachable | **reachable** — less needless tier eviction |
**A fresh clone gets the PRICING fix only.** The on-device numbers above are `PREFIX_COMPRESS=9` numbers and do NOT stand in for a default-configuration claim; the default-config path was covered offline only (bitwise gate below). Moving the shipped default to 9 is explicitly NOT part of this row and needs its own quality and TTFT evidence. Reach by call site: `generate` and `speculative_generate` both go through `_adopt_prefix_hit` and the guard, both N=1, the server's only mode (live gate is `BatchScheduler._run`). **`batched_generate` is a BANKED GAP:** it calls neither `_adopt_prefix_hit` nor the guard (its own comment says it handles decline/crop/truncate its own way), and it is N>1 — an N>1-only win is worth ZERO through the server today. Unblocks when the server wires batching in.

**SUITE AND GATES (FOREGROUND, at `81a2c29`).** Full suite `4725 passed, 94 skipped, 0 failed in 391.90 s` (floor `4669 / 94 / 394.21 s` at `0168858`, +56); collect-only `4819` (floor 4763); dense gate `DENSE_CKPT=/home/a/code/ai-ml/models/Llama-3.2-1B-Instruct` 8 passed, ppl 11.90, `flash_attention_2`; `tests/test_prefix_hit_bitwise_gate.py` 3 passed, no skips. **That bitwise gate is CPU and in-process (tiny `LlamaConfig`, `hidden_size=64`, UNCOMPRESSED `PrefixCacheStore`, no checkpoint): it proves the reorder left the UNCOMPRESSED restore bitwise unchanged — the shipped default's path — and says nothing about a compressed HIT or fused-EXL3.** (An earlier design draft wrongly attributed `enable_prefix_cache=False` to it; that flag is at `tests/test_fused_exl3_gate.py:133`, which is why the fused-EXL3 prefix-HIT path has never run on device — a real hole, not this row's.) Deletions in Task 4 (the adopt-level decline tests, whose path no longer exists) were reviewed one by one; net +56 tests.
**ON-DEVICE BARS (the ledger records all six met; the results doc itemises five, listed here):** (1) before-arm declines, after-arm admits and serves; (2) 2.36x on the request under test; (3) after-arm text matches the oracle ('understood', 3 tokens) — TEXT ONLY, see limits; (4) warm-up and turn N unchanged; (5) no OOM/Traceback. Final state verified after the arm: `config_local.py` md5 `caae6ccf…`, branch back at `9f01d2b`.

**WHAT IS AND IS NOT PROVEN.** Proven: the double count was real and is gone on a live MiniMax request; the guard now admits a HIT that fits and still prices the tail, retention and rebuild; nothing moved on the warm-up/turn-N paths; the uncompressed restore is bitwise unchanged offline. NOT proven: (a) **ONE run per arm, no repeats**; (b) **bar 3 met on decoded text and token count only** — generated ids are not on the wire or in `requests.jsonl`, so the design's ids-identical bar was not reachable and a 3-token greedy match is weaker; (c) **the oracle arm printed NO guard lines by construction** (its patch returns True before the guard body) — it proves output equivalence, not pricing; (d) the OOM variant was never reproduced, so the guard's true-positive (a decline that is RIGHT) is untested on device; (e) the 24 B/element rebuild peak is derived from code, not measured; (f) MiniMax only — Qwen3.6-35B fused-EXL3 prefix-HIT has never run on device and `PREFIX_COMPRESS=None` was not run on device; (g) the `peek` -> `lookup` gap across two lock acquisitions is a non-issue only in the one-at-a-time mode; (h) design §5.6's refund interaction is deliberately out of scope. Also: REQUIRE_SESSION_ID is on, so the warm-up carried session `arm-warm` (a no-id attempt got HTTP 400, kept at `before-attempt0-400-missing-session/`); the before-arm's turn N was itself a 33-token HIT on the warm-up entry (shared chat-template header), admitted on both trees. TDD order slipped on Tasks 1, 2 and the fix to 2 (RED runs are genuine but came after the code); Task 3's RED was lost to a rate-limit kill and is a POST-HOC reconstruction (27 failures over the 7 new tests); Task 3's fix round was test-first.

**CLOSED CONSERVATISM (was listed here as known; `6baa511` removed it).** The caller used to pass `compressed=pc.compress_bits is not None`, which over-priced a rebuild for a store whose entries are pooled UNCOMPRESSED because compression is REFUSED per model for a recurrent or one-length cache (`vaayu_base.py:7424-7432`). `6baa511` made `peek_restore` report THAT entry's own packed state and the guard now reads it, so the conservatism is gone — do not re-file it. Still true: `cap_start` is an UPPER BOUND on a borrowed hit (exact only for a checked-out entry) — do not "correct" it downward; `peek_restore`'s docstring says so (`prefix_cache.py:151-153`).

**DEFERRED MINORS (re-triaged 2026-12-08 by an opus whole-branch re-review; none is a silent-failure risk; the three the fix wave had already closed are struck, and M2 is closed because the real load site reads `FP8DynamicCache._GROWTH` directly at `vaayu_base.py:3047`).** Task 1: M1 mid-file import of `_prefill_chunks` in `tests/test_vram_plan.py` should move to the top; M2 nothing asserts `shape.kv_growth_factor == FP8DynamicCache._GROWTH` (both 2 today); M3 the two test geometries differ mainly in `kv_per_token`, weak for the capacity-walk test; M4 the defaults-equality test is tautological for `_prefill_chunks`. Task 2: the hybrid test's entry is not actually one-length so it exercises no real hybrid refusal; mid-file imports in `tests/test_prefix_peek_match.py`. Task 4: no test pins `matched_tokens == 0` on a decline; the speculative decline test omits the `lookup_tokens` check `generate`'s makes; the peek/decline block is duplicated across the two call sites (file's existing style); the pre-existing `m == 0` adopt-returns-0 path sets `declined = True`, suppressing the MISS print and discarding the popped `kv` without re-parking (predates this row, behaviour unchanged). Dropped as settled: Task 2's `recurrent_partial_misses` coverage IS asserted (`tests/test_one_length_cache.py:118`, `tests/test_prefix_cache.py:587/605/623`).

#### The row as it stood at close (verbatim)

## [~] [bug] PREFIX-HIT-DECOMPRESS-BEFORE-GUARD — with `PREFIX_COMPRESS=9` (this box's `config_local.py:98`; the shipped default is `None`, `config.py:240`) a prefix-HIT's KV is decompressed into VRAM BEFORE the restore guard runs, so the guard cannot prevent that allocation. **Found 2026-11-28 while writing up PREFIX-HIT-RESTORE-OOM's fix; filed, not fixed**

`PrefixCacheStore.lookup(device=cuda)` rebuilds the entry's full bf16 KV on the GPU (`prefix_cache.py:146-163`
-> `kv_compress.py:261-279`) and only then does `_adopt_prefix_hit` (`vaayu_base.py:7502`) call
`_admit_prefix_restore` (defined `vaayu_base.py:6279`, called `:7533`). The guard stops the larger
tail-prefill peak, but the decompression's own allocation (the whole resident KV) is outside its reach: on a
card with no room for it the request can still CUDA-OOM inside `lookup`, the exact shape the guard was built
to remove. The on-device arm of PREFIX-HIT-RESTORE-OOM runs `PREFIX_COMPRESS=None`, so nothing has measured
this path.

**Fix shape:** make the guard run before the decompression - either `lookup` takes an admit callback / the
entry's decompressed byte count is available up front and checked first, or decompress to host and let the
restore move it. **Re-open condition / priority:** do it before `PREFIX_COMPRESS=9` is relied on at contexts
whose KV approaches driver-free VRAM; measure with `PREFIX_COMPRESS=9` on the same 13.9 k cell.

**NEXT SESSION'S GATHER IS DONE (2026-12-07, at `30e73be`) — USER PICKED THIS ROW. START FROM THE
ENUMERATION, VERIFY IT, DO NOT RE-DERIVE IT.** Detail: `docs/2026-12-07-PREFIX-HIT-DECOMPRESS-INPUTS.md`;
the durable summary follows. **THE MECHANISM HOLDS AS READ** (the four pointers above are the CORRECTED
ones: `config.py:384` not `:240` for the shipped `PREFIX_COMPRESS = None`, `kv_compress.py:261-279` not
`:224-242` — that range is `compress_cache`, the OPPOSITE direction — and the guard is `6279`/`7533`, not
`6196`; `prefix_cache.py:146-163` and `config_local.py:98` are exact). **THIS IS THE BOX'S DEFAULT PATH, not
an exotic setting:** live `config_local.py` (md5 `26ea0f4ddb0c240ddeffca9f7318684b (was `caae6ccf7fd13745458e96b3e3909b79` until 2026-12-19, when V-B corrected a stale comment in it; comment-only, no knob moved)`, unchanged since D8
recorded it) is MiniMax-M2.7 EXL3 / `flash_attention_2` / `MAX_SEQ_LEN=32768` / **`PREFIX_COMPRESS = 9`**, so
every MiniMax prefix HIT here already decompresses before the guard. **THREE `lookup(device=)` CALL SITES,
not one:** `vaayu_base.py:7384` (`generate`) and `:7732` (`speculative_generate`) both go through
`_adopt_prefix_hit` and so through the guard — **both N=1, the server's only mode** — while `:8152`
(`batched_generate`) calls neither and so **has NO guard at all** (its own comment at `:8162-8163` says it
handles decline/crop/truncate its own way); that third one is N>1, i.e. **worth zero today**, and is a stated
banked gap, not a blind fix. **THE HYPOTHESIS TO TEST FIRST, which may make this much smaller than the fix
shape above:** `_admit_prefix_restore` computes its need from `predict_peak_vram(replace(shape, N=1),
prompt_len)` (`:6311`) and takes `kv` ONLY to print `kv.resident_bytes()` in its log line (`:6320-6322`,
already inside a `try/except` that falls back to `"unknown"`) — **so the guard needs nothing but
`prompt_len`**, and `PrefixCacheStore.peek_match` (`prefix_cache.py:172`) yields the match length
NON-DESTRUCTIVELY, which is the only other value the decline path uses
(`record_declined_restore`, `:7542`). **So the guard may simply HOIST above the `lookup`** — `peek_match` ->
guard -> `lookup` — which is strictly better than declining after the fact, because the entry is never
popped and `restore_on_abort` has nothing to put back. Verify that, do NOT inherit it: specifically whether
`predict_peak_vram`'s `KV(cap)` term bounds the decompression's output AND its per-layer transient
(`_reconstruct_split` builds a working set and `.to(device)`s the packed tensors, `kv_compress.py:268-277`),
and whether `FP8DynamicCache.update` over-allocates during the rebuild — `_cap_ceiling` is set only AFTER,
at `:7552`. **THREE SECOND-ORDER FINDINGS, none of them previously in this row:** (1) **a decline on the
compressed path costs a DECOMPRESS PLUS A RECOMPRESS** — the decline calls `restore_on_abort`
(`prefix_cache.py:371`), which crops and calls `store()` (`:426`), and `store()` re-packs whenever
`compress_bits` is set (`:200-208`), so today's decline does the exact work the guard exists to avoid, twice;
a hoisted guard removes both; (2) between `restore_on_abort` and that re-pack the pool briefly holds an
UNCOMPRESSED, GPU-resident entry — confirm nothing reads it in between; (3) `batched_generate`'s missing
guard, above. **FOUR THINGS MEASUREMENT MUST SETTLE BEFORE ANY DESIGN:** (a) does a HIT at the 13.9 k cell
with `PREFIX_COMPRESS=9` actually OOM? The row's "can still CUDA-OOM" is INFERRED — the sibling row's
inferred claim DID reproduce, so neither outcome is the default; (b) what is the decompression's true peak —
read driver-free around `lookup`, not around `_adopt_prefix_hit`; (c) does
`predict_peak_vram(prompt_len)` already bound it (if yes the hoist suffices; if no the guard needs a second
term and this is a bigger job); (d) if it does NOT reproduce at 13.9 k, say so and name the context that
would — a guard whose decline never fires has no true positive, the trap repo memory
`guard_already_bounded_by_caller` records. **Floor to beat: `4669 passed, 94 skipped, 0 failed` in 394.78 s,
collect-only `4763`**, at `30e73be`, FOREGROUND. Gates: dense is REQUIRED (this is shared infra) —
`DENSE_CKPT=/home/a/code/ai-ml/models/Llama-3.2-1B-Instruct`, 8 passed, ppl 11.90, **ABSOLUTE path**; plus
`tests/test_prefix_hit_bitwise_gate.py`, which cannot cover the fused-EXL3 prefix-HIT path (that gate runs
`enable_prefix_cache=False` — the coverage hole already recorded in this ledger). Likely test homes:
`tests/test_prefix_cache.py`, `test_prefix_restore_decline.py`, `test_admission_tier_eviction.py`,
`test_fp8_prefix_cache_moves.py`. **§8 prediction, to be stated from the code, not inherited:** no knob (an
allocation ORDER is not a tunable, and `PREFIX_COMPRESS` already exists and is not what is wrong), reachable
at N=1 on both `generate` and `speculative_generate`, `batched_generate` banked.

**STARTED 2026-12-07 — DESIGN WRITTEN AND BUILDER-CHECKED, awaiting user approval; no code yet.**
`docs/superpowers/specs/2026-12-07-prefix-hit-decompress-before-guard-design.md`. Approach A
(hoist) + re-price `need`, both user-chosen. **THE ROW'S HEADLINE CLAIM IS WRONG IN THE USER'S
FAVOUR, from EXISTING LOGS — no GPU run needed to find it.** `logs/run-2026-12-04T08-38-15Z`
(MiniMax EXL3, `prefix_compress=9`, `max_seq_len=32768`, post-KV-clamp) has **ZERO OOMs and FOUR
DECLINES** (`server.log:570`, `:593`, `:616`, `:639`): `need 8421 MiB + margin 205`, driver-free
`4065 -> 7391` after eviction, `entry 3248 MiB` — and three more like it. The decompression's own
3.2–4.9 GB is subtracted from the `driver-free` the guard reads while the `need` it compares
against still contains the full KV: **the entry's bytes are counted TWICE.** In all four,
`free_after_eviction + entry > need + margin`, so they are **FALSE DECLINES** — each cost a full
prefill (TTFT **114.5–163.1 s**, `requests.jsonl`) where a 13.4k-of-20k HIT sat in the pool; the
same run served a 7865-of-13409 HIT in **41.0 s**. So the live harm is the engine's largest TTFT
lever refusing itself on this box's default config, not a crash. The OOM stays possible and is
NOT reproduced (largest served compressed HIT on record: 7865 matched).
**SECOND DEFECT, found while pricing the first:** `need` is a COLD prefill of the whole prompt,
but a HIT prefills only the tail (`08:53:58.507 Chunked prefill: 5544 tokens -> 11 chunks` for a
13409-token prompt) resuming from the entry's capacity, so the cap walk reaches **26806, not
32768**. Guard cost model validated against its own logged output (`248.0 KiB/token`,
`0.00 B/score-element`, `alloc_factor 1.0`): `need 2507` at S=5741 = KV(8192) 1984 + 523
transient; `need 8421` at S=20027 = KV(32768) 7936 + 485. Re-priced: ≈7502 (declines by ~111 MiB
alone) — **the ORDER is the fix, the re-pricing is the margin.**
**USER DECISIONS:** (1) the re-priced `need` **CHARGES EXPERT RETENTION** — module-list retention
IS live on MiniMax (`moe_patch.py:1851-1864`, `:2006-2013`) while `shape.resident_expert_bytes`
is **0** for module-list (`vaayu_base.py:3014-3019`), so up to ~2.9 GB is unpriced and the
cold-KV over-pricing was masking it; with it charged the estimate is ≈10445 against ≈10639 free,
**~194 MiB of slack**, which the arm settles. (2) The arm is **warm-up request then the two-turn
pair, BEFORE and AFTER**; the before-arm is a merge gate, because a fresh server has 11778 MiB
free and would admit on `main` too.
**FOUR CORRECTIONS the builder check forced, each a trap if inherited:** (a) the bitwise
pool-vs-replay bar is **UNREACHABLE** under `PREFIX_COMPRESS=9` (lossy round trip; the gate's
equality rests on a lossless one) → compressed correctness uses a force-admit **oracle arm on
`main`**; (b) skipping `lookup` whenever `peek` returns `m == 0` would **freeze `misses` /
`lookup_tokens` / `recurrent_partial_misses`** and reclassify the `m == 0` named-session HIT
(`prefix_cache.py:125`, feeding `requests.jsonl`'s `prefix_hit`) → skip `lookup` **only on a
decline**; (c) **the hoist is INERT at the shipped default** `PREFIX_COMPRESS=None` (the entry is
host-resident, `to_device` already runs after the guard), so a fresh clone gets the PRICING fix
only — moving the default is explicitly NOT this row; (d) the decompression's own per-layer
transient is charged too, bounded at two layers' worth (~128 MiB against a 205 MiB margin).
**Floor RE-ESTABLISHED at `0168858` before any code, FOREGROUND: `4669 passed, 94 skipped,
0 failed in 394.21 s`** — matches the recorded floor.


### `[bug] MIDSTREAM-ERROR-SERVES-HTTP-200` — pre-close text, as it stood at `3f88f80`
(closed 2026-12-07 FIXED; the verdict and every number live in `todo.md`)

## [bug] MIDSTREAM-ERROR-SERVES-HTTP-200 — any error raised after the SSE headers are sent yields **HTTP 200 with `tokens: 0`**, so a client checking status codes reads success and gets nothing. **Found 2026-11-27 as the shape of PREFIX-HIT-RESTORE-OOM; filed separately because it is general, not prefix-specific**

Measured instance: 13 of 13 failing prefix-HIT restores returned `status 200`, `tokens: 0`,
`finish: "error"`, and the driver's own `first_content_s` was `None` because no content chunk ever
arrived. The row's own fix (the restore backstop) makes THAT trigger unreachable, which is exactly why
this must be filed: the next mid-stream raise will wear the same disguise.

Same family as repo memory `sse_toolcall_wire_silence`: **status is not evidence of a served answer.**
Once headers are out, HTTP cannot carry the failure — so the answer is an SSE error frame the client can
see, a `finish` the client is obliged to read, or both, decided with Rudra since Rudra is the client.

**Not scoped yet.** Needs: which of Vaayu's error bridges can fire post-header, what `langchain_openai`
does with an SSE error frame (`cached_tokens` was already measured as zero-parse there), and whether
Rudra reads `finish`. No code until that is known.

**NEXT SESSION'S GATHER IS DONE (2026-12-07) — START FROM THE ENUMERATION, DO NOT RE-DERIVE IT.**
`docs/2026-12-07-MIDSTREAM-ERROR-INPUTS.md` carries it in full; the durable summary, read at `c44239c`:
the response starts at `app.py:1417-1431` (queue comment, warning line, role chunk) before the engine is
ever awaited, so **everything after `:1431` is post-header**, and the raises land in FOUR places —
**(A)** a plain `Exception` inside the try (`except Exception`, `app.py:1593`) → error frame + `[DONE]`,
HTTP 200; this is the row's own measured instance, and a frame-parsing client DOES raise (measured above),
so the gap here is status-only clients; **(B)** a `BaseException` inside the try (`:1601`) →
`GeneratorExit`/`CancelledError` re-raised with the socket already gone, `PrefillCancelled` answered with a
frame since `4c271bc`; **(C) the TAIL, `app.py:1665-1719`, is OUTSIDE the try** — the leftover-content
chunks, the tool-call chunk, the `Usage` construction and the final `finish_reason` chunk have NO `except`
above them, so a raise there is a bare transport close with no frame, after the `finally` has already
written the row; UNMEASURED, and this row never mentioned it; **(D)** the sentinel with no `final` (loop
exit `:1484`, tail `:1710-1716`) → `finish_reason` falls back to **`"length"`** plus `[DONE]`, the only
genuinely SILENT shape. The loop has exactly two exits (`break` at `:1484` and `:1507`; the guards that
reach them are `:1476` and `:1505` — re-read 2026-12-07, the old `:1480`/`:1505` named a comment line and
a guard, not the exits) and both error kinds
`raise payload` (`:1501`, `:1504`), and `EngineHandle.stream` raises before its `("final", ...)` on every
error path — **so the hypothesis to test FIRST is that (D) is unreachable with a listening client (only a
`_form`-dropped job gets there) and (C) is the only post-header shape that reaches a reader with no error
signal at all.** If that holds this row is a small fix (wrap or move the tail) plus a documented caveat,
not the redesign it anticipated; if it does not, the counter-example is the row's real subject. Floor to
beat: **4662 / 94 / 0**, collect-only **4756**. Tests: `tests/test_server_app.py` + `tests/test_cancellation.py`
(38 at `c44239c`). §8 prediction, to be stated from the code: no knob, reachable at N=1 on the streaming
route, the server's only mode.

**2026-12-07, ONE OF THE THREE IS NOW MEASURED, not reasoned: `langchain_openai` 1.4.2 (and the bare openai
SDK 2.53.0 under it) DOES surface a mid-stream SSE `error` frame — as `openai.APIError`, carrying Vaayu's own
message.** Measured against a real uvicorn-served stream while closing `PREFILL-CANCEL-SERVES-500`
(`docs/2026-12-07-PREFILL-CANCEL-SERVES-500-RESULTS.md` §5). Two consequences: (1) an error FRAME is a
working answer for this client, so the choice is no longer blocked on that unknown; (2) that row shipped the
frame for `PrefillCancelled` ONLY — the `finally`/`except` bridges that can raise after the headers are still
unenumerated. **The `finish` question is ALSO answered, 2026-12-07, by reading Rudra's tree (`main`
`cba6fff`): `finish_reason` is read NOWHERE in their `src/` — the only hits are `self._telemetry.finish(...)`
and one `response_metadata` read for `model_name`. So a `finish` field is NOT an answer for this client; a
status or an error frame is.** What is still open is the ENUMERATION of post-header bridges, so **this row
stays OPEN and still owns the general case.** Also measured there, and worth keeping: before that fix the streaming abnormal end reached the
client as `httpx.RemoteProtocolError`, which is NOT in the openai exception hierarchy, so a client catching
`openai.APIError` caught nothing at all.

### PREFILL-CANCEL-SERVES-500 — full pre-close text (closed FIXED 2026-12-07, commit `4c271bc`; the one-line verdict with every number is in `todo.md`, and the measurement is `docs/2026-12-07-PREFILL-CANCEL-SERVES-500-RESULTS.md`). **Kept VERBATIM, including one line now known to be wrong:** the chain below puts the non-streaming `raise` at `app.py:1144`; at `21e4397` the bare `raise` was at **1142** and the propagation ORIGINATED at `raise error`, `app.py:1097`. Every other link in the chain re-verified and HELD.

## [bug] PREFILL-CANCEL-SERVES-500 — a prefill cancelled by shutdown escapes as a `BaseException`, so uvicorn logs a stack trace and, on the NON-STREAMING route, replies **HTTP 500**. A shutdown is not a server error. **Found 2026-12-04 verifying PREFILL-IGNORES-CANCEL's on-device run; filed, not fixed. NOT a defect in that fix** — it is the pre-existing propagation contract meeting a new exception type that now actually fires

**THE CHAIN, each link READ at `726c74b` (re-verify; these drift):** `PrefillCancelled(BaseException)`
(`vaayu/vaayu_base.py:1864` — BaseException **deliberately**, so an incidental `except Exception` cannot swallow
it and let the prefill run on; its docstring argues this, so do not simply demote it) -> both routes re-raise it
(`vaayu/server/app.py:1126` non-streaming, `:1530` streaming; `engine_owns_the_row` is already True so no second
row is written) -> `starlette.middleware.errors.ServerErrorMiddleware.__call__` catches `except Exception`, so a
BaseException walks past it (**starlette 1.6.0**, installed source read) ->
`uvicorn.protocols.http.httptools_impl.RequestResponseCycle.run_asgi` catches `except BaseException`, logs
`"Exception in ASGI application"` with `exc_info`, then `send_500_response()` **if the response has not started**,
else `transport.close()` (**uvicorn 0.52.3**, installed source read).

**SO THE BEHAVIOUR SPLITS BY ROUTE, AND ONLY ONE HALF HAS BEEN SEEN.** Streaming: the SSE prefill heartbeat has
already started the response, so uvicorn closes the transport — **this is the half the on-device run covered**
(`logs/run-2026-12-04T16-33-35Z/server.log:350`, one `ERROR: Exception in ASGI application`), noisy but clean.
Non-streaming: nothing has been sent, `response_started` is False, so **the client gets HTTP 500 —
NOT MEASURED, inferred from the two sources above. Confirming it is step 1.** (`wire.heartbeats` is null on
non-streaming rows, so no earlier write starts the response.) **Matters for Rudra specifically:** it runs
`stream: false` with uncapped waits, the exact shape that collects the 500.

**DO NOT CONFLATE** with `[bug] MIDSTREAM-ERROR-SERVES-HTTP-200` above — same family (wrong status on an abnormal
end), opposite direction. Read it first; one design may answer both.

**OPEN DESIGN QUESTION:** the reasons that reach a running prefill (`shutdown`, `stream_closed`,
`client_disconnected` at `app.py:215`) all mean **nobody is listening**, which is why propagating is currently
acceptable. So the question is what the LOG should say and what status a socket nobody reads should get.
Unpriced candidates: (a) catch at the two route boundaries and return a deliberate status (503 for shutdown,
499 is the nginx convention for a client that left); (b) keep propagating but convert to `asyncio.CancelledError`
so the log matches the rest of the shutdown path — note uvicorn catches BaseException either way, so this changes
the traceback's TEXT, not whether one is logged; (c) leave it, document it. **(c) is legitimate and must be
argued against, not assumed away.**

**INVARIANT TO KEEP:** `arrivals.jsonl` count == `requests.jsonl` count, and exactly one `cancelled` row — that
is what the PREFILL-IGNORES-CANCEL run proved (2 = 2). Do not create a second row or lose the first.
**§8:** likely NO knob (a status code is not a tunable); reachable at N=1 on both routes — state it, do not
assume it. Tests: `tests/test_cancellation.py` (27 at `726c74b`), `tests/test_server_app.py` for status codes.
Suite floor **4651 passed, 94 skipped, 0 failed**, collect-only 4745.
**Inputs:** `docs/2026-12-05-TWO-CANCEL-ROWS-INPUTS.md`.


### ELASTIC-TIER-MINIMAX — full pre-close text (closed REFUTED 2026-12-07; the one-line verdict with every number is in `todo.md`, and the measurement is `docs/2026-12-07-D8-C-ratchet-remeasure-RESULTS.md`)

## [~] ELASTIC-TIER-MINIMAX — can `elastic_tier.py` run on MiniMax at all? INVESTIGATION, real chance of refutation

**BUILD DOC (self-contained, build it cold):** `docs/superpowers/specs/2026-11-25-D8-elastic-tier-minimax-design.md`
— **D8 of 8, LAST, gates nothing.** Filed 2026-11-25 from `HANDOFF-RUDRA-CONTEXT-2026-11-24.md` §V2, §11.6,
§11.7 step 6. The handoff's own framing, keep it: *"an investigation with a real chance of being refuted, not a
promise."* **A refutation written up with numbers is a COMPLETE result for this row.**

**The refusal, verbatim, on MiniMax today** — `vaayu/elastic_tier.py:104`: *"elastic expert tier OFF: decode
graphs are installed, and their memory pool is not something this tier may return to the driver. 5.06 GiB of the
reserve stays unlent."* Sibling guards: `:109` (speculator), `:114` (pre-allocated KV). Before them, `:99-102`
requires `lendable = reserve − base_floor >= expert_bytes` and `_lend_pays(...)`. All four line numbers
re-verified on `main` 2026-12-07.

**NUMBER CORRECTED 2026-12-07: the unlent reserve is 5.06 GiB, NOT the 5.27 GiB this row and the build doc both
carried.** 5.27 has **never been printed by any Vaayu boot**: `grep -rh "GiB of the reserve stays unlent" logs/`
returns exactly two values — **5.06 GiB** (58 lines, every `MAX_SEQ_LEN=32768` boot: reserve 8.56 GiB − the
3.50 GiB `_VRAM_RESERVE_FLOOR_BYTES`, `vaayu_base.py:739`) and **1.19 GiB** (15 lines, `MAX_SEQ_LEN=16384`:
reserve 4.69 GiB). Even the boot the build doc cites, `logs/run-2026-11-24T10-45-20Z`, printed 5.06. **5.27 is
gpt-oss-20b's lendable figure** (S35's reserve 8.77 GiB − 3.50), carried across models from
`HANDOFF-RUDRA-CONTEXT-2026-11-24.md` §V2 — **fixed there and in the build doc on 2026-12-07.** The prize is a
function of `MAX_SEQ_LEN`, so quote it with its context; at 16 k the whole prize is 1.19 GiB.

**PRE-FLIGHT VERIFICATION, 2026-12-07 (code + `logs/`, NOT an on-device run — the printed evaluation is still
task 2's job).** (a) **The two cheap-refutation guards do NOT fire on MiniMax, so §5 step 1 will not refute
this row:** `kv_cache_preallocated()` returns `False` (`vaayu_base.py:4829-4835`) and **nothing in `vaayu/`
overrides it** — the overriding model it names, DeepSeek-V4, is ABSENT from disk; and no speculator is built
(`logs/run-2026-12-04T16-33-35Z/env.json`: `speculative = {"requested": null, "active": false,
"refused_because": null}`). `lendable` 5.06 GiB ≫ `expert_bytes` 8,875,020 B, and
`_lend_pays`: `(3.32e9 + 5.43e9) × 0.94 = 8.22e9 > 3.32e9` — both pass. **Decode graphs are the only blocker,
and the row survives to the oracle arm.** (b) **Live plan on `main`, `logs/run-2026-12-04T16-33-35Z` (MiniMax
EXL3, 32768), which supersedes every figure the build doc's §0 carried:** reserve 8.56 GiB of which KV 7.75,
**pinning budget 4.46 GiB** (doc said 4.12), protected pin demand 3.26 GiB, expert cache ceiling 6.40 GiB, tier
margin 0.20 GiB, expert VRAM tier **3.32 GB restricted to the first 46 of 62 layers** (doc said 3.2 GB / 44),
expert RAM cache 9.12 GB, prefix 12.88 GB, loaded 18.2 s. (c) **D2 NOW SITS IN THIS ROW'S SEAT — the build doc
predates it by two days and did not know.** D2 shipped `_rebase_expert_tier` (`vaayu_base.py:6219`), a
per-request boundary re-base + refund whose docstring says *"Sized against the PLANNED ceiling every time, so
repeated requests never ratchet the tier down"* — and it **returns `None` whenever `_elastic_tier is not None`**
(`:6238-6242`). So enabling the elastic tier here would **REPLACE a shipped, released cold-OOM guard (D2 / R1,
`8a6a1f5..aa07ef8`), not add to it**, and the oracle arm (no `ElasticTier` object) keeps D2 live while the real
implementation turns it off — **the oracle is OPTIMISTIC on admission stability, the very axis this row is
judged on.** The ratchet MECHANISM does survive D2 (`cap_tier_after_admission_eviction`,
`vaayu_base.py:983-1002`, sets `budget = min(budget, usage)` and nothing hands it back; D2's re-base refunds
only its own `_rebase_cut`), but **the 3.21 → 2.81 GB / 45 → 39 layers magnitude below is a PRE-D2 measurement
and must be re-measured on `main` before it motivates anything.** Written up in the build doc's new **§4a**.

**JUDGE THIS ON ADMISSION STABILITY, NOT DECODE tok/s.** Growing the MiniMax expert VRAM tier is **SETTLED
2026-10-16** — H2D is only **31.5 %** of a token and the ceiling is **~12 %** — and `ATTN-AB` reconfirmed it from
the opposite direction: flash's **2.4× bigger** tier moved `gb_tok` by **0.08 %**. What is NOT settled is
admission: Rudra sends no `max_tokens`, so admission reserves the worst case, and on the 16 k run that
**ratcheted the tier 3.21 → 2.81 GB over 42 requests (cached layers 45 → 39 of 62)**. Live line:
`admission: evicted 0.05 GiB of the expert VRAM tier to admit 32768 tokens (predicted peak 8.56 GiB) and capped
its budget 3.17 -> 3.12 GB`. If this lands, Rudra's R6 becomes a nicety instead of a requirement, and Vaayu can
answer the one thing it DEFERRED (§11.4/Q8-4: advertise a recommended `max_tokens` ceiling — Rudra wants their
planner 1,500 / coder 2,000 / tester 1,500 / reviewer 800 / compaction 250 / probe 16 sanity-checked against
admission).

**Where it DOES run, for scale — and NOT re-verifiable on device:** gpt-oss-20b, S35-E (merged `5bd31c3`
2026-10-11) decode **56.7 → 39.6 / 58.2 → 44.4 / 71.0 → 55.0 ms/token at 2 k / 8 k / 16 k**, 8-turn session
**−24 %**, ids identical, cost **+1.6–3.9 s TTFT** on a request that empties the tier. **gpt-oss has NO
checkpoint on this box** (2026-11-17 audit), so that figure is history and the whole-layer forward is uncovered.

**STEP C IN FLIGHT 2026-12-07 — re-measure the ratchet on `main` BEFORE the oracle arm.** Design:
`docs/superpowers/specs/2026-12-07-D8-C-ratchet-remeasure-design.md`; probe + raw JSON:
`docs/superpowers/specs/2026-12-07-D8-C-artifacts/`. Chosen over running the build doc as written because the
doc's step 1 is now known not to refute (above) and its oracle arm keeps D2's re-base LIVE while the real
implementation disables it. One boot, no engine code: 25 serial requests at ~1,500 tokens with **`max_tokens`
OMITTED** plus 3 at ~21,550, each cancelled by client disconnect after 8 content chunks. Uncapped admission
asks for the whole 32,768 **whatever the prompt length** (`resolve_max_tokens`, `server/stopping.py:27-34`;
`vaayu_base.py:7363`), so the condition costs a 20 s TTFT and not a 126 s one. **Why it is needed at all:
every `max_tokens: null` request in `logs/` is dated 2026-11-24, pre-D2 — the ratchet condition has NEVER run
on `main` since D2 closed 2026-11-27.** Under a CAPPED workload D2's re-base is already proven non-ratcheting
(`logs/run-2026-11-27T11-32-46Z`, ten consecutive 21,550-token requests: `tier refund -> tier re-base` cycle,
budget back to **2701 MiB every time**, cut 1643-1769 MiB, never cumulative), and the same run shows the
elastic tier's premise INVERTED on this model — at 1,500-token prompts driver-free at the prefill->decode
boundary is 3084-8562 MiB and the tier keeps its **full planned 2703 MiB**, while at 21,550 tokens driver-free
is ~1.2 GB and the re-base cuts the tier to **989-1057 MiB (-63 %)**: the requests whose reserve is idle
already get the whole tier, and the slow requests have nothing to lend. **Acceptance:** a surviving cap
(`_old` below `planned` and falling) restores the row's motivation and sends it to the oracle arm; 28 uncapped
requests with no surviving cap and a PROVEN NON-EMPTY tier refutes the row on its own stated axis.

**ORDER THE WORK CHEAPEST-REFUTATION-FIRST.** (1) Evaluate the OTHER two guards against MiniMax's live plan — if
`kv_preallocated` would also fire, the row is **refuted with no allocator work at all**. (2) Price the prize with
a **bit-identical ORACLE arm** (wrap `plan_vram`'s `pinning_budget` BEFORE load so the tier gets the 5.06 GiB) and
measure admission ratchet + ≥8-turn session wall clock. (3) **Only if the oracle pays**, touch the decode-graph /
allocator blocker. **STOP RULE: if the oracle shows no benefit worth the +TTFT, refute and stop — the real
implementation cannot beat its own oracle.**
**Allocator facts that decide feasibility:** `expandable_segments` returns VRAM only in fully-free 20 MiB units,
so a partial evict returns **13–78 %** — read driver-free AFTER `empty_cache()`, never infer it
(`cuda-allocator-partial-free`); a **failed graph capture poisons the allocator and `empty_cache()` becomes a
no-op** (S12, `cuda-graph-capture-traps`); and S42's trap was sizing the tier off the free-VRAM snapshot taken at
expert-cache-creation time rather than at pin time — **~2.9 GB off**.
**Also:** CUPTI **OOMs on MiniMax** under the 28 GiB cap — run CUPTI-off and trust `journalctl`
(`minimax-h2d-census-cupti-oom`); a CUPTI window poisons later arms in-process (replay 4.6×, `TEARDOWN_CUPTI=1`).

---

## ARCHIVE — closed parts of `[bug] SIGNAL-STOP-IGNORED`, 2026-12-03 (**the row itself STAYS OPEN in `todo.md`**)

**D3 ran instrument-first on 2026-12-03: 13 commits `fa71d87..30b4fb2` on branch `d3-signal-stop-instrument`
(UNMERGED). The instrument shipped and is reachable; the HANG DID NOT REPRODUCE, so no fix was built and the
row stays OPEN in `todo.md` with its verdict, its numbers, its re-open condition and its stop rule — read it
there first.** Archived here is what CLOSED: the `server.log` silent-death sub-bug (fixed), the orphan record
(shipped), both dump arms behind a knob (shipped), the signal-path guard test (pinned), and the 2026-12-03
fact re-audit (spent). The text below is the row's own wording as it stood at `30b4fb2`, kept verbatim because
it is the only record of the field evidence — several of its `file:line` anchors have ALREADY drifted
(`_install_signal_cancel` went 275 -> 276 -> `app.py:323` inside one day), and `requests.jsonl`'s own framing
has moved on: the sub-bug below is FIXED and the orphan is now self-reporting via `arrivals.jsonl`.
**Re-open any part by moving it back to `todo.md`.**

### The row's pre-close text, verbatim at `30b4fb2` (a SNAPSHOT — the live row is in `todo.md`)

#### [bug] SIGNAL-STOP-IGNORED — a server survived both SIGINT and SIGTERM; found 2026-11-24 while cycling boots for RUDRA-CTX-COMPACTION. **PREMISE CORRECTED: it was NOT idle**

**BUILD DOC (self-contained, build it cold):** `docs/superpowers/specs/2026-11-25-D3-signal-stop-and-orphan-hang-design.md` — **D3 of 8.** Run it AFTER D1: in the killed arm `anon` was reclaimed to 0.02 GB, so memory thrash is half the symptom. `py-spy` and every ptrace profiler are FORBIDDEN here — use `faulthandler.dump_traceback_later` or an in-process watchdog.

**2026-12-03 — FACT RE-AUDIT DONE AND APPROACH CHOSEN BY THE USER: INSTRUMENT FIRST.** Five of the build doc's Vaayu-side facts were STALE and are corrected in the doc in place: `config_local.py` md5 (`bbabfcc…` -> **`26ea0f4ddb0c240ddeffca9f7318684b (was `caae6ccf7fd13745458e96b3e3909b79` until 2026-12-19, when V-B corrected a stale comment in it; comment-only, no knob moved)`**, and `DEFAULT_STREAM` is GONE since D1, so this box defaults to `stream=true`); all four `app.py` anchors (`_install_signal_cancel` 275 -> **276**, installed 588 -> **687**, ordering comment 611 -> **706-719**, `_teardown` 318 -> **319**); the suite floor (`4242/92/1` of 2026-11-09 -> D6's **4535 passed, 94 skipped, 0 failed**, dense gate 8 tests); and the row pairing (it no longer travels with `HOST-RAM-CEILING`, which closed 2026-12-02). **§4's PRIMARY EVIDENCE IS DELETED FROM DISK** — `run-2026-11-24T03-22-54Z`, `…T06-39-*Z` and `…T08-13-45Z` are all gone (earliest surviving 11-24 folder is `10-45-20Z`), so the 45/44, 29/28 and 27/26 POST-vs-row counts are handoff testimony, not re-countable files.

**[bug] NEW, found 2026-12-03 while re-checking that instrument, and IN SCOPE for D3 (the user's call — it is the instrument D3 depends on): `server.log` can stop mid-run SILENTLY.** Measured on the one surviving neighbour run `logs/run-2026-11-24T10-45-20Z`: `server.log` holds **5** POST access lines, last line of any kind **11:00:50.857Z**, 441,617 B, no `server.log.1` (limit 50 MB) and no error line — while `requests.jsonl` holds **21** completed rows to **11:32:02Z** and `sessions/98118f019029-architect.log` takes **2,090 further pump-routed `[VAAYU-IO] token summary` lines after 11:01Z**, last 11:32:02.293Z. So the pump thread and `_emit` ran for 31 more minutes and ONLY the server.log sink died. Cause in code: `_emit`'s sink write was `except OSError: pass` and **never reopened** (`vaayu/server/logs.py:516-525`, write at `:522` — **PRE-FIX coordinates, valid only at `fa71d87`**; that code was restructured into `_ServerLogSink` by this work and those line numbers no longer resolve, so they are kept as the historical record of where the defect WAS, not as a pointer to follow), while `_session_write` self-healed by dropping its handle (`:331-332`, same caveat). **NARROWED by the builder check, same day:** `_emit` keeps the SAME handle, so a TRANSIENT error recovers by itself on the next line — 31 min of silence needs either (i) a PERSISTENT fd-specific failure raising on all ~2,090 later writes (reopening cures it; a fresh open in that directory succeeded at 11:06, so the dir was writable), or (ii) a write that **stopped raising at all** because the fd was closed and reused elsewhere (`vaayu_rust` opens/closes O_DIRECT fds), bytes landing in another inode — reopening changes NOTHING there and the defect is process-wide fd safety. No errno was ever observed; the fix must cover both (self-heal + an amortised `st_dev`/`st_ino` liveness check). Consequence: with `requests.jsonl` a survivorship filter (completed requests only) and `server.log` able to die quietly, **an orphan can be invisible in BOTH** — and REQ/DONE in `sessions/<id>.log` (written direct, 15/15 in that run) is the only surviving trace, needing a session key and a two-file diff. Doc task order is now: floor -> sink self-heal (test must fail pre-fix) -> arrival record in the run folder keyed on the request `id`, NOT a start row in `requests.jsonl` (D4/D6 consumers depend on one-row-per-completed-request) -> both dump arms behind a knob (`faulthandler.dump_traceback_later` is the load-bearing one: its timer is a C thread that does not need the GIL, so it is the only arm that fires if the GIL hypothesis holds) -> reproduce -> fix -> guard -> ledger. Accept is SPLIT: the instrument closes on its own tests even if the hang never reproduces. **FOUR USER DECISIONS, 2026-12-03:** (1) memory-induced starvation under the 28 GiB cap is **IN SCOPE and fixed in D3** (D1 closed the OOM, not liveness under pressure; precedent `docs/2026-11-19-rudra-health-hang-memoryhigh-throttle.md`), so the reproduction also drives the cgroup toward its cap; (2) the `faulthandler` arm ships **ON by default with a DERIVED threshold** (`max_seq_len` x measured per-position prefill cost — a flat low value would flood the folder, since legitimate prefill silence reaches ~220 s at 32768); (3) **the USER runs the `systemctl` verification** — Claude does not enable/start the unit (today `disabled`/`inactive`, hand-edited away from `scripts/install-vaayu-service.sh:101`, boot-loop risk on record) and does not re-run the installer; (4) if the frame lands in a `vaayu_rust` io_uring wait -> build a **Rust-side completion watchdog** (private repo, wheel rebuild, PyPI wheel-only release); the deferred `7.0.0-28` boot **stays deferred**. **Also corrected:** this row's "completed requests only" was too narrow — `requests.jsonl` holds a row whenever a request ENDS (refused rows exist, `_refusal_row` `app.py:361`); the gap is a request that NEVER ends. And `env.json` cannot carry a mid-run warning (`envinfo.write` has one caller, `app.py:684`, boot-only), so the sink's death is reported to the session log + task 3's file. The existing silence check (`app.py:1173`, `max(3 x keepalive, 45 s)`) is **dead code in practice** by its own comment at `:1166-1169` (heartbeat chunks reset the span) and has no non-streaming arm, which is why the orphans warned nothing — the new watchdog keys on TOKENS PRODUCED and covers both paths.

**CORRECTION 2026-11-24, same day.** This row was filed as "an IDLE server ignored signals". It was not
idle: `run-2026-11-24T08-13-45Z` logged 27 POSTs against 26 completed rows, and its orphan request went
quiet at 09:03:46 — so the process had been 77 minutes inside a request that had stopped producing
tokens, burning 59 % CPU, when the signals were sent. **The hang and the ignored signal are ONE bug**:
the Python-level handler cannot run because the engine is stuck in the native call. **Tracked HERE, in
this row** — it used to be tracked alongside `[bug] HOST-RAM-CEILING`, which closed 2026-12-02 (full text
in `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-02"); that closure explicitly does NOT cover the
hang. Likely cause of Rudra's `StreamChunkTimeout` reports (721 s).

**What happened.** Server loaded, 69 min idle (last token 09:03:46Z, no request in flight), pid 190431.
`kill -INT` -> nothing: no log line, pid unchanged 180 s later. `kill -TERM` -> nothing: still alive 30 s
later, no `Shutting down` from uvicorn, nothing new in `server.log` or the journal. `SIGKILL` was the only
thing that worked. Main thread was `R` at 59 % CPU the whole time (the 17 other threads `S`).

**Why it matters.** `vaayu.service` sets `KillSignal=SIGINT` and `TimeoutStopSec=120`, so a `systemctl
stop` or `restart` on this box waits the full 120 s and then SIGKILLs — the graceful path
(`_install_signal_cancel` -> uvicorn's handler -> lifespan `_teardown`, `server/app.py:274`) does not run,
so the last KV appends are never flushed and `engine.cancel_all()` never fires.

**Hypothesis, NOT yet proved:** a Python-level signal handler only runs between bytecodes, so a native
call that holds the GIL (the main thread was burning CPU with nothing to serve) defers it indefinitely.
Same family as the GIL floor already recorded on `/health` (SSE-PREFILL-HEARTBEAT 2a, deferred).

**Next step:** reproduce on an idle load (any model), then `py-spy dump` is NOT available here
(`io_uring_cqe_overflow_bug`: ptrace profilers corrupt the ring) — use `faulthandler.dump_traceback_later`
or a SIGQUIT-free in-process watchdog thread to name the native call that is spinning.

### What the closed parts delivered (the detail behind `todo.md`'s one-line verdicts)

- **The sink (`2e133fc`, `67a7995`; 7 review findings, 1 fix round).** The silent-death mechanism was
  `_emit`'s `except OSError: pass` with no reopen, while the sibling `_session_write` self-heals by dropping
  its handle. Two candidate field mechanisms were kept apart rather than guessed between, because no errno was
  ever observed: **(i)** a PERSISTENT fd-specific failure raising on all ~2,090 later writes (reopening cures
  it; a fresh open in that directory succeeded at 11:06, so the dir was writable), or **(ii)** a write that
  **stopped raising at all** because the fd was closed and reused elsewhere (`vaayu_rust` opens and closes
  O_DIRECT fds), bytes landing in another inode — reopening changes nothing there, and the defect is
  process-wide fd safety. **The fix covers BOTH** (self-heal plus an amortised `st_dev`/`st_ino` liveness
  check). The first attempt failed review for substituting a cached-at-open inode for the fd's LIVE inode,
  which loses exactly case (ii); the shipped check does `os.fstat(handle.fileno())` vs `os.stat(path)` every
  `LIVENESS_EVERY = 200` lines, which also makes rotation re-baselining moot by construction. A second
  Critical: `_recovered()`'s warning sat OUTSIDE the try and could raise out of `_emit` and kill the pump —
  the hang this row exists to end. Reopens are bounded; the degradation path was tested at 3 opens per 200
  lines on a read-only dir.
- **The orphan record (`02cfb56`, `723cc51`).** ONE write site, deliberately: the D6 two-writer bug class is
  what made `ttft_s` null for a third of all rows. The arrival precedes all ten `_refusal_row` call sites, so
  refusals appear in BOTH files and the orphan is the arrival ALONE. The Important found in review was the
  reverse failure: the window between the arrival write and the route's protected try blocks had no row writer
  (scheduler start, speculation notice, depth reads, `StreamingResponse` construction, `CancelToken`/
  `create_task`), so a 500 there would have produced a FALSE orphan — a request that DID end, reported as one
  that never did. Fixed by making the invariant TRUE (`_row_if_raised` writes `finish="error"` and re-raises)
  rather than by hedging the documentation. Verified: no guarded statement can write a duplicate row, and a
  `CancelledError` cannot land in that window because `BatchScheduler.start` only calls
  `asyncio.ensure_future`, so its single `await` never suspends. A 422 appears in NEITHER file (it never
  reaches the route body), and `documentation/log_reference.md` now says so.
- **The dump arms (`12ac6e2`, `5ef4ce0`, `aefdd77`, `36a7967`, `94c5fb3`, `7b43b0c`, `94798bc`; 3 + 2 fix
  rounds).** Two plan defects of the controller's own were killed by measurement and are recorded in the live
  row (the 1870x per-position estimator, and a `cap`-scaled whole-request budget worth ~80 minutes). Three
  more items were found by review and fixed in flight: a zero or tiny gap defeated the re-arm throttle
  (`dump_traceback_later(0)` raises, 2,000 tokens produced 2,000 stderr lines and the fast path went
  52.7 -> 882 ns, 17x) — so a non-positive gap is now REFUSED once at `arm`, the throttle has an absolute
  0.05 s floor and warnings are rate-limited to one line per 5 s; the documented fire window was BACKWARDS
  (measured with real `faulthandler` at gap 1.0 s: 0.765 s and 1.001 s, so it fires `0.75 x gap .. gap` after
  the last token — never LATE, with a ~25 % EARLY risk after a token burst); and a late `note_token` could
  schedule a repeating timer after `disarm` had cancelled one, closed with an EPOCH bumped under the lock by
  both `arm` and `disarm` (disarm bumps BEFORE it cancels) and re-verified under the same lock in
  `_schedule_c`. The threading contract `stallwatch.py` asserts was independently verified TRUE by measuring
  thread idents at all three publish sites, and it NAMES the two things it depends on: `streaming.py:118`'s
  join (which is not in a `finally`) and `scheduler.py:477`'s `engine._lock`. The per-token fast path measures
  **65-71 ns** under both a fake and a real dumper.
- **The signal guard (`8f2603e`, `30b4fb2`).** Purpose amended by the non-reproduction: it PINS today's
  behaviour. The reviewer mutated `cancel_all()` to `pass` itself (3 of 8 tests failed), restored it and
  re-confirmed green. The user's verification sheet was rejected on its FIRST pass as not runnable — its curl
  sent no `session_id` against `REQUIRE_SESSION_ID=True`, so a human would have recorded a **false PASS** for
  the exact case the sheet exists to test; `<PORT>` was unfilled; the expected journal wording was unobserved
  and wrong in the dangerous direction (uvicorn 0.52.3 re-raises the captured SIGINT, so a NORMAL stop
  probably logs `code=killed, status=2/INT`, which the sheet had listed as a FAIL cue); and it grepped for
  "teardown", a word `_teardown` never prints. All four fixed, every journal line re-labelled UNOBSERVED, and
  the verdict re-keyed on `Result=success` + elapsed + no orphan. The sheet lives in gitignored
  `docs/2026-12-03-D3-systemd-verification.md`; its durable essentials are in the live row's open list.

---

## PARKED — D3 instrument minors (2026-12-03)

**SEVENTEEN review minors from D3, parked here rather than dropped (CLAUDE.md §6: backlog is not gone).
Thirteen were parked at the row's close on 2026-12-03; 14–17 were added by the whole-branch review's fix
wave on 2026-12-04 (its M6–M9 — its M5 is already #2 below, confirmed still present, so it is not
duplicated). None can cost a user a silent failure: the ones that can are `[bug]` items in the live
`[bug] SIGNAL-STOP-IGNORED` row (the session-log sink's two missing fixes, and the late-`note_token`
attribution). The two pump `[bug]`s this header used to point at are CLOSED — the pump-level `_emit` guard
(`b1a85fc`) closed both at the class level. Each item carries its re-open condition; re-open by moving it
back to `todo.md`.**

- [ ] **1. The reopen bound's RESET half is untested.** `tests/test_logs.py`'s degradation test stays inside
  one liveness interval by construction, so "the failure count resets only at the next liveness interval" is
  never exercised; it also asserts "no raise" only implicitly, and never checks that the session files keep
  working. *Re-open: any change to `_MAX_REOPEN_FAILURES`, `LIVENESS_EVERY` or the reset point.*
- [ ] **2. Dead `self.size = 0` after `_open()`** in `_ServerLogSink.write` (`vaayu/server/logs.py`, the line
  after the rotation `_open()`): `_open` already sets `size` from an `fstat` of the file it just created.
  Harmless, but it reads as live accounting. *Re-open: next edit to that method.*
- [ ] **3. One new sink test carries no reason comment**, against that file's and that module's convention
  (`test_rotation_rebaselines_identity_so_it_is_not_read_as_theft`). *Re-open: next edit to `tests/test_logs.py`.*
- [ ] **4. The sink's `(OSError, ValueError)` catch is wider than its documented reason** — it spans
  `os.replace` and `path.with_suffix(".log.1")` as well as the write, while the comment says only
  "`ValueError`: write on a closed handle". Related and worth knowing for any consumer: `sink_recoveries`
  counts every reopen, so a persistent WRITE failure with a writable directory (ENOSPC) inflates it by
  `_MAX_REOPEN_FAILURES` per `LIVENESS_EVERY` lines — about **3 per 200 lines**. *Re-open: if anything ever
  treats `sink_recoveries` as an exact count of distinct failures rather than a non-zero alarm.*
- [ ] **5. `_arrival_client` duplicates `_route_client` and `_run_dir`** in `tests/test_reqlog_engine.py`
  instead of parameterizing them, and hand-rolls `__enter__`/`__exit__` instead of that file's
  `@contextmanager` pattern — so a raise in `__enter__` leaks the client. *Re-open: next edit to those
  fixtures.*
- [ ] **6. `vaayu/server/reqlog.py`'s module docstring still describes the module as `requests.jsonl` only.**
  It owns `arrivals.jsonl` too now. *Re-open: next edit to that module's header.*
- [ ] **7. The arrival hang test's `t.join(timeout=30)` is unasserted** and its `release.wait(60)` makes a
  broken run cost a minute before it reports. *Re-open: if that test ever hangs or flakes.*
- [ ] **8. `resolve_stream` sits outside the arrival's own try** (a trivial attribute read, so no arrival is
  lost by it today). *Re-open: if `resolve_stream` ever gains a failure mode.*
- [ ] **9. For a gap under 0.2 s the early-fire window exceeds 25 %** — the throttle's absolute floor is
  0.05 s, and `0.05/gap > 25 % iff gap < 0.2 s`. Commented in `stallwatch.py` but untested, and unreachable
  at the shipped `STALL_DUMP_DECODE_FLOOR_S = 60.0`. *Re-open: if a decode floor below 0.2 s is ever
  configured.*
- [ ] **10. The sizing comment in `stallwatch.py` writes `0.018865` as `0.01886`** (which rounds to 0.01887)
  and omits the "above 369 s on 100.0 % of the trajectory" figure that sits beside the 86.4 % one. *Re-open:
  next edit to that comment block.*
- [ ] **11. The estimator's provenance comment (`vaayu/server/engine.py`, the `note_request` feed) names only
  the non-positive `new_positions` hazard.** Under N>1 a member row's batch-wide `prefix_match_tokens` can
  leave `new_positions` positive-but-too-small (inflating s/position) and batch-wide `wall_s` inflates
  s/token N times per batch. **N>1-only, so worth zero today** per CLAUDE.md §8 — the server serves one
  request at a time. *Re-open: if N>1 batching is ever wired into the server's live path.*
- [ ] **12. The wiring's static guard is narrow** (`tests/test_stallwatch_wiring.py`): it detects only
  `self._live_cancels = <non-empty>` ASSIGNMENTS, so a publish via `.append()` or an alias would pass while
  leaving the new path unarmed, and it checks only that `.arm(`/`.disarm(` appear — not their order or
  reachability. *Re-open: a fourth publish site, or any publish that is not a direct assignment.*
- [ ] **13. `_warn_stall_dump_batching`'s `width > 1` would `TypeError` on a non-numeric
  `max_batch_size`.** Load path only, and `ServerConfig` types the field. *Re-open: if that field ever
  becomes untyped or operator-supplied as a string.*
- [ ] **14. `tests/test_stallwatch_wiring.py:313` is half a test that cannot fail.**
  `assert e._stall.est is e._stall.est and hasattr(e._stall, "est")` is a tautology on both sides (identity
  of one expression with itself, and an attribute the same expression just read); only the following
  `s_per_token() is not None` assertion carries the test's stated purpose. *Re-open: next edit to
  `test_the_estimate_fed_here_is_the_watchs_own`.*
- [ ] **15. `tests/test_reqlog.py::test_write_arrival_never_raises` has no assertion** (`:233-237`): its pass
  condition is "did not raise", which is legitimate for a never-raises contract but is the weakest test shape
  on the branch and reads as unfinished. *Re-open: next edit to that test, or if `write_arrival` ever gains a
  return value or an observable side effect on failure.*
- [ ] **16. `StallWatch.dumps_written` has no production reader** — set at `vaayu/server/stallwatch.py:167`
  and `:337`, read only by `tests/test_stallwatch.py`. Contrast `logs.sink_recoveries()`, which is surfaced
  into `arrivals.jsonl`. Not a defect (the dump bodies in `stalls.log` are the record, and the C arm's dumps
  cannot be counted at all), but it is the one added surface nothing reaches. *Re-open: if a per-run dump
  count is ever wanted in `arrivals.jsonl` or `env.json`.*
- [ ] **17. `vaayu/server/stallwatch.py:84` and `:89` are tuned from this box's rows, not load-derived.**
  `_MATCHED_FRACTION_MAX = 0.5` and `_MIN_POSITIONS_FLOOR = 64` come from a replay over this box's own
  `logs/run-*/requests.jsonl`, so they carry one checkpoint's prefix-hit behaviour; neither is a hardware
  constant. Both are commented with the measurement that produced them, which honours CLAUDE.md §5's
  "commented as such" spirit, and the operative value (`min_positions`) is passed in from
  `PREFILL_CHUNK_SIZE`, a config value — so the review explicitly did NOT ask for a change: the consequence
  of being wrong is a late or early traceback. *Re-open: when a new checkpoint arrives on this box, or if a
  prefill dump ever fires late enough to matter.*

---

## ARCHIVE — rows closed 2026-12-04 (moved from `todo.md`)

## [x] [bug] PREFILL-IGNORES-CANCEL — a cancel raised during PREFILL is invisible until the prefill step ENDS, so `systemctl stop` takes one whole prefill and can blow past `TimeoutStopSec=120` into a SIGKILL. **FOUND 2026-12-04 by D3 Step 4; MEASURED + CONFIRMED IN CODE; CODE COMPLETE on branch `prefill-cancel` (read its tip with `git log --oneline main..prefill-cancel`; a sha written here cannot include the commit that writes it, which is why none is quoted); ON-DEVICE ACCEPTANCE PASSED 2026-12-04. This is the mechanism `[bug] SIGNAL-STOP-IGNORED` was opened for.**

**MEASURED** (`logs/run-2026-12-04T09-04-48Z`, results `docs/2026-12-04-sustained-run-RESULTS.md`): SIGINT
landed ~37.8 s into a **76.6 s** prefill step (`compute=67.8s expert_disk=8.8s io_wait=0.0s`, 13,064 tokens,
26 chunks of 512) and was detected at **`cancel_detected_at_s` 38.798** — i.e. when the step finished, not
when the signal arrived. Whole stop 41 s.

**CONFIRMED IN CODE, not inferred:** `cancel_criteria` (`vaayu/server/engine.py:128`) is a transformers
**StoppingCriteria**, and its own docstring says the call "ALREADY happens once per generated token". The
chunked prefill loop — `vaayu/vaayu_base.py:6150` (`:6098` as first written, a STALE pointer:
at `2976229` that line is `chunk_size = self.prefill_chunk_size`), `for start in range(0, total_len,
chunk_size)` — contains
**NO cancel or stopping check**; the only `stopping_criteria` consultations in that file are `:7757-7758` and
`:7780`, inside the decode/verify loop, and the file's 7 `cancel` hits are `CancelledError`/future handling.

**WHY IT IS THE ORPHAN.** The same boot measured a **159.6 s** prefill (`prompt_tokens` 27,725, prefix restore
DECLINED, 55 chunks). A stop landing near the start of such a step is detected ~160 s later, **past the unit's
`TimeoutStopSec=120`**, so systemd escalates to SIGKILL and the request dies mid-flight with no row — the exact
signature of the 2026-11-24 event. **No io_uring stall, no kernel bug and no memory mystery is needed; one long
prefill step suffices.** Memory pressure is an aggravator (it lengthens the step), not the cause.

**INPUTS PRE-GATHERED 2026-12-04 for a cold start: `docs/2026-12-04-PREFILL-CANCEL-INPUTS.md`.** Headline from
it, because it sizes the work: **`_chunked_prefill` (`vaayu_base.py:6088-6097`) takes no `stopping_criteria`, no
cancel handle and no `**kwargs`, so the fix needs PLUMBING, not a one-line check.** Its only real caller is
`vaayu_base.py:6472`; every other mention of the name is a comment or a replay — and one of those replays,
`vram_plan.py:288`, re-runs this loop's shape to plan VRAM, so it must be read if the loop changes.

**DESIGN (built as approved, 2026-12-04): `docs/2026-12-04-PREFILL-CANCEL-DESIGN.md`
(uncommitted, per CLAUDE.md §7 — this row stays the durable copy). TWO PREMISES IN THE
PARAGRAPHS BELOW ARE WRONG AND THE DESIGN CORRECTS THEM, both verified against `main`
`2976229`:**
**(1) `vaayu_base.py:6150` IS NOT THE LOOP THAT RAN.** `_chunked_prefill` has TWO branches, and
MiniMax (`is_moe` + `flash_attention_2`) took the **chunk-major one at `:6114-6143`**, where the
26 chunks are batch elements of ONE `self.forward()` call. Positive evidence:
`logs/run-2026-12-04T09-04-48Z/server.log` holds the `Chunked prefill: … 26 chunks` line and
**ZERO** `[Vaayu] Chunk [a:b] done` lines, which only the legacy loop prints (`:6179`). A check at
`:6150` would not have fired on the measured 76.6 s prefill at all. The fix therefore goes at the
**layer loop, `vaayu_base.py:6778`** — the one point both branches pass, which also covers an
UNCHUNKED long prefill (`prefill_chunk_size = 0`) and makes `n_chunks == 1` moot (the check is per
LAYER, so granularity never depends on the chunk count). Granularity: 76.6 s / 62 layers ≈ **1.24 s**,
159.6 s / 62 ≈ **2.6 s**.
**(2) `cancel_detected_at_s` MEASURES CANCEL ISSUE, NOT DETECTION.** `note_cancel`
(`wire.py:218`) is called from `CancelToken.cancel` (`engine.py:104`) BEFORE `_event.set()`, and
`wire.py:65`'s own comment says "Seconds from arrival to the FIRST note_cancel". So **38.798 = SIGINT
arrived 38.8 s after that request arrived**, and the number WILL NOT MOVE when the fix lands. The
sentence below reading it as a detection time is wrong. New field **`cancel_honoured_at_s`** (arrival
-> the generation worker actually exited after a cancel, same basis) carries the real quantity;
PASS is now **whole stop in single-digit seconds** (vs **41 s**) plus
**`cancel_honoured_at_s − cancel_detected_at_s` ≤ ~3 s**, never `cancel_detected_at_s` alone.
**Chosen shape: B + P1** — raise `PrefillCancelled(BaseException)` at the top of the layer loop,
gated on a multi-query forward (`_seq_total > 1`, so decode pays one pointer compare per layer and
decode graphs are untouched); the poll is plumbed as an explicit `cancel_check=` parameter on
`generate` (`:7296`) and `speculative_generate` (`:7549`), stored on `self._cancel_check` under
try/finally, installed by `engine.py:719-723` beside the stopping criteria. The abort machinery
ALREADY EXISTS and is not being rebuilt: `:7053-7069` releases the held layer, `:7070-7097` returns
staged slabs, `:7359-7365` restores the popped prefix entry, `_persist_and_store` (`:7368`) runs only
on success, and `restore_on_abort` already crops or refuses a ragged cache (I4). `vram_plan.py:288`
replays chunk token counts and capacity growth only, NOT control flow, so it is unaffected.

**INDICATED FIX AS FIRST WRITTEN — SUPERSEDED, DO NOT BUILD THIS.** It names the wrong loop (see
correction (1) above: that loop never ran on the measured model) and the wrong granularity (~2.9 s per
chunk, against ~1.24 s per layer for what was actually chosen). Kept verbatim as the record of what the
finding session indicated: consult the cancel token between prefill chunks in that loop, so a
cancel is honoured within one chunk (**~2.9 s** measured: 76.6 s over 26 chunks) instead of one whole prefill
(up to **159.6 s** measured). Turns a 41 s stop into ~3 s and removes the path to the 120 s SIGKILL.
**Guardrails:** the loop is the hottest prefill path so the check must be cheap; logits must not move; and a
partially-prefilled cache must not be left adopted (`layer-forward-not-idempotent`, I4 / `f54a799`).
**§8:** no knob (honouring a cancel is correctness, not policy); reaches the server at N=1, its only mode.
**§9:** no Rust, no PyPI — and this supersedes the io_uring-watchdog hypothesis for THIS symptom.

**VERDICT 2026-12-04: FIXED, AND PROVEN ON DEVICE — ALL FOUR PASS CRITERIA MET.** One in-flight
`sudo systemctl stop vaayu` against MiniMax-M2.7 EXL3 (`logs/run-2026-12-04T16-33-35Z`, load `docs/load3.py`:
3 sessions, 13,033-token prompts, a unique head per REQUEST). The whole-branch review was approve-with-fixes
and found the code sound.

**THE CANCEL WAS CAUGHT IN THE ACT, BETWEEN TWO LAYERS** (`logs/run-2026-12-04T16-33-35Z/server.log:443-446` of that run):
`vaayu.vaayu_base.PrefillCancelled: prefill cancelled before layer model.layers.51 (13000 positions)`, then
`[Vaayu-Server] WARNING: the dispatcher caught PrefillCancelled ... running a batch of 1; its members were
notified and the dispatcher keeps running.` Layer **51 of 62** is 82 % of the way through a prefill that would
have taken ~78 s, which agrees with `cancel_detected_at_s` 61.719.

**MEASURED, all four:**
1. **Whole stop 1.299 s** — the operator's own `date +%s.%N` either side of the stop, 1796402178.256859 ->
   1796402179.555953 — **against 41 s before the fix, 31.6x**, with `Result=success`, `ExecMainStatus=0`, NOT
   `9/KILL`. Journal `Stopping` 22:06:18 -> `Deactivated successfully` 22:06:19 (local +0530; run folders UTC).
   **The path to the `TimeoutStopSec=120` SIGKILL is gone:** the stop no longer waits on a prefill step at all.
2. **`cancel_honoured_at_s` - `cancel_detected_at_s` = 0.284 s** (62.00320 - 61.71897) against a ~3 s bar, and
   against ONE WHOLE PREFILL STEP (up to 159.6 s) before. The row carries `ttft_s: null`, `tokens: 0` — no token
   ever existed, exactly as designed.
3. **`arrivals.jsonl` 2 = `requests.jsonl` 2** — reconciled, no orphan — and the in-flight row reads
   `finish: cancelled`, `cancel_reason: shutdown`, the vocabulary Task 5 built.
4. **No TTFT regression: 78.067 s at 13,033 prompt tokens** against the 76.6 s / 13,064-token step on record
   (+1.9 % on 0.2 % fewer tokens; ONE draw each and the pre-fix figure came from a different boot, so read this
   as "did not blow up", not as a 1.9 % cost).

**TWO CAVEATS KEPT HONESTLY.** (a) The cancelled row shows `prefix_hit: True` with `prefix_match_tokens: 34`:
only the shared chat-template header matched, so 13,000 of 13,034 positions were still prefilled — and the
error message's own "13000 positions" is the independent confirmation. A full prefill, not a pool hit. (b) Only
ONE request was ever in flight, because the driver is single-threaded across its three sessions. So this proves
the N=1 path the server actually runs (§8's only reachable mode) and says NOTHING about a concurrent fan-out.

**ONE EXPECTED LOG ARTEFACT, NOT A DEFECT:** `PrefillCancelled` is a `BaseException` and Starlette's
`ServerErrorMiddleware` catches only `Exception`, so each in-flight request on a stop logs an uvicorn
`ERROR: Exception in ASGI application` traceback plus the dispatcher WARNING above. Both appeared in this run.
The dispatcher survives and keeps running, which the WARNING itself states.

**THE FIX, in one sentence:** one cancel poll as the first statement of the layer-loop body in `VaayuBaseModel.forward` — the
single point both of `_chunked_prefill`'s branches and an unchunked long prefill all pass through — gated to multi-position
forwards so decode pays only a pointer comparison, raising `PrefillCancelled(BaseException)`, plumbed as `cancel_check=` through
`cancel_poll_installed` from the server's `build_generate_kwargs` as a bound `cancel._event.is_set`.

**Tasks (all code merged to the branch, none to `main` yet):**
- [x] **Baseline + ledger** — `6c57cc9`, `6782eec` (row opened, premises corrected, superseded fix marked, stale loop pointer noted).
- [x] **The poll** — `4d67389`, `b9c3da1` (layer-loop poll, `PrefillCancelled`, review round 1: a docstring claim and three tests).
- [x] **Plumbing** — `696b9f5` (`cancel_check=` from the server to the forward).
- [x] **The `cancel_honoured_at_s` field** — `f0c692d`, `9cd5293`, `37bce68` (recorded in `requests.jsonl`; stamped in `generate` even when the bridge read raises; meter writes guarded, null case documented).
- [x] **The cancelled row** — `3d05bdb` (a prefill cancel files `finish: cancelled`, not an error, on both `generate` and `stream`).
- [x] **Measurement** — no commit (nothing tracked changed); numbers below.
- [x] **ON-DEVICE ACCEPTANCE (user)** — PASSED 2026-12-04, all four criteria; run `logs/run-2026-12-04T16-33-35Z`.

**MEASURED, each labelled with what produced it:**
- **Poll cost 11.1 ns** net per call (20M iterations x 5; probe `docs/probes/2026-12-04-poll-cost.py`). 65 polls per MiniMax forward = **1.2 us** against the **76.6 s** prefill = **1.6e-8** of it. The legacy per-chunk branch: 26 x 65 = 1,690 polls = **~31 us**. Decode is gated off: **~514 ns/token** against the **4.727 ms/token** host cost = **1.1e-4**.
- **Suite 4651 passed, 94 skipped, 0 failed** (447.16 s) against a base of 4617/94. Reconciles as 4617 + 34 = 4651, where the branch adds 30 test functions of which 4 are parametrized x2; `--collect-only` **4745** = 4651 + 94, so **skips unchanged at 94**.
- **Gates**, each perplexity read from its own `-s` output: prefix bitwise **3 passed**; dense Llama-3.2-1B **8 passed**, ppl **11.90**; dense Llama-3.3-70B-exl3 **8 passed**, ppl **8.87**, printing `pinned=20/80, streamed=60`; fused-EXL3 Qwen3.6-35B **3 passed**, ppl **5.98**. Each ppl is ONE 256-token draw with sd 0.5-0.7 pp, so none of those moved.

**§8's four answers:**
1. **Knob: none.** Honouring a cancel is correctness, not a tunable; nothing was added to `vaayu/server/config.py`.
2. **Plumbed** on both generation entry points (`generate`, `speculative_generate`), and it reaches `stream_generate` because `cancel_check` is not in `STREAM_GENERATE_OWNS`.
3. **Reachable at N=1**, the server's only mode, on BOTH routes — verified by tracing `_run_serial` -> `app.py`: exactly one row is written and it is the engine's.
4. **One banked edge:** `run_batch` never stamps `cancel_honoured_at_s`, so its rows carry the key as null. N>1 only, worth zero today because `batched_generate` is not wired in.

**PASS CRITERIA — ALL MET 2026-12-04 (this closed the row):**
- [x] Whole `systemctl stop` in single-digit seconds against the **41 s** baseline, with `Result=success` / `ExecMainStatus=0`, not `9/KILL`. **MET: 1.299 s, success, 0.**
- [x] `cancel_honoured_at_s` − `cancel_detected_at_s` ≤ ~3 s on the in-flight row. **MET: 0.284 s.**
- [x] `arrivals.jsonl` still reconciles against `requests.jsonl`, and the row reads `finish: cancelled`, `cancel_reason: shutdown`. **MET: 2 = 2, both fields as specified.**
- [x] No TTFT regression against the **76.6 s** / 13,064-token step. **MET: 78.067 s at 13,033 tokens.**

**WARNING for whoever runs it: `cancel_detected_at_s` ALONE IS NOT A CRITERION.** It records when the operator pressed stop, measured from request arrival, and it will NOT move when this fix lands. Misreading it as a detection time is why `cancel_honoured_at_s` was added.

**The load driver is NOT fully on disk:** `load3.py` does not exist. Only `docs/2026-12-04-sustained-load-driver.py` survives, and it is the load2 config, so the command sheet's load3 settings are a reconstruction awaiting the user's confirmation.

**Detail only, never the only copy:** `docs/2026-12-04-PREFILL-CANCEL-DESIGN.md`, `docs/2026-12-04-PREFILL-CANCEL-RESULTS.md`.


## [x] OOMD-KILL — Vaayu SIGKILLed mid-session by systemd-oomd; shipped as a systemd service — **CLOSED 2026-12-04, all five items verified.** Verdict: the service holds. Under ~16 min of three-session MiniMax load the unit hit its own `MemoryMax=28G` and was cgroup-OOM-killed (`CONSTRAINT_MEMCG`, `oom_memcg=/system.slice/vaayu.service`, `status=9/KILL`, anon 16.75 GiB + pinned shmem 10.12 GiB = 26.95 GiB of 28 GiB), **`systemd-oomd` killed nothing, no `user.slice` process died, and `Restart=always` was serving again 12 s later.** The remaining over-commit is `SVC-REGRESSION` Bug 2's, not this row's. Full text moves to `todo-backlog.md`

**Update 2026-11-01:** the service IS installed and running (`/etc/systemd/system/vaayu.service`,
`system.slice`, `Restart=always`, caps `MemoryHigh=26G`/`MemoryMax=28G` from `/proc/meminfo`). But the
original installer did `systemctl enable --now`, so Vaayu started at boot and respawned on every manual
`kill` — a surprise for a dev box whose GPU is also used for other work. **Fixed per the user's ask:** the
installer now only writes the unit + `daemon-reload` (NO `enable`, NO auto-start); `Restart=always` is kept
and is independent of boot-start, so a hand-started daemon still respawns on a *crash* but a commanded `stop`
stays down and frees the GPU. Boot-start is a deliberate opt-in (`systemctl enable`). Changed:
`scripts/install-vaayu-service.sh` (drop `enable --now` → `daemon-reload`, header + echo rewritten) and
`documentation/remote-access.md` §1 (manual start/stop block). On this box, run `sudo systemctl disable
vaayu` once to drop the existing boot symlink (leaves the running process alive). NOT committed yet.

**Root cause (CONFIRMED, not a Vaayu code bug):** run `logs/run-2026-10-28T11-27-55Z` (MiniMax-M2.7, Tailscale, Rudra on
a Mac). After ~50 min of sustained calls, the server **vanished** mid-decode: stream #15 died with `peer closed
connection`, then every later request got an **instant (0.0–0.1 s) 502** — connection refused by the `tailscale serve`
front-end because nothing was listening on `127.0.0.1:9999` any more. Proof chain: server.log stops dead at 13:09:30Z
with NO traceback/shutdown line; `requests.jsonl` has no entry for #15+ (died mid-request); one startup (11:28:13Z),
never restarted. `dmesg`/kernel log empty — because the killer was **userspace `systemd-oomd`**, not the kernel OOM-killer.
`journalctl`: `systemd-oomd Killed .../gnome-terminal.../vte-spawn-664e….scope ... memory pressure for user@1000.service
being 54.91% > 50.00% for > 20s`, scope `Current Memory Usage: 28.3G`, `killed 10 process(es)`, `result 'oom-kill'`. Kill
time 18:40:33 IST = 13:10:33Z = **exactly 113.8 s into #15** (the client's reported failure time). Vaayu ran in a
gnome-terminal scope inside `user.slice` (oomd-managed, 50 % PSI limit); its legitimate ~28 G footprint (pinned expert
cache 9.12 G + growing KV prefix cache toward 11 G + working set + model page-cache churn) kept slice PSI over the limit
→ oomd killed the scope. NOT the kernel OOM-killer, NOT a leak, NOT transport (Tailscale held 350–674 s streams fine),
NOT batching (server is N=1).

**Fix (ops/deploy, no engine code — correct for this bug class):** `scripts/install-vaayu-service.sh [--headless|--gui]`
installs `vaayu.service` into `system.slice` (OUT of oomd's `user.slice` watch), own cgroup, `Restart=always`,
`OOMScoreAdjust=-200`, `TimeoutStartSec=600`. Memory caps `MemoryHigh`/`MemoryMax` **derived from `/proc/meminfo`** (§5,
no hardcoded box numbers): `--headless` reserves 3 G for the OS, `--gui` reserves 6 G for a live desktop/rustdesk. A
runaway now OOM-kills only Vaayu's cgroup (never the desktop) and auto-restarts. Documented in
`documentation/remote-access.md` (§1 "Recommended: run Vaayu as a systemd service").

**§8 reachability:** this is a deployment knob, not a server param — it reaches the operator via the installer + runbook,
not `config.py`. **§9:** no Rust change, no PyPI release needed.

**What's left to call this DONE (per §4 — verify, don't assert):**
1. [x] Installer run on the box — service installed, loaded, ran (pid 21806 serving on 9999, VRAM fine).
2. [x] Verified: `systemctl status` active, listening on 9999, `system.slice` (out of oomd's `user.slice` watch).
3. [x] **Reproduce the failure condition — DONE 2026-12-04, BOTH halves verified** (sheet
   `docs/2026-12-04-ONE-RUN-RUNBOOK.md`, driver `docs/2026-12-04-sustained-load-driver.py` because Rudra was
   down, results `docs/2026-12-04-sustained-run-RESULTS.md`; run folders `logs/run-2026-12-04T08-38-15Z` died,
   `…T09-04-48Z` is the restart). (a) **`systemd-oomd` killed NOTHING** — no entry for the window, and the kill
   that did occur was `CONSTRAINT_MEMCG` with `oom_memcg=/system.slice/vaayu.service`, so the desktop session,
   the terminal and every other process survived. That is what moving into `system.slice` was for, now
   demonstrated rather than argued. (b) **the cap WAS hit and `Restart=always` recovered**: kill 14:34:36 IST
   (`code=killed, status=9/KILL`, `Failed with result 'oom-kill'`), restart scheduled 14:34:43 (counter 1), new
   server process 14:34:48 — **12 s total outage**. Kernel at the kill: `anon-rss` 16.75 GiB + `shmem-rss`
   10.12 GiB + `file-rss` 80 MiB = **26.95 GiB against the 28 GiB cap**, `total-vm` 154 GiB (the mmapped
   135 GB checkpoint, not a leak). **The cgroup OOM itself is NOT this row's bug — it is `SVC-REGRESSION`
   Bug 2, which this same run falsifies; this row only ever claimed oomd containment + recovery.**
4. [x] `sudo systemctl disable vaayu` — DONE (user ran it 2026-11-02); `systemctl status` reads `disabled`.
5. [x] Committed as `296cecd` ("fix(deploy): make vaayu.service manual-start, not boot-start") — this row was stale.

**Durable follow-up (separate, optional):** 31 G box is undersized for 144 G MiniMax streaming + a desktop. Cut footprint
(`prefix_sessions` 3→1–2, `ram_cache_budget`) or serve Qwen3-Next-80B int4 / gpt-oss-20b → pressure never builds, fits
with the desktop. This removes the cause; the service only makes it survivable.

---

## ARCHIVE — rows closed 2026-12-02 (moved from `todo.md`)

### Done sub-items removed from live rows 2026-12-02 (at the USER's request)

**The USER asked for the done tasks to be cleared out of `todo.md` on 2026-12-02. Completed sub-items of rows that are still IN PROGRESS were archived here rather than deleted, because `todo.md` and this file are the only durable record (CLAUDE.md §7 — `docs/` is gitignored). Two `[x]` items were NOT removed and are still in `todo.md`, rewritten as plain notes because they are not finished work: RUDRA-CTX-COMPACTION's `S_max` measurement, which that row's whole premise rests on, and SVC-REGRESSION's `OOMD-KILL`-unblocking note, which carries the live next action plus the USER's standing 2026-11-02 rejection of "serve a smaller model".**

#### From `[~] SVC-REGRESSION` — Bug 1, and the two sub-fixes nested under it

- [x] **Bug 1 — GPU-not-exclusive crash-restart LOOP — FIXED and VERIFIED ON-DEVICE 2026-11-02 (both arms).**
  Results: `docs/2026-11-02-SVC-REGRESSION-bug1-exclusive-gpu-wait-RESULTS.md`.
  **On-device (unit reinstalled clean, 41 lines, `systemd-analyze verify` silent):** **Arm A** — 1.5 GiB holder
  (pid 304923), `systemctl start` ⇒ `the GPU is not exclusive yet -- waiting up to 120s`, held ~63 s, holder killed
  ⇒ `the GPU is exclusive now -- loading` ⇒ `loaded in 17.6s`, Uvicorn on 9999. Pre-fix this exited instantly and
  respawned forever. **Arm B** — holder left in place: started 14:07:52, refused 14:09:57 (**125 s** = 120 s wait +
  ~5 s import), exit-3 count 2547 → **2548 exactly**, `Scheduled restart` count **0**, unit `failed` with
  `NRestarts=0 ExecMainStatus=3`. The refusal named the holder + its `kill` line, and listed rustdesk (0.14 GiB) as
  below-threshold NON-blocking ⇒ the B11 narrowing verified on device as well.
  Root cause re-measured here, not inherited: **2547** `status=3` exits, max restart counter **1404**, only **8**
  successful startups, Nov 01 11:56:50 → Nov 02 11:32:59 ⇒ ~6.5 h endpoint-down. `_check_gpu_is_exclusive`
  (`app.py`) gave a *permanent* verdict to a *transient* condition (the holder was a prior Vaayu still releasing)
  and `Restart=always`+`RestartSec=5` turned it into a ~9 s respawn loop. Explains report Surfaces B (0 bytes) +
  C (instant 502) — Vaayu was simply DOWN. **Built:** (1a) `_wait_for_exclusive_gpu` polls `gpu_audit.audit()`
  every 2 s, prints on entry + on clear, refuses only on expiry with a FRESH report; (1b) knob
  `EXCLUSIVE_GPU_WAIT_S=120` in `config.py` + `ServerConfig.exclusive_gpu_wait_s` + `__main__.py` + `server/README.md`
  (0 = old refuse-immediately contract; 120 < `TimeoutStartSec=600`); (1c) `RestartPreventExitStatus=3` in
  `scripts/install-vaayu-service.sh` — **`Restart=always` KEPT**, only exit 3 carved out. 1d (guard above
  `new_run_dir`) deliberately NOT bundled. **Evidence:** `tests/test_exclusive_gpu_wait.py` 7/7 (RED→GREEN, audit +
  `time.sleep` monkeypatched) + `test_exclusive_gpu_wait_s_reaches_the_server_config` (§8 plumbing, real `main()`);
  affected suites 152 passed; full suite **`1 failed, 4131 passed, 92 skipped`** (389 s, FOREGROUND) — the 1 failure
  is the pre-existing `config_local MAX_BATCH_SIZE=3` artifact, PROVEN (`config.py:195`=1, `config_local.py:12`=3).
  No Rust (§9: no PyPI). **KEEP the guard** — warn-and-load costs up to 13× token rate. **Left:**
  `sudo bash scripts/install-vaayu-service.sh --headless` (rewrites unit, no start/enable), then the on-device
  repro — hold VRAM with a hand-started Vaayu, `systemctl start vaayu` ⇒ expect ONE wait then at most ONE exit into
  `failed`, never a loop. **COMMITTED `4ec9c01`** + ledger `ced6990` + installer fix `b1d9ef8`, all on `main`.
  - [x] **the installer executed its own unit comments — FIXED `b1d9ef8`, same day.** The unit is written by an
    UNQUOTED heredoc (it must expand `$RUN_USER`/`$REPO_DIR`/`$HIGH_GB`), so backticks in `4ec9c01`'s
    `RestartPreventExitStatus` comment RAN: `line 72: failed: command not found`, and `systemctl status`'s output —
    260 lines of the box's process tree — was written into the unit (34 → **296 lines**). It failed QUIETLY: systemd
    logs `Missing '=', ignoring line` and all 20 real directives still took effect. Fix = double quotes, plus
    `test_the_installed_unit_body_has_no_shell_substitutions` (no backtick, no `$(` in the heredoc body). Re-render:
    41 lines, 20 directives. **Anyone who installed between `4ec9c01` and `b1d9ef8` must re-run the installer.**
  - [x] **the wait message did not reach the operator LIVE — FIXED `a1fc96a`.** Root cause is NOT "a missing flush"
    loosely: `capture_stdio` replaces **fd 1 with a pipe** (`logs.py:400-404` `dup2`), and Python **block-buffers**
    stdout when it is not a tty — so the guard printed, slept 63 s, and the bytes left the process only once the
    load's own output filled the 8 KB buffer. Hence two identical LATE timestamps and a silent `journalctl -f`
    during the pause: the text was never late to be WRITTEN, only late to LEAVE. A milder form of the invisibility
    Bug 1 was about. Fix = `flush=True` on the three time-sensitive prints (wait entry, wait cleared, refusal — the
    last also for ordering, since uvicorn prints a traceback right behind it). **Evidence:**
    `test_the_wait_message_is_flushed_before_the_wait_begins` records write/flush/sleep ORDER through a fake stdout
    and asserts a flush precedes the first sleep — the operator-visible property, not a keyword; RED beforehand as
    `[write, sleep, sleep, write]`, no flush at all. `test_exclusive_gpu_wait.py` + `test_gpu_audit.py` = **36
    passed**; full suite then confirmed green — see the floor below. §8: no
    knob, reaches the operator on every boot that waits. The service running on 2026-11-02 predates it — the fix
    lands on its next restart.
  - [ ] **NOT fixed, deliberately its own item: every OTHER print on the load path is still block-buffered** through
    the same pipe, so a whole cold load arrives in one burst (observed 2026-11-02: every `[Vaayu-MoE] patched…` line
    stamped 14:01:42). The class fix is one line in `capture_stdio` — make the captured stdout line-buffered
    (`reconfigure(line_buffering=True)` after the `dup2`) — but it touches ALL output, so it was not folded into a
    three-line guard change. Cost of leaving it: an operator watching a ~2 min cold load sees nothing, then a wall
    of text, and any future boot-time pause is invisible again. Needs its own before/after check on a real load
    (and a thought about `\r` progress frames, which line buffering does not flush).

---


**CLOSED 2026-12-02: `[bug]` HOST-RAM-CEILING, root-caused 2026-11-24, fixed by option (i) and priced by
Task 4's mirrored ABBA block on 2026-12-02. The user ACCEPTED the park cost the same day, which is what let
it close. The one-line verdict with every headline number is in `todo.md`; everything below is the row as it
stood at closure — its 8 tasks, both A/Bs, every correction it issued to its own earlier text, and the five
minor items parked here with it (Task 5's three test-coverage gaps, Task 8's M8, and Task 8's
"swallow the store failure AND announce it"). Re-open any of them by moving it back to `todo.md`.**

---

## [bug] HOST-RAM-CEILING — **ROOT-CAUSED 2026-11-24 by a mirrored A/B: UNCOMPRESSED pooled prefix entries are PINNED (shmem), so the pool is unreclaimable and walks the cgroup into a SIGKILL. `PREFIX_COMPRESS=9` moves it to ANON and survives.** Fix shape is now a code decision, not an investigation

**BUILD DOC (self-contained, build it cold):** `docs/superpowers/specs/2026-11-25-D1-host-ram-ceiling-design.md` — **D1 of 8, START HERE.** Fix shape **DECIDED 2026-11-25**: option (i), unpin the park (`vaayu_base.py:2043` + `:2029`, the only two `pin_memory()` sites in the path), then MEASURE the prefix-HIT restore cost; the bounded pinned staging ring is a contingency with a >5 % trigger, not pre-built work. Option (iii) (budget the pool against the cap) rides along as a lower-priority second belt. Honest correction to this row's own text: (i) costs no OUTPUT BITS, but it does trade pinned H2D for pageable H2D on every HIT restore (~3.3 GiB at a 13,926-token chain) — unmeasured, hence measure-then-decide.

**THE A/B (both arms: flash, `MAX_SEQ_LEN=32768`, `prefix_sessions=3`, GPU free 12.47 GiB at load,
reserve 8.56 / pinning 4.22 / tier 3.28 — identical plans; same 4-request warm-up, then the same
21,551-token distinct sessions; cgroup sampled at 1 Hz):**

| arm | sessions served | peak `memory.current` | `shmem` | `anon` | PSI some avg10 | outcome |
|---|---|---|---|---|---|---|
| `PREFIX_COMPRESS=9` | **6** | 27.54 GB | **11.94 FLAT** | 3.39 -> 15.43 | **0.72** | survived, 2.5 GB margin, 1.42 GB swapped |
| `PREFIX_COMPRESS=None` | **2** | **30.06 GB = `memory.max` exactly** | 11.94 -> **29.90** | 2.26 -> **0.02** | 0.00 until ~5 s before death, max 2.31 | **OOM-KILLED mid-request** (`Failed with result 'oom-kill'`); the client got `RemoteDisconnected` after 254 s |

**The mechanism, read straight off the trajectory.** Uncompressed, the pool parks the live cache's
PINNED host tensors, so `shmem` climbs 22.34 -> 23.22 -> 25.30 -> 26.95 -> 27.92 -> 28.60 -> 29.13 ->
29.87 GB while **`anon` collapses 2.31 -> 1.96 -> 1.43 -> 0.89 -> 0.05 -> 0.02** — the kernel reclaims
the process's OWN working memory because pinned pages cannot be reclaimed — then `memory.current` pins
at the cap and the cgroup kills it. Compressed, the packed container is an ordinary anon tensor:
`shmem` never moves, the pool is swappable, and the failure mode becomes slowdown instead of death.

**This is the root cause of the two OOM kills Rudra hit on 2026-11-24** (06:39:43 and 08:13:35 UTC,
matched to their 502s within 3-4 s): every Rudra run that day ran with `PREFIX_COMPRESS` OFF, since
it was first set at 12:02 UTC.

**CORRECTION to this row's earlier text:** it said "88 % of the cgroup is pinned — the expert arena
PLUS the prefix pool". Half wrong. The arena is the 11.94 GB of `shmem`; the pool is pinned ONLY when
uncompressed. Under 9-bit packing the pool is anon, and the measured entry is 2.94 GB per 21,551
tokens = 136 KB/token = **0.55x** raw (the code's remedy text says ~0.61x, so slightly better).

**OPTION B IS REFUTED, twice.** systemd's `MEMORY_PRESSURE_WATCH` cannot drive a shed: PSI stayed
**0.00** through the entire compressed climb 15.4 -> 24.2 GB, and in the killed arm it first exceeded
1.0 **two seconds** before the peak and never passed 2.31. There is no usable warning window for
unreclaimable memory. Do not build a pressure-triggered cache shed.



**Evidence (journal, this box).** `Nov 24 12:09:43 IST` and `13:43:35 IST`: `Main process exited,
code=killed, status=9/KILL` + `Failed with result 'oom-kill'`, `28.0G memory peak, 2.5G swap peak`
against `MemoryMax=28G` (`memory.max` = 30,064,771,072 B). Each kill is the birth of the next run
folder: 06:39:43 UTC -> `run-2026-11-24T06-39-53Z`, 08:13:35 UTC -> `run-2026-11-24T08-13-45Z`.
A deliberate SIGKILL reports `result 'signal'`, so the journal separates Vaayu-side maintenance
from these.

**Every run ends with one request that started and never completed** (POSTs in `server.log` vs rows
in `requests.jsonl`): 03-22 **45/44**, 06-39 **29/28**, 08-13 **27/26**. 03-22's orphan
(`ff20cbb4bfa5-clarify`) was still printing token summaries at 06:37:29 and was killed at 06:39:43.
**So `requests.jsonl` cannot evidence stability: it records only COMPLETED requests.** The
"42/42, zero errors, no crash" claim in the Rudra handoff was survivorship bias, now corrected there.

**What fills the cap (measured warm, `memory.stat`):** `anon` 2.73 GB, **`shmem` 21.30 GB**
(`file_mapped` 21.35, the same pages), `slab` 0.05, `memory.current` 24.21 GB of 30.06 GB.
**88 % is pinned, unreclaimable** — the expert RAM arena plus the prefix pool. Steady-state promise
on the run that died: arena 9.1 + pool 12.9 + anon 2.7 + the flat 3.5 GiB
`_PREFIX_CACHE_RAM_RESERVE` = **28.5 GB against 30.06 GB**, i.e. ~1.5 GB for everything unbudgeted
(CUDA host allocs, io_uring buffer pool, request staging, tokenizer, logging).

**THE TOTAL IS INVARIANT TO EVERY KNOB.** Five boots, 2026-11-24: sdpa@8192 16.16+6.21=**22.37**;
flash@8192 16.23+6.19=**22.42**; sdpa@16384 9.92+12.47=**22.39**; flash@16384 9.99+12.21=**22.20**;
flash@32768 9.12+13.09=**22.21** (expert arena GB + prefix pool GB). `max_seq_len` and
`PREFIX_SESSIONS` only move the SPLIT — config.py says it outright ("only the product
`sessions x max_seq_len` is visible downstream"). **So no config change can fix this; only code can.**

**Two defects behind it:**
- `vaayu_base.py:3667` — `prefix_budget = effective_available_bytes() - 3.5 GiB`, i.e. the cgroup-aware
  basis minus a flat constant. **CORRECTED 2026-11-25:** this bullet used to say the budget "never got"
  `safetensor_model_persister.py:303`'s treatment of subtracting the expert arena explicitly. **It must not
  get it** — that site runs at load START, before the arena is pinned, while this one runs at load END,
  after (`vaayu_base.py:383`, `:759`), so the arena is already charged in `memory.current` and already out
  of `effective_available_bytes()`. Subtracting it twice double-counts ~12 GB: the §2.3 pinned-arena trap
  the shipped 2026-11-22 cgroup-budgeter design prices at ~9 GB. The genuine hole is the flat 3.5 GiB
  reserve against ~1.5 GB of real margin, and the keep-one-entry floor below, which ignores the budget
  outright. D1's Task 5 is re-scoped accordingly (warn when budget < one full-length entry).
- **No feedback anywhere.** All four `effective_available_bytes()` call sites run at LOAD time
  (`vaayu_base.py:2996,3065,3196,3667`, `safetensor_model_persister.py:303`); nothing re-reads memory
  during a run. systemd hands the process `MEMORY_PRESSURE_WATCH` + `MEMORY_PRESSURE_WRITE` (PSI) and
  **Vaayu opens neither**. `memory.high` is `max` (dropped 2026-11-19: throttling starved the event
  loop), so there is nothing between "fine" and SIGKILL.

**Coupling that gates Rudra (in the handoff as §11.3).** The pool keeps one entry regardless of budget
(`while current_bytes > budget and len(pool) > 1`), so its floor is ONE full-length entry: 3.3 GiB at a
13,926-token chain (Rudra's 16 k window x 0.85) but **6.6 GiB at 27,853** (after Rudra reads the new
32,768 ceiling). That doubles the floor into the 1.5 GB margin. **The live flash+32768 pin is safe only
while Rudra's own window stays 16 k** — Vaayu's ceiling does not lengthen chains, Rudra's trigger does.

**§8 (CLAUDE.md, stated explicitly — the row shipped without it until 2026-11-25): NO KNOB.** Where the
pool parks (anon vs pinned), whether a failed store 500s an answered request, and whether the park stages
on the GPU are all **correctness, not policy** — nobody should be able to configure the fatal shape back
on. `PREFIX_COMPRESS` stays the capacity lever and is unchanged by this row. **Plumbed and reachable
today at N=1:** every store goes through `_persist_and_store`, reached from all three generate paths
(`vaayu_base.py:6790`, `:7104`, `:7257`) under `engine.py`'s one-request-at-a-time `slot()`, on every
turn that stores a prefix — dense included, where `use_prompt_lookup="auto"` resolves True so the
speculative path is the one every dense load takes. Nothing here is banked.

**Tasks**
- [x] **Step 0 DONE 2026-11-24** — the A/B above. Driver and 1 Hz cgroup samples in the session
      scratchpad (`v0_repro.py`, `v0_mem.csv`, `v0_mem_uncomp2.csv`). No engine code was touched.
- [x] **Option B refuted** by the PSI columns (see above). Option C turns out to be what
      `PREFIX_COMPRESS=9` already does, by accident rather than by design.
- [x] **Task 1 (suite floor) DONE 2026-11-25:** `4292 passed, 92 skipped, 0 failed`, 426.13 s, 4384 collected
      — see the floor paragraph at the top of this file. Also corrected in the D1 doc: its §0 floor was the
      2026-11-09 one (25 tests stale), §3 claimed "no swap configured" against an 8 GiB `/swap.img` that its
      own A/B table shows swapping 1.42 GB, and §4 said "7 call sites, all at load time" for
      `effective_available_bytes()` when there are 6, one of them telemetry (`server/envinfo.py:278`) — this
      row's own "all four" also lists five.
- [x] **FIXED 2026-11-25 by `cbb1bf4` (Task 2a, same commit as the unpin) — found while checking D1's
      Task 2 premise: `_move_recurrent_state` (`vaayu_base.py:2017-2029`) parked recurrent state with an
      ASYNC D2H.** The CPU direction is now `non_blocking=False`; re-verified on device 2026-11-25 by
      `tests/test_fused_exl3_gate.py` on Qwen3.6-35B-A3B EXL3 (`FUSED_EXL3_CKPT=`, 3/3, ppl 5.98, 28.2 s),
      the only checkpoint on disk that reaches it. Original text: It passes
      `non_blocking=True` for both directions, so the park is a CUDA→pageable-host async copy and the
      following `.pin_memory()` is a CPU→CPU copy that does not synchronize the stream. The KV path beside
      it is already blocking. Today's pin narrows the window; D1's unpin removes it, so the CPU direction
      must become `non_blocking=False` **in the same commit** (D1 doc Task 2a). Unreachable on MiniMax (no
      recurrent layers) — reachable on **Qwen3.6-35B-A3B EXL3** (on disk, gated-delta). The existing
      round-trip test `test_hybrid_attention_cache.py:505` is CPU-only and cannot catch it; the guard needs
      CUDA tensors with queued GPU work. Same class as DeepSeek's documented 220M/220M-wrong measurement
      (`model_code/deepseek_v4/modeling_deepseek_v4.py:952`).
- [x] **DECIDED + BUILT 2026-11-25 — option (i).** The park is unpinned (`cbb1bf4`), PROVED on device:
      `prefix_compress=null`, `shmem` FLAT at 11.94 GB (min == max after load), the one parked entry
      landed in `anon` (2.96 -> 9.28 GB, one step then flat), peak `memory.current` 22.11 GB against the
      30.06 GB cap, swap 0, PSI some avg10 max 0.00, no kill of any kind. Option (iii) survives as Task 5's
      second belt. Original argument kept below for the record.
- [x] ~~**DECIDE THE FIX SHAPE — this is the open question now.**~~ `PREFIX_COMPRESS=9` is today holding
      the box up from a MACHINE-LOCAL config line (`config_local.py`, gitignored), which is exactly
      CLAUDE.md section 8's "banked, not shipped": any other user on 32 GB of RAM hits the same SIGKILL with
      Vaayu's defaults, because `config.py` ships `PREFIX_COMPRESS = None`. Candidate shapes:
      (i) make the pool's container anon REGARDLESS of compression — the real defect is that pooling
      pins, and packing only hides it; (ii) derive a default `prefix_compress` when the pool budget
      exceeds what the cgroup cap can hold pinned; (iii) budget the pool against the CAP minus the
      arena minus a derived reserve (the old option A), which is still right as a second belt.
      **(i) is the honest fix and does not cost the 0.7 s/hit or any output bits; (ii) is the cheap
      one.** Not model-specific: derive it (section 5).
- [x] **Task 2 DONE 2026-11-25 (`cbb1bf4`)** — park unpinned. Both `pin_memory()` sites gone plus a THIRD
      the brief's grep missed: `windowed_kv.py:315` allocated with `pin_memory=pin`, so `pin_memory()` with
      parens never matched it (**line corrected 2026-11-27: this row said `:186`, which is not the site;
      `git show cbb1bf4^:vaayu/windowed_kv.py | grep -n pin` puts it at 315**). Task 2a landed in the same commit and is load-bearing, not hygiene: verified
      on this box (torch 2.11.0+cu130) that `.to('cpu', non_blocking=True).is_pinned()` is **True** — an
      async D2H ALLOCATES A PINNED DESTINATION, so dropping `.pin_memory()` alone would have left recurrent
      state pinned anyway. Suite `4294 passed, 92 skipped, 0 failed`, 4386 collected.
- [x] **Task 6 DONE 2026-11-25** — `DEFAULT_STREAM = False` removed from the gitignored `config_local.py`;
      a request that OMITS `stream` now returns `text/event-stream`, with `ttft_s` populated (11.47) and a
      `wire` block. `ttft_s` is recorded only on the streaming path (`server/engine.py:757-978`), so this
      unblocks every later TTFT measurement on this row.
- [x] **Task 3 ATTEMPT 2 ACCEPTED 2026-11-27 — 10 of 10 sessions served at `PREFIX_COMPRESS=None`** (bar was
      >= 6; unblocked by D2's closure the same day). Run folder `logs/run-2026-11-27T11-32-46Z`; artifacts
      (`d1-a.csv`, `d1-a.json`, `preflight.json`, `driver.log`, and `task3-attempt2-RESULTS.md`) in
      `docs/superpowers/specs/2026-11-25-D1-artifacts/` (`prompts-a.json`, 555 KB of filler, deliberately
      not kept). Cell: `flash_attention_2`, `MAX_SEQ_LEN=32768`, `PREFIX_COMPRESS=None`, `PREFIX_SESSIONS=3`,
      MiniMax-M2.7 EXL3, under `systemd-run --user --scope -p MemoryMax=28G` (`memory.max` 30,064,771,072).
      4 warm-ups + 10 x 21,550-token distinct sessions, all status 200, `finish: length`, no error.
      **Measured:** `shmem` 6.46 GB at t+19 s, then FLAT from t+20 s — spread 4,096 B (one page), never drops,
      minimum 11,941,183,488 B (the expert arena alone). Peak `memory.current` **25,846,784,000 B (25.85 GB)**
      at t+406 s against the 30.06 GB cap = **4.2 GB of margin**. Swap peak 0.87 GB; PSI some avg10 max 0.36.
      **Zero** cgroup `oom-kill` and zero `oomd` in BOTH the user and system journals; zero `OutOfMemory`,
      `VramPlan` or `Traceback` in `server.log`. Parked entry measures **+5.515 GB** of `anon` at `d1-a-0`
      (per-request `memory.stat`), agreeing with the planner's **5.48 GB** entry figure; `anon` then settles
      6.96-7.05 GB through session 9. This boot's plan: reserve 8.56 GiB, pinning 4.01, expert ceiling 5.95,
      prefix budget 10.80 GB, elastic tier OFF (decode graphs installed); the page cache could not be evicted
      (no root), so the budget is this boot's, not a constant. One `[Vaayu-Prefix] WARNING: prefix pool over
      capacity`, at `d1-a-1`'s store. Reference for comparison (NOT arms this supersedes; different budgets and plans), the 2026-11-24 arms: `PREFIX_COMPRESS=9`
      served 6, peak 27.54 GB, survived; `PREFIX_COMPRESS=None` pinned served **2**, peak 30.06 GB = the cap
      exactly, `shmem` -> 29.90, `anon` -> 0.02, OOM-KILLED. Approach B (16 k fallback) was SKIPPED by its own
      gate: it fires only on a VRAM stop and there was none.
      **What this does NOT prove (carry these forward):** (1) the `prefix_hit: true` rows do NOT void the arm —
      the match is 39-41 tokens of 21,550 (0.19 %), the shared chat-template header, not reuse; the server
      prefilled 21,509 new positions and the +5.515 GB step proves a full-length entry was parked.
      (2) **Growth past ONE resident entry is NOT proved.** Budget 10.80 GB against a 5.48 GB entry means the
      pool holds one, and the over-capacity WARNING fired at `d1-a-1`; what IS demonstrated is ten
      single-entry store -> evict -> store cycles at 32 k with `shmem` flat. This arm is NOT a like-for-like
      improvement on the packed arm — budgets and plans differ. (3) **The per-entry byte question is widened,
      not closed:** +8.32 GB pinned, +6.32 unpinned at 1 Hz, +5.51 unpinned per-request. The per-request /
      planner agreement is consistent with the 1 Hz figures having been sampling artefacts but does not
      establish it; the ~2.8 GB gap stays unexplained. **Task 5 must size its floor warning off the planner's
      entry figure, not off a cgroup delta.** (4) **HIT-restore cost is UNMEASURED** — all ten sessions were
      cold stores; that is Task 4, still open.
      Earlier, attempt 1: the host-RAM claim was PROVED but the `>= 6` bar was not reachable (1 of 10 served;
      a reproduction served 0 of 3) because VRAM, not host RAM, stopped it — see `[bug]` PREFIX-PARK-DEVICE-ALLOC
      and the D2 row. Plan: `docs/superpowers/plans/2026-11-27-D1-task3-attempt2-host-ram-ab.md`.
      **§8 (shipped vs banked): SHIPPED, not banked.** The unpin (`cbb1bf4`) is on `main`, so `config.py`'s default
      `PREFIX_COMPRESS = None` is now safe at the measured shape. This box's gitignored `config_local.py` still sets
      `PREFIX_COMPRESS = 9`, now a CAPACITY choice the box keeps by choice, no longer needed to survive; left unchanged.
      **This row stays OPEN:** Task 4 (prefix-HIT restore pricing, ABBA) and Task 5 (the load-time budget
      warning) remain, plus the open bullets below.
- [x] **Task 5 — load-time prefix-budget floor WARNING — DONE 2026-11-27 (`82eabf2`, branch
      `d1-task5-floor-warning`). FIRED ON DEVICE on the dense 70B load**, which is the first time the engine
      says this at load instead of after a request: `prefix cache budget 1.76 GB is below ONE full-length
      entry (2.68 GB)` (free RAM 5.52 - 3.76 reserve; the 70B's own pinned arena is why only 5.52 GB is left).
      Entry derived, never hardcoded: `pooled_kv_bytes_per_token() * max_seq_len` = 80 x 2 x 8 x 128 x 2 =
      327,680 B/token x 8192 = 2.684 GB. Silent on dense 1B (entry 2.15 GB vs a 21.80 GB budget), correctly.
      `prefix_floor_warning()` in `vaayu_base.py`, called in the `else` of the existing `budget == 0` check so
      the two can never both fire; WARNS, never refuses (CLAUDE.md §5 — since the park was unpinned an
      over-floor pool swaps instead of dying). 9 new tests over two SYNTHETIC geometries
      (`tests/test_prefix_floor_warning.py`); suite **4403 passed, 92 skipped, 0 failed** (4495 collected =
      4486 + 9). Gates at this commit: dense 1B 6/6 (5.87 s), dense 70B 6/6 (90.66 s), fused-EXL3 3/3
      (24.67 s) — the prefix pool is shared infra, so all three were required.
      **§8: NO KNOB** — visibility, not policy; reachable through the server's only load path, PROVED on
      device by both gate loads printing the line. NOT banked.
      **The ~12 GB arena double-count was NOT built** (the re-scope's whole point): `compute_prefix_cache_budget`
      and its call site are untouched, and the 1B load shows the budget is still exactly free − reserve
      (25.55 − 3.76 = 21.80). Reviewed: spec PASS, quality APPROVED, 0 Critical, 0 Important, 3 Minor.
      - [ ] **[minor] The arena regression guard does not cover the CALL SITE** (`tests/test_prefix_floor_warning.py`
            pins `compute_prefix_cache_budget(free) == free − reserve`, which catches a subtraction INSIDE that
            function but not one added at `vaayu_base.py:3841`, where the original plan put the risk). Mitigated
            by on-device evidence, not by a test. Fix when something next touches that site.
      - [ ] **[minor] The `__init__` call site has no unit test** — not cheaply testable (it needs a loaded
            model, and a fake would only test the fake; extracting the block is a refactor this task must not
            do). Closed in practice by the two gate loads above, which exercised both the firing and the
            silent path on real models.
      - [ ] **[minor] The entry size omits recurrent-state bytes on hybrid models, and an unset `max_seq_len`
            yields entry 0 so nothing warns.** Both UNDERSTATE the entry, so the warning can never fire
            spuriously — it can only stay silent when it should speak.
      **Deviation from the brief, reviewed and ruled MORE CORRECT:** the entry is sized with
      `pooled_kv_bytes_per_token()` rather than `geo_from_model`, because `geo_from_model` nets out the
      windowed-layer discount and so leaves windowed layers uncharged, while a POOLED entry is stored at full
      length (`vaayu_base.py:3381` already relies on this helper). Identical on non-windowed models; the
      brief's path would have understated the entry on a windowed model like gpt-oss.
      **Lead on the row's open ~2.8 GB gap, NOT a closure:** the derived full-length entry at
      `max_seq_len=32768` is **8.32 GB**, exactly Attempt 1's "unexplained" PINNED delta, and 5.48 GB is the
      SAME formula at 21,550 tokens (the compacted length). So the pinned park may have charged CAPACITY
      length where the compacted park charges USED length. Still live as a rival explanation: the pre-fix code
      did compact, so a transient double-allocation (`contiguous()` copy + `pin_memory()` copy) caught by the
      1 Hz sampler fits the same numbers. Do not close the open item on this.
      **MECHANISM MEASURED 2026-12-02 by Task 4, and it is a THIRD explanation — item KEPT OPEN at the user's
      call, ready to close on their word.** The pinned host allocator rounds every allocation up to the NEXT
      POWER OF TWO: an isolated probe (no checkpoint) shows a pinned `torch.empty` of 28,497,920 B consuming
      **33,554,432 B** of `RssShmem`, reproducible at 1/2/3/4 allocations, with a pageable control at 0; and
      `124 tensors x 33,554,432 = 4,160,749,568` is the per-entry `d_shmem` Task 4's pinned arm shows, to the
      byte, on 7 of 8 parks (124 = 62 MiniMax layers x `key_cache`/`value_cache`, derived from `config.json`;
      2,048 B per token per layer-tensor = 8 kv-heads x 128 x 2 B bf16).
      **Both named rivals are now refuted.** (a) "transient double allocation": the delta is persistent,
      byte-exact and read from per-request `memory.stat` AFTER the request completed, not from a 1 Hz sample.
      (b) "capacity length": refuted by a SHORT entry. `next_pow2(used)` only coincides with capacity-length
      while `capacity/2 < used < capacity` — so the warm 1,500-token park separates them 8x, and it lands on
      pow2: `pin` pos 1 steps `shmem` by **520,093,696 B = 124 x next_pow2(1,515 x 2,048)** at t+55 s (pos 4
      shows the same total split across two samples) against the 4,160,749,568 B capacity predicts for ANY
      entry. **No non-power-of-2 `MAX_SEQ_LEN` arm is needed** — an earlier note of mine said one was; wrong.
      **Two consequences that make this row WORSE, not just explained:** (1) at `used == capacity` the roundup
      goes to the next bucket, so a FULL-WINDOW pinned entry charges **2x capacity** — `124 x 2^26` = 7.750
      GiB at `max_seq_len=16384`. (2) `pin` `shmem` is MONOTONE across all three sessions even though
      `PREFIX_SESSIONS=3` forced an eviction: torch's caching host allocator never returns freed pinned
      blocks, so the high-water mark is permanent for the process. Same class as repo memory
      `misplaced_feature_audit` F0 (pow2 pinned-alloc waste), at a different site. The 32 k arithmetic
      (`124 x next_pow2(42.09 MiB)` = 8.32 GB vs used-length 5.48 GB) closes the gap but is arithmetic on a
      pre-fix run; both MEASURED confirmations are at 16 k.
- [x] **Task 4 — DONE 2026-12-02. Mirrored ABBA block re-run after the blocker closed; 4 boots, 28/28 rows
      served. THE 5 % TRIGGER DOES NOT FIRE ON THE BAR AS WRITTEN (HIT TTFT), BUT THE COST LANDED OUTSIDE
      TTFT AND CLEARS 5 % ON HIT WALL TIME. The staging ring was NOT built and NOT designed — that call is
      the user's.** Cell: MiniMax-M2.7 EXL3, `flash_attention_2`, `MAX_SEQ_LEN=16384`, `PREFIX_COMPRESS=None`,
      `PREFIX_SESSIONS=3`, `systemd-run --user --scope -p MemoryMax=28G`, FOREGROUND, `pin, nopin, nopin, pin`,
      1 warm 1.5k + 3 two-turn sessions per boot. Arms differ by ONE line — `pin_memory=True` on
      `_compact_to_cpu`'s `out is None` allocation (`vaayu_base.py:2181`); both allocate zero device bytes, so
      host pinning is the only variable. Premise proven per row: all 12 turn-2 rows `prefix_match_tokens`
      13,915 of `prompt_tokens` 13,940, `tokens: 16`, `finish: "length"`, no error row.
      **The numbers, all from `requests.jsonl`:** HIT `ttft_s` pin **6.9959** vs nopin **7.0658** = **+1.00 %**
      (discard rule, n=4/arm), **+1.31 %** on all 12 rows — ARMS OVERLAP (pin's 7.159 exceeds every nopin
      value). The honest unit is the boot (2 per arm), so carry **+1.3 % with 95 % CI [-1.60 %, +4.22 %]**, not
      a bare point estimate; every defensible upper bound is under 5 %. Control, cold turn-1 `ttft_s` (the park
      happens after, so pinning cannot touch it): +0.46 %. Box drift across positions was +5.63 % on that
      control — LARGER than the bar — which is why mirroring was mandatory; `A,A,B,B` would have handed `pin`
      a win by construction.
      **WHERE THE COST ACTUALLY IS, and the reason this row does not simply close:** decomposed on the
      server's own `wire.last_chunk_s`, the components summing back to `wall_s` exactly — `ttft_s` +1.31 %
      (overlap), token streaming `-0.37 %` (overlap, decode counters identical to within 0.7 %: expert bytes
      +0.016 %, misses +0.06 %, stall +0.69 %), and the **post-stream tail `wall_s - last_chunk_s` pin
      0.1985 s vs nopin 1.0026 s = +405 %, FULLY SEPARATED 12/12 rows.** HIT `wall_s` is **+5.25 %** (kept) /
      **+5.79 %** (all), also fully separated. That tail is the end-of-request **park**:
      `_persist_and_store` -> `pc.store` -> `cache.to_cpu()` runs after `streamer.end()` and inside `wall`,
      with `enable_kv_persist: false` so nothing else substantial is there. Implied D2H ~17.8 GB/s pinned vs
      ~3.5 GB/s pageable on a 3.297 GiB entry. The pressure rival runs the WRONG WAY (`pin` peaked higher,
      26.06 vs 24.85 GiB, and was the only arm to swap). **NOT instrumented: the inside of `pc.store`; the
      residual ~0.20 s of the `pin` tail is unattributed.** The trigger was written from a hypothesis about
      the RESTORE (H2D, inside TTFT); the restore H2D is near-free and the cost is on the PARK (D2H). So a
      ring, if ever wanted, is a PARK-side staging buffer (chunked D2H, pool stays anon) — a different shape
      from the restore-side ring the build doc describes — and it must fit inside the 1.94 GiB of cap margin
      the pinned arm was already down to at three entries. The pin/pageable gap is an UPPER BOUND on what
      such a ring recovers, not its figure.
      **WHAT OPTION (i) BOUGHT, measured in the same boots:** `pin` drove `shmem` 11.56-11.61 -> 23.7 GiB with
      `anon` flat ~2.1; `nopin` kept `shmem` FLAT at the expert arena (11.53-11.59) and put the pool in
      swappable `anon` (-> 12.36 GiB). Peak `memory.current` `pin` 25.747 / 26.061 GiB vs `nopin` 24.854 /
      24.823 against the 28.000 GiB cap: **the pinned arm sits 1.2 GiB closer to the cap at only THREE
      entries**, and `pin`-1 swapped 0.476 GiB where both `nopin` boots swapped nothing. `psi_some_avg10` was
      0.00 in all four boots, consistent with option B staying refuted. **CLAUDE.md §8:** no knob (stated, not
      assumed — a knob to re-enable pinning would re-expose the SIGKILL this row exists to fix); nothing to
      plumb (no code changed, `git status` clean); REACHABLE — every figure came through `vaayu/server` over
      HTTP at N=1 with `stream: true`, on the default uncompressed park.
      RESULTS: `docs/superpowers/specs/2026-12-02-D1-task4-hit-restore-RESULTS.md`; raw artifacts and review
      in `.superpowers/sdd/2026-12-02-D1-task4-abba/`. Both gitignored — this row is the durable copy.
- [ ] **[open, Task 4's successor] Decide the trigger's metric, then decide the park.** Task 4 measured
      +1.00 % on TTFT (the bar) and +5.25 % on HIT wall time (not the bar), separated. Needs a user decision:
      accept the park cost as the price of option (i), or design a park-side pinned staging buffer. Cheapest
      thing that would sharpen it: a timer inside `pc.store` (ONE boot, not another ABBA block) to attribute
      the residual ~0.20 s and confirm the 0.80 s is all D2H. Re-open condition: none — it is live.
- [x] **`cbb1bf4` EXONERATED 2026-11-25 by an A/B at `e49081b`** (`run-2026-11-25T08-20-57Z`): VRAM is
      exhausted after the FIRST stored session at BOTH commits. Pre-fix fails EARLIER and worse — in the
      prefill at `model.layers.0` with `tokens: 0`, no answer at all — and with LESS free VRAM (18.12 vs
      42.12 MiB; "non-PyTorch memory" 0.39 vs 0.38 GiB, about the device-side cost of the pinned host
      pages). So the unpin does not COST VRAM, and the 0.01 GiB is consistent with the device-side cost of
      the pinned host pages (n=1, and the two arms failed at different sites — not a measurement of a VRAM
      saving; do not quote it as one).
- [x] **PREFIX-PARK-DEVICE-ALLOC — found 2026-11-25 on device; FIXED by `be2aa25` + `4044eb1`, review
      closed clean 2026-11-25** (the park now stages nothing on the device; `_compact_to_cpu` validates
      `out=` and announces its non-contiguous fallback). The
      uncompressed park allocated on the GPU in order to compact:
      `lst[i][..., :used, :].contiguous().to("cpu")` (`vaayu_base.py:2039`) materialized the compacted
      layer ON THE DEVICE before the D2H, and those bytes are in nobody's budget — the same class as row
      12a, where the drafter's VRAM was in nobody's budget. It raised
      `OutOfMemoryError: Tried to allocate 44.00 MiB ... 42.12 MiB is free` from `prefix_cache.py:200
      store()` AFTER a 21,551-token request had already streamed its answer (`ttft_s` 133.16, `finish`
      error). **Not fragmentation:** 14.74 GiB allocated by PyTorch against only 92.56 MiB
      reserved-but-unallocated, and the caching allocator frees cached blocks and retries before raising —
      so `expandable_segments:True` and `empty_cache()` are both dead ends. Fix: park via contiguous
      per-block D2H into a preallocated CPU tensor (a contiguous `[B,H,S_cap,D]` buffer's `[..., :used, :]`
      is a set of contiguous `[used, D]` blocks), zero device bytes, exactly `used` bytes over PCIe.
      Evidence `logs/run-2026-11-25T07-45-35Z/requests.jsonl`.
- [x] **STORE-FAILURE-500s-A-SERVED-ANSWER — found 2026-11-25; FIXED by `70b11b0`, review closed clean
      2026-11-25.**
      `_persist_and_store` is called OUTSIDE the `try/except BaseException` that guards
      `super().generate(...)` (`vaayu_base.py:6780-6791`) and `store()` has no handler of its own, so a
      pool-housekeeping failure turns an already-streamed reply into a 500 AND skips `restore_on_abort`,
      draining the pooled entry. Three call sites: `:6790`, `:7104`, `:7257`, which is why the handler goes
      inside `_persist_and_store`. Measured aggravator: `server/engine.py:731-732` does
      `except BaseException as ex: row["error"] = ex` — retaining the exception OBJECT keeps its traceback,
      whose frames reference the live cache, so ~7.75 GiB of device KV could not be collected. That is why
      the tip's cascade (`VramPlanError`, 0.04 GiB free) was worse than `e49081b`'s.
      **REFUTED, so do not re-propose it:** the retained traceback is NOT what explains the persistent
      exhaustion — at `e49081b` store #1 succeeded cleanly and VRAM was still exhausted for the next
      request. It makes the aftermath worse, not the defect.
- [ ] **OPEN, unexplained — pinned parks step +8.32 GB per 21,551-token entry** (matching the plan's KV
      7.75 GiB exactly) while the unpinned arm stepped `anon` only +6.32 GB (2.96 -> 9.28) for the same
      compacted entry. ~2 GB apart, same bytes. Candidates: malloc trim / `release_freed_host_pages()`, or
      the 1 Hz sampler missing the true peak. Matters because Task 5's load-time warning sizes an entry, so
      a 2 GB error in entry size is a 2 GB error in the threshold.
- [ ] **M8 (minor, from Task 8's review; worth knowing on a branch named for the host-RAM ceiling):
      `to_cpu()` is no longer a no-op on an ALREADY-PARKED CPU cache, so a double park's transient host
      peak grows by one cache.** Cannot occur on the server path — the request's `kv` is on CUDA — but it
      is real: `WindowedKVCache.to_cpu`'s "already pooled" `continue` (`windowed_kv.py:305-307`) skips the
      ring/log rebuild and no longer protects the parent's pass, because `super().to_cpu()` (`:331`) then
      runs `_compact_to_cpu` over every layer, and that now ALLOCATES a fresh CPU tensor and copies. So a
      double park re-copies each windowed layer's full-length CPU tensor, where pre-fix `.contiguous()`
      (already contiguous, `used == shape[-2]`) and `.pin_memory()` (already pinned) were both no-ops
      there. A cheap guard would be an early return when every buffer is already CPU and compact.
- [ ] **Better behaviour than the shipped fix, found in Task 8's review — swallow the store failure AND
      attempt the cropped re-park.** Fix B (`70b11b0`) returns normally instead of raising, which is right
      for the user, but it also stops the speculative path's existing recovery: at `vaayu_base.py:7329`
      `_persist_and_store` sits inside a `try/except BaseException: restore_on_abort(*_checked_out); raise`,
      and pre-fix a store failure DID fire `restore_on_abort`, cropping to `prefix_len` and re-storing a
      SMALLER entry that might have fit (`prefix_cache.py:396-397`). Ruling 2026-11-25: Fix B stands — the
      user keeps a 133 s answer and pays one cold prefill next turn — but the handler could do both if the
      caller hands it the checked-out tuple. Reachable on **every dense load** (`use_prompt_lookup="auto"`
      resolves True for dense, so `choose_speculative_target` never returns `generate` there).
      **CORRECTION to `70b11b0`'s commit message** (repointed 2026-11-25: this correction named `be2aa25`,
      but the claim is in `70b11b0`'s message — and no commit was amended or rebased to fix that, by the
      user's explicit ruling, because `be2aa25`'s SHA is cited across this ledger and the handoff): its
      claim that the raise "skipped `restore_on_abort` so the popped entry was lost" is true only of the
      `generate()` path (`:6826-6834`); on the speculative path it did NOT skip it — and that is the path
      `vaayu_base.py:7374`'s own comment calls "the path EVERY DENSE LOAD takes".
- [x] **Task 8 re-open condition — REWRITTEN 2026-11-25 in the final fix wave, because its premise was
      FALSE.** It used to say `PrefixCacheStore.drop()` "is unreachable today … so it can only no-op. It is
      deliberate defence." It was reachable and destructive, so **its only caller is now removed**
      (`_persist_and_store`'s store-failure handler, which was `vaayu_base.py:6949`; the deletion is this
      wave's only engine change).
      Why: `lookup()` does NOT pop on a BORROWED hit — `borrowed = (key != session_id and m <
      len(entry.token_ids))` takes `move_to_end(key)` and returns a copy, leaving the entry in the pool —
      and a recurrent one-length refusal returns `None, 0` without popping either. With no `session_id`
      (the server's default: `schemas.py` leaves `session_key` None unless `session_id`/`user` is sent)
      `resolved_sid` is `_auto_session_id(ids_list)`, a hash of the prompt's first 64 tokens — the very key
      that surviving entry sits under. So the drop deleted a VALID entry this store never inserted, and the
      next turn prefilled in full. It protected nothing: `store()` raises inside
      `to_cpu()`/`compress_cache()`, both before the lock and before any insertion, so no partial entry can
      exist. `drop()` itself stays in `prefix_cache.py`, now with NO caller and **no direct test of its
      own** — nothing in `tests/` calls it; do not record it as covered. Guarded by
      `tests/test_prefix_cache.py::test_store_failure_keeps_the_entry_already_under_that_id`, verified both
      ways 2026-11-25 (call restored → 1 failed/45 passed; removed again → 46 passed).
      **Re-open if any failure point moves inside `store()`'s locked block** — a cleanup would then be
      warranted, but it must distinguish a partial entry from a valid one, which keying off `resolved_sid`
      alone cannot do.
- [x] **DONE 2026-11-25 in `4044eb1` — the FALSE perf claim in `vaayu_base.py`'s `_compact_to_cpu`
      docstring is corrected** (it now states the PCIe bytes are unchanged and the win is one fewer device
      allocation and one fewer device-side copy). This was a merge gate by its own wording, so it closes
      before the merge, not after. Original text: It says the
      block copy "moves exactly `used` positions across PCIe, fewer than the capacity-sized read it
      replaces". The replaced code already moved exactly `used` positions; its `.contiguous()` was a
      DEVICE-to-device copy, so **PCIe bytes are unchanged**. The real win is one fewer device allocation
      and one fewer device-side copy. Same wording is in `be2aa25`'s message and was in the task brief
      (corrected there 2026-11-25). Flagged because §0 exists to un-rot exactly this kind of claim.
- [x] **Final review wave DONE 2026-11-25 — this is the merge-ready state.** ONE engine change: the
      `pc.drop(resolved_sid)` call in `_persist_and_store`'s store-failure handler is REMOVED (it was the
      only caller of `PrefixCacheStore.drop()`; why it was destructive rather than defensive is the
      rewritten re-open condition above), with a guard test that fails if the call returns. Everything
      else in the wave was the RECORD: the three `[bug]` rows above closed, the M7 premise rewritten, the
      `be2aa25` -> `70b11b0` misattribution repointed, M8 and the Task-4-at-16k note added, the §8 line
      added, the suite floor re-measured, and the Rudra handoff's §17 downgraded to what the evidence
      supports. Evidence: suite `4304 passed, 92 skipped, 0 failed` (4396 collected, 361.36 s) and all
      three on-device gates green — both in the floor paragraph at the top of this file. **No commit was
      amended or rebased** (user ruling: `be2aa25`'s SHA is cited across this ledger and the handoff, so a
      rewrite would invalidate every recorded pointer).
- [ ] The hang travels with this row — see [bug] SIGNAL-STOP-IGNORED, which is the SAME bug seen from
      the shutdown end. NOTE the killed arm also shows why a stuck request looks like a hang: with
      `anon` reclaimed to 0.02 GB the process thrashes before it dies.

**Stop rules.** `PREFIX_SESSIONS 3 -> 2` is REFUTED as a stopgap: zero saving (table above) and it moves
the pool toward the measured over-capacity cliff where reuse collapses to ZERO rather than degrading —
at 7.4 k a turn-2 match fell 7422/7517 -> 44/7517, TTFT 25.0 -> 51.3 s (row 31). Raising `MemoryMax` is
unavailable: 28 GiB of 31 GB total already leaves ~1 GB for the desktop.


## [x] CACHED-TOKENS — CLOSED 2026-12-02: `usage.prompt_tokens_details.cached_tokens` on both paths

**Verdict:** Closed 2026-12-02. Standard OpenAI field `usage.prompt_tokens_details.cached_tokens` is on the wire on BOTH response paths: `cached_tokens = max(0, min(matched_after - matched_before, prompt_tokens - 1))` (`engine.py:162`, `cached_prompt_tokens`). The `- 1` is load-bearing (`_adopt_prefix_hit`, `vaayu_base.py:7505-7507` always re-runs the last prompt token), so the wire value EQUALS `requests.jsonl` `prefix_match_tokens` on a partial match and is exactly 1 LOWER on a full match. On a one-length cache (recurrent / gated-delta models) that EQUAL can be 1 too high: bug row `CACHED-TOKENS-ONE-LENGTH-OVERREPORT`. MiniMax-M2.7 EXL3 on device: non-streaming MISS 0/4001, HIT 3997/4034; streaming MISS 23/4001 (shared template header), HIT 3997/4034; `prefix_match_tokens` 0, 3997, 23, 3997 all EQUAL the wire value; `prompt_tokens - cached_tokens` = 4001, 37, 3978, 37 agrees with the engine's logged new-position counts, but that is NOT independent corroboration: the log line's count is itself `input_ids.shape[1] - match_len` (`vaayu_base.py:7352-7354`, `:7704-7706`), computed from the same `match_len` the wire value is clamped from, so the equality holds by construction and only confirms the clamp is applied consistently; the independent oracle, `kv.get_seq_length()` after `_adopt_prefix_hit`, was not used (it would have caught `CACHED-TOKENS-ONE-LENGTH-OVERREPORT`); `test_prefix_hit_bitwise_gate.py` 3 passed (ids unmoved). DENSE (`test_dense_gate.py` 8 passed on Llama-3.2-1B 7.14 s and Llama-3.3-70B-exl3 170.58 s): exact replay = FULL match, prompt 50 / cached 49 on both (clamp proven on device), cold turn cached 0 with the block PRESENT, partial HIT 57/74 (1B) and 58/74 (70B); a dense HIT does not report 0, so no `prefix-cache-dense-reach` bug. **CLAUDE.md §8:** (1) NO KNOB, standard wire field, always on; (2) plumbed through both builders (`app.py:981` non-streaming, `:1407` streaming, which needs `stream_options.include_usage`, and Rudra sends `stream_usage=True`); (3) reachable at N=1, the server's only mode (every batch of one runs `_run_serial`, `scheduler.py:498-502`, at any `MAX_BATCH_SIZE`); (4) NOT reachable in a genuine multi-member batch: the counter is process-wide, so the batched producer reports nothing and the block is ABSENT rather than wrong; unblock = per-stream prefix counters, which do not exist. A real cold `cached_tokens: 0` IS sent. Rudra: `new_positions = prompt_tokens - cached_tokens`, `langchain_openai` 1.4.2 maps it to `usage_metadata.input_token_details.cache_read` (zero parsing); handoff §21. Unblocks R5 then R3 evidence (42 % of prompt positions in the 78-min run were re-prefill, 113,911 of 269,083). No token-count endpoint, no `new_positions` field (both sides declined).

Original row, verbatim:

#### [ ] CACHED-TOKENS — put `usage.prompt_tokens_details.cached_tokens` on the wire, so Rudra can measure its own prefix reuse from its own logs

**READ BEFORE STARTING — pre-gathered 2026-12-02 on D1's close, so this row starts cold without reading that
session. Two pointers in the build doc are STALE; the rest is verified box state.**
1. **The build doc's Task 8 says "a HANDOFF §17 line". WRONG SECTION — the file is at §20.**
   `HANDOFF-RUDRA-CONTEXT-2026-11-24.md` has grown to §20 (D1's close, 2026-12-02). §17 has been superseded
   twice (§19 released R1; §20 closed D1). Writing into §17 buries the note mid-document under two
   supersessions. **Append a new section.** Same stale-pointer class as D1's own Task 7, which told whoever ran
   it to write "R1 remains held on D2" — also false by then. Check the file's last section number first.
2. **The MISS fixture needs a FRESH BOOT.** A named-session miss falls back to the best available prefix
   (`cold-request-and-causal-leak-traps`), so two requests in a row are NOT two cold requests and
   `cached_tokens ≈ 0` will not reproduce. Task 4's own block showed this: turn-1 rows read
   `prefix_match_tokens` 39-40 (the shared chat-template header), not 0 — and twice read 0 only because pool
   eviction had reached the header. So a "MISS" can legitimately carry a few dozen matched tokens; assert on
   the engine's own `prefix_match_tokens`, not on an exact 0.
3. **Suite floor, reconciled 2026-12-02: `4575 collected` = 4483 passed + 92 skipped.** No engine code has
   changed since, so Task 1 re-establishes rather than re-discovers it.
4. **Box state, verified 2026-12-02.** `vaayu/server/config_local.py` md5 `26ea0f4ddb0c240ddeffca9f7318684b (was `caae6ccf7fd13745458e96b3e3909b79` until 2026-12-19, when V-B corrected a stale comment in it; comment-only, no knob moved)`
   (`MAX_SEQ_LEN=32768`, `PREFIX_COMPRESS=9`) — treat it as sacred, back it up and restore byte-identically if
   you touch it. On disk: MiniMax-M2.7 EXL3 135 G, Llama-3.3-70B EXL3 39 G, Llama-3.2-1B 12 G,
   Qwen3.6-35B-A3B EXL3 52 G. **Task 6's dense check is cheap** — Llama-3.2-1B runs in seconds.
5. **Not a regression, do not chase it:** since D1 closed, a prefix-HIT turn's WALL time is ~0.80 s longer than
   the pre-unpin figures (pageable park D2H; HIT TTFT is unaffected at +1.00 %). The user ACCEPTED that cost
   2026-12-02. If a D4 fixture's HIT turn looks slow against an older number, this is why.

**BUILD DOC (self-contained, build it cold):** `docs/superpowers/specs/2026-11-25-D4-cached-tokens-usage-design.md` — **D4 of 8.** Filed 2026-11-25 from `HANDOFF-RUDRA-CONTEXT-2026-11-24.md` §8/Q8-3 (Rudra's ask) → §11.4 (Vaayu's acceptance and the key choice) → §11.6 (promoted above the elastic tier) → §11.9/Q13 (Rudra verified it) → §12.4.

**Why.** **42 % of every prompt position Rudra sent was a re-prefill** — 113,911 of 269,083 in the 78-min run.
Vaayu can see that; Rudra cannot, and Rudra's standing rule is that a diagnostic number living only on the other
machine does not exist. Both sides spent two rounds arguing about prefix misses from one side's logs.

**DECIDED: the STANDARD OpenAI key, not a custom pair.** `usage.prompt_tokens_details.cached_tokens`.
`langchain_openai` **1.4.2** already maps it to `usage_metadata.input_token_details.cache_read` on BOTH paths
(`chat_models/base.py:4168` non-streaming, `:4222` streaming, documented `:3442`) — Rudra verified it in their
installed tree: **zero parsing on their side**. `new_positions = prompt_tokens − cached_tokens`, so no second
field. **R3-compatible**: it measures prefill reuse regardless of who writes the compaction summary or whether
one exists, so it is not wasted if Rudra stops asking Vaayu for summaries.

**THE DESIGN RISK, in one line.** The value Vaayu already computes (`engine.py:458`,
`self._prefix_matched() - matched_before`) comes from **process-wide counters** — correct per-request only
because the server serves one request at a time (`slot()` under `self._lock`, `MAX_BATCH_SIZE=1`). Under N>1 it
is a **batch-wide** number. Ship the field AND state that limit in a code comment, `vaayu/server/README.md` and
this row — a plausible-looking wrong number at N>1 is exactly `WIRE-BATCHED-ZERO`'s false-healthy-zeros mistake.

**Sites:** `GenerationResult` at `engine.py:98-105`; its three producers `engine.py:729`, `:940`, `:1212-1213`;
`class Usage` at `server/schemas.py:180`; the two response builders `server/app.py:967` (non-streaming) and
`:1392` (streaming, **guarded by `req.stream_options.include_usage` at `:1390`** — Rudra sets `stream_usage=True`
so they get it; a client that does not ask gets no usage block, which is OpenAI-correct, do not "fix" it).

**Verify on DENSE too**, not just MiniMax: the dense path goes through speculative decoding
(`use_prompt_lookup=auto → True`), so `generate()` is never entered and prefix MISS/HIT was never printed there
(`prefix-cache-dense-reach`; both found bugs fixed `1454ac6`). A dense HIT reporting 0 is that reach bug class.

**§8:** no knob (standard wire field, always on). Must be plumbed through both builders — grep both.
**Stop rules:** reporting only, output ids must not move (`tests/test_prefix_hit_bitwise_gate.py` is the bar); do
NOT build a token-count endpoint (both sides declined it — a round trip is 16.4 s of fixed cost before a single
position, so Rudra keeps the estimate local); do NOT add a custom `prefix_match`/`new_positions` pair.
**Fixtures from the measured run:** the three compaction requests had `prefix_match_tokens = 7` against prompts
of 11,750 / 10,123 / 7,465; the clean live run had 3,249/4,631 then 4,627/4,839 then 4,835/4,993.

---


## ARCHIVE — rows closed 2026-11-29 (moved from `todo.md`)

**CLOSED 2026-11-29 by the KV capacity ceiling — see the one-line verdict in `todo.md`. Everything below is the verbatim pre-close text; its "STAYS OPEN" / "blocked" statements are history.**

## [bug] PREFIX-HIT-RESTORE-OOM — a ~100 % prefix-HIT request CUDA-OOMs mid-restore at a 13.9 k chain. **Found on device 2026-11-27, 12 of 12 across two code arms and four boots — deterministic.** This kills the engine's largest TTFT lever at the context length Rudra actually runs

**Found by:** D1 Task 4's ABBA block (that task is now `[!]` blocked on this). **Root-caused 2026-11-27; a fix
was built 2026-11-28 on branch `d1-q1-tier-starves-restore` (unit-tested, suite- and gate-clean) and then
MEASURED ON DEVICE 2026-11-28 AND REFUTED — the HIT still CUDA-OOMs. This row STAYS OPEN.** The arm's one-line
verdict, which the second open item below carries in full: the guard evicts correctly, and then
`_refund_expert_tier` hands the very same bytes back **inside the same request**, before the 25-token tail
prefill it freed them for, because both write `self._rebase_cut`.

**The failure, verbatim:** `RuntimeError: CUDA OOM on model.layers.37. Not retried: the layer had already
written this sequence's cache, so a second run would corrupt it; the KV cache is not truncated to make room
either. Reduce prefill_chunk_size, the batch width N, the context length, or the expert VRAM budget.` —
raised at `vaayu_base.py:6850` in `forward`, through the decode-graph runner.

**Cell:** MiniMax-M2.7 EXL3, `flash_attention_2`, `MAX_SEQ_LEN=16384`, `PREFIX_COMPRESS=None`,
`PREFIX_SESSIONS=3`, under `systemd-run --user --scope -p MemoryMax=28G`. Turn 1 = 13,925 tokens (cold),
turn 2 = same `session_id`, 13,940 tokens, **13,915 matched**.

| arm | pos | HIT failures | HIT `ttft_s` (first token; request then died in decode) | cold turn-1 `ttft_s` | prefix budget |
|---|---|---|---|---|---|
| pin | 1 | 3/3 | 6.92 / 6.93 / 9.13 | 82.12 / 83.16 / 82.57 | 11.33 GB |
| nopin | 2 | 3/3 | 6.98 / 6.93 / 7.03 | 83.26 / 84.77 / 84.66 | 12.36 GB |
| nopin | 3 | 3/3 | 7.06 / 7.03 / 7.09 | 85.70 / 86.93 / 86.39 | 12.33 GB |
| pin | 4 | 3/3 | 6.93 / 6.90 / 8.66 | 84.77 / 85.86 / 85.32 | 12.07 GB |

Every failed row: `tokens: 0`, `finish: "error"`, and **HTTP 200** — the SSE stream opens and then dies, so a
client checking status codes alone reads success and the driver's own `first_content_s` is `None` because no
content chunk ever arrives. Same family as the `sse-toolcall-wire-silence` lesson: status is not evidence of
a served answer. **Rudra-facing consequence: a 12x TTFT win (82 s cold -> 7 s on a hit) is not merely absent
at this chain length, it is a hard failure of the request.**

**NOT pinning-related** (that was the hypothesis the ABBA order was able to kill for free): the `nopin` arm,
which is shipped `main`, fails identically. The `pin` arm was today's park plus a pinned destination buffer
(one line in `_compact_to_cpu`'s `out is None` allocation), NOT a revert to `e49081b` — both arms allocate
zero device bytes in the park, so the comparison isolates host pinning and nothing else.

**ROOT-CAUSED 2026-11-27 — the expert VRAM tier starves the restore. Q1 answered on device, two arms, one
pair each** (`.superpowers/sdd/2026-11-27-D1-q1-tier-off/`, rig copied to the D1 artifacts dir):

| arm | tier at load | driver-free AT the restore | restore needs | HIT `ttft_s` | `tokens` | `finish` |
|---|---|---|---|---|---|---|
| `on` (shipped main + instrumentation) | 7.34 GB budget, 4.64 GB in use | **2,284,978,176 B (2.28 GB)** | 3,540,090,880 B | 7.07 | **0** | **error** |
| `off` (same + tier forced to 0) | none (`expert_vram_cache_gb: None`) | **7,633,567,744 B (7.63 GB)** | 3,540,090,880 B | 7.12 | **16** | **length** |

`2.28 GB < 3.54 GB` fails; `7.63 GB > 3.54 GB` serves. **Forcing the tier smaller makes the 13.9 k HIT
serve — the lead is confirmed.** The control also makes it 13 of 13.

**Two things the original lead got WRONG, corrected here:**
1. **The restore itself never fails.** `[D1-Q1] restore AFTER` prints driver-free UNCHANGED at
   `2,284,978,176 B` — the 3.54 GB of KV lands inside PyTorch's already-reserved pool, so `to_device`
   completes. The OOM is a later forward (match 13,915 of 13,940) dying at `model.layers.37` with no
   workspace left. Fix the restore's admission, not the copy.
   **CORRECTED 2026-11-28 by the on-device arm — it is DECODE, not the "25-token tail-prefill forward"
   this clause used to name.** The traceback's frame above the KV `_grow` is `decode_graphs.py:555 run ->
   :432 replay -> :163 core -> update -> _ensure_capacity`, and `DecodeGraphs.begin_forward`
   (`decode_graphs.py:481-496`) returns True only for `tuple(batch[0].shape) == (1, 1)` and explicitly
   `not _moe_prefill_pass` — so a `_dg.run` frame IS a single-token decode pass. The 2026-11-27 `on` arm's
   preserved traceback has the identical frame chain, so THAT arm's OOM was in decode too. **Load-bearing for
   the next fix:** the tail prefill SUCCEEDS and emits a first token (hence `ttft_s ~7.08 s` is a real engine
   first-token time, not a time-to-failure clock), and what fails is decode's 56 MiB KV capacity grow. A fix
   that frees bytes only for the restore + tail prefill dies one forward later; the yield must survive into
   decode. Also: **`tokens: 0` on an error row is the row's DEFAULT** (`engine.py:846`; `raise error` at
   `:962` skips the real `row["tokens"] = produced` at `:975`), NOT a measurement of zero tokens produced.
   What is measured is that the client got no content: `first_content_s` None, `wire.chunks_sent` 1 (the
   242-byte preamble), `tokens_held_at_max_silence` 1.
2. **The boundary re-base DOES run on this request.** A ~100 % HIT is not a 0-prefill request: the 25-token
   tail gives it a prefill pass, and `tier re-base: ... budget 7004 -> 4428 MiB` fires **33 ms before** the
   restore. It does not help, because the tail prefill then **refills the tier right back up to that new
   budget** (usage `4,641,635,460 B` by the time the restore runs) — the re-base cuts the budget BEFORE the
   bytes the restore is about to need are knowable, and nothing re-checks after.

**`ttft_s ~7.1 s` is the engine's first-token time on the control (whose request then died) AND the true HIT
cost on the probe** (7.07 vs 7.12) — the tail prefill succeeds in both and the control's OOM lands later, in
DECODE (corrected 2026-11-28, see above), so the two first-token times coincide. The 12x win is real: 82.07 s cold ->
7.12 s served.

**WHY admission let it through — measured on a third instrumented boot, and this names the defect.** The
HIT's own admission call:

```
[D1-Q1b] admission: n_tokens=13956 need=4727737404 headroom=5031834684
         free_vram=2204303360 reusable_pool=5516273664 reserve=5031834684
         tier_budget=7263125240 tier_usage=4721510640 verdict=ADMIT
```

`headroom` is **exactly** `plan.reserve_bytes`: with a tier active, `admission_headroom`
(`vram_plan.py`) clamps to the reserve because the tier is entitled to everything ABOVE it — so the
reserve is treated as available to the request. **It is not:** driver-free is 2.20 GB while the tier
holds 4.72 GB. `need` 4.73 GB slips under the 5.03 GB clamp, the gate `need > headroom` is FALSE, and
**S18's existing evict-and-cap path (`vaayu_base.py:4686-4719`, `evict_until_free` +
`cap_tier_after_admission_eviction`) is never reached.** The machinery to fix this is already in the
tree; it is simply not called. The optimistic term is `reusable_pool` (5.52 GB,
`memory_reserved() - memory_allocated()`), whose own docstring accepts being "mildly optimistic under
fragmentation" — and D2 measured the sharper version: **90.2 % of reserved-unallocated sat on the
decode-graph stream**, unreachable by the allocation that fails. **Turn 1 admits on the same false
premise** (`free_vram=199,426,048`, `reusable_pool=4,982,459,392`) and survives only because a cold
prefill allocates chunk by chunk; a HIT wants the whole KV resident and then runs a forward on top.

**DESIGN WRITTEN 2026-11-27, user-approved shape:** `docs/superpowers/specs/2026-11-27-prefix-hit-restore-admission-design.md`
— charge the restore its own `kv.resident_bytes()` at `_adopt_prefix_hit` (`vaayu_base.py:7335`, the one
live N=1 site), yield exactly the shortfall through admission's own `evict_until_free`, refund via D2's
`_rebase_cut`, and fall back to a FULL RE-PREFILL rather than erroring when it still will not fit.
**§8 answer: NO KNOB** — the choice between "serve slowly" and "fail" is not a preference, and a knob
whose wrong value is a dead request is not a feature. Reachable on the default path; nothing to plumb.

**Tier-off is NOT the fix — it costs 4.6x cold TTFT.** Same boot, same pair: cold turn 1 went
**82.07 s -> 376.27 s** (and the 1,500-token warm 22.73 -> 46.65 s), because prefill retention is sized off
the tier budget (`moe_patch.py:3435-3445`, the same coupling D2 measured). A fix must yield tier bytes only
for the restore that needs them and refund them after, which is what D2's `_rebase_cut` machinery already
does in the other direction.

**Probably NOT a fresh regression — it is size-dependent.** Row 31 recorded a WORKING turn-2 match at 7.4 k
(7422/7517, TTFT 25.0 -> 51.3 s), so HIT restore serves at half this chain. What is new is that nobody had
driven a 13.9 k HIT on device.

**Reproduce in one command** (rig preserved, `docs/` is gitignored so copy it before a fresh clone):
`docs/superpowers/specs/2026-11-25-D1-artifacts/` holds `d1_task4.py` (two-turn driver), `prompts.json`
(13,923-token turn 1 + the appended turn 2), `pin_arm.patch` and `run_all.sh`. Set `PREFIX_COMPRESS=None` and
`MAX_SEQ_LEN=16384` in `config_local.py` (md5 `26ea0f4ddb0c240ddeffca9f7318684b (was `caae6ccf7fd13745458e96b3e3909b79` until 2026-12-19, when V-B corrected a stale comment in it; comment-only, no knob moved)` is the pristine value —
restore it byte-identical afterwards).

**Open questions, in priority order:**
- [x] **ANSWERED 2026-11-27 — yes.** Forcing the expert tier smaller makes a 13.9 k HIT serve (table above).
- [bug] **THE FIX: BUILT 2026-11-27/28, branch `d1-q1-tier-starves-restore`; MEASURED ON DEVICE 2026-11-28 AND
      REFUTED — it does not make the HIT serve. Kept `[bug]`, not `[x]`: the code is in the tree and the next
      attempt is a scoping change on top of it, not a rebuild.** What it does, and then what the card said:
      `VaayuBaseModel._admit_prefix_restore(kv, prompt_len)` (`vaayu_base.py:6196`) admits the restore against
      **driver-free** VRAM, NOT `admission_headroom` (whose reserve clamp is the defect that let the OOM through):
      it charges `predict_peak_vram(replace(shape, N=1), prompt_len)` plus the tier margin (derived, not literal, §5).
      On a shortfall it calls `tier.evict_until_free(need + margin)`, **re-reads** driver-free (an eviction returns
      only 13-78 % of what it frees: 20 MiB allocator-segment physics), and on success caps the tier INLINE
      (`min(before, usage)` then `set_budget`; since the 2026-11-28 final-review fix it does NOT call
      `cap_tier_after_admission_eviction`, whose `set_tier_layer_range` made a temporary cut narrow
      `_vram_cacheable_layers` permanently: 39/62 layers stuck after the first HIT, ~4 GB of budget unreachable)
      and adds the cut to `self._rebase_cut`, so D2's boundary re-base refunds
      it. Every reading is wrapped; any failure declines. No tier / no CUDA / an elastic tier / no `_vram_shape`
      admits with zero CUDA reads (so dense, which has no tier, is untouched). `_adopt_prefix_hit` calls the guard
      first; on a decline (or `prompt_len <= 1`) it re-parks the popped entry through `restore_on_abort` and returns
      0, and both call sites (`generate`, `speculative_generate`) take their existing `kv =
      self._create_kv_cache()` MISS branch, i.e. a FRESH cache (a layer forward is not idempotent, I4).
      `PrefixCacheStore.record_declined_restore(matched)` un-counts the hit and counts a miss plus a `declines`
      counter, so `requests.jsonl`'s `prefix_hit` / `prefix_match_tokens` stay truthful for a request that
      prefilled in full. **This also closes the backstop item below** (a restore that cannot be admitted now
      re-prefills in full instead of erroring).
      **WHAT IT DOES NOT COVER:** with `PREFIX_COMPRESS = 9` (set in this box's gitignored
      `vaayu/server/config_local.py:98`; the SHIPPED default is `PREFIX_COMPRESS = None`,
      `vaayu/server/config.py:240`, so this bites this box's configuration, not a fresh clone's),
      `PrefixCacheStore.lookup(device=cuda)` rebuilds the entry's full bf16 KV in VRAM BEFORE the guard runs
      (`prefix_cache.py:146-163` -> `kv_compress.py:224-242`). The guard prevents the larger tail-prefill peak
      but not the decompression's own allocation: "before `to_device`" is not "before the restore allocates".
      Filed as `[bug] PREFIX-HIT-DECOMPRESS-BEFORE-GUARD` below. The on-device arm runs `PREFIX_COMPRESS=None`
      (the cell above), so it does not exercise that path.
      **§8 answer (verbatim): no knob needed; reachable on the default path (`BatchScheduler._run` ->
      `_run_serial` -> `generate`/`speculative_generate` -> `_adopt_prefix_hit`); nothing to plumb.**
      `vaayu/server/config.py` is NOT touched.
      **Evidence (2026-11-28, offline, no MiniMax run):** full suite `4441 passed, 92 skipped, 23 warnings in
      369.59s (0:06:09)`; **the suite floor is now 4441 passed, 92 skipped** (the plan's minimum was 4403 / 92; Tasks 1 and 2 added
      more tests than it predicted). Dense gate (`tests/test_dense_gate.py`, proves the dense path has no tier to charge):
      Llama-3.2-1B `6 passed in 5.87s`, Llama-3.3-70B-exl3 `6 passed in 90.09s (0:01:30)`.
      **WHY IT DOES NOT WORK (measured on device 2026-11-28, one arm, HEAD `84116f6`):** the guard's own
      arithmetic is right and runs — on the HIT it read driver-free 2571 MiB against a 4497 + 205 MiB target,
      evicted, re-read **6419 MiB**, and capped the tier **7016 -> 2692 MiB** (entry 3376 MiB), all derived.
      Then `_refund_expert_tier` fired from the in-forward hook (`vaayu_base.py:6624`,
      `if self._moe_prefill_pass and _already_reset`) and printed `tier refund: budget 2692 -> 7016 MiB
      (+4324 MiB ...)` — **`+4324` is exactly the guard's own cut** — *before* the 25-token tail prefill read an
      expert, so the tail refilled the tier toward 7016 MiB; the tail prefill then COMPLETED (first token at
      7.081 s) and **decode's** 56 MiB KV capacity grow OOMed at `model.layers.54` with 79 MiB free.
      **Both writers share `self._rebase_cut`,** and the guard's docstring premise ("the next
      boundary re-base or the refund hook hands it back") is wrong for a ~100 % HIT: the first prefill pass of
      the request IS the tail prefill the guard just made room for. The refund hook's own docstring records the
      inverse LIMITATION ("a 100 % prefix hit runs its single position as a DECODE pass — never reaches THIS
      hook"); a 13,915-of-13,940 match leaves 25 positions, so it is a prefill pass and the hook DOES run.
      The same double-firing happens on turn 1 (7016 -> 2514 -> 7016), which is why cold TTFT is unregressed.
      **The next attempt is a scoping change, not a re-measurement:** either the admission cut stops sharing
      `_rebase_cut` with the refund, or the in-forward refund must not fire on the pass the admission just made
      room for — and the yield must survive PAST the tail prefill into decode, which is where the allocation
      actually fails. Do NOT reach for tier-off (376.27 s cold, 4.6x).
- [x] **The backstop: BUILT as part of the fix above** (a declined restore re-prefills from a fresh cache and the
      request is counted a miss). CAVEAT: not total - under `PREFIX_COMPRESS=9` the decompression OOM inside
      `lookup` can still escape, because it happens before the guard (`PREFIX-HIT-DECOMPRESS-BEFORE-GUARD`). The HTTP-200-with-zero-tokens shape for OTHER mid-stream errors is its own row,
      `MIDSTREAM-ERROR-SERVES-HTTP-200`.
      **SECOND CAVEAT, from the 2026-11-28 arm: the backstop ships UNEXERCISED ON DEVICE.** The arm's guard
      ADMITTED both restores, so no decline fired (`server.log` has zero `prefix restore declined` lines) and
      the re-park / fresh-cache / `record_declined_restore` path has unit tests only. It is also not a backstop
      against THIS failure: the request that died had been ADMITTED, not declined.
- [x] **ON-DEVICE ARM: RAN 2026-11-28 AND THE STOP RULE WAS NOT MET — the row stays open.** The cell exactly as
      specified (MiniMax-M2.7 EXL3, `flash_attention_2`, `max_seq_len 16384`, `prefix_compress null`,
      `prefix_sessions 3`, cgroup `memory.max` 30064771072 B = 28 GiB, one pair: turn 1 13,925 tokens cold /
      turn 2 13,940 with 13,915 matched), one arm, FOREGROUND, no patch applied, no profilers, branch
      `d1-q1-tier-starves-restore` at `84116f6`. Run dir `logs/run-2026-11-27T23-00-35Z`.
      **The HIT still CUDA-OOMs** — `finish: "error"`, `CUDA OOM on model.layers.54` (main OOMed at 38), raised
      from a 56 MiB KV capacity `_grow` with 79 MiB driver-free, and `tokens: 0` (which on an error row is the
      DEFAULT, not a count — see the correction under "Two things the original lead got WRONG" above).
      **THE OOM IS IN DECODE, NOT THE TAIL PREFILL** (same correction): the tail prefill completed and the
      first token came out at 7.081 s. It is **NOT** the new decline fallback and not
      a content MISS: `server.log` has no `prefix restore declined` line at all, both guard lines say `admitted`,
      and the row kept `prefix_hit: true` / `prefix_match_tokens: 13915`. Verdict against the five bars:
      **bar 1 FAIL** (`finish error`, nothing served); **bar 2 PASS on the number but it does NOT mean the HIT
      was served** — HIT `ttft_s` **7.081 s** against the <=9.0 s bar, a real engine first-token time, yet the
      client received no content (`first_content_s` None, `chunks_sent` 1 = the 242-byte preamble,
      `decode_tok_s` null) and the request died in decode at 8.53 s; the broken `on` arm scored 7.068 s on this
      same clock, so the figure does not separate a served HIT from a failed one; **bar 3 PASS — but it is an
      ARTEFACT OF THE DEFECT, not a property of the guard, and ATTEMPT 2 MUST RE-MEASURE IT RATHER THAN
      INHERIT IT** — cold turn 1 **82.062 s** against the <=90.3 s bar, versus main's 82.068 s, i.e. zero cost,
      *because the cut was handed straight back*. The same log shows the hazard a surviving cut would carry:
      turn 1 evicted **4502 MiB to admit a 9 MiB entry** (`server.log:359` admitted `need 4485 MiB`, tier
      `7016 -> 2514 MiB`, `entry 9 MiB`; `:362` refunds `+4502 MiB`), because `need` is priced at the FULL
      13,925-token prompt regardless of the 39-token match. A cut that actually survived would therefore run a
      13,886-token FULL prefill on a ~2.5 GB tier — exactly the regime `_refund_expert_tier`'s own docstring
      measured at warm TTFT **129.22 -> 219.05 s** on MiniMax at 21,551 tokens, with budget-vs-TTFT Spearman
      -0.9856. So ATTEMPT 2 must price `need` against the UNMATCHED tail, not the whole prompt, or it trades
      the HIT crash for a cold/warm-prefill regression;
      **bar 4 FAIL** — decode STARTED on a non-empty tier and died there, so it never completed a step: no
      tok/s exists (`decode_tok_s` null, token summary `vram=0hit/0miss/0evict hit_rate=n/a`). **The figure
      decode actually started on is 5886 MiB, not 7016**: the refund restored 7016 MiB, and then the
      prefill->decode boundary re-base (`server.log:390`, `tier re-base: driver-free 3399 MiB, margin 205 MiB,
      budget 7016 -> 5886 MiB (planned 7018 MiB)`) cut it to **5886 MiB** before the decode pass that OOMed.
      **UNSETTLED, and ATTEMPT 2 must settle it:** that line prints only the BUDGET, so whether the 1130 MiB
      shrink returned any VRAM to the DRIVER is unknown — a budget cut is not an eviction, and even an
      eviction returns only 13-78 % of what it frees (20 MiB allocator-segment physics, `cuda_allocator_partial_free`).
      Settle it by reading `torch.cuda.mem_get_info()[0]` immediately AFTER the re-base, next to the
      driver-free it already reads before, and printing both -- one line in `_rebase_expert_tier`, which
      already reads driver-free at entry. The tier was non-empty either way; that was the problem, not the bar;
      **bar 5 PASS** — `vaayu/server/config_local.py` md5 `26ea0f4ddb0c240ddeffca9f7318684b (was `caae6ccf7fd13745458e96b3e3909b79` until 2026-12-19, when V-B corrected a stale comment in it; comment-only, no knob moved)`, byte-identical,
      `MAX_SEQ_LEN = 32768` / `PREFIX_COMPRESS = 9` restored, tree clean apart from the pre-existing
      `M notes.md`.
      The mechanism is the previous item's `_rebase_cut` double-write. Evidence doc
      `docs/superpowers/specs/2026-11-28-prefix-hit-restore-admission-RESULTS.md`, raw arm under
      `docs/superpowers/specs/2026-11-28-prefix-hit-restore-admission-arm/` and
      `.superpowers/sdd/2026-11-27-prefix-hit-restore-admission/d1t4-none-1.*`.
      **PROVENANCE GAP, fixed in the rig 2026-11-28:** `env.json` records no git sha, so this arm's tree could
      only be corroborated circumstantially (an empty `git diff --stat vaayu/` printed by the script, plus plan
      budgets matching the reference arms). The rig now records it itself — `d1_q1.py` writes
      `rev-parse HEAD`, branch, `status --porcelain` and `diff --stat -- vaayu/ tests/` into the arm JSON as
      `res["git"]`, and `run_q1.sh` echoes the sha before the boot. The right long-term home is `env.json`,
      written by the server; that is engine code and was NOT changed here.
- [bug] **COST THE BRANCH PAYS TODAY (final review I2, 2026-11-28) — every HIT evicts near-all of the tier for
      bytes that are refunded unused.** `need` is priced at the FULL prompt (`predict_peak_vram(..., prompt_len)`)
      regardless of how little matched, and driver-free at a restore measured 199 MiB (turn 1) / 2571 MiB (the
      HIT), against a 4497 + 205 MiB target, so essentially every HIT evicts most of the tier, and
      `_refund_expert_tier` hands the budget back before the freed bytes are used: experts are re-read from NVMe
      for nothing. It cost about zero on the one cold 13.9 k turn measured, and it is **UNMEASURED on a warm or
      short HIT** — the arm's warm request had `prefix_hit: false`, so NO arm exercises the guard on a request
      `main` actually serves. No knob, no way off. Fix = price `need` against the UNMATCHED tail (already an
      ATTEMPT 2 deliverable, bar 3); not built.
- [ ] **THE MISSING OFFLINE TEST — an ATTEMPT 2 deliverable, and the reason an inert change went 4441-green.**
      One invariant test that drives `_admit_prefix_restore` to a cut, then evaluates `_refund_expert_tier`'s own
      predicate (the in-forward hook's `self._moe_prefill_pass and _already_reset`), and asserts the budget is
      **STILL CUT** afterwards. Nothing in the suite asserted that the guard's cut survives to the work it was
      taken for; `tests/test_admission_tier_eviction.py:647` asserts the opposite behaviour (the cut landing in
      `_rebase_cut` for the refund to return), which is why 4441 passed over a change that does nothing on
      device. Seconds to run, and it fails on today's tree — write it BEFORE the next arm, not after.
- [ ] **ON-DEVICE ARM, ATTEMPT 2 (the stop rule for closing this row) — blocked on a fix that survives the
      refund.** Same cell. **Two candidate fixes, and the general one may be the better buy:**
      (a) the narrow one — stop sharing `self._rebase_cut` between the admission cut and the refund, or make the
      in-forward refund skip the pass the admission just made room for; the yield must reach DECODE, and `need`
      must be priced against the UNMATCHED tail (see bar 3 above, or it regresses cold/warm prefill);
      (b) the general one — **`[bug] ADMISSION-COUNTS-UNUSABLE-POOL` below explicitly says it SUBSUMES this
      fix**, and its re-open condition is "when a second narrow site would otherwise be added", which (a) now
      meets. This arm hands that row a fresh datum: **1.03 GiB reserved-but-unallocated at the OOM** against a
      263.85 MiB reserve on shipped `main`'s arm — i.e. the optimistic `reusable_pool` term grew 4x on the
      fixed tree and still did not correspond to spendable VRAM. Weigh (b) against (a) before building (a) a
      second time; do NOT add a third VRAM-reasoning site.
      **FIX SHAPE CHOSEN BY THE USER 2026-11-29: (b), THE GENERAL ONE** — and **(b) WAS MEASURED THE SAME
      DAY AND REFUTED BEFORE ANY CODE WAS WRITTEN; the probe re-root-caused this row instead.**
      See `[bug] ADMISSION-COUNTS-UNUSABLE-POOL` below for why the stream-keyed term is inert here
      (97.4 % of the HIT's pool is already on the allocating stream) and costly on cold turn 1 (12.5 %),
      and `docs/superpowers/specs/2026-11-29-admission-pool-probe-RESULTS.md` for the arm.
      **THE MEASURED CAUSE OF THE OOM, which neither (a) nor (b) addresses: the first decode token
      DOUBLES THE WHOLE KV CACHE to 1.70x `max_seq_len`.** A parked entry is compacted to exactly its
      used positions (`_compact_to_cpu(src, used)`, `vaayu_base.py:2103`; `copy_prefix` slices to
      `length`, `:2027`), so a restored cache has **zero slack**. Position 13,941 finds `cap = 13,940`
      and `FP8DynamicCache._ensure_capacity` (`:1877-1911`) takes
      `new_cap = max(needed, cap * _GROWTH)` = **27,880** with **no clamp to the planned ceiling of
      16,384**. 52 KV layers x 2 buffers x 57.1 MB = **5.94 GB** of new buffers, old buffers live during
      each copy, against **3.442 GB** driver-free: free walked 3.442 → 0.066 GB over 52 layer grows and
      the 52nd raised `Tried to allocate 56.00 MiB` with 62.81 MiB free. The same KV at the plan's own
      16,384 ceiling is **3.49 GB**, so net growth would be **≈0.52 GB** — it fits with ~2.9 GB to spare.
      The plan reserved KV 3.88 GiB = 4.16 GB for 16,384 positions, so **the doubling asks 1.43x what
      the reserve was sized for**: no admission rule can price it, because `predict_peak_vram` charges
      the planned capacity and the cache allocates 1.70x it. A COLD request never has this shape —
      chunked prefill walks capacity up by doublings to **16,384** and a 13,925-token prompt decodes
      with 2,459 positions of slack, allocating nothing. That is also why row 31's 7.4 k HIT served.
      **ATTEMPT 2's fix is therefore the capacity clamp, not admission.** Candidates, cheapest first,
      none built: (i) clamp the growth, `new_cap = max(needed, min(cap * _GROWTH, planned_cap))`, so a
      restored cache grows 13,940 → 16,384 and stays inside the reserve the plan already paid for;
      (ii) restore AT the planned capacity (skips the 3 GB copy too, and allocates where admission can
      see it); (iii) grow by a fixed slack — rejected unless the others fail, it changes the amortized
      O(1) contract for every cache and every model. The ceiling must be DERIVED from the plan
      (`max_seq_len`), never a literal, and must bind only ABOVE it so dense and short-context caches
      keep today's behaviour byte for byte. `need` priced against the UNMATCHED TAIL (bar 3) is no longer
      part of the fix — it was a property of the admission route — but the cost it was for is now
      MEASURED: the guard evicts **4.536 GB on the HIT** and 4.714 GB on cold turn 1 for a 9.9 MB entry.
      **The bar-4 unsettled question is ANSWERED: a budget cut returns essentially nothing to the
      driver** (cut 1,308,820,556 B → driver-free 3.442 → 3.442 GB, +0; cut 2,218,227,004 B →
      2.710 → 2.931 GB, +221 MB = 10 %).
      **Four constraints, pre-gathered 2026-11-29 for the (b) route (kept for the record; constraint 4
      no longer binds, since no `admission_headroom` change is proposed):**
      1. **It is NOT "delete the `reusable_pool` term".** That term is itself a FIX (bug 11a, 2026-08-16) with
         on-device evidence in `admission_headroom`'s own docstring (`vram_plan.py:839-851`): without it this
         function "saw 4.09 GiB and refused a request needing 4.88, while 1.57 GiB sat reusable in the pool --
         and the same prefill SUCCEEDS in 63.7 s with the guard bypassed", on "essentially every multi-turn MoE
         session". Removing it re-opens 11a. The fix must separate REACHABLE pool bytes from unreachable ones.
      2. **The discriminator is already measured, twice.** D2 found **90.2 % of reserved-but-unallocated sitting
         on the DECODE-GRAPH stream**, i.e. unreachable by the allocating stream; and this arm adds **1.03 GiB
         reserved-unallocated at the OOM against a 263.85 MiB reserve** (4x shipped `main`'s arm) that still did
         not correspond to spendable VRAM. So the candidate rule is "count only pool bytes on the ALLOCATING
         stream", not a flat discount factor.
      3. **D2's four release cells must be re-validated in the same work, not after it.** A stricter admission
         can REFUSE requests that serve today, and **R1 is already RELEASED** against those cells (A, B at
         21,550 tok / `PREFIX_COMPRESS=None`; C2, D2 at 27,802 tok / `PREFIX_COMPRESS=9`; cold ttft 160.57 /
         163.60 s, peak VRAM 15.03-15.09 GB of 16). A regression there is a release regression, not a test
         failure.
      4. **~20 assertions in `tests/test_vram_plan.py` pin today's behaviour**, including the explicit 11a
         regression tests (`:1026-1062`) and the measured-trace tests (`:1118-1198`). Each one the fix changes
         needs a measured justification in its own right - re-baselining them to make a new rule pass is how
         11a would come back silently.
      **Then** this row's narrow guard (`_admit_prefix_restore`) is re-evaluated: if (b) makes admission refuse
      or resize correctly, the guard may become unnecessary and should be REMOVED rather than left as a
      second site that no longer earns its cost (it still evicts near-all of the tier per HIT - see the
      full-prompt `need` bug below).
      **Rig** (one command, no rebuild): `bash run_q1.sh none 1` from
      `.superpowers/sdd/2026-11-27-prefix-hit-restore-admission/` — the `none` arm applies NO patch, because
      `probe_instr_only.patch`'s context is the `kv.to_device(...)` line the fix rewrote. **CAVEAT, same as this
      row's older rig paragraph: BOTH rig trees are GITIGNORED** (`.superpowers/sdd/.gitignore:1` and
      `.gitignore:32` for `docs/`), so they do NOT survive a fresh clone — copy `run_q1.sh`, `d1_q1.py` and
      `prompts.json` out before relying on them, and if they are gone, rebuild from this row's cell: one pair,
      turn 1 13,925 tokens cold, turn 2 the same text plus a short suffix on the SAME `session_id` (13,940
      tokens, 13,915 matched), `MAX_SEQ_LEN=16384` / `PREFIX_COMPRESS=None` in `vaayu/server/config_local.py`
      (pristine md5 `26ea0f4ddb0c240ddeffca9f7318684b (was `caae6ccf7fd13745458e96b3e3909b79` until 2026-12-19, when V-B corrected a stale comment in it; comment-only, no knob moved)` — restore it byte-identical), under
      `systemd-run --user --scope -p MemoryMax=28G`, FOREGROUND.
      **Stop rule:** the HIT must either serve with ids identical to a cold re-prefill, or decline and serve
      in full (`prefix_hit=false`, `declines=1`) - never the CUDA OOM. Re-measure cold turn 1 in the same arm
      (do not inherit the 82.062 s PASS) and report the tier budget decode actually starts on. Until that
      passes, the D1 Task 4 ABBA block stays `[!]`.
- [ ] Where is the ceiling? 7.4 k served (row 31), 13.9 k fails 13/13 — bisect. Lower priority now that the
      mechanism is known: the ceiling is wherever `resident_bytes` crosses driver-free, so it is derivable
      rather than needing a search.


## ARCHIVE — rows closed 2026-11-27 (moved from `todo.md`)

### [x] COLD-FIRST-LONG-PREFILL-OOM — CLOSED 2026-11-27: all four release-bar cold cells SERVE; R1 released (handoff §19)

**Final state (read this first; the verbatim pre-close row follows and is HISTORICAL in everything it says is open).**
Branch `d2-cold-cell`, `8a6a1f5..e376fd9`. Suite `4382 passed, 92 skipped, 0 failed` (4474 collected). A cold boot's first long
request SERVES at: cells A, B (21,550 tok, `PREFIX_COMPRESS=None`; ttft 126.32 / 126.77 s, peak VRAM 13.85 GB); cells C2, D2
(27,802 tok, `PREFIX_COMPRESS=9`, untouched pinned config, run dirs `run-2026-11-27T04-59-25Z` / `T05-03-03Z`; `finish: "length"`,
16 tokens, ttft 160.57 / 163.60 s, peak VRAM 15.06 / 15.03 GB); and a fresh boot with TWO consecutive long requests
(`run-2026-11-27T05-06-38Z`, 129.22 / 129.05 s, refund fired before request 2's prefill). Warm 6-session: 6/6, decode mean
0.6441 vs `8cbad32` 0.6339 s/token (+1.6 %, band +-10 % fixed beforehand). Gates: dense 70B 6/6 ppl 8.87 and fused-EXL3 3/3
ppl 5.98 at `1849878` (NOT HEAD); dense 1B 6/6 ppl 11.90 at `416a31c`; ceilings 25.0 / 20.0. Stop rule that was cleared: the
first fix cost 1.70x warm TTFT on sessions 2-6 (spec §7.1 stop); fixed by refunding the cut before the next request's prefill.
Open items: see the `STILL OPEN` list in `todo.md`'s one-line row (the durable copy) and handoff §19. Corrections to this
row's own claims are in the block below.

**CORRECTIONS 2026-11-27 to the text that follows (each was measured wrong and cost someone time):**
1. "Every recorded failure raises at `build_exl3_qmatrix` under an expert injection": the FINAL raise is there; the INITIATING
   OOM is at CUDA graph `capture_end` (run D's traceback). Graph capture competes for the same bytes.
2. "Streamed dense never runs decode graphs (`_resident` is false)": FALSE. 20 of the 70B's 80 layers are pinned. Dense is exempt
   because it has NO expert tier.
3. "Whether Qwen3.6-35B captures is unverified": it CAPTURES (`pool 0.02 GB charged`), and reaches the re-base as a no-op.
4. "The 20 MiB in the traceback is the binding resource": it is an allocator SEGMENT. The real need is one 2,949,120 B
   contiguous block on the allocating stream; the largest injection group is 2,958,340 B. The effective driver-free floor for
   a 20 MiB map brackets at (25.75, 43.75] MiB, which is why "37.75 MiB free, 20.00 MiB attempted" looked contradictory.
5. Two mechanisms nobody had written down: `moe_patch.py:3435-3445` sizes prefill retention off the tier's `budget_bytes`
   (counterparts `:2013`, `:2894`); and a dead request's KV becomes cyclic garbage that a frozen gc never collects
   (`vaayu/utils.py:80`).
6. file:line references in this text and in RESULTS §3.2 / §7 (`vaayu_base.py:6371`, `decode_graphs.py:663`) have DRIFTED
   (~900 lines added by this branch); grep the symbol.

**Verbatim row as it stood at close (HISTORICAL):**

## [bug] COLD-FIRST-LONG-PREFILL-OOM — **the FIRST request after boot, at 21,551 tokens, CUDA-OOM'd at `MAX_SEQ_LEN=32768`; the same prompt succeeds once the server is warm**

**BUILD DOC (self-contained, build it cold):** `docs/superpowers/specs/2026-11-25-D2-cold-first-long-prefill-oom-design.md` — **D2 of 8.** **This row is Rudra's R1 release signal** (handoff §16.3): R1 ships when Vaayu reports a cold long first request is safe, NOT when HOST-RAM-CEILING lands.

> **START HERE, NEXT SESSION ON THIS ROW (pre-gathered 2026-11-26; the margin half is MERGED and CLOSED,
> only the COLD cell is open).** Scope: the cold cell alone. Do not re-open, re-measure or re-design the
> tier margin — it is on `main` at `8cbad32` and the warm cell is 6/6 at the shipped default.
>
> **The one failure to explain** (`run-2026-11-25T14-56-06Z`, full detail in the `[bug]` bullet below and in
> commit `10d7e2f`'s message): one boot, flash, pinned `MAX_SEQ_LEN=32768`, `PREFIX_COMPRESS=None`, ONE
> 21,550-token request as the very first request. The 43-chunk prefill COMPLETES; the OOM is on the FIRST
> DECODE forward, inside decode-graph capture, at `build_exl3_qmatrix` on `model.layers.36`: **20.00 MiB
> wanted, 37.75 MiB free, 13.93 GiB allocated, 944.04 MiB reserved-but-unallocated.** Not prefill, not host
> RAM (`peak_rss_gb` 14.25 against a 28 GiB cap, PSI 0.00), not H1, not the expert tier being too small.
>
> **Three candidate mechanisms, none yet priced. Rank them with numbers before building anything:**
> 1. **The tier fills inside the running request's own reserve.** The first decode token re-grows the tier
>    (`vram=0hit/344miss/0evict`) and the host arena goes `0.00GB/9.12GB` -> `4.41GB/9.12GB` on that same
>    token. `vaayu/elastic_tier.py` already encodes "size the tier to the request that is running", but it is
>    **OFF on MiniMax** because decode graphs own the pool — so the rules exist and the wiring does not.
>    This is the mechanism the row has named as primary; it has not been measured.
> 2. **Decode-graph capture is itself the peak.** `decode_graphs.py:550 _checked` runs the captured step AND
>    (`:553`) an eager reference of the same layer, and capture allocates into a private pool. A peak that
>    only exists during capture would be invisible to any plan that prices steady-state decode.
> 3. **Fragmentation.** 944 MiB reserved-but-unallocated here against only **113-139 MiB** in the warm
>    failures — so the cold path carries a component the warm one did not. PyTorch's own suggestion in the
>    traceback is `expandable_segments:True`; `cuda_allocator_partial_free` (memory) says that allocator
>    returns VRAM only in fully-free 20 MiB units, which is the same unit as the failing request.
>
> **Hard constraints, all of them already paid for:** (a) do NOT buy this cell by growing the margin — that
> trades Rudra's decode throughput against an unnamed mechanism, and handoff §18.3 has already promised them
> we would not; (b) do NOT change what `max_seq_len` advertises or the pinned-config boot dies on exit 3;
> (c) MiniMax is one of only TWO covered MoE forwards, so anything built here must hold on fused-EXL3
> (Qwen3.6-35B) too, and CLAUDE.md §5 forbids a model number in the fix; (d) **one change per measured run.**
>
> **Reproduction, ready to run:** `docs/superpowers/specs/2026-11-25-D2-artifacts/d2_cold.py` (it is
> `d2_arm.py` with the warm-up and session loops removed; prompt byte-identical to the warm arm's). GPU work
> runs FOREGROUND (`gate_scope_and_reaper`). **`requests.jsonl` is the only oracle — the driver's own stdout
> LIES**, because its first-content test matches an SSE heartbeat chunk and once reported 6/6 while 5 of 6
> sessions had died. n=1 today; the cell is deterministic so far but has never been repeated.
>
> **Two cells still unrun that bear on this:** the cold request at `PREFIX_COMPRESS=9` (packing has carried
> every warm arm, so it may carry this one and would locate the mechanism), and anything under **sdpa** —
> whose `S_max` (~26.1-26.6k) refuses the pinned 32768, so it needs a config decision, not just a run.
> **Standing confound:** rustdesk (pid 426218) held **148.32 MiB** of GPU memory through the failing run,
> named in the OOM text — 148 MiB against a 37.75 MiB margin. Decide whether to kill it and say which way
> the arm ran.

Found 2026-11-24 as a confound while running HOST-RAM-CEILING's A/B, and it is a separate defect.

**What happened.** Fresh boot (`run-2026-11-24T12-52-41Z`, flash, 32768, plan validated `S_max=32768`,
reserve 8.56 GiB, tier 3.28 GB). First request ever: 21,551 tokens, 43 chunks. It ran 133 s of prefill
then died at layer 29:

```
RuntimeError: CUDA OOM on model.layers.29. Not retried: the layer had already written this
sequence's cache, so a second run would corrupt it; the KV cache is not truncated to make room
torch.OutOfMemoryError: Tried to allocate 20.00 MiB. GPU 0 has 15.48 GiB total, 14.38 MiB free
  (loader_strategy.py:402 build_exl3_qmatrix -> t.to(device) for an expert's tensors)
```

The NEXT request was then refused by admission with `VramPlanError: ... The largest context that fits
RIGHT NOW is max_seq_len=8192` — i.e. the failed request left the allocator holding the reserve.

**PREMISE CORRECTED 2026-11-25 — the boot-order argument is CONFOUNDED.** This paragraph used to read
"Why it is boot-order, not size", arguing that the identical 21,551-token prompt succeeded six times in a
row on a server that had first served four 3.3 k-token requests, with an identical VRAM plan. The VRAM
plan was identical; **`PREFIX_COMPRESS` was not.** The six successes ran `prefix_compress=9` and the cold
failure ran `prefix_compress=None`, so the comparison crosses a changed variable and cannot establish boot
order as the cause. Measured across five runs (env.json `config.prefix_compress` against requests.jsonl
rows with `prompt_tokens > 18000` and `finish != "error"`), all at `MAX_SEQ_LEN=32768` under
`flash_attention_2`, spanning two commits:

| run | `prefix_compress` | long sessions | served |
|---|---|---|---|
| `run-2026-11-24T12-02-16Z` | 9 | 6 | **6** |
| `run-2026-11-25T07-17-14Z` | 9 | 10 | **10** |
| `run-2026-11-24T12-52-41Z` (this row's own run) | None | 3 | 1 |
| `run-2026-11-24T12-59-09Z` | None | 1 | 1 |
| `run-2026-11-25T07-45-35Z` | None | 10 | 1 |
| `run-2026-11-25T08-05-42Z` | None | 3 | **0** |
| `run-2026-11-25T08-20-57Z` | None | 3 | 1 |

**RECOUNTED 2026-11-25, and the first count was wrong in BOTH directions.** This block first said
"Packed 16/16, uncompressed 3/16". The packed side is right (16 of 16 across 2 runs). The uncompressed side
was not: it omitted `12-59-09Z` and `08-05-42Z`, and a per-run "served 1 of 3" ratio counts
post-cascade rows and `VramPlanError` admission refusals — which never ran a forward pass — as if they were
independent trials of the mechanism. **Uncompressed is 4 of 20 long requests across 5 runs**, and the
honest, sharper form of the finding is this: **no uncompressed run has EVER served a second long request.**
Packed has served 6 and 10 in a row. Verified twice, independently, by parsing every `env.json` on disk
against its `requests.jsonl` (prompts over 18,000 tokens, `finish != "error"`). Boot order is not ruled out as a contributing factor, but it is not
what the evidence on disk separates: `prefix_compress` is. What survives unchanged from the original
argument is the cold run's telemetry, `expert_cache=0hit/14896miss/0evict usage=0.00GB/9.12GB` — the host
arena was empty and the expert VRAM tier was filling WHILE the prefill transient peaked.

**Reproduced 2026-11-25 at `e49081b` while attributing D1's store OOM** (`run-2026-11-25T08-20-57Z`): same
`build_exl3_qmatrix -> t.to(device)` signature at `model.layers.0`, 20.00 MiB wanted, 18.12 MiB free, on a
WARM server after four warm-ups and one served 21,551-token session. **So this defect is not specific to a
cold boot** — the second distinct long session fails too.

**Why it matters more than it looks.** This is exactly the shape of an agent's first request after a
restart — and Vaayu restarts itself 5 s after every OOM kill (HOST-RAM-CEILING), so a crash-loop can
convert into a second, different failure that the client sees as a 500.

**H1 — FOUND 2026-11-25 while auditing the D2 doc, and it may close this row without any fix.** The
`prefix_compress` discriminator above is measured ENTIRELY on code carrying a defect D1 has since fixed.
`PrefixCacheStore.store()` branches on compression (`prefix_cache.py:199-206`): `compress_bits is None`
calls **`cache.to_cpu()`**, while 9 calls `compress_cache(...)` and **never enters `to_cpu()`**. Until
`be2aa25` (14:19 today) `to_cpu()`'s compaction materialised each layer ON THE DEVICE
(`vaayu_base.py:2039`) — 44 MiB in nobody's budget, the allocation that raised the 44.00 MiB OOM from
`prefix_cache.py:200 store()` in `07-45-35Z`. **`be2aa25` + `4044eb1` removed it, and every uncompressed
run in the table above predates them** (latest `08-20-57Z` at `e49081b`; each run's commit read from
`env.json`'s `vaayu.commit`). So the packed arm's survival has a mechanism that is no longer in the code,
and the uncompressed shape has NEVER been measured with a zero-device-byte park. **Also killed a tempting
alternative: a prefix HIT is not what carried the packed arm** — every long request in BOTH arms logs
`prefix_hit: true` at TTFT 123.6-133.2 s, i.e. a full 21.5 k prefill (law predicts ~144 s), so the packed
arm served ten full prefills back to back at the same size as the arm that died.

**Tasks**
- [x] **1b DONE 2026-11-25 — H1 is REFUTED: 1 of 6.** At `main` `c4bb575` (clean), `prefix_compress: null`,
      flash, 32768, 4 warm-ups + 6 distinct 21,548-token sessions, 28.0 GiB scope. Session 1 served 16
      tokens (ttft 122.57 s); **sessions 2-6 each completed their 43-chunk prefill and then died**, same
      signature five times: `build_exl3_qmatrix -> t.to(device)`, **20.00 MiB wanted against 21.75 MiB
      free, every time**, layers .1/.1/.1/.0/.1. So D1's park fix did NOT cover this row, and the
      `prefix_compress` correlation above stands un-explained. Evidence:
      `docs/superpowers/specs/2026-11-25-D2-artifacts/h1-RESULTS.md`, `logs/run-2026-11-25T10-38-35Z`.
- [x] **THE ROW'S NAME IS NOW DOUBLY WRONG, and this is the run's most useful finding: the OOM is NOT in
      prefill and NOT cold.** Prefill COMPLETED on all six (125.7-128.1 s, 43 chunks, compute ~117 s);
      the OOM lands on the **first decode forward**, through
      `vaayu_base.py:6511 -> decode_graphs.py:519 run -> :419 replay -> moe_patch.py:2061 sparse_forward
      -> :1976 _load_inject_run -> :1328 _inject_expert_weights -> loader_strategy.py:402`. And the host
      expert arena was WARM from the first long request (`usage=8.82GB/9.12GB` in every summary), so §4's
      cold discriminator (`0hit/14896miss usage=0.00GB/9.12GB`, died at layer 29) is ABSENT here — this
      run reproduces `08-20-57Z`'s WARM shape. **Not fragmentation:** 14.71-14.74 GiB allocated by PyTorch
      against only 113.92-142.12 MiB reserved-but-unallocated. Keep the row's NAME for pointer stability
      (it is cited in the handoff and five docs) and read it as a label, not a mechanism.
- [x] **D1's fix holds on this shape, and host RAM is not the limit here** — 905 samples at 1 Hz:
      peak `memory.current` **19.99 GiB against the 28.0 GiB cap**, `anon` max 8.64, `shmem` max 11.12,
      **swap 0, PSI some avg10 max 0.00**. 8 GiB of headroom, no kill of any kind.
- [x] **Plan line at this boot** (free VRAM 12.51 GB at load, the LOW end of the 12.71-12.72 band
      `config_local.py` records): protected pin demand 3.26 GiB; `max_seq_len=32768` validated against
      `S_max=32768`; reserve 8.56 GiB of which KV 7.75; pinning budget 4.26 GiB; expert cache ceiling
      6.40 GiB; 3 fully-pinned + 62 non-expert-pinned, 3.60 GB; **expert VRAM cache 3.3 GB (~374 experts),
      restricted to the first 46/62 MoE layers** (budget 3.3 GB < 4.4 GB working set); prefix cache 12.36
      GB budget; **elastic tier OFF (decode graphs), 5.06 GiB of the reserve stays unlent**; decode-graph
      pool 0.00 GB charged to the tier.
- [x] **MEASUREMENT TRAP, worth more than the run — the driver's own stdout reported SIX SUCCESSES.**
      `d1_arm.py`/`d2_arm.py`'s first-content test is `'"content"' in line`, which **matches an SSE
      heartbeat chunk** (`wire`: `chunks_sent 14, heartbeats_sent 12`), so every failing session printed
      `chunks: 16, first_content_s ~10.04`. Trusting the driver would have reported the exact opposite
      answer. **`requests.jsonl` is the oracle.** Related: on a failed row `ttft_s` (125.70-128.12 s) is
      **time-to-FAILURE**, not time-to-first-token — it sits within 0.4-0.7 s of `wall_s` with
      `tokens: 0`. And `prefix_hit: true` on these rows is matching only **39-41 of 21,550 tokens** (the
      system prompt), so nothing here is a reuse measurement.
- [x] **CONTROL + INSTRUMENTED PAIR DONE 2026-11-25 — the `prefix_compress` discriminator is REAL and
      survives `be2aa25`: packed 6/6, uncompressed 1/6, matched pair at `93fc758`.** Same commit, same
      box, back to back, byte-identical prompts (the driver derives the body from `sess{i}x`, which
      excludes the arm tag), identical plan lines, load-time free VRAM 12.51 GB in both. Arm P
      `logs/run-2026-11-25T11-30-54Z`, Arm U `logs/run-2026-11-25T11-50-18Z`, write-up
      `docs/superpowers/specs/2026-11-25-D2-artifacts/control-RESULTS.md`, device samplers
      `d2-p-device.csv` (995 samples) / `d2-u2-device.csv` (921), 0 read errors. Arm U reproduces H1 to
      the digit (20.00 MiB wanted, 21.75-23.75 MiB free, layers .0/.1, 14.71-14.73 GiB allocated,
      125-139 MiB reserved-but-unallocated) -> **n=2 for the uncompressed shape; the packed 6/6 is n=1.**
- [x] **THE 20 MiB INJECTION IS THE VICTIM, NOT THE CAUSE — half the hypothesis is killed.** SUPPORTED:
      nothing budgets the per-injection H2D staging (no plan term covers it; reserve 8.56 GiB of which KV
      7.75, pinning 4.26, expert ceiling 6.40 -> tier 3.32). **KILLED: "the tier fills to its ceiling
      during session 1."** The tier saturates during **warm-0**, the first 1500-token request, in BOTH
      arms (`vram=0hit/368miss/0evict` on its first decode token, `439hit/297miss/292evict` on its
      second; `evict == miss` in 142/160 P and 71/90 U summaries after that), and tier size is plan-fixed
      and logged identically in both. In Arm P those same unbudgeted injections run 339-350x per token
      for six long sessions and ALL succeed. **So the deficit is ~20 MiB of slack at the peak, not a
      tier that grew.**
- [x] **WHAT ACTUALLY DIFFERS: a sub-second transient at the prefill -> decode boundary, ~1.4 GiB bigger
      uncompressed.** Steady prefill footprint is the SAME in both arms (median 13.35-13.45 GB used).
      `peak_vram_gb_process` **14.1292 on all six Arm P sessions vs 15.8042-15.8130 in Arm U**. Device-free
      MiB (1 Hz): after load 11932 both; after session 1 **P 2742 / U 6754**; after session 2 P 3054 /
      U 7272; run minimum **P 1456 / U 20**. Arm U releases ~5 GB BETWEEN long requests (idle 8.2-8.8 GB)
      and re-acquires it; Arm P holds 12.4-13.5 GB idle. **The arm with the HIGHER idle footprint has the
      LOWER peak** — the release/re-acquire churn is the cost. Arm U's session 1 (the one that SERVED)
      ran ten consecutive seconds at **20-54 MiB free**; `d1-u2-4`'s sampler minimum was 1306 MiB and it
      still OOM'd, so the fatal spike is BELOW 1 Hz. At the first decode token of every long Arm U
      session the tier reports `0hit/368miss/0evict` — a signature that appears exactly ONCE in all of
      Arm P (cold warm-0) — i.e. **the uncompressed arm pays a 368-miss tier refill on every long
      request**, which is also a perf cost, not only a crash risk.
- [x] **Code read 2026-11-25, narrowing the churn (NOT yet proved to be the mechanism):** the two store
      branches differ in what they do to the LIVE cache — `store()` uncompressed calls `cache.to_cpu()`,
      which moves the live cache's tensors to host, while `compress_cache()` builds a separate packed
      host container. The batch-path reclaim that evicts the tier (`vaayu_base.py:7503`
      `evict_until_free`) is N>1 only and is NOT reachable at the server's N=1, so whatever empties the
      tier between Arm U's requests is something else. **External `nvidia-smi` cannot separate torch
      `reserved` from `allocated`** (shutdown reserved went the other way: P 12.85 -> 7.66 GiB, U
      14.85 -> 7.25), so settling this needs torch's own counters per request, i.e. a throwaway probe.
- [x] **Two confounds, recorded not buried.** (1) rustdesk held exactly **148 MiB** of GPU in all 1916
      samples of both arms and never moved — constant, so not the explanation, but **6.7x the 22 MiB
      shortfall**; do NOT kill it (it may be the user's own session). (2) The HOST-RAM columns are NOT
      like-for-like and must not be read as "packed costs more RAM": P peaked 24.366 GiB with 3.78 GiB
      swap touched and PSI 0.72, U 20.546 GiB with swap 0 and PSI 0.00 — but P completed six long
      requests and six prefix stores where U completed one. Neither came near the 28.0 GiB cap; neither
      was killed. Arm P also hit `[Vaayu-Prefix] WARNING: prefix pool over capacity` at session 4 and
      **still served sessions 4-6**, so pool pressure is not the killer either.
- [x] **`server.log` CANNOT time-place anything inside a request** — a request's whole log block is
      buffered and flushed with one timestamp at request end (every `d1-u2-0` line reads
      `11:54:50.144Z`). An external sampler was the only time-resolved source. Carry this into any future
      probe on this row.
- [ ] **SUPERSEDED by the pair above: the packed arm at `main`.** Same cell, same boot shape,
      `PREFIX_COMPRESS=9`. Nobody has run packed at or after `be2aa25` either. If packed ALSO dies at
      20 MiB now, the `prefix_compress` correlation is dead and this row is pure VRAM accounting; if it
      serves 6/6, there is a real store-path -> device-VRAM mechanism that must be understood BEFORE a fix
      (candidate: uncompressed `store()` calls `cache.to_cpu()` and so frees + reallocates the device KV
      ring between requests, while `compress_cache()` leaves the live cache alone — UNTESTED).
- [x] **CONFIRMED-AND-CORRECTED by `d2-tier-margin` (prime suspect below).** **Then instrument (task 3), sharpened by 1b:** sample driver-free VRAM (after `empty_cache()`),
      torch allocated/reserved, and the tier's `usage=x/y` **per request across sessions 1 -> 2**, in both
      arms. Session 1 serves in EVERY arm on record; what grows before session 2's first decode is the
      whole question. Prime suspect, derived from the plan line: the tier fills to its 3.3 GB ceiling
      during session 1, and nothing budgets the **per-injection H2D staging** (20 MiB) that
      `build_exl3_qmatrix` needs on a miss — the s42 trap (`s42-residency-first-vram-basis`) one level
      down. Confirm or kill it with numbers, do not build against it.
      -> RESULT: the staging is real, but the 20 MiB is the allocator's large-pool segment, not a tensor
      group; the measured largest group is 2.821 MiB on MiniMax (see the D2 block below).
- [ ] **Confound to carry, not bury:** rustdesk (pid 426218) held **148 MiB of GPU memory** for the whole
      run, named in the OOM text. Constant across this arm and the §4 runs, but it is 148 MiB against a
      **22 MiB** failure margin, so "unchanged" is not "negligible". Decide whether to kill it for the
      next arm, and say which way the arm was run.
- [~] **HALF DONE: warm uncompressed cell ran (6/6, `run-2026-11-25T14-09-05Z`); the cold cell at
      `PREFIX_COMPRESS=9` is still UNRUN.** **FIRST, run the two cells nobody has run** (they decide whether this row is about boot order at
      all): the warm six-session shape at `PREFIX_COMPRESS=None` (= task 1b), and the cold single-request
      shape at `PREFIX_COMPRESS=9`. -> verify: the split above (packed 16/16 across 2 runs; uncompressed 4/20
      across 5, never a second long request in any of them) either survives or collapses. Until both
      exist, do NOT describe the defect as boot-order.
- [~] **DONE for flash (cold OOMs, warm passes); sdpa UNRUN, so this is HALF done** — sdpa's `S_max`
      (~26.1-26.6k) would refuse the pinned `MAX_SEQ_LEN=32768` (exit 3), and changing that pin was out of
      scope. Marker corrected from `[x]` 2026-11-26: the flash half is real, but a row that reads done on an
      unrun kernel is how a later session skips it. Reproduce deliberately: boot, send ONE request at
      ~20-22 k tokens as the first request, both kernels. -> verify: it OOMs cold and passes warm, with the
      plan line identical. **The old NOTE here — "passes warm is now in doubt, it has only ever been observed
      at `PREFIX_COMPRESS=9`" — is SETTLED and no longer in doubt:** the warm six-session cell served **6/6 at
      `PREFIX_COMPRESS=None`** after the tier margin (`run-2026-11-25T14-09-05Z`), so warm passes at the
      shipped default. Only the COLD cell still fails.
- [ ] Then decide where the charge belongs: the expert VRAM tier should not be able to fill into the
      prefill reserve of the request that is running (compare `elastic_tier.py`'s rules, which are OFF
      on MiniMax because decode graphs own the pool), or admission must charge the cold-tier case.
- [ ] Until then: do NOT claim `MAX_SEQ_LEN=32768` is safe for a cold long first request. The handoff
      (section 14) tells Rudra the ceiling is 32768; that number is only verified warm.

**THE MARGIN IS BUILT, MEASURED AND PARTLY SUFFICIENT — branch `d2-tier-margin`, 2026-11-25.** Five commits:
`468a5a0` (pure `tier_margin_bytes`), `9210b2e` (`largest_injection_group_bytes`), `167d804` (+`debec18`)
(the margin wired into `expert_vram_budget_for` at both load-time call sites, plan line now prints
`tier margin=`), `c787585` (`warn_tier_lost_to_margin`, fires only when the margin is the CAUSE). Design
`docs/superpowers/specs/2026-11-25-D2-cold-first-long-prefill-oom-design.md` §5.1; plan
`docs/superpowers/plans/2026-11-25-D2-tier-margin.md`; results
`docs/superpowers/specs/2026-11-25-D2-artifacts/margin-RESULTS.md`. §8: **NO KNOB** (correctness, not policy),
plumbed at both sites, reachable at N=1 on every MoE CUDA load, not banked.

| cell | before | after |
|---|---|---|
| warm, 4 warm-ups + 6 x 21.5k, `PREFIX_COMPRESS=None` | **1 of 6** | **6 of 6** (`run-2026-11-25T14-09-05Z`) |
| same, `PREFIX_COMPRESS=9` | 6 of 6 | **6 of 6** (`run-2026-11-25T14-27-01Z`) |
| **COLD: ONE 21.5k request as the FIRST request, no warm-ups** | never run | **NOT SERVED** (`run-2026-11-25T14-56-06Z`) |

Verified on the raw oracle (`requests.jsonl`, `prompt_tokens>18000`, `finish != "error"`), not off a driver's
stdout. Plan line: `expert cache ceiling=6.40 -> 6.20 GiB; tier margin=0.20 GiB`, tier **3.3 GB/~374 experts ->
3.1 GB/~349**, partial caching 46/62 -> 43/62 layers. **Advertised `max_seq_len` unchanged at 32768**
(`validated against S_max=32768`), no `VramPlanError`, so the pinned-config boot is intact. Peaks fell by about
the margin (packed 14.1292 -> 13.9161 GB; uncompressed 15.804/15.813 -> 15.591/15.624). Suite
`4323 passed, 92 skipped, 0 failed` (4415 collected); all three gates green, ppl 11.90 / 8.87 / 5.98 unmoved.
**Decode price is NOT resolvable at this n, bound +-1.1 %** (+0.69 % at 1500 tok, -0.52...-1.09 % at 21.5k; arm
order reversed vs the control, so no sign is claimed).

**IT PASSES ON THE HARDWARE FLOOR, NOT ON THE DERIVATION — and this corrects the spec AND two earlier claims
in this row.** Measured largest injection group: **2.821 MiB on MiniMax-M2.7, 0.755 MiB on Qwen3.6-35B**, so
the derived term is ~40 MiB against the 204.80 MiB floor and **never binds on either on-disk MoE model** (it
binds only above 180.00 MiB). **The 20.00 MiB in every traceback is the CUDA allocator's large-pool SEGMENT,
not a tensor group** — so this row's earlier "the group is >= 20 MiB" and the §5.1 sentence it came from were
both wrong, and are corrected in the doc. The derivation stays (CLAUDE.md §5 forbids assuming a model's
numbers, and it binds on a big-expert checkpoint) but it is **inert today** and must not be cited as the thing
that works.

- [x] **Margin built, warm cell FIXED, and MERGED TO `main` 2026-11-26 as `8cbad32`** (`--no-ff`, matching
      D1's merge style); branch `d2-tier-margin` deleted at `9e73cfb`. Suite on the MERGED tree:
      `4323 passed, 92 skipped, 0 failed` (371.92 s) — the floor line above. **Re-audited against disk and
      the raw logs 2026-11-26 before merging, nothing taken from an earlier session's word:** the two
      margined call sites' enclosing guards re-derived (the real tier-sizing site at `vaayu_base.py:3625-3638`
      is inside `if self.running_device.startswith("cuda") and self.is_moe:` at `:3271`, so dense never
      reaches it; the derivation + plan print at `:3086-3101` is under the CUDA-only guard, so a DENSE CUDA
      load does derive and print `tier margin=` — verified cosmetic, `_expert_budget_planned` is read at
      exactly one line, `:3101`'s print, and nowhere else); `self._expert_offset_index = None` at `:2841`
      precedes its use at `:3092`, so dense cannot `AttributeError`; the two injection-group figures
      RE-MEASURED off the engine's real `splitted_model/` checkpoints (2.821 MiB / 0.755 MiB, floor binds
      both); and the 1/6 -> 6/6 and cold-failure cells re-derived from `requests.jsonl` + the raw traceback.
      **Not pushed** — `main` is 14 commits ahead of `origin/main`.
- [bug] **THE COLD FIRST LONG REQUEST STILL FAILS, so this row is NOT closed and R1 STAYS HELD.**
      `run-2026-11-25T14-56-06Z`: one boot, flash, pinned 32768, `PREFIX_COMPRESS=None`, ONE 21,550-token
      request as the very first request, no warm-ups -> `finish: error`, `tokens: 0`, `ttft_s` 125.6 (which is
      time-to-FAILURE, not TTFT). **Cold is PROVEN by telemetry, not assumed:**
      `expert_cache=0hit/14803miss/0evict hit_rate=0% usage=0.00GB/9.12GB`, `cache=0hit/0miss`,
      `vram=0hit/0miss/0evict`, and `prefix_hit=false` with `prefix_match_tokens=0` — the only such row in the
      series. It streamed **131.56 GB** for that one prefill (`gb_tok=131.56`, `expert_disk=11.8s`,
      `compute=113.7s`). The 43-chunk prefill COMPLETED; the OOM is on the FIRST DECODE forward, inside decode-graph
      capture (`vaayu_base.py:6577/6597 forward` -> `decode_graphs.py:530 run` -> `:550 _checked` / `:553`
      eager reference -> `:618 _capture` -> `moe_patch.py:2061 sparse_forward` -> `:1976 _load_inject_run`
      -> `:1328 _inject_expert_weights` -> `persist/loader_strategy.py:402 build_exl3_qmatrix`
      `t.to(device)`): `CUDA OOM on model.layers.36`, 20.00 MiB wanted, **37.75 MiB free**, 13.93 GiB
      allocated, **944.04 MiB reserved-but-unallocated** (the warm failures showed only 113-139 MiB, so the
      cold case carries a fragmentation component the warm one did not; PyTorch suggests
      `expandable_segments:True`), rustdesk 148.32 MiB. Host RAM was NOT a factor (`peak_rss_gb` 14.25,
      cgroup peak 13.74 GiB, PSI 0.00, against a 28 GiB cap). The host expert arena reached 4.41 GB of its
      9.12 GB BUDGET on the decode token (token summaries `usage=0.00GB/9.12GB` then `usage=4.41GB/9.12GB`).
      The 0.20 GiB margin does not cover this. Durable record: commit `10d7e2f` (its message carries the
      full cold-cell record; the `logs/` path is gitignored). Driver `d2_cold.py`
      (`d2_arm.py` with the warm-up and session loops removed; prompt byte-identical to the warm arm's). n=1.
- [ ] **NEXT: the cold cell needs the tier-vs-running-request charge (the "decide where the charge belongs"
      bullet below), NOT the churn.** Do NOT grow the margin to buy this cell: that trades Rudra's decode
      throughput against a mechanism nobody has named. The release/re-acquire churn still measurable after the
      fix — ~6.5 GB released between long requests, a cold-tier re-grow (`vram=0hit/344miss/0evict`) on the
      first decode token of each request, and a 1.71 GB arm-to-arm peak gap — is the design for requests 2..N
      (spec §5.1's fourth option, "stop the churn"). It CANNOT close the cold cell: on a cold boot the tier
      starts empty whatever the release policy, so the ~344-expert fill on the first decode token happens
      regardless (`margin-RESULTS.md`: every warm session re-reads `vram=0hit/344miss/0evict` too). Second,
      separable CANDIDATE for the cold cell, not a conclusion: the 944.04 MiB reserved-but-unallocated at the
      prefill -> decode boundary (fragmentation).
- [ ] Residual risks recorded with the fix: slack is now ~0.21 GiB and the fatal transient is **sub-second**
      (below a 1 Hz sampler), so any later change adding >190 MiB at the prefill -> decode transition re-opens
      this; host RAM peaks **27.2 GiB of the 28 GiB cap** in both warm arms (PSI 0.98), independent of this
      fix; **sdpa is UNRUN** (its `S_max` is ~26.1-26.6k, so the pinned `MAX_SEQ_LEN=32768` refuses the load,
      exit 3 — changing that pin was out of scope).

---

## ARCHIVE — rows closed 2026-11-24 (moved from `todo.md`)

### [x] EMPTY-BREAKDOWN-STOP — closed NOT A DEFECT; the 3 tokens were the word `DONE`

## [bug] EMPTY-BREAKDOWN-STOP — **a `breakdown` request got a 3-TOKEN completion with `finish=stop`, twice on 2026-11-24, and it silently killed a 46-minute Rudra run**

**Evidence (Vaayu's own telemetry, two different runs, same stage):**

| when (IST) | session | prompt tok | output tok | match | finish | stream |
|---|---|---|---|---|---|---|
| 11:54:47 | `db232c9cc989-breakdown` | 4479 | **3** | 813 | stop | true |
| 14:11:23 | `ae00fb793f2d-breakdown` | 4249 | **3** | 813/895 chain | stop | true |

Served cleanly both times — no error, no cancel, no truncation, `finish=stop`. Rudra independently
reported run `ae00fb793f2d` (leg3-main try 2) as **"failed with 0 tasks planned — no provider error at
all"**; its last request is the 14:11:23 row. Both observations are correct: the model stopped after
~3 tokens. In the 11:54 case the run survived only because an earlier breakdown call had already
succeeded (11:40:23, 185 tokens).

**Candidate cause, to test FIRST:** `ENABLE_THINKING=False` on this box, and MiniMax-M2.7's chat
template **hard-codes an open `<think>`** which Vaayu closes on the model's behalf
(`server/config.py` ENABLE_THINKING note). A 3-token answer plus a clean stop is the shape that
interaction would produce. Both failures are on the SAME stage at ~4.2-4.5 k prompts, which argues
for a prompt-shape trigger rather than chance.

**Vaayu cannot read the 3 tokens** — `logs/` carries no completion text by design
(`logs-are-a-support-artifact`). So this must be reproduced directly, not mined from logs.

**Tasks**
- [ ] Reproduce: a ~4.3 k-token prompt of the breakdown shape through the server, `ENABLE_THINKING`
      False then True, and read the actual completion. -> verify: the 3-token stop reproduces, and
      whether the thinking flag changes it.
- [ ] If it is the `<think>` closing: fix on the Vaayu side and gate it (both on-device MoE targets).
      If it is the model answering badly: say so, close, and hand it to Rudra as a retry condition
      (handoff Q14/Q15 already ask whether breakdown can retry a suspiciously short completion).

**Why this may outrank RUDRA-CTX-COMPACTION:** compaction costs 19 % of a run's wall clock; this costs
the WHOLE run (46 min, 0 tasks planned) and does it silently, with every health signal green.

**CLOSING EVIDENCE, 2026-11-24 (Rudra's reply, handoff sections 15.1 and 15.2).** Both completions were
the literal word `DONE`, read from Rudra's archived debug logs. It is a sentinel Rudra's own prompt asks
for, at `agent/planner_agent.py:1305` (also `:1323`, `:1342`):

    "Every task is finished. Is anything missing before we stop? "
    "Call add_tasks if so; otherwise reply DONE and stop."

So a 3-token `finish=stop` on that prompt is the DESIGNED path — not a truncation, not an empty
`<think>`, not a `</think>` artefact. Vaayu's candidate cause (`ENABLE_THINKING=False` against MiniMax's
hard-coded open `<think>`) is REFUTED and nothing was built.

**The two cases were NOT the same event**, which is the lesson worth keeping. In Vaayu's telemetry they
were indistinguishable (ptok 4479 / 4249, out 3, `finish=stop`, `stream=true`). In fact:
`db232c9cc989` at 11:54:47 was **CORRECT** — three tasks had just completed and the `ledger_empty`
re-consult rightly answered that nothing was missing; that run finished green. `ae00fb793f2d` at
14:11:23 was the planner **giving up** after talking itself into a dead end (the planner stages
deliberately hold no MCP tools; the coder holds them) and using the same sentinel to stop. Vaayu served
both perfectly.

**Vaayu's proposed fix was also wrong, in a way worth remembering:** handoff Q15 suggested retrying on a
completion that is short relative to its prompt. That would have retried leg1's legitimate `DONE` on
every successful run, at ~45-100 s each on this box. The sound condition is semantic — `DONE` (or any
completion calling no tool) **with an empty ledger** — and it is Rudra's to build, filed on their side.

**Re-open condition:** a 3-token `finish=stop` on a prompt that does NOT instruct a sentinel. That would
be a different finding and this row's evidence would not cover it.

## ARCHIVE — closed batching-sweep rows (moved from `todo.md` 2026-10-14)

The N>1 batching sweep through the server. Harness for every row: `plans/probes/p10e_server_ab.py` — boot the
server at `MAX_BATCH_SIZE=1` (serial: concurrent clients queue) vs `=2` (batched), `ATTN_IMPLEMENTATION=sdpa`
(batching is inert on flash), prefix cache ON (server default), 2 concurrent clients; `aggregate_timed_wall` =
max of the two clients' walls; `batches_run>0` from `/health` confirms a real batch formed; a warm-serial control
kills arm-ordering/page-cache confounds; restore `config_local.py` and leave no server running after.

**KEY RESULT (the rule the sweep established):** on a streaming engine, N>1 batching **HELPS when the lanes SHARE
the bytes streamed off disk** (dense: all lanes use identical weights, so one layer read serves both lanes in
prefill AND decode) and **HURTS when they DIVERGE** (MoE: two lanes route to different experts, so the batch must
stream the routing UNION, ~2× the expert bytes, per chunk). Batching is therefore NOT dead engine-wide — dead for
the on-disk MoE forwards, live for dense. This rule drives S56's `batching_helps` hint.

- **S52 — retest #37 (Qwen3-Next-80B-A3B-AWQ), CLOSED 2026-10-14.** RESULTS:
  `docs/2026-10-14-S52-batching-retest-RESULTS.md`. (1) array-of-parts ingress fix confirmed shipped (`645da6a`,
  `schemas.py:44-74` + `tests/test_server_schemas.py:121`, 23 passed). (2) recurrent-lane corruption **REFUTED
  bitwise** — on-device N=2 `batched_generate` per-lane output byte-identical to N=1 serial incl. the left-padded
  lane; the raw-`<tool_call>`-text symptom is no located defect (batched finalize parses tool calls like serial;
  app.py suppression uniform) → spun out as `(2-open)`. (3) prefix cache + batched recurrent decode = PERMANENT
  design limit (`vaayu_base.py:7362-7379`). (4) VRAM admission caps width-2 below agent-realistic context on 16 GiB.
  (5) **#37 DEAD for Qwen3-Next on 16 GiB** (recurrent prefix-cache conflict + VRAM ceiling; engine decode is
  correct). Re-open needs a larger card AND recurrent-prefix support in `batched_generate`. Verdict folded into
  `documentation/server.md §6.3`. Verdict is linear-attention-specific.

- **S53 — MiniMax-M2.7 (MoE EXL3, module-list, streamed experts), CLOSED 2026-10-14.** RESULTS:
  `docs/2026-10-14-S53-minimax-server-batching-RESULTS.md`. 4.15k prompt, cold, `max_seq_len=8192`:
  serial ~120 s (warm control 121.9 s) vs batched 199.9 s (`batches_run=1`, width-2) = **0.60× (1.67× SLOWER)**.
  Cause: disk-bound expert streaming + batched chunked prefill reads the 2-stream routing union per chunk
  (`vaayu_base.py:7507-7511`). The old engine-level +1.606× (prefix OFF, 2026-09-08) does NOT survive to the server.

- **S54 — Llama-3.3-70B-Instruct (dense EXL3 4.5bpw, streamed), CLOSED 2026-10-14.** RESULTS:
  `docs/2026-10-14-S54-dense-server-batching-RESULTS.md`. 1.5k prompt, cold, `max_seq_len=8272`:
  serial ~214 s (cold 216.7 / warm 211.6) vs batched 171.8 s (`batches_run=1`, width-2) = **1.25× FASTER**. Cause:
  dense lanes share identical weights → one layer read serves both lanes → no union penalty. Sign flips vs MoE.
  Modest win; the bigger dense lever is speculative decoding (5.57×, old row 12).

---

## ARCHIVE — prefix-cache rows closed 2026-11-18 (moved from `todo.md`)

Both rows come out of the same day's work as `SDPA-PREFIX-HIT`, `PREFIX-SPEC-SILENT` and
`PREFIX-SPEC-NO-RESTORE`. Read them together: the recurring lesson is that a prefix HIT is held to a
bar, and three of the four bars tried were unachievable on correct code.

### [x] PREFIX-CAPACITY-RESIDUE — closed NOT A DEFECT, cause REFUTED

## [bug] PREFIX-CAPACITY-RESIDUE — a restored prefix cache is reshaped, so a HIT's logits differ from a shape-matched replay on MiniMax. Found 2026-11-17, NOT fixed, NOT a correctness bug

**What is wrong.** `FP8DynamicCache.to_cpu` compacts every layer to `used` length (`vaayu_base.py:2030`,
deliberately — it drops the geometric-growth tail so the pool is not charged for slack it does not need).
On restore the buffer therefore has `capacity == used` where a cache grown in-process has the next
geometric step. Values are bit-identical (measured: `max|ΔK| = max|ΔV| = 0`); the SHAPE is not. On MiniMax
that is worth up to **2.68 of logit difference** against a determinism floor of 0, and a tie-margin step
then picks a different token.

**Why it is worth fixing anyway.** Not for correctness — both answers are equally valid bf16 results — but
because a bit-exact bar is the only cheap gate for the prefix cache. Dense already passes it; closing this
makes `HIT == shape-matched replay` assertable on MiniMax too, and a gate that can assert bits does not
need a similarity threshold nobody can defend.

**Shape of the fix (not built).** Grow the restored buffer to the capacity a fresh cache would hold, at
`_adopt_prefix_hit`/`to_device` time rather than at store time — the allocation happens on the next append
regardless, so pool RAM is unaffected. Do NOT pad in `to_cpu`: that charges the pool for slack and
`to_cpu`'s compaction is there on purpose.

**Verify with** `plans/probes/prefix_hit_logits.py`, which already prints both layouts and
`max|split − hit|`: the fix lands when MiniMax reports `bitwise_eq_hit=True`, with the determinism floor
still 0 and dense still 0.

**RESOLUTION 2026-11-18. The row's cause was wrong, and the row is closed without a fix.**

The row blamed buffer capacity: `to_cpu` compacts to `used`, so a restored buffer has
`capacity == used` where a grown one has geometric slack, and `update()` returns `buf[..., :used, :]`
— a non-contiguous view whose strides carry the capacity into the attention call. Three measurements
killed it:

| measurement | result |
|---|---|
| synthetic: same values, capacity 1935 / 2048 / 3870, CPU + CUDA, bf16 + fp16, q_len 1 + 19 | attention output **bitwise identical** in every pair, `max_abs_delta = 0` |
| dense-1B (flash): `layout HIT capacity=1953` vs `layout SPLIT capacity=2048` | **the same mismatch the row blames**, and `bitwise_eq_hit=True`, `max|split-hit| = 0` |
| MiniMax (sdpa): HEAD BITS, the comparison the probe never made | **`bitwise_eq=False`, `max|dK| = 0.25`, `max|dV| = 0.000244`** |

So the capacity difference is real and inert, and the residue is the HEAD's own K/V. Why the heads
differ with no cache in the path: the stored prefix is produced by a forward over turn 1's WHOLE
prompt (1935 tokens, chunked 512/512/512/**399**), the shape-matched replay's head by a forward over
`match_len` (1934, chunked 512/512/512/**398**). Different final chunk, different GEMM row count, and
bf16 `F.linear`'s rounding depends on the row count (`cublas-bf16-gemm-rounding`). 0.25 on K
propagates to 2.68 in the logits.

Two alternatives were measured and excluded, not argued:
* **the pool** — round trip `max|dK| = max|dV| = 0` (restored buffers compared against a pre-store
  snapshot of the tensors themselves);
* **arm order on an MoE load** — a new floor arm (arm E: the split re-run AFTER the HIT, so the expert
  VRAM tier / RAM arena / disk path is as warm as the HIT left it) gives `max|C-E| = 0`, against
  `max|E-hit| = 2.67969`. Arm D could not see this, because it runs before the HIT.

**The stop rule the row carried — "the fix lands when MiniMax reports `bitwise_eq_hit=True`" — is
unachievable**, for the same reason SDPA-PREFIX-HIT's bar was: it compares two legitimately different
bf16 results. The fix shape the row recorded (grow the restored buffer at `_adopt_prefix_hit`/
`to_device` time) would have changed nothing measurable; it was NOT built.

What the work produced instead is `PREFIX-HIT-GATE` below, whose bar holds the head construction
fixed. Raw data (gitignored): `plans/probes/hitlogits-minimax-sdpa-armE.json`,
`plans/probes/hitlogits-dense1b-flash-{headbits,armE}.json`; the probe grew a head-bits comparison, an
arm E, and per-arm cache freeing (six live 1935-token MiniMax caches CUDA-OOM on layer 7).

### [x] PREFIX-HIT-GATE — done

## [ ] PREFIX-HIT-GATE — make the prefix-cache replay check a STANDING gate, at the shape-matched bar

**Why it is its own row.** This obligation was living in the prose of `SDPA-PREFIX-HIT`, which is `[x]`
closed — open work parked inside a closed row is exactly what §6 forbids, so it is hoisted here.

**What exists today.** `plans/probes/prefix_replay_check.py` (manual, server-level, `requests.jsonl` as the
premise oracle) and `plans/probes/prefix_hit_logits.py` (library-level, logits + layouts + determinism
floor). Both gitignored. Neither runs in the suite, so nothing re-checks that a prefix HIT agrees with a
no-pool run after any change to the cache, the stager or an attention path.

**The bar MUST be shape-matched.** A HIT compared against a single-call prefill of the whole prompt fails on
CORRECT code — the HIT does strictly less arithmetic in a different shape, and the bf16 rounding differs
(that wrong bar is what produced the retracted `SDPA-PREFIX-HIT` row). The gate compares a HIT against a
no-pool replay SPLIT AT THE SAME POINT (`head_len = match_len`), with a determinism-floor control arm
(same split run twice, which measured exactly 0).

**Blocked-ish on `PREFIX-CAPACITY-RESIDUE` for the strong form.** Dense passes `bitwise_eq` today; MiniMax
carries 2.68 of logit residue purely from buffer capacity. So either land the residue fix first and assert
BITS on both, or land the gate dense-only now and widen it after. Prefer the former — a gate with a
similarity threshold nobody can defend is the thing this row is trying to avoid.

**§8.** Needs no knob (a test, not a feature); state it in the commit either way.

**RESOLUTION 2026-11-18. `tests/test_prefix_hit_bitwise_gate.py` — env-free, CPU, 3 cases, ~4 s.**

**The bar.** Three candidate bars, two unsound:
* HIT vs a single cold prefill of the whole prompt — **unsound**, and this is what produced the
  retracted SDPA-PREFIX-HIT row;
* HIT vs a no-pool replay SPLIT at `match_len` — **also unsound**, and now measured: the two heads
  differ by `max|dK| = 0.25` on MiniMax from the GEMM row count alone (see the row above). The row's
  own text had called for this bar;
* **HIT vs `forward(turn1) -> crop -> forward(tail)`** — sound. Both arms build the head with the same
  forward over the same rows, so the ONLY difference is `to_cpu` / the pinned-CPU hop / `to_device`.
  Bitwise equality is achievable BY CONSTRUCTION and a failure is the pool's by elimination.

**Both shapes, because each is blind to what the other catches** — measured with mutants in production
code, not assumed:

| mutant | `extra=0` (match = prompt_len − 1) | `extra=16` (turn 2 = turn 1 + new text) |
|---|---|---|
| M1 `to_cpu` compacts to `used - 1` | PASSES (the token it loses is the one the clamp crops) | **fails** |
| M2 `_adopt_prefix_hit` drops `kv.crop(match_len)` | **fails** | PASSES (crop is a no-op there) |
| M3 `to_cpu` perturbs one value by 1 ULP | **fails** | **fails** |
| M4 clamp `match_len >= prompt_len` → `>` | **fails** | PASSES |
| M5 `lookup` under-reports the match by one | PASSES | **fails** |
| M6 `get_seq_length` off by one (the RoPE-offset class) | **fails** | **fails** |

Four of six are visible in only one shape, so a single-shape gate would have shipped half blind.

**It asserts the savings, not only the logits.** M1 taught this: a round trip that silently SHORTENS
the prefix still produces correct logits, because the walk just re-forwards what went missing — the
PREFIX-SPEC-NO-RESTORE class of bug. So the gate also asserts the adopted cache HOLDS what it reports
and that the first forward after a HIT prefills exactly the new positions.

**§8:** no knob needed (a test, not a feature). The on-device form of the same question — MiniMax,
dense-70B, flash vs sdpa, with the determinism floor and arm E — stays in
`plans/probes/prefix_hit_logits.py`, which is the manual instrument, not a gate.

---

## SETTLED — DO NOT RE-OPEN (since the 2026-10-14 clear)

Refuted perf ideas with the number that killed each. Read before proposing MoE perf work (the old
pre-clear SETTLED list is in `git log -p -- todo-backlog.md` at `07b5279`).

- **MiniMax VRAM expert tier — grow/re-size it for decode. SETTLED 2026-10-16 (diagnostic session, MEASURE-ONLY,
  no engine change).** Hypothesis: MiniMax decode is slow because its VRAM expert tier is unsized; sizing it bigger
  clears row 35's **≥ +15 % at N=1** re-open bar. **REFUTED by arithmetic bounded on a measured MiniMax number.**
  (1) The tier is **already built four ways over** and model-agnostic: `ExpertVRAMCache` + resident-experts-run-first
  (`moe_patch.py:1836`), residency-first non-expert-vs-expert sizing (S42, `vram_plan.py:903`), request-sized reserve
  lending (S35-E elastic tier — gates on CUDA/decode-graphs/speculator/preallocated-KV, **not model**), and
  first-K-layer restriction when budget < working set (`compute_vram_layer_range`). So "unsized" is false.
  (2) A VRAM-resident expert only removes **H2D**, which is **31.5 % of a MiniMax decode token** (row 49 step 1,
  measured). The dominant slice is the **~76 %-busy drive** (disk reads) — the RAM expert cache's job, not the VRAM
  tier's. VRAM tier = wrong slice. (3) Ceiling: realistic tier 1.7–5 GB → hit ~24–40 % (DeepSeek S40 proxy, same
  256-expert family) → saves **~7.6–12.6 %**; even a 100 %-hit tier caps at 31.5 %. **~12 % < 15 % bar.** Same bucket
  as lookahead (+2.5 %, ceiling +11 %) and S25 prefetch (+5.56 %). (4) The gpt-oss VRAM-freeing trick (windowed KV,
  S35) **does not transfer** — MiniMax `attn_type_list` is all 1s (zero windowed layers, `windowed_kv.py:77`), and
  S42 already keeps the per-byte-dominant non-expert weights resident. **Floor is physics:** 4.1 GiB/token, 131 GiB
  expert pool vs 48 GB total memory. MiniMax decode is at its hardware floor; no built or proposed lever clears the
  bar. The workload lever for MiniMax is TTFT (cross-turn prefix cache, already shipped, S17 HIT TTFT ~14.2 s), and
  the model-choice lever is Qwen3-Next (~5× faster by geometry). **NOT re-measured on device:** the actual MiniMax
  VRAM-tier size + decode hit rate were never printed to a doc (every number is DeepSeek/gpt-oss); a measure-only
  load would read `Expert VRAM cache: X GB (~N experts)` + hit telemetry to replace the proxy, but the verdict is
  bounded by the measured 31.5 % and does not change.

---

## ARCHIVE — rows closed before 2026-11-25 (moved from `todo.md` 2026-11-25)

These rows are DONE. Each keeps its own verdict and numbers in its heading and body, because `docs/` is
gitignored (CLAUDE.md §7) and this file is the durable record.

**`EMPTY-BREAKDOWN-STOP` is NOT repeated here** — its full text already sits in the
*ARCHIVE — rows closed 2026-11-24* section above. Closed NOT A DEFECT: the 3 tokens were the literal word
`DONE`, a sentinel Rudra's own breakdown prompt asks for. Same for `PREFIX-CAPACITY-RESIDUE` and
`PREFIX-HIT-GATE`: the one-line verdicts below are what `todo.md` carried, and their FULL text is in
*ARCHIVE — prefix-cache rows closed 2026-11-18* above.

## [x] DENSE-PREFIX-INERT — **REFUTED 2026-11-17, the same day it was filed. The dense prefix cache WORKS.** My finding was wrong; what is real is two smaller defects, split out as the two rows below

**What I claimed.** That on dense (Llama-3.3-70B-exl3, Llama-3.2-1B) the server prints
`cross-turn prefix cache ENABLED` and the cache never runs, because `VaayuBaseModel.generate` — "the ONLY
place the cross-turn lookup/store happens" — is never entered. The instrumentation was right: dense
really does not enter that method. **The inference from it was wrong, and it is wrong in the one way this
project keeps writing rules about: I proved a premise about ONE code path and reported a conclusion about
the FEATURE.**

**What refutes it — the server's own request row, which was on disk the whole time**
(`logs/run-2026-11-17T12-59-22Z/requests.jsonl`, Llama-3.3-70B, two turns on session `k1`):

| turn | prompt_tokens | `prefix_hit` | `prefix_match_tokens` | wall_s | gb_tok |
|---|---|---|---|---|---|
| 1 | 703 | false | 0 | 20.25 | 18.99 |
| 2 | 709 | **true** | **697** | **13.98** | **15.20** |

697 of 709 positions reused, 31 % off the wall clock and 3.8 GB/token less disk. The cache is not inert;
it is working. `prefix_hit` there is computed from `PrefixCacheStore`'s OWN counters
(`engine.py:455`, `_prefix_hits()`), which is the authoritative premise proof — independent of any print.

**Why `generate` is not entered, and where the lookup actually happens.** `use_prompt_lookup` defaults to
`"auto"` (`server/app.py:57`), and `resolve_use_prompt_lookup` (`vaayu_base.py:1609`) resolves `auto` to
**True for every DENSE load** and False for MoE. So a dense load always has a speculator, and
`choose_speculative_target` hands back `model.speculative_generate`, not `model.generate`. The dense run's
log says so in plain text — `[Vaayu-Spec] drafted=5 accepted=1 total_new=4/4 accept_rate=20%`, and
`env.json`'s `speculative` block reads `{"requested": "prompt_lookup", "active": true}`. **I asserted the
opposite in the filed row** ("no speculator is configured ... no speculation lines in the log"); the lines
were there and I did not grep for them. `speculative_generate` carries its own full prefix path —
`pc.lookup` → `_adopt_prefix_hit` → `_persist_and_store` at `vaayu_base.py:7028-7079`, deliberate,
shipped as Task 5, and covered by `tests/test_speculative_prefix_reuse.py`.

**The two real defects this turned up** (both now their own rows): the speculative path's prefix events are
never PRINTED, which is the whole of what I mistook for a missing feature (`PREFIX-SPEC-SILENT`), and that
path has no `restore_on_abort`, which `generate`'s does (`PREFIX-SPEC-NO-RESTORE`).

**The methodology lesson, stated plainly because it cost a false bug report.** `logs/run-*/requests.jsonl`
is the premise oracle for "did the feature run" — it is written from the store's counters. A log line's
absence proves only that the line is absent. The stored `reach-check-enclosing-guard` finding says to
verify reach AT THE PREDICATE and not at a call-site guard; this is the same error, committed while the
note was in context.

## [x] PREFIX-SPEC-SILENT — the speculative path's prefix MISS/HIT is never logged — FIXED 2026-11-17

**What is wrong.** `VaayuBaseModel.generate` prints `[Vaayu-Prefix] MISS …` / `HIT match_len=M/N …`
(`vaayu_base.py:6760`, `:6765`). `speculative_generate` does the identical lookup/adopt/store at
`:7028-7079` and prints **nothing**. `batched_generate` prints only refusals.

**Blast radius: every DENSE load**, because `use_prompt_lookup="auto"` makes dense speculate by default
(see the refuted row above), so dense is exactly the case with no prefix logging at all.

**Why it matters beyond tidiness.** It cost a false bug report THIS SESSION — the row above — and the
stored `logs-are-a-support-artifact` rule says a mailed `logs/run-*/` folder is what the user debugs
somebody else's box from, alone. A folder whose `requests.jsonl` says `prefix_hit: true` while
`server.log` shows no prefix line at all invites exactly the wrong conclusion.

**Fix.** Print the same two lines from the speculative path. `speculative_generate` currently DISCARDS
`_adopt_prefix_hit`'s return (`:7035` calls it bare) — that return is the CLAMPED match_len, which is
what `generate` prints and what `restore_on_abort` needs, so capture it rather than re-printing the
unclamped `pc.lookup` value. Test: drive `speculative_generate` against the existing
`tests/test_speculative_prefix_reuse.py` fake and assert both lines appear with the clamped length.

**FIXED 2026-11-17** (`vaayu_base.py`, `speculative_generate`). It now prints the same two lines
`generate` prints, in the same wording — `[Vaayu-Prefix] MISS session=X prompt_len=N — full prefill` and
`HIT session=X match_len=M/N — prefill only K new positions` — so a log reader cannot tell the two paths
apart. The HIT line carries the **clamped** `match_len`: the method was calling `_adopt_prefix_hit` bare
and throwing its return away, which is also what left the abort path with no length to restore to, so one
line fixed both rows. Test: `test_the_speculative_path_logs_its_prefix_miss_and_hit` in
`tests/test_speculative_prefix_reuse.py` (asserts the exact wording and `match_len=4/5`, i.e. the clamp,
not `lookup`'s raw 5).

**Verified end-to-end on a real dense load**, which is the point of the row — the lines now reach the
mailed artifact. `logs/run-*/server.log` from `plans/probes/prefix_abort_server.py` carries:

    [Vaayu-Prefix] MISS session=abort prompt_len=1953 — full prefill
    [Vaayu-Prefix] HIT session=abort match_len=1952/1953 — prefill only 1 new positions
    [Vaayu-Prefix] HIT session=abort match_len=1952/1953 — prefill only 1 new positions

Before the fix that same load printed no prefix line at all while `requests.jsonl` recorded
`prefix_hit: true`.

## [x] PREFIX-SPEC-NO-RESTORE — an aborted speculative request drains the prefix pool permanently — MEASURED, then FIXED 2026-11-17

**What is wrong.** `pc.lookup` POPS the entry. `generate` wraps `super().generate` in
`try/except BaseException` and calls `restore_on_abort(pc, resolved_sid, ids_list, kv, match_len)`
(`vaayu_base.py:6775-6779`) precisely so that an SSE disconnect, a cancellation or an OOM does not drain
the pool. **`speculative_generate` has no such except block** — `grep -n restore_on_abort vaayu/*.py`
returns that one call site only. Its `_persist_and_store` runs on the success paths, so an abort anywhere
between the lookup and the store loses the entry for good.

**Blast radius: every DENSE load** (default speculation), and cancellation is not an edge case here — the
stored `prefix-reuse-premise-traps` finding records that a client disconnect is a COOPERATIVE cancel that
normally still stores, and `RUN-E-STALL` is a row about real clients giving up mid-stream.

**UNVERIFIED — this is a code reading, not a measured defect.** Confirm first: a dense request cancelled
mid-generation, then the same prompt re-sent on the same session, must show `prefix_hit: true` in
`requests.jsonl` and does not if this is real. `tests/test_prefix_restore_on_abort.py` is the pattern for
the unit test.

**MEASURED FIRST, then fixed** — it was filed as a code reading, and the Iron Law says prove it. Driving
the real `VaayuBaseModel.speculative_generate` against the existing fake, with a raise injected on the
second forward of turn 2 (i.e. after `lookup` popped the entry):

| turn | expected | before the fix |
|---|---|---|
| 1 | MISS, stores | MISS, stores |
| 2 | HIT, then dies mid-generation | HIT, dies — entry gone |
| 3 | HIT on turn 1's entry | **MISS** (`assert pc.hits == 2` → `1 == 2`) |

So the defect is real and the blast radius claim stands: `generate` has restored since I4 and this path
never did, and dense always takes this path.

**FIXED 2026-11-17** (`vaayu_base.py`, `speculative_generate`): an `except BaseException:` clause on the
method's existing try, mirroring `generate`'s, calling `restore_on_abort(pc, resolved_sid, ids_list, kv,
match_len)` with the clamped length and re-raising. The checkout tuple is bound to `None` before the try
for the same reason the file already pre-binds `_saved_vram_layers` — a raise before the lookup must not
find it unassigned. `restore_on_abort` itself already handles the cases that must NOT be restored
(one-length and recurrent caches), so nothing new was invented here.

**Blast radius, MEASURED through the server and NARROWER than the row first claimed**
(`plans/probes/prefix_abort_server.py`, dense Llama-3.2-1B, one session, one boot):

| turn | request | row in `requests.jsonl` |
|---|---|---|
| 1 | full | `prefix_hit=False`, 48 tokens, `finish=length` |
| 2 | streamed, client hangs up after 3 chunks | `prefix_hit=True match=1953`, 8 tokens, **`finish=cancelled cancel_reason=stream_closed`** |
| 3 | full, same prompt + session | **`prefix_hit=True match=1953`**, 48 tokens |

Turn 2 produced a NORMAL row with `finish=cancelled`, not an error row — so an ordinary disconnect is a
**cooperative cancel that returns through the store**, exactly as the stored
`prefix-reuse-premise-traps` finding says, and it never reaches the new except clause. **So this fix
fires on RAISES — OOM, `_assert_context_fits`, a CUDA error — not on everyday disconnects.** That is the
honest radius: still every dense load, still a permanent loss of that session's prefix when it happens,
but rarer than "cancellation is not an edge case here" implied. The unit test covers the raise path
because the server cannot be made to raise on demand.

**§8 check:** no knob needed (stated, not assumed — it is a correctness fix on a path the server already
calls); plumbed by construction, since `speculative_generate` IS what `choose_speculative_target` returns;
and reachable in the server's real mode — the server probe above drove it through
`/v1/chat/completions` on the default dense configuration.

## [x] SDPA-PREFIX-HIT — **ROOT-CAUSED AND CLOSED 2026-11-17 AS *NOT A DEFECT*.** It is not an `sdpa` bug and not a prefix-cache bug: the store/restore moves ZERO bits, the HIT just prefills the tail in a separate smaller forward, and a tie-margin argmax flips on the resulting bf16 rounding. The bar the row was holding it to is unachievable in principle

**What is wrong.** On MiniMax-M2.7, with `ATTN_IMPLEMENTATION = "sdpa"`, a request served from a
cross-turn prefix-cache HIT produces materially different output from the same prompt run with the
prefix cache OFF. Under `flash_attention_2` the two are byte-identical. Measured, same prompt, 24
tokens, `plans/probes/prefix_replay_check.py`:

| arm | output |
|---|---|
| sdpa, cache OFF, req1 and req2 | `import asyncio\nfrom pathlib import Path\n…DebouncedWatcher:` |
| sdpa, cache ON, **MISS** | same as above, byte-identical |
| sdpa, cache ON, **HIT** | **`import os\nimport time\nfrom collections import defaultdict…`** |
| flash, all four of the above | all byte-identical to the first row |

**It is not a tie.** First divergence at **character 7**, `SequenceMatcher` ratio **0.64**, lengths 114
vs 111 — a different answer from the second token, not a near-tie compounding late. The stored
`pool-vs-replay-exact-bar` finding is why the bar is the **no-pool replay**, not the cold request in
the same server: a MISS prefills all 1937 positions at once while a HIT reuses 1936 and prefills **1
new position**, so MISS-vs-HIT differing proves nothing on its own. sdpa fails the replay bar; flash
passes it exactly.

**Controls that make it a defect and not noise.** Cache OFF is fully deterministic (`req1 == req2`) on
both kernels, and `cache ON + MISS == cache OFF` on both — so the cache's mere presence is fine, and
the engine is deterministic. It is specifically the REUSE path, specifically under sdpa. Each arm's
kernel is proved from the server's own `Attention implementation:` line and each arm's HIT/MISS from
the `[Vaayu-Prefix]` lines; the probe aborts rather than reporting an arm that did not do what was
asked.

**Why it matters more than its size suggests.** CLAUDE.md §0: this engine exists to serve an agent
whose loop iterations re-send largely overlapping context, and cross-turn prefix caching is named the
top TTFT lever. The HIT is the COMMON case, so this corrupts the normal path, not an edge.

**Blast radius — LIMITED TODAY, and this is why it sat unseen.** `config.py` ships
`ATTN_IMPLEMENTATION = None`, which prefers `flash_attention_2`, the clean kernel. Only an operator who
explicitly sets `"sdpa"` is exposed. **But `MAX_BATCH_SIZE` is INERT unless the impl resolves to sdpa**
(`config.py`, `documentation/server.md:597`, `vaayu/server/README.md:93` all say so), so **batching and
the prefix cache cannot both be used correctly until this is fixed.** Anyone following the batching
documentation walks into it. That is a §8 reachability trap one layer down: the knob is reachable, and
reaching it breaks another shipped feature.

**Where to look.** The asymmetry is `len_s`: a HIT runs the final prefill with ONE query position
against 1936 cached keys; a MISS runs 1937 together. `vaayu_base.get_attention_mask_args` branches on
exactly that (`len_s <= 1 or _active_attn_impl != "sdpa"` returns no mask) and
`_adopt_prefix_hit` clamps `match_len` down by one position. Flash gets its window through the
attention module's own `sliding_window` argument while sdpa needs an explicit mask, per that
function's own comment. UNVERIFIED — that is a reading of the code, not a measured root cause.

**STEPS 1 AND 2 DONE 2026-11-17 (`plans/probes/prefix_hit_newpos.py`). Root cause NOT found yet — two
hypotheses refuted by measurement.**

**Step 1 — it is NOT the `len_s == 1` special case. EVERY hit diverges under sdpa:**

| new positions | sdpa HIT == no-pool replay | first diff | similarity |
|---|---|---|---|
| 1 (identical prompt) | **no** | char 7 | 0.64 |
| 15 (`k=1`) | **no** | char 15 | 0.845 |
| 45 (`k=16`) | **no** | char 0 | 0.498 |
| **flash, all three** | **YES, byte-identical** | — | — |

The flash control at 15 and 45 new positions is what makes this an sdpa defect rather than a
prefix-cache approximation flash happens to mask at one position. **Hypothesis 1 (the
`get_attention_mask_args` `len_s <= 1` branch) is REFUTED** — divergence at 15 and 45 has nothing to do
with that branch.

**Step 2 — of the four checkpoints on disk, only MiniMax can even exercise it:**

| forward / model | result |
|---|---|
| module-list EXL3 — **MiniMax-M2.7** | **AFFECTED** (above) |
| fused-EXL3 — Qwen3.6-35B | **cannot be exercised: NO HIT EVER OCCURS.** Two MISSes at 16384/1937 tok and again at 6144/1285. The prefix cache prints ENABLED but with a **0.65 GB** budget (free RAM 4.41 − 3.76 reserve) because the expert cache took 22.30 GB. Nothing is stored, so nothing hits |
| dense — **Llama-3.3-70B** | **CAN be exercised — my step-2 answer was WRONG.** I read "no `[Vaayu-Prefix]` line" as "no HIT"; the same run's `requests.jsonl` records `prefix_hit: true, prefix_match_tokens: 697/709` under `sdpa`. Dense speculates by default, and `speculative_generate`'s prefix path prints nothing (`PREFIX-SPEC-SILENT`). **NOT YET REPLAY-CHECKED** — the HIT exists, whether it AGREES with a cache-OFF replay is unmeasured |
| dense — **Llama-3.2-1B** | same path, and it loads in seconds — **this is the fast reproducer** this row has been missing |

**Hypothesis 2 (the sdpa bottom-right mask is not built on the HIT path) is ALSO REFUTED.** Instrumented
`vaayu_base.py:5985` and ran the k=16 HIT: `impl=sdpa max_q=45 kv_total=1972 past=1927 seq=45
chunks=None mask=(1, 1, 45, 1972)`. The mask IS built, with the right shape and the right bottom-right
alignment, and `get_attention_mask_args` slices it `[:, :, -45:, -1972:]`, i.e. whole. On paper the mask
path is correct. (Positive control for the instrument: it fired on MiniMax and on the no-pool arm's
chunked prefill, `max_q=512 kv_total=1972 mask=(1,1,512,1972)`.)

**What the evidence now constrains.** The restored KV cannot itself be the difference — flash reads the
SAME restored, cropped cache and is byte-exact. A chunk with past KV is not the problem either — the
MISS's chunks 1-3 carry past and sdpa is correct there (`on_miss == off_replay`, measured). The only
thing specific to the failing case is that the past came from a **store/restore round trip**
(`PrefixCacheStore.store` does `cache.to_cpu()`; `_adopt_prefix_hit` does `to_device()` then
`kv.crop(match_len)`) rather than from a cache built in-process.

**HYPOTHESIS 3 — DEAD, SUPERSEDED BY THE RESOLUTION BELOW (kept for the record; it was never instrumented, because the split-no-pool arm made it unnecessary):** a restored/cropped bf16 ring
buffer may present a KEY COUNT to the layers that differs from the `get_past_key_values_cache_seq_len`
value the mask was sized from (1927), so the explicit mask misaligns against the actual K length, while
flash — which is handed `attention_mask=None` and uses its own bottom-right convention off the real
tensor shapes — stays right. Test: print the layer's actual K length against the mask's key dimension on
a HIT. **Two hypotheses have already died here; this one is a reading, not a finding.**

**Remaining steps — ALL SUPERSEDED BY THE RESOLUTION SECTION BELOW; step 0 was run and is what closed the row:**
0. **NEW, do this first — replay-check DENSE under sdpa** (`Llama-3.2-1B`, seconds per boot). Step 2's
   dense answer was wrong (see its table): dense DOES take a prefix HIT, through a SECOND adoption site
   (`speculative_generate`, `vaayu_base.py:7028`) on a DIFFERENT forward. Either outcome narrows the hunt
   and both are worth more than another MiniMax boot: if dense diverges too, the cause is common to both
   adoption sites and the reproducer drops from minutes to seconds; if dense is exact, the cause is
   specific to MiniMax's module-list forward or to `generate`'s own HIT path, which kills a wide class of
   hypotheses in one run. The probe's premise proof must read `prefix_hit` from
   `logs/run-*/requests.jsonl` for this, NOT the `[Vaayu-Prefix]` lines — the speculative path does not
   print them (`PREFIX-SPEC-SILENT`), so a log-line check would abort the arm on a HIT that happened.
1. Confirm or kill hypothesis 3 (one instrumented run).
2. Then fix the root cause, with a standing test at the no-pool-replay bar
   (`plans/probes/prefix_replay_check.py` is the manual form; it needs to become a gate).
3. Until fixed, `documentation/server.md` and `vaayu/server/README.md` should warn on the
   `MAX_BATCH_SIZE`/`sdpa` coupling. NOT yet written — this row is the record.

**Probes and raw data** (gitignored, hence the numbers above): `plans/probes/prefix_replay_check.py`,
`plans/probes/prefix_hit_newpos.py`, `plans/probes/newpos-mm-{sdpa,flash}-k{1,16}.json`,
`plans/probes/replay-{sdpa,flash}.json`. Both probes PROVE their own premises per arm (kernel from the
`Attention implementation:` line, HIT/MISS from `[Vaayu-Prefix]`) and ABORT rather than report an arm
that did not do what was asked — which is how the multi-session design was caught: the k2 and k16 SEEDS
came back as HITs, because a named-session miss falls back to the BEST PREFIX ACROSS SESSIONS. One
session per boot is the fix.

**Config consequence, already applied:** the `ATTN_IMPLEMENTATION = "sdpa"` override was REMOVED from
this box's `config_local.py` (machine-local, gitignored). It cost 2.2 % of decode and bought a correct
prefix HIT. Nothing in the tracked tree changed — the shipped default was already the clean kernel.

### RESOLUTION 2026-11-17 — root cause, with the measurements that killed the row's own framing

**The kernel was never the variable.** Running the same replay check on dense Llama-3.2-1B reversed the
sign of the headline claim:

| model / forward | adoption site | sdpa HIT == replay | flash HIT == replay |
|---|---|---|---|
| MiniMax-M2.7, module-list EXL3 | `generate` | **NO** (char 7, sim 0.64) | yes |
| Llama-3.2-1B, dense | `generate` (`--no-spec`) | yes | **NO** (char 39, sim 0.823) |
| Llama-3.2-1B, dense | `speculative_generate` (the DEFAULT on dense) | yes | yes |

Dense/flash reproduced byte-for-byte across two independent runs (`replay-dense1b-nospec.json`,
`-r2.json`). **No mask-alignment story can hold both directions at once**, so HYPOTHESIS 3 is dead with
the other two — and it died without ever being instrumented, because a cheaper experiment made it
unnecessary.

**What it actually is — three measurements, `plans/probes/prefix_hit_logits.py` (library mode, logits,
no sampling anywhere):**

1. **The store/restore round trip is BIT-EXACT.** Snapshot the KV before `pc.store`, compare the restored
   buffers after `_adopt_prefix_hit` over the positions the HIT kept: `max|ΔK| = max|ΔV| = 0`, bitwise
   equal, on **MiniMax** — the model with the larger residue. The prefix cache does not corrupt, quantize
   or misalign anything.
2. **The divergence is reproduced with NO CACHE IN THE PATH.** The discriminator arm prefills
   `ids[:, :match_len]` and then the tail in two forwards, with no store, no restore and no pool. On dense
   it is **bit-identical to the HIT** (`max|split − hit| = 0` across 12 greedy steps) while both differ
   from the single-call replay; on MiniMax it picks the **same 12 token ids** as the HIT. So what the row
   called a cache defect is the arithmetic of prefilling a tail separately.
3. **It flips only at a tie.** Per-step `max|Δlogit|` between HIT and replay is **0.12–0.23 on dense**
   (1–2 bf16 ULPs at that logit scale) and **0.34–2.95 on MiniMax**, against top-2 margins of 0.6–14.6 —
   no flip. Both models first diverge at **step 8**, where the margin collapses to **0.0000 (dense)** and
   **0.25 (MiniMax)**. That is the stored `decode-ppl-bit-sensitive` pattern and exactly what S13 closed as
   NOT A DEFECT for gpt-oss's "token-50 drift".

**The MiniMax residue, explained and measured.** MiniMax keeps a small logit difference (`max|split − hit|
= 2.68`) that dense does not, against a **determinism floor of exactly 0** (the same split arm run twice:
bitwise identical), so it is real and not run-to-run noise. The cause is **buffer CAPACITY, not values**:
`FP8DynamicCache.to_cpu` compacts each layer to its used length for pool storage, so a restored cache
carries `capacity == 1935` where a freshly grown one carries the geometric `2048` —

    layout HIT   {'shape': [1, 8, 1935, 128], 'capacity': 1935, 'seq_len': 1934, 'contiguous': True}
    layout SPLIT {'shape': [1, 8, 2048, 128], 'capacity': 2048, 'seq_len': 1946, 'contiguous': True}

— identical values in a differently shaped buffer, so the GEMM takes a different split and rounds
differently (the stored `cublas-bf16-gemm-rounding` finding: bf16 `F.linear` rounding depends on the ROW
COUNT).

**Why the row's bar was wrong.** `pool-vs-replay-exact-bar` says to check a HIT against a **no-pool
replay**, and that is right — but the replay has to be **split at the same point**. A HIT does strictly
less arithmetic, in a different shape, than a single-call prefill of the whole prompt; requiring the two
to agree bitwise is requiring bf16 addition to be associative. Shape-matched, dense passes **bitwise** and
MiniMax passes **at the token level**.

**What this REVERSES.** `ATTN_IMPLEMENTATION = "sdpa"` was removed from this box's `config_local.py`
earlier today on this row's evidence, at a measured cost of **2.2 % decode** (sdpa 493.42 vs flash 504.26
ms/token, the ATTN-AB row). That reason is now refuted — sdpa is not wrong on the HIT path — so the
override is RESTORED, and `docs/2026-11-17-attn-sdpa-vs-flash-RESULTS.md` is corrected. The
`MAX_BATCH_SIZE`-requires-sdpa coupling is a non-issue: there was never a correctness reason to avoid
sdpa, so no warning is owed to `documentation/server.md` or `vaayu/server/README.md`.

**Raw data** (gitignored): `plans/probes/hitlogits-{dense1b-flash,dense1b-sdpa,minimax-sdpa}*.json`,
`plans/probes/replay-dense1b{,-nospec,-nospec-r2}.json`.

**Both follow-ups are now CLOSED (2026-11-18), and one of them corrects this row.** The capacity/stride
residue (`PREFIX-CAPACITY-RESIDUE`) closed as NOT A DEFECT with its cause refuted: capacity is inert,
the residue is the head's own K/V at a different GEMM row count. The standing gate shipped as
`PREFIX-HIT-GATE` — but NOT at the SHAPE-MATCHED bar this line called for, because that bar is also
unsound (it compares heads built from different row counts, `max|dK| = 0.25` on MiniMax). It holds the
head construction fixed instead. See both rows below.

## [x] PREFIX-CAPACITY-RESIDUE — **CLOSED 2026-11-18 as NOT A DEFECT, and its stated cause REFUTED.** Capacity is not what moves the logits: identical values at capacity 1935 / 2048 / 3870 give bitwise-identical attention output (CPU and CUDA, bf16 and fp16, q_len 1 and 19), and dense-1B carries the SAME 1953-vs-2048 mismatch while staying bitwise equal (`max|split-hit| = 0`). MiniMax's 2.68 is the HEAD's own K/V — `max|dK| = 0.25` between the HIT's head and the replay's — because the stored head's last prefill chunk held 399 rows against the replay's 398, and bf16 `F.linear`'s rounding depends on the ROW COUNT (`cublas-bf16-gemm-rounding`). The pool is exonerated (round trip `max|dK| = max|dV| = 0`) and so is arm order on an MoE load (new floor arm, split re-run AFTER the HIT: `max|C-E| = 0`). NO FIX BUILT — the `bitwise_eq_hit=True` stop rule the row carried is unachievable for the same reason SDPA-PREFIX-HIT's bar was. Full text, numbers and the refuted fix shape: `todo-backlog.md`

## [x] PREFIX-HIT-GATE — **DONE 2026-11-18.** `tests/test_prefix_hit_bitwise_gate.py`: env-free, CPU, 3 cases, ~4 s. A HIT must be bitwise identical to `full prefill -> crop -> tail` run without the pool — the one bar where only the round trip differs, so equality holds by construction and there is no similarity threshold to defend (a SHAPE-MATCHED replay is NOT sound: its head comes from a different GEMM row count, measured at `max|dK| = 0.25` on MiniMax). Parametrized over both prefix shapes, and SIX mutants in production code were each caught — four of them by only one shape, so a single-shape gate would have shipped half blind. Full text: `todo-backlog.md`

## [x] ATTN-AB — sdpa vs flash_attention_2, measured through the server — DONE 2026-11-17; the figure on record HOLDS

**Verdict: `sdpa` is FASTER on MiniMax. `flash_attention_2` costs +2.2 % on decode.** So `config.py:269`'s
long-standing "-2.3 % MiniMax" is CONFIRMED, and `config_local.py`'s prose, which claimed the opposite
direction ("sdpa costs ~-4.1 % vs flash"), was BACKWARDS and is corrected.

**Numbers (durable copy — `docs/` and `plans/` are gitignored).** Probe `plans/probes/attn_ab.py`, raw
`plans/probes/attn-minimax.json`, write-up `docs/2026-11-17-attn-sdpa-vs-flash-RESULTS.md`.

| | sdpa | flash_attention_2 | delta |
|---|---|---|---|
| decode ms/token | **493.42** | **504.26** | **+2.2 % flash** |
| per-arm | 492.20 / 494.65 | 504.67 / 503.85 | spread 0.50 % / 0.16 % |
| cold wall s | 29.62 | 29.34 | −0.93 % — **NOT resolvable**, same size as flash's own spread |
| `reserve_gib` | 8.77 | 4.69 | −4.08 GiB |
| `expert_vram_cache_gb` | 3.04 | 7.43 | **+2.4×** |
| `expert_disk` s | 30.6 / 30.2 | 30.8 / 31.2 | flash slightly WORSE |
| `gb_tok` (prefill token) | 120.69 | 120.59 | −0.08 % |

**Why it is signal:** the groups do not overlap (sdpa's worst 494.65 < flash's best 503.85) and each name's
internal spread is 4–14× smaller than the gap. Method: 5 whole-server boots `sdpa,sdpa,flash,flash,sdpa`
(first a PREPENDED throwaway, rest mirrored — arms drift ~3 % by position), decode BY DIFFERENCE
(`1000*(long-warm)/(n2-n1)`; the summaries' `%.1f` is 100 ms/token of resolution), one prompt three times on
one session, `MAX_SEQ_LEN` **pinned equal at 16384** in both arms, and **each arm's kernel PROVED** from the
server's own `Attention implementation:` line — the probe aborts the arm if it is not what was asked for.

**The mechanism, and the prediction it killed.** `vram_plan.py:114` charges the score buffer at 10.9
B/element for sdpa and **0.0 for flash** (fused/tiled, no S-sized buffer). That landed exactly as designed —
flash's reserve fell 4.08 GiB and the expert VRAM cache grew 2.4× — **and it bought nothing**: `gb_tok` moved
0.08 % and `expert_disk` went the wrong way. Independent reconfirmation of the 2026-10-16 MiniMax-tier
refutation from the opposite direction: VRAM handed to MiniMax's expert tier is not a lever, the attention
kernel's own arithmetic is. **Flash's real advantage is the LARGER DERIVED CONTEXT at the same reserve**,
which this probe deliberately did not measure (`MAX_SEQ_LEN` pinned). If that pin is ever removed, re-open
the choice.

**Output:** both kernels fully deterministic and reproducible across positions; the two differ from each
other on `long`/`warm`, which is EXPECTED (different accumulation order) and is not a quality verdict from
one 56-token greedy draw. **Noted for a follow-up, not claimed as a bug:** under flash, prefix-MISS and
prefix-HIT outputs are byte-identical; under sdpa they differ, reproducibly in both arms. Probably an
ordinary bf16 tie, but judging it needs a HIT-vs-no-pool-replay on the same tree, which this probe did not
run.

**Scope limit:** only the MiniMax half was re-measurable. **The "-4.1 % Qwen" figure is permanently
unverifiable** — Qwen3-Next is gone from disk (2026-11-17 audit) — so it stays marked HISTORY in
`config.py`, `documentation/server.md` and `vaayu/server/README.md`.

**Why it was run:** removing the leftover `MAX_BATCH_SIZE = 3` from `config_local.py` (a 2026-10-14 batching-
sweep artefact that was failing `test_max_batch_size_defaults_to_one`; suite now 4268 passed / 0 failed)
orphaned sdpa's stated reason for being in that file — sdpa was there ONLY because batched decode requires
it. The figure that would have settled it had no row, no RESULTS doc, and predated the exllamav3 1.6.2
upgrade (S57) and the S28/S33 host fast paths. It now has all three.

**§8 reachability:** `ATTN_IMPLEMENTATION` is already a server knob (`config.py`, `ServerConfig`,
`__main__.py`), default `None`. No code change — this row moved only comments, docs and the machine-local
override. **§9:** no Rust, no PyPI release.

## [x] LOG-FOLDER-PEER-IP — a mailed `logs/run-*/` folder carried PEER IP ADDRESSES — FIXED 2026-11-09 by option 2 (access log kept, address scrubbed)

**Found 2026-11-08 by the WIRE-TELEMETRY Task 6 review; verified on the code, not inferred.** It contradicts
the invariant the whole wire-telemetry plan rests on — `documentation/server.md` tells a user to zip
`logs/run-<timestamp>/` and mail it, and that is only askable if the folder carries nothing personal.

**The chain, three lines:** `vaayu/server/__main__.py:60` calls `uvicorn.run(..., log_level="info")` with **no
`access_log=False`**; uvicorn's access line format includes the peer `client_addr` (IP:port); and
`vaayu/server/config.py:140` `CAPTURE_STDIO = True` tees fds 1 and 2 into `server.log` (`logs.py
capture_stdio`). Over Tailscale that address is the reporter's `100.x` tailnet address, i.e. a stable identifier
for their machine on their own tailnet.

**NOT caused by this plan** (it predates every commit on `wire-telemetry`), and **not catchable by the new
canary test** — `tests/test_log_folder_carries_no_content.py` scans the whole folder for prompt, completion,
user-agent-tail and `x-forwarded-for` canaries and is green, but no real uvicorn serves under pytest, so no
access line is ever written for it to find. The test's docstring says so.

**Three options; the user picks, because access logs are genuinely useful** (they are how "did the request even
arrive" gets answered, and they are the only record of a request that never reached a route):
1. `access_log=False` in `__main__.py` — one line, loses the arrival record entirely.
2. **RECOMMENDED (by the 2026-11-09 whole-branch review; the decision is still the USER's).** Keep the access
   log and scrub the address — a uvicorn logging filter or formatter that replaces `client_addr` with the
   derived `client.forwarded`-style shape Vaayu already records. More code, keeps the signal. It is the only
   option of the three that loses NOTHING: option 1 discards the only record of a request that never reached a
   route (the "did it even arrive" question), and option 3 leaves the address in every folder already mailed.
3. Accept it, and document "strip `INFO:` access lines before sending" — which
   `documentation/server.md` § Logs now says under `client` as the interim answer.

**USER CHOSE OPTION 2 on 2026-11-09, and it is DONE.** `logs.ScrubPeerAddr`, a `logging.Filter` on the
`uvicorn.access` logger, replaces `client_addr` with `local` (loopback — what a `tailscale serve` front-end
looks like) / `remote` / `-` before the record is formatted, so the address reaches no file, formatter or
handler. Wired by `logs.uvicorn_log_config()` — uvicorn's own `LOGGING_CONFIG` deep-copied with one `filters`
entry — which `__main__.py` passes as `log_config=`. A filter, not a formatter, so it covers both of uvicorn's
HTTP implementations (h11 and httptools emit the identical record); attached BY CONFIG because `uvicorn.run`
calls `dictConfig` itself inside `run()`, after any hand-added filter. Access log stays **ON**: the arrival
record is why option 1 was rejected. Lines look like `remote - "POST /v1/chat/completions HTTP/1.1" 200`.

**§8: SHIPPED, not banked. No knob** — a folder you can mail must not depend on remembering a setting, and
`tests/test_access_log_scrub.py::test_the_server_entrypoint_passes_the_scrubbing_log_config` is what stops it
being decoration: it asserts `main()` hands uvicorn the config, because `uvicorn.run` otherwise builds its own
logging and the filter would never run. Reachable on every served request.

**Evidence:** 18 tests in `tests/test_access_log_scrub.py` (parametrized over tailnet/private/public/loopback/
IPv6/empty addresses, the non-access-line record shapes, a `__str__` that raises, the config wiring, the dotted
path resolving, end-to-end through `dictConfig`, and the entrypoint). Four mutants each RED then reverted:
drop `log_config=` from `__main__.py` (1 failed); filter returns the raw address (7); filter attached to
`uvicorn` instead of `uvicorn.access` (3); filter returns False and drops the record (13).

**What this does NOT fix:** log folders written before 2026-11-09 still contain the addresses — `logs/` is not
rewritten. `documentation/server.md` § Logs says so under `client`.

## [x] RUN-E-STALL — "stream starts, 10 chunks, then 300 s of silence" — ROOT-CAUSED + FIXED 2026-11-08; its telemetry item CLOSED 2026-11-09 (nothing open in this row)

**Verdict:** the report's PRIMARY surface (`VAAYU-RUN-E-REPORT.md` §2.1) is a **Vaayu bug in `_sse`, now fixed**:
a buffered tool call makes the WIRE silent for the whole call body while the engine runs normally, and
`SSE_KEEPALIVE_S` structurally cannot cover that window. Full detail + the other two surfaces:
`docs/2026-11-08-RUN-E-stream-stall-root-cause-RESULTS.md`.

**Root cause.** `_sse` buffers from the tool-call open marker to the final event (right in itself — partial
tool-call JSON breaks clients that parse each delta) and `suppressing` is never cleared, so **nothing is
yielded for the rest of the answer**. The keepalive cannot help: it fires when `asyncio.wait_for(job.out.get(),
keepalive_s)` TIMES OUT, i.e. on an empty queue, and in this window a token arrives every ~0.5 s. Wire silence
= tokens-after-the-marker ÷ tok/s. Measured, `logs/run-2026-11-08T07-14-01Z` row 6 (MiniMax-M2.7,
`64bc03dae287-architect`): `ttft 21.14s wall 328.66s tokens=629 decode 1.911 tok/s finish=cancelled`, every
token `total=0.4-0.6s io_wait=0.0s` — **629 tokens produced, 10 chunks delivered.** Marker at ~token 9 ⇒ 620
tokens × 0.52 s = **~322 s of silence vs the client's 300 s chunk timer.** At 1.9 tok/s **any tool-call body
over ~570 tokens** trips a 300 s chunk timeout — a per-run certainty for a coding agent writing files into
arguments, not bad luck. NOT disk, NOT routing, NOT SVC-REGRESSION Bug 2 (its signature `total=170.8s
compute=170.3s rss=25.24GB` appears nowhere in this run).

**Fix (3 edits, `vaayu/server/app.py`, no new knob).** On the same `SSE_KEEPALIVE_S` clock, the buffering branch
emits a chunk whose delta is `{"content": ""}` after `keepalive_s` without bytes on the wire; `last_write` is
stamped at every writing site. **A CHUNK, not a `: keepalive` comment** — the client times out on *chunks
received*, and comments were already flowing in this run (through the 21 s prefill) without resetting its timer.
It adds no text and is not the terminating shape (`delta == {}` + `finish_reason`). The empty-queue keepalive
branch sends the same chunk **when it fires while suppressing**, so one rule holds in that window; the prefill
window keeps its documented comment.

**Evidence.** `tests/test_server_app.py`: `test_a_long_buffered_tool_call_still_sends_chunks[hermes]` +
`[minimax_xml]` (parametrized over a JSON wrapper AND MiniMax's XML wrapper — the format run E streamed; a
heartbeat wired into one grammar no-ops on the other) and
`test_the_buffered_tool_call_heartbeat_is_off_when_keepalive_is_off`. Both arms **RED on `main`'s `_sse`, GREEN
with the fix** (patch reverted and re-applied to prove it); mutants caught: heartbeat carrying text, heartbeat as
a comment. Tests drive a **fake clock** (`_TickingClock` replaces `app.time`) — a sleep-based version passed and
failed on the same code, because the engine can run ahead and fill `job.out` so the whole span drains with no
time passing. Affected suites 98 passed + the 1 known artifact. Full suite FOREGROUND: **`1 failed, 4136 passed,
92 skipped`** (384.32 s). No Rust (§9: no PyPI).

**§8: SHIPPED, not banked.** No knob needed — reuses `SSE_KEEPALIVE_S`, already in `config.py`/`ServerConfig`/
`__main__.py`/`server/README.md` and already plumbed route → `_sse`; reachable in the DEFAULT streaming mode at
N=1, the only path Rudra uses. Docs updated in the same change: the knob comment in `config.py` (both silent
windows + cost of getting it wrong), `server/README.md`'s row, `documentation/server.md` §6.7, and
`documentation/remote-access.md` (both heartbeat shapes for clients + a troubleshooting row).
**NOT verified on device** — no model was loaded; the tests run the real `create_app`/scheduler/route over a fake
engine. To close that: one real tool-call stream on any model, watching for `"delta": {"content": ""}` about
every 15 s between the prose and the `tool_calls` chunk.

**The other two surfaces (no Vaayu change indicated):**
- **§2.2 hard drop (`httpx.ReadError('')`, 75.2 s) was NOT Vaayu's socket close.** Matching request
  `64bc03dae287-t1-a1-1` 13:35:08 → 13:36:38 **completed normally 15 s AFTER the client's socket died**
  (`wall 90.2s tokens=67 finish=tool_calls`), no traceback anywhere, and the server therefore never saw a
  disconnect — it does act on them (row 6 flipped to `cancelled` the instant that client gave up). Vaayu's error
  path is already `_error_event(...)` + `data: [DONE]`, never a bare close, so a Vaayu fault cannot look like
  this. `journalctl` puts a Tailscale path change inside the window (13:36:10 `magicsock: derp-6 does not know
  about peer [7x9ja], removing route`, new direct path, then `removing route` every ~5 s from 13:37:19). Break
  was client↔front-end. NOT the run-D oomd kill either (server stayed up, served 10 more requests). 2.1's
  silence is the aggravating factor — fixing it puts bytes across that hop every 15 s.
- **§2.3 latency (48–340 s/call)** is the documented model-choice cost of MiniMax-M2.7 at 1.8–1.9 tok/s
  streaming 144 GB off NVMe; the lever is the model (Qwen3-Next-80B / gpt-oss-20b), and "serve a smaller model"
  stays REJECTED by the user (2026-11-02) as a *fix*. Context, not a bug.
- **§5 `400`** (`MissingSessionId`) is correct `REQUIRE_SESSION_ID` behaviour; it is the only error row in the
  whole run (`requests.jsonl` row 21). Rudra-side (their OPEN-167).

- [x] **BUILT 2026-11-09 — the request row now records WIRE SILENCE (WIRE-TELEMETRY, branch
  `wire-telemetry`, `8d2d827..` T8).** Everything needed to call the engine healthy was already logged (tokens,
  wall, ttft, tok/s, `io_wait`, expert stalls); the one failing quantity — how long the client got nothing —
  was not. It is now a one-row diagnosis. Full results: `docs/2026-11-08-wire-telemetry-RESULTS.md`.
  **What landed, with its own numbers so this row survives that file:**
  - **`id`** (`9eb6dd5`/`ab19ee1`): one `chatcmpl-…`, minted in the route, on every row AND every
    `sessions/<id>.log` line, so a reporter quoting their client's id joins to a row. Rows otherwise key on
    `session` + a second-resolution `ts`, which under fan-out joins concurrent requests to each other.
  - **`wire`** (`524d65a`/`1b777a0`): `chunks_sent`, `comments_sent`, `heartbeats_sent`, `bytes_sent`,
    `first_byte_s`, `first_chunk_s`, `last_chunk_s`, **`max_silence_s`**, `max_silence_at_s`,
    `engine_started_s`. **Counts data CHUNKS, not bytes** — a keepalive comment deliberately does NOT end the
    span, because a client's timer counts chunks and in run E the comments *were* flowing (a byte-silence meter
    would have read ~15 s and called it healthy). `null` when there was no stream at all; `max_silence_s` is
    `null` not `0` when no chunk ever went out; the still-open span is closed at row time (run E's row was
    written with its 322 s of quiet in flight).
  - **tokens held** (`17965ce`/`5f69596`): `tokens_held_at_max_silence` + `buffering`
    (`opened_at_token`, `tokens_buffered`, `bytes_buffered`) — **`tokens_buffered` is the field that reads 620
    for run E** (629 − 9). With the heartbeat on, `tokens_held_at_max_silence` is the largest *inter-heartbeat*
    count. Both approximate in both directions (3 threads; the streamer enqueues text before extending the id
    sink), and the byte counts are CHARACTERS (`len()` on a `str`).
  - **`cancel_reason`** (`272a97a`/`b3c8cdb`/`c46b689`) + `cancel_detected_at_s` + `s_since_last_chunk`, first
    write wins. Four labels: `client_disconnected`, `stream_closed`, `abandoned_queued`, `shutdown`.
    **Run E's own class — a streaming client timing out mid-answer — reports `stream_closed`, NOT
    `client_disconnected`**: the disconnect watchdog is created only on the non-streaming route, after the
    streaming branch has returned its response.
  - **`client`** (`8846e34`/`2d91f76`): a derived `{family, version, forwarded}` — family from a fixed probe
    list, MAJOR version only (5+ digits → `null`, the bound that keeps client-controlled characters out of a log
    file), `forwarded` = PRESENCE of `x-forwarded-for`/`forwarded`/`x-real-ip`/`via` and never an address.
    **The raw user-agent is never stored.**
  - **a live WARNING** (`b757381`/`e44ba5e`, split in two by the review's M10 `0adf669`): once per request,
    threshold `max(3 × SSE_KEEPALIVE_S, 45 s)`. **Since M10 it is TWO lines in `server.log` per stalled
    request** — a generic harvested headline plus a detail line carrying the id, the elapsed silence and the
    tokens held — and **`env.json`'s `warnings` therefore gets ONE generic entry for the whole run, not one
    per request**: `note_if_warning` dedupes on the exact message and drops the newest past 200, so a headline
    carrying the id and the seconds would have crowded out every other warning after ~200 stalls. The
    per-request numbers live in `server.log` and on the row. **Best-effort, not a watchdog** — it can fire in
    the prefill/queue window with keepalive ON and in the buffered window with keepalive OFF, and it CANNOT fire in the buffered
    window with keepalive on (heartbeat chunks reset the chunk span below the threshold, which is correct: the
    stall it would warn about cannot happen then).
  - **no prompt or completion text in the folder** (T8): now a guard, not luck —
    `tests/test_log_folder_carries_no_content.py` drives streaming + non-streaming + a refusal in a subprocess
    with `CAPTURE_STDIO` on and scans every file in the run dir for 4 canaries (prompt, completion, a private
    user-agent tail, an `x-forwarded-for` address). Green first run; 5 mutants each redden exactly one
    assertion (the completion one is caught via `server.log`, which is why it runs in a subprocess).
    **G7 is now MET (2026-11-09):** it was MITIGATED-not-met while `LOG-FOLDER-PEER-IP` was open, because the
    spec's §4 anti-goal list names "an IP … in the folder" explicitly and uvicorn's access log still wrote the
    peer address into `server.log`. That row is now `[x]` — the user chose option 2 and the address is scrubbed
    at the source. Folders written before that date still carry the addresses.
  - **§8: SHIPPED, not banked. No knob** — nothing added to `config.py`; the only setting read is the existing
    `SSE_KEEPALIVE_S`, which the warning threshold derives from. Plumbed route → `Job` → scheduler →
    `engine.stream`/`generate` → both row writers (`_refusal_row` too), reachable on every request at the N=1
    default. Docs: `documentation/server.md` § Logs + `vaayu/server/README.md`.
  - **§9 LIMITATION that stays:** bytes sent AFTER the row — the flush, the `tool_calls` chunk, `data: [DONE]` —
    are unrecorded, because the engine's `finally` writes the row when GENERATION ends. `chunks_sent` is
    therefore a few short of what the client received. Closing it means moving row ownership into `_sse`, which
    would rewrite the "a request never ends without a row" contract; deliberately out of scope. Two open
    `[bug]` rows came out of this work: `LOG-FOLDER-PEER-IP` and `WIRE-BATCHED-ZERO` (both above).

## [x] SSE keepalive for the prefill/queue silent window — DONE 2026-10-28

**Verdict:** prompted by Rudra's 2nd connection failure (run `logs/run-2026-10-28T10-46-53Z`, MiniMax-M2.7).
Root cause of that run was NOT a Vaayu bug — the server streamed 649 tokens steadily (`io_wait=0.0s`, every token
0.4–0.8 s) and the client/ngrok-free tunnel dropped mid-decode at 354 s; `finish=cancelled` (requests.jsonl) vs
`finish=length` (DONE log) is the by-design cancelled→wire-"length" mapping (`stopping.py:63`), not a logging bug.
BUT the investigation found a real gap: `_sse` (`app.py`) waits on an empty `job.out` from `submit()` to the first
token — **26 s on this cold load, minutes on a large prompt** — emitting nothing, so an idle-timeout proxy/tunnel
drops the stream before token 1. **Fix:** new knob `SSE_KEEPALIVE_S` (config.py, default **15 s**, `0`=off) → wraps
`job.out.get()` in `asyncio.wait_for`; on timeout emits a `: keepalive\n\n` SSE comment and loops. Fires only while
stalled (decode tokens arrive inside the interval → none sent); a cancelled `get()` loses no item. **§8:** knob in
`config.py` + `server/README.md` + `ServerConfig`, plumbed `__main__.py`→route→`_sse`, reachable in the DEFAULT
streaming mode at N=1 (not an N>1 feature). **Does NOT fix** a stream killed by a TOTAL-duration limit (bytes flowing)
— that needs a faster model (Qwen3-Next/gpt-oss) or shorter answer; MiniMax @ 1.83 tok/s is wrong for remote agentic
fan-out. Evidence: `tests/test_server_app.py` +3 (`test_a_slow_first_token_gets_sse_keepalive_comments`,
`_off_emits_no`, `_does_not_fire_when_tokens_flow`); affected suites green (`test_server_app` +
`test_server_config_passthrough` + `test_engine_param_reachability` + `test_streaming` + chat + batch_stream =
116 passed). Client guidance: `docs/rudra-vaayu-integration-2026-10-28.md`. NOT committed yet.

## [x] fused-EXL3 chunk-major prefill crash — FIXED 2026-10-16

**Verdict:** two prefill staging mechanisms shared `self._prefill_staged` with incompatible key types. The
prefill LOOKAHEAD stager (`_prefill_stage_worker`, vaayu_base:5163 — active ONLY for fused-EXL3 per
`moe_supports_prefill_stager`) writes INT-keyed `_prefill_staged[layer_idx] = {eidx: views}`; the per-expert slab
tracker (`_stage_prefill_expert`, moe_patch:2784) wrote FLAT tuple keys to the SAME dict, swept by
`_release_prefill_staged` with `k[0]`. On a fused-EXL3 prefill over `prefill_chunk_size` (512) the stager activates
and the `k[0]` sweep met the stager's int keys → `TypeError: 'int' object is not subscriptable`. Non-EXL3 fused +
module-list never hit it (stager off), so it was latent since Qwen3-235B (the only fused-EXL3 model) was retired
2026-09-20 — the §0 "unverifiable without a fused-EXL3 checkpoint" risk, realised. **Fix (surgical, moe_patch.py):**
the per-expert tracker gets its OWN namespace `_prefill_slab_staged` (helper renamed `_prefill_staged`→`_slab_staged`;
`_stage_prefill_expert` + `_release_prefill_staged` updated), so the `k[0]` sweep only ever touches tuple keys; the
lookahead stager keeps `_prefill_staged` (int). TDD: `tests/test_fused_exl3_prefill_staging.py` 2/2 (RED→GREEN).
**On-device verified** on `darkbit1001--Qwen3.6-35B-A3B-EXL3-6.00bpw-hb6` (fused-EXL3): 661-tok prompt (stager
active, depth=2) now generates coherently — previously crashed. **This RESTORES fused-EXL3 forward coverage** (§0's
one forward with no model). Evidence: `docs/2026-10-16-qwen3_5_moe-fused-exl3-load-and-smoke-FINDINGS.md`.

**Correctness fully verified 2026-10-16:** teacher-forced **PPL 5.98** over 79 tokens of plain English (dense-gate
ceiling 25) + coherent short and 661-tok generations. Bare `m.forward` ppl works post-fix too. The model is HYBRID
recurrent + multimodal (vision tower dropped at load) + streamed, so it does NOT settle resident-MoE or add a batching
bucket — its value was exposing + fixing this bug and restoring fused-EXL3 coverage.

## [x] FUSED-EXL3-GATE — standing on-device regression gate for the fused-EXL3 forward — DONE 2026-10-16, SHIPPED

**Verdict:** `tests/test_fused_exl3_gate.py` added, mirroring `test_dense_gate.py`'s gate pattern behind
`FUSED_EXL3_CKPT=` (skips when unset). Restores on-device coverage of the fused-EXL3 forward
(`_make_fused_sparse_forward_exl3`) — the one MoE forward §0 lists with no model since Qwen3-235B retired
(2026-09-20), which let the `a0ba81c` prefill-staging bug sit latent. One module-scoped load through the REAL server
app (`create_app(ServerConfig(..., max_seq_len=4096, enable_prefix_cache=False, attn_implementation="sdpa"))`). Three
tests: (1) forward selection — all blocks `expert_style=="fused"` AND `forward_name=="_make_fused_sparse_forward_exl3"`;
(2) teacher-forced ppl over `test_dense_gate.REFERENCE_TEXT` (imported) under a loose ceiling **20** (measured 5.98);
(3) **regression guard for `a0ba81c`** — a ~700-tok prompt through `/v1/chat/completions` (user chose the server path
over `m.generate`: real §8 path, no multimodal-processor gotcha) must return 200 with non-empty text, with the premise
`usage.prompt_tokens > prefill_chunk_size` asserted so the over-chunk lookahead stager actually fired.

**Run recipe (FOREGROUND — reaper; ~29 GB free RAM; load ~22 s, `splitted_model/` pre-written):**
```
FUSED_EXL3_CKPT=/home/a/code/ai-ml/models/darkbit1001--Qwen3.6-35B-A3B-EXL3-6.00bpw-hb6 \
  VIRTUAL_ENV=$PWD/venv PYTHONPATH=$PWD \
  systemd-run --user --scope -p MemoryMax=29G -p MemorySwapMax=0 \
  ./venv/bin/python -m pytest tests/test_fused_exl3_gate.py -q -s
```

**On-device (verified 2026-10-16):** unset → `3 skipped`; set → `3 passed` (22.4 s) — forward
`_make_fused_sparse_forward_exl3`/`fused`; ppl **5.98** over 79 tok (ceiling 20); long prompt `prompt_tokens=703 > 512`,
200, 16 tok, coherent. Full suite (env unset) `1 failed, 4094 passed, 92 skipped` (gate adds +3 skipped only; the 1
failure is the pre-existing `config_local MAX_BATCH_SIZE=3` artifact). `cargo test` untouched (no Rust). §8: a TEST, no
knob. **Coverage caveat:** the only fused-EXL3 checkpoint on disk, multimodal (text-only load) + hybrid recurrent — not
a plain fused-EXL3; covers selection + prefill (incl. the rotted over-chunk stager) + decode + ppl. Detail:
`docs/2026-10-16-fused-exl3-gate-RESULTS.md`. Spec: `docs/2026-10-16-fused-exl3-gate-TASK.md`.

**Priority order (updated 2026-10-16, user approved — each item its own FRESH session, CLAUDE.md §6):**
1. **S55-B** ✅ **DONE 2026-10-15** — DELETE_ORIGINAL default flipped True→False (see closed row below).
2. **EXL3-UP** ✅ **DONE 2026-10-15 (S57)** — exllamav3 0.0.34→1.6.2 SHIPPED (cu132 wheel on cu130; engine re-gate 6/6; benign drift). See row below.
3. **EXL3-K** ✅ **DONE 2026-10-15** — half-integer trellis-K floor fixed at both sites (see closed row below).
4. **S56** ✅ **DONE 2026-10-16** — server batching-hint + Rudra hand-off doc SHIPPED (see closed row below).
5. **FUSED-EXL3-GATE** ✅ **DONE 2026-10-16** — `tests/test_fused_exl3_gate.py` behind `FUSED_EXL3_CKPT=`, 3/3 on-device (see closed row below).
6. **LOWEST / likely DROP — the DeepSeek-V4-exl3 thread:**  ← NEXT (fresh session) **S55-A** (EXL3 modeling port) → **S55** (batching
   test, blocked on it) → **S55'** (alt model if dropped). S55-A is a multi-day modeling port AND asset-blocked
   (TileLang `inference/` + `encoding/` not on disk); its one consumer (S55) is a predicted-redundant datapoint.
   Fresh session, brainstorm first. Self-contained TASK: `docs/2026-10-15-S55A-deepseek-v4-exl3-port-TASK.md`.

## [x] EXL3-UP — upgrade exllamav3 0.0.34 → 1.6.2 — DONE 2026-10-15 (S57), SHIPPED

**S57 (2026-10-15) — SHIPPED (user go, option 1). Engine venv = 1.6.2, re-gated 6/6 on-device.**
Full results: `docs/2026-10-15-S57-exllamav3-upgrade-0.0.34-to-1.6.2-RESULTS.md`.
- **Install:** the **cu132 prebuilt wheel loads on the cu130 runtime** (ext `.so` dlopens, BC_LinearEXL3 +
  g_tensor_cache OK) → no source build needed. (CORRECTION to TASK doc: nvcc + full CUDA 13.0 toolkit ARE
  present at `/usr/local/cuda-13.0`, off PATH — source-build was viable but unused.)
- **Isolation:** cloned the engine venv to `/home/a/code/ai-ml/Vaayu_venv_exl3up` (now 1.6.2); engine venv
  stays 0.0.34. TRAP caught: a `cp -a` clone's console-script shebangs point at the ORIGINAL venv, so
  `$CLONE/bin/pip` installs into the engine venv — use `$CLONE/bin/python -m pip`.
- **§5 re-gate:** `cargo test` 38/38; full suite clone = engine control = `1 failed, 4073 passed, 89 skipped`
  (the 1 failure is the pre-existing config_local `MAX_BATCH_SIZE=3` artifact, on BOTH venvs → suite-neutral);
  Llama-3.2-1B gate 6/6; Llama-3.3-70B-exl3 gate 6/6 (ppl 8.87). EXL3 numerics bit-for-bit vs 0.0.34:
  both forwards bit-deterministic within a version, so drift is kernel-only — **dense (Llama-70B) Δppl
  +0.25 %, max|d| 0.633; module-list (MiniMax) Δppl −0.62 %, max|d| 2.688.** Small, deterministic, benign
  (§5 "characterise any drift" branch), non-degrading. COVERAGE CAVEAT: fused-EXL3 forward has no checkpoint
  → unverified.
- **§8: SHIPPED.** Engine venv flipped to `1.6.2+cu132.torch2.11.0` (ext loads) and the Llama-70B dense gate
  passed 6/6 ON the engine venv (ppl 8.87) — §6 "done" met. `requirements.txt` pinned `exllamav3==1.6.2`
  (cu132 wheel URL + toolkit note in the comment). Rollback artifacts durable in
  `/home/a/code/ai-ml/vaayu_exl3_artifacts/` (0.0.34 backup tgz + the 1.6.2 wheel). Isolation clone removed.
- **Follow-ups unlocked:** EXL3-K (half-integer K, item 3) can now ride this re-gate; the fused-EXL3 forward
  stays uncovered (no checkpoint) — note it when a fused-EXL3 model returns.

Full self-contained spec: `docs/2026-10-15-exllamav3-upgrade-0.0.34-to-1.6.2-TASK.md`. **Verified safe at the API
level** (S55 session): `BC_LinearEXL3` ctor unchanged (8 args; `K` int→float, coercion-safe), `g_tensor_cache.get`
identical; 1.6.2 needs `torch>=2.6` and engine has `torch 2.11.0+cu130` → **no torch bump**. **Does NOT** add
architectures to Vaayu (it uses only exllamav3 kernels, not its models) and **does NOT** fix S55-A — keep separate.
**Real friction:** no `cu130` prebuilt wheel (only cu128/cu132 for torch2.11/cp312); `nvcc` not on PATH → install
strategy is source-build vs cu132-wheel vs torch-CUDA-build-switch (brainstorm). **Mandatory validation:** bit-for-bit
EXL3 re-gate (MiniMax + Llama-70B `test_dense_gate.py`), full suite floor `4132 passed`, `cargo test`, `maturin`
rebuild — kernel numerics are NOT statically verifiable. Do in a worktree/isolated venv (0.0.34 stays the fallback).
§8: no knob, reaches server on install; done = re-gates green.

## [x] EXL3-K — half-integer trellis-K floor fixed at both sites — DONE 2026-10-15

**Verdict:** the `//16` floor that truncated a half-integer bitrate K (3.5 bpw, tile width `16*floor(K)+8` →
`shape[-1]=56` → `56//16=3` WRONG vs `56/16=3.5`) is replaced at both sites by exllamav3's formula
(`modules/quant/exl3.py:67-68`: `k = shape[-1]/16; int(k) if is_integer() else k`). One shared helper
`exl3_trellis_k()` in `loader_strategy.py` (module-level, before `build_exl3_qmatrix`), called from
`loader_strategy.py:405` (keeps its `trellis is not None else 0` guard) and `moe_patch.py:968`
(`_make_bc_linear_exl3`, function-local import — matches moe_patch's existing pattern, avoids the circular import).
**Bit-identical on every on-disk checkpoint** (all integer bpw; `x//16 == int(x/16)` for any multiple of 16, same
`int` type), latent half-integer branch now correct. C++ `BC_LinearEXL3` ctor takes K 4th and accepts a float (S55
API audit), so `3.5` is safe. TDD: `tests/test_exl3_trellis_k.py` RED (missing helper) → GREEN 3/3 (integer 48→3,
64→4 int; half-integer 56→3.5, 40→2.5 float; parity over {48,56,64,40,72,88}). Full suite **4076 passed** (= S57
baseline 4073 + 3 new), 89 skipped, **1 failed = the pre-existing machine-local `config_local.py MAX_BATCH_SIZE=3`
artifact** (passes 1/1 with config_local absent — NOT this change). On-device EXL3 gate `test_dense_gate.py` on
Llama-3.3-70B-exl3 **6/6, ppl 8.87** (= S57 figure), exercising the edited `build_exl3_qmatrix` through a real EXL3
load. No Rust touched. §8: no knob, replaces inline compute at both live ctor sites, reaches the server on every EXL3
load → **SHIPPED**. **Coverage caveat:** no half-integer-bpw checkpoint on disk to exercise the corrected branch
end-to-end (unit test is its only coverage); site 2 (module-list MoE) not run on-device this session (identical
helper, structurally covered by `test_moe_patch`); fused-EXL3 forward still uncovered (no checkpoint). Full detail:
`docs/2026-10-15-EXL3-K-half-integer-trellis-K-RESULTS.md`.

## [x] S55-B — DELETE_ORIGINAL default flipped True→False (DONE 2026-10-15)

**Verdict:** the auto-delete footgun is removed at the root — the default no longer deletes any download. Flipped
`DELETE_ORIGINAL` True→False at BOTH default sites (`config.py:62` = running server, `app.py:116` = ServerConfig
dataclass default), with the comments, `server/README.md` and `tests/test_delete_original.py`
(`..._is_off_by_default`, +2 tests that leaned on the ON default now pass `delete_original=True` explicitly) updated to
match; 2 stale comments in `test_dense_gate.py`/`test_server_smoke.py` corrected. Targeted tests 30/30 incl.
`test_engine_param_reachability`. Full suite `4073 passed, 1 failed` — the 1 failure is `test_max_batch_size_defaults_to_one`,
caused by the user's machine-local `config_local.py` setting `MAX_BATCH_SIZE=3` (pre-existing batching-sweep state, not
this change); proven 12/12 green with config_local absent. §8: already a knob, already plumbed — default flip ships on
edit, no new wiring. Evidence: `docs/2026-10-15-S55-deepseek-v4-exl3-load-FAILED-RESULTS.md` §5.

**NOT fixed (sidestepped), noted for a possible follow-up:** the delete gates on split *completeness* (all `.done`
markers), not *loadability* — a complete-but-unloadable split (exactly S55-A) still triggers the delete when
`DELETE_ORIGINAL=True`. The default flip makes that harmless for first loads, but anyone who turns it True inherits the
gap. A stronger fix (gate the delete on one successful load/serve) is more code; deferred, user's call.

**Still open (NOT part of S55-B):** the existing DeepSeek-V4 EXL3 dir already lost its originals; only `splitted_model/`
remains and it does not load (S55-A). Re-download vs. fix S55-A is a user decision under S55/S55-A, unchanged here.

## [x] S56 — server batching-hint (client fan-out advice) + Rudra hand-off — DONE 2026-10-16, SHIPPED

**Verdict:** the server now advertises whether client fan-out (→ N>1 batching) is worth it, derived once at
load. Two wire fields on BOTH `/v1/models` (`data[0].batching`) and `/health` (`batching_hint`):
`helps` (static model property) + `recommended_client_concurrency` (`max_batch_size` when helps AND server
batch-configured (`MAX_BATCH_SIZE>=2`+sdpa), else 1) + `reason`. Rule (share-vs-diverge, NOT hardcoded
is_moe): dense→helps (shared streamed weights, +25 % S54); streamed MoE→no (per-chunk routing union, S53
0.60×); **VRAM-resident MoE→no (predicted-share but UNMEASURED, S55 on hold — the resident branch is the
one-line flip point when measured)**; recurrent/windowed/one-length cache→no (batched decode drops the prefix
cache); width-2-won't-admit→no. Pure helpers in `vaayu/batch.py` (`derive_batching_hint`, `_width2_admits`
dry-running the real `_assert_context_fits(N=2, batched_prefill=True)`, `compute_and_store_batching_hint` —
never raises); computed in `EngineHandle.__init__`; `batching_hint_payload` in `app.py`; README section added.
TDD: `tests/test_batching_hint.py` 16/16 green (rule parametrized over Qwen3-Next-like & MiniMax-like + resident
synthetic; store; payload; both endpoints). Full suite `1 failed, 4092 passed, 89 skipped` (4076 EXL3-K baseline
+16; the 1 failure = pre-existing machine-local `config_local MAX_BATCH_SIZE=3` artifact). On-device (Llama-3.2-1B
dense, real load): `max_seq_len=65953`→width-2 refused→helps=False (honest VRAM-ceiling catch); `=4096`→admits→
helps=True,rec=2. §8: server OUTPUT field, no knob, reaches the client → **SHIPPED**. Rudra hand-off written.
Full detail: `docs/2026-10-16-S56-batching-hint-RESULTS.md`; Rudra spec: `docs/2026-10-16-vaayu-batching-hint-for-rudra.md`.

- [x] **Vaayu side** — fields on both endpoints, derivation, test. SHIPPED.
- [x] **Rudra side** — self-contained hand-off doc `docs/2026-10-16-vaayu-batching-hint-for-rudra.md`.

**Caveats / open:** width-2 fit is a post-load VRAM snapshot (best case; live load tighter — stated in README +
Rudra doc). Resident-MoE stays `false` until measured (S55 on hold); the new model offered 2026-10-16
(`Lygodactylus--Qwen3.8-27B-Uncensored-exl3-8bpw`) does NOT settle it — it is **dense** (one mlp/layer, zero
experts) + **streamed** (28 GB @ 8bpw) = a streamed-dense point (re-confirms S54), and a new multimodal arch
(`Qwen3_5ForConditionalGeneration`) whose load is itself unproven in Vaayu.

## [x] TOOLCALL — model-agnostic tool-call parsing (OpenAI `tool_calls` for ANY template) — DONE + E2E 2026-10-28

**Why:** Rudra (OpenAI-wire client) got the model's tool call as raw `<minimax:tool_call>` XML in `message.content`,
`finish_reason=stop`, no `tool_calls` array → agent loop stalls. ROOT CAUSE (confirmed in code): the parser registry
`_KNOWN=(HERMES,)` only knew `<tool_call>`+JSON; MiniMax's `<minimax:tool_call>`+`<invoke>/<parameter>` XML was
mis-detected as GENERIC_JSON (looks for a ```json fence) → nothing parsed. Probing all on-disk templates showed **4 of
5 broken, 3 ways**: MiniMax XML-attr, **Qwen3.6 `<tool_call>` wrapping `<function=>` XML (NOT json — HERMES also broke
it)**, Llama bare-JSON with key `parameters` (no fence). Only Qwen2.5 Hermes-JSON worked. → model-agnostic fix, not a
MiniMax special-case (CLAUDE.md §5).

**What shipped (A+B, TDD):**
- **Two grammars** in `vaayu/server/tools.py`: `json` (marker-optional, name/args keys, bare-object B7 gate) and `xml`
  (wrapper + per-call tag + param tags, attribute OR equals dialect; values schema-coerced via `declared_tool_schemas`).
- **Tier-B self-probe** `derive_tool_format(tokenizer)`: renders a sentinel call + a plain assistant msg through the
  checkpoint's OWN template, diffs to strip the role header, derives exact delimiters + grammar. Zero model literals,
  zero model-name matching. Registry `detect_tool_format` kept as fallback only.
- **Wired (§8):** `EngineHandle.tool_format` prefers the probe (cached, computed once — 2 renders), schemas passed at
  all 3 parse sites (non-stream/stream/batch). SSE buffering already keys off `open_marker` → XML streams clean.
- **Verified:** `tests/test_server_tool_grammars.py` + `test_server_tool_probe.py` (incl. ON-DEVICE derivation through
  the 4 real tokenizers, skip if absent) + engine + app XML-stream test. Full suite **`1 failed, 4116 passed, 92
  skipped`** (278 s, FOREGROUND) — the 1 failure is the pre-existing machine-local `config_local MAX_BATCH_SIZE=3`
  artifact (`test_max_batch_size_defaults_to_one`), not this change; +22 over the 4094 floor.

**Reach (§8):** non-streaming + MARKED-format streaming (MiniMax, Qwen3.6, Qwen2.5) fully reach the server. **Still
open below.**

- [x] parser grammars (json+xml, coercion) · [x] self-probe derivation · [x] engine wiring + schemas · [x] unit+probe+engine+app tests
- [x] **ON-DEVICE E2E** (2026-10-28, MiniMax-M2.7 live server, port 9999): §2 repro curl both ways. Non-stream →
      `tool_calls:[{multiply, arguments:"{\"a\": 12, \"b\": 7}"}]` (ints COERCED from XML), `finish_reason:tool_calls`,
      XML gone from content. Stream → prose content deltas only (zero `<minimax:tool_call>` leak), one
      `delta.tool_calls` chunk, final `finish_reason:tool_calls`, `[DONE]`. Both symptoms from `vaayu-tool-calling.md`
      resolved. Rudra hand-off: `docs/2026-10-28-vaayu-tool-calling-for-rudra.md`.
- [ ] FUSED-EXL3-GATE-style standing gate for tool formats? (the real-tokenizer probe test is already that, env-free.)

## [x] TOOLCALL-RT — multi-turn tool-call round-trip crashed the template (500) — FIXED + E2E 2026-10-28

**Was blocking Rudra's agent loop at turn 2.** When the history carried a prior ASSISTANT message with `tool_calls`
(Rudra sends it back per the OpenAI protocol), `engine.prepare` left `tool_calls[].function.arguments` as the
OpenAI-spec **JSON string**. MiniMax's template (and most HF templates) iterate `arguments.items()` → expect a
**dict** → `jinja2 UndefinedError: 'str object' has no attribute 'items'` → HTTP 500 at
`render_prompt`→`generation_tail`.

**Fix (model-agnostic):** `_normalize_tool_arguments` at the top of `chat.render_prompt` parses each assistant
`tool_calls[].function.arguments` string → object (non-string/unparseable left as-is; caller's messages not mutated),
so both the real render and `generation_tail` get a dict. **TDD:** `tests/test_server_chat.py` 24/24 (reproduced the
exact `.items()` crash on a fake template, then green; parse-to-object; unparseable left; no mutation). **ON-DEVICE
E2E** (MiniMax-M2.7, port 9999): 2-turn curl (user → assistant tool_call with STRING args → `role:tool` result "84" →
2nd request) returned **HTTP 200**, `"12 times 7 equals **84**."`, `finish_reason:stop` — crash gone, model consumed
the result. Full suite `1 failed, 4121 passed, 92 skipped` (the 1 = pre-existing config_local artifact).


---

## PARKED — open items with no user value today (moved from `todo.md` 2026-11-25)

Full text kept, marker kept, re-open condition stated. The live list is `todo.md`; a one-line pointer for
each of these sits in its PARKED section.

## [bug] HARD-HANG 2026-11-08 — box hung mid Rudra run E; ROOT CAUSE = KERNEL blk-mq bug (CVE-2026-64017), NOT Vaayu. Fixed kernel already on disk, GRUB pinned to the broken one

**Two self-contained documents carry this work:** diagnosis + the kernel-upgrade path is
`docs/2026-11-08-HANG-kernel-blk-mq-CVE-2026-64017.md` (full oops text, evidence commands, verified
7.0.0-28 readiness, GRUB procedure with escape hatch); the engine-side workaround plan, to be executed
in its OWN fresh session, is `docs/2026-11-08-SQE-PLUG-rust-mitigation-PLAN.md`. Each is written to be
read with no memory of this session.

**What happened.** 16:26:35 IST, inside the manual MiniMax-M2.7 server (pid 15948,
`logs/run-2026-11-08T07-14-01Z`): `WARNING ... block/blk-mq.c:3081 blk_mq_submit_bio` immediately
followed by `BUG: kernel NULL pointer dereference, address: 0xc8` at `RIP: nvme_queue_rqs+0x19a/0x1e0
[nvme]`, via `blk_mq_dispatch_queue_requests <- blk_mq_flush_plug_list <- blk_add_rq_to_plug`, submitted
from `io_uring_enter -> io_read -> ext4_file_read_iter -> iomap_dio_*` (O_DIRECT expert read). The oops
landed **inside an RCU read-side critical section** (`Voluntary context switch within RCU read-side
critical section!`), so: the RCU grace period never completed (stalls at 16:27:35 / 16:30:35 / 16:33:35 /
16:36:35 / 16:39:35, same blocked task `P20373`), the dead task kept the io_uring ctx mutex forever
(`io_ring_exit_work` WARN 16:34:27), nothing RCU-freed was ever reclaimed -> memory-pressure storm from
16:40:46 -> desktop unusable -> power cut 16:41:54. **No OOM kill, no oomd kill** — memory pressure was
the CONSEQUENCE. First occurrence on this box (boots -2..-7 clean).

**Upstream.** Exact match to Keith Busch's linux-block report (2026-04-24): `blk_mq_submit_bio` peeks a
cached plug request, sleeps in a blocking `GFP_NOIO` split-bio alloc, plug is flushed and `cached_rqs`
freed under it, driver then gets a request with `mq_hctx == NULL`. Fix = `dc278e9bf2b9` "blk-mq: pop
cached request if it is usable" = **CVE-2026-64017**. **Ubuntu lists `linux-hwe-6.17` on 24.04 as
vulnerable with NO fixed version; fixed in `linux-hwe-7.0` >= 7.0.0-28.28~24.04.1.**

**This box runs the broken one and already has the fixed one installed:** `/proc/cmdline` =
6.17.0-35-generic; `GRUB_DEFAULT` pins it; `linux-image-7.0.0-28-generic` (7.0.0-28.28~24.04.1) is
installed AND has its `nvidia-595-open` module built. `7.0.0-38` is installed but has **no** nvidia module
(booting it = no GPU).

**Why Vaayu triggers it** (not the defect, but a huge amplifier — both preconditions are ours):
(a) io_uring only starts a block plug above 2 SQEs per enter, and the crashing frame shows `to_submit=32`
(`plan_chunks` fills the ring, `vaayu_rust/src/lib.rs:349-377`); (b) `max_sectors_kb` = `max_hw_sectors_kb`
= 128 KiB, so every ~1 MiB chunk must split -> the blocking `GFP_NOIO` alloc the patch names. At crash
time: ~0.5 s/token, 2.2-3.6 GB/token, 260-400 expert misses/token, 447 GB in one request.

**Why GRUB pins 6.17.0-35 — INVESTIGATED 2026-11-08, NO reason recorded.** 2026-05-31 10:12:07 a
user-initiated GUI update (`aptdaemon role='role-commit-packages'`) installed nvidia **595** (from 590)
together with kernel 6.17.0-35 and its module; at **10:21**, nine minutes later, `/etc/default/grub` was
pinned to it. Absent: `/var/crash` empty, no apt errors, no shell-history trace, no repo note — and the
journal retains only back to 2026-09-18 (syslog to 2026-10-19), so May is unrecoverable. Best reading:
locking the kernel/driver pair just verified by hand — inference, not evidence, so treat the pin as
possibly encoding an undocumented bad experience. NOT an nvidia-module guard: 6.17.0-40 DID get a 595
module and was blocked anyway, and the pin predates every 7.0 kernel by ~7 weeks. 33/33 identifiable
boots ran 6.17.0-35.

**USER DECISION 2026-11-08: a new kernel is too risky for them right now.** The kernel move is therefore
DEFERRED, not refused, and the Rust workaround is wanted in parallel in its own fresh session.

**Next steps:**
1. [!] Boot `7.0.0-28-generic` — **the real fix**. Blocked on the user deciding they are ready; do not do
   it unasked. Readiness already verified on-device: Ubuntu-fixed version (CVE fixed in 7.0.0-28.28~24.04.1),
   all 5 nvidia-595-open modules present, `modinfo version` 595.71.05 with the SAME `srcversion` and the same
   `Canonical Ltd. Kernel Module Signing` signer as the running 6.17 modules (Secure Boot IS enabled),
   `modules.dep` populated, no DKMS on this box. `7.0.0-38` is NOT usable as-is (0 nvidia modules; the
   595 meta stops at 7.0.0-28, which is also the newest kernel here with a 595 module). Procedure +
   escape hatch (`GRUB_TIMEOUT_STYLE=menu`, `GRUB_TIMEOUT=5`, back up `/etc/default/grub` first — there is
   NO backup today) in doc §8.4. The real risk of the move is the CUDA 13.0 / exllamav3 stack, not the driver.
   Canary after any long run: `journalctl -b -k | grep blk_mq_submit_bio` must stay empty.
   **ON THE DAY THIS HAPPENS, revisit row 2's cap — it is a CHOICE, not a correctness requirement.**
   Setting `NVME_MAX_SQES_PER_ENTER` back to `0` means `vaayu/server/config.py` AND the `ServerConfig`
   dataclass default, plus `test_the_shipped_defaults_are_the_measured_ones`, which pins `2` (so the
   suite fails until the test is updated too; its message names this condition rather than looking
   like a regression).
   **The two sides, honestly.** FOR reverting: on a fixed kernel the cap protects against nothing, and
   it is 17 `io_uring_enter` syscalls per expert read instead of 1 — carrying a workaround with no
   remaining reason. AGAINST: it measured neutral-to-better. `per_enter=2` alone was **−0.82 % on
   fused-EXL3** (Qwen3.6-35B, monotone across decode/cold/prefill-token), +0.14 % MiniMax, −0.16 %
   dense — the latter two inside noise. So the syscall count argues one way and the stopwatch the
   other; **nothing is broken if it stays.**
   **If it does stay, its JUSTIFICATION changes and the prose must change with it:** it stops being a
   CVE-2026-64017 mitigation and becomes an ordinary perf setting. Rewrite `config.py`'s comment and
   the test's failure message accordingly, or they will tell a future reader the box is mitigating a
   bug its kernel no longer has.
2. [x] Rust workaround — **DONE 2026-11-17: built, measured, PROVED, default ON, and RELEASED as
   `vaayu-rust` 0.3.0.** Plan `docs/2026-11-08-SQE-PLUG-rust-mitigation-PLAN.md` (read its correction
   banner first — its §4.1/§6/§8.3 acceptance test is refuted), results
   `docs/2026-11-17-SQE-PLUG-rust-mitigation-RESULTS.md`. **Two knobs. `0` = unlimited = bit-for-bit the
   old behaviour, which is what the CODE defaults to; the SERVER now ships `2`/`0`** (step b flipped it
   once the gate passed — this header previously said both ship `0`, which stopped being true that day):
   `NVME_MAX_SQES_PER_ENTER` (SQEs per `io_uring_enter`; `2` means
   `need_plug = max_ios > 2` is false, so io_uring never starts the block plug whose cached-request list
   the race corrupts. **It does NOT stop us reaching `nvme_queue_rqs`** — that was this row's own refuted
   claim, see step a: `nvme_queue_rqs` is driven by `plug->rq_list`, which fills under iomap's
   `nr_ios == 1` plug too, and measured FLAT at ~238k in every arm including `to_submit=1`)
   and `NVME_MAX_CHUNKS_PER_WAVE` (chunks one read
   is cut into, i.e. how many SQEs the wave needs at all; floored at the segment count since a chunk may
   not cross a segment). Env: `VAAYU_MAX_SQES_PER_ENTER` / `VAAYU_MAX_CHUNKS_PER_WAVE`, which override
   config so an arm needs no edit. Rust: `SqeCaps` on `RingState`, seeded from globals set by
   `init_ring_pool(n, qd, per_enter, chunks)`; the wave loop pushes and `submit()`s every `per_enter`
   pushes, then one `submit_and_wait(wave)` — **the wave stays whole**, so row 45 survives and the device
   sees the same reads. `legacy_read` (the pool-init-failed per-call ring) takes the caps too: it submits
   the same way and was exposed the same way.
   **MEASURED through the SERVER, mirrored arms (`off,cap,capchunk,capchunk,cap,off`) after a dropped
   warm-up, decode by DIFFERENCE so prefill cancels (the token summaries print `total=%.1f` = 100 ms
   resolution, useless at this scale), `o_direct=True` in every arm, harness
   `plans/probes/sqe_plug_ab.py`:**
   **MiniMax-M2.7 EXL3** (7 arms, 1937-tok prompt) `off` **518.86 ms/token** → `cap` 519.60 (**+0.14 %**),
   `capchunk` 515.25 (**−0.70 %**); cold wall 28.25 s → −0.39 % / −0.65 %; `expert_disk` 23.2–23.7 s in
   every arm, so all arms really streamed. **Llama-3.3-70B EXL3 dense** (13 arms) splits into two
   disk-work regimes because the pinning plan differed between boots — 12.52 vs 11.62 GB/token — and each
   arm is compared only against the `off` arms reading the same bytes: regime A `off` 3108.2 → `cap`
   −0.21 %, `capchunk` +0.71 %; regime B `off` 3002.1 → −0.11 % / +0.39 %; **both regimes agree: `cap`
   −0.16 %, `capchunk` +0.55 %.** **Output BIT-IDENTICAL in all 20 arms of both models.** Enter cost from
   the real segment layouts: MiniMax 32 chunks/17 enters → 3/2 with the chunk cap (Qwen3-Next 31/16 → 3/2,
   DeepSeek-V4 31/16 → 2/2, gpt-oss 31/16 → 6/4). Chunk cap's drive-level cost in isolation (real byte
   ranges, O_DIRECT, one ring, ABBA warm block): 2×4 MiB vs 32×256 KiB = **5.61/5.60 vs 5.62/5.62 GiB/s,
   Δ −0.3 %, inside noise.**
   **VERDICT: both arms clear the <3 % bar on both models with margin — the effects are at or below this
   box's arm-to-arm noise. RECOMMENDED default `NVME_MAX_SQES_PER_ENTER = 2`, `NVME_MAX_CHUNKS_PER_WAVE = 0`:**
   `cap` alone is dead neutral (+0.14 % / −0.16 %) and leaves chunk geometry untouched, so it does not
   disturb what P8 and the NVMe-knee work settled; the chunk cap's 16→2 syscall saving measured as nothing,
   so it buys no throughput for that extra risk and stays a reachable knob.
   **§8: knob, plumbed, reachable.** `config.py` → `__main__.py` → `app.py`'s lifespan calls
   `safetensor_model_persister.set_sqe_caps()` **BEFORE** `from_pretrained` (the rings are built during the
   load; `init_ring_pool` is a no-op after, so a later cap is inert — `test_the_caps_are_applied_before_the_model_loads`
   asserts the order). Rows in BOTH `vaayu/server/README.md` and `documentation/server.md`. `envinfo`
   reports the EFFECTIVE pair in `env.json` and both env names are in `_KNOWN_VAAYU_VARS`. An older wheel
   raises `TypeError` on the 4-arg call → falls back to the old arity and WARNS, naming `CVE-2026-64017`
   and `INERT`, because silently dropping the caps leaves an operator believing a box is mitigated.
   **Floors: `cargo test` 38 → `46 passed, 0 failed, 1 ignored`; pytest 4242 → `4267 passed, 92 skipped,
   1 failed` (364.50 s, FOREGROUND), reconciled 4360 collected = 4335 + 25 new (16 `test_sqe_caps.py`,
   1 `test_server_config_module.py`, 8 `test_docs_speed_knobs.py` — two of them pin the refutation above so
   the wrong claim cannot ship again); the 1 failure is the pre-existing
   `config_local MAX_BATCH_SIZE=3` artifact.** All 8 new Rust tests passed first run, so they were
   MUTATION-CHECKED — 5 mutants (unlimited→2, off-by-one grouping, dropped per-segment floor, ignored
   chunk cap, error accounting forgetting `handed`) each caught. One real defect found by the new Python
   tests and fixed: a negative env value parsed and clamped to `0` = *unlimited*, so
   `VAAYU_MAX_SQES_PER_ENTER=-3` would have silently DISABLED a configured cap; invalid values are now
   ignored, never clamped.
   **STILL OPEN, in order:**
   a. [x] **CORRECTED EVERYWHERE `93097a8` — the wrong claim no longer ships.** Fixed in `README.md`,
      `documentation/server.md`, `vaayu/server/config.py`, the persister comment, the Rust `SqeCaps`
      doc comment, this row's own header, and as a banner on the plan. Two tests in
      `tests/test_docs_speed_knobs.py` pin it: the doc rows must name the real fix and must NOT claim
      `nvme_queue_rqs` is eliminated, so it cannot be re-derived into the docs. The finding itself,
      kept because it is the reason the gate changed:
      **THE PLAN'S ACCEPTANCE TEST IS REFUTED — measured 2026-11-17 (`plans/probes/bpf_premise.sh`,
      root).** `nvme_queue_rqs` does NOT fall to zero with the cap on and CANNOT: hits were FLAT across
      every arm — base(32) 238566, thresh3 240335, cap2 239205, cap2chunk2 237920, **qd1(to_submit=1)
      238246**. So the plan's §1 claim "a plugged batch is the only way `nvme_queue_rqs` runs at all" is
      WRONG, and **DoD #3 as written must not be used as the gate.** It conflated two fields of the same
      plug: `plug->cached_rqs` (pre-allocated SPARES — what the race corrupts; filled ONLY when
      `nr_ios > 1`, which only io_uring's multi-SQE plug ever does here) vs `plug->rq_list` (requests for
      BATCH DISPATCH — what drives `.queue_rqs`; accumulates under ANY plug, including the `nr_ios == 1`
      plug iomap's direct-IO path starts). A ~1 MiB chunk splits into 8x 128 KiB bios, so one `io_read`
      fills iomap's own plug and reaches `nvme_queue_rqs` with no io_uring plug at all. Being IN that
      function is not the hazard; being handed a request with `mq_hctx == NULL` is.
      **The mitigation's logic is NOT refuted** — at `to_submit <= 2`, `need_plug` is false, io_uring
      starts no plug, iomap's carries `nr_ios == 1`, so `nr_tags == 1`, the batch-alloc path is skipped
      and `cached_rqs` stays empty, so the race's peek returns NULL. But that is REASONING, NOT MEASURED.
      **What the same run DID prove — the implementation, and the unit tests against the real kernel.**
      `to_submit` histograms: base `[32,64)`; thresh3 `[2,4)` 41327 = 11.00 enters/read (32 = 3x10+2);
      cap2 `[2,4)` 59808 + `[0]` 3738 = **17.00 enters/read, exactly what the unit test predicts**;
      cap2chunk2 `[2,4)` 3728 + `[0]` 3728 = **2.00, also exact**; qd1 `[1]`. Bandwidth 5.82-5.87 GiB/s in
      every arm — the ~0 cost reconfirmed on a different instrument.
   a2.[x] **CORRECTED gate RUN 2026-11-17 — IT PASSES. The mitigation is PROVED.**
      `plans/probes/bpf_cached_rqs.sh` (root), 5 probes attached, 5 s per arm. `nr_ios` (io_uring's
      plug) and `blk_mq_get_tags` (the batch allocation that FILLS `cached_rqs`): base/32 →
      `nr_ios=32` 3679 hits = 1/read and get_tags 3679; thresh3/3 → `nr_ios=3` 36930 = 10/read and
      get_tags 36930; **cap2, cap2chunk2 and qd1 → BOTH ABSENT.** So at `to_submit <= 2` nothing
      allocates a batch, `cached_rqs` is never populated, and the race's peek finds nothing —
      **precondition A is gone.** get_tags tracks `nr_ios>1` **1:1** at both plugged values
      (3679:3679, 36930:36930) and both vanish together, which retires empirically the caveat that
      get_tags' single-caller property was only recalled from kernel source. **The `> 2` threshold is
      now EMPIRICAL:** 3 plugs, 2 does not; and thresh3 is self-consistent (32 = 3x10+2 → ten enters
      carry 3 and plug, the eleventh carries 2 and does not = the 10 plugs/read seen against 11.00
      enters/read).
      Incidental: `blk_start_plug` is INLINED here, so iomap's `nr_ios==1` plug is invisible to the
      probe in every arm — does not weaken the result, since get_tags is process-wide and absent.
      `blk_mq_free_plug_rqs` never fired for us in any arm (uninformative, as flagged): `cached_rqs`
      was always fully consumed, so the race needs a CONCURRENT flush to free it mid-peek —
      consistent with 1 occurrence in 33 boots. `nvme_queue_rqs` entries DO fall with bigger chunks
      (236k → 100k → 57k at 32/2/1 chunks per read) — fewer plug flushes, but not the hazard.
      **Two script bugs fixed to get here, both mine:** v1 probed
      `__blk_mq_alloc_requests_batch`, which IS in `/proc/kallsyms` but is NOT traceable (inlined or
      `notrace`) — kallsyms is the WRONG oracle, the real list is
      `/sys/kernel/tracing/available_filter_functions` (root-only, so the script now PREFLIGHTS each
      probe); and the attach guard grepped for `"Attaching"`, which bpftrace prints BEFORE it fails,
      so one dead symbol silently killed all six arms and looked like six empty results. Guard now
      also requires the process alive and no ERROR line. Never ptrace/strace/py-spy a live Vaayu;
      kprobes are safe.
   b. [x] **DEFAULT FLIPPED ON 2026-11-17: `NVME_MAX_SQES_PER_ENTER = 2`, `NVME_MAX_CHUNKS_PER_WAVE = 0`**,
      in `config.py` AND as the `ServerConfig` dataclass default (otherwise a caller building one
      directly is silently unmitigated). This executes the plan's own pre-authorized acceptance
      (<3 % both models, ids identical) with the gate replaced, since the plan's gate was refuted.
      Verified end-to-end on a PLAIN boot with NO env override: ring line
      `max_sqes_per_enter=2  max_chunks_per_wave=0`, `env.json` storage `2`/`0`, and both env vars
      `null` — proving the value came from `config.py`, not a leaked variable.
      Chunk cap stays `0`: `2` removes the hazard alone, so the chunk cap's only remaining effect is
      2 enters per expert read instead of 16, which measured as nothing. Kept reachable.
      **REVISIT ONCE THIS BOX BOOTS >= 7.0.0-28 — a CHOICE, not a requirement; the full both-sides
      argument lives on row 1, where the trigger is.** Short version: past that kernel the cap guards
      nothing and costs 17 enters per expert read instead of 1, but it measured neutral-to-better
      (−0.82 % fused-EXL3, +0.14 % MiniMax, −0.16 % dense), so nothing is broken if it stays — only
      its justification changes, from mitigation to perf setting.
      `test_the_shipped_defaults_are_the_measured_ones`
      pins both values against the TRACKED config file and asserts the dataclass agrees; its failure
      message names the revert condition.
   c. [x] **§9 release DONE 2026-11-17 — `vaayu-rust` 0.3.0 is on PyPI, so the caps now actually SHIP.**
      Version bumped in BOTH `Cargo.toml` and `pyproject.toml` (maturin takes the PyPI version from
      pyproject, cargo from Cargo.toml — a mismatch publishes the wrong one), `maturin build --release
      --zig`, then `maturin upload … target/wheels/*.whl`. **`--zig` is mandatory**: a plain build tags
      `linux_x86_64`, which PyPI REJECTS. **Wheel only; `maturin publish` was NOT used** — with `--zig`
      it builds through an sdist and uploads the `.tar.gz`, i.e. the whole secret `src/`, which already
      happened once on 0.2.0.
      **Verified, both halves:** `https://pypi.org/simple/vaayu-rust/` lists ONLY `.whl` (0.2.0 and
      0.3.0, no `.tar.gz` — source stayed secret); and a throwaway venv with no source present
      (`python3 -m venv /tmp/t && /tmp/t/bin/pip install --upgrade vaayu-rust`) pulled 0.3.0 and reports
      `init_ring_pool(pool_size, queue_depth, max_sqes_per_enter=0, max_chunks_per_wave=0)`.
      **The ARITY is the check that matters, not that `import` succeeded** — a 2-arg wheel imports
      perfectly well and then silently takes the `TypeError` fallback, so `config.py` would claim `2`
      while the box ran unmitigated. Floors bumped to `vaayu-rust>=0.3.0` in `requirements.txt`,
      `install.sh` and `setup.py`; `tests/test_sqe_caps.py` 16 passed. **KEEP the stale-wheel fallback +
      `INERT` warning** — still correct for a user who has not upgraded, and
      `test_a_wheel_too_old_for_the_caps_says_so_and_still_loads` pins it.
      Rust repo: `e7d2215` (caps), `d87fc5c` (comment fix), `63fef53` (0.3.0), `18841b0` (lockfile).
      Vaayu repo: `bae188c` (reachable), `93097a8` (`nvme_queue_rqs` claim corrected), `0c8d310`
      (default flipped), `1950516` (floors).
   d. [x] **fused-EXL3 DONE 2026-11-17 — gate passes AND both caps are a small WIN there.**
      Gate `tests/test_fused_exl3_gate.py` with `FUSED_EXL3_CKPT=darkbit1001--Qwen3.6-35B-A3B-EXL3-6.00bpw-hb6`:
      **3 passed in 23.65 s**, ring line proves the shipped cap was live
      (`max_sqes_per_enter=2  max_chunks_per_wave=0`), **ppl 5.98** = the figure recorded for this
      checkpoint BEFORE the caps existed. A/B, 7 mirrored arms, 96-token decode slope (65 ms/token needs
      a wide slope; 16 tokens is swamped by wall noise), this model re-streams **24.44 GB per request's
      first forward** at ~4.9 GB/s even on a prefix HIT: decode `off` **66.18** → `cap` 65.63
      (**−0.82 %**) → `capchunk` 64.77 (**−2.13 %**); cold −0.51 % / −1.60 %; prefill token (the most
      disk-dominated quantity) −1.02 % / −2.03 %. **Monotone FASTER on all three metrics**, `off` arms
      bracket the rest (65.73, 66.62) while each capped arm's spread is 0.06-0.35 ms, so it is not drift.
      Bigger chunks suit a big sequential prefill — matches the drive-level finding. **The only model so
      far where the chunk cap clearly earns its keep**; does not change the shipped default, since
      `per_enter=2` alone removes the hazard and the knob is reachable.
   d2.[bug] **`CLAUDE.md` §0/§5 ARE STALE: 3 of the 6 listed on-device targets DO NOT EXIST.** Audited
      2026-11-17 against `/home/a/code/ai-ml/models` (one filesystem; nothing in the HF cache; no
      reference in any run log's `env.json`): **Qwen3-Next-80B-A3B int4 ABSENT** (§0 calls it "the
      most-tested and most perf-tuned path" and "the fastest model on this box"), **gpt-oss-20b ABSENT**
      (pages of §0 detail: S8/S14/S18/S35/S35-E/S50/S51), **DeepSeek-V4-Flash-0731 ABSENT**. Present:
      MiniMax-M2.7 135 G, Llama-3.3-70B 39 G, Llama-3.2-1B 12 G, **plus Qwen3.6-35B-A3B EXL3 52 G which
      is NOT in the §5 table at all**. Consequence: §5's "test more than one geometry" cannot be
      satisfied as written, and three MoE forwards (fused non-EXL3, whole-layer, module-list non-EXL3)
      have NO on-device model — any claim of an on-device result for them is unverifiable.
      **FIXED 2026-11-17 at the user's instruction** (`CLAUDE.md` §0 + §5, 15 edits): §0 opens with the
      DISK AUDIT and the four surviving checkpoints; the "most-tested path is non-EXL3 MoE (Qwen3-Next)"
      claim is corrected to EXL3 (MiniMax module-list + Qwen3.6-35B fused-EXL3); the dispatch table's
      whole-layer, fused-non-EXL3 and module-list-non-EXL3 rows carry `NO MODEL ON DISK` / `ABSENT`
      markers while KEEPING their perf numbers as history (the precedent the fused-EXL3 row already
      set); the **fused-EXL3 row is INVERTED the other way — it HAS a model again** (Qwen3.6-35B, gate
      3/3, ppl 5.98); "four MoE forwards have a model, fused-EXL3 is the only one that does not" becomes
      **TWO have a model and THREE do not**; "the on-device models sit on four different rows" becomes
      THREE; §5's table gains a **Qwen3.6-35B-A3B EXL3** row and marks the three absent ones ABSENT; and
      §5's "test more than one geometry" rule now states explicitly that Qwen3-235B-like, Qwen3-Next-like,
      gpt-oss-like and DeepSeek-V4-like are SYNTHETIC parametrizations whose checkpoints are gone (tests
      using them must keep passing; never claim an on-device result from them) while only MiniMax-like and
      Qwen3.6-35B-like can be checked on hardware. §8's P8 example notes Qwen3-235B is retired.
      Verified by a mention-by-mention cross-check: every named model that is absent sits next to an
      ABSENT / HISTORY / NO MODEL / gone marker.
      **Still open for the USER:** whether to re-download any of the three (that would restore coverage
      for three MoE forwards); nothing in the code depends on it.
   **It is a workaround, not a fix** — set `NVME_MAX_SQES_PER_ENTER` back to `0` once the kernel moves.

**Do NOT fold this into the run-E stall report.** `VAAYU-RUN-E-REPORT.md` §2.1 (stream starts, ~10 chunks,
then 300 s silence) also happened at 13:11 **with no kernel fault in the log** — a separate Vaayu bug, since
root-caused and fixed (see the `RUN-E-STALL` row: `_sse` goes silent for a buffered tool-call body). Only the
16:26-onward wedge is this kernel bug.

## [bug] WIRE-BATCHED-ZERO — under N≥2 a batched streaming row's `wire` carries NO per-stream token numbers — the false-healthy zeros are FIXED; LATENT, worth zero today

**Found 2026-11-08 by the WIRE-TELEMETRY Task 4 review.** `engine.py:1207` writes each batched job's row with
that job's own meter, and `_sse` does record chunks for batched jobs — so a batched streaming request gets a
**non-null** `wire` block. But the batched path never calls `note_engine_started` or `note_tokens` (only
`engine.stream` does), so nothing feeds that row's per-stream token total.

**The FALSE-HEALTHY half is FIXED (2026-11-09, `0adf669`, the whole-branch review's item I1 + its follow-up).**
`tokens_held_at_max_silence`, `buffering.tokens_buffered` and `buffering.opened_at_token` used to read **`0`**
on a batched stream that had held a whole tool call back — "the wire was quiet and nothing was generated", the
exact reading those fields exist to prevent, since the run-E class is "quiet wire, 620 tokens held".
`WireMeter._tokens_seen` now gates all three to **`null`**, so no batched row claims a measurement nobody took
(spec §4: *zero is not null*). Guard: `tests/test_wire_meter.py::
test_a_meter_the_engine_never_fed_reports_null_tokens_not_zero` — three mutants, one per guard, each reddens it.

**WHAT REMAINS OPEN, and it is a GAP not a lie:** a batched row answers *nothing* about tokens. `engine_started_s`
is `null` (the batched path never calls `note_engine_started`, so the row's `ttft_s`/`wall_s` cannot be rebased
onto the wire's arrival clock) and the three token fields above are `null` too — so the run-E question "how many
tokens sat in the buffer while the wire was quiet" has no answer on a batched row. `wire`'s chunk, comment, byte
and silence numbers, `buffering.bytes_buffered`, `id`, `client` and `cancel_reason` are all real there; only the
token/time-origin fields are missing.

**Also still open, same class, on the WARNING path (recorded 2026-11-09, code deliberately NOT changed):**
`WireMeter.open_silence()` (`wire.py`) returns `self._tokens - self._silence_from_tokens` with **no
`_tokens_seen` gate**, so on a batched stream `app.py`'s live warning prints "with **0** tokens generated and
held meanwhile" — a measurement nobody took, in `server.log`, about the very stall it is reporting. Pre-existing
(the single-line warning carried the same `{held}` before M10 split it) and worth zero at the shipped
`MAX_BATCH_SIZE = 1`, but reachable on this box's `config_local.py`. Fix it with the same `_tokens_seen` gate
whenever this row is re-opened; it needs a wording decision for the printed line ("tokens held unknown"), which
is why it was not folded into the fix wave.

**Worth zero to a user today:** the server serialises to one request at a time under `engine.py`'s `slot()`
(CLAUDE.md §8.3) and ships `MAX_BATCH_SIZE = 1`. It is reachable only once batching is turned on — which this
box's gitignored `config_local.py` does (`MAX_BATCH_SIZE = 3`), so it is reachable *here*.

**Why it was not fixed:** the standing ruling is that `note_tokens` may be called ONLY from `engine.stream`,
because it sets the meter's `_recorded` flag and calling it from `generate()` would give every non-streaming row
a `wire` block it never earned (`test_a_non_streaming_row_has_an_id_and_a_null_wire` is the guard, and inserting
`note_tokens(0)` into `generate()` was measured to turn 2 tests red). So the fix is not a one-liner in
`run_batch`: it needs a second entry point that feeds the token total without claiming a socket.
**Re-open condition:** anyone turning `MAX_BATCH_SIZE >= 2` on for real, or wiring `batched_generate` into the
server. Documented meanwhile in `documentation/server.md` § Logs ("Under a batch (`batch.n` > 1) `wire` is
partial").

## [!] S55 — batching test on DeepSeek-V4-Flash EXL3 — BLOCKED: model does not load

User picked (2026-10-15): `amanwalksdownthestreet--DeepSeek-V4-Flash-0731-exl3` (EXL3 3.0bpw, 43L, 256 experts top-6,
MLA, non-recurrent, 111 GB → streamed MoE/module-list). **PREDICTION: batching HURTS ~0.6×** (streamed MoE, routing
union/chunk — same bucket as S53 MiniMax). Would add a clean non-recurrent streamed-MoE point; does NOT settle the
VRAM-resident-MoE open question (firmly streamed). **NOT MEASURED** — load fails. Full text:
`docs/2026-10-15-S55-deepseek-v4-exl3-load-FAILED-RESULTS.md`.

**Blocked on [bug] S55-A below.** Unblocks when the EXL3 DeepSeek-V4 loader gap is fixed; then run the recipe
(serial vs batched, `batches_run>0`, warm control). Open VRAM-resident-MoE question still unanswered — may need a
different model.

## [!] S55-A — EXL3 DeepSeek-V4 won't load: port the EXISTING modeling off the fp4+TileLang flow (SUBSTANTIAL)

**LOWEST PRIORITY / likely DROP. FRESH SESSION, brainstorm first. Self-contained TASK doc (open this first):
`docs/2026-10-15-S55A-deepseek-v4-exl3-port-TASK.md`.** Re-verified against HEAD 2026-10-15 (S57). **Also
hard-BLOCKED on missing on-disk assets:** the EXL3 dir has NO `inference/` (the TileLang kernels `init_model`
requires — they implement CORE compute, not GEMMs) and NO `encoding/` (the prompt renderer), and the original
shards are gone (only the 102 GB `splitted_model/` remains). So the fresh session's FIRST step is re-sourcing
`inference/`+`encoding/` (re-download with them, take them from a fp4 DeepSeek checkpoint, or reimplement
`sparse_attn`/`hc_*`/`act_quant` in plain PyTorch) — not coding. EXL3-UP (1.6.2) is now shipped and does NOT
fix this.

**Scope settled 2026-10-15 by a worktree spike (two earlier framings — "one-line guard" then "write arch from
scratch" — were BOTH wrong).** The DeepSeek-V4 arch ALREADY exists in Vaayu (`vaayu/model_code/deepseek_v4/
modeling_deepseek_v4.py`, 1740 lines: MLA, sparse indexer, MoE, custom cache) and its module tree MATCHES the EXL3
checkpoint (same `attn.wq_a/wq_b/wkv/wo_b`, `compressor`, `indexer`, `experts.N`, `shared_experts`, `gate`, `hc_*`).
So NOT a rewrite. Why it fails: (1) the generic EXL3 strategy (`loader_strategy.py:472` `setup_model`) swaps every
`nn.Linear`→`ExLlamaV3Linear`, but this modeling is built from the custom `DeepseekV4Linear`, so nothing gets swapped;
(2) `init_model` calls fp4-only `fp4_group_size_from_split` + loads TileLang kernels from `inference/` (absent in EXL3);
(3) **the TileLang `kernels()` implement DeepSeek-V4's CORE compute, not just the weight GEMMs** — `sparse_attn`
(MLA sparse-index attention, `modeling:1394`), `hc_split_sinkhorn`/`hc_head` (`:1479/:1606`), `act_quant` — and those
are fused inline in the attn/compressor/indexer forwards and ship only with the fp4 checkpoint, not the EXL3 one.
**Real work:** build `nn.Linear` at each quantized site when `is_exl3` (so the generic swap + module-list expert
injection fill them with trellis QMatrix), rework the attn/compressor/indexer forwards from the fp4 `act_quant+gemm`
pattern to EXL3-linear calls while KEEPING `sparse_attn`/`hc_*` (and SOURCE those TileLang kernels — weight-quant-
independent, reusable, but the EXL3 download lacks them), handle `wo_a` as 8 slices (`wo_a.slice.0..7` in EXL3 vs one),
skip fp4_group_size/TileLang-load when EXL3. **Days of surgical work, own spec+plan+tests.** Full evidence:
`docs/2026-10-15-S55-deepseek-v4-exl3-load-FAILED-RESULTS.md`. **The EXL3-UP upgrade does NOT fix this** (1.6.2 adds
DeepSeek-V4 to exllamav3's OWN model framework, which Vaayu doesn't use). Low value (predicted-redundant datapoint) —
do last or drop. The 102 GB `splitted_model/` is the only copy left (S55-B); keep it only if pursuing this.

## [ ] S55' — (if DeepSeek-V4 EXL3 stays blocked) pick another not-on-disk model for the sweep

The VRAM-resident-MoE open question (does `is_moe` alone mispredict the batching sign for a MoE whose experts fit in
VRAM?) is still unanswered. If S55-A is not fixed, stage a different model to answer it — ideally a small MoE that is
VRAM-resident, not streamed. ASK THE USER before staging.

## [ ] TOOLCALL-STREAM-BARE — markerless (bare-JSON) streamed tool call leaks to content — PENDING, NEED TO FIX

Llama's native tool call has no wrapper marker, so `open_marker==""` and `app.py` `_sse` cannot buffer mid-stream →
a Llama *streamed* tool call also arrives as `content` (the first balanced JSON object) alongside the final
`delta.tool_calls`. Non-streamed Llama is clean; MiniMax/Qwen (marked) stream clean, so **not Rudra's path today**.
Fix = when `req.tools` is set AND the format has no `open_marker`, suppress all content deltas and emit only at the
final event (buffer the whole turn); cost is that turn loses token-streaming even for a plain-text answer. TDD with an
app-level streaming test over a markerless (bare-JSON) format.

## [ ] (2-open) [bug?] server tool-call-as-raw-text under batched streaming — unreproduced, no defect located

(From S52.) Rudra saw a planner tool call returned as raw `<tool_call>` text under batched decode (2/2), never
serial. Engine corruption was REFUTED bitwise (S52) and code review found no batched-vs-serial tool-call gap (batched
finalize parses tool calls like serial; app.py streaming suppression is uniform). To close: a SERVER-level repro —
`MAX_BATCH_SIZE>=2` + sdpa, two concurrent `/v1/chat/completions` with `tools` + `stream=true` at `max_seq_len<=16k`;
check whether streamed `content` ever leaks `<tool_call>` when batches form, vs serial. Then confirm-or-refute, or
file a real `[bug]`. **Low priority** — #37 is DEAD regardless.

**S55's measurement recipe, moved with it:**

**Server batching measurement recipe (for S55):** harness `plans/probes/p10e_server_ab.py`. Point
`vaayu/server/config_local.py` at the model + `ATTN_IMPLEMENTATION="sdpa"`; boot once at `MAX_BATCH_SIZE=1` (serial:
2 concurrent clients queue) and once at `=2` (batched). Run `--clients 2 --turns 1`, small prompt/`max_tokens` if the
model is slow. `aggregate_timed_wall` = max of the 2 walls; speedup = serial ÷ batched. `batches_run>0` from
`/health` MUST hold or the number is not batched decode. Add a warm-serial control (reboot MBS=1 after the batched
arm) to kill page-cache/ordering confounds. Back up and RESTORE the user's `config_local.py` after; leave no server
running. Boot/kill a background server with the Bash tool; `pkill -9 -f "python -m vaayu.server"`.



## [x] SAFE-WINDOW-ADVERT — CLOSED 2026-12-02: `safe_prefix_chain` on `/health` and `/v1/models`

**Verdict:** see the `[x] SAFE-WINDOW-ADVERT` paragraph in `todo.md` (the durable verdict; this archive keeps the pre-close row).

Original row, verbatim (one edit: "four consumers" softened, marked inline):

## [ ] SAFE-WINDOW-ADVERT — advertise the DERIVED safe window, so Rudra clamps to a number that cannot go stale

**READ BEFORE STARTING — pre-gathered 2026-12-02 on D4's close, so this row starts cold without reading that
session: `docs/2026-12-02-D5-safe-window-advert-INPUTS.md`.** Every claim in it was verified against the tree or
the box that day (CLAUDE.md's no-guesswork rule), and anything unverified is marked as such. Durable summary of what it
found, because `docs/` is gitignored (§7):
1. **The gate is OPEN.** Both D1 (`todo-backlog.md:88`/`:97`) and D2 (`:918`) are closed.
2. **THREE of this row's four citations below are WRONG.** `/health`'s `max_seq_len` field is at `app.py:680`
   (not `:670`); `/v1/models`'s is at `:733` (`:723` is the handler line); `prefix_sessions: int = 3` is at
   `app.py:105` on `ServerConfig`, NOT in `config.py`. And **"propose it in HANDOFF §17" is stale by four
   supersessions — the last section is now §21, so the proposal goes in §22.** Check the last section number
   again before writing; this trap has now bitten three rows running.
3. **A HARD CONSTRAINT THIS ROW OMITS:** `config_local.py:60-71` records that `MAX_SEQ_LEN = 32768` IS EXACTLY
   `S_max` on this box, with one 512-token chunk of headroom — below 12.71 GiB of free VRAM at load the boot
   REFUSES (`VramPlanError`, exit 3) and the unit stays failed until a human runs `systemctl start`. An `S_max`
   read off an OLDER boot must never be pinned (a 26,620 pin derived minutes earlier was refused on the next
   boot). So the advertised number cannot be captured once — it must be derived at the boot that serves it,
   which decides this row's open "load or per GET" question.
4. **The eviction floor is not in this row's formula:** the loop keeps one entry regardless of budget
   (`while current_bytes > budget and len(pool) > 1`), so the FLOOR is ONE full-length entry — 3.3 GiB at a
   13,926-token chain, **6.6 GiB at 27,853** against ~1.5 GB of real margin, ~4.0 GiB at 0.61x packing.
5. **THE FORMULA'S PACKING CONSTANT IS UNSETTLED:** this row says `x 0.61` with "measured 0.55x on this model",
   while `config_local.py` uses 0.61x. **Two numbers for one constant** — settle it BEFORE using the worked
   table below to pick a window, since every figure in it depends on it.
6. **NOT build-ready on its design question.** Unlike D4, the field's name/shape is undecided and Vaayu
   committed (§15.5) to proposing it to Rudra BEFORE shipping. That is a round trip, not a build step.

**BUILD DOC (self-contained, build it cold):** `docs/superpowers/specs/2026-11-25-D5-safe-window-advert-design.md`
— **D5 of 8. NEEDS D1 AND D2's NUMBERS; do not ship before both.** Filed 2026-11-25 from
`HANDOFF-RUDRA-CONTEXT-2026-11-24.md` §11.9/Q9 (Rudra asks what number to enforce) → §12.1 (Vaayu's formula and
preference) → §15.5 (Rudra agrees and takes the interim).

**Why.** Vaayu advertises `max_seq_len` on `/health` (`server/app.py:670`) and `/v1/models` (`:723`). That is the
**hard ceiling, not the safe one**, for two measured reasons: at 32,768 one full-length prefix entry is
32,768 × 248 KiB = **7.75 GiB**, so the ~12.9 GB pool holds about **1.7** of them against ~3.2 at 16,384, and
with `PREFIX_SESSIONS=3` the pool goes over capacity and evicts; and **§14's "ceiling 32768" is verified WARM
ONLY** (D2). Rudra's R1 derives its trigger as `window × 0.85` from whatever Vaayu advertises, so advertising a
number Rudra cannot safely fill makes runs LESS stable and both sides would misread the deaths as a flash-flip
regression.

**DECIDED intent (agreed with Rudra, §15.5): do NOT hardcode a clamp constant** — Vaayu advertises, Rudra clamps,
*"for the same reason R1 exists at all: a number that lives on one machine and is copied to the other goes
stale."* **OPEN:** the field name/shape (**propose it to Rudra in HANDOFF §17 before shipping** — Vaayu said it
would), the number itself (an output of D1/D2), and whether it is computed at load or per GET.

**The formula is fixed (§12.1); only the number moves:**
`entry = chain_tokens × 248 KiB × 0.61` (9-bit packing; **measured 0.55× on this model**),
`chain_tokens = window × 0.85`, and `PREFIX_SESSIONS (3) × entry <= pool budget (12.82 GB today)`.
16,384 → chain 13,926, entry 2.16 GB, 3 sessions **6.47 GB** (comfortable). **24,576 → 20,889 / 3.23 / 9.70 GB —
the largest window with real headroom.** 32,768 → 27,853 / 4.31 / **12.94 GB = 0.12 GB OVER**, i.e. ~2.97
sessions. Uncompressed, three 32 k sessions would need **21.2 GB** against the same budget.

**The cliff is not graceful**, which is why advice beats discovery: at 7.4 k a turn-2 match fell **7422/7517 →
44/7517** and TTFT went **25.0 → 51.3 s** — reuse collapses to zero rather than degrading.
**Interim Rudra already accepted:** warn (not refuse) when a project's `context_tokens` exceeds advertised
`max_seq_len × 0.75` = **24,576** today. Rudra's hold on R1 covers its DEFAULT only — a user who hand-edits
`context_tokens = 32768` gets 27,853-token chains today with no code change on either side.
**Rudra-side blast radius, so it is not discovered later:** their `context_tokens` also drives tool-result
eviction thresholds and the memory recall budget (`context/budget.py`, `RECALL_FRACTION = 0.02`) — one number,
several consumers. [SOFTENED 2026-12-02 at close: this said "four"; only THREE mechanisms are listed (compaction trigger, `evict_limit`, `RECALL_FRACTION`), their tree is not on this box and the claim is dated 2026-11-25, so the count is unverifiable from here. The 2026-11-25 dating of the claim stands: re-verify on their tree before relying on it.]

**§8:** probably no knob (derived, like `max_seq_len`'s own advertisement) — state it, don't assume it; both
`app.py:670` and `:723` must carry it. Rudra already fetches `/v1/models` at startup and reads only
`batching.recommended_client_concurrency`, **discarding `max_seq_len`, a sibling key in the same response** — so
a new sibling costs them one line. **Stop rules:** no hardcoded constant; do NOT start refusing between the safe
window and `max_seq_len` (advice, not policy); no `max_tokens` recommendation here (deferred, depends on
ELASTIC-TIER-MINIMAX); `PREFIX_SESSIONS 3 → 2` is REFUTED as a way to buy window (zero saving against the cap,
and it moves the pool toward that cliff).
