# TODO — Vaayu pending work

**CLEARED 2026-10-14 at the USER's request.** Everything prior — all closed rows, the sequences S1…S51, the
numbered backlog, the ARCHIVE and the **SETTLED — DO NOT RE-OPEN** list — was removed from this file and from
`todo-backlog.md` on that date. **None of it was lost:** both files are git-tracked, so the full prior history is in
`git log -p -- todo.md todo-backlog.md` (last pre-clear state is `main` at `07b5279`, 2026-10-14). The old backlog's
SETTLED list of refuted perf ideas lives there too — read it from git before proposing perf work.

## What we are working on (read this first)

**THE LIVE THREAD (2026-11-25): the Rudra handoff build-out — EIGHT features, ONE PER FRESH SESSION, IN THIS
ORDER.** Source: `HANDOFF-RUDRA-CONTEXT-2026-11-24.md` (repo root, git-tracked, self-contained — both cost laws,
the 1125 s compaction decomposition, Rudra's two replies, and §16's root cause of the OOM kills). Each feature
has a **self-contained design doc** written 2026-11-25 so it can be built COLD, in a fresh session, without
reading this thread. **Pick the lowest-numbered doc that is not closed.** `docs/` is gitignored (§7), so every
row below also carries its own numbers — the doc is the detail, never the only copy of the conclusion.

**FACT AUDIT, 2026-11-25.** Every Rudra-side `file:line` in those docs was verified against Rudra's tree
(`/home/a/code/ai-ml/agent/RudraAnvil`, `main` **`cba6fff`**; the handoff quoted `d5c7e61`). Result:
`docs/2026-11-25-handoff-feature-docs-FACT-AUDIT.md`. Headlines that matter to the plan — **`max_seq_len`
appears ZERO times in Rudra's `src/`, and `"max_output_tokens": None` still ships, and there is no
Rudra-owned summarization middleware: R1, R6 and R2 are ALL still unshipped, so nothing on Rudra's side
has changed since the measured run.** The 0.85 compaction fraction is confirmed at upstream source
(`deepagents/middleware/summarization.py:34`), so the D7 discriminator (13,926 vs 27,853) is read off
source on both sides. `subagents/build.py` and `loop/engine.py` line numbers in the handoff have
**drifted**; `llm/providers.py`, `llm/probe.py` and `agent/planner_agent.py` have not.

| # | feature | doc, in `docs/superpowers/specs/` | row below | gate |
|---|---|---|---|---|
| **D1** | HOST-RAM-CEILING — unpin the parked prefix pool, ship a safe default (+ drop the `DEFAULT_STREAM=False` override) | `2026-11-25-D1-host-ram-ceiling-design.md` | `[bug] HOST-RAM-CEILING` | none — **START HERE** |
| **D2** | COLD-FIRST-LONG-PREFILL-OOM — a cold boot's first long request CUDA-OOMs | `2026-11-25-D2-cold-first-long-prefill-oom-design.md` | `[x] COLD-FIRST-LONG-PREFILL-OOM` | **DONE 2026-11-27 — R1 RELEASED, handoff §19.** Cold long first request serves up to 27,800 tok measured (not a ceiling); open items in the closed row below |
| **D3** | SIGNAL-STOP-IGNORED — the orphaned request and the signals it swallows | `2026-11-25-D3-signal-stop-and-orphan-hang-design.md` | `[bug] SIGNAL-STOP-IGNORED` | run AFTER D1 (memory confound) |
| **D4** | `usage.prompt_tokens_details.cached_tokens` on both response paths | `2026-11-25-D4-cached-tokens-usage-design.md` | `[ ] CACHED-TOKENS` | none |
| **D5** | advertise the derived SAFE window, so Rudra clamps to a number that cannot go stale | `2026-11-25-D5-safe-window-advert-design.md` | `[ ] SAFE-WINDOW-ADVERT` | **needs D1 + D2's numbers** |
| **D6** | `ttft_s: null` on non-streaming rows drops them out of every prefill fit | `2026-11-25-D6-ttft-nonstreaming-design.md` | `[bug] RUDRA-RUN-TELEMETRY` 1st bullet | must precede D7 |
| **D7** | verify the raised ceiling on a real Rudra run — **MEASURE ONLY, no engine code** | `2026-11-25-D7-verify-ceiling-design.md` | `[~] RUDRA-CTX-COMPACTION` 3rd task | **BLOCKED until Rudra ships R1** |
| **D8** | elastic expert tier on MiniMax — INVESTIGATION, real chance of refutation | `2026-11-25-D8-elastic-tier-minimax-design.md` | `[ ] ELASTIC-TIER-MINIMAX` | none; gates nothing |

**Joint order agreed with Rudra** (handoff §11.7, amended by §16.3). **Vaayu:** D1 → D2 (which releases R1) →
D4 → D5 → D7 → D8, with D3 and D6 slotted where they fit. **Rudra:** **R6** (`max_tokens` on every request) and
**R2** (cap the compaction summary at ~250 tokens) are clear to go now and depend on nothing of Vaayu's; **R1**
(derive the compaction trigger from the advertised window instead of a hand-written `context_tokens`) is **HELD
by agreement** until Vaayu reports that a cold long first request is safe; **R5** then **R3** come last, with
evidence from D4. **One change per measured run**, or neither side can attribute the result.

**Three things in that handoff are CLOSED — do NOT rebuild them.** (a) `EMPTY-BREAKDOWN-STOP`: the 3-token
completion was the literal word `DONE`, a sentinel Rudra's own breakdown prompt asks for — NOT A DEFECT, and
Vaayu's `ENABLE_THINKING`/`<think>` hypothesis is REFUTED (§15.1, §16). (b) **Option B**, a PSI
`MEMORY_PRESSURE_WATCH`-triggered cache shed: REFUTED by measurement — PSI stayed **0.00** through the entire
climb and first exceeded 1.0 **two seconds** before the fatal peak, so there is no usable warning window for
unreclaimable memory. (c) the handoff's **V5** (prefix budget at the new ceiling): subsumed by D1, same defect
from the other end. The **heartbeat-cadence** defect stays **unprioritised** — Rudra's inter-chunk timeout is
600 s in those runs (300 s default) against Vaayu's worst measured wire silence of **17.66 s**, 17–35× under, so
it cannot be costing them runs.

---

**PREVIOUS THREAD, whose key output is still the standing rule.**

Before 2026-11-25 the live thread was the **N>1 batching sweep through the server** and acting on what it found
(now CLOSED; its rule below still stands and is cited by the rows). N>1 batching = the
server fusing several *concurrent* client requests into one batch (`MAX_BATCH_SIZE>=2`, sdpa only). The client
(Rudra — a local-first autonomous coding agent, provider-agnostic, talks OpenAI-wire to Vaayu; its brief is
`docs/rudra-batching-findings-2026-10-14.md`) controls whether it fans out concurrent calls at all.

**The rule the sweep established (its key output):** on a streaming engine, batching **HELPS when the lanes SHARE
the bytes streamed off disk** (dense — all lanes use identical weights, one read serves both, prefill+decode) and
**HURTS when they DIVERGE** (MoE — two lanes route to different experts → the batch streams the routing UNION,
~2× expert bytes, per chunk). So batching is NOT dead engine-wide: dead for the on-disk MoE forwards, live for dense.

Measured so far (all CLOSED, full text + numbers in `todo-backlog.md` ARCHIVE):
- **S52** Qwen3-Next-80B (MoE, non-EXL3, recurrent): #37 **DEAD** on 16 GiB (recurrent prefix-cache conflict + VRAM
  ceiling); engine decode proven correct; array-of-parts ingress fix shipped (`645da6a`).
- **S53** MiniMax-M2.7 (MoE EXL3, streamed): batching **0.60× (1.67× SLOWER)** — routing union per chunk.
- **S54** Llama-3.3-70B (dense EXL3, streamed): batching **1.25× FASTER** — shared weights, no union.

Status keys: `[ ]` pending · `[~]` in progress · `[x]` done and verified · `[!]` blocked · `[bug]` open bug/regression.
Protocol: `CLAUDE.md` §6 (this ledger), §7 (all plans / RESULTS go in `docs/`, gitignored — so every row carries its
own numbers), §8 (every change must reach the server; say if it is banked).

**Suite floor (CURRENT, measured 2026-11-28 on branch `d1-q1-tier-starves-restore` at `1b5e4dc`): `4444 passed,
92 skipped, 23 warnings in 368.36s (0:06:08)`** (FOREGROUND, run by the controller on the UNMERGED branch at
`1b5e4dc` -- the branch was never merged, so no merged-result line exists for this floor; not a subagent-reported
line). Reconciled as the previous floor below `4441` + **3**, the three being the new
`test_restore_cut_is_temporary_so_it_leaves_the_layer_range_alone` over the three MoE geometries
(`MOE_GEOMETRIES`), in `tests/test_admission_tier_eviction.py` (the final-review fix for the guard's permanent
layer-range narrowing). The implementer's own run of the same result was 368.42s: two runs, one result.
Previous floor, for the record (measured 2026-11-28 on the same branch at `3625474`): `4441 passed, 92 skipped,
23 warnings in 370.11s (0:06:10)` (FOREGROUND, controller, UNMERGED branch, not a subagent-reported line; the
`369.59s` in the row evidence below is the implementer's run of the same result -- run-to-run noise).
Reconciled as the previous floor below `4403` + **38**, every one of them in the only two
test files this branch added tests to: `tests/test_prefix_restore_decline.py` (new, 0 -> 10 collected) and
`tests/test_admission_tier_eviction.py` (76 -> 104 collected, +28); 28 + 10 = 38 = 4441 - 4403 (`git diff --stat
7d9df07..3625474 -- tests/` also shows one-line edits to `test_prefix_hit_bitwise_gate.py` and
`test_speculative_prefix_reuse.py`, which add no tests). Gates on this branch: dense 1B 6/6 (5.87 s), dense 70B 6/6
(90.09 s); fused-EXL3 not re-run. CORRECTED 2026-11-28 (final review): the old justification said the guard does not
reach fused-EXL3; it DOES (fused-EXL3 is a non-elastic tier load, so the guard's CUDA reads and eviction run
there). The gate is safe to skip only because `tests/test_fused_exl3_gate.py` runs with
`enable_prefix_cache=False`, so no HIT ever reaches the guard. **COVERAGE HOLE: the fused-EXL3 prefix-HIT path
has NEVER run on device, and no existing gate can cover it, because that gate disables the pool.**
Previous floor, for the record (measured 2026-11-27 on `main` at the `d1-task5-floor-warning` merge): `4403 passed,
92 skipped, 0 failed` (**4495 collected**, 373.19 s, FOREGROUND, run by the controller on the MERGED result --
not a subagent-reported line). Reconciled as the 4486 floor below + **9**, every one of them in the single new
file `tests/test_prefix_floor_warning.py` (`pytest --collect-only -q` on that file = 9). Gates at that commit:
dense 1B 6/6 (5.87 s), dense 70B 6/6 (90.66 s), fused-EXL3 3/3 (24.67 s) -- the prefix pool is shared infra,
so all three were required.
Previous floor, for the record (measured 2026-11-27 on branch `d2-cold-cell` at `d0dcfc7`): `4394 passed, 92 skipped, 0 failed`
(**4486 collected**, 382.20 s), from the `4323 passed, 92 skipped / 4415 collected` floor at `main` `8cbad32` below: +71 passed,
+71 collected, every one of them a new test of the D2 cold-cell branch (`git diff --stat 8cbad32..d0dcfc7 -- tests/`).
Reconcile by collected count at each commit. **All three gates WERE re-run at the final-wave HEAD** — see the closed
row's gates bullet below (dense 1B 6/6 ppl 11.90, dense 70B 6/6 ppl 8.87, fused-EXL3 3/3 ppl 5.98).
Previous floor, for the record: `4323 passed, 92 skipped,
0 failed` (371.92 s on the merged tree, `./venv/bin/python -m pytest -q`), reconciled **4415 collected** =
the 4396 below + 19, every one of them in the only three test files `d2-tier-margin` touched
(`git diff --stat 1278cab..8cbad32 -- tests/`): `test_vram_plan.py` 139 -> 152, `test_moe_geometry.py` 4 -> 9,
`test_budget_sites_cgroup_aware.py` 3 -> 4 (146 -> 165 collected across the three; re-collected per file
2026-11-26, not assumed).
Previous floor, for the record: `4304 passed, 92 skipped,
0 failed` (361.36 s, 2026-11-25 at the tip of `d1-host-ram-ceiling`), reconciled **4396 collected** = D1 Task 1's 4384
at `c525e29` + 12, every one of them in the only four test files this branch touches
(`git diff --stat c525e29..HEAD -- tests/`): `test_fp8_prefix_cache_moves.py` 3 -> 8,
`test_hybrid_attention_cache.py` 43 -> 45, `test_prefix_cache.py` 42 -> 46, `test_windowed_kv.py` 35 -> 36
(123 -> 135 collected across the four). 11 of the 12 are the branch's own commits; the 12th is the final
fix wave's `test_store_failure_keeps_the_entry_already_under_that_id`.
Previous floor, for the record: `4292 passed, 92 skipped, 0 failed` (426.13 s, 2026-11-25 at `c525e29`,
4384 collected) = the 2026-11-17 SQE-PLUG floor's 4360 + 24 new: 23 in five new files (12
`tests/test_cgroup_aware_budget.py`, 3 `test_budget_sites_cgroup_aware.py`, 3
`test_direct_io_cgroup_aware.py`, 2 `test_envinfo_cgroup_fields.py`, 3 `test_prefix_hit_bitwise_gate.py`)
+ net 1 in `test_server_app.py` (`ccfbfd1` added, `6af2747` dropped one).
**THE SUITE IS NOW FULLY GREEN — the long-standing "1 failed" is GONE**, see the paragraph below.
Previous floor line, for the record: `4267 passed, 92 skipped, 1 failed` (364.50 s, 2026-11-17, 4360 collected).
`cargo test` in `vaayu_rust/`: **46 passed, 0 failed, 1 ignored** — needs a current
build (`maturin develop --release` in `vaayu_rust/`, with `VIRTUAL_ENV` set).
**Reconcile by COLLECTED count at each commit, never assume it** (`pytest --collect-only -q`). Earlier floors
(4242 / 4136 / 4134 / 4094 / 4092) and their per-commit reconciliations are in `git log -p -- todo.md`.

**The old "1 failure" is CLOSED, 2026-11-25:** it was `test_max_batch_size_defaults_to_one`, failing because the
gitignored `config_local.py` shadowed `config.py:195`'s `MAX_BATCH_SIZE = 1` with `3`. **That override was removed
from `config_local.py` on 2026-11-17** (its own comment says so; verified on disk 2026-11-25, md5
`bbabfcc08c88ad92314efcd2c23403c4`), so the floor line kept carrying a failure the box no longer had. Measured
clean today: `0 failed`. Do not expect or excuse a failure here again. Two on-device gates skip unless their env is set: `DENSE_CKPT=`
(`tests/test_dense_gate.py`, Llama-3.2-1B 6 s + Llama-3.3-70B 2 min) and `FUSED_EXL3_CKPT=`
(`tests/test_fused_exl3_gate.py`, `darkbit1001--Qwen3.6-35B-A3B-EXL3-6.00bpw-hb6`, 3/3 in ~24 s, ppl 5.98).
**All three ran GREEN at this floor, 2026-11-25** (FOREGROUND; both gates assert a perplexity ceiling, so
a pass carries the ppl): dense `DENSE_CKPT=.../Llama-3.2-1B-Instruct` **6 passed, 5.84 s**, ppl 11.90;
dense `DENSE_CKPT=.../archish9--Llama-3.3-70B-Instruct-exl3-4.5bpw` **6 passed, 93.20 s**, ppl 8.87;
fused-EXL3 `FUSED_EXL3_CKPT=.../darkbit1001--Qwen3.6-35B-A3B-EXL3-6.00bpw-hb6` **3 passed, 28.21 s**,
ppl 5.98 (`attn=sdpa`, 40 layers).
**Re-establish this floor at the top of the next session before changing CODE.**

---

# OPEN

**Closed rows are NOT here.** 19 `[x]` rows were moved out 2026-11-25 with their full text and numbers to
`todo-backlog.md`'s *ARCHIVE — rows closed before 2026-11-25*: the prefix-cache set (`DENSE-PREFIX-INERT`,
`PREFIX-SPEC-SILENT`, `PREFIX-SPEC-NO-RESTORE`, `SDPA-PREFIX-HIT`, `PREFIX-CAPACITY-RESIDUE`, `PREFIX-HIT-GATE`),
`ATTN-AB`, `LOG-FOLDER-PEER-IP`, `RUN-E-STALL`, the SSE keepalive row, `EMPTY-BREAKDOWN-STOP`, the fused-EXL3
crash + `FUSED-EXL3-GATE`, `EXL3-UP`, `EXL3-K`, `S55-B`, `S56`, `TOOLCALL` and `TOOLCALL-RT`. Rows below cite some
of them by name (e.g. `ATTN-AB`'s `sdpa` +2.2 %) — look there, not in git.

## [x] COLD-FIRST-LONG-PREFILL-OOM — **CLOSED 2026-11-27 (branch `d2-cold-cell`, `8a6a1f5..e376fd9`): a cold boot's first long request now SERVES at all four release-bar cells — A, B at 21,550 tok / `PREFIX_COMPRESS=None`, C2, D2 at 27,802 tok / `PREFIX_COMPRESS=9` on the untouched pinned config (`finish: "length"`, ttft 160.57 / 163.60 s, peak VRAM 15.03-15.09 GB of 16) — plus a fresh boot with TWO consecutive long requests (129.22 / 129.05 s); decode graphs kept, 115-143 experts evicted at the first decode forward, warm 6/6 with decode 0.6441 vs 0.6339 s/token (+1.6 %); 27,800 tok is the largest cold request MEASURED to serve, NOT a ceiling (no N bisected); conditional on no other GPU process (rustdesk 148 MiB held in every arm). R1 is RELEASED: handoff §19.**

**Full text of this row:** `todo-backlog.md`, section "ARCHIVE — rows closed 2026-11-27". Detail: `docs/superpowers/specs/2026-11-25-D2-cold-first-long-prefill-oom-design.md` §5.4 and `docs/superpowers/specs/2026-11-25-D2-artifacts/cold-cells-RESULTS.md` Part I (both gitignored; this row carries its own numbers).

**Mechanism, in one paragraph.** The expert VRAM tier was sized once at load and filled to that budget on the first decode token, on a request whose free VRAM a 21.5 k prefill had already spent (37.75 MiB free at the failing moment). `rebased_tier_budget` (`vaayu/vram_plan.py`) now re-applies the load-time inequality against MEASURED driver-free VRAM once per request at the prefill -> decode boundary (budget 2962 -> 1821 MiB on the cold cell, ~205 MiB left free), and the cut is REFUNDED relatively before the next request's prefill. Suite: **`4382 passed, 92 skipped, 0 failed` (4474 collected)** at `e376fd9`, from `4323 / 4415` at `8cbad32`.

**Two regressions this work met, both fixed.** (1) The first version left the cut in force through the NEXT request's prefill: **1.70x warm TTFT** on sessions 2-6 (mean 129.22 -> 219.05 s vs a control at `8cbad32` flat at 128-141 s), because `moe_patch.py:3435-3445` sizes chunk-major prefill retention off the tier's `budget_bytes` (counterparts `:2013`, `:2894`). Refund-before-prefill: warm TTFT 124.21-130.46 s, 0.98-1.00x of control. (2) A request dying mid-decode left its **8.32 GB KV cache as unreachable cyclic garbage**, and the server freezes gc after load (`vaayu/utils.py:80`), so the NEXT long request was REFUSED (`VramPlanError`, `max_seq_len=8192`) until restart; `gc.collect()` freed 1616 objects = the cache's byte count. Fixed by `release_exception_frames` at the three error bridges plus one re-plan after `gc.collect()` + `empty_cache()` on a refusal; request 2 now admitted at 32768 and served.

**CLAUDE.md §8:** (1) NO KNOB — not dying when a cache can be evicted is correctness, not policy. (2) PLUMBED — `forward`'s `_reset_now` hook, `forward`'s first-prefill-pass refund, `BatchScheduler._run`, `EngineHandle.slot()`, `_assert_context_fits`. (3) REACHABLE AT N=1, the server's only mode — only `scheduler.py` calls `engine.generate`/`stream`/`run_batch`, all inside `_run`. (4) NOT BANKED. `documentation/TUNING.md` not touched: no user-visible setting or default changed.

**STILL OPEN (this row spawned them; do not lose them):**
- [ ] **The belt in `decode_graphs.py` (`_make_room`, `_guarded`) ships UNEXERCISED on device:** 58 requests, 53 with the re-base line counted, 5 without retained stdout, 0 firings. A belt not yet needed, not a measured fix. Re-open condition: any arm where a `tier re-base:` line appears twice in one request. The final review's I1 named a specific hazard in it: the belt's re-base used to be BIDIRECTIONAL, and the boundary re-base's own `empty_cache()` returns bytes to the driver, so the belt's re-read saw MORE free and could GROW the tier back by the outstanding cut (up to the 944 MiB the cold failure recorded) just before the reference's expert injections. Fixed in the final wave (`_rebase_expert_tier(shrink_only=True)`, unit-tested with a mutant) but the grow-back was never seen on device either way.
- [ ] **[bug-minor] `stats["made_room"]` counts the belt FIRING, not room obtained** (`decode_graphs._make_room`): a model with no re-base, a re-base that raised, and a shrink that freed 0 bytes all record 1. Any dashboard reading it as "the belt helped" over-reads. Fix when the belt is first exercised on device: count only a re-base that cut something.
- [x] **`DecodeGraphRunner._warned` under-reported persistent starvation** (final review I3, introduced by this branch's re-arming of memory refusals): one `WARNING: decode graphs refused ...` per process while the refusal, failed capture and eager fallback repeated every request; a test pinned that. FIXED in the final wave: reasons a transient refusal printed are cleared at `begin_forward`; structural ones stay once per process (test `test_a_structural_refusal_warns_once_for_the_process_a_transient_one_per_request`).
- [ ] **[bug] A refused admission now evicts and caps the expert tier TWICE (M3)** (once per plan in `_assert_context_fits`'s retry), and nothing on this branch restores that cap, so a double refusal leaves the tier capped deeper until reload. Pre-existing mechanism (`_assert_context_fits_once`'s S18 evict-and-cap), amplified 2x by the retry. The elastic-tier admission is NOT affected: it writes its budget absolutely and a retried `admit` is idempotent (test `test_a_retried_elastic_admission_is_idempotent`, real `ElasticTier`; the gpt-oss checkpoint is absent so on-device is unverified).
- [ ] **M1's guard on `forward`'s first-prefill refund hook has no unit test** (`vaayu_base.py`, the `_refund_expert_tier()` call under `_already_reset`): driving `forward` needs a full model. The scheduler gate and `EngineHandle.slot` guards are tested.
- [x] **Gates re-run at the final-wave HEAD (2026-11-27):** dense 1B 6/6 ppl 11.90, dense 70B 6/6 ppl 8.87, fused-EXL3 3/3 ppl 5.98 (ceilings 25.0 / 25.0 / 20.0); suite 4394 passed, 92 skipped of 4486 collected. Previously: **Gates last measured at `1849878`, not HEAD:** dense 70B 6/6 ppl 8.87 and fused-EXL3 3/3 ppl 5.98 (ceilings 25.0 / 20.0); 1B dense 6/6 ppl 11.90 at `416a31c`. No-regression evidence ONLY: dense has no expert tier (20 of the 70B's 80 layers ARE pinned, so `_resident` is not why it is exempt); Qwen3.6-35B DOES capture graphs (`pool 0.02 GB charged`) and reaches the re-base as a no-op (8860 -> 8860 MiB). Re-run both before the next change to shared infra.
- [ ] **Arms not re-run after the last engine commits:** C2/D2/cold-x2 ran at `416a31c`; warm5 at `154ebb8`; the cold-x2 and warm arms were not re-run after `326e982` / `e376fd9` (admission re-plan, KV release, error path only).
- [ ] **`_release_failed_forward` cannot free a caller-owned cache:** a LIBRARY caller invoking `model.generate` directly gets only the admission net (piece B), not frame release (piece A). The server is unaffected.
- [ ] **A host `MemoryError` takes no collection on the error path** (correct for device memory, a gap for host).
- [x] **Two Minors from the Task 6 review — FIXED in the final-review wave `aa07ef8`, not deferred:** the refusal text no longer asserts "Nothing was retained" when the reclaim MEASUREMENT failed — `gc.collect()` is hoisted out of the measurement `try` so it always runs, and a `_measured` flag gates the verdict into three distinct and true branches (measured-and-under-0.005-GiB, measured-and-more, and "could not be measured", which also covers no-CUDA); the text now also states the figure counts `memory_allocated` only, so it under-reports. The flaky-assertion half is addressed by the test stub.
- [ ] **No cold-safe N bisected** (~6-8 boots; D5's question, and it dates the moment anything at the prefill -> decode transition moves). Peak VRAM 15.03-15.09 GB of 16 is thin: anything adding more than ~205 MiB at the transition re-opens this row.
- [ ] Module-list forward only has an on-device cold result; a literal 100 % prefix-hit request (no prefill pass) has a unit test but no on-device arm.

**Corrections to claims this row used to make (each misled someone):** the final raise is at `build_exl3_qmatrix` but the INITIATING OOM is at CUDA graph `capture_end`; "streamed dense never runs decode graphs" is false (20 of 80 layers pinned; dense is exempt for want of an expert tier); Qwen3.6-35B captures; the "20 MiB" is an allocator SEGMENT, the real need is one 2,949,120 B contiguous block on the allocating stream (largest injection group 2,958,340 B), and the effective driver-free floor for a 20 MiB map brackets at (25.75, 43.75] MiB.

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
- [!] **Task 4 — RAN 2026-11-27 AND IS NOW BLOCKED ON A NEW BUG, not pending.** The full mirrored ABBA block
      executed at `MAX_SEQ_LEN=16384` / `PREFIX_COMPRESS=None` on MiniMax (4 boots, `pin, nopin, nopin, pin`,
      3 two-turn sessions each) and **every one of the 12 prefix-HIT restores FAILED** — see
      `[bug] PREFIX-HIT-RESTORE-OOM` below. **STILL BLOCKED after that bug's first fix was measured on device
      2026-11-28: the fix was REFUTED** — the 13.9 k HIT still CUDA-OOMs (`tokens: 0`, `finish: "error"`,
      `model.layers.54`), because the guard's tier eviction is handed straight back by `_refund_expert_tier`
      inside the same request. So this row is NOT unblocked. That arm's HIT `ttft_s` of **7.081 s** is again
      unusable as a served cost — the request failed in decode right after it, exactly the reading this row
      warns against (and see that bug's corrected item: the figure is a genuine engine first-token time, which
      makes it MORE tempting to misread, not less); what it DID bank for this row is cold turn 1
      **82.062 s** versus shipped main's 82.068 s, i.e. the positional baseline is unchanged. **Do NOT bank
      that as "the restore guard costs the cold turn nothing"** — it costs nothing only because the guard's cut
      was refunded inside the same request, so a fix that makes the cut survive can REGRESS cold turn 1 (that
      arm evicted 4502 MiB to admit a 9 MiB entry, `need` being priced at the full 13,925-token prompt). This
      row's cold baseline must be re-measured on whatever tree finally serves the HIT, not inherited.
      **The 5 % trigger is UNMEASURABLE until that bug is fixed** and no
      verdict was manufactured from the failures: the HIT `ttft_s` of 6.90-9.13 s is a real engine
      first-token time (the tail prefill succeeded and emitted a token; the request then died in DECODE, see
      the 2026-11-28 correction below), but it is the first token of a request that FAILED, so reading it as
      "pinning costs nothing" would be exactly backwards — no HIT was served in either arm. Unblocks the moment a 13.9 k HIT serves; the rig is BUILT and reusable
      (`docs/superpowers/specs/2026-11-25-D1-artifacts/` has the driver, the prompt snapshot and the one-line
      pin patch), so the re-run is one command, not a rebuild. What the block cost: nothing yet — the arms
      also proved the rig's premise (match 13,915 of 13,940) and re-confirmed this box's ~3 % positional
      drift (cold TTFT climbed 82.1 -> 86.9 s monotonically across the four positions), which is why the
      mirrored block is mandatory for a 5 % effect. Original text: 16 k is the window Rudra actually runs, the one the ~13,926-
      token chain and the ~3.3 GiB-per-entry figures above are quoted for, and the handoff's own advice is
      "stay at the 16 k window — we have not reproduced any of this at that size". Every failure that
      blocks Task 4 was measured at 32,768 with 21.5k-token requests. Prefix-HIT restore pricing is the
      engine's largest lever (136-377x TTFT), so parking it behind D2 at the 32 k shape is the expensive
      choice: re-run Task 4's ABBA block at 16 k before accepting the block.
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
`MAX_SEQ_LEN=16384` in `config_local.py` (md5 `caae6ccf7fd13745458e96b3e3909b79` is the pristine value —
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
      **bar 5 PASS** — `vaayu/server/config_local.py` md5 `caae6ccf7fd13745458e96b3e3909b79`, byte-identical,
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
      **FIX SHAPE CHOSEN BY THE USER 2026-11-29: (b), THE GENERAL ONE.** Build the fix in
      `[bug] ADMISSION-COUNTS-UNUSABLE-POOL`, not a second narrow site here. Four constraints, pre-gathered
      the same day so ATTEMPT 2 can start cold:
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
      (pristine md5 `caae6ccf7fd13745458e96b3e3909b79` — restore it byte-identical), under
      `systemd-run --user --scope -p MemoryMax=28G`, FOREGROUND.
      **Stop rule:** the HIT must either serve with ids identical to a cold re-prefill, or decline and serve
      in full (`prefix_hit=false`, `declines=1`) - never the CUDA OOM. Re-measure cold turn 1 in the same arm
      (do not inherit the 82.062 s PASS) and report the tier budget decode actually starts on. Until that
      passes, the D1 Task 4 ABBA block stays `[!]`.
- [ ] Where is the ceiling? 7.4 k served (row 31), 13.9 k fails 13/13 — bisect. Lower priority now that the
      mechanism is known: the ceiling is wherever `resident_bytes` crosses driver-free, so it is derivable
      rather than needing a search.

## [bug] PREFIX-HIT-DECOMPRESS-BEFORE-GUARD — with `PREFIX_COMPRESS=9` (this box's `config_local.py:98`; the shipped default is `None`, `config.py:240`) a prefix-HIT's KV is decompressed into VRAM BEFORE the restore guard runs, so the guard cannot prevent that allocation. **Found 2026-11-28 while writing up PREFIX-HIT-RESTORE-OOM's fix; filed, not fixed**

`PrefixCacheStore.lookup(device=cuda)` rebuilds the entry's full bf16 KV on the GPU (`prefix_cache.py:146-163`
-> `kv_compress.py:224-242`) and only then does `_adopt_prefix_hit` call `_admit_prefix_restore`
(`vaayu_base.py:6196`). The guard stops the larger tail-prefill peak, but the decompression's own allocation
(the whole resident KV) is outside its reach: on a card with no room for it the request
can still CUDA-OOM inside `lookup`, the exact shape the guard was built to remove. The on-device arm of
PREFIX-HIT-RESTORE-OOM runs `PREFIX_COMPRESS=None`, so nothing has measured this path.

**Fix shape:** make the guard run before the decompression - either `lookup` takes an admit callback / the
entry's decompressed byte count is available up front and checked first, or decompress to host and let the
restore move it. **Re-open condition / priority:** do it before `PREFIX_COMPRESS=9` is relied on at contexts
whose KV approaches driver-free VRAM; measure with `PREFIX_COMPRESS=9` on the same 13.9 k cell.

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

## [bug] ADMISSION-COUNTS-UNUSABLE-POOL — `admission_headroom` counts reserved-but-unallocated bytes that the admitted allocation cannot reach, so admission can admit a request the card cannot run. **Found 2026-11-27 while root-causing PREFIX-HIT-RESTORE-OOM; filed rather than fixed, because the fix changes the admission decision for EVERY request on every MoE load**

`reusable_pool = memory_reserved() - memory_allocated()` is added to headroom before the reserve clamp
(`vram_plan.py`'s `admission_headroom`, bug 11a, 2026-08-16 — and it was the right fix then: it stopped
refusing prefills that provably run). Its docstring already accepts being "mildly optimistic under
fragmentation". **D2 measured the sharper fact: 90.2 % of reserved-unallocated sat on the DECODE-GRAPH
stream**, which the failing allocation cannot use. Measured instance: the HIT above was admitted with
`reusable_pool=5,516,273,664` against `free_vram=2,204,303,360`, and died in the forward.

**The general fix:** discount pool segments on a stream the admitted allocation cannot spend — a
`torch.cuda.memory_snapshot()` walk summing `total_size - allocated_size` per segment, keyed on the
segment's `stream`. No such helper exists in the tree today (D2's 90.2 % came from a probe, not shipped
code). With a truthful headroom, the prefix-HIT case becomes SHORT and S18's evict-and-cap path fires on
its own — i.e. **this row subsumes PREFIX-HIT-RESTORE-OOM's fix**, which is why that one was scoped
narrowly instead.

**Why not first:** blast radius is the whole admission gate on every MoE request, the per-stream
accounting has one probe's worth of evidence, and a too-pessimistic headroom REFUSES contexts the plan
advertises — the exact regression bug 11a was filed for. Needs its own on-device arm: cold TTFT, warm
TTFT and refusal rate at 2k/8k/16k, both MoE checkpoints, before and after.

**Re-open condition / priority:** do this when a non-prefix-HIT request shows the same shape, or when a
second narrow site would otherwise be added. Do NOT add a third VRAM-reasoning site instead.

**THE RE-OPEN CONDITION FIRED, AND THIS ROW IS NOW THE CHOSEN BUILD (user, 2026-11-29).** PREFIX-HIT-RESTORE-OOM's ATTEMPT 2 was ruled to come through HERE rather than through a second narrow site; the four constraints that bind the build (the `reusable_pool` term is bug 11a's own FIX and may not simply be deleted; the allocating-stream discriminator is already measured twice; D2's four release cells must be re-validated in the same work because R1 ships against them; ~20 assertions in `tests/test_vram_plan.py` pin today's behaviour) are written out in that row's ATTEMPT 2 item. Original note, 2026-11-28: PREFIX-HIT-RESTORE-OOM's narrow fix was measured on
device and REFUTED (the guard's cut is refunded inside the same request), so its ATTEMPT 2 is about to build
a SECOND narrow site at that same spot — which is exactly the trigger above. That arm also hands this row a
fresh datum: at the OOM on the FIXED tree, PyTorch held **1.03 GiB reserved-but-unallocated** against a
263.85 MiB reserve on shipped `main`'s arm — the optimistic `reusable_pool` term grew ~4x and still did not
correspond to VRAM the failing allocation could spend, with 79 MiB driver-free. A second unsettled reading
this row would also answer: the boundary re-base prints a budget cut (`7016 -> 5886 MiB`) but never the
driver-free AFTER it, so nobody knows whether a budget cut returns anything to the driver. Decide (general
here vs narrow there) before ATTEMPT 2 builds, not after.

## [~] RUDRA-CTX-COMPACTION — a 78-min Rudra stress run on MiniMax-M2.7 spends **19 % of its wall clock on context compaction forced by `MAX_SEQ_LEN=16384`**. The ceiling can DOUBLE: flash's `S_max` is 32768 (measured on device 2026-11-24) at sdpa-16384's budget profile

**BUILD DOC for this row's remaining task (self-contained):** `docs/superpowers/specs/2026-11-25-D7-verify-ceiling-design.md` — **D7 of 8, MEASURE ONLY, no engine code.** **BLOCKED until Rudra ships R1**, which is gated on D2. Running it earlier measures the OLD trigger and reads as 'the ceiling raise bought nothing' — a wrong conclusion from a correct measurement.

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
- [x] **DONE 2026-11-24** — plan line read on both kernels, `MAX_SEQ_LEN` unset and pinned (table above).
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

## [bug] SIGNAL-STOP-IGNORED — a server survived both SIGINT and SIGTERM; found 2026-11-24 while cycling boots for RUDRA-CTX-COMPACTION. **PREMISE CORRECTED: it was NOT idle**

**BUILD DOC (self-contained, build it cold):** `docs/superpowers/specs/2026-11-25-D3-signal-stop-and-orphan-hang-design.md` — **D3 of 8.** Run it AFTER D1: in the killed arm `anon` was reclaimed to 0.02 GB, so memory thrash is half the symptom. `py-spy` and every ptrace profiler are FORBIDDEN here — use `faulthandler.dump_traceback_later` or an in-process watchdog.

**CORRECTION 2026-11-24, same day.** This row was filed as "an IDLE server ignored signals". It was not
idle: `run-2026-11-24T08-13-45Z` logged 27 POSTs against 26 completed rows, and its orphan request went
quiet at 09:03:46 — so the process had been 77 minutes inside a request that had stopped producing
tokens, burning 59 % CPU, when the signals were sent. **The hang and the ignored signal are ONE bug**:
the Python-level handler cannot run because the engine is stuck in the native call. Tracked with
[bug] HOST-RAM-CEILING, and it is the likely cause of Rudra's `StreamChunkTimeout` reports (721 s).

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

## [bug] RUDRA-RUN-TELEMETRY — two small holes found while reading `run-2026-11-24T03-22-54Z`; neither affects serving

**BUILD DOC for the first bullet (self-contained):** `docs/superpowers/specs/2026-11-25-D6-ttft-nonstreaming-design.md` — **D6 of 8; must precede D7, which consumes it.** NOT a one-liner: only the streaming path has a first-token event (`engine.py:855-859`); the non-streaming path builds its row after generation completes (`engine.py:700-725`), so there is no observation point to read. The second bullet is RUDRA's and is SETTLED — the non-streaming call was the AGENTS.md summariser (`loop/engine.py:1670-1700`), confirmed to the second in §12.2, not `probe.py`. Vaayu's own half of it (removing the `DEFAULT_STREAM=False` override) is a D1 task.

- [ ] A non-streaming request (`stream: false`, `wire: null`) logs **`ttft_s: null`** — the one such row in
      the run (session `db232c9cc989`, ptok 352, 140 tokens, wall 87.9 s, `finish stop`, no error) carries no
      TTFT at all, so it drops out of every prefill fit. Streaming rows are fine.
      -> verify: a `stream:false` request's `requests.jsonl` row has a real `ttft_s`.
- [ ] Rudra still has at least one **non-streaming** call path (the row above). `rudra-perceived-death-stream-false`
      says that was to be fixed Rudra-side; it is not fixed on every path. Vaayu side: nothing to do but
      record it — a `stream:false` request is wire-silent for its whole wall time by construction
      (87.9 s here), and heartbeats cannot help it. Hand back to Rudra.

## [ ] CACHED-TOKENS — put `usage.prompt_tokens_details.cached_tokens` on the wire, so Rudra can measure its own prefix reuse from its own logs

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

## [ ] SAFE-WINDOW-ADVERT — advertise the DERIVED safe window, so Rudra clamps to a number that cannot go stale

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
four consumers.

**§8:** probably no knob (derived, like `max_seq_len`'s own advertisement) — state it, don't assume it; both
`app.py:670` and `:723` must carry it. Rudra already fetches `/v1/models` at startup and reads only
`batching.recommended_client_concurrency`, **discarding `max_seq_len`, a sibling key in the same response** — so
a new sibling costs them one line. **Stop rules:** no hardcoded constant; do NOT start refusing between the safe
window and `max_seq_len` (advice, not policy); no `max_tokens` recommendation here (deferred, depends on
ELASTIC-TIER-MINIMAX); `PREFIX_SESSIONS 3 → 2` is REFUTED as a way to buy window (zero saving against the cap,
and it moves the pool toward that cliff).

## [ ] ELASTIC-TIER-MINIMAX — can `elastic_tier.py` run on MiniMax at all? INVESTIGATION, real chance of refutation

**BUILD DOC (self-contained, build it cold):** `docs/superpowers/specs/2026-11-25-D8-elastic-tier-minimax-design.md`
— **D8 of 8, LAST, gates nothing.** Filed 2026-11-25 from `HANDOFF-RUDRA-CONTEXT-2026-11-24.md` §V2, §11.6,
§11.7 step 6. The handoff's own framing, keep it: *"an investigation with a real chance of being refuted, not a
promise."* **A refutation written up with numbers is a COMPLETE result for this row.**

**The refusal, verbatim, on MiniMax today** — `vaayu/elastic_tier.py:104`: *"elastic expert tier OFF: decode
graphs are installed, and their memory pool is not something this tier may return to the driver. 5.27 GiB of the
reserve stays unlent."* Sibling guards: `:109` (speculator), `:114` (pre-allocated KV). Before them, `:99-102`
requires `lendable = reserve − base_floor >= expert_bytes` and `_lend_pays(...)`.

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

**ORDER THE WORK CHEAPEST-REFUTATION-FIRST.** (1) Evaluate the OTHER two guards against MiniMax's live plan — if
`kv_preallocated` would also fire, the row is **refuted with no allocator work at all**. (2) Price the prize with
a **bit-identical ORACLE arm** (wrap `plan_vram`'s `pinning_budget` BEFORE load so the tier gets the 5.27 GiB) and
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

## [~] OOMD-KILL — Vaayu SIGKILLed mid-session by systemd-oomd; ship it as a systemd service — DEPLOYED + installer made manual-start 2026-11-01; sustained-load verify still open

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
3. [ ] **Reproduce the failure condition:** a sustained multi-call Rudra run (the bug only appeared after ~50 min of
   load). Confirm no oomd kill in `journalctl -u systemd-oomd`, and if the cap is ever hit, that `Restart=always` recovers.
   **Carries SVC-REGRESSION Bug 2's cgroup probe — do them in one run.** Blocked until Bug 1's unit is applied.
4. [x] `sudo systemctl disable vaayu` — DONE (user ran it 2026-11-02); `systemctl status` reads `disabled`.
5. [x] Committed as `296cecd` ("fix(deploy): make vaayu.service manual-start, not boot-start") — this row was stale.

**Durable follow-up (separate, optional):** 31 G box is undersized for 144 G MiniMax streaming + a desktop. Cut footprint
(`prefix_sessions` 3→1–2, `ram_cache_budget`) or serve Qwen3-Next-80B int4 / gpt-oss-20b → pressure never builds, fits
with the desktop. This removes the cause; the service only makes it survivable.

## [~] SVC-REGRESSION — the OOMD-KILL systemd service cured oomd and introduced TWO new bugs — Bug 1 FIXED + VERIFIED ON-DEVICE 2026-11-02 (both arms); Bug 2 stop-ruled, unbuilt, waiting on a sustained run

**Full brief (self-contained: evidence, fix plans, tests, §8/§9):**
`docs/2026-11-02-SVC-REGRESSION-restart-loop-and-cgroup-throttle-BRIEF.md`

**Provenance:** Rudra's report `vaayu-backend-stall-bugreport.md` (repo root), runs D (2026-10-28) + E (2026-11-01/02),
MiniMax-M2.7 over Tailscale. Report claims "one bug, three surfaces" — **wrong, two independent bugs**, both created by
the 2026-11-01 service deployment. The oomd kill itself IS fixed: oomd never touched `vaayu.service` on Nov 1–2, no
cgroup OOM, peak 12.7 G vs `MemoryMax=28G`.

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
  **STILL OPEN (user drives, under the capped `vaayu.service`):** no cgroup OOM over a sustained Rudra run ·
  generated ids identical to a pre-fix run · dense gate `tests/test_dense_gate.py` FOREGROUND both Llama ckpts ·
  full suite floor. This removes the OOM + over-commit; it does NOT change MiniMax's 130 s/token (model floor —
  separate, see `docs/handoff/2026-11-22-vaayu-rudra-slow-decode-handoff.md`).
  **[bug] RESIDUAL (tracked, NOT fixed — pre-existing, out of plan scope):** the pinned expert buffer pool
  (`vaayu/persist/safetensor_model_persister.py:~504`) sizes from HOST `available − 27GB`, not the cgroup basis. On
  this 28G box the 27GB reserve collapses it to ~1 buffer (negligible); re-open if a bigger capped end-user box pins
  up to ~4 GB above the basis's view. Original (now partly stale) TASK:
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
- [x] **No longer blocks `OOMD-KILL` item 3** — that block was "a server in a boot loop cannot be profiled", and
  Bug 1 is fixed + verified on-device (2026-11-02), so the sustained repro carrying Bug 2's probe is now RUNNABLE.
  It is the next action and belongs to the user (Rudra drives the load). **REJECTED as the fix** (user, 2026-11-02):
  "serve a smaller model" — 16 GB VRAM + 32 GB RAM must be used to the max and MiniMax-M2.7 is a deliberate stress
  target.

## [~] SSE-PREFILL-HEARTBEAT — queue/prefill keepalive was a COMMENT clients ignore → perceived death in the QUEUE; CODE MERGED to `main` 2026-11-23 (`dffdde5..dc77870`, 4 commits); ON-DEVICE ACCEPTANCE PENDING (user)

**Provenance:** Rudra retest `logs/run-2026-11-23T05-23-12Z` (after the 2026-11-22 handoff). Vaayu did NOT crash and did
NOT OOM (cgroup fix held: 5h50m, rss 4–10 G < 28 G cap). But `/health` showed `queue_depth 8 queued 5`; every request
`finish=cancelled cancel_reason=abandoned_queued`, `heartbeats_sent=0 comments_sent=36`, first_byte 181 s, max_silence
611 s. Root cause: the server does ONE request at a time; MiniMax decodes 130–200 s/token, so requests sit minutes in
the QUEUE + prefill, and in THAT window the keepalive was a `: keepalive` SSE **comment** — clients counting "no data
chunk for N s" ignore comments → they abandon in the queue. (RUN-E fixed the *buffered tool-call* window to a chunk in
2026-11-08; this is the sibling PREFILL/QUEUE window, missed then.) Design `docs/superpowers/specs/2026-11-23-sse-chunk-heartbeat-design.md`,
plan `docs/superpowers/plans/2026-11-23-sse-chunk-heartbeat.md`, handoff refreshed `docs/handoff/2026-11-22-vaayu-rudra-slow-decode-handoff.md` (§9/§10/§11).

**Shipped (approach #3 + 2c; subagent-driven, whole-branch review APPROVE):** `[x]` prefill/queue keepalive now emits an
empty-content DATA chunk (`delta={"content":""}`, no `finish_reason`, `meter.note_heartbeat`), not a comment, unifying
both silent windows on the chunk heartbeat (`vaayu/server/app.py`); `[x]` `SSE_KEEPALIVE_S` default 15→10 (config.py +
app.py dataclass + README); `[x]` dropped a now-racy keepalive-timeout warning test; `[x]` docstring/byte-cost accuracy.
135 server-suite tests pass off-device; ids unchanged by construction (empty content).

**STILL OPEN (user drives, under `vaayu.service`; needs ONE restart to load the merged code):** a Rudra run shows
`heartbeats_sent > 0`, keepalive `comments_sent = 0`, no `abandoned_queued` for a chunk-honoring client with a raised
timeout; ids identical to a pre-fix run; full-suite floor. Rudra-side (in the handoff): serialize to concurrency 1
(`recommended_client_concurrency=1`; streamed-MoE batching is a net loss), raise the chunk/read timeout minutes-safe,
keep stream=true. Does NOT change MiniMax's 130 s/token (model floor).

**[bug] DEFERRED (approach 2a, not built):** under heavy decode the module-list MoE forward holds the GIL in bursts, so
the event loop (hence `/health` AND heartbeat cadence) is serviced only ~every 15 s — `/health` took 9.2 s on 2026-11-23,
and heartbeat cadence under load is floored ~15 s regardless of `SSE_KEEPALIVE_S`. Fix = a per-decode-step `time.sleep(0)`
GIL yield in the forward (touches the hottest path → needs a decode A/B + dense gate). RE-OPEN when a strict health probe
or load balancer sits in front, or sub-15 s cadence under load is needed. No consumer needs it today (single box, one
client, Rudra timeout raised).

## PARKED — moved to `todo-backlog.md` 2026-11-25 (no user value today; each keeps its full text + a re-open condition)

Pick work from the rows above only. Re-open one by moving it back here.

- **`[bug]` HARD-HANG / CVE-2026-64017** — every engine-side step is DONE and SHIPPED (`vaayu-rust` 0.3.0, caps
  default `NVME_MAX_SQES_PER_ENTER=2` / `NVME_MAX_CHUNKS_PER_WAVE=0`, mitigation PROVED by bpftrace). The only
  thing left is booting the already-installed `7.0.0-28-generic`, which the USER DEFERRED 2026-11-08 as too risky.
  **Re-open when the user is ready to boot ≥ 7.0.0-28** — then revisit the cap (a CHOICE, not a requirement:
  `−0.82 %` fused-EXL3 / `+0.14 %` MiniMax / `−0.16 %` dense, so nothing breaks if it stays, but its prose and
  `test_the_shipped_defaults_are_the_measured_ones` must stop calling it a CVE mitigation). Canary after any long
  run: `journalctl -b -k | grep blk_mq_submit_bio` must stay empty. Also carries the still-user-owned question of
  whether to re-download Qwen3-Next-80B / gpt-oss-20b / DeepSeek-V4 (the 3 absent on-device targets).
- **`[bug]` WIRE-BATCHED-ZERO** — the false-healthy zeros are FIXED; what remains is a GAP (a batched row answers
  nothing about tokens) plus the same ungated `open_silence()` on the WARNING path. Worth zero at the shipped
  `MAX_BATCH_SIZE = 1`. **Re-open when anyone turns `MAX_BATCH_SIZE >= 2` on for real, or wires `batched_generate`
  into the server.**
- **`[!]` S55 / `[!]` S55-A / `[ ]` S55'** — the DeepSeek-V4-Flash-EXL3 batching datapoint, its loader port (days
  of surgical work, hard-blocked on missing `inference/`+`encoding/` assets, "lowest priority / likely DROP"), and
  the fallback of staging another model. The batching sweep that wanted them is CLOSED and the model is ABSENT from
  disk. S55's measurement recipe moved with them. **Re-open only if the VRAM-resident-MoE batching question is
  asked again AND the user stages a model for it.** (S55-B's deferred follow-up — gate `DELETE_ORIGINAL` on a
  successful load, not just split completeness — is recorded in its archived row; user's call.)
- **`[ ]` TOOLCALL-STREAM-BARE** — a markerless (bare-JSON) *streamed* tool call leaks the call as content. Llama
  only; MiniMax/Qwen are marked and stream clean, so it is **not Rudra's path today**, and the fix costs that turn
  its token streaming. **Re-open when a markerless-tool-format model is served with `tools` + `stream=true`.**
- **`[ ]` (2-open) tool-call-as-raw-text under batched streaming** — unreproduced, no defect located, engine
  corruption already REFUTED bitwise. Needs `MAX_BATCH_SIZE>=2` + two concurrent streaming `tools` requests to
  confirm or refute. **Re-open with batching** (same condition as WIRE-BATCHED-ZERO).
