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
| **D1** | HOST-RAM-CEILING — unpin the parked prefix pool, ship a safe default (+ drop the `DEFAULT_STREAM=False` override) | `2026-11-25-D1-host-ram-ceiling-design.md` | **row CLOSED and removed** — full text in `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-02"; the one live survivor is `[ ] PINNED-PARK-BYTES` below | **DONE 2026-12-02, handoff §20.** Park unpinned (`cbb1bf4`); default measured safe (10/10 at 32 k, 28/28 rows at 16 k, `shmem` flat, zero kills). Cost PRICED and ACCEPTED by the user: HIT TTFT +1.00 %, HIT turn latency +5.25 % (~0.80 s, all in the park). 5 % trigger did not fire on TTFT — **staging ring NOT built, not wanted** |
| **D2** | COLD-FIRST-LONG-PREFILL-OOM — a cold boot's first long request CUDA-OOMs | `2026-11-25-D2-cold-first-long-prefill-oom-design.md` | **row CLOSED and removed** — full text in `todo-backlog.md`, "ARCHIVE — rows closed 2026-11-27" | **DONE 2026-11-27 — R1 RELEASED, handoff §19.** Cold long first request serves up to 27,800 tok measured (not a ceiling); its open items went to the archive with the row |
| **D3** | SIGNAL-STOP-IGNORED — the orphaned request and the signals it swallows | `2026-11-25-D3-signal-stop-and-orphan-hang-design.md` | `[bug] SIGNAL-STOP-IGNORED` — **row STAYS OPEN** | **INSTRUMENT DONE 2026-12-03** (branch `d3-signal-stop-instrument`, 19 commits `fa71d87..6e8b798`, **MERGED to `main` 2026-12-04 as a fast-forward, branch deleted**; suite `4617 passed, 94 skipped, 0 failed` at `6e8b798`, which IS `main`, all three gates green at `94798bc`). **The HANG DID NOT REPRODUCE and NO FIX was built** — SIGINT honoured in both states on dense, nothing stalled, and every arm ran with `memory.max = max` while the original event ran under a 28 GiB cap, so the verdict is "did not reproduce WITHOUT memory pressure". Step 4 (memory pressure) is HELD at the user's risk boundary. See the row's verdict |
| **D4** | `usage.prompt_tokens_details.cached_tokens` on both response paths | `2026-11-25-D4-cached-tokens-usage-design.md` | `[x] CACHED-TOKENS` (closed, row below is a one-line verdict) | none; **DONE 2026-12-02, handoff §21** |
| **D5** | advertise the derived SAFE window, so Rudra clamps to a number that cannot go stale | `2026-11-25-D5-safe-window-advert-design.md` | `[x] SAFE-WINDOW-ADVERT` (closed, one-paragraph verdict below) | none; **DONE 2026-12-02, handoff §22** (awaits Rudra) |
| **D6** | `ttft_s: null` on non-streaming rows drops them out of every prefill fit | `2026-11-25-D6-ttft-nonstreaming-design.md` | `[bug] RUDRA-RUN-TELEMETRY` 1st bullet | must precede D7 — DONE 2026-12-03 |
| **D7** | verify the raised ceiling on a real Rudra run — **MEASURE ONLY, no engine code** | `2026-11-25-D7-verify-ceiling-design.md` | `[~] RUDRA-CTX-COMPACTION` 3rd task | **BLOCKED until Rudra ships R1** |
| **D8** | elastic expert tier on MiniMax — INVESTIGATION, real chance of refutation | `2026-11-25-D8-elastic-tier-minimax-design.md` (+ step C: `2026-12-07-D8-C-ratchet-remeasure-design.md`) | `[x] ELASTIC-TIER-MINIMAX` (closed, verdict below) | none; **DONE 2026-12-07 — REFUTED**: 0 `capped its budget` events over 27 uncapped requests, tier at planned throughout, hit rate 29 %. D2's re-base had already closed the ratchet. Handoff §17 answers the deferred Q8-4 |

**WHERE THE THREAD IS, 2026-12-07: ALL EIGHT Vaayu-side features are now done or refuted except D7, which is BLOCKED on Rudra. D8 closed 2026-12-07 as REFUTED** (step C: one boot, no engine code, 0 admission caps over 27 uncapped requests with the tier at a 29 % hit rate — D2's per-request re-base had already killed the ratchet D8 existed to stop; `docs/2026-12-07-D8-C-ratchet-remeasure-RESULTS.md`). **So there is NO unblocked Vaayu feature left in this thread.** **NEXT ROW, PICKED BY THE USER 2026-12-07: `[bug] PREFIX-HIT-DECOMPRESS-BEFORE-GUARD`** — its gather is DONE and lives in the row itself plus `docs/2026-12-07-PREFIX-HIT-DECOMPRESS-INPUTS.md`; three of the row's five pointers had drifted and are corrected there. What else remains, for later: **D7** once Rudra ships R1 (verified still unshipped 2026-12-07 — Rudra `main` `cba6fff`, `"max_output_tokens": None` at `config/schema.py:344`, zero hits for `max_seq_len` or `safe_prefix_chain` in their `src/`); the OPEN `[bug]` rows below (`PREFIX-HIT-DECOMPRESS-BEFORE-GUARD`, `CACHED-TOKENS-ONE-LENGTH-OVERREPORT`, `SAFE-PREFIX-CHAIN-UNCOMPRESSED-OPTIMISTIC`, `SIGNAL-STOP-IGNORED`, `RUDRA-RUN-TELEMETRY`); `[~] SVC-REGRESSION` Bug 2 and `[~] SSE-PREFILL-HEARTBEAT`'s pending on-device acceptance; `[ ] PINNED-PARK-BYTES`; or D8's own stated LIMIT — a full-length-generation re-run (~70 min GPU) that would close the uncapped-ratchet question for long replies too. **`MIDSTREAM-ERROR-SERVES-HTTP-200` also closed 2026-12-07, FIXED: the tail after `_sse`'s `finally` now has its own `except Exception` bridge (it had none, and a raise there served a truncated transport, curl exit 18), and every 5xx error frame carries the status its non-streaming twin returns in the MESSAGE text — measured, the `server_busy` and `internal_error` frames read NON-transient to Rudra's classifier while the same exception on `stream: false` read 500/transient, so the streaming route was making a retryable failure fatal. Class D (the silent `finish_reason: "length"` shape) is unreachable with a listening client, established from all six sentinel sites.** **`PREFILL-CANCEL-SERVES-500` closed 2026-12-07, FIXED (`4c271bc`): a cancelled prefill now serves 503 `server_shutting_down` + `Retry-After` (or 499 when the client had already left) instead of HTTP 500, and the streaming route sends an error frame plus `[DONE]` instead of a cut transport.**

**PREVIOUS STATUS LINE, for the record — 2026-12-02 (updated 2026-12-03, twice): D1, D2, D4, D5 and D6 are CLOSED (D6 shipped on branch `d6-ttft-nonstreaming`). D3 was RUN on 2026-12-03 — its instrument shipped on branch `d3-signal-stop-instrument` (19 commits, **MERGED to `main` 2026-12-04 at the user's choice, fast-forward, branch deleted**) but the hang did not reproduce, so `[bug] SIGNAL-STOP-IGNORED` STAYS OPEN with its own re-open condition and its Step 4 held at the user's risk boundary. D7 is BLOCKED until Rudra ships R1, so the next Vaayu feature with no dependency is D8 (`ELASTIC-TIER-MINIMAX`, gates nothing); D7 follows once R1 lands.** **D6's inputs were pre-gathered on D5's close — `docs/2026-12-02-D6-ttft-nonstreaming-INPUTS.md`, summarized in the `[bug] RUDRA-RUN-TELEMETRY` row; read it before the build doc, which has drifted on every Vaayu-side line number.**

**Joint order agreed with Rudra** (handoff §11.7, amended by §16.3). **Vaayu:** ~~D1~~ → ~~D2~~ (which released
R1) → ~~D4~~ → ~~D5~~ → ~~D6~~ → D7 (blocked on R1) → D8, with D3 slotted where they fit. **Rudra:** **R6** (`max_tokens` on every request) and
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

**Suite floor (CURRENT: `4669 passed, 94 skipped, 0 failed` in 394.78 s, collect-only 4763 — `main` after
MIDSTREAM-ERROR-SERVES-HTTP-200's fix, measured FOREGROUND 2026-12-07. Reconciled as the 4662 below + **7**,
all seven in `tests/test_server_app.py` (the post-header wire shapes: four on the tail's new bridge, two on
the status digits in a 5xx frame, one guard pinning the no-status frame byte-identical). Six of the seven
FAILED before the fix. Re-establish it before changing code.)**

**Previous floor (`4662 passed, 94 skipped, 0 failed` in 393.06 s, collect-only 4756, at `f17a281` —
PREFILL-CANCEL-SERVES-500's follow-up fix on `main`, measured FOREGROUND 2026-12-07, and REPRODUCED exactly
at `3f88f80` the same day in 395.27 s before the MIDSTREAM work (`git diff f17a281..3f88f80 -- tests/
vaayu/` EMPTY). Reconciled as the 4651 below + **11**: the nine route-status tests of `4c271bc`
(`tests/test_cancellation.py` 27 -> 36, suite 4660 / collect 4754) plus **2** for `f17a281`'s parametrized
`test_the_status_travels_inside_the_message_too`.)**

**Previous floor (`4651 passed, 94 skipped, 0 failed`, collect-only 4745, at `726c74b` — the
`prefill-cancel` merge, which is a DESCENDANT of `6e8b798` (`git merge-base --is-ancestor` checked 2026-12-07),
so the 4617 line below was already superseded. RE-RUN FOREGROUND at `21e4397` on 2026-12-07 before the
PREFILL-CANCEL-SERVES-500 work and reproduced exactly, in 457.31 s: `git diff 726c74b..21e4397 -- tests/
vaayu/` is empty, as that row claimed.)**

**Previous floor (measured 2026-12-03 by the controller at `6e8b798`, `main` after the 2026-12-04 fast-forward merge of D3): `4617 passed, 94 skipped, 25 warnings in 388.02s (0:06:28)`, 0 failed** (FOREGROUND; `pytest --collect-only -q` re-run on `main` 2026-12-04 = **4711** = 4617 + 94). Reconciled as D6's `main` floor **4535** + **82**: the **71** new tests of D3's gate wave at `94798bc`, the **9** of `tests/test_signal_shutdown.py`, and **2** in `tests/test_logs.py` from the final fix wave (`test_a_raising_emit_cannot_kill_the_pump_or_block_the_writer`, `test_an_exception_whose_repr_raises_cannot_kill_the_pump`; the wiring floor test was renamed, net 0).
Previous floor (measured 2026-11-29 on branch `d1-q1-attempt2-admission-pool`, HEAD `c2592ec` plus the final-fix-wave working tree): `4483 passed, 92 skipped, 23 warnings in 376.10s (0:06:16)` (FOREGROUND, `pytest --collect-only -q` = 4575 = 4483 + 92). Reconciled as `4444` (floor below, `1b5e4dc`) + **31** = 4475 at `c2592ec` (the KV-capacity-ceiling branch: 4444 -> 4473 at `45c970f` was a run that never re-ran after `22f5256`, which added `test_planned_cap_ceiling_is_positions_from_the_plan` and `test_batched_generate_sets_the_ceiling_on_a_pool_hit_before_it_is_used`; 4473 + 2 = 4475) + **8** from the final-fix wave: `tests/test_kv_capacity_ceiling.py` two new tests x 2 shapes (4) and `tests/test_kv_cache_mode_dispatch.py::test_every_cache_mode_carries_the_planned_ceiling` x 4 modes (4). Dense gates at the same tree: 1B `6 passed` in 6.31s ppl 11.90; 70B `6 passed` in 89.53s ppl 8.87.
Previous floor (measured 2026-11-28 on `d1-q1-tier-starves-restore` at `1b5e4dc`): `4444 passed,
92 skipped, 23 warnings in 368.36s (0:06:08)` (FOREGROUND, run by the controller on the UNMERGED branch at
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
(`tests/test_dense_gate.py`, Llama-3.2-1B 6 s + Llama-3.3-70B 2 min) — **give it an ABSOLUTE path**
(`/home/a/code/ai-ml/models/Llama-3.2-1B-Instruct`): there is no `models/` under the repo, so the
relative form every older row writes is read as a Hub repo id and the gate ERRORS with a 404 on
`huggingface.co/models/...` (cost one run, 2026-12-07) and `FUSED_EXL3_CKPT=`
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

## [x] DOCS-README-REWRITE — README is a short overview; detail lives in `documentation/`, checked page by page against the code (2026-12-01)
Docs-only plus comment-only edits to `vaayu/server/config.py`; no knob or plumbing (CLAUDE.md §8: n/a).
- [x] README.md: what Vaayu is / does / how it works / must-knows / tested models / quick start / doc links (keeps the strings `tests/test_docs_reporting.py` checks)
- [x] new `documentation/README.md` (index), `parameters.md` (library args), `log_reference.md` (run-log fields); history pages to `documentation/history/`
- [x] user pages rewritten in plain language; private tailnet IP/host names removed from `remote-access.md` (still in git history)
- [x] claims fixed against code: DELETE_ORIGINAL default, AUTO_PREFIX_MATCH scope (`prefix_cache.lookup()`), no EAGLE option, `generate()` returns a tensor,
  markerless tool calls stream as `content`, prefill heartbeat is a CHUNK, `/v1/models` key is `speculative`, ignored request fields, session_id in examples
- [x] verified: links/anchors 0 broken; `test_docs_reporting` + `test_docs_speed_knobs` assertions pass via a stdlib shim (no pytest on the Mac); install/start NOT run on device
- [ ] [bug] server accepts `seed`, `tool_choice`, per-request `kv_cache_mode` / `drafter_model_path` (`vaayu/server/schemas.py`) but never reads them; docs say "no effect"
- [ ] [bug] `tune_advisor.py` defaults `MODEL_PATH` to a developer-machine path; the docs pass it explicitly
- [ ] stale text outside `documentation/`: `install.sh` header (`uv venv` makes `.venv`, service installer expects `venv`), `setup.py` description


## [bug] PREFIX-HIT-DECOMPRESS-BEFORE-GUARD — with `PREFIX_COMPRESS=9` (this box's `config_local.py:98`; the shipped default is `None`, `config.py:240`) a prefix-HIT's KV is decompressed into VRAM BEFORE the restore guard runs, so the guard cannot prevent that allocation. **Found 2026-11-28 while writing up PREFIX-HIT-RESTORE-OOM's fix; filed, not fixed**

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
an exotic setting:** live `config_local.py` (md5 `caae6ccf7fd13745458e96b3e3909b79`, unchanged since D8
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

## [bug] CACHED-TOKENS-ONE-LENGTH-OVERREPORT — on a one-length cache the wire `cached_tokens` (and `requests.jsonl` `prefix_match_tokens`, and the `[Vaayu-Prefix] HIT ... prefill only N new positions` line) over-report the positions actually served by EXACTLY 1 whenever the new prompt is strictly longer than the stored entry. **Found 2026-12-02 by the D4 final whole-branch review; filed, not fixed (fixing needs an on-device run). PRE-EXISTING, not introduced by D4: the counter and the log line carried the +1 before D4, which inherited it onto the wire.**

Mechanism (read from source 2026-12-02). When `cache_is_one_length(entry.cache)` (**`batch.py:653`** — corrected 2026-12-02 by the fix-wave re-review, which caught a wrong pointer: `vaayu_base.py:2026-2031` is `KV.crop`, not this predicate, though that IS where the `min` below lives; a recurrent / gated-delta linear-attention model, or DeepSeek-V4's declared pre-allocated window), `PrefixCacheStore.lookup` serves an entry only when the match consumes the WHOLE entry (`prefix_cache.py:117-126`), and such an entry's cache holds `fed = len(token_ids) - 1` positions (the invariant in that comment block). `lookup` adds the full `m` to `matched_tokens`; `_adopt_prefix_hit` then calls `kv.crop(match_len)` (`vaayu_base.py:7506-7508`), and `crop` takes a `min` against the cache's length (`vaayu_base.py:2030-2031`, `self._seq_len[i] = min(self._seq_len[i], max_length)`), so with a prompt longer than the entry the cache lands at `m - 1`, not `m`, and the forward prefills `prompt_len - (m - 1)` positions. Wire: `cached_tokens = m` (`engine.py:162`, `cached_prompt_tokens`) while `m - 1` positions were served. Rudra's `new_positions = prompt_tokens - cached_tokens` reads one too LOW; ~6.70 ms of prefill per turn goes unattributed.

LIVE, not hypothetical: `Qwen3.6-35B-A3B EXL3` (recurrent gated-delta linear attention, fused-EXL3 forward) is on disk today. DeepSeek-V4's one-length window is the other shape, but that checkpoint is ABSENT since the 2026-11-17 audit.

Costs precision, not the headline guarantee: the exact-replay full-match case stays correct (`cached = pt - 1`, served `pt - 1`), so `new_positions` can still never read 0. Non-one-length caches (dense, MiniMax) are unaffected.

**To settle it:** one request through the server on `Qwen3.6-35B-A3B EXL3` (the `FUSED_EXL3_CKPT` gate's checkpoint, `tests/test_fused_exl3_gate.py`), a second request whose prompt strictly extends the first, comparing the wire `cached_tokens` against `kv.get_seq_length()` immediately after `_adopt_prefix_hit`. That is the genuinely independent oracle; the log line's count is computed from the same `match_len` and cannot see this. **Fix shape (unbuilt):** report the post-crop length, not `m`, i.e. read the served count off the adopted cache. **Priority:** low; fix before R5 attribution is trusted to the single position on Qwen3.6.

## [bug] ADMISSION-COUNTS-UNUSABLE-POOL — `admission_headroom` counts reserved-but-unallocated bytes that the admitted allocation cannot reach, so admission can admit a request the card cannot run. **Found 2026-11-27 while root-causing PREFIX-HIT-RESTORE-OOM. THE PER-STREAM FIX IS REFUTED ON DEVICE 2026-11-29 BY ITS OWN PROBE — measured, not reasoned; nothing was built, and `admission_headroom` is UNTOUCHED**

**PROBE (A), 2026-11-29, MEASURE ONLY — branch `d1-q1-attempt2-admission-pool` at `5d65ad5`, engine diff
EMPTY, MiniMax-M2.7 EXL3, the PREFIX-HIT cell (13,925 cold / 13,940 with 13,915 matched,
`MAX_SEQ_LEN=16384`, `PREFIX_COMPRESS=None`, 28 GiB cgroup, FOREGROUND).** Evidence
`docs/superpowers/specs/2026-11-29-admission-pool-probe-RESULTS.md`; rig
`.superpowers/sdd/2026-11-29-admission-pool/` (BOTH gitignored — the numbers here are the durable copy).
**VERDICT: do NOT build the stream-keyed pool term.** Three measured reasons:
1. **It is INERT on the failure it was filed for.** At the HIT's admission **97.4 % of the pool is
   already on the ALLOCATING stream** (4,656,825,856 of 4,782,842,368 B; the decode-graph stream holds
   126,016,512 B), largest same-stream free run 2,280,325,120 B. `need` 4,727,737,404 against
   `reserve` 5,031,834,684: **every** candidate rule still ADMITs — `same_stream`,
   `same_stream_ge_2m`, `same_stream_ge_20m`, even `same_stream_largest_run`. Only "count no pool at
   all" (pre-11a) changes the verdict, and that is the regression 11a exists to prevent.
   **D2's 90.2 % does not describe this moment** — it was cold turn 1, at a raise, after 201 tier
   evictions.
2. **It BITES on the request that works.** At cold turn 1's admission only **12.5 %** of the pool is on
   the allocating stream (618,680,320 of 4,967,042,560 B; 4,348,362,240 B on the decode-graph stream),
   so the rule flips `ADMIT` → S18 evict-and-cap on a request that serves in 91.3 s — and a tier cut is
   the regime measured at **4.6x cold TTFT** (82.07 → 376.27 s), because prefill retention is sized off
   the tier budget (`moe_patch.py:3435-3445`).
3. **The row's premise is downstream of a bigger one.** The dying allocation is an unplanned KV
   doubling, not a mis-priced pool: see PREFIX-HIT-RESTORE-OOM's ATTEMPT 2 item (now only in `todo-backlog.md`, "ARCHIVE — rows closed 2026-11-29"), which this probe
   re-root-caused. At the raise 525,421,568 B of 540 MB pool WAS on the right stream, in runs no
   58.7 MB request could use (largest 37,355,520 B) — on this cell the residual is CONTIGUITY, not
   stream ownership.
**What stays true:** the title. Admission can still count bytes a later allocation cannot spend. What is
refuted is that keying the pool on the segment's stream fixes a request on this box today.
**Re-open condition (replaces the old one):** a request that (a) dies on an allocation the PLAN DID
price, and (b) whose admission shows the pool majority OFF the allocating stream. Both halves, measured,
or the fix is inert again. **Do not spend the ~20 `tests/test_vram_plan.py` assertions on it before then.**
**By-products worth keeping** (both answered a standing question of the other row): a tier **budget cut
returns essentially nothing to the driver** — cut 1,308,820,556 B moved driver-free 3.442 → 3.442 GB
(+0), cut 2,218,227,004 B moved 2.710 → 2.931 GB (+221 MB = 10 % of the cut); and
`_admit_prefix_restore` was seen evicting **4.536 GB on the HIT** and 4.714 GB on cold turn 1 (for a
9.9 MB entry) with `_refund_expert_tier` handing the whole cut back **0.4 s later**.
**Rig note, cost one boot to learn:** a `sitecustomize` probe must NOT eagerly `import vaayu.vaayu_base`
(what the D2 rig did). It inverts the server's import order and breaks the load on this cell — two boots
grew to **28.7 GiB ANON with ZERO shmem** (no pinned arena; the control is 6.13 anon + 11.94 shmem) and
were cgroup-OOM-killed mid-load, with the load log lost because the child's stdout is block-buffered and
SIGKILL skips the flush. Install late through a `sys.meta_path` finder, and pass `PYTHONUNBUFFERED=1`.
Boot 4 then matched the control arm budget-for-budget (reserve 4.69 GiB, expert VRAM 7.47 GB, prefix
12.21 GB) at warm 31.25 vs 31.62 s, cold 91.30 vs 93.76 s.
`torch.cuda.memory_snapshot()` costs 0.6-17.2 ms (94 segments), so cost was never the objection.

[HISTORY — written before the KV capacity ceiling closed PREFIX-HIT-RESTORE-OOM on 2026-11-29; that HIT now serves, so the present-tense claims below are superseded.] `reusable_pool = memory_reserved() - memory_allocated()` is added to headroom before the reserve clamp
(`vram_plan.py`'s `admission_headroom`, bug 11a, 2026-08-16 — and it was the right fix then: it stopped
refusing prefills that provably run). Its docstring already accepts being "mildly optimistic under
fragmentation". **D2 measured the sharper fact: 90.2 % of reserved-unallocated sat on the DECODE-GRAPH
stream**, which the failing allocation cannot use. Measured instance: the HIT above was admitted with
`reusable_pool=5,516,273,664` against `free_vram=2,204,303,360`, and died in the forward.

[HISTORY — written before the KV capacity ceiling closed PREFIX-HIT-RESTORE-OOM on 2026-11-29; that HIT now serves, so the present-tense claims below are superseded.] **The general fix:** discount pool segments on a stream the admitted allocation cannot spend — a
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

**SUPERSEDED 2026-11-29 — THIS ROW IS NO LONGER THE CHOSEN BUILD.** Its premise (the prefix-HIT OOM needed a truthful pool figure) was closed from the other end: the KV capacity ceiling removed the unplanned allocation, so the HIT serves (ttft 82.333 -> 7.016 s) with the `reusable_pool` term UNTOUCHED, and PREFIX-HIT-RESTORE-OOM is CLOSED (no ATTEMPT 2 will build). The row stays open only as the narrower, still-true observation in its PROBE (A) verdict, with the re-open condition that verdict states; the probe's two measured facts (97.4 % of the HIT's pool on the allocating stream; 12.5 % on cold turn 1) are unchanged. The paragraph below is HISTORY of the 2026-11-29 ruling it replaces: **THE RE-OPEN CONDITION FIRED, AND THIS ROW WAS THE CHOSEN BUILD (user, 2026-11-29).** PREFIX-HIT-RESTORE-OOM's ATTEMPT 2 was ruled to come through HERE rather than through a second narrow site; the four constraints that bind the build (the `reusable_pool` term is bug 11a's own FIX and may not simply be deleted; the allocating-stream discriminator is already measured twice; D2's four release cells must be re-validated in the same work because R1 ships against them; ~20 assertions in `tests/test_vram_plan.py` pin today's behaviour) are written out in that row's ATTEMPT 2 item. Original note, 2026-11-28: PREFIX-HIT-RESTORE-OOM's narrow fix was measured on
device and REFUTED (the guard's cut is refunded inside the same request), so its ATTEMPT 2 was about to build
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

## [bug] SIGNAL-STOP-IGNORED — a server survived both SIGINT and SIGTERM; found 2026-11-24 while cycling boots for RUDRA-CTX-COMPACTION. **PREMISE CORRECTED: it was NOT idle.** **STAYS OPEN after D3 (2026-12-03): the INSTRUMENT SHIPPED, the HANG DID NOT REPRODUCE, no fix was built**

**BUILD DOC (self-contained, build it cold):** `docs/superpowers/specs/2026-11-25-D3-signal-stop-and-orphan-hang-design.md` — **D3 of 8**, now carrying §5b (the decision gate, written 2026-12-03). `py-spy` and every ptrace profiler stay FORBIDDEN here (`io_uring_cqe_overflow_bug`) — `faulthandler` only, and that is what shipped. **Every `file:line` that doc and this row ever carried DRIFTS: `_install_signal_cancel` moved 275 -> 276 -> `app.py:323` inside one day, and then to `app.py:326` when the whole-branch fix wave inserted lines above it. Re-read anchors, never inherit them -- including the ones in THIS row.**

**VERDICT 2026-12-03 — NON-REPRODUCTION.** D3 ran **instrument-first at the USER's decision**: 19 commits `fa71d87..6e8b798` on branch **`d3-signal-stop-instrument`** (cut from `main` `1e38c34`; `fa71d87` is this row's own fact re-audit, so the branch is 19 commits from `main`). **MERGED INTO `main` 2026-12-04** at the user's choice: a fast-forward, so `main` is now `6e8b798` and the merged tree is bit-identical to the tree the floor was measured on; the branch was deleted (`git branch -d`) and **`main` was PUSHED by the user the same day — `origin/main` = `f58d3f4`, 0 ahead / 0 behind, verified by `git fetch`**. Three instruments shipped and are reachable through the real server at the shipped defaults; **the hang itself never happened in any arm, so NO FIX BRANCH WAS BUILT** and the USER's **decision 4 (a Rust-side `vaayu_rust` io_uring completion watchdog) is UNSPENT** — it stays the ruled fix for the day a dump names that frame. Each of the design's three fault branches is ruled out **against evidence**, not guessed: no loop missing a cancel check (SIGINT honoured), no uninterruptible native call (nothing stalled), no io_uring wait observed (the parked `[bug] HARD-HANG` row in `todo-backlog.md` keeps that hypothesis alive on its own kernel evidence).
**INSTRUMENT CONFIRMED LIVE ON DEVICE 2026-12-04, as a by-product of re-running the dense gate on `main`:**
three real server boots (`logs/run-2026-12-04T02-30-56Z`, `02-31-22Z`, `02-34-26Z`), 6 requests each, and every
one of the **18** wrote `stallwatch armed request_id=... prefill_gap_s=600.0 decode_gap_s=60.0` into
`<run>/stalls.log` with **ZERO dumps** — the arm is on at the shipped defaults and silent on healthy traffic,
which is the flood case the derivation exists to prevent. `arrivals.jsonl` reconciled 6/6 against
`requests.jsonl` in all three (no orphan). **TRAP for whoever reads a future run: `stalls.log` PRESENT is NOT a
stall** — one `armed` line per request is normal; a DUMP is any line that is not `^stallwatch armed`. The
2026-12-04 runbook carries the correct grep; an earlier draft of that sheet had this exact false positive.
**STEP 4 COMPLETE 2026-12-04, AND THE ROOT CAUSE IS NAMED — `[bug] PREFILL-IGNORES-CANCEL` (below).**

**UPDATE 2026-12-04: THAT ROOT CAUSE IS NOW FIXED AND PROVEN ON DEVICE** — `[bug] PREFILL-IGNORES-CANCEL` is
CLOSED (whole stop 1.299 s against 41 s; cancel honoured 0.284 s after issue; the cancel caught between layers
at `model.layers.51`). **This row is therefore a CANDIDATE FOR CLOSING, but it is NOT closed here, and that is
deliberate — it needs the USER's call.** Two reasons to be careful: (1) this row's OWN symptom, a server
surviving both SIGINT and SIGTERM, **never reproduced** under D3's instrument, so what was fixed is the
41 s / `TimeoutStopSec=120` SIGKILL path that explains the 2026-11-24 orphan, not a confirmed hang; (2) the
PREFILL-IGNORES-CANCEL run proved the N=1 path only — one request was ever in flight. If a future stop hangs
with no long prefill in flight, this row is still the right place for it.

**DECIDED 2026-12-07 BY THE USER — THE INVESTIGATION IS CLOSED, THE ROW IS A TRIPWIRE. DO NOT
RE-INVESTIGATE IT, AND DO NOT RE-OPEN THE NON-REPRODUCTION.** The question put to the user was: close it as
explained-by-PREFILL-IGNORES-CANCEL, or keep it open with a concrete trigger. They chose **KEEP OPEN WITH A
TRIGGER**, and the trigger is: **re-open on any stop that takes over 10 s with NO long prefill in flight.**
Nothing else re-opens it. Rationale, in one line each: (1) the symptom — a server surviving SIGINT and
SIGTERM — never reproduced under D3's instrument, so nothing proves a hang was ever the cause rather than
the long prefill; (2) the 2026-12-04 proof covered **N=1 only** (one request was ever in flight, because
`docs/load3.py` is single-threaded across its three sessions), so a stop with several requests queued is
untested. The instrument that would catch it is already live at the shipped defaults (`stalls.log`, one
`armed` line per request, zero dumps across 18 real requests), and the ruled fix for the day a dump names an
io_uring frame — a `vaayu_rust` completion watchdog — stays UNSPENT.
**Because the row stays open, the D3 archive heading in `todo-backlog.md` ("the row itself STAYS OPEN in
`todo.md`") is CORRECT and needs no edit** — that correction was only owed if the row closed.
**What a future session does here: nothing, unless the trigger fires.** If it does, the evidence to collect
is named in the D3 design doc's §5b and in this row above.
**Inputs:** `docs/2026-12-05-TWO-CANCEL-ROWS-INPUTS.md` (its Row A; Row B is closed).
Second arm, 15:36:33 IST, pressure rebuilt to `memory.current` **23.79 GiB = 84.9 % of the 28 GiB cap**
(systemd: `25.3G memory peak`) with a 13,064-token prefill IN FLIGHT (`arrivals.jsonl` 219 vs
`requests.jsonl` 218). **SIGINT IS HONOURED: `Stopping` 15:36:33 -> `Deactivated successfully` 15:37:14 =
41 s**, `Result=success`, **`ExecMainStatus=0`** (graceful, not `9/KILL`), `released VRAM: 8.76 -> 3.33 GiB`,
`[vaayu_rust] files unregistered`, no leftover process. **NO ORPHAN:** after the stop `arrivals` 219 =
`rows` 219, and the in-flight row reads `finish: cancelled`, `cancel_reason: shutdown`, `ttft_s` 77.4,
**`cancel_detected_at_s` 38.798**. 0 stall dumps, correctly (prefill floor 600 s).
**BUT 41 s is 34 % of `TimeoutStopSec=120`, against 0.516 s on the 2026-12-03 foreground dense run** — slow
enough that the operator pressed Ctrl-C at ~20 s believing it had hung. **THE DELAY IS ONE UNINTERRUPTIBLE
PREFILL STEP, and that is the whole bug** — see the new row. **The USER's decision 4 (Rust io_uring completion
watchdog) stays UNSPENT: nothing landed in an io_uring wait.**

**STEP 4's FIRST ARM, for the record (results `docs/2026-12-04-sustained-run-RESULTS.md`).** A sustained
three-session MiniMax run under the capped unit was driven to a **cgroup OOM kill** (14:34:36 IST,
`status=9/KILL`). What it settles: **`arrivals.jsonl` 23 = `requests.jsonl` 23, so NO ORPHAN even across a
SIGKILL**, and `stalls.log` held 23 `armed` lines with **0 dumps** — which is CORRECT, not a miss: the 156.2 s
token (`compute=146.2s expert_disk=10.0s io_wait=0.0s`) was a PREFILL token on a 27,725-token full prefill
(`ttft_s` 159.6) and the prefill floor is 600 s, while the 60 s decode floor was never crossed. **What it does
NOT settle: a SIGKILL says nothing about SIGINT.** "Is `systemctl stop` honoured under memory pressure, well
inside `TimeoutStopSec=120`" is UNANSWERED and still needs an in-flight stop at high `memory.current`.
**Also measured, and it corrects the handoff's framing: MiniMax's "130-200 s/token" is a PREFILL cost, not
decode** — a 43-token probe on the same boot had `ttft_s` 10.43 and its second token 0.25 s later.
**Step 4 is SAFE TO RUN and has a command sheet** —
`docs/2026-12-04-ONE-RUN-RUNBOOK.md`. The held risk was oomd killing the **gnome-terminal scope** (the user's
desktop session) because a hand-started Vaayu lands in `user.slice`; under `vaayu.service` it lands in
`system.slice/vaayu.service` with its own `MemoryMax=28G`, so a runaway cgroup-OOM-kills only Vaayu and
`Restart=always` relaunches it (on record twice, 2026-11-21 14:39 + 15:55 IST,
`oom_memcg=/system.slice/vaayu.service`). **No synthetic memory bomb is needed: MiniMax under that unit IS the
pressure**, at the same 28 GiB cap the orphan-era run recorded. One run serves Step 4, `OOMD-KILL` item 3,
`SVC-REGRESSION` Bug 2 and `SSE-PREFILL-HEARTBEAT`. **BOX FACT that would otherwise read as a FAILED
precondition (measured 2026-12-04, both sheets corrected):** `nvidia-smi --query-compute-apps` is NOT empty on
this box — `/usr/share/rustdesk/rustdesk --server` holds **148 MiB** as a compute app and belongs there (the
installer's `--gui` arm reserves 6 G for exactly that). The precondition is "no `python -m vaayu.server` row",
not "no rows"; check each pid's `cmd` before calling it a failure.

**Gates, all FOREGROUND, one model at a time. SUITE FLOOR AT THIS BRANCH'S HEAD `30b4fb2`: `4615 passed, 94 skipped, 25 warnings in 374.02s`, 0 failed** (re-run by the controller at row-close, because the gate wave below was measured at `94798bc` and the last two commits landed after it). Reconciles exactly: `pytest --collect-only -q` = **4709** = 4615 + 94 = (4606 + 94 at `94798bc`) + the **9** tests of the new `tests/test_signal_shutdown.py`. The gate wave itself, at `94798bc`: full suite **`4606 passed, 94 skipped, 0 failed`** (379.02 s) = D6's `main` floor **4535 + 71**, every one of the 71 this branch's own new tests, **skips unchanged at 94** (so no new skipped-by-default test); dense gate **`8 passed`** on Llama-3.2-1B (6.43 s, **ppl 11.90**) and **`8 passed`** on Llama-3.3-70B-exl3 (172.04 s, **ppl 8.87**, printing `pinned=20/80, streamed=60`, so the streamed-dense path really ran); fused-EXL3 gate **`3 passed`** on Qwen3.6-35B-A3B-EXL3 (24.50 s, **ppl 5.98**, `forward_names={'_make_fused_sparse_forward_exl3'}`). Every ppl was re-run under `-s` and READ, not copied from this file. Four distinct suite runs are on record with distinct wall times (4604/381.69 s, 4606/380.95 s, 4606/379.02 s, 4615/374.02 s), so no wall time was reused (`verify_subagent_evidence_lines`). **The three on-device gates were NOT re-run at `30b4fb2`, and the reason is a reachability argument from the diff, not an assumption:** `git diff --name-only 94798bc..30b4fb2` is exactly two paths — a 23-line lifespan WARNING helper in `vaayu/server/app.py` and the new test file — and the three gates are library-mode model loads that never enter the server's lifespan, so no gate can reach that code. Evidence: `docs/2026-12-03-D3-instrument-RESULTS.md` and `.superpowers/sdd/2026-12-03-D3-signal-stop-and-orphan-hang/` (both untracked — **this row is the durable copy**).

**THE SIGNAL HALF DID NOT REPRODUCE.** On dense (Llama-3.2-1B, `flash_attention_2`, shipped stall defaults) **SIGINT is honoured in both states: rc=0 0.516 s after a mid-stream signal, rc=0 0.501 s at idle**; `arrivals.jsonl`/`requests.jsonl` 3/3 and 1/1, **zero orphans**; SIGTERM on MiniMax honoured in 1.1 s. **A mid-stream kill is not an orphan generator:** `engine.cancel_all()` is a COOPERATIVE cancel, so the stopping criteria return True, generation returns normally and the request writes a COMPLETE row — `finish: "cancelled"`, `cancel_reason: "shutdown"`, `cancel_detected_at_s` 1.0024 (only the session DONE line says `length`; an earlier write-up of this work said `length`, and that was **wrong**). **Caveat that keeps this row open on its own:** Llama-3.2-1B is resident (19 pinned layers, `expert_disk=0.0 s`, `gb_tok=0.00`), so there is **no streamed-weight native call for the main thread to block in** — a clean result here tests the SIGNAL path, not the HANG. The rc and signal-to-exit latencies are DRIVER-side stdout and are **not re-countable from the run folders**; every other number in this row is.

**THREE INSTRUMENTS SHIPPED, all reachable at N=1 through the real server.**
1. **`server.log` cannot die silently any more.** The sink self-heals **both ways**: on a write that RAISES (including `ValueError` on a closed handle, not just `OSError`) **and on a silently stolen fd**, checked every `LIVENESS_EVERY = 200` lines by comparing the **LIVE** `os.fstat(handle.fileno())` against `os.stat(path)` — a cached-at-open inode would have missed exactly the non-raising case the check exists for. Reopens are bounded (`_MAX_REOPEN_FAILURES`), the recovery warning cannot itself raise out of `_emit` (that raise would have killed the pump — the hang this row exists to end), and **`logs.sink_recoveries()`** is the durable counter. `vaayu/server/logs.py` (`_ServerLogSink` :497, `sink_recoveries` :492, `LIVENESS_EVERY` :481). **The field symptom it kills:** in `logs/run-2026-11-24T10-45-20Z` `server.log` stopped dead at 11:00:50.857Z while the pump kept routing **2,090 further session lines and 21 rows to 11:32:02 — 31 min 12 s dead and silent**, no error line, no rotation. Today's healthy signature on one request across the three writers: **0.142 s** spread (0.168 s on the second arm).
2. **`arrivals.jsonl` makes a request that never ENDS visible.** One row the moment a request ARRIVES (ts / id / session / stream / `prompt_tokens=null` / `sink_recoveries`), written at **ONE** site (`reqlog.write_arrival`, called from `app.py:946`) **above all ten `_refusal_row` call sites** (`_refusal_row` is at `app.py:411`; the plan said three call sites and was stale) — so **the orphan is the arrival with no `requests.jsonl` row**. `requests.jsonl` was always a survivorship filter: it gets a row whenever a request ENDS, refusals included; the gap was a request that never ends. A **`_row_if_raised`** guard (`app.py:503`, used at five seams) closes the window between the arrival and the route's own try blocks, where a 500 would otherwise have produced a **FALSE orphan** — the instrument lying the other way. Verified by review: no guarded statement can write a DUPLICATE row (which would corrupt every row census), and a `CancelledError` cannot land in that window because `BatchScheduler.start` only calls `asyncio.ensure_future`, so its one `await` never suspends.
3. **`vaayu/server/stallwatch.py`** — all-thread Python tracebacks into `stalls.log` on a progress gap, **with no ptrace**, **ON by default**, four knobs, two arms. The dumps carry file paths and function names but **no locals and no prompt/completion text** — verified empirically on Python 3.12.3 with sentinel strings in a local and an argument (neither appeared), and `documentation/server.md` now says exactly that for the mailed-folder promise (`logs_are_a_support_artifact`).

**WHY THE C ARM IS THE LOAD-BEARING ONE — measured, and it is the asymmetry the whole design rests on.** Under an 8.0 s GIL-holding `ctypes.PyDLL("libc.so.6").sleep(8)` (premise CHECKED: a 20 Hz Python ticker got **1 tick in 3.001 s**), both arms on the same 2.0 s gap: the **`faulthandler` C-thread arm produced 4/4 dumps ON SCHEDULE, 3 of the 4 showing the main thread INSIDE the stalling frame** (the 4th lands on the 8.0 s boundary, after the stall ended — "4/4 on schedule" is right, "4/4 show the frame" is not); the **Python poll thread got 1 of ~8 polls, fired ~6 s LATE, and its one dump shows the main thread ALREADY PAST the call**. GIL-released control: 7 of 8 polls, on time. `TracerPid: 0` in both arms. So on a GIL-holding hang the secondary arm is **not merely slower — it captures the WRONG STATE**. Its value is **BANKED**: it is the arm that survives if `faulthandler`'s timer is unavailable, and **nothing unblocks it, because that is a property of the GIL**.

**THE FOUR KNOBS, AND WHAT THE DEFAULTS ACTUALLY GOVERN** (`vaayu/server/config.py`, each documented with its cost-of-getting-it-wrong in `vaayu/server/README.md`): **`STALL_DUMP=True`**, **`STALL_DUMP_MARGIN=2.0`**, **`STALL_DUMP_PREFILL_FLOOR_S=600.0`**, **`STALL_DUMP_DECODE_FLOOR_S=60.0`**. Gaps are `max(floor, MARGIN x measured pace)`, re-armed on each progress event. **MARGIN is 2.0 and not 3.0 because of a replay, not taste:** over the **235 qualifying rows** of this box's own `logs/run-*/requests.jsonl` the per-position EMA (alpha 0.3) holds **0.00591–0.01886 s/position** (median **0.00900**), so at margin 3 a 30,000-position prefill tolerates **532–1698 s** (median 810) — **above the 369–602 s silent-answer window on 86.4 % of that trajectory**, i.e. it would not have fired on the thing it was built for; at 2.0 the median 30 k gap is **540 s**, inside it. **HONEST LIMIT, documented rather than engineered away: 39.1 % of that trajectory still sits above 602 s**, so the prefill arm is **not** a reliable detector of that window at any margin worth having. It does not need to be — those are TOTAL wall times on silent non-streaming answers (the DECODE gap governs that), and D3's own symptoms (a 44-minute quiet orphan = 2,640 s, a 77-minute spin = 4,620 s) fire even at the worst-case 1,698 s. **The floors are split by phase for a measured reason:** one 600 s floor over both phases meant **ten minutes of token silence before any dump**, while Rudra's inter-chunk timeout is **300 s by default** (`src/rudra/config/schema.py:345`, in the SEPARATE RudraAnvil repo — not a path in this one) and was 600 s in the measured runs, so the evidence would have arrived **after the client gave up**. 60 s is bracketed by two measurements: **3.4x above Vaayu's worst measured wire silence (17.66 s** — CORRECTED 2026-12-04: that figure is a WIRE silence (SSE inter-chunk, keepalive-bounded, spanning prefill-to-first-chunk), NOT a decode token gap, it comes from the design doc, it was NOT re-measured here, and its run folder is gone so its position in the request is not re-checkable; the worst across the 304 surviving rows carrying `wire.max_silence_s` is 13.80 s) and **5x under Rudra's 300 s**. **The worst SINGLE-TOKEN decode gap is UNMEASURED** and settling it needs per-token gap instrumentation that does not exist. At these defaults **`STALL_DUMP_MARGIN` is INERT on decode** (it would need **> 30 s/token, ~46x** the measured MEAN token on this box -- CORRECTED 2026-12-04: a mean, not the slowest token, which is unmeasured) **and on prefills below roughly 16k–51k new positions** — intended, because a small prefill has no business dumping. On-device confirmation at one point (MiniMax M1): 8,136 positions derive a 135.7 s gap, so the 600 s floor wins, and the crossover is 35,984 positions.

**FLOOD CHECK PASSED, AND THE KNOB IS PROVEN BOTH WAYS.** On MiniMax-M2.7 EXL3 (module-list forward) at the shipped defaults, across a **67.8 s prefill and 150 streamed tokens**: `stalls.log` is **200 B — two arm lines, ZERO dump bodies**; `arrivals`/`requests` 2/2, 0 orphans; `sink_recoveries` 0. At **`STALL_DUMP=False` the file is ABSENT entirely** (`arm()` returns before it opens the sink) — an unambiguous on-device reach check in both directions. Dense: 3 arm lines / 0 dumps and 1 / 0, every line printing `prefill_gap_s=600.0 decode_gap_s=60.0`. **Cost: below what this box can resolve.** The OFF arm was **0.73 % / 0.42 % SLOWER** than ON on the same two requests (cold 0.533595 vs 0.529708 s/token, warm 0.487115 vs 0.485088; identical prompt tokens, completion tokens and chunk counts in both arms) — **the wrong sign for a cost, so it is noise**, and two boots with one arm each is not the mirrored ABBA block this repo requires for a sub-2 % claim (`abba_ordering_disk_bound_ab`: arms drift ~3 % by position). The design predicts **+78 ns/token** (the whole stopping-criteria call goes **989 -> 1067 ns**; the hook itself 55.9 ns armed, 20.1 ns off) = **1.5e-5 %** of a 0.53 s token, plus ~12.9 us per C-timer re-arm throttled to one per `decode_gap/4` = **one per 15 s of decode** at the shipped floor. Decode in the same runs: **0.5297 s/token cold** (+5.10 % vs the 0.504 reference, and BELOW D6's own 0.5344 cold figure) and **0.4851 warm** (−3.75 %).

**CLAUDE.md §8, for the instrument as a whole.** **(1) Knob: YES — four, all shipped in the same work**, with their costs in `vaayu/server/README.md`; **`arrivals.jsonl` and the sink self-heal take NO knob — stated, not assumed**: both are unconditional log-folder correctness, and an operator has no reason to turn off the record of which requests arrived. **(2) Plumbed, both ends read:** `__main__.py:58-61` -> `ServerConfig` -> `engine.py:283-286`, one `StallWatch` built at `:322-335` with `enabled=bool(stall_dump)` and `run_dir=log_dir`; `arm`/`disarm` sit beside all three `_live_cancels` publish sites (`engine.py:748/765`, `:1038/1179`, `:1320/1370`), `note_token` rides the per-token stopping criteria (`:158`) and `run_batch`'s consumer loop (`:1345`), and the estimator is fed from the completed row at `:627`. **(3) Reachable in the server's real mode — MEASURED, not argued:** every arm ran `python -m vaayu.server` over HTTP at N=1 (the server's only mode) and the arm line `stallwatch armed request_id=…` appears **once per served request** (3, 1 and 2 lines for 3, 1 and 2 requests), and **zero** with the knob off. **(4) Banked, not shipped — named, not silent:** the Python secondary arm's value (see above); the sink-recovery path (unexercised on device, `sink_recoveries` 0 everywhere); and **`StallWatch` is a SINGLE-request instrument** (one `_request_id`, and `faulthandler`'s timer is process-global), correct only because `MAX_BATCH_SIZE` is 1. Both of the last two are open items below.

**THE HONEST LIMIT, AND THE MAIN REASON THIS ROW STAYS OPEN.** Step 4 of the plan — the memory-pressure arm — is **HELD at the USER's risk boundary, not failed**: driving this 31 GB box toward the 28 GiB cap risks a `systemd-oomd` kill of their terminal session, which repo memory records happening twice (`oomd_kill_signature`, `rudra_perceived_death_stream_false`). Its premise was settled **by reading**, which carries no such risk, and the answer changes what the step means: every server this work launched landed in a `.../vte-spawn-….scope` with **`memory.max = max` and `memory.high = max`** (identical in all four boots), so **NO ARM RAN UNDER `MemoryMax` AT ALL** — while the orphan-era run `run-2026-11-24T10-45-20Z` recorded `cgroup_memory_cap_bytes` **30,064,771,072 = 28 GiB** in its `env.json` (all four 2026-12-03 folders: `null`). The gates ran uncapped too, although both gate docstrings prescribe `MemoryMax=29G`. **So the verdict is "did not reproduce WITHOUT memory pressure."** Whether the stall NEEDS pressure to appear is **UNANSWERED**; settling it needs the user's go-ahead plus a bounded arm — preferably a scope with its OWN `memory.max`, so pressure cannot escape to `user@1000.service` and kill the terminal.

**WHAT THE MEASUREMENT KILLED — two plan defects of the controller's own, both re-measured before they were ruled, and between them the reason this row cost what it did.** (a) **The per-position prefill estimator `ttft_s / new_positions` was REFUTED by this box's own rows:** over all **308** usable rows it spreads **0.000195–0.365 s/position = 1870x** (median 0.00629), because a near-full prefix HIT charges its fixed RESTORE cost to the few positions that were actually new (worst row: prompt 13,940, matched 13,915, ttft 9.135 s -> 0.365). Split by match: matched < 50 % n=255 median 0.00610; matched >= 50 % n=53 median **0.277, 45x higher**. Fix, measured not guessed: a sample counts only when `new_positions >= prefill_chunk_size` (512, a CONFIG value, never a model number) AND `matched/prompt < 0.5` — **235 rows, spread 5.5x** (min 0.00564, median 0.00611, p90 0.0152, max 0.0311). Two belts, because the filter is only as good as what the wiring passes: the module clamps `min_positions` to a floor of **64** internally (below 64 the contamination returns — 1 to 32 keeps 255 rows at **1198x**), and the wiring passes `prefill_chunk_size`. (b) **The primary arm was specified as a WHOLE-REQUEST budget scaled by `cap`** — and `resolve_max_tokens` (`vaayu/server/stopping.py:19-27`) sets `budget = max_seq_len - prompt_len`, its own docstring recording that an omitted `max_tokens` is *"the NORMAL case for a coding agent"*, which is exactly what Rudra sends. That is **~80 minutes** before the one arm that survives GIL starvation could fire. Replaced by a **progress-gap timer re-armed on each progress event**, with the two phase limits above. Both were caught by review mutants and re-replayed independently before anything shipped.

**What happened (2026-11-24, the original event — still the open thing).** Server loaded; the process had been **77 minutes inside a request that had stopped producing tokens** (`run-2026-11-24T08-13-45Z`: 27 POSTs against 26 completed rows, last token 09:03:46Z), burning **59 % CPU on the main thread** (`R`; the 17 others `S`), when the signals were sent. `kill -INT` -> nothing: no log line, pid 190431 unchanged 180 s later. `kill -TERM` -> nothing: alive 30 s later, no `Shutting down` from uvicorn, nothing in `server.log` or the journal. **`SIGKILL` was the only thing that worked.** **The hang and the ignored signal are ONE bug.** NOTE: **§4's primary evidence is DELETED FROM DISK** — `run-2026-11-24T03-22-54Z`, `…T06-39-*Z` and `…T08-13-45Z` are all gone (earliest surviving 11-24 folder is `10-45-20Z`), so the 45/44, 29/28 and 27/26 POST-vs-row counts are **handoff testimony, not re-countable files**. Likely cause of Rudra's `StreamChunkTimeout` reports (721 s).

**Why it matters.** `vaayu.service` sets `KillSignal=SIGINT` and `TimeoutStopSec=120`, so a `systemctl stop` or `restart` on this box would wait the full 120 s and then SIGKILL — the graceful path (`_install_signal_cancel` -> uvicorn's handler -> lifespan `_teardown`) never runs, the last KV appends are never flushed and `engine.cancel_all()` never fires. That path is now **pinned by a test** (below), but it has still never been exercised under the real unit — step 3 of the open list.

**Hypothesis, STATUS AFTER D3: the mechanism is proved possible, the occurrence is not proved.** A Python-level signal handler runs only between bytecodes, so a native call holding the GIL defers it indefinitely. Step 1 **proves that family of stall starves a Python watchdog and does not starve the C arm** — but it used a SYNTHETIC `PyDLL` stall, and no Vaayu native call was shown to produce one. Same family as the GIL floor on `/health` (`SSE-PREFILL-HEARTBEAT` 2a, deferred).

**RE-OPEN / CLOSE CONDITION.** This row closes when a **real** request produces **either** a `stalls.log` DUMP BODY **or** an `arrivals.jsonl` id with no matching `requests.jsonl` row — **both are now self-reporting, which they were not on 2026-11-24, when `requests.jsonl` was a survivorship filter and `server.log` could die quietly, so an orphan was invisible in BOTH** — and that frame is acted on; or when the user releases Step 4 and the stall still does not appear under a bounded memory cap.
**Stop rule: do NOT re-instrument.** The three instruments are built, measured, documented and reachable; the next spend is a REPRODUCTION under memory pressure, or a real field dump — not more telemetry. And **do not re-derive the fix**: if the frame lands in a `vaayu_rust` io_uring wait, the USER's ruled fix (decision 4) is a **Rust-side completion watchdog** in the private repo plus a **wheel-only** PyPI release (CLAUDE.md §9); the deferred `7.0.0-28` kernel boot **stays deferred**.

**WHOLE-BRANCH REVIEW + FIX WAVE, 2026-12-04 (`b1a85fc`, after the review at `d602b1d`). Verdict was MERGE AFTER FIXES; all three must-fixes are IN.** (1) **`pump()`'s two `_emit` calls are guarded** (`vaayu/server/logs.py`, `_emit_guarded`): `_emit` calls five functions and only two are raise-proof on their own, so one raise killed the pump thread — and a dead pump leaves fd 1/2 pointing at a pipe nobody drains, so the next writer (the generation thread printing a token summary) **blocks on the full 64 KiB buffer or dies with BrokenPipeError**. The reviewer proved it in a subprocess (pump dead, writer unfinished, **495 B of a 1.3 MB write** in `server.log`); the new regression test proves the other half (guard removed → the writer's process exits **rc=120**, stdout unflushable). Failures are counted in `logs._emit_failures` and reported ONCE through `saved_out` with `os.write` — never `print`, because fd 1 on that thread IS the pipe. Test: `tests/test_logs.py::test_a_raising_emit_cannot_kill_the_pump_or_block_the_writer`. (2) **`documentation/server.md`'s `stalls.log` row was FALSE as shipped** and this branch's own artifacts disproved it: "empty (or absent) when nothing stalled" against `logs/run-2026-12-03T13-30-24Z/stalls.log` = **3 arm lines, 0 dumps** (1/0 and 2/0 in the other two folders), and "headed by the request id and the gap" is true only of the PYTHON arm — the C arm, the load-bearing one, emits a bare `Timeout (H:MM:SS)!` with no id and no gap, attributable only by the `stallwatch armed` line above it. The row now says the arm line per request is the NORMAL content, a traceback BODY is the abnormal thing, and how the two arms are told apart. (3) **The decode floor's justification was bracketed with the wrong class of number.** 17.66 s is a WIRE silence (SSE inter-chunk, spanning prefill-to-first-chunk, keepalive-bounded), not a decode token gap, and its run folder is GONE so its position in the request is not re-checkable; across the **304 surviving rows** that carry `wire.max_silence_s` the worst is **13.80 s**, and this work's own largest (10.71 s) began at 60.03 s inside a **67.8 s prefill**. **60 s KEPT** — it is **~113x the measured MEAN token** (0.5297 s/token cold, recomputed here as `(wall_s - ttft_s)/(tokens - 1)` from `logs/run-2026-12-03T13-32-34Z/requests.jsonl`) and 5x under the client's 300 s inter-chunk timeout — but `vaayu/server/config.py` and `vaayu/server/README.md` now carry what only this row carried: **the worst SINGLE-TOKEN gap is UNMEASURED**, and settling it needs per-token gap instrumentation that does not exist. The same false sentence in `app.py`'s `ServerConfig` default and the same "slowest token" conflation (it was a slowest MEAN) were corrected with them. **Suite at `b1a85fc`: `4616 passed, 94 skipped, 25 warnings in 376.14s`, 0 failed** = the `d602b1d` floor 4615 + the one new test, skips unchanged at 94. Review doc: `.superpowers/sdd/2026-12-03-D3-signal-stop-and-orphan-hang/final-review.md` + `final-fix-report.md` (untracked — this row is the durable copy). The reviewer's own re-checks worth keeping: all thirteen `file:line` anchors this row cited were opened and were exact **at `d602b1d`** -- and then THIS WAVE broke seven of them plus two in `todo-backlog.md` by inserting lines into `app.py`, `config.py` and `logs.py` without re-pointing anything, which the scoped re-review caught and the controller re-verified and corrected on 2026-12-04 (`write_arrival` 943->946, `_refusal_row` 408->411, `_row_if_raised` 500->503, `_install_signal_cancel` 323->326, `sink_recoveries` 492->499, `_ServerLogSink` 497->504, the decode-floor block 258-266->278-286). **An anchor is exact only at the revision it was read at:** say which, or re-read it. `note_token`'s cost reproduced at 61.5 ns armed / 19.9 ns off against the documented 55.9 / 20.1; and the no-locals privacy promise was re-verified independently with sentinels.

**OPEN, carried out of D3:**
- [!] **Step 4 — the cgroup-pressure arm. HELD on the USER's explicit instruction**, unblocked only by their go-ahead. Needs a bounded arm (a transient scope with its OWN `memory.max`, so pressure cannot escape to `user@1000.service`); the manual `vte-spawn` scope has `memory.max = max`, so it cannot produce the condition at all. Precedent for the surface signature from a different mechanism: `docs/2026-11-19-rudra-health-hang-memoryhigh-throttle.md`.
- [ ] **The USER runs the systemd stop verification** (decision 3 — Claude does not enable/start the unit or re-run the installer). Sheet: `docs/2026-12-03-D3-systemd-verification.md` (gitignored; **verified runnable as written** by review on 2026-12-03, and corrected again at this row's close). Durable essentials, so the sheet is reconstructable: unit is **disabled/inactive** and was **hand-edited** (`MemoryHigh` dropped 2026-11-19) so the installer must NOT be re-run; `KillSignal=SIGINT`, `TimeoutStopSec=120`, `Restart=always`, `RestartSec=5`, `RestartPreventExitStatus=3`, `MemoryMax=28G`; port **9999**; swap `MODEL_PATH` to Llama-3.2-1B for seconds-not-minutes starts and restore `config_local.py` to md5 `caae6ccf7fd13745458e96b3e3909b79` afterwards; **every journal expectation in it is labelled UNOBSERVED** (neither author nor reviewer may run `systemctl`), so the verdict keys on three objective things — `Result=success`, elapsed well inside `TimeoutStopSec=120` (~120 s IS the hang), and no leftover process or GPU memory. The in-flight request MUST carry a `session_id` (`REQUIRE_SESSION_ID=True`, so a session-less curl gets a 400 and nothing is in flight — the false PASS that review caught), and the in-flight premise is proved by a ` REQ ` line in `sessions/d3-stop-test.log` with no matching `requests.jsonl` row.
- [ ] **The worst single-token decode gap is UNMEASURED** — a known unmeasured quantity, recorded with its settling condition rather than guessed. The 60 s decode floor is **~113x the measured MEAN token** (0.5297 s/token cold), but the worst single token was never recorded: `wire.max_silence_s` 10.71 s is **NOT** that quantity (it begins at `max_silence_at_s` 60.03 s with `heartbeats_sent` 6 and `tokens_held_at_max_silence` 5, i.e. a heartbeat-bounded prefill-to-first-chunk span inside a 67.8 s prefill — an earlier write-up called it "5.6x of margin against the 60 s decode floor", which **compares unlike things** and is withdrawn). Settling it needs per-token gap instrumentation that does not exist (token summaries resolve to 100 ms, `decode_ab_resolution_traps`). **Ruled: do not spend an on-device run on it** — one token would have to take > 60 s for a false fire, and the cost of being wrong is one spurious traceback appended to a file.
- [bug] **`_session_write` (`vaayu/server/logs.py`) got NEITHER of the two fixes the `server.log` sink got**, so the SIBLING writer that takes the same bytes from the same `_emit` can still die silently — and the session logs are what carried the 2,090 surviving `token summary` lines the original diagnosis was built on. Two halves, both re-read 2026-12-04: **(a) no identity check** — the non-raising stolen/reused-fd case the sink's amortised live-`fstat` exists for is fully OPEN here (this is the half the branch's own analysis called the harder one, and it was previously unfiled); **(b) the `except OSError` is narrow**, so a closed-handle `ValueError` leaves the DEAD handle cached under a still-matching key and every later line raises again — the session file is silently dead for the life of the process. **The blast radius is no longer a hang**: the pump-level guard below swallows and counts it (that is what closed this row's two earlier pump `[bug]`s), so what is left is lost lines. Fix shape: widen to `(OSError, ValueError)` and drop the handle, plus the sink's `LIVENESS_EVERY` live-fd check. *Re-open condition: none needed — it is live.*
- [bug] **A late `note_token` is attributed to the NEXT request** (`vaayu/server/stallwatch.py`, `note_token` + `_schedule_c`): the epoch is ONE global counter and `note_token` captures `self._epoch` at CALL time, not the epoch its own request was armed under. So a token from a previous request's orphaned `stream_generate` worker passes `_schedule_c`'s re-check and, for the NEW request, stamps `_last_progress`, flips `_seen_token` prefill→decode (swapping the 600 s prefill gap for the 60 s decode gap before that request has produced a token) and re-arms the C timer at the decode gap. It cannot LEAK a timer — the module's docstring claim is true as written — so this is cross-request ATTRIBUTION, not a lost cancel; the direction is mostly benign (a shorter gap dumps EARLY, never late) and the window is ~one token because the abandoned path cancels before joining, but a zombie that keeps noting would keep resetting a live request's deadline. Fix shape: `arm()` hands its epoch to the criteria closure, or `note_token` compares `_request_id`; same fast-path cost. *Re-open: `MAX_BATCH_SIZE > 1`, or any change to `stream`'s join bracket (`vaayu/streaming.py`'s `thread.join()` is not in a `finally`).*
- [ ] **`stallwatch.py`'s own failure messages are invisible to the repo's warning channel.** `_warn` prints `stallwatch: not armed for …` (and five sibling messages), while `note_if_warning` (`vaayu/server/logs.py`) returns unless `"warning"` appears in the line — so a **silently-off instrument reports itself in a form** neither `collected_warnings()`/`env.json` nor an operator's `grep -i warning` picks up, which is the exact failure class this row exists to end. One word in `_warn`'s prefix.
- [ ] **Nothing bounds `stalls.log`.** `repeat=True` writes an all-threads dump on EVERY gap for the whole duration of a hang, and unlike `server.log` and `sessions/*.log` (which rotate at `LOG_ROTATE_MB`) this file has no cap. A 77-minute hang at the 60 s decode gap is ~77 dumps (acceptable); a multi-hour one is bounded by nothing.
- [ ] **A boot with a 0 floor ships a silently-off instrument, and nothing validates it.** A non-positive `STALL_DUMP_PREFILL_FLOOR_S`/`STALL_DUMP_DECODE_FLOOR_S` is refused by `faulthandler`, so the operator gets one rate-limited stderr line per 5 s and NO detector. "MUST BE > 0" is documented in three places (`config.py`, `vaayu/server/README.md`, the module) and the SHIPPED defaults are pinned by `tests/test_stallwatch_wiring.py::test_the_shipped_default_floors_and_margin_are_strictly_positive` — but an operator's own 0 is never caught. `_warn_stall_dump_batching` already proves the lifespan is a fine place for a boot-time warning.
- [ ] **`StallWatch` is a single-request instrument and nothing REFUSES `MAX_BATCH_SIZE > 1`** — one `_request_id`, one `_fired`, and `faulthandler`'s timer is process-global, so arming a second concurrent request would replace the first's timer. Since 2026-12-03 the lifespan prints a WARNING when `STALL_DUMP` is on and `config.max_batch_size > 1` (keyed on the operator's INTENT, deliberately not on the scheduler's resolved batching, and carrying "ignore this if batching is inert on your attention implementation" — on this box `MAX_BATCH_SIZE` is inert unless the impl is `sdpa`). Unblocked by per-request timers, which do not exist; until then raising the width degrades a DIAGNOSTIC, not the output.
- [ ] **The sink-recovery path is unexercised ON DEVICE.** `sink_recoveries` read **0** in every run; no run provoked a reopen, so only the unit tests cover it. Unblocked by a fault-injected sink (rotation, or an unlinked/stolen `server.log` mid-run), which D3 did not do.
- [ ] **`documentation/server.md`'s run-directory table omits `arrivals.jsonl`.** `stalls.log` was added to it (with its content promise, and the privacy canary test now asserts `stalls.log` is in the scanned file list), but the table still lists only `env.json` / `server.log` / `requests.jsonl` / `stalls.log` / `sessions/<id>.log` — so the page that tells a user what they are mailing does not mention a file every run now writes. One table row.
- [ ] **No MoE forward other than module-list was exercised for the instrument through the server.** The fused-EXL3 gate is a library-mode gate, not a served request; and per CLAUDE.md §0 three of the four MoE forwards have no checkpoint on this box at all.

**CLOSED PARTS — one-line verdicts. Full text moved 2026-12-03 to `todo-backlog.md`, "ARCHIVE — closed parts of `[bug] SIGNAL-STOP-IGNORED`, 2026-12-03".**
- [x] **The `server.log` silent-death sub-bug — FIXED** (`2e133fc`, `67a7995`): self-heal on a raise AND on a stolen inode, live-fd identity check, bounded reopens, `sink_recoveries()`; the 31-minute field symptom and both of its candidate mechanisms are in the archive.
- [x] **The orphan record — SHIPPED** (`02cfb56`, `723cc51`): `arrivals.jsonl` at one write site above all ten refusal sites, plus `_row_if_raised` so the window below it cannot produce a false orphan.
- [x] **Both dump arms behind a knob — SHIPPED** (`12ac6e2`, `5ef4ce0`, `aefdd77`, `36a7967`, `94c5fb3`, `7b43b0c`, `94798bc`): `stallwatch.py` + four knobs + the wiring at all three publish sites, riding the per-token criteria; the C arm is load-bearing and the Python arm is banked.
- [x] **The SIGINT/SIGTERM path is PINNED by a test** (`8f2603e`, `30b4fb2`): `tests/test_signal_shutdown.py` drives the installed handler through a patched signal table (no `TestClient`, no sleep) and asserts chaining to uvicorn's handler, `cancel_all()` once, and handler restore. **Purpose AMENDED by the non-reproduction: it pins TODAY's behaviour rather than proving a fix.** Both signal mutants die (chaining replaced by `pass` -> `2 failed, 5 passed`, both parametrized guard cases; `cancel_all()` replaced by `pass` -> `3 failed, 4 passed`), and the reviewer re-ran the second itself at the later test count (3 of 8 fail), restored `app.py` and re-confirmed green. A once-only lifespan test covers the batching warning (red with the call removed: `1 failed, 8 passed`; green `9 passed`).
- [x] **The 2026-12-03 fact re-audit — SPENT** (`fa71d87`): five stale build-doc facts corrected in place, and the deleted-evidence finding kept above because it is still load-bearing for anyone re-opening this row.
- [x] **The pump cannot die on a logging error — FIXED 2026-12-04** (`b1a85fc`): `pump()`'s `_emit` calls are wrapped, counted and reported once through the console fd. This closed **both** `[bug]`s this row carried — `_session_write`'s narrow `except` and the recovery `print` on the pump thread — at the CLASS level rather than one instance at a time: no exception out of `_emit` can kill the pump, so none can hang every writer on fd 1/2. What survives of the first one is the SESSION sink's own two missing fixes, re-filed as a `[bug]` above (lost lines now, not a hang).
- [x] **Seventeen review minors parked** (was thirteen; the whole-branch review's M6–M9 were added 2026-12-04, and its M5 was confirmed as the already-parked #2; cosmetic, test-coverage, N>1-only — nothing that can cost a user a silent failure, which is why the ones that can are `[bug]` items above), each with its own re-open condition, in `todo-backlog.md`'s "PARKED — D3 instrument minors (2026-12-03)". Two more were resolved in flight and need no row: the per-check cost comment (fixed in the sink's fix round) and `note_token`'s stale "fire window gap..1.25 gap" docstring (now correctly `0.75 x gap .. gap`, re-read at `stallwatch.py:279`).

## [x] [bug] PREFILL-IGNORES-CANCEL — Closed 2026-12-04. A cancel raised during PREFILL was invisible until the prefill step ENDED, so `systemctl stop` took one whole prefill (41 s measured) and a 159.6 s step could blow past the unit's `TimeoutStopSec=120` into a SIGKILL that killed a live request with no row. **FIXED and PROVEN ON DEVICE: whole stop **1.299 s** (31.6x), `cancel_honoured_at_s - cancel_detected_at_s` **0.284 s**, `arrivals` 2 = `requests` 2, in-flight row `finish: cancelled` / `cancel_reason: shutdown`, TTFT 78.067 s at 13,033 tokens vs 76.6 s / 13,064 — all four PASS criteria met in one in-flight `sudo systemctl stop vaayu` on MiniMax-M2.7 EXL3 (`logs/run-2026-12-04T16-33-35Z`).** The cancel was caught between two layers: `PrefillCancelled: prefill cancelled before layer model.layers.51 (13000 positions)`. **The fix:** one poll (**11.1 ns**, measured) as the first statement of the layer-loop body in `VaayuBaseModel.forward` — the single point both `_chunked_prefill` branches and an unchunked long prefill all pass through — gated to multi-position forwards so decode pays only a pointer compare, raising `PrefillCancelled(BaseException)`, plumbed as `cancel_check=` via `cancel_poll_installed` from `build_generate_kwargs` as a bound `cancel._event.is_set`; plus `cancel_honoured_at_s` on the row and `finish: cancelled` on both routes. Branch `prefill-cancel`, 11 commits. Suite 4651 passed / 94 skipped / 0 failed, collect-only 4745; gates prefix-bitwise 3, dense 1B 8 (ppl 11.90), dense 70B-exl3 8 (ppl 8.87, `pinned=20/80 streamed=60`), fused-EXL3 Qwen3.6-35B 3 (ppl 5.98). **§8:** no knob (correctness, not policy); plumbed on both generation entry points; reachable at N=1 on both routes, the server's only mode; `run_batch` never stamps `cancel_honoured_at_s` (N>1 only, so worth zero today) is the one banked edge. **Expected, not a defect:** `PrefillCancelled` is a `BaseException` and Starlette catches only `Exception`, so each in-flight request on a stop logs an uvicorn ASGI traceback plus a dispatcher WARNING; the dispatcher survives. **This is the mechanism `[bug] SIGNAL-STOP-IGNORED` was opened for — see the cross-reference in that row.** Full text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-04".

## [x] [bug] PREFILL-CANCEL-SERVES-500 — Closed 2026-12-07, FIXED on both routes, commit `4c271bc`. The row's central claim was INFERRED; it REPRODUCED. **MEASURED through real uvicorn + real starlette + the real route (only the engine faked, and only to raise the real exception from the real method): `stream: false` served `HTTP/1.1 500 Internal Server Error` with uvicorn's own PLAIN-TEXT body — not even Vaayu's JSON error shape — plus `connection: close` and one `ERROR: Exception in ASGI application` traceback per request.** Chain re-verified at `21e4397`: `PrefillCancelled(BaseException)` `vaayu_base.py:1864` (one raiser, `:6823`); starlette **1.6.0** `middleware/errors.py:165` catches `except Exception`, `:180` `if not response_started`; uvicorn **0.52.3** `httptools_impl.py:425-431` catches `except BaseException` then 500s an unstarted response (`h11_impl.py:419-423` identical, so the impl choice is irrelevant). **ONE LEDGER DEFECT FOUND AND CORRECTED: the row said the non-streaming `raise` is at `app.py:1144`; the bare `raise` was at `1142`, and the propagation ORIGINATES at `raise error`, `app.py:1097`.** Every other link held. **THE FIX:** both routes branch on `PrefillCancelled` inside the `except BaseException` clause they already had (lazy import + `isinstance`, the pattern `engine.py:950`/`:1208` uses, so the server surface gains no module-level `vaayu_base` import), and ONE mapping `_prefill_cancel_status(meter)` reads the reason off the meter: `client_disconnected`/`stream_closed` → **499 `client_closed_request`** (the exact code and wording the dropped-job tail already returns; nobody reads that socket), everything else — `shutdown` and an unlabelled `None` included — → **503 `server_shutting_down` with `Retry-After: 5`** (the `QueueFull` precedent). Non-streaming returns it and does NOT re-raise (the dispatcher handled its own copy in another task and still logs the WARNING naming the layer, so this frame's copy is an error payload off `job.out`, not a cancellation of this ASGI task); streaming cannot be given a status — the headers left with the keepalive chunk — so it yields one error frame with the same message and type, then `data: [DONE]`. `_error_event` split into `_message_event(message, kind)`, output byte-identical. **`PrefillCancelled` STAYS a `BaseException`** — nothing demoted it, so its docstring's argument holds, and the engine-level tests asserting it still propagates out of `generate`/`stream` are untouched and pass. **MEASURED AFTER, same probe:** 503 + `retry-after: 5` + JSON on `shutdown`; 499 with NO `Retry-After` on `client_disconnected`; error frame then `[DONE]` on both streaming arms (curl exit 0, was 18); **ZERO `Exception in ASGI application` lines (was one per request)**; dispatcher alive; `/health` 200. **WITH RUDRA'S OWN CLIENT STACK** (openai 2.53.0 + langchain-openai 1.4.2 from `RudraAnvil/.venv`, read-only): before — `openai.InternalServerError: Internal Server Error` (no reason) and, streaming, `httpx.RemoteProtocolError: peer closed connection without sending complete message body`, **which is OUTSIDE the openai exception hierarchy, so a client catching `openai.APIError` never caught it**; after — `openai.InternalServerError: Error code: 503 - {...'type': 'server_shutting_down'}` and `openai.APIError: the server is shutting down; this request was cancelled during prefill, before any output`. **(b) REFUTED from the sources** (uvicorn catches BaseException either way, so converting to `CancelledError` keeps the 500 and the traceback and loses the layer/position message); **(c) ARGUED AGAINST, not assumed away**: of the three reasons that reach a running prefill (`app.py:215`), only `shutdown` has a reader — and that reader is Rudra on `stream: false` with an uncapped wait — for whom 500 means "your request faulted the server", the body carries no machine-readable reason, and an orderly stop files a crash traceback per in-flight request into the bundle users mail in. **ANSWERS ONE OF `MIDSTREAM-ERROR-SERVES-HTTP-200`'s THREE OPEN QUESTIONS BY MEASUREMENT: `langchain_openai` and the bare openai SDK DO surface a mid-stream SSE `error` frame, as `openai.APIError`** — so the accepted trade ("a client that ignores the frame sees a clean empty 200") does not materialise for the client Vaayu serves. That row's other two questions (which other post-header bridges can fire, whether Rudra reads `finish`) stayed OPEN at the time of writing; BOTH were answered and the row CLOSED the same day — see `[x] [bug] MIDSTREAM-ERROR-SERVES-HTTP-200` below. **§8:** (1) **NO KNOB** — a status code is not a tunable and a server configurable to lie about a shutdown would be worse, so nothing in `vaayu/server/config.py` and nothing owed in `vaayu/server/README.md` (a configuration reference); (2) nothing to plumb — the only POST route (`app.py:949`) and `_sse`, its only production caller; (3) **reachable at N=1 on BOTH routes, verified not inherited**: the probe's traceback runs `_dispatch_loop → _run → _run_serial(members[0]) → engine.generate`, the path every N=1 request takes, and the status was served over a real socket; (4) **nothing banked** — an N>1 member the engine never entered arrives as `("dispatch_error", ex)` with `engine_owns_the_row` False and takes the same branch, writing the `cancelled` row before returning the status; untested on device only because `batched_generate` is not wired in. **INVARIANT KEPT:** the route writes no second row (pinned by a test that spies on `_refusal_row` — the only way the route could break `arrivals == requests`); the on-device 2 = 2 of 2026-12-04 stands as the device-side proof. **Evidence:** suite **4660 passed, 94 skipped, 0 failed** in 392.94 s, collect-only **4754** (= floor 4651 + 9 new tests, 4745 + 9), all 9 FAILING before the fix (`RuntimeError: This portal is not running`, the BaseException unwinding the TestClient portal — the regression class itself); dense gate `DENSE_CKPT=models/Llama-3.2-1B-Instruct` [sic — needs the ABSOLUTE path, see the floor section] **8 passed in 6.36 s, ppl 11.90**, which boots the real server app and so covers the edited file; the 70B dense arm, the fused-EXL3 gate and the prefix-bitwise gate were **deliberately NOT run** — the diff touches the route's error mapping only, no forward, no MoE path, no KV/prefix/staging infra. **LIMIT, stated:** every wire number above came from a FAKE engine raising the real exception; a real `systemctl stop` with a 13k-token prefill in flight on `stream: false` would confirm the 503 end to end and costs one boot (the 2026-12-04 run covered the STREAMING half only, `logs/run-2026-12-04T16-33-35Z/server.log:350`). Tests: `tests/test_cancellation.py` (36 now, was 27). Docs: `documentation/server.md` §6.7 + the troubleshooting table (`503 server_busy` vs `503 server_shutting_down` vs `499`). Full text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-07"; detail: `docs/2026-12-07-PREFILL-CANCEL-SERVES-500-RESULTS.md`. **FOLLOW-UP, SAME DAY, `f17a281` — THE FIX HAD A REGRESSION IN IT AND MEASUREMENT CAUGHT IT BEFORE ANY RUN DID.** `openai` 2.53.0 raises a stream `error` frame as a **bare `openai.APIError`** (`_streaming.py:78`) with no `status_code`, and `APIError.__init__` coerces the body's `code` to `Optional[str]` (`_exceptions.py:73-76`), which a status reader skips. Run against Rudra's OWN classifier (`rudra/llm/retry.py`, `is_transient`, in `RudraAnvil/.venv`): the frame came out `status_of` **None → IS_TRANSIENT False**, where the truncated stream it replaced raised `httpx.RemoteProtocolError` → **True** (their `"remoteprotocol"` hint, added for exactly that drop) — so **the cleaner stream would have ENDED a Rudra run the cut transport survived.** Fixed by putting the status where an SSE frame can carry one, the MESSAGE TEXT: `the server is shutting down (503); ...` / `client closed the connection (499); ...`. Measured after: streaming `status_of` **503 → IS_TRANSIENT True**; non-streaming unchanged at 503 / True with `retry_after_of` **5.0** off our `Retry-After`; the 499 stays non-transient, which is correct. The digits are LOAD-BEARING and pinned by `test_the_status_travels_inside_the_message_too` + the helper's docstring. The durable fix is RUDRA's, one line (`"apierror"` in `_TRANSIENT_NAME_HINTS`), asked for in `HANDOFF-RUDRA-CONTEXT-2026-11-24.md` **§24**; Vaayu does not wait on it. Suite after: **4662 passed, 94 skipped, 0 failed**, collect-only **4756**.

## [x] [bug] MIDSTREAM-ERROR-SERVES-HTTP-200 — Closed 2026-12-07, FIXED. **The gather's hypothesis HELD; the row's own HEADLINE did not, and measurement found the real, larger defect in the OPPOSITE direction.** The row read *"a client checking status codes reads success and gets nothing"*. **No client in this stack reads success.** Measured on a real socket (real uvicorn over `create_app(engine=<FakeEngine subclass>)`; TestClient cannot see it — the behaviour lives in uvicorn's `run_asgi`) and classified by Rudra's OWN venv and OWN classifier (`RudraAnvil/.venv`: openai 2.53.0, langchain-openai 1.4.2; `rudra/llm/retry.py` `status_of`/`is_transient`), `stream` sent explicitly: **class A (`except Exception` frame) and the `server_busy` frame both raised `openai.APIError` with `status_code` UNSET → `status_of` None → IS_TRANSIENT **False**, while the IDENTICAL exception on the NON-streaming route served `HTTP/1.1 500` → `openai.InternalServerError`, `status_code=500` → IS_TRANSIENT **True**.** So **the streaming route was turning a RETRYABLE failure into a FATAL one**, and — the inversion — the shape that WAS retried is the broken one: the tail's truncated transport raised `httpx.RemoteProtocolError`, outside the openai hierarchy, which Rudra retries by class name (`"remoteprotocol"`). The cleaner the wire shape, the more fatal the client's reading of it. Same trap `f17a281` caught for `PrefillCancelled` four commits earlier and left unfixed for the other two 5xx bridges. **CLASS C CONFIRMED AND MEASURED** (it was UNMEASURED and the row never mentioned it): the block after `_sse`'s `finally` — the leftover-content chunk, the tool-call chunk, the `Usage` construction, the final `finish_reason` chunk — had **no handler**, so a raise there served content chunks and then **nothing**: no error frame, no `[DONE]`, **curl exit 18**, plus one `ERROR: Exception in ASGI application` per request. Injected two ways, both at the real call sites: `tool_calls=[object()]` → pydantic refuses at `app.py:1700`; `prompt_tokens=None` + `include_usage` → `TypeError` at `:1708`. **CLASS D IS UNREACHABLE WITH A LISTENING CLIENT — established from the code, as the hypothesis predicted.** All SIX `put(None)` sites read: five put an `("error"|"dispatch_error"|"final", …)` item FIRST (`scheduler.py:294`, `:327` — **so a `stop()` with a request queued is class A, not D** — `:577`, `:594`, `engine.py:1501`), so the route reaches `raise payload` (`app.py:1501`/`:1504`) or `final`; the sixth, `scheduler.py:391`, is `_form` dropping a job whose token is already cancelled, and a QUEUED job's token is cancelled by exactly one thing, `_watch_disconnect` (`app.py:215`) — `engine.cancel_all()` iterates `_live_cancels`, set only at `generate`/`stream`/`run_batch` ENTRY, so a shutdown cannot reach a queued job; `request.is_disconnected()` (starlette 1.6.0, `requests.py:328-340`) is a non-blocking peek that sets its flag only on a real `http.disconnect`, so it cannot false-positive; and `EngineHandle.stream` always raises (`engine.py:1141`) or yields `("final", …)` (`:1170`). Measured for the record: class D is **indistinguishable from a healthy stream at both clients** (no exception, same chunk count), which is why it must stay unreachable. **THE FIX, two halves.** (1) The tail gets **its own bridge**, `app.py:1686-1775`: wrapped in `try / except Exception` → one `internal_error` frame then `[DONE]`. Deliberately NOT moved inside the main `try` — the `finally` owns `cancel.cancel()` and the row-ownership write and both must still run where they do; `Exception` only, because a `BaseException` there is `GeneratorExit`/`CancelledError` and yielding to a gone client is what the clause above refuses too. (2) **`_error_event(ex, kind, status=None)`** writes the status the NON-streaming route returns for the same exception into the MESSAGE TEXT — `QueueFull` → `(503)`, `except Exception` → `(500)`, the tail → `(500)` — because an SSE frame carries no status and openai coerces the body's `code` to a string. **The 400 bridge gets NO digits**: 400 is not retryable and `status_of` scans the prose for exactly the transient codes, so a transient-looking number on a permanent failure is the inverse bug; output byte-identical when `status` is omitted, pinned by a test. **MEASURED AFTER, same probe + same client stack:** all four arms **curl exit 0**, error frame + `[DONE]`, `openai.APIError` with `status_of` **500 / 503 / 500 / 500** → **IS_TRANSIENT True on every one**, content that preceded a tail failure still delivered, and **ZERO `Exception in ASGI application` lines** (was one per class-C request). **NOT FIXED, STATED:** a tail failure does **not** amend the row — the engine wrote it from its own `finally` (`engine.py:1226`) before the tail ran, recording the generation (which DID finish) as a success, so a tail failure lives on the WIRE and in the server log, never in `requests.jsonl`; documented in `documentation/server.md` §6.8 rather than papered over. Also: `status_of` substring-scans, so an exception whose own text contains a transient code can decide the status before our digits — every such code is transient so a 5xx frame still reads retryable, but a `ContextTooLong` saying "8500 tokens" would read 500 at the `invalid_request_error` bridge (pre-existing, Rudra-side, and that bridge is unreachable from the route, which refuses with a real 400 before responding). The durable client-side fix is still RUDRA's one line (`"apierror"` in `_TRANSIENT_NAME_HINTS`), already asked for in `HANDOFF-RUDRA-CONTEXT-2026-11-24.md` §24. **§8:** (1) **NO KNOB** — a wire shape is not a tunable and a server configurable to report a retryable failure as fatal would be worse than the bug; nothing in `vaayu/server/config.py`, nothing owed in `vaayu/server/README.md` (a configuration reference); (2) nothing to plumb — the change is inside `_sse` and `_error_event`, and `_sse`'s only production caller is the one POST route (`app.py:949`); (3) **reachable at N=1 on the streaming route, the server's only mode and its default (`DEFAULT_STREAM = True`)** — verified over a real socket, every arm running `_dispatch_loop → _run → _run_serial(members[0])`; (4) **nothing banked** — an N>1 member arrives as `("dispatch_error", ex)` and takes the same bridge by construction; untested on device only because `batched_generate` is not wired in. **Evidence:** floor re-established FOREGROUND first at `3f88f80` (code identical to `f17a281`, `git diff f17a281..HEAD -- tests/ vaayu/` EMPTY): **4662 passed, 94 skipped, 0 failed** in 395.27 s, collect-only **4756**. After: **4669 passed, 94 skipped, 0 failed** in 394.78 s, collect-only **4763** (= floor + 7), **6 of the 7 new tests FAILING before the fix** (the seventh is the guard pinning the no-status frame byte-identical); dense gate `DENSE_CKPT=/home/a/code/ai-ml/models/Llama-3.2-1B-Instruct` **8 passed in 6.56 s, ppl 11.90, `attn=flash_attention_2`**, which boots the real server app and so covers the edited file; the 70B dense arm, the fused-EXL3 gate and the prefix-bitwise gate **deliberately NOT run** — the diff touches the streaming route's error mapping only, no forward, no MoE path, no KV/prefix/staging infra. **LIMIT:** every wire number came from a FAKE engine raising a real exception at the real call site; no model was loaded for the wire arms. **FOUR LEDGER DEFECTS FOUND AND CORRECTED:** (i) the loop's exits were cited `:1480`/`:1505` — the only `break`s are **`:1484`** and **`:1507`**, and `:1480` is a comment line; (ii) the tail is `:1665-1719`, not `-1720`; (iii) **`DENSE_CKPT=models/Llama-3.2-1B-Instruct`, written RELATIVE in the closed `PREFILL-CANCEL-SERVES-500` row and in the floor section, cannot work — there is no `models/` under the repo, so transformers reads it as a Hub repo id and the gate ERRORS with `404 … huggingface.co/models/Llama-3.2-1B-Instruct/resolve/main/config.json`. Cost one run; the floor section now demands the ABSOLUTE path**; (iv) the enumeration's "FOUR classes" undercounts — there are **SIX** post-header bridges, because `QueueFull` (`:1564`) and the three prepare errors (`:1582`) are separate typed frames with different types and different correct client responses. Tests: `tests/test_server_app.py` (+7). Docs: `documentation/server.md` §6.8 + a troubleshooting row. Full pre-close text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-07"; detail: `docs/2026-12-07-MIDSTREAM-ERROR-SERVES-HTTP-200-RESULTS.md`; the gather it verified: `docs/2026-12-07-MIDSTREAM-ERROR-INPUTS.md`.

## [bug] RUDRA-RUN-TELEMETRY — two small holes found while reading `run-2026-11-24T03-22-54Z`; neither affects serving

**2026-12-03: the first bullet is FIXED (D6, shipped on branch `d6-ttft-nonstreaming`); the dense speculative gap the paragraphs below treat as a thing to decide was FIXED, not accepted (commit `c25960e`). The two paragraphs below are the gather's record of the OPEN state and are kept as written.**

**PRE-GATHERED INPUTS (read FIRST, 2026-12-02):** `docs/2026-12-02-D6-ttft-nonstreaming-INPUTS.md` — gathered on D5's close so D6 starts cold. It corrects the build doc, whose **every Vaayu-side line number has drifted** (D1/D4/D5 landed in between) and whose §4 mechanism is **wrong**: the non-streaming row dict (`engine.py:728`) has NO `ttft_s` key at all — the null comes from `_write_request_row`'s own default (`ttft_s=None`, `engine.py:476`, written at `:536`) because the non-streaming caller at `:830` omits the argument that the streaming caller at `:1058` passes. So the plumbing target is: observe a first-token time in `generate()` (`:702`) and pass `ttft_s=` at `:830`; no new row key, no signature change. **Both of the build doc's §5 caveats are RESOLVED by reading, in favour of shape (1):** (a) `cancel` is never None inside `generate()`/`stream()` (`:705`, `:852`), so the criteria at `:640` are installed unconditionally; (b) dense's speculative path and transformers both call the criteria AFTER the first token exists (`vaayu_base.py:7731` seeds it before the loop, checked at `:7769`; transformers 5.5.4 appends at `utils.py:2800`, checks at `:2804`), so the two paths report the SAME quantity and shape (2)'s rename is not needed on definitional grounds. **The hole is bigger than the row says:** a census of all 120 surviving `logs/run-*/requests.jsonl` (424 rows) found **141 null `ttft_s` = 33.3 %**, of which **128 are completed non-streaming requests** (122 `finish=length`, 6 `stop`) and only 11 are honest (`stream=true` errors that never reached a token); the 78-min run folder `run-2026-11-24T03-22-54Z` is **GONE from disk**, so the doc's 352-ptok row is a handoff quotation, not a file. **`run_batch` already populates it** (`:1171`, `:1215-1217`, written `:1322`), so this is one of two writers forgetting an argument, not a missing capability. **Task 7's docs target MOVED today:** `requests.jsonl` fields now live in `documentation/log_reference.md` (`ttft_s` at `:49`, `:142-145`, `:299`), not `documentation/server.md`. Fixture: `DEFAULT_STREAM` is GONE from `config_local.py` (md5 now `caae6ccf7fd13745458e96b3e3909b79`, the doc's is stale), so send an explicit `"stream": false` — and with `temperature: 0`, no `stop` and no `tools`, or `choose_speculative_target` drops dense off the speculative path (`stop_strings` is dropped regardless, `vaayu_base.py:1261`). Suite floor **4529 passed, 94 skipped, 0 failed** (370.97 s FOREGROUND, 2026-12-02); dense gate is **8** tests. Still UNVERIFIED: the hook's host cost (the one real risk, decides shape 1 vs 2), the cost laws themselves, and any on-device behaviour.

**BUILD DOC for the first bullet (self-contained):** `docs/superpowers/specs/2026-11-25-D6-ttft-nonstreaming-design.md` — **D6 of 8; must precede D7, which consumes it.** NOT a one-liner: only the streaming path has a first-token event (`engine.py:936-940`; the doc's `:855-859` has drifted); the non-streaming path runs generation to completion in a worker thread and only then builds its row (`generate` at `engine.py:702`, `thread.start()` `:780`, row written `:830`), so there is no observation point to read. The second bullet is RUDRA's and is SETTLED — the non-streaming call was the AGENTS.md summariser — `build_model("default", context.cfg, session_id=session_id)` at `src/rudra/loop/engine.py:1818`, OPEN-167 comment at `:1810`, **re-verified 2026-12-02 on Rudra's tree, still `main` `cba6fff`**; the handoff's `:1670-1700` has drifted — confirmed to the second in §12.2, not `probe.py`. Vaayu's own half of it (removing the `DEFAULT_STREAM=False` override) is a D1 task.

- [x] **CLOSED 2026-12-03 (D6, branch `d6-ttft-nonstreaming`, commits `9f32cde` code+tests, `958c46c` docs, `c25960e` speculative fix).** A non-streaming request (`stream: false`) logged `ttft_s: null`, so it dropped out of every prefill fit. **Mechanism:** the non-streaming row dict in `EngineHandle.generate` never had a `ttft_s` key; the null came from `_write_request_row`'s own `ttft_s=None` default, because `generate()`'s `finally` called it WITHOUT a `ttft_s=` argument while `stream()`'s caller passed one. `run_batch` already populated it, so this was one of two writers forgetting an argument, not a missing capability. **Fix:** a one-slot `FirstTokenClock` is stamped by `cancel_criteria(token, clock=...)` on its FIRST call, which is the stopping-criteria call the generation loop already makes per generated token (zero new per-token calls); it is plumbed through `build_generate_kwargs(..., first_token_clock=...)`, and `generate()` passes `ttft_s=(clock.t - started) if clock.t is not None else None`. **A second defect, found by the on-device run and FIXED, not accepted:** `speculative_generate` returned before its `while` loop when the seeded first token already ended the completion (`max_tokens=1` or an EOS first token), and that loop was its only criteria call, so a one-token dense completion logged null. One criteria call now runs for the seeded token before that early return (verdict deliberately unread); ids proven bit-identical (`torch.equal` against a `stopping_criteria=None` run, and equal at `max_new_tokens` 1/2/4/8). Dense reaches `speculative_generate` on a PLAIN server load, because `USE_PROMPT_LOOKUP="auto"` makes prompt lookup its own speculator and no drafter is needed; the earlier belief that this branch was unreachable without `DRAFTER_MODEL_PATH` was wrong. **Census before** (all 107 surviving `logs/run-*/requests.jsonl`, 424 rows): 141 null `ttft_s` = 33.3 %, of which 122 `stream=false finish=length` and 6 `stream=false finish=stop` were this bug (128 completed requests contributing nothing to any prefill fit); the other 13 are honest, 11 `stream=true finish=error` and 2 `stream=false finish=error`, and both of the latter carry `tokens: 0` (one CUDA-OOMed on `model.layers.29`, one was refused by `_assert_context_fits` in 0.0035 s). **Dense after** (`logs/run-2026-12-03T06-01-15Z`, Llama-3.2-1B, `speculative.active` true via prompt lookup): non-streaming 24-token `ttft_s` 0.2171 / `wall_s` 1.8716; streaming control 0.0249 / 0.2381; the 1-token non-streaming row 0.03065 / 0.04646, which was `null` / 0.0391 before `c25960e`. **MiniMax after** (`logs/run-2026-12-03T06-07-09Z`, MiniMax-M2.7 EXL3, module-list, `speculative.active` false so transformers' own loop ran): cold non-streaming ptok 3302 `ttft_s` 39.685 / `wall_s` 52.759 (`prefix_hit` false); same prompt again, FULL hit 3302/3302, 0.721 / 12.642; streaming control 0.830 / 12.759; a 30-token non-streaming row 38.359 / 53.856. All four non-null with `0 <= ttft_s <= wall_s`. One-point cost-law plausibility: predicted 12.8 + 3.6 + 6.70 ms x 3302 = 38.52 s against 39.685 s measured, +3.0 % (a plausibility check, NOT a validation of the law). **Hook price:** decode decomposed with the new field gives 0.5183 s/token on the HIT row and 0.5344 on the near-cold long row against the 0.504 s/token floor (+2.8 % / +6.0 %; the cold rows are expected to be the slow ones because per-request expert disk reads land in decode). A library-mode micro-benchmark puts the added cost at +6.65 ns/call (agent) and +1.33 ns/call (controller's independent re-run), about 1e-8 of a token's budget: the anti-goal "no measurable decode cost" is CLEARED. **Why the old rows cannot be re-priced:** the pre-D1 same-size non-streaming rows (`logs/run-2026-11-24T12-59-09Z`, wall 17.19 / 17.17 s, `decode_tok_s` 1.338 / 1.340) carry `ttft_s: null`, so their wall is UNDECOMPOSABLE into prefill + decode; if their decode matched today's 0.5183 s/token their implied TTFT would be 5.28 s, and they were only PARTIAL hits (3281 of 3301). The delta against today therefore sits in TTFT and those rows cannot settle it, which is the argument for this feature arriving as evidence for itself. **CLAUDE.md §8:** (1) NO KNOB, telemetry correctness not policy (stated, not assumed); (2) plumbed at `generate()`'s `_write_request_row` call via `build_generate_kwargs`; (3) reachable at N=1, the server's only mode, for any `stream: false` request, on both model classes and both generate callables; (4) nothing banked, and `run_batch` already populated the field so N>1 was never missing it. **Docs:** `documentation/log_reference.md` defines the quantity and names BOTH stamp points (non-streaming stamps in the generation thread at the token; streaming stamps when the first chunk reaches the consumer loop, after detokenization and a queue hop, so a streaming `ttft_s` runs slightly later) plus the remaining null conditions. **Tests:** `tests/test_reqlog_engine.py` (non-streaming row populated; a raising request keeps a null; a cancelled request still records), `tests/test_cancellation.py` (the clock stamps once; no-clock behaviour unchanged), `tests/test_speculative_prefix_reuse.py::test_a_one_token_speculative_completion_still_stamps_the_first_token_clock`. **Gates, 2026-12-03, FOREGROUND:** full suite `4535 passed, 94 skipped, 25 warnings in 375.53s (0:06:15)` (floor 4535/94/0 failed); dense gate `8 passed` on Llama-3.2-1B (ppl 11.90, 6.35 s) and `8 passed` on Llama-3.3-70B-exl3 (ppl 8.87, 171.26 s); fused-EXL3 gate `3 passed` on Qwen3.6-35B-A3B-EXL3 (ppl 5.98, 24.35 s). **Open minor, carried forward:** a raise AFTER the stamp but before the return (e.g. inside `_persist_and_store`) can now yield `tokens: 0` with a non-null `ttft_s` on the one-token path; a token genuinely existed and the n>1 loop path already behaved this way, so it is consistent rather than synthesis. Recorded, not fixed.
- [bug] **ACCEPTED, not fixed (D6 review, 2026-12-03):** a raise AFTER the first-token stamp but before the return (e.g. inside `_persist_and_store`) can leave a `stream: false` row with `tokens: 0` and a non-null `ttft_s`. A token genuinely existed, so this is consistent with the n>1 loop path and is not a synthesized TTFT. Lives in `EngineHandle.generate`'s `finally` (`ttft_s=` from `FirstTokenClock`, stamped by `cancel_criteria`) in `vaayu/server/engine.py`; documented in `documentation/log_reference.md`'s `ttft_s` paragraph. Re-open only if a consumer needs `tokens` and `ttft_s` to agree.
- [ ] Rudra still has at least one **non-streaming** call path (the row above). `rudra-perceived-death-stream-false`
      says that was to be fixed Rudra-side; it is not fixed on every path. Vaayu side: nothing to do but
      record it — a `stream:false` request is wire-silent for its whole wall time by construction
      (87.9 s here), and heartbeats cannot help it. Hand back to Rudra.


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

## [x] CACHED-TOKENS — Closed 2026-12-02. Standard OpenAI field `usage.prompt_tokens_details.cached_tokens` is on the wire on BOTH response paths: `cached_tokens = max(0, min(matched_after - matched_before, prompt_tokens - 1))` (`engine.py:162`, `cached_prompt_tokens`). The `- 1` is load-bearing (`_adopt_prefix_hit`, `vaayu_base.py:7505-7507` always re-runs the last prompt token), so the wire value EQUALS `requests.jsonl` `prefix_match_tokens` on a partial match and is exactly 1 LOWER on a full match. On a one-length cache (recurrent / gated-delta models) that EQUAL can be 1 too high: bug row `CACHED-TOKENS-ONE-LENGTH-OVERREPORT`. MiniMax-M2.7 EXL3 on device: non-streaming MISS 0/4001, HIT 3997/4034; streaming MISS 23/4001 (shared template header), HIT 3997/4034; `prefix_match_tokens` 0, 3997, 23, 3997 all EQUAL the wire value; `prompt_tokens - cached_tokens` = 4001, 37, 3978, 37 agrees with the engine's logged new-position counts, but that is NOT independent corroboration: the log line's count is itself `input_ids.shape[1] - match_len` (`vaayu_base.py:7352-7354`, `:7704-7706`), computed from the same `match_len` the wire value is clamped from, so the equality holds by construction and only confirms the clamp is applied consistently; the independent oracle, `kv.get_seq_length()` after `_adopt_prefix_hit`, was not used (it would have caught `CACHED-TOKENS-ONE-LENGTH-OVERREPORT`); `test_prefix_hit_bitwise_gate.py` 3 passed (ids unmoved). DENSE (`test_dense_gate.py` 8 passed on Llama-3.2-1B 7.14 s and Llama-3.3-70B-exl3 170.58 s): exact replay = FULL match, prompt 50 / cached 49 on both (clamp proven on device), cold turn cached 0 with the block PRESENT, partial HIT 57/74 (1B) and 58/74 (70B); a dense HIT does not report 0, so no `prefix-cache-dense-reach` bug. **CLAUDE.md §8:** (1) NO KNOB, standard wire field, always on; (2) plumbed through both builders (`app.py:981` non-streaming, `:1407` streaming, which needs `stream_options.include_usage`, and Rudra sends `stream_usage=True`); (3) reachable at N=1, the server's only mode (every batch of one runs `_run_serial`, `scheduler.py:498-502`, at any `MAX_BATCH_SIZE`); (4) NOT reachable in a genuine multi-member batch: the counter is process-wide, so the batched producer reports nothing and the block is ABSENT rather than wrong; unblock = per-stream prefix counters, which do not exist. A real cold `cached_tokens: 0` IS sent. Rudra: `new_positions = prompt_tokens - cached_tokens`, `langchain_openai` 1.4.2 maps it to `usage_metadata.input_token_details.cache_read` (zero parsing); handoff §21. Unblocks R5 then R3 evidence (42 % of prompt positions in the 78-min run were re-prefill, 113,911 of 269,083). No token-count endpoint, no `new_positions` field (both sides declined). Full text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-02".

## [x] SAFE-WINDOW-ADVERT — Closed 2026-12-02. The server advertises `safe_prefix_chain` on BOTH `/health` (`safe_prefix_chain.tokens`) and `/v1/models` (`data[0].safe_prefix_chain.tokens`): the longest pooled CHAIN, in TOKENS, that the prefix pool can hold across `PREFIX_SESSIONS` concurrent sessions. **The unit is a CHAIN, not a window**: the client either compacts directly when its chain reaches `min(tokens, 27,800)`, or, if it keeps deriving a trigger from `window x 0.85`, sets `window = min(tokens / 0.85, 27,800)` so that fraction lands ON the advertised chain — the 27,800 in both is D2's independent cold clamp, below. Either way neither machine holds the other's constant; that was the central design decision. Derivation: `tokens = min(max_seq_len, pool_budget / PREFIX_SESSIONS / packed bytes per token)`, where packed bytes/token = `pooled_kv_bytes_per_token()` x a packing ratio that is ANALYTIC from the packer's layout (`packed_bytes_per_element`, `vaayu/kv_compress.py:73`) and refined by the pool's MEASURED bytes/token once an entry exists (`PrefixCacheStore.measured_bytes_per_token`, `vaayu/prefix_cache.py:273`; measured is trusted ONLY on a compressed pool, because on an uncompressed cache `pooled_kv_bytes_per_token()` is exact per token by construction, whereas the measured figure folds in fixed per-entry overhead that a short pool misweights; NOT because of ring-buffer capacity: `store()` calls `cache.to_cpu()`, which compacts to the used length, and the pooled `_Entry.nbytes/used` measured 1.0000x at 0/1/5/30 decode appends while the live cache read 1.0000/1.9802/1.9048/1.5385x). **Measured on device, MiniMax-M2.7 EXL3, 2026-12-02, one boot:** cold `tokens` 24,468 / warm **24,476**, both `binding_constraint: prefix_pool_capacity`; `packing_ratio` 0.60546875 analytic -> 0.6052707194333996 measured, agreeing to **0.033 %** (so the open 0.61-vs-0.55 question is settled: ~0.605, and the 0.55 in the old row did not reproduce); `pool_budget_bytes` 11,286,630,400 (log: `cross-turn prefix cache ENABLED: 11.29 GB budget (free RAM 15.04 GB - 3.76 GB reserve)`); `pooled_kv_bytes_per_token` 253,952.0; `prefix_sessions` 3; `compress_bits` 9; `max_seq_len` 32,768; `tokens` moved only 8 across the analytic->measured flip; no over-capacity warning, no `VramPlanError`. **That 24,476 is ONE SAMPLE of a budget derived from free RAM at load, and must NEVER be hard-coded**: it is `min(32,768, 11,286,630,400 / 3 / (253,952.0 x 0.6052707))`, and the pool budget moves with free RAM every boot. A constant pinned at design time would have been wrong on this very boot: the design doc's own arithmetic predicted ~27,792 from an assumed 12.82 GB budget, and the live budget was 11.29 GB. 24,476 sat 100 tokens BELOW Rudra's hand-written interim threshold of `max_seq_len x 0.75` = 24,576, so their interim was slightly too high on this boot (one-sample observation; do not generalise). **CAVEAT:** the measured ratio came from a single entry of 3,018 token ids (prompt 3,002 plus completion, which the reported ratio 0.6052707194333996 fixes exactly), and `measured_bytes_per_token` carries fixed per-layer overhead, so a larger or multi-session pool could shift it slightly. It is BOUNDED, with a known direction: `measured = ((N-1)*analytic + chan)/N`, so it approaches the analytic figure from below as entries lengthen and can never exceed `analytic + chan/N` (about 0.0005 % here). **D2's 27,800-token cold-first-request clamp (handoff §19.1) is UNCHANGED and INDEPENDENT: apply the LOWER of the two.** On this boot the pool binds first, but a larger pool budget can push the advertised chain past 27,800 (up to the 32,768 window), and then the cold clamp binds on a first request. `binding_constraint` has six values: `prefix_pool_capacity`, `max_seq_len`, `prefix_pool_below_one_session`, `prefix_cache_disabled`, `pooled_kv_cost_unknown`, `underived`. Under `pooled_kv_cost_unknown` and `underived` the reported `tokens` is NOT a derived bound but the hard window ("no advice available"); under `prefix_cache_disabled` and `prefix_pool_below_one_session` the window IS the correct answer. `ratio_source` has three values: `analytic`, `measured`, `analytic_unpacked` (ratio uncomputable -> 1.0, the uncompressed worst case). `derived_from` always carries the same keys, None where unknown. **CLAUDE.md §8:** (1) NO KNOB, derived like `max_seq_len`'s own advertisement and computed per GET so it cannot go stale (stated, not assumed); (2) plumbed at both sites, `vaayu/server/app.py:770` (`/health`) and `:824` (`/v1/models`), helper `safe_prefix_chain_payload` at `:499`; (3) reachable at N=1, the server's only mode: two plain GETs, no engine path, no batch dependence; (4) nothing banked. **Evidence:** full suite 4527 passed, 94 skipped, 0 failed in 379.32 s; dense gate `DENSE_CKPT=` Llama-3.2-1B-Instruct 8 passed in 7.27 s, ppl 11.90, and Llama-3.3-70B-exl3-4.5bpw 8 passed in 171.33 s, ppl 8.87 (the gate has 8 tests now; the 6 in older rows is stale; the 70B wall time is longer than the earlier 93.20 s because the gate grew from 6 tests to 8; the 8-test gate ran 170.58 s on 2026-12-02 (`[x] CACHED-TOKENS` row), so 171.33 s is +0.44 % against the current gate's own recent figure, not a regression); the fused-EXL3 gate was NOT run (nothing here touches the fused-EXL3 forward). Handoff §22 WRITTEN in `HANDOFF-RUDRA-CONTEXT-2026-11-24.md` and awaits Rudra. Docs: `documentation/server.md`, `vaayu/server/README.md`. Tests: `tests/test_safe_prefix_chain_advert.py`. Full pre-close text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-02".

## [bug] SAFE-PREFIX-CHAIN-UNCOMPRESSED-OPTIMISTIC — on a pool where `_build_prefix_store` drops compression (recurrent / one-length / windowed caches), the `safe_prefix_chain` advert may EXCEED what the pool can hold; UNMEASURED. **Found 2026-12-02 by the D5 final whole-branch review; filed, not fixed.**
`safe_prefix_chain_payload` (`vaayu/server/app.py`) trusts `measured_bytes_per_token()` only on a compressed pool, so on an uncompressed pool it uses `pooled_kv_bytes_per_token()` alone. But a pooled entry's `resident_bytes()` ALSO charges the recurrent/conv state (`vaayu/vaayu_base.py:2240-2241`), which `pooled_kv_bytes_per_token()` does NOT, and compression is dropped exactly on the recurrent models, so the analytic path omits a real fixed per-entry cost (three entries' worth at `PREFIX_SESSIONS=3`). Direction: OPTIMISTIC (advert above true capacity). Size: unknown, there is no on-device coverage of the uncompressed advert path. The guard's old rationale (ring-buffer capacity inflating `nbytes`) was FALSE and is replaced; this gap is the real one it uncovered. Would settle it: an on-device run on a model where compression is dropped (e.g. Qwen3.6-35B via `FUSED_EXL3_CKPT`), comparing the advertised `tokens` to the pool's actual capacity (`PrefixCacheStore` stats after filling `PREFIX_SESSIONS` entries).

## [x] ELASTIC-TIER-MINIMAX — **CLOSED 2026-12-07, REFUTED on its own stated axis. D8 of 8 is DONE; the Rudra handoff build-out has no unblocked feature left (D7 waits on Rudra's R1).** The row existed to stop an **admission ratchet** (claimed pre-D2: tier 3.21 -> 2.81 GB over 42 requests, cached layers 45 -> 39 of 62) — not decode, which is SETTLED twice (H2D 31.5 % of a token, ceiling ~12 %; flash's 2.4x bigger tier moved `gb_tok` 0.08 %). **That ratchet does not happen on `main`: 28 consecutive requests with `max_tokens` OMITTED produced ZERO `capped its budget` events, and the expert VRAM tier sat at its planned budget on all 27 logged `tier re-base` lines — `budget 2951 -> 2951 MiB (planned 2953 MiB)`, first to last.** The constant −2 MiB is the decode-graph pool charged to the tier **by design** (`decode_graphs.py:821`, logged `pool 0.00 GB charged to the expert VRAM tier`; refunded only on disable, `:872`) — not a leak. **D2's per-request re-base (`vaayu_base.py:6219`) is what closed the ratchet**, and the only cap event anywhere in `logs/` is pre-D2 (`2026-11-24T10:52:51`, `3.17 -> 3.11 GB`; the log behind the 42-request figure, `run-2026-11-24T03-22-54Z`, is GONE from disk — that number was never re-verifiable). **The tier was full and working, so zero caps is not an empty-tier artifact:** `expert_vram_hit_rate` **0.196-0.452, mean 0.293** (arm 1), 0.279-0.292 (arm 2), `expert_ram_hit_rate` 0.186-0.298, `gb_per_token` 8.6-16.0, peak process VRAM 7.22-9.30 GB / **13.89 GB**. **Run:** one boot at `main` `0485b88`, `config_local.py` untouched (md5 `caae6ccf…` before AND after), MiniMax-M2.7 EXL3 / `flash_attention_2` / `MAX_SEQ_LEN=32768`; load tier **3.1 GB (~348 experts) restricted to the first 43/62 layers**, `5.06 GiB of the reserve stays unlent`. Arm 1 = 25 x ~1,501 tokens uncapped (server `cap` 31,266-31,267, so **32,768 admitted every time**), TTFT 24.6-26.9 s; arm 2 = 3 x 21,552 tokens uncapped (`cap` 11,216), TTFT 160.5 / 161.0 s; all cancelled after 8 content chunks (`finish: cancelled`, `cancel_reason: stream_closed`, 10-21 tokens). 27 of 28 rows logged — `d8c-l02` finished on the client (167.6 s) but was not flushed before teardown. The ONLY thing that zeroed the tier was the prefix-restore admission, refunded in the same millisecond (`need 8413 MiB … tier budget 2951 -> 0`, then `tier refund: 0 -> 2951`) — D2 working. **WHY THE PRIZE WAS NOT THERE EITHER (the mechanism, from the capped run `run-2026-11-27T11-32-46Z`): the elastic tier's premise is INVERTED on this model.** At 1,500-token prompts driver-free at the prefill->decode boundary is 3,084-8,562 MiB and the tier keeps its **full planned 2,703 MiB**; at 21,550 tokens driver-free is ~1.2 GB and the re-base cuts it to 989-1,057 MiB (**−63 %**). So the requests whose reserve is idle **already get the whole tier**, and the slow requests have **nothing to lend** — and `5.06 GiB` is an accounting figure, not a deliverable one: measured driver-free on a short request was **3.34 GB**, so a realisable lend is ~3.1 GB, inside the settled decode bound. **The decode-graph blocker is therefore never reached, which also means D2 KEEPS ITS SEAT** — an `ElasticTier` disables `_rebase_expert_tier` for every request (`vaayu_base.py:6238-6242`), i.e. it would have traded a released cold-OOM guard (R1) for a prize now measured at zero. **LIMIT, stated not hidden:** every request was cancelled after 10-21 tokens, so this proves *no ratchet under uncapped admission with SHORT generations, tier full*. **RE-OPEN CONDITION:** a run of FULL-LENGTH generations (no cancel, ~70 min GPU at 15 requests) showing a surviving cap — `_old` below `planned − pool charge` and falling. **§8:** no code changed, so no knob, nothing plumbed, nothing banked; the suite floor was deliberately NOT re-established (the rule binds before changing CODE) and the live floor is `4651 passed, 94 skipped, 0 failed` (collect-only 4745) at `726c74b` (corrected 2026-12-07 — this verdict first cited 4617 at `6e8b798`, which `726c74b` descends from). **SETTLED — DO NOT RE-OPEN:** *"enable the elastic expert tier on MiniMax to stop the admission ratchet"* — killed by **0 cap events over 27 uncapped requests at a 29 % tier hit rate**. **FOR RUDRA (answers the deferred §11.4/Q8-4):** on `main` an uncapped request costs the expert VRAM tier **nothing measurable**, so **R6 drops from requirement to nicety** for tier-stability reasons (it keeps its other justification: a cap is what leaves window for the reply, bounding `cap` at 31,266 rather than the client's intent). Vaayu need not advertise a recommended `max_tokens` ceiling to protect the tier. Evidence: `docs/2026-12-07-D8-C-ratchet-remeasure-RESULTS.md`, `logs/run-2026-12-07T05-53-38Z/`, probe + raw JSON in `docs/superpowers/specs/2026-12-07-D8-C-artifacts/`.

Full pre-close text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-07".

## [x] OOMD-KILL — Vaayu SIGKILLed mid-session by systemd-oomd; shipped as a systemd service — **CLOSED 2026-12-04, all five items verified.** Verdict: the service holds. Under ~16 min of three-session MiniMax load the unit hit its own `MemoryMax=28G` and was cgroup-OOM-killed (`CONSTRAINT_MEMCG`, `oom_memcg=/system.slice/vaayu.service`, `status=9/KILL`, anon 16.75 GiB + pinned shmem 10.12 GiB = 26.95 GiB of 28 GiB), **`systemd-oomd` killed nothing, no `user.slice` process died, and `Restart=always` was serving again 12 s later.** The remaining over-commit is `SVC-REGRESSION` Bug 2's, not this row's. Full text moves to `todo-backlog.md`

Full text: `todo-backlog.md`, "ARCHIVE — rows closed 2026-12-04".

## [~] SVC-REGRESSION — the OOMD-KILL systemd service cured oomd and introduced TWO new bugs — Bug 1 FIXED + VERIFIED ON-DEVICE 2026-11-02 (both arms); Bug 2 stop-ruled, unbuilt, waiting on a sustained run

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
**Live note, not a task — no longer blocks `OOMD-KILL` item 3** — that block was "a server in a boot loop cannot be profiled", and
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

**SERVER SIDE PASSES, MEASURED ON DEVICE 2026-12-04** under `vaayu.service` on MiniMax
(`logs/run-2026-12-04T08-38-15Z`, results `docs/2026-12-04-sustained-run-RESULTS.md`). The request that preceded
the cgroup OOM kill: `prompt_tokens` **27,725**, `ttft_s` **159.6**, `wire.heartbeats_sent` **15**,
`wire.max_silence_s` **10.079** at `max_silence_at_s` 150.08, `chunks_sent` 17. **Without this fix that client
sees 159 s of unbroken silence; with it the worst gap is 10.08 s**, under `SSE_KEEPALIVE_S=10`. Shorter turns
showed 2-3 heartbeats per 30 s turn on the same cadence; a 43-token probe showed one heartbeat at exactly
+10.000 s bridging a 10.43 s prefill. No `abandoned_queued` on any row. Floor green (`4617 passed, 94 skipped,
0 failed` at `main` `6e8b798`).
**A DEFECT IN THIS ROW'S OWN CRITERION, found by the run:** it demands keepalive `comments_sent = 0`, but every
row reads `comments_sent: 1` — and that one comment is `: vaayu queue position 0` at t=0.028 s, a queue-position
notice, **NOT** a keepalive. A literal `== 0` check FAILS a passing run. Restate as: the keepalive is a DATA
chunk (`heartbeats_sent > 0`) and no keepalive is emitted as a comment.
**STILL OPEN (needs Rudra, which was down 2026-12-04):** that Rudra's own client accepts an empty-content DATA
chunk instead of abandoning — a local `urllib` client proves the server emits them, not that Rudra honours them.
Plus ids identical to a pre-fix run. **Runs inside the single sustained run of `docs/2026-12-04-ONE-RUN-RUNBOOK.md` — no separate
boot needed.** NOTE for reading the result: `heartbeats_sent`/`comments_sent` are **NESTED under `wire`**, and
`wire` is `null` on a non-streaming row, so a top-level grep reads nothing; the sheet carries the correct reader. Rudra-side (in the handoff): serialize to concurrency 1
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
