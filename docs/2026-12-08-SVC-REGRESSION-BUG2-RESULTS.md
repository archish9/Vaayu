# SVC-REGRESSION Bug 2 — elastic host-RAM prefix pool: RESULTS (2026-12-08)

Branch `feat/host-ram-elastic-prefix-pool`. Off-device half CLOSED; on-device acceptance HANDED BACK to the user.
Commits: `0944d89` (pool resident bytes in telemetry), `7894a37`+`6c264b7` (`set_budget`), `a82b5a5` (ledger tidy),
`1523b44`+`97b0de4` (`store()` evicts before its host copy), `62f89fc`+`60b4852` (`_rebudget_prefix_pool`),
`24fef79` (server hook), `00b03e2` (sixth basis site: pinned expert buffer pool).

## What the fix is (four parts)
1. `PrefixCacheStore.set_budget(new, *, evict_to, protect)` with its own `cap_evictions` counter and one-shot latch,
   kept separate from the capacity ones.
2. `store()` restructured: predict entry size -> make room -> host copy -> insert (it used to copy first).
3. `_rebudget_prefix_pool()`: re-reads a live basis, adds the pool's own resident bytes back, and cuts for the incoming
   request only when a cgroup cap binds.
4. The hook at `BatchScheduler._run`.

## The row's stated cause did not survive its own evidence log
Row said the basis "was consulted ONCE, AT LOAD, when cap - unreclaimable was looser than host-free, so it returned
the host value". Against `logs/run-2026-12-04T08-38-15Z`: `effective_available_bytes()` never memoizes; the basis
EQUALLED host-free at 16.58 GB because that cgroup held nearly everything resident; the slab arena was already resident
before the pool sized (avail 26.09 -> 16.59 across it), so there was no double-spend. The real cause is the standing
pool authorisation plus each request's own transient, against a cap that binds later.

## Six corrections to the record
1. Pool held ~9.3 GB at the kill, not the full 12.82 GB authorisation (248 KiB/token at 0.61x packing over three
   ~20k-token entries, from `config_local.py`). The inputs doc's "only PARTLY full" was right.
2. At the fatal store the pool held THREE entries (load-a, load-b, load-c all show `RESTORE DECLINED` with
   `match_len > 0`, so `lookup()` found all three). Task 3's eviction floor therefore did not bind in the measured case.
3. The row's "`shmem-rss` 10.12 GiB IS the pinned expert arena, ~1.75 GB above its own 9.12 GB budget" is WRONG.
   Load-time pinned, from the log: arena 9.34 GB + A/B staging `buf=0` 2048 MB + `buf=1` 32 MB + expert buffer pool
   68 MB = 11.49 GB, against shmem 10.87 GB at the kill. Over-explained by load-time allocations; the arena did not grow.
4. The persister pool is 8 buffers, not "~1": `_EXPERT_POOL_N = 8`; `max(0.5, 26.7-27.0) = 0.5` GB ->
   `int(0.5*1024/8.5) = 60` -> `min(8, 60) = 8`; the kill run's line reads `n=8 ... total=67.8MB (avail=26.7GB)`.
   Same on the effective basis. Nothing changes on this box because the 0.5 GB floor dominates (`00b03e2` is correctness
   for a bigger capped box).
5. The four pre-existing cgroup test files are 21 tests, not "20/20".
6. The basis call costs 61 us median on the full capped path and 101 us live on this box (min/max 60-138 us over 300
   calls). Once per request against 20-160 s requests is free: measured, not assumed.

## Measured verification (2026-12-08, this branch)
- Full suite: `4814 passed, 94 skipped, 25 warnings in 391.74s (0:06:31)`; collect-only `4908 tests collected`.
- `md5sum vaayu/server/config_local.py` = `caae6ccf7fd13745458e96b3e3909b79` (unchanged).
- Six cgroup/basis files (incl. `tests/test_rebudget_prefix_pool.py`): `49 passed in 4.03s`.
- Dense gate, Llama-3.2-1B: `8 passed in 6.45s`, perplexity=11.90, flash_attention_2.
- Dense gate, Llama-3.3-70B-exl3 4.5bpw: `8 passed in 176.55s`, perplexity=8.87, flash_attention_2.
  Both ppl figures equal the standing values (one draw each, sd 0.5-0.7 pp).

## CLAUDE.md answers
- **§8 knobs: all three "no knob".** (a) re-check cadence: once per request at the single gate, nothing to tune;
  (b) pool floor: structural, >= 1 entry, already documented as degraded-but-working; (c) the cut: derived from the
  incoming prompt and the pool's own measured rate.
- **Plumbed and reachable:** hook in `BatchScheduler._run`, the live one-at-a-time gate every served request passes
  (`EngineHandle.slot()` has no production caller). **SHIPPED as of `24fef79`**; everything before it was banked and said so.
- **§9: no Rust, no PyPI.** Nothing touched in `vaayu_rust`.

## Limits, stated plainly
- **N>1:** two concurrent stores could each make room and then both copy, peaking at `budget + 2 x incoming`.
  Unreachable today (`batched_generate` deliberately not wired in); named so it is not re-discovered as a new bug.
- **The cut's rate is the pool's, not the transient's.** It prices the request's own pooled entry. The ~3.4 GB of
  transient at the kill (27.85 GB peak vs ~24.4 GB standing) is not attributed line by line; if the handed-back run
  still comes close to the cap, the reserve itself is the next lever.
- **Prediction error is bounded by ONE fixed per-entry term**, `F * (len/mean_len - 1)`, F measured at 33,423,360 B
  (= 1,632 tokens of KV) on Qwen3.6-35B. Does not scale with context; under-predicts only for a shorter-than-average entry.
- **On an uncapped box a falling basis still lowers the standing budget**, and `set_budget` holds the pool at its
  budget, so a large enough fall evicts there too. Deliberate: a falling `psutil` `available` is real foreign demand
  (it already counts reclaimable page cache as available). The binding check stops the per-request CUT firing on noise.
- **Empty pool + recurrent model:** the first cut under-prices by one fixed term (~33 MB), once, self-correcting as
  soon as the pool holds tokens.

## Gate-name correction
`tests/test_multiturn.py` does not exist and is not the pool's gate. It lived at the REPO ROOT, was made to assert in
`fe8553c`, and was deleted in `5affe1b`; only a stale root `__pycache__` entry survives. Live off-device pool gates:
`tests/test_prefix_cache.py`, `tests/test_prefix_cache_capacity_warning.py`, `tests/test_prefix_cache_budget.py`,
`tests/test_prefix_floor_warning.py`, `tests/test_prefix_restore_on_abort.py`.

## On-device acceptance (handed back, user-driven)
One sustained three-session MiniMax run under `vaayu.service` with `docs/2026-12-04-sustained-load-driver.py`
UNCHANGED (divergent per-session heads, no growth cap `120+40*len(convo[s])`; it reached 27,725 tokens and killed at
turn 23 in ~16 min, so the 2026-12-04 run IS the pre-fix control). PASS = `memory.events` `oom_kill` delta 0 and
`memory.current` clear of `MemoryMax`; a 130 s token is a PASS. The run must also settle: (a) the lever stop rule
(`resident_bytes()` minus one full-length entry; derived ~6.2 GB; under ~2 GB = pool not a sufficient consumer, row
re-decides); (b) the frozen-`gc` check (gc is frozen after load; an evicted entry still reachable from an exception
traceback is cyclic garbage; a shrink must lower RSS by roughly what `cap_evict` reports, else file a finding).
Deferred separately: ids identical to a pre-`801dcd0` run (needs a second MiniMax boot; weak bar, since eviction
changes WHICH prefix is reused, not the arithmetic).
