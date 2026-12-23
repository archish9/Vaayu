"""KV spill planning math: pins, VRAM reserve and default context window.

PURE, like vaayu/vram_plan.py: no torch model, no CUDA, no I/O. Every geometry
figure arrives as an argument derived from the checkpoint (CLAUDE.md §5); the
literals below are tuning constants of the spill I/O engine.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

from vaayu.vram_plan import VramShape, predict_peak_vram

READER_THREADS = 2    # NVMe delivery plateaus at about 2 concurrent readers
READ_WINDOW = 4       # layer regions held in the host read ring
N_LANDING = 2         # GPU landing buffers
WRITE_SLOTS = 4       # host write slots
IO_ALIGN = 4096       # O_DIRECT alignment (hardware/filesystem)

REASON_ALL_PINNED = "every transformer layer is pinned (nothing streams)"
REASON_NO_WINDOW_GAIN = ("spill would not enlarge the default window "
                         "({derived} <= {today})")
REASON_NO_PIN_GAIN = "spill would not pin more layers than today ({n} pinned either way)"


def flush_granularity(row_bytes: Sequence[int]) -> int:
    """Smallest number of positions G with G * rb a multiple of IO_ALIGN for
    every row size rb."""
    return math.lcm(*(IO_ALIGN // math.gcd(int(rb), IO_ALIGN) for rb in row_bytes))


def tail_capacity(granularity: int, tail_keep: int) -> int:
    """Positions of one spilled layer's resident tail."""
    return tail_keep + 2 * granularity


@dataclass(frozen=True)
class SpillPlan:
    """The spill-side VRAM/RAM/disk arithmetic of one load. `n_pinned` counts the
    transformer layers whose weights AND KV stay resident."""
    shape: VramShape                # the uncapped load shape
    max_seq_len: int
    cap_positions: int              # planned_cap_ceiling: max_seq_len + draft + 1
    kv_layer_bytes_per_token: int
    n_kv_layers: int
    pool_bytes: int                 # load free VRAM minus layer slack
    floor_bytes: int
    chunk: int
    granularity: int
    tail_positions: int

    @property
    def region_positions(self) -> int:
        """cap_positions rounded up to the flush granularity: the size of one
        layer's file region, and so of a landing buffer or read-ring slot."""
        return -(-self.cap_positions // self.granularity) * self.granularity

    def staging_bytes(self, n_pinned: int) -> int:
        """VRAM for the landing buffers and the spilled layers' tails."""
        if n_pinned >= self.n_kv_layers:
            return 0
        kvL = self.kv_layer_bytes_per_token
        return (N_LANDING * self.region_positions * kvL
                + (self.n_kv_layers - n_pinned) * self.tail_positions * kvL)

    def _pinned_kv_bytes(self, n_pinned: int) -> int:
        return n_pinned * self.cap_positions * self.kv_layer_bytes_per_token

    def _growth_transient_bytes(self, n_pinned: int) -> int:
        """ONE resident ring's growth transient: while a ring grows, its old
        buffer lives beside the new one, and the old one can hold up to a full
        window of one layer. Priced INSIDE the KV cap, not in staging (staging
        is subtracted from the cap). Spec §6.2: the reserve holds pinned KV +
        transients + staging; §6.3: the spill decision counts capacity
        including the growth transient (SpillKVCache's controller does). It is
        charged on top of the logits transient rather than assumed to hide
        under it: on some geometry kvL x cap_positions need not be the smaller
        of the two. 0 when every layer is pinned (spill is OFF then)."""
        if n_pinned >= self.n_kv_layers:
            return 0
        return self.cap_positions * self.kv_layer_bytes_per_token

    def _resident_kv_floor(self, n_pinned: int) -> int:
        """The least resident KV the cap must allow: the pinned layers at full
        window plus one ring-growth transient."""
        return self._pinned_kv_bytes(n_pinned) + self._growth_transient_bytes(n_pinned)

    def reserve_for(self, n_pinned: int) -> int:
        """VRAM to keep free of weights when `n_pinned` layers' KV is resident."""
        # max(1, ...): a cap of 0 means UNCAPPED to VramShape; one byte means
        # "no resident KV".
        capped = replace(self.shape,
                         kv_vram_cap_bytes=max(1, self._resident_kv_floor(n_pinned)),
                         spill_staging_bytes=self.staging_bytes(n_pinned))
        return max(self.floor_bytes,
                   predict_peak_vram(capped, self.max_seq_len,
                                     cap_ceiling=self.cap_positions))

    def weights_room(self, n_pinned: int) -> int:
        return self.pool_bytes - self.reserve_for(n_pinned)

    def kv_vram_cap(self, n_pinned: int) -> int:
        """Resident KV bytes the reserve has room for: at least the pinned
        layers at full window plus one ring-growth transient, plus whatever
        the floor leaves over."""
        s = self.shape
        transient = predict_peak_vram(
            replace(s, kv_per_token=0, kv_constant_bytes=0),
            self.max_seq_len) / s.alloc_factor
        cap = int(self.reserve_for(n_pinned) / s.alloc_factor - transient
                  - self.staging_bytes(n_pinned))
        if n_pinned < self.n_kv_layers:
            # The closed form can land below the pinned bytes plus transient:
            # by rounding, or when a short last chunk has a smaller logits
            # transient than the max. Clamping up is safe because reserve_for
            # already priced every prefill chunk with resident KV
            # min(full_i, pinned bytes + transient). At least 1, since 0 means
            # uncapped.
            cap = max(cap, 1, self._resident_kv_floor(n_pinned))
        return cap

    def capped_shape(self, n_pinned: int) -> VramShape:
        """The load shape with spill ON: capped KV, staging, no KV doubling."""
        return replace(self.shape,
                       kv_vram_cap_bytes=self.kv_vram_cap(n_pinned),
                       spill_staging_bytes=self.staging_bytes(n_pinned),
                       kv_capacity_buckets=False)

    def host_ring_bytes(self) -> int:
        """Host RAM for the read ring and the write slots."""
        return ((READ_WINDOW * self.region_positions
                 + WRITE_SLOTS * (self.chunk + self.granularity))
                * self.kv_layer_bytes_per_token)

    def disk_bytes_per_position(self, n_pinned: int) -> int:
        return (self.n_kv_layers - n_pinned) * self.kv_layer_bytes_per_token

    def pooled_entry_bound(self, n_pinned: int, n_tokens: int) -> int:
        """UPPER BOUND on the host RAM of one prefix-pool entry of `n_tokens`
        positions. Unspilled, every layer holds them: n_tokens x kvL per layer.
        Once anything has spilled, the resident rings hold at most the KV cap
        (SpillKVCache.begin_forward fills them up to it before it spills a
        layer, and a pooled ring is compacted to its length, never above its
        capacity) and each non-pinned layer that may have spilled adds one tail
        (the rest of its positions stay in the spill file). Whichever is
        smaller. Natural spills only: a layer forced to spill below its tail's
        length (test-only) can cost more than n_tokens x kvL."""
        kvL, n_kv = self.kv_layer_bytes_per_token, self.n_kv_layers
        unspilled = max(0, int(n_tokens)) * kvL * n_kv
        if n_pinned >= n_kv:
            return unspilled
        spilled = self.kv_vram_cap(n_pinned) + (n_kv - n_pinned) * self.tail_positions * kvL
        return min(unspilled, spilled)


def plan_kv_spill(*, shape: VramShape, max_seq_len: int, draft_tokens: int,
                  n_kv_layers: int, kv_layer_bytes_per_token: int,
                  pool_bytes: int, floor_bytes: int, chunk: int,
                  row_bytes: Sequence[int], tail_keep: int) -> SpillPlan:
    granularity = flush_granularity(row_bytes)
    return SpillPlan(
        shape=shape, max_seq_len=max_seq_len,
        cap_positions=max_seq_len + draft_tokens + 1,
        kv_layer_bytes_per_token=kv_layer_bytes_per_token,
        n_kv_layers=n_kv_layers, pool_bytes=pool_bytes,
        floor_bytes=floor_bytes, chunk=chunk, granularity=granularity,
        tail_positions=tail_capacity(granularity, tail_keep))


def derive_default_context(*, shape: VramShape, n_pinned: int, n_kv_layers: int,
                           kv_layer_bytes_per_token: int, floor_bytes: int,
                           s_cap: int, chunk: int, row_bytes: Sequence[int],
                           tail_keep: int, draft_tokens: int) -> int:
    """Largest multiple of `chunk` <= s_cap whose reserve at `n_pinned` pins
    stays within the floor; 0 if not even one chunk does. reserve_for is
    monotone over multiples of chunk."""
    def fits(k: int) -> bool:
        plan = plan_kv_spill(
            shape=shape, max_seq_len=k * chunk, draft_tokens=draft_tokens,
            n_kv_layers=n_kv_layers,
            kv_layer_bytes_per_token=kv_layer_bytes_per_token,
            pool_bytes=0, floor_bytes=floor_bytes, chunk=chunk,
            row_bytes=row_bytes, tail_keep=tail_keep)
        return plan.reserve_for(n_pinned) <= floor_bytes

    lo, hi = 0, s_cap // chunk
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo * chunk


def pin_fits(plan: SpillPlan, used_bytes: int, layer_bytes: int,
             n_pinned_after: int) -> bool:
    return used_bytes + layer_bytes <= plan.weights_room(n_pinned_after)


@dataclass(frozen=True)
class SpillFinal:
    """The post-pinning decision. OFF carries today's window, reserve and the
    uncapped shape; `reason` is empty when ON."""
    on: bool
    reason: str
    plan: SpillPlan | None
    max_seq_len: int
    reserve_bytes: int
    shape: VramShape


def finalize_spill(*, plan: SpillPlan | None, requested_max_seq_len: int | None,
                   planned_max_seq_len: int, planned_reserve_bytes: int,
                   s_max: int, n_pinned: int, derive_kwargs: dict) -> SpillFinal:
    """Decide spill once the pin count is known.

    With a requested window, `plan` is the plan pinning ran against and
    `derive_kwargs` is unused. Without one, `derive_kwargs` holds every
    plan_kv_spill argument except max_seq_len (pool_bytes included) and `plan`
    may be None.
    """
    n_kv_layers = (plan.n_kv_layers if plan is not None
                   else derive_kwargs["n_kv_layers"])

    def off(reason: str) -> SpillFinal:
        return SpillFinal(
            on=False, reason=reason, plan=None,
            max_seq_len=planned_max_seq_len,
            reserve_bytes=planned_reserve_bytes,
            shape=plan.shape if plan is not None else derive_kwargs["shape"])

    if n_pinned >= n_kv_layers:
        return off(REASON_ALL_PINNED)
    if requested_max_seq_len is None:
        search = dict(derive_kwargs)
        pool_bytes = search.pop("pool_bytes")
        derived = derive_default_context(n_pinned=n_pinned, s_cap=s_max, **search)
        if derived <= planned_max_seq_len:
            return off(REASON_NO_WINDOW_GAIN.format(derived=derived,
                                                    today=planned_max_seq_len))
        plan = plan_kv_spill(max_seq_len=derived, pool_bytes=pool_bytes, **search)
        reserve = plan.floor_bytes
    else:
        reserve = plan.reserve_for(n_pinned)
    return SpillFinal(on=True, reason="", plan=plan,
                      max_seq_len=plan.max_seq_len, reserve_bytes=reserve,
                      shape=plan.capped_shape(n_pinned))
