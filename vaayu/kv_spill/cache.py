"""SpillKVCache: the bf16 ring (`FP8DynamicCache(quantize=False)`) whose
non-pinned layers' KV moves to the anonymous O_DIRECT spill file once it stops
fitting beside the pins (spec §6.3-§6.8), and streams back on every forward.

Per SPILLED layer i (positions are the layer's sequence axis):
* `_seq_len[i]` ("used") stays the true length, exactly as on a resident layer,
  so every caller that reads or crops lengths (kv_layer_lengths,
  get_seq_length, the pool's ragged restore_on_abort) sees it unchanged;
* positions [0, submitted) are in the file (written, or queued to the writer);
  `submitted` is a multiple of the flush granularity G;
* positions [submitted, used) are in the layer's VRAM tail, at tail offsets
  [0, used - submitted). An update keeps at least `tail_keep` (= draft + 1)
  positions there, so a speculative verify's crop never goes below `submitted`
  and never reloads; only a prefix-HIT or abort crop can;
* the ring buffers are zero-capacity placeholders (no VRAM).

A forward: `begin_forward(n_new)` spills what no longer fits (highest layer of
`spill_order` first, never a pinned layer), then starts the reads of every
spilled layer's [0, submitted). Each spilled layer's `update` assembles
[0, used + n) in its landing buffer (file part + tail + new K/V), queues the
aligned span [submitted, A) for writing, keeps [A, used + n) as the new tail and
returns landing views -- the same values the ring would return. Every size comes
from the live tensors or the spill plan, never from a model number (§5).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from ..vaayu_base import FP8DynamicCache
from .io import SpillFile, SpillIO, SpillLayout, layout_for
from .plan import tail_capacity


@dataclass
class SpillState:
    """A spilled cache's file and per-layer spill state, detached from the
    cache object (compress-on-evict keeps only this beside the packed resident
    layers). `used` / `submitted` / `tails` are keyed by spilled layer index;
    tails are full-capacity CPU tensors holding [submitted, used) at [0, ...)."""
    io: SpillIO
    file: SpillFile | None
    layout: SpillLayout | None
    pinned_layers: frozenset
    spill_order: tuple
    kv_vram_cap_bytes: int
    grow_step: int
    tail_keep: int
    used: dict
    submitted: dict
    tails: dict

    def close(self) -> None:
        """Close the spill file if this state still owns it (idempotent); the
        kernel frees its blocks. A file taken over by from_spill_state is the
        cache's to release."""
        if self.file is not None:
            self.file.close()

    def copy_onto_new_file(self) -> "SpillState":
        """An independent state: this one's spilled positions copied file to
        file onto a NEW spill file (a cross-session borrow of a pooled entry).
        This state and its file are untouched; the tails are shared read-only
        (from_spill_state copies them to the device)."""
        if not self.submitted:
            return replace(self, file=None, used=dict(self.used), submitted={}, tails={})
        if self.file is None:
            raise ValueError(f"KV spill: this state has spilled layers "
                             f"{sorted(self.submitted)} but no spill file to copy")
        f = self.io.new_file()
        try:
            for i in sorted(self.submitted):
                self.file.copy_positions_to(f, i, self.submitted[i])
        except BaseException:
            f.close()
            raise
        return replace(self, file=f, used=dict(self.used), submitted=dict(self.submitted),
                       tails=dict(self.tails))


class SpillKVCache(FP8DynamicCache):
    """See the module docstring. Dense, CUDA (or CPU in tests), batch 1."""

    def __init__(self, *, io: SpillIO, pinned_layers, spill_order, kv_vram_cap_bytes: int,
                 grow_step: int, tail_keep: int, config=None, force_spill=()):
        super().__init__(quantize=False, config=config)
        pinned = frozenset(int(i) for i in pinned_layers)
        order = tuple(int(i) for i in spill_order)
        force = frozenset(int(i) for i in force_spill)
        if force & pinned:
            raise ValueError(f"KV spill: force_spill layers {sorted(force & pinned)} are "
                             f"pinned, and a pinned layer's KV never spills")
        if any(a <= b for a, b in zip(order, order[1:])):
            raise ValueError(f"KV spill: spill_order {order} must be strictly descending "
                             f"(the last layer spills first)")
        if set(order) & pinned:
            raise ValueError(f"KV spill: spill_order {order} names pinned layers "
                             f"{sorted(set(order) & pinned)}")
        plan = io.plan
        if pinned | set(order) != set(range(plan.n_kv_layers)):
            raise ValueError(f"KV spill: pinned {sorted(pinned)} and spill_order {order} "
                             f"must together name every KV layer 0..{plan.n_kv_layers - 1}")
        tail_cap = tail_capacity(plan.granularity, int(tail_keep))
        if tail_cap != plan.tail_positions:
            # The plan priced the staging VRAM at plan.tail_positions per layer.
            raise ValueError(f"KV spill: tail_keep {tail_keep} gives a {tail_cap}-position "
                             f"tail, but the plan priced {plan.tail_positions}")
        self._io = io
        self._pinned, self._spill_order, self._force = pinned, order, force
        self._cap = int(kv_vram_cap_bytes)
        self._grow_step = int(grow_step)
        self._tail_keep = int(tail_keep)
        self._G = plan.granularity
        self._tail_cap = tail_cap
        self._region = plan.region_positions      # a landing buffer's positions
        self._layers = pinned | frozenset(order)
        self._file: SpillFile | None = None
        self._layout: SpillLayout | None = None
        self._closed = False                      # released or detached: no new file
        self._spilled: set[int] = set()
        self._pending: set[int] = set(force)      # spill at their first update (no data yet)
        self._submitted: dict[int, int] = {}
        self._tails: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._reading: frozenset = frozenset()    # spilled layers this forward reads
        self._acquired: int | None = None
        self._warned = False

    # --- public state --------------------------------------------------------
    @property
    def spilled_layers(self) -> tuple[int, ...]:
        return tuple(sorted(self._spilled, reverse=True))

    def is_spilled(self, idx: int) -> bool:
        return idx in self._spilled

    def spill_disk_bytes(self) -> int:
        return self._file.allocated_bytes if self._file is not None else 0

    def resident_kv_capacity_bytes(self) -> int:
        """Bytes of the resident rings (pinned and not-yet-spilled layers) at
        their allocated capacity. Tails and landing buffers are staging, priced
        separately by the plan."""
        return sum(k.nbytes + v.nbytes for i, (k, v)
                   in enumerate(zip(self.key_cache, self.value_cache))
                   if i not in self._spilled)

    # --- helpers -------------------------------------------------------------
    def _len(self, i: int) -> int:
        return self._seq_len[i] if i < len(self._seq_len) else 0

    def _ring_cap(self, i: int) -> int:
        return self.key_cache[i].shape[-2] if i < len(self.key_cache) else 0

    def _ring_bpp(self, i: int) -> int:
        """K + V bytes per position of layer i: off its live ring, or the
        plan's figure (the one bind_layout checks the live tensors against)
        for a layer with no ring yet."""
        cap = self._ring_cap(i)
        if cap:
            return (self.key_cache[i].nbytes + self.value_cache[i].nbytes) // cap
        return self._io.plan.kv_layer_bytes_per_token

    def _grown_capacity(self, needed: int) -> int:
        """`needed` rounded up to grow_step, clamped to the ceiling when needed
        is within it (the base clamp's semantics). Not doubling: spec §6.3,
        doubling would spill about twice what is needed."""
        step = self._grow_step
        grown = -(-needed // step) * step
        if self._cap_ceiling and needed <= self._cap_ceiling:
            grown = min(grown, int(self._cap_ceiling))
        return max(needed, grown)

    def _pad_to(self, i: int, k_like: torch.Tensor, v_like: torch.Tensor) -> None:
        """Index i exists in every list (zero-capacity placeholders, as the
        base's _ensure_capacity pads them)."""
        while len(self._seq_len) <= i:
            self._seq_len.append(0)
        for lst, like in ((self.key_cache, k_like), (self.value_cache, v_like)):
            while len(lst) <= i:
                lst.append(like.new_zeros((like.shape[0], like.shape[1], 0, like.shape[3])))

    def _need_file(self) -> SpillFile:
        if self._file is None:
            raise RuntimeError("KV spill: this cache's spill file was released or detached")
        return self._file

    def _open_file(self, k: torch.Tensor, v: torch.Tensor) -> None:
        if self._file is not None:
            return
        if self._closed:
            raise RuntimeError("KV spill: this cache's spill file was released or detached")
        plan = self._io.plan
        lay = layout_for(k, v, cap_positions=plan.cap_positions, granularity=plan.granularity)
        self._io.bind_layout(lay)
        self._file, self._layout = self._io.new_file(), lay

    def _submit(self, i: int, k: torch.Tensor, v: torch.Tensor, start: int, stop: int) -> None:
        """Queue positions [start, stop) of [1, H, >= stop, D] views, in pieces
        no larger than a write slot."""
        step = self._io.write_slot_positions
        for a in range(start, stop, step):
            b = min(stop, a + step)
            self._io.submit_write(self._file, i, a, k[..., a:b, :], v[..., a:b, :])

    def _spill_layer(self, i: int, k_src: torch.Tensor, v_src: torch.Tensor) -> None:
        """Move layer i out of VRAM. `k_src`/`v_src` hold its positions
        [0, used): its ring, or (used == 0) the first update's K/V, read only
        for their shape. Writes [0, A), drains them, keeps [A, used) as the tail."""
        used = self._len(i)
        if used > k_src.shape[-2]:
            raise RuntimeError(f"KV spill: layer {i} holds {used} positions, its source {k_src.shape[-2]}")
        self._open_file(k_src, v_src)
        a = max(0, (used - self._tail_keep) // self._G * self._G)
        self._submit(i, k_src, v_src, 0, a)
        if a:
            self._io.drain_writes(self._file, i)
        tk = k_src.new_zeros((1, k_src.shape[1], self._tail_cap, k_src.shape[3]))
        tv = v_src.new_zeros((1, v_src.shape[1], self._tail_cap, v_src.shape[3]))
        tk[..., :used - a, :] = k_src[..., a:used, :]
        tv[..., :used - a, :] = v_src[..., a:used, :]
        self._pad_to(i, k_src, v_src)
        self.key_cache[i] = k_src.new_zeros((1, k_src.shape[1], 0, k_src.shape[3]))
        self.value_cache[i] = v_src.new_zeros((1, v_src.shape[1], 0, v_src.shape[3]))
        self._submitted[i], self._tails[i] = a, (tk, tv)
        self._spilled.add(i)
        self._pending.discard(i)
        self._io.counters.spilled_layers = len(self._spilled)

    def _release_acquired(self) -> None:
        if self._acquired is not None:
            i, self._acquired = self._acquired, None
            self._io.release(i)

    # --- the controller --------------------------------------------------------
    def _projected_kv_bytes(self, n_new: int) -> int:
        """Resident ring bytes once every resident layer has grown to hold
        used + n_new, plus one layer's growth transient (the old buffer of the
        largest layer that grows lives beside its new one during the copy)."""
        resident = ((self._layers | {i for i in range(len(self.key_cache)) if self._ring_cap(i)})
                    - self._spilled - self._pending)
        total = transient = 0
        for i in resident:
            cap, bpp = self._ring_cap(i), self._ring_bpp(i)
            need = self._len(i) + n_new
            new = cap if cap >= need else self._grown_capacity(need)
            total += new * bpp
            if new > cap:
                transient = max(transient, cap * bpp)
        return total + transient

    def begin_forward(self, n_new: int) -> None:
        """Called once per forward, with its number of new positions. Spills
        non-pinned layers, last first, until the resident rings fit the cap;
        then starts reading every spilled layer's file part.

        The SpillIO host ring is page-locked only while needed (Task 11a): held
        here, before the first write, by a forward that will spill or read; given
        back by the first forward with nothing spilled or pending. A forward
        boundary: the RAM layer cache gives the ring's bytes back here."""
        if self._reading or self._acquired is not None:
            self.end_forward()                    # a forward that was never ended
        n_new = int(n_new)
        over = self._projected_kv_bytes(n_new) - self._cap
        if over > 0 or self._spilled or self._pending:
            self._io.hold_host()
        while over > 0:
            i = next((L for L in self._spill_order
                      if L not in self._spilled and L not in self._pending), None)
            if i is None:
                if not self._warned:              # R7: warn, do not silently degrade
                    self._warned = True
                    print(f"[Vaayu-Spill] WARNING: this request's resident KV needs "
                          f"{over + self._cap} bytes against a {self._cap}-byte cap "
                          f"({over} bytes over), and every non-pinned layer is already "
                          f"spilled; it runs over the cap. Printed once per cache. (a real "
                          f"limit, announced -- not a swallowed error)")
                break
            if self._ring_cap(i):
                self._spill_layer(i, self.key_cache[i], self.value_cache[i])
            else:
                self._pending.add(i)              # no data yet: spills at its first update
            over = self._projected_kv_bytes(n_new) - self._cap
        if self._spilled:
            reads = [(i, self._submitted[i]) for i in sorted(self._spilled)]
            self._io.begin_reads(self._need_file(), reads)
            self._reading = frozenset(self._spilled)
        elif not self._pending:
            self._io.release_host()
        self._io.counters.spilled_layers = len(self._spilled)

    def end_forward(self) -> None:
        """Release the last acquired landing buffer and end the I/O forward.
        Safe after a forward that died part-way."""
        try:
            self._release_acquired()
        finally:
            self._reading = frozenset()
            self._io.end_forward()

    # --- FP8DynamicCache overrides -------------------------------------------
    def _ensure_capacity(self, layer_idx, needed, template_kv, template_scale):
        """Resident rings grow to `needed` rounded up to grow_step (clamped to
        the ceiling), never doubling. A spilled layer's ring never regrows."""
        if layer_idx in self._spilled:
            raise RuntimeError(f"KV spill: layer {layer_idx} is spilled; its ring must not regrow")
        while len(self._seq_len) <= layer_idx:
            self._seq_len.append(0)
        if layer_idx < len(self.key_cache) and self._ring_cap(layer_idx) >= needed:
            return
        new_cap = self._grown_capacity(needed)
        B, H, _, D = template_kv.shape
        dev, dtype = template_kv.device, template_kv.dtype
        used = self._seq_len[layer_idx]
        for lst in (self.key_cache, self.value_cache):
            buf = torch.zeros((B, H, new_cap, D), dtype=dtype, device=dev)
            while len(lst) <= layer_idx:
                lst.append(torch.zeros((B, H, 0, D), dtype=dtype, device=dev))
            buf[..., :used, :] = lst[layer_idx][..., :used, :]
            lst[layer_idx] = buf

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        i = layer_idx
        if i in self._pending:
            if self._len(i):
                raise RuntimeError(f"KV spill: layer {i} was to spill with no data, "
                                   f"but holds {self._len(i)} positions")
            self._spill_layer(i, key_states, value_states)
        if i not in self._spilled:
            return super().update(key_states, value_states, layer_idx, cache_kwargs)
        used, sub = self._seq_len[i], self._submitted[i]
        end = used + key_states.shape[-2]
        if end > self._region:
            raise RuntimeError(f"KV spill: layer {i} would hold {end} positions, past its "
                               f"{self._region}-position spill region")
        tk, tv = self._tails[i]
        if i in self._reading:
            self._release_acquired()
            kl, vl = self._io.acquire(i)          # [0, sub) from the file
            self._acquired = i
            if used > sub:
                kl[..., sub:used, :] = tk[..., :used - sub, :]
                vl[..., sub:used, :] = tv[..., :used - sub, :]
            kl[..., used:end, :] = key_states
            vl[..., used:end, :] = value_states
            k_all, v_all = kl[..., :end, :], vl[..., :end, :]
        elif used == 0:                           # spilled at this, its first update
            k_all, v_all = key_states, value_states
        else:
            raise RuntimeError(f"KV spill: layer {i} is spilled but this forward did not "
                               f"read it (no begin_forward)")
        a = max(sub, (end - self._tail_keep) // self._G * self._G)
        self._submit(i, k_all, v_all, sub, a)
        tk[..., :end - a, :] = k_all[..., a:end, :]
        tv[..., :end - a, :] = v_all[..., a:end, :]
        self._submitted[i] = a
        self._seq_len[i] = end
        return k_all, v_all

    def _kv_layer_indices(self) -> list:
        return [i for i, t in enumerate(self.key_cache) if t.shape[-2] > 0 or i in self._spilled]

    def crop(self, max_length: int) -> None:
        """Length-only on resident layers and on a spilled layer's tail. Below
        a spilled layer's written watermark: drain its writes, move the
        watermark down to the block holding max_length, and reload the
        partial block into the tail. Never returns a position >= max_length.

        Each layer's state moves as one step once its reload has succeeded,
        so a crop that raises part-way leaves every layer exact at the length
        it reports (some cropped, some not: ragged, as after an aborted
        forward, which the pool crops to the minimum)."""
        n = int(max_length)
        for i in sorted(self._spilled):
            sub = self._submitted[i]
            if n >= self._seq_len[i] or n >= sub:
                continue
            f = self._need_file()
            self._io.drain_writes(f, i)
            new_sub = n // self._G * self._G
            if n > new_sub:
                rk, rv = self._io.read_sync(f, i, new_sub, n - new_sub)
                tk, tv = self._tails[i]
                # A tail a forward made is an inference tensor (forward runs its
                # cache updates under torch.inference_mode()), and every engine
                # caller of crop runs outside that mode: an in-place write there
                # raises. Inside the mode it is allowed on either kind of tensor.
                with torch.inference_mode():
                    tk[..., :n - new_sub, :].copy_(rk)
                    tv[..., :n - new_sub, :].copy_(rv)
            self._submitted[i] = new_sub
            self._seq_len[i] = min(self._seq_len[i], n)
        super().crop(max_length)

    def crop_front(self, keep_len: int) -> None:
        if self._spilled:
            raise RuntimeError(
                f"crop_front cannot drop the oldest positions of a KV spill cache: layers "
                f"{self.spilled_layers} keep them in the spill file. Set KV_SPILL = False "
                f"if this OOM-pressure path matters.")
        super().crop_front(keep_len)

    def copy_prefix(self, length: int) -> "SpillKVCache":
        """An INDEPENDENT cache holding this one's first `length` positions, on
        a NEW spill file. Spilled positions are copied file to file; tails are
        cloned (or, below the watermark, re-read). The owner is untouched."""
        out = SpillKVCache(io=self._io, pinned_layers=self._pinned,
                           spill_order=self._spill_order, kv_vram_cap_bytes=self._cap,
                           grow_step=self._grow_step, tail_keep=self._tail_keep,
                           force_spill=tuple(self._force))
        for name in self._BUFFER_LISTS:
            src = getattr(self, name)
            setattr(out, name, [t[..., :min(length, self._seq_len[i]), :].contiguous().clone()
                                for i, t in enumerate(src)])
        out._seq_len = [min(length, n) for n in self._seq_len]
        out._cap_ceiling = self._cap_ceiling
        out._pending = set(self._pending)
        if self._spilled:
            src = self._need_file()
            out._file, out._layout = self._io.new_file(), self._layout
            try:
                for i in sorted(self._spilled):
                    m, sub = min(length, self._seq_len[i]), self._submitted[i]
                    tk, tv = self._tails[i]
                    if m >= sub:
                        src.copy_positions_to(out._file, i, sub)
                        out._tails[i], out._submitted[i] = (tk.clone(), tv.clone()), sub
                    else:
                        new_sub = m // self._G * self._G
                        src.copy_positions_to(out._file, i, new_sub)
                        ok, ov = torch.zeros_like(tk), torch.zeros_like(tv)
                        if m > new_sub:
                            rk, rv = self._io.read_sync(src, i, new_sub, m - new_sub)
                            ok[..., :m - new_sub, :].copy_(rk)
                            ov[..., :m - new_sub, :].copy_(rv)
                        out._tails[i], out._submitted[i] = (ok, ov), new_sub
                    out._spilled.add(i)
            except BaseException:
                out.release_spill()           # the half-written copy's file
                raise
        return out

    def to_cpu(self) -> None:
        """Park: drain the writes, then compact the resident rings to CPU as
        the base does and move the tails. Spilled bytes stay in the file."""
        if self._file is not None:
            self._file.wait_writes()
        for name in self._BUFFER_LISTS:
            lst = getattr(self, name)
            for i in range(len(lst)):
                lst[i] = (lst[i].to("cpu") if i in self._spilled      # a zero-capacity placeholder
                          else self._compact_to_cpu(lst[i], self._seq_len[i]))
        self._move_recurrent_state("cpu")
        self._tails = {i: (self._compact_to_cpu(tk, tk.shape[-2]),
                           self._compact_to_cpu(tv, tv.shape[-2]))
                       for i, (tk, tv) in self._tails.items()}

    def to_device(self, device) -> None:
        super().to_device(device)
        self._tails = {i: (tk.to(device, non_blocking=True), tv.to(device, non_blocking=True))
                       for i, (tk, tv) in self._tails.items()}

    def resident_bytes(self) -> int:
        return super().resident_bytes() + sum(tk.nbytes + tv.nbytes
                                              for tk, tv in self._tails.values())

    # --- file lifetime -------------------------------------------------------
    def release_spill(self) -> None:
        """Close the spill file once its queued writes are done (idempotent).
        The cache cannot spill again afterwards."""
        if self._reading or self._acquired is not None:
            self.end_forward()
        f, self._file, self._closed = self._file, None, True
        if f is not None:
            f.close()                         # waits out queued writes first
            failed = f.write_error
            if failed is not None:
                # Nothing will read this file again, so the error is not raised;
                # it is not swallowed either (CLAUDE.md §5: warn).
                print(f"[Vaayu-Spill] WARNING: a write to this cache's KV spill file "
                      f"failed ({type(failed).__name__}: {failed}); the file is "
                      f"released unread, so no output used the failed write. Check "
                      f"the spill directory's disk ({self._io.directory}).")

    def detach_spill_state(self) -> SpillState:
        """Hand the file and the spilled layers' state to a SpillState (tails
        on CPU). This cache keeps reporting its lengths but no longer owns the
        file and cannot run a spilled layer again."""
        if self._reading or self._acquired is not None:
            self.end_forward()
        if self._file is not None:
            self._file.wait_writes()
        state = SpillState(
            io=self._io, file=self._file, layout=self._layout,
            pinned_layers=self._pinned, spill_order=self._spill_order,
            kv_vram_cap_bytes=self._cap, grow_step=self._grow_step, tail_keep=self._tail_keep,
            used={i: self._seq_len[i] for i in self._spilled},
            submitted=dict(self._submitted),
            tails={i: (self._compact_to_cpu(tk, tk.shape[-2]),
                       self._compact_to_cpu(tv, tv.shape[-2]))
                   for i, (tk, tv) in self._tails.items()})
        self._file, self._tails, self._closed = None, {}, True
        return state

    @classmethod
    def from_spill_state(cls, state: SpillState, config=None) -> "SpillKVCache":
        """A cache that TAKES OVER `state`'s file (`state.file` becomes None,
        so a second cache cannot write into the same regions and
        `state.close()` no longer closes it), its spilled layers set up (tails
        on the I/O device) and its resident layers empty, ready for the caller
        to `update` them back in. A state with spilled layers and no file
        (already taken) is refused."""
        if state.submitted and state.file is None:
            raise ValueError(f"KV spill: this state has spilled layers "
                             f"{sorted(state.submitted)} but no spill file (another cache "
                             f"already took it over)")
        out = cls(io=state.io, pinned_layers=state.pinned_layers,
                  spill_order=state.spill_order, kv_vram_cap_bytes=state.kv_vram_cap_bytes,
                  grow_step=state.grow_step, tail_keep=state.tail_keep, config=config)
        # The plan's ceiling, as _create_kv_cache sets it: without it the first
        # resident ring growth past the ceiling would double (base clamp).
        out._cap_ceiling = state.io.plan.cap_positions
        if not state.submitted:
            return out
        lay, dev = state.layout, state.io.device
        out._file, out._layout = state.file, lay
        for i in sorted(state.submitted):
            k0 = torch.zeros((1, lay.heads_k, 0, lay.dim_k), dtype=lay.dtype, device=dev)
            v0 = torch.zeros((1, lay.heads_v, 0, lay.dim_v), dtype=lay.dtype, device=dev)
            out._pad_to(i, k0, v0)
            out.key_cache[i], out.value_cache[i] = k0, v0
            out._seq_len[i] = state.used[i]
            out._submitted[i] = state.submitted[i]
            tk, tv = state.tails[i]
            out._tails[i] = (tk.to(dev, copy=True), tv.to(dev, copy=True))
            out._spilled.add(i)
        # Taken over only now: a restore that raised above leaves the file with
        # the state (whose owner still closes it), not with a half-built cache.
        state.file = None
        return out
