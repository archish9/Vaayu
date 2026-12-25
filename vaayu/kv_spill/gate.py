"""KV spill startup gate: does spill turn on for this load, and is the spill
directory usable.

`decide_kv_spill` is PURE over a frozen record of facts the loader has already
established. `probe_spill_dir` is the only part that touches the filesystem. It
decides from the filesystem type and sysfs, never from a device name.
"""
from __future__ import annotations

import mmap
import os
from dataclasses import dataclass

from .io import open_anonymous as _open_anonymous
from .plan import IO_ALIGN

REASON_DISABLED = "KV_SPILL is False"
REASON_MOE = "MoE model (measured 2026-12-22: no speed-up on either on-disk MoE)"
REASON_NOT_CUDA = "not a CUDA load"
REASON_NOT_BF16_RING = "KV cache is not the plain bf16 ring ({detail})"
REASON_NOT_UNIFORM = "attention is not uniform across layers"
REASON_NO_LAYOUT = "KV layout not derivable from config"
REASON_UNCHUNKED = "PREFILL_CHUNK_SIZE=0 (unchunked prefill)"
REASON_KV_PERSIST = "ENABLE_KV_PERSIST is on"
REASON_DRAFTER = "a weighted drafter is configured"
REASON_AT_FLOOR = "the KV reserve is already at the floor (nothing to free)"
REASON_DIR = "spill dir unusable: {reason}"
REASON_ELIGIBLE = "eligible"

_RAM_FILESYSTEMS = ("tmpfs", "ramfs")
_FREE_FRACTION = 0.10   # share of the filesystem the spill must leave free


def default_spill_dir() -> str:
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(cache, "vaayu", "kv-spill")


@dataclass(frozen=True)
class DirProbe:
    ok: bool
    reason: str
    path: str
    free_bytes: int
    fs_total_bytes: int


def _fstype(path: str) -> str | None:
    """Filesystem type of the mount containing `path`, or None if unknown."""
    real = os.fsencode(os.path.realpath(path))
    best_len, fstype = -1, None
    try:
        with open("/proc/self/mountinfo", "rb") as f:
            for line in f:
                head, _, tail = line.partition(b" - ")
                # The kernel writes space, tab, newline and backslash as \ooo.
                mount = head.split()[4].decode("unicode_escape").encode("latin-1")
                inside = real == mount or real.startswith(mount.rstrip(b"/") + b"/")
                # >=: a later mount on the same point hides the earlier one.
                if inside and len(mount) >= best_len:
                    best_len, fstype = len(mount), tail.split()[0].decode()
    except OSError:
        return None
    return fstype


def _is_rotational(major: int, minor: int, *, sysfs_root: str) -> bool | None:
    """Whether sysfs says the device rotates; None when it cannot tell (no
    queue/rotational for the device -- the final review reports btrfs's
    anonymous st_dev as one such case; not reproduced here)."""
    node = os.path.realpath(os.path.join(sysfs_root, "dev", "block",
                                         f"{major}:{minor}"))
    if os.path.exists(os.path.join(node, "partition")):
        node = os.path.dirname(node)    # the queue belongs to the parent disk
    try:
        with open(os.path.join(node, "queue", "rotational")) as f:
            return f.read().strip() == "1"
    except OSError:
        return None


def _round_trip(directory: str) -> str:
    """Write and read back one O_DIRECT block; '' on success, else why not."""
    try:
        fd = _open_anonymous(directory)
        try:
            # Anonymous mappings are page-aligned, as O_DIRECT requires.
            with mmap.mmap(-1, IO_ALIGN) as out, mmap.mmap(-1, IO_ALIGN) as back:
                out.write(os.urandom(IO_ALIGN))
                if os.pwritev(fd, [out], 0) != IO_ALIGN:
                    return "short O_DIRECT write"
                if os.preadv(fd, [back], 0) != IO_ALIGN:
                    return "short O_DIRECT read"
                if out[:] != back[:]:
                    return "O_DIRECT read-back does not match what was written"
        finally:
            os.close(fd)
    except OSError as e:
        return f"O_DIRECT I/O failed ({e})"
    return ""


def probe_spill_dir(path: str | None, need_bytes: int, *,
                    sysfs_root: str = "/sys") -> DirProbe:
    """Create the spill directory if needed and check it can hold `need_bytes`."""
    path = path or default_spill_dir()
    free = total = 0

    def refuse(reason: str) -> DirProbe:
        return DirProbe(False, reason, path, free, total)

    try:
        os.makedirs(path, mode=0o700, exist_ok=True)
        st = os.statvfs(path)
        dev = os.stat(path).st_dev
    except OSError as e:
        return refuse(f"cannot create or stat {path} ({e})")
    free = st.f_bavail * st.f_frsize
    total = st.f_blocks * st.f_frsize

    fstype = _fstype(path)
    if fstype in _RAM_FILESYSTEMS:
        return refuse(f"{path} is on {fstype}, which is RAM, not disk")
    rotational = _is_rotational(os.major(dev), os.minor(dev), sysfs_root=sysfs_root)
    if rotational:
        return refuse(f"{path} is on a rotational disk")
    failure = _round_trip(path)
    if failure:
        return refuse(f"{path}: {failure}")
    # Keep a tenth of the filesystem free, and at least one more worst case.
    margin = max(int(_FREE_FRACTION * total), need_bytes)
    if free - margin < need_bytes:
        return refuse(f"not enough free space in {path}: need {need_bytes} bytes "
                      f"plus a {margin} byte margin, {free} free")
    if rotational is None:
        # Accepted, not hidden (CLAUDE.md §5): unknown is not known-bad.
        print(f"[Vaayu-Spill] WARNING: could not tell whether {path} is on a rotational "
              f"disk (sysfs has no queue/rotational for its device "
              f"{os.major(dev)}:{os.minor(dev)}); accepting it. Spill "
              f"on a rotational disk is much slower than on an SSD: if it is one, point "
              f"KV_SPILL_DIR at an SSD or set KV_SPILL = False")
    return DirProbe(True, "", path, free, total)


@dataclass(frozen=True)
class SpillGateInputs:
    kv_spill: bool | str
    is_moe: bool
    is_cuda: bool
    cache_is_bf16_ring: bool
    cache_detail: str
    uniform_attention: bool
    layout_derivable: bool
    prefill_chunk_size: int
    enable_kv_persist: bool
    drafter_model_path: str | None
    requested_max_seq_len: int | None
    planned_reserve_bytes: int
    floor_bytes: int
    dir_probe: DirProbe | None


@dataclass(frozen=True)
class SpillDecision:
    on: bool
    reason: str


def _refusal(inp: SpillGateInputs) -> str | None:
    """The first check that fails, in order; None if all pass."""
    if inp.kv_spill is False:
        return REASON_DISABLED
    if inp.is_moe:
        return REASON_MOE
    if not inp.is_cuda:
        return REASON_NOT_CUDA
    if not inp.cache_is_bf16_ring:
        return REASON_NOT_BF16_RING.format(detail=inp.cache_detail)
    if not inp.uniform_attention:
        return REASON_NOT_UNIFORM
    if not inp.layout_derivable:
        return REASON_NO_LAYOUT
    # The ring's grow_step, the plan's chunk transient, the write area and the
    # tail all assume a chunked prefill (grow_step 0 divides by zero).
    if inp.prefill_chunk_size <= 0:
        return REASON_UNCHUNKED
    if inp.enable_kv_persist:
        return REASON_KV_PERSIST
    if inp.drafter_model_path:
        return REASON_DRAFTER
    # A default window (None) is decided after pinning, by plan.finalize_spill.
    if (inp.requested_max_seq_len is not None
            and inp.planned_reserve_bytes <= inp.floor_bytes):
        return REASON_AT_FLOOR
    if inp.dir_probe is None:
        return REASON_DIR.format(reason="not probed")
    if not inp.dir_probe.ok:
        return REASON_DIR.format(reason=inp.dir_probe.reason)
    return None


def check_kv_spill_value(kv_spill) -> None:
    """Raise ValueError unless `kv_spill` is False, True or "auto". The gate's
    own check, also run where the gate does not (a load without CUDA, and the
    server at MAX_BATCH_SIZE > 1), so a bad value fails the same way everywhere."""
    if not (kv_spill is True or kv_spill is False or kv_spill == "auto"):
        raise ValueError(f'kv_spill must be False, True or "auto", got {kv_spill!r}')


def decide_kv_spill(inp: SpillGateInputs) -> SpillDecision:
    """`True` behaves like "auto": the checks still decide."""
    check_kv_spill_value(inp.kv_spill)
    refusal = _refusal(inp)
    if refusal is not None:
        return SpillDecision(False, refusal)
    return SpillDecision(True, REASON_ELIGIBLE)
