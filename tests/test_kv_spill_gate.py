"""KV spill startup gate and spill-directory probe (CPU only, no model)."""
import os

import pytest

from vaayu.kv_spill import gate as G

_GIB = 1024 ** 3


def _ok_inputs(**kw):
    base = dict(kv_spill="auto", is_moe=False, is_cuda=True, cache_is_bf16_ring=True,
                cache_detail="", uniform_attention=True, layout_derivable=True,
                prefill_chunk_size=512, enable_kv_persist=False, drafter_model_path=None,
                requested_max_seq_len=32768, planned_reserve_bytes=11 * _GIB,
                floor_bytes=int(3.5 * _GIB),
                dir_probe=G.DirProbe(True, "", "/x", 10 ** 12, 2 * 10 ** 12))
    base.update(kw)
    return G.SpillGateInputs(**base)


def test_eligible():
    assert G.decide_kv_spill(_ok_inputs()) == G.SpillDecision(True, "eligible")


def test_true_behaves_like_auto():
    assert G.decide_kv_spill(_ok_inputs(kv_spill=True)).on
    assert not G.decide_kv_spill(_ok_inputs(kv_spill=True, is_moe=True)).on


# In check order: each entry is (inputs that trip it, the reason string).
_REFUSALS = [
    (dict(kv_spill=False), "KV_SPILL is False"),
    (dict(is_moe=True),
     "MoE model (measured 2026-12-22: no speed-up on either on-disk MoE)"),
    (dict(is_cuda=False), "not a CUDA load"),
    (dict(cache_is_bf16_ring=False, cache_detail="fp8"),
     "KV cache is not the plain bf16 ring (fp8)"),
    (dict(uniform_attention=False), "attention is not uniform across layers"),
    (dict(layout_derivable=False), "KV layout not derivable from config"),
    (dict(prefill_chunk_size=0), "PREFILL_CHUNK_SIZE=0 (unchunked prefill)"),
    (dict(enable_kv_persist=True), "ENABLE_KV_PERSIST is on"),
    (dict(drafter_model_path="/m/drafter"), "a weighted drafter is configured"),
    (dict(planned_reserve_bytes=int(3.5 * _GIB)),
     "the KV reserve is already at the floor (nothing to free)"),
    (dict(dir_probe=G.DirProbe(False, "it is on tmpfs", "/x", 0, 0)),
     "spill dir unusable: it is on tmpfs"),
]


@pytest.mark.parametrize("kw,reason", _REFUSALS)
def test_each_refusal(kw, reason):
    d = G.decide_kv_spill(_ok_inputs(**kw))
    assert d.on is False and d.reason == reason


@pytest.mark.parametrize("i", range(len(_REFUSALS) - 1))
def test_first_refusal_wins(i):
    kw = dict(_REFUSALS[i + 1][0])
    kw.update(_REFUSALS[i][0])
    assert G.decide_kv_spill(_ok_inputs(**kw)).reason == _REFUSALS[i][1]


@pytest.mark.parametrize("chunk", [0, -1])
def test_unchunked_prefill_is_refused(chunk):
    # R31: spill's write area, chunk transient, tail and grow_step all assume a
    # chunked prefill; grow_step 0 divides by zero at the first ring growth.
    assert G.decide_kv_spill(_ok_inputs(prefill_chunk_size=chunk)) == G.SpillDecision(
        False, "PREFILL_CHUNK_SIZE=0 (unchunked prefill)")
    assert G.REASON_UNCHUNKED == "PREFILL_CHUNK_SIZE=0 (unchunked prefill)"


def test_any_positive_chunk_passes():
    assert G.decide_kv_spill(_ok_inputs(prefill_chunk_size=1)).on


def test_missing_probe_is_refused():
    d = G.decide_kv_spill(_ok_inputs(dir_probe=None))
    assert d == G.SpillDecision(False, "spill dir unusable: not probed")


def test_default_request_skips_the_floor_check():
    # None is decided after pinning (plan.finalize_spill).
    assert G.decide_kv_spill(_ok_inputs(requested_max_seq_len=None,
                                        planned_reserve_bytes=int(3.5 * _GIB))).on


@pytest.mark.parametrize("bad", ["on", "AUTO", "", None, 0, 1])
def test_bad_kv_spill_value_raises(bad):
    with pytest.raises(ValueError):
        G.decide_kv_spill(_ok_inputs(kv_spill=bad))


def test_default_spill_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert G.default_spill_dir() == str(tmp_path / "vaayu" / "kv-spill")
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert G.default_spill_dir() == str(tmp_path / ".cache" / "vaayu" / "kv-spill")


def test_none_path_probes_the_default_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    p = G.probe_spill_dir(None, need_bytes=1)
    assert p.ok, p.reason
    assert p.path == str(tmp_path / "vaayu" / "kv-spill")


def test_fstype_reads_the_containing_mount():
    assert G._fstype("/proc/self") == "proc"
    assert G._fstype("/dev/shm/not/yet/there") == "tmpfs"


def test_tmpfs_dir_is_refused():
    path = "/dev/shm/vaayu-kv-spill-test"
    try:
        p = G.probe_spill_dir(path, need_bytes=1)
        assert not p.ok and "tmpfs" in p.reason
    finally:
        if os.path.isdir(path):
            os.rmdir(path)


def test_nvme_dir_passes_and_leaves_no_file(tmp_path):
    p = G.probe_spill_dir(str(tmp_path), need_bytes=1)
    assert p.ok, p.reason
    assert list(tmp_path.iterdir()) == []
    assert 0 < p.free_bytes <= p.fs_total_bytes


def test_created_dir_is_private(tmp_path):
    target = tmp_path / "a" / "spill"
    assert G.probe_spill_dir(str(target), need_bytes=1).ok
    assert target.stat().st_mode & 0o777 == 0o700


def test_uncreatable_dir_is_refused(tmp_path):
    (tmp_path / "file").write_text("x")
    p = G.probe_spill_dir(str(tmp_path / "file" / "spill"), need_bytes=1)
    assert not p.ok and "cannot create" in p.reason


def test_need_bytes_over_free_space_is_refused(tmp_path):
    free = G.probe_spill_dir(str(tmp_path), need_bytes=1).free_bytes
    p = G.probe_spill_dir(str(tmp_path), need_bytes=free + 1)
    assert not p.ok and "free space" in p.reason


# 1000 blocks in total; margin = max(10 % = 100 blocks, need).
@pytest.mark.parametrize("avail,need,ok", [
    (800, 400, True), (800, 401, False),    # need is the margin
    (160, 60, True), (159, 60, False),      # the 10 % floor is the margin
])
def test_free_space_margin(monkeypatch, tmp_path, avail, need, ok):
    bs = G.IO_ALIGN
    fake = os.statvfs_result((bs, bs, 1000, avail, avail, 0, 0, 0, 0, 255))
    monkeypatch.setattr(G.os, "statvfs", lambda _p: fake)
    assert G.probe_spill_dir(str(tmp_path), need_bytes=need * bs).ok is ok


def test_anonymous_file_fallback_without_o_tmpfile(monkeypatch, tmp_path):
    real_open = os.open

    def no_tmpfile(path, flags, *a, **kw):
        if flags & os.O_TMPFILE == os.O_TMPFILE:
            raise OSError(95, "Operation not supported")
        return real_open(path, flags, *a, **kw)

    monkeypatch.setattr(G.os, "open", no_tmpfile)
    fd = G._open_anonymous(str(tmp_path))
    try:
        assert os.fstat(fd).st_nlink == 0
        assert list(tmp_path.iterdir()) == []
    finally:
        os.close(fd)


def _fake_sysfs(root, *, major, minor, partition, rotational):
    """sysfs as the kernel lays it out: dev/block/MAJ:MIN is a relative symlink
    into devices/, and a partition's directory sits inside its disk's."""
    disk = root / "devices" / "pci0000:00" / "block" / "sda"
    (disk / "queue").mkdir(parents=True)
    (disk / "queue" / "rotational").write_text(f"{rotational}\n")
    node = disk
    if partition:
        node = disk / "sda1"
        node.mkdir()
        (node / "partition").write_text("1\n")
    links = root / "dev" / "block"
    links.mkdir(parents=True)
    (links / f"{major}:{minor}").symlink_to(os.path.relpath(node, links))
    return root


@pytest.mark.parametrize("partition", [True, False])
@pytest.mark.parametrize("rotational", [0, 1])
def test_rotational_resolution_uses_parent_disk(tmp_path, partition, rotational):
    fake = _fake_sysfs(tmp_path, major=8, minor=1, partition=partition,
                       rotational=rotational)
    assert G._is_rotational(8, 1, sysfs_root=str(fake)) is bool(rotational)


def test_an_unknown_device_has_no_rotational_answer(tmp_path):
    assert G._is_rotational(0, 42, sysfs_root=str(tmp_path)) is None


def test_an_unknown_rotational_flag_is_accepted_with_a_warning(tmp_path, capsys):
    """Final review m7: btrfs's anonymous st_dev resolves to no sysfs queue, so an
    HDD-backed btrfs home turned spill ON with nothing said. Still accepted (the
    flag is unknown, not known bad), but the WARNING names the unknown and what a
    rotational disk would cost (CLAUDE.md §5). A known SSD stays quiet."""
    spill = tmp_path / "spill"
    p = G.probe_spill_dir(str(spill), need_bytes=1, sysfs_root=str(tmp_path / "no-sys"))
    assert p.ok, p.reason
    out = capsys.readouterr().out
    assert out.count("WARNING") == 1 and "[Vaayu-Spill]" in out, out
    assert "rotational" in out and str(spill) in out and "slower" in out, out
    assert "KV_SPILL_DIR" in out and "KV_SPILL = False" in out, out
    dev = spill.stat().st_dev
    fake = _fake_sysfs(tmp_path / "sys", major=os.major(dev), minor=os.minor(dev),
                       partition=False, rotational=0)
    assert G.probe_spill_dir(str(spill), need_bytes=1, sysfs_root=str(fake)).ok
    assert capsys.readouterr().out == ""


def test_rotational_disk_is_refused(tmp_path):
    spill = tmp_path / "spill"
    spill.mkdir()
    dev = spill.stat().st_dev
    fake = _fake_sysfs(tmp_path / "sys", major=os.major(dev), minor=os.minor(dev),
                       partition=True, rotational=1)
    p = G.probe_spill_dir(str(spill), need_bytes=1, sysfs_root=str(fake))
    assert not p.ok and "rotational" in p.reason
    assert list(spill.iterdir()) == []
