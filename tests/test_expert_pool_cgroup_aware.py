"""The pinned expert buffer pool must size from the cgroup-aware RAM basis."""
import queue
import types

import pytest

from vaayu.persist import safetensor_model_persister as smp

GIB = 1024 ** 3
# Large-RAM host under a tight cgroup cap: the two bases DISAGREE on the count.
# (On the dev box they do not -- the 0.5 GB floor gives the 8-buffer cap either
# way -- so a test on that scenario could not tell the bases apart.)
HOST_AVAIL = 60 * GIB      # budget 33 GB -> min(8, 16) = 8 buffers
EFF_AVAIL = 28 * GIB       # budget  1 GB -> int(1024/2048) = 0 -> max(1, 0) = 1
BUF_BYTES = 2 * GIB        # a derived size is patched in; nothing is allocated


@pytest.fixture
def init(monkeypatch):
    monkeypatch.setattr(smp, "_USE_PINNED", True)
    monkeypatch.setattr(smp, "_USE_IOURING", False)
    monkeypatch.setattr(smp, "_EXPERT_BUF_POOL", queue.Queue())
    monkeypatch.setattr(smp, "_EXPERT_PINNED_SIZE", 0)
    monkeypatch.setattr(smp, "_EXPERT_POOL_ACTUAL_N", 1)
    # PIN the cap the "host would give 8" premise rides on. It is 8 today
    # (`safetensor_model_persister.py:194`) but it is a tunable, and at 1 the
    # two bases would agree on the count and the flip test below would pass
    # vacuously.
    monkeypatch.setattr(smp, "_EXPERT_POOL_N", 8)
    monkeypatch.setattr(smp, "expert_read_buffer_bytes", lambda d: BUF_BYTES)
    monkeypatch.setattr(smp.torch, "empty", lambda *a, **k: object())
    vm = types.SimpleNamespace(total=128 * GIB, available=HOST_AVAIL)
    monkeypatch.setattr(smp.psutil, "virtual_memory", lambda: vm)
    monkeypatch.setattr(smp, "effective_available_bytes", lambda: EFF_AVAIL)

    def run():
        smp.init_model_io("unused", False)
        return smp._EXPERT_POOL_ACTUAL_N
    return run


def test_expert_buffer_pool_sizes_from_the_effective_basis_not_host_available(init):
    # Host basis would give 8; the cgroup basis gives 1. Fails if the site reads
    # psutil's .available again.
    assert init() == 1


def test_the_host_basis_would_have_given_the_pool_cap(init, monkeypatch):
    """The flip test's premise, EXECUTED rather than left in a comment: on the
    host figure the count is the `_EXPERT_POOL_N` cap, so the 1 above is the
    cgroup basis speaking and not the two bases quietly agreeing."""
    monkeypatch.setattr(smp, "effective_available_bytes", lambda: HOST_AVAIL)
    assert init() == smp._EXPERT_POOL_N == 8


def test_the_logged_avail_reports_the_effective_basis(init, capsys):
    init()
    out = capsys.readouterr().out
    assert "avail=28.0GB" in out and "effective" in out
    assert "60.0" not in out
