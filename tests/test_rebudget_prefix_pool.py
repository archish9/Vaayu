"""`_rebudget_prefix_pool`: drive the prefix pool's budget from a LIVE basis.

The pool's budget is chosen ONCE at load (`vaayu_base.py`'s
`compute_prefix_cache_budget(effective_available_bytes())`) and nothing
re-checks it, so a pool sized when the box was quiet keeps holding those bytes
after the box stopped being quiet. Measured: in `logs/run-2026-12-04T08-38-15Z`
the process walked into its 28 GiB cgroup cap and was SIGKILLed at 28.25 GB of
30.06 GB while a 27,725-token store() copied on top of a pool already at budget.

These tests drive the real `cgroup_limits` code against FAKE cgroup v2 trees
(the shape `tests/test_cgroup_aware_budget.py` builds) reached by monkeypatching
the module-level names in `vaayu.vaayu_base`, as
`tests/test_direct_io_cgroup_aware.py:29` does for the persister.
"""
import os
import types

import psutil
import pytest

import vaayu.vaayu_base as vb
from vaayu.cgroup_limits import cgroup_cap_bytes, effective_available_bytes
from vaayu.prefix_cache import PrefixCacheStore
from tests.test_prefix_cache import _FakeCache

G = 1024 ** 3
RESERVE = vb._PREFIX_CACHE_RAM_RESERVE     # read, never re-typed (CLAUDE.md §5)
LEAF = "system.slice/vaayu.service"
HOST = 30 * G
TOTAL = 31 * G
CAP = 28 * G


# ── fake cgroup trees ────────────────────────────────────────────────────────

def _w(root, rel, name, text):
    d = os.path.join(root, rel) if rel else str(root)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name), "w") as f:
        f.write(text)


def _tree(tmp_path, name, *, basis=None, cap=CAP):
    """A cgroup v2 leaf whose effective basis is exactly `basis`, or an
    UNCAPPED leaf (both caps "max") when `cap is None`, where the basis is
    plain host-available. With file == shmem == 0 the module's
    `unreclaimable = current - (file - shmem)` is just `current`, so
    `basis = cap - current` pins `current` exactly."""
    root = str(tmp_path / name)
    _w(root, LEAF, "memory.high", "max\n")
    _w(root, LEAF, "memory.max", "max\n" if cap is None else f"{cap}\n")
    _w(root, LEAF, "memory.current", "0\n" if cap is None else f"{cap - basis}\n")
    _w(root, LEAF, "memory.stat", "anon 0\nfile 0\nkernel_stack 0\nshmem 0\n")
    _w(root, os.path.dirname(LEAF), "memory.high", "max\n")
    _w(root, os.path.dirname(LEAF), "memory.max", "max\n")
    proc = str(tmp_path / f"proc_{name}")
    with open(proc, "w") as f:
        f.write(f"0::/{LEAF}\n")
    return root, proc


def _use(monkeypatch, tree, *, host=HOST, total=TOTAL):
    """Point `vaayu_base`'s two cgroup doors at `tree`, and fix the host
    reading both they and the hook itself take."""
    root, proc = tree
    vm = types.SimpleNamespace(total=total, available=host)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: vm)
    monkeypatch.setattr(vb, "effective_available_bytes",
                        lambda **kw: effective_available_bytes(
                            cgroup_root=root, proc_cgroup=proc, **kw))
    monkeypatch.setattr(vb, "cgroup_cap_bytes",
                        lambda **kw: cgroup_cap_bytes(
                            cgroup_root=root, proc_cgroup=proc, **kw))


# ── a model that is nothing but a pool and a KV rate ─────────────────────────

def _model(pool, kv_per_token=1_000_000):
    m = vb.VaayuBaseModel.__new__(vb.VaayuBaseModel)
    m._prefix_cache = pool
    m.pooled_kv_bytes_per_token = lambda: kv_per_token
    return m


def _filled(n=3, nbytes=1_000_000_000, tokens=1000, budget=10 ** 12):
    """`n` entries of `nbytes` over `tokens` tokens each -> the pool's measured
    rate is exactly `nbytes / tokens`."""
    s = PrefixCacheStore(budget_bytes=budget)
    for i in range(n):
        s.store(f"s{i}", [i] + list(range(tokens - 1)), _FakeCache(nbytes))
    return s


def _spy(pool):
    """Record what `set_budget` was asked for, without changing what it does."""
    calls = []
    real = pool.set_budget

    def _rec(new_bytes, **kw):
        calls.append((new_bytes, kw))
        return real(new_bytes, **kw)

    pool.set_budget = _rec
    return calls


# ── the add-back ─────────────────────────────────────────────────────────────

def test_a_filled_pool_at_an_unchanged_basis_keeps_its_budget(tmp_path, monkeypatch):
    """THE add-back test. The pool's own entries are RESIDENT, so a fresh basis
    already counts them as unavailable: filling the pool by X lowers the basis
    by X. Without `+ resident_bytes()` the budget walks towards zero as the pool
    fills, which is a pool that can never be refilled once emptied."""
    pooled = 4 * G
    empty = PrefixCacheStore(budget_bytes=10 ** 12)
    full = _filled(n=4, nbytes=pooled // 4, tokens=1000)
    assert full.resident_bytes() == pooled

    _use(monkeypatch, _tree(tmp_path, "quiet", basis=8 * G))
    budget_empty = _model(empty)._rebudget_prefix_pool()

    # Same box, same everything else: the ONLY change is that the pool now
    # holds 4 GiB, which the basis duly reports as 4 GiB less available.
    _use(monkeypatch, _tree(tmp_path, "filled", basis=8 * G - pooled))
    budget_full = _model(full)._rebudget_prefix_pool()

    assert budget_empty == 8 * G - RESERVE
    assert budget_full == budget_empty          # fails by exactly `pooled` without the term
    assert full.resident_bytes() == pooled      # and nothing was evicted to get there


def test_a_loosening_basis_raises_the_budget_again(tmp_path, monkeypatch):
    """Growth is wanted: a box that frees memory should let the pool use it."""
    pool = _filled()
    m = _model(pool)
    _use(monkeypatch, _tree(tmp_path, "tight", basis=5 * G))
    tight = m._rebudget_prefix_pool()
    _use(monkeypatch, _tree(tmp_path, "loose", basis=12 * G))
    loose = m._rebudget_prefix_pool()
    assert tight == 5 * G + pool.resident_bytes() - RESERVE
    assert loose == 12 * G + pool.resident_bytes() - RESERVE
    assert loose > tight and pool.budget_bytes == loose


# ── the cut ──────────────────────────────────────────────────────────────────

def test_the_cut_is_the_incoming_tokens_times_the_pools_measured_rate(tmp_path, monkeypatch):
    pool = _filled()                       # 3 GB over 3000 tokens -> 1e6 B/token
    assert pool.measured_bytes_per_token() == 1_000_000
    # The analytic figure is deliberately DIFFERENT, so a cut priced from it
    # (2 entries evicted) cannot pass as a cut priced from the measured one.
    m = _model(pool, kv_per_token=2_000_000)
    _use(monkeypatch, _tree(tmp_path, "cap", basis=1_000_000_000 + RESERVE))

    new = m._rebudget_prefix_pool(incoming_tokens=1500)

    assert new == 4_000_000_000 == pool.budget_bytes      # steady, not the cut target
    assert pool.resident_bytes() == 2_000_000_000         # evicted to <= 4e9 - 1.5e9
    assert pool.cap_evictions == 1 and pool.evictions == 0


def test_an_empty_pool_prices_the_cut_from_the_analytic_rate(tmp_path, monkeypatch):
    """Review Focus 3. Every request before the first store() lands here:
    `measured_bytes_per_token()` is None, so the rate must come from the
    model's own analytic KV figure -- and must not quietly become a 0 cut
    forever, which would leave the first long request unprotected."""
    pool = PrefixCacheStore(budget_bytes=10 ** 12)
    assert pool.measured_bytes_per_token() is None and pool.fixed_bytes_per_entry(1) is None
    m = _model(pool, kv_per_token=2_000_000)
    assert m._pool_bytes_per_token() == 2_000_000
    _use(monkeypatch, _tree(tmp_path, "cap", basis=6 * G))
    calls = _spy(pool)

    new = m._rebudget_prefix_pool(incoming_tokens=1000)

    assert new == 6 * G - RESERVE
    assert calls == [(new, {"evict_to": new - 2_000_000_000, "protect": ()})]


def test_an_unknown_rate_cuts_nothing_and_does_not_crash(tmp_path, monkeypatch):
    """A model whose KV figure cannot be computed still gets its standing
    budget re-based; only the per-request cut is skipped (D3: a sizing helper
    must not become the crash)."""
    pool = PrefixCacheStore(budget_bytes=10 ** 12)
    m = _model(pool)
    m.pooled_kv_bytes_per_token = lambda: (_ for _ in ()).throw(RuntimeError("no shape"))
    assert m._pool_bytes_per_token() is None
    _use(monkeypatch, _tree(tmp_path, "cap", basis=6 * G))
    calls = _spy(pool)
    assert m._rebudget_prefix_pool(incoming_tokens=10 ** 6) == 6 * G - RESERVE
    assert calls[0][1]["evict_to"] == 6 * G - RESERVE      # no cut, no crash


# ── when the cap binds, and when it does not ─────────────────────────────────

def _mirrored(tmp_path, monkeypatch, name, *, cap):
    """The same pool, the same basis and the same cut on a capped and an
    uncapped box. Only `cgroup_cap_bytes()` differs."""
    pool = _filled()                                  # 3e9 resident, 1e6 B/token
    basis = 1_000_000_000 + RESERVE                   # -> steady 4e9 >= resident
    _use(monkeypatch, _tree(tmp_path, name, basis=None if cap is None else basis,
                            cap=cap),
         host=HOST if cap is not None else basis)
    new = _model(pool)._rebudget_prefix_pool(incoming_tokens=1500)
    assert new == 4_000_000_000 == pool.budget_bytes
    return pool


def test_an_uncapped_basis_adjusts_the_budget_but_evicts_nothing_for_the_cut(tmp_path, monkeypatch):
    """Review Focus 2 -- every ordinary user machine. Uncapped, the basis is
    plain host-available and moves with page cache and other desktop
    processes; cutting on that would hand cross-turn reuse, the top TTFT lever
    here, to noise. The cut is large enough that a wrong binding test WOULD
    evict, so this cannot pass by the cut being zero.

    "Evicts nothing" is true of THE CUT only, and only because `steady` is at or
    above what the pool holds in this fixture. An uncapped box whose basis falls
    below the pool's resident bytes DOES evict -- deliberately, and that is the
    path most users are on; see
    `test_an_uncapped_basis_below_what_the_pool_holds_does_evict` below."""
    pool = _mirrored(tmp_path, monkeypatch, "uncapped", cap=None)
    assert pool.cap_evictions == 0
    assert pool.resident_bytes() == 3_000_000_000


def test_an_uncapped_basis_below_what_the_pool_holds_does_evict(tmp_path, monkeypatch):
    """INTENDED, and the path that fires for most users. Uncapped, with NO cut
    at all (`incoming_tokens=0`), a basis that leaves a standing budget below
    what the pool is holding evicts down to it -- `set_budget` holds the pool
    at its budget, and the spec's `evict_to=steady` says so.

    Why that is right rather than a bug: a falling `psutil` `available` is real
    foreign demand, because that figure already counts reclaimable page cache as
    available, and a local-first engine should not hoard RAM its user's other
    applications are asking for. What the binding predicate protects is the
    per-request CUT -- the part that would fire on every request and chase
    noise -- not the standing budget.

    Its two siblings above assert that nothing is evicted and pass only because
    `steady >= resident` in their fixtures; without this test a reader concludes
    "uncapped never evicts", which is false, and the composed path with no
    coverage at all would be the common one."""
    pool = _filled()                                   # 3 x 1e9 resident
    _use(monkeypatch, _tree(tmp_path, "uncapped_falling", basis=None, cap=None),
         host=2 * G)
    assert vb.cgroup_cap_bytes() is None               # no cap: never binding
    steady = 2 * G + pool.resident_bytes() - RESERVE
    assert 0 < steady < pool.resident_bytes()          # the premise of the test

    new = _model(pool)._rebudget_prefix_pool(incoming_tokens=0)

    assert new == steady == pool.budget_bytes
    assert pool.cap_evictions > 0                      # it DID evict, by design
    assert pool.resident_bytes() <= steady
    assert pool.evictions == 0                         # on the cap counter only


def test_an_uncapped_box_with_a_lower_basis_than_host_evicts_nothing_for_the_cut(tmp_path, monkeypatch):
    """Pins the CAP clause of the binding predicate alone. The host read is
    larger than the basis (memory was consumed between the two reads), so
    `basis < host` is TRUE and only `cgroup_cap_bytes() is not None` stops the
    cut. Without that clause every user outside systemd loses cross-turn reuse."""
    pool = _filled()
    basis = 1_000_000_000 + RESERVE
    _use(monkeypatch, _tree(tmp_path, "uncapped_lower", basis=None, cap=None),
         host=HOST)
    monkeypatch.setattr(vb, "effective_available_bytes", lambda **kw: basis)
    assert vb.cgroup_cap_bytes() is None and basis < HOST
    new = _model(pool)._rebudget_prefix_pool(incoming_tokens=1500)
    assert new == 4_000_000_000 == pool.budget_bytes
    assert pool.cap_evictions == 0
    assert pool.resident_bytes() == 3_000_000_000


def test_a_capped_but_not_binding_cgroup_evicts_nothing(tmp_path, monkeypatch):
    """Pins the BINDING clause alone. A cap exists, but the basis equals host
    available -- the cap is not the limiting term -- so only `basis < host`
    stops the cut. Same pool, basis and cut as the binding mirror."""
    pool = _filled()
    basis = 1_000_000_000 + RESERVE
    _use(monkeypatch, _tree(tmp_path, "capped_loose", basis=basis, cap=CAP),
         host=basis)
    assert vb.cgroup_cap_bytes() is not None
    assert vb.effective_available_bytes() >= basis
    new = _model(pool)._rebudget_prefix_pool(incoming_tokens=1500)
    assert new == 4_000_000_000 == pool.budget_bytes
    assert pool.cap_evictions == 0
    assert pool.resident_bytes() == 3_000_000_000


def test_a_binding_cap_does_evict(tmp_path, monkeypatch):
    """The mirror: identical pool, identical basis, identical cut, but the
    cgroup cap is the binding term -- so the request's bytes are made room for."""
    pool = _mirrored(tmp_path, monkeypatch, "capped", cap=CAP)
    assert pool.cap_evictions == 1
    assert pool.resident_bytes() == 2_000_000_000


def test_protected_sessions_survive_the_shrink(tmp_path, monkeypatch):
    pool = _filled()
    m = _model(pool)
    _use(monkeypatch, _tree(tmp_path, "cap", basis=1_000_000_000 + RESERVE))
    m._rebudget_prefix_pool(incoming_tokens=3000, protect=("s0",))
    assert "s0" in pool._pool and pool.cap_evictions > 0


# ── no pool, and no noise ────────────────────────────────────────────────────

def test_no_pool_is_a_silent_no_op_returning_none(tmp_path, monkeypatch, capsys):
    """Review Focus 1: the ENGINE's `enable_prefix_cache` defaults to False
    (`vaayu_base.py:2597`), so this is the shape of a library call that did not
    ask for the pool. It is NOT the server's shape: `ENABLE_PREFIX_CACHE = True`
    (`vaayu/server/config.py:300`), so every server user has a pool and takes
    the re-budget path above."""
    _use(monkeypatch, _tree(tmp_path, "cap", basis=6 * G))
    m = _model(None)
    assert m._rebudget_prefix_pool(incoming_tokens=10 ** 6) is None
    assert m._pool_bytes_per_token() is None
    bare = vb.VaayuBaseModel.__new__(vb.VaayuBaseModel)      # attribute absent entirely
    assert bare._rebudget_prefix_pool() is None              # and no AttributeError
    assert capsys.readouterr().out == ""


def test_a_second_call_at_the_same_basis_prints_nothing(tmp_path, monkeypatch, capsys):
    """One line per request at N=1 would be a line per request for nothing."""
    pool = _filled()
    m = _model(pool)
    _use(monkeypatch, _tree(tmp_path, "cap", basis=10 * G))
    m._rebudget_prefix_pool()
    assert "re-budget" in capsys.readouterr().out          # the move IS announced
    m._rebudget_prefix_pool()
    assert capsys.readouterr().out == ""                   # the no-move is not


def test_a_call_that_moves_nothing_returns_none(tmp_path, monkeypatch):
    """Spec §7.2's shape, shared with `_refund_expert_tier`: the new standing
    budget on a real re-budget, `None` when it did nothing. A method that always
    returns a number cannot be asked whether it acted."""
    pool = _filled()
    m = _model(pool)
    _use(monkeypatch, _tree(tmp_path, "cap", basis=10 * G))
    first = m._rebudget_prefix_pool()
    assert first == 10 * G + pool.resident_bytes() - RESERVE   # it moved
    assert m._rebudget_prefix_pool() is None                   # same basis, no-op
    assert pool.budget_bytes == first                          # and nothing changed
    assert pool.cap_evictions == 0


# ── two geometries (CLAUDE.md §5) ────────────────────────────────────────────

# MiniMax-M2.7-like (62 layers, 256 experts, ~8 MiB each -- module-list EXL3,
# on disk) and Qwen3-Next-80B-like (48 layers, 512 experts, ~1.69 MiB each,
# hybrid: 36 of 48 layers linear, so only 12 carry KV). Qwen3-Next's checkpoint
# is GONE from this box (2026-11-17 audit) -- SYNTHETIC parametrization only,
# never an on-device claim. Only the KV geometry reaches this path; the pool is
# shared by MoE and dense alike and nothing here branches on either.
GEOMS = {
    "minimax_like": dict(layers=62, linear_layers=0, kv_bytes_per_layer_token=4096),
    "qwen3next_like": dict(layers=48, linear_layers=36, kv_bytes_per_layer_token=2048),
}


@pytest.mark.parametrize("geo", list(GEOMS))
def test_two_geometries(geo, tmp_path, monkeypatch):
    """The budget is a property of the BOX (same basis -> same budget), the cut
    a property of the model (derived per geometry, never a literal)."""
    g = GEOMS[geo]
    kv = (g["layers"] - g["linear_layers"]) * g["kv_bytes_per_layer_token"]
    pool = PrefixCacheStore(budget_bytes=10 ** 12)
    m = _model(pool, kv_per_token=kv)
    _use(monkeypatch, _tree(tmp_path, "cap", basis=6 * G))
    calls = _spy(pool)
    new = m._rebudget_prefix_pool(incoming_tokens=4096)
    assert new == 6 * G - RESERVE                          # geometry-independent
    assert calls[0][1]["evict_to"] == new - 4096 * kv      # geometry-derived
