"""Budget sites in vaayu_base must size from the cgroup-aware basis."""
import ast
from pathlib import Path

import pytest

import vaayu.vaayu_base as vb

import vaayu.persist.safetensor_model_persister as smp

SRC = Path(vb.__file__)
PERSISTER_SRC = Path(smp.__file__)
# helper -> (keyword name, positional index) of its available-bytes argument
HELPERS = {
    "derive_expert_ceiling": ("available_bytes", 0),
    "compute_expert_budget": ("available_bytes", 0),
    "compute_prefix_cache_budget": ("free_ram_bytes", 0),
    "spec_preload_refusal": ("available_bytes", 2),
    "auto_detect_cache_budget": ("available_bytes", 1),  # dense RAM layer cache
    "describe_cache_budget": ("available_bytes", 1),
}


def _calls(node, name):
    return any(isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", None))
               == name for n in ast.walk(node))


def _is_direct_call(node, name):
    return (isinstance(node, ast.Call)
            and getattr(node.func, "id", getattr(node.func, "attr", None)) == name)


def _calls_eff(node):
    return _calls(node, "effective_available_bytes")


# `_rebudget_prefix_pool` sizes the pool from the cgroup basis PLUS the bytes
# the pool itself already holds: its entries are resident, so a fresh basis
# counts them as unavailable and the budget would walk to zero as the pool
# filled. `resident_bytes()` is the pool's one public door to those bytes, so
# a term that comes from it is a sanctioned ORIGIN here -- but only ADDED to a
# cgroup-aware term (the `sources` check below). A bare pool read, like a bare
# `.available` read, is still a site that forgot the basis, which is the whole
# reason this guard exists.
POOL_ADDBACK = "resident_bytes"

# The two calls a budget argument may take a value FROM. A zero-argument call
# is an ORIGIN: its value comes from the callee alone, so the callee is what
# sanctions it. `int(available_bytes)` is NOT one -- it carries its origin in
# its own argument, which the name analysis below reads.
SANCTIONED_ORIGINS = {"effective_available_bytes": "basis", POOL_ADDBACK: "pool"}


def _name_of(node):
    return getattr(node.func, "id", getattr(node.func, "attr", None))


def _is_origin_call(node):
    return isinstance(node, ast.Call) and not node.args and not node.keywords


def _parents(tree):
    for p in ast.walk(tree):
        for c in ast.iter_child_nodes(p):
            c._parent = p


def _guard_problems(src: str):
    """(problems, per-helper call counts) for one source text. Factored out of
    the test below so the widening for the pool add-back can itself be tested
    against sources that MUST still be rejected."""
    tree = ast.parse(src)
    _parents(tree)
    checked = {k: 0 for k in HELPERS}
    problems = []
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        name = getattr(call.func, "id", getattr(call.func, "attr", None))
        if name not in HELPERS:
            continue
        kw, pos = HELPERS[name]
        arg = next((k.value for k in call.keywords if k.arg == kw), None)
        if arg is None and len(call.args) > pos:
            arg = call.args[pos]
        if arg is None:
            continue
        fn = call
        while fn is not None and not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn = getattr(fn, "_parent", None)
        checked[name] += 1
        where = f"{name} @ line {call.lineno}"
        if any(isinstance(n, ast.Attribute) and n.attr == "available" for n in ast.walk(arg)):
            problems.append(f"{where}: reads .available directly")
            continue
        params = {a.arg for a in fn.args.args + fn.args.kwonlyargs} if fn else set()
        callees = {id(n.func) for n in ast.walk(arg) if isinstance(n, ast.Call)}
        sources = set()
        kinds = {}
        # A bare `effective_available_bytes()` call is a sanctioned ORIGIN for
        # the term it IS -- not a licence for whatever stands beside it. It
        # used to `continue` here, which skipped both the per-name origin
        # analysis and the `basis + pool` shape check for the whole argument,
        # so a second helper call or an unsanctioned name rode in free. Classify
        # it in the same `sources`/`kinds` machinery instead.
        for n in ast.walk(arg):
            if not _is_origin_call(n):
                continue
            kind = SANCTIONED_ORIGINS.get(_name_of(n))
            if kind is None:
                problems.append(f"{where}: '{_name_of(n)}()' is not a sanctioned "
                                f"origin for a budget argument")
            else:
                sources.add(kind)
                kinds[id(n)] = kind
        for nm in {n.id for n in ast.walk(arg)
                   if isinstance(n, ast.Name) and id(n) not in callees}:
            if nm in params:
                continue  # a helper forwarding its own parameter
            assigns = [a for a in ast.walk(fn or tree)
                       if isinstance(a, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == nm for t in a.targets)]
            if assigns and all(
                    _calls_eff(a.value)
                    or (isinstance(a.value, ast.Constant) and a.value.value is None)  # except-path sentinel
                    for a in assigns):
                sources.add("basis")
                kinds[nm] = "basis"
            elif assigns and all(_is_direct_call(a.value, POOL_ADDBACK) for a in assigns):
                # A DIRECT call, not "contains one": otherwise
                # `x = psutil...available + y.resident_bytes()` is classified
                # as the pool and launders a raw .available read.
                sources.add("pool")
                kinds[nm] = "pool"
            else:
                problems.append(f"{where}: '{nm}' does not originate from effective_available_bytes")
        # The pool's own resident bytes are an add-back, never a basis: they are
        # only sanctioned ADDED to a cgroup-aware term. Anything else that
        # reaches a sizing helper carrying them alone -- or multiplied, or
        # subtracted from something unrelated -- is a site that forgot the cap.
        # Exactly `<basis term> + <pool term>` (either order): no scaling, no
        # chained terms. A term is a name whose assignments give its kind, or a
        # sanctioned origin call; anything else reads as an unclassified None
        # and is rejected.
        def _kind(node):
            return kinds.get(node.id if isinstance(node, ast.Name) else id(node))

        if "pool" in sources and not (
                isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Add)
                and {_kind(arg.left), _kind(arg.right)} == {"basis", "pool"}):
            problems.append(f"{where}: the pool's {POOL_ADDBACK}() reaches a sizing "
                            f"helper without being added to a cgroup-aware basis")
    return problems, checked


def _persister_pool_problems(src: str):
    """Problems with the persister's pool sizing, for one source text.

    The pinned expert buffer pool is sized in `init_model_io` from a free-RAM
    figure that must be the cgroup basis. The raw `.available` read there is
    what the guard above did not see: it feeds `_pool_budget_gb`, not a helper
    call, so it is checked on its own, scoped to that function.

    Factored out of the test below so the negative test can run THIS BODY
    against a reverted site, rather than re-asserting the predicates it is
    built from on a snippet -- which would leave the real check untested and
    still green with its assertions deleted."""
    tree = ast.parse(src)
    fn = next((n for n in ast.walk(tree)
               if isinstance(n, ast.FunctionDef) and n.name == "init_model_io"),
              None)
    if fn is None:
        return ["init_model_io not found"]
    problems = []
    if not _calls_eff(fn):
        problems.append("init_model_io no longer reads effective_available_bytes")
    raw = [n.lineno for n in ast.walk(fn)
           if isinstance(n, ast.Attribute) and n.attr == "available"]
    if raw:
        problems.append(f"init_model_io reads .available directly at lines {raw}")
    return problems


def test_persister_pool_sizing_reads_go_through_effective_available():
    assert _persister_pool_problems(PERSISTER_SRC.read_text()) == []


def test_the_persister_pool_check_rejects_a_raw_available_read():
    """The scoped check must be able to fail: a reverted site is caught. Runs
    `_persister_pool_problems` itself, so it covers the check and not a
    paraphrase of it."""
    src = ("def init_model_io(d, u):\n"
           "    _avail_gb = psutil.virtual_memory().available / 1024**3\n")
    problems = _persister_pool_problems(src)
    assert any("effective_available_bytes" in p for p in problems), problems
    assert any(".available directly" in p for p in problems), problems


def test_vaayu_base_budget_reads_go_through_effective_available():
    problems, checked = _guard_problems(SRC.read_text())
    assert not problems, problems
    assert all(v >= 1 for v in checked.values()), checked


# ── the add-back widening, tested on its own ─────────────────────────────────
# The guard exists to catch a sizing site that forgot the cgroup basis. Making
# room in it for `basis + pool_cur` must not make room for anything else, so
# each of these is a source the guard MUST still reject.

def _snippet(expr: str) -> str:
    return (
        "def f(self):\n"
        "    basis = effective_available_bytes()\n"
        "    pool_cur = self._prefix_cache.resident_bytes()\n"
        "    vm = psutil.virtual_memory()\n"
        f"    return compute_prefix_cache_budget({expr})\n"
    )


def test_the_guard_accepts_the_pool_add_back():
    assert _guard_problems(_snippet("basis + pool_cur"))[0] == []
    assert _guard_problems(_snippet("pool_cur + basis"))[0] == []


@pytest.mark.parametrize("expr, why", [
    ("vm.available", "a direct .available read -- the original bug"),
    ("vm.available + pool_cur", "the add-back cannot launder a .available read"),
    ("pool_cur", "the pool's own bytes alone are not a basis"),
    ("pool_cur * 2", "an Add of the two terms, not any BinOp over them"),
    ("pool_cur - basis", "subtracting the basis is not adding the pool back"),
    ("basis + other", "an unsanctioned name is still rejected inside an Add"),
    ("basis + pool_cur * 2", "the pool term may not be scaled inside the Add"),
    ("basis + basis + pool_cur", "no chained terms: exactly basis + pool"),
    # A bare basis CALL used to short-circuit the whole argument, so anything
    # standing beside it rode in unexamined. These three are that hole.
    ("effective_available_bytes() + _host_free()",
     "a second origin call beside a bare basis call is not sanctioned"),
    ("effective_available_bytes() * 3 + mystery",
     "an unsanctioned name beside a scaled basis call is still unsanctioned"),
    ("basis + _host_free()",
     "an unsanctioned origin call is rejected beside the basis NAME too"),
])
def test_the_guard_still_rejects(expr, why):
    problems, _ = _guard_problems(_snippet(expr))
    assert problems, why


def test_the_guard_accepts_a_bare_basis_call():
    """The shape the short-circuit used to wave through on its own must stay
    accepted: tightening it to "the only sanctioned origin" must not make the
    basis call itself a problem, in either the bare or the add-back form.
    Passes before the fix as well as after -- it is the false-positive bar for
    the tightening, not a test of it."""
    assert _guard_problems(_snippet("effective_available_bytes()"))[0] == []
    assert _guard_problems(_snippet("effective_available_bytes() + pool_cur"))[0] == []


GEOMS = {
    "qwen3next_like": dict(layers=48, experts=512, expert_bytes=int(1.69 * 1024 ** 2), top_k=10),
    "minimax_like": dict(layers=62, experts=256, expert_bytes=8 * 1024 ** 2, top_k=8),
}


@pytest.mark.parametrize("geo", list(GEOMS))
def test_expert_helpers_safe_over_two_geometries_when_basis_shrinks(geo):
    g = GEOMS[geo]
    ws = g["top_k"] * g["layers"] * g["expert_bytes"]
    host, shrunk = 28 * 1024 ** 3, 12 * 1024 ** 3

    def run(avail):
        ceil = vb.derive_expert_ceiling(
            available_bytes=avail, prefix_sessions=2,
            kv_bytes_per_token=100_000, max_seq_len=8192, prefix_enabled=True)
        budget, ne, _per_layer = vb.compute_expert_budget(
            available_bytes=avail, working_set_bytes=ws,
            num_moe_layers=g["layers"], expert_bytes=g["expert_bytes"],
            moe_top_k=g["top_k"], moe_num_experts=g["experts"], ceiling_bytes=ceil)
        return ceil, budget, ne

    h_ceil, h_budget, _h_ne = run(host)
    s_ceil, s_budget, s_ne = run(shrunk)
    assert s_ceil >= vb._EXPERT_CACHE_OOM_CEILING and h_ceil >= vb._EXPERT_CACHE_OOM_CEILING
    assert s_budget >= 0 and h_budget >= 0 and s_ne >= 0
    assert s_ceil <= h_ceil
    assert s_budget <= h_budget


def test_projection_and_sizing_use_the_same_margin():
    """The plan line's ceiling and the tier actually created must not disagree:
    both `expert_vram_budget_for` call sites in the loader take the same
    `margin_bytes`, so a reader of the log sees the tier that was built."""
    import inspect
    import textwrap
    tree = ast.parse(textwrap.dedent(inspect.getsource(vb.VaayuBaseModel.__init__)))
    margins = []
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call):
            continue
        name = getattr(call.func, "id", getattr(call.func, "attr", None))
        if name in ("expert_vram_budget_for", "_expert_budget_for"):
            kw = next((k.value for k in call.keywords if k.arg == "margin_bytes"), None)
            assert kw is not None, f"line {call.lineno}: no margin_bytes keyword"
            margins.append(ast.dump(kw))
    assert len(margins) == 2, f"expected two budget call sites, found {len(margins)}"
    assert margins[0] == margins[1]


def test_the_guard_rejects_a_pool_assignment_that_launders_available():
    """`pool_cur` is only the pool when its RHS IS a direct resident_bytes()
    call; a raw .available read added to one must not become a `pool` source."""
    src = (
        "def f(self):\n"
        "    basis = effective_available_bytes()\n"
        "    pool_cur = psutil.virtual_memory().available + self._p.resident_bytes()\n"
        "    return compute_prefix_cache_budget(basis + pool_cur)\n"
    )
    assert _guard_problems(src)[0]
