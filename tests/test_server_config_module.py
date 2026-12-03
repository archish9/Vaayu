"""`vaayu/server/config.py` is the server's ONLY input -- there are no CLI flags.

Same bug class as test_server_config_passthrough.py, one layer earlier: a
ServerConfig field with no constant in config.py is unreachable for the user,
and a constant whose value never lands in ServerConfig silently does nothing.
Both are indistinguishable from a knob that works until someone measures.
"""
import ast
import dataclasses
import inspect

import pytest

from vaayu.server import config
from vaayu.server.app import ServerConfig

# config.py speaks GB because humans do; ServerConfig speaks bytes.
CONST_NAME = {"ram_cache_budget": "RAM_CACHE_BUDGET_GB"}


def const_for(field_name: str) -> str:
    return CONST_NAME.get(field_name, field_name.upper())


def tracked_defaults() -> dict:
    """Constants as they are written in config.py, ignoring config_local.py.

    Reading the imported module instead would fold in the machine-local file, so
    a developer's own MODEL_PATH or PORT would decide whether the suite passes.
    """
    tree = ast.parse(inspect.getsource(config))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass          # not a literal; nothing to compare against
    return out


@pytest.fixture
def launched(monkeypatch):
    """Run main() with the loader and the HTTP server stubbed; return the cfg."""
    seen = {}

    import uvicorn

    from vaayu.server import __main__ as entry

    monkeypatch.setattr(entry, "create_app", lambda cfg: seen.setdefault("cfg", cfg))
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(kw))
    return seen


def test_every_serverconfig_field_is_configurable(monkeypatch):
    for f in dataclasses.fields(ServerConfig):
        assert hasattr(config, const_for(f.name)), (
            f"ServerConfig.{f.name} has no {const_for(f.name)} in config.py -- "
            f"there are no CLI flags, so the user cannot set it at all")


def test_the_fast_shipped_defaults_survive():
    # The three whose wrong value is expensive and silent. Checked against the
    # TRACKED file: a user is free to override any of them in config_local.py.
    tracked = tracked_defaults()
    assert tracked["MAX_PINNED_LAYERS"] == -1, "0 streams every layer from NVMe per token"
    assert tracked["ENABLE_PREFIX_CACHE"] is True, "reuse is the largest lever here"
    assert tracked["PREFILL_CHUNK_SIZE"] == 512


def test_max_batch_size_defaults_to_one():
    """Today's behaviour is the safe default. Any value above 1 is a ceiling,
    never a target, and is inert unless ATTN_IMPLEMENTATION is "sdpa"."""
    assert config.MAX_BATCH_SIZE == 1


def test_max_batch_size_reaches_the_server_config(monkeypatch, launched):
    """There is no `config_from_module` in this repo -- `__main__.py` maps
    config.py's constants onto ServerConfig with an explicit keyword list
    (~25 entries). This is that real path, exercised end to end via `main()`,
    not a helper function that does not exist."""
    monkeypatch.setattr(config, "MODEL_PATH", "/ckpt")
    monkeypatch.setattr(config, "MAX_BATCH_SIZE", 3)

    from vaayu.server.__main__ import main
    assert main() == 0

    cfg = launched["cfg"]
    assert cfg.max_batch_size == 3
    assert "max_batch_size" in {f.name for f in dataclasses.fields(ServerConfig)}


def test_config_declares_no_constant_that_is_not_a_serverconfig_field():
    # The other half of the wiring gate: an orphan constant (a typo, or a knob
    # that was removed from ServerConfig) reads as configurable and does nothing.
    fields = {const_for(f.name) for f in dataclasses.fields(ServerConfig)}
    orphans = {name for name in tracked_defaults() if name.isupper()} - fields
    assert not orphans, f"config.py declares {sorted(orphans)}, which reach nothing"


def test_main_builds_serverconfig_from_the_config_module(monkeypatch, launched):
    monkeypatch.setattr(config, "MODEL_PATH", "/ckpt")
    monkeypatch.setattr(config, "PORT", 9123)
    monkeypatch.setattr(config, "MAX_PINNED_LAYERS", 4)
    monkeypatch.setattr(config, "PREFIX_COMPRESS", 9)
    monkeypatch.setattr(config, "USE_PROMPT_LOOKUP", True)

    from vaayu.server.__main__ import main
    assert main() == 0

    cfg = launched["cfg"]
    assert (cfg.model_path, cfg.port) == ("/ckpt", 9123)
    assert (cfg.max_pinned_layers, cfg.prefix_compress, cfg.use_prompt_lookup) == (4, 9, True)
    assert launched["port"] == 9123, "uvicorn must bind the configured port"


def test_ram_cache_budget_gb_is_converted_to_bytes(monkeypatch, launched):
    monkeypatch.setattr(config, "MODEL_PATH", "/ckpt")
    monkeypatch.setattr(config, "RAM_CACHE_BUDGET_GB", 2.5)

    from vaayu.server.__main__ import main
    main()
    assert launched["cfg"].ram_cache_budget == int(2.5 * 1024 ** 3)


def test_none_ram_cache_budget_stays_none(monkeypatch, launched):
    monkeypatch.setattr(config, "MODEL_PATH", "/ckpt")
    monkeypatch.setattr(config, "RAM_CACHE_BUDGET_GB", None)

    from vaayu.server.__main__ import main
    main()
    assert launched["cfg"].ram_cache_budget is None, "None derives it from TOTAL RAM"


def test_empty_model_path_names_the_file_to_edit(monkeypatch, launched):
    monkeypatch.setattr(config, "MODEL_PATH", "")
    from vaayu.server.__main__ import main
    with pytest.raises(SystemExit) as e:
        main()
    assert "config.py" in str(e.value)


def test_there_are_no_cli_flags(monkeypatch):
    from vaayu.server import __main__ as entry
    src = inspect.getsource(entry)
    assert "argparse" not in src, "config.py is the only input; flags were removed"
    assert "config" in src


def test_a_gitignored_local_override_can_shadow_any_value():
    src = inspect.getsource(config)
    assert "config_local" in src, (
        "config.py must import config_local last so machine-specific values "
        "(MODEL_PATH) stay out of git")


def test_exclusive_gpu_wait_s_reaches_the_server_config(monkeypatch, launched):
    """The wait is what stops the boot loop, and the ONLY caller that builds a
    ServerConfig for the real service is main(). Unforwarded, every service boot
    keeps the dataclass default by luck rather than by wiring -- and a value the
    operator sets in config.py does nothing (CLAUDE.md section 8)."""
    monkeypatch.setattr(config, "MODEL_PATH", "/ckpt")
    monkeypatch.setattr(config, "EXCLUSIVE_GPU_WAIT_S", 45)

    from vaayu.server.__main__ import main
    assert main() == 0

    assert launched["cfg"].exclusive_gpu_wait_s == 45


def test_batch_wait_ms_reaches_the_server_config(monkeypatch, launched):
    """The window is what makes MAX_BATCH_SIZE reachable: at 0 the dispatcher
    forms the instant the first request is queued, so two simultaneous clients
    never batch (measured through the real server, 3 runs of 3). A knob
    __main__.py does not forward is decoration -- CLAUDE.md section 8."""
    monkeypatch.setattr(config, "MODEL_PATH", "/ckpt")
    monkeypatch.setattr(config, "BATCH_WAIT_MS", 120)

    from vaayu.server.__main__ import main
    assert main() == 0

    assert launched["cfg"].batch_wait_ms == 120


def test_the_stall_dump_knobs_reach_the_server_config(monkeypatch, launched):
    """D3. The pairing tests above only prove a constant and a field EXIST --
    `main()`'s explicit keyword list is the hop that carries the value, and a
    knob it forgets is decoration (CLAUDE.md section 8). The detector is armed
    from these four; an unforwarded margin or floor means the operator's
    config.py value never reaches the thing that dumps."""
    monkeypatch.setattr(config, "MODEL_PATH", "/ckpt")
    monkeypatch.setattr(config, "STALL_DUMP", False)
    monkeypatch.setattr(config, "STALL_DUMP_MARGIN", 4.5)
    monkeypatch.setattr(config, "STALL_DUMP_PREFILL_FLOOR_S", 90.0)
    monkeypatch.setattr(config, "STALL_DUMP_DECODE_FLOOR_S", 7.5)

    from vaayu.server.__main__ import main
    assert main() == 0

    cfg = launched["cfg"]
    assert (cfg.stall_dump, cfg.stall_dump_margin, cfg.stall_dump_prefill_floor_s,
            cfg.stall_dump_decode_floor_s) == (False, 4.5, 90.0, 7.5)


def test_the_shipped_stall_defaults_cannot_silently_disable_the_arms():
    """Both floors must be > 0 and they are SEPARATE knobs: a non-positive gap
    is refused once per process and that refusal is rate-limited, so a 0 ships
    an instrument that is silently off. Checked against the TRACKED file, like
    the three above it."""
    tracked = tracked_defaults()
    assert tracked["STALL_DUMP"] is True, "the next hang must leave a frame"
    assert tracked["STALL_DUMP_MARGIN"] == 2.0, (
        "at 3.0 a 30k-position prefill tolerates 532-1698 s, above the "
        "369-602 s symptom window on 86.4 % of the measured trajectory")
    assert tracked["STALL_DUMP_PREFILL_FLOOR_S"] > 0
    assert tracked["STALL_DUMP_DECODE_FLOOR_S"] > 0
    assert tracked["STALL_DUMP_DECODE_FLOOR_S"] < tracked["STALL_DUMP_PREFILL_FLOOR_S"], (
        "a decode floor at the prefill floor's 600 s is ten minutes of token "
        "silence before any dump -- after Rudra's 300 s inter-chunk timeout has "
        "already given up (the defect the fourth knob exists to fix)")


def test_the_nvme_submission_caps_reach_the_server_config(monkeypatch, launched):
    """SQE-PLUG, the workaround for the CVE-2026-64017 hard-hang. The caps are
    applied to the persister during the load, so main() is the only path that
    can carry an operator's config.py value to them; unforwarded, a box the
    operator believes is mitigated runs uncapped (CLAUDE.md section 8)."""
    monkeypatch.setattr(config, "MODEL_PATH", "/ckpt")
    monkeypatch.setattr(config, "NVME_MAX_SQES_PER_ENTER", 2)
    monkeypatch.setattr(config, "NVME_MAX_CHUNKS_PER_WAVE", 2)

    from vaayu.server.__main__ import main
    assert main() == 0

    cfg = launched["cfg"]
    assert (cfg.nvme_max_sqes_per_enter, cfg.nvme_max_chunks_per_wave) == (2, 2)
