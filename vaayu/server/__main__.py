"""./venv/bin/python -m vaayu.server

No flags: every value comes from `config.py` (shadowed by an optional,
gitignored `config_local.py`). See `README.md` in this directory.

One model, loaded once at boot. There is no hot-swap: a Vaayu load costs minutes
(pinning, slab arena, NVMe warmup, expert-cache sizing), so swapping a model is a
process restart. This is the one thing exllamav3-server.py does that must not be
copied.
"""
from . import config, logs
from .app import ServerConfig, create_app


def main() -> int:
    if not config.MODEL_PATH:
        raise SystemExit("MODEL_PATH is empty -- set it in vaayu/server/config.py "
                         "(or in vaayu/server/config_local.py, which is gitignored)")

    cfg = ServerConfig(
        model_path=config.MODEL_PATH, device=config.DEVICE,
        queue_depth=config.QUEUE_DEPTH, max_batch_size=config.MAX_BATCH_SIZE,
        batch_wait_ms=config.BATCH_WAIT_MS,
        host=config.HOST, port=config.PORT,
        kv_cache_mode=config.KV_CACHE_MODE,
        drafter_model_path=config.DRAFTER_MODEL_PATH,
        served_model_name=config.SERVED_MODEL_NAME,
        enable_prefix_cache=config.ENABLE_PREFIX_CACHE,
        max_pinned_layers=config.MAX_PINNED_LAYERS,
        prefill_chunk_size=config.PREFILL_CHUNK_SIZE,
        use_prompt_lookup=config.USE_PROMPT_LOOKUP,
        draft_tokens=config.DRAFT_TOKENS,
        prefix_compress=config.PREFIX_COMPRESS,
        enable_kv_persist=config.ENABLE_KV_PERSIST,
        kv_persist_dir=config.KV_PERSIST_DIR,
        kv_persist_sync=config.KV_PERSIST_SYNC,
        auto_prefix_match=config.AUTO_PREFIX_MATCH,
        max_seq_len=config.MAX_SEQ_LEN,
        kv_spill=config.KV_SPILL,
        kv_spill_dir=config.KV_SPILL_DIR,
        enable_expert_usage=config.ENABLE_EXPERT_USAGE,
        attn_implementation=config.ATTN_IMPLEMENTATION,
        prefix_sessions=config.PREFIX_SESSIONS,
        keep_awake=config.KEEP_AWAKE,
        pin_engine_threads=config.PIN_ENGINE_THREADS,
        decode_top_k=config.DECODE_TOP_K,
        decode_top_k_budget=config.DECODE_TOP_K_BUDGET,
        delete_original=config.DELETE_ORIGINAL,
        log_dir=config.LOG_DIR, capture_stdio=config.CAPTURE_STDIO,
        log_rotate_mb=config.LOG_ROTATE_MB,
        require_session_id=config.REQUIRE_SESSION_ID,
        require_exclusive_gpu=config.REQUIRE_EXCLUSIVE_GPU,
        exclusive_gpu_min_mib=config.EXCLUSIVE_GPU_MIN_MIB,
        exclusive_gpu_wait_s=config.EXCLUSIVE_GPU_WAIT_S,
        enable_thinking=config.ENABLE_THINKING,
        default_stream=config.DEFAULT_STREAM,
        sse_keepalive_s=config.SSE_KEEPALIVE_S,
        nvme_max_sqes_per_enter=config.NVME_MAX_SQES_PER_ENTER,
        nvme_max_chunks_per_wave=config.NVME_MAX_CHUNKS_PER_WAVE,
        stall_dump=config.STALL_DUMP,
        stall_dump_margin=config.STALL_DUMP_MARGIN,
        stall_dump_prefill_floor_s=config.STALL_DUMP_PREFILL_FLOOR_S,
        stall_dump_decode_floor_s=config.STALL_DUMP_DECODE_FLOOR_S,
        ram_cache_budget=(None if config.RAM_CACHE_BUDGET_GB is None
                          else int(config.RAM_CACHE_BUDGET_GB * 1024 ** 3)))

    import uvicorn

    # `log_config=` and not the default: uvicorn's access line carries the
    # PEER's address, `capture_stdio` tees it into server.log, and
    # documentation/server.md tells users to zip that folder and mail it.
    # `uvicorn_log_config()` is uvicorn's own config plus one filter that
    # replaces the address with `local`/`remote` (todo.md LOG-FOLDER-PEER-IP).
    # The access log itself stays ON -- it is the only record of a request that
    # never reached a route.
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port,
                log_level="info", log_config=logs.uvicorn_log_config())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
