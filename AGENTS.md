# Working on Vaayu

Vaayu streams LLM weights from NVMe through host RAM to run inference within a limited VRAM budget. Its user-facing entry point is the OpenAI-compatible HTTP server.

Read [CLAUDE.md](CLAUDE.md) for the repository's engineering rules. Check [todo.md](todo.md) for active work and [todo-backlog.md](todo-backlog.md) for parked items, closed work, and previously measured performance ideas. Verify historical claims against the current source and any measurements relevant to your task.

## Development

- On the supported Linux x86-64 CUDA host, create a Python 3.12 environment with `uv venv --python 3.12 --seed`, activate it with `source .venv/bin/activate`, then run `bash install.sh`. The installer puts PyTorch in place before compiling CUDA dependencies. See the [setup guide](documentation/setup_and_speed_guide.md).
- To serve a checkpoint, set its path in the gitignored `vaayu/server/config_local.py` and run `python -m vaayu.server`. Keep machine-specific paths there. See the [server guide](documentation/server.md).
- From the repository root, run a focused test with `python -m pytest tests/test_server_config_passthrough.py`, or run the suite with `python -m pytest`. Keep discovery scoped to `tests/` as configured in `pytest.ini`. For on-device acceptance, check the relevant test's checkpoint and hardware requirements.

## Making changes

- Derive inference behavior from checkpoint structure, tensor layout, and device capabilities. Check how a change affects dense and MoE models, quantized and unquantized weights, and CPU and CUDA execution.
- Trace a serving change from `vaayu/server/config.py` or the request schema through `app.py` and `engine.py` to the affected inference code. Verify that a client can trigger the behavior. Report performance with the measured model, configuration, and workload.
- Follow the task-ledger workflow in [CLAUDE.md](CLAUDE.md). Keep plans, investigations, and run results in the gitignored `docs/` directory. Preserve the actionable conclusion in the tracked ledger. Put user-facing guidance in [documentation/](documentation/README.md).
- The Linux `vaayu_rust` I/O extension is maintained in a separate private repository and distributed as a wheel. Consult the native-extension section of [CLAUDE.md](CLAUDE.md) before changing that dependency.
