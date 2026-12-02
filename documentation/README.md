# Vaayu documentation

Start with the [project overview](../README.md) if you are new.

## Using Vaayu

| page | what is in it |
|---|---|
| [Setup and hardware guide](setup_and_speed_guide.md) | preparing the machine, installing, GPU slot and SSD settings, first start |
| [Server reference](server.md) | endpoints, settings, request fields, curl examples, agent integration, troubleshooting |
| [Settings measurements](../vaayu/server/README.md) | maintainer notes: the measurements behind each default |
| [Tuning guide](TUNING.md) | which settings to change for which workload |
| [Parameter reference](parameters.md) | the Python library arguments and what each does |
| [Quantization](quantization_and_strategies.md) | converting a model to EXL3 |
| [Remote access](remote-access.md) | running as a service, reaching it over Tailscale |
| [Missing buffers](missing_buffers.md) | what the "persistent buffer(s) have no tensor" warning means and how to fix it |

## How it works

| page | what is in it |
|---|---|
| [Architecture](architecture.md) | layer streaming, pinning, residency tiers, caches |
| [MoE expert-aware streaming](moe_expert_aware_streaming.md) | reading only the routed experts |
| [Speculative decoding](speculative_decoding_and_moe.md) | draft and verify |

## Reference and history

You do not need these to use Vaayu.

| page | what is in it |
|---|---|
| [Log field reference](log_reference.md) | every field in the run logs, for debugging |
| [history/](history/) | old development records and an Apple Silicon design note (not a supported platform). Figures and file names there are out of date |
