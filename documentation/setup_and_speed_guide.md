# Setup and hardware guide

From a fresh clone to a running server, then the hardware settings that affect speed.

**Needs:** Linux x86-64, an NVIDIA GPU, CUDA Toolkit 12.x or 13.x on `PATH`, gcc/g++,
Python 3.12 and an NVMe SSD.

## Before you start: give Vaayu the machine

Vaayu decides at load how much to keep in VRAM and RAM, from what is free then. Anything
another process holds becomes weight read from disk on every token. Recorded cost of
keeping nothing in VRAM: 13× slower (small dense), 2× (streamed MoE), 1.27× (70B dense).

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv   # who holds VRAM
free -g                                                                     # who holds RAM
```

- Stop what you find. If you free memory after Vaayu has started, restart Vaayu.
- The server refuses to start while another compute process holds GPU memory, and prints
  the commands that free it. Your desktop does not count. Set
  `REQUIRE_EXCLUSIVE_GPU = False` to share deliberately.
- Containers with `restart=unless-stopped` return after every reboot. Use
  `docker compose down`, or `docker update --restart=no <container>`.

## Part 1: Install

```bash
git clone https://github.com/archish9/Vaayu.git
cd Vaayu
uv venv venv --python 3.12 --seed     # --seed is required
source venv/bin/activate
bash install.sh
```

Without [uv](https://docs.astral.sh/uv/), create the environment with
`python3.12 -m venv venv`; the script then uses `pip`. Name it `venv`, because the service
installer expects that.

The script compiles `flash-attn` and `exllamav3`, which takes several minutes. If it runs
out of memory, use `MAX_JOBS=4 bash install.sh`. Do not use
`pip install -r requirements.txt` on its own: those two packages need a specific order.

## Part 2: The `vaayu_rust` extension

The fast disk reader is a prebuilt package that `install.sh` already installs. To check or
upgrade it:

```bash
python -c "import vaayu_rust; print('ok')"
uv pip install -U "vaayu-rust>=0.3.0"      # or: pip install -U ...
```

A `[VAAYU-IO] WARNING` at load that names the installed `vaayu_rust` means it is too old;
upgrade it, because Vaayu falls back to a slower read path.

## Part 3: Point Vaayu at a model

Download a model to a local directory. EXL3-quantized models stream fastest
([quantization](quantization_and_strategies.md)). On first load Vaayu writes a per-layer
copy under `splitted_model/`, so leave room for a second copy.

Create `vaayu/server/config_local.py`:

```python
MODEL_PATH = "/path/to/your-model"
```

Start from the repository root:

```bash
python -m vaayu.server
```

When it says it is running, check it with `curl localhost:9999/health`. If it will not
start, run `python -m vaayu.server.diagnose`. Next: [server reference](server.md).

## Part 4: Hardware settings that affect speed

### GPU slot

Use the motherboard's top x16 slot, wired directly to the CPU. Lower slots often run at
x4, which makes loading weights onto the GPU much slower.

```bash
nvidia-smi -q | grep -A 10 "Link Width"
```

`Current` should match `Max` (16x on a full slot). Check while the GPU is busy, because
some systems lower the link when idle. To move a card: power off, unplug, move it, boot,
check again.

### NVMe settings

```bash
sudo bash scripts/vaayu_optimize_os.sh /path/to/your/model
```

This sets the disk's I/O scheduler to `none` (it stays after reboot) and turns off drive
power saving (APST) until the next reboot. The scheduler is the one that matters; APST made
no measured difference.

Check:

```bash
cat /sys/block/nvme0n1/queue/scheduler     # should show [none]
```

Replace `nvme0n1` with your drive.
