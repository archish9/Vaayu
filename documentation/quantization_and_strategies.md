# Quantization

Smaller weights mean fewer bytes to read per token. For streamed models this is one of the
largest speed improvements. EXL3 is the recommended and most tested format. Vaayu also
loads unquantized (BF16/FP16) safetensors, and some other formats that transformers can
load; it detects which it has from the files.

You can often download an EXL3 version of a model. To convert one yourself, from the
repository root with the environment active:

```bash
python quantize.py \
  --in_dir   /path/to/model \
  --out_dir  /path/to/model-exl3 \
  --work_dir /path/to/work \
  --bits     4.5
```

| flag | meaning |
|---|---|
| `--in_dir` | the original model |
| `--out_dir` | where to write the result |
| `--work_dir` | temporary files; delete afterwards |
| `--bits` | bits per weight. Lower is smaller and faster, with lower quality |
| `--resume` | continue an interrupted run |

`quantize.py` passes its options to ExLlamaV3's converter; `python quantize.py --help`
lists them all. Conversion needs the GPU, so stop the Vaayu server first.

Conversion takes a long time and needs disk space for the original, the result and the
temporary files. To run it in the background, add `--resume > quantize.log 2>&1 &` and
start it with `nohup`.

Then set `MODEL_PATH` to the output directory.
