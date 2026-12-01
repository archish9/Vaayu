# Missing buffers

Some converted checkpoints leave out tensors the original model was trained with. Vaayu
notices at load and warns:

```
[Vaayu] WARNING: 62 persistent buffer(s) have no tensor in this checkpoint and keep their initial values (...)
```

The model still runs, but not exactly as trained. The case seen so far is an MoE routing
bias (`e_score_correction_bias`) missing from an EXL3 conversion, which changes which
experts are chosen.

## Should you fix it?

It is optional. In tests, adding the bias improved quality on average but made some
passages worse (from 9.7 % better to 6.2 % worse by perplexity). Try both on your own text.

## How to add the missing tensors

1. Load the model once with Vaayu.
2. Find the **original** model repository on Hugging Face (usually linked from the
   converted model's page).
3. From the repository root, with the environment active:

   ```bash
   python scripts/fetch_missing_buffers.py \
       --repo <org/original-model> \
       --checkpoint /path/to/your-model
   ```

   It downloads only the missing tensors, not the whole model. Set `HF_TOKEN` for gated
   repositories.
4. Restart the server. The warning is replaced by `Loaded N missing buffer(s)`.

The file is `splitted_model/vaayu_missing_buffers.safetensors`; delete it to undo. The
tensors carry the original model's license. With `DECODE_TOP_K = "auto"`, the next load
measures again.
