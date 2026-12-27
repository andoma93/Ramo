# Local GGUF hardware trial

Run everything on the computer being measured. Use one trusted local GGUF, the matching Ramo agent and a Python environment with this SDK and a GPU-enabled build of `llama-cpp-python` 0.3.38. The trial uses local model workers. It never selects a link, browses for peers or downloads weights. Both consent flags are required.

Set `GGUF_FILE` and `RAMO_AGENT` to the local files. Run this from the checkout root. For an installed SDK, omit `PYTHONPATH=sdk`. Choose fewer partial layers than the model can offload.

```sh
PYTHONPATH=sdk python -B -m ramo.hardware_trial \
  --model "$GGUF_FILE" --agent "$RAMO_AGENT" --cpu --gpu \
  --partial-layers 8 --threads 4 --max-tokens 8 --jobs 4 --repetitions 3
```

- **Linux with a discrete AMD GPU** requires one unambiguous DRM card using `amdgpu` and readable `mem_info_vram_total` and `mem_info_vram_used`. On an RX 580, verify the installed board and runtime independently. A PCI label alone cannot confirm the exact board or driver support. The trial leaves at least 512 MiB or one eighth of VRAM free, whichever is larger. It samples optional GPU temperature and power via hwmon about every 250 ms during measured trials. The values describe the device and can include unrelated work. Short peaks can be missed.
- **Apple silicon** uses the live host budget once for unified memory. Separate VRAM, temperature and power remain `null`. If available, `pmset` reports CPU speed and scheduler limits before and after the trial. These percentages do not measure temperature.
- **Headroom** is checked before work. Each worker's host estimate is the rounded-up GGUF size plus 512 MiB. Two workers must fit, and Linux additionally checks space for one GPU copy. Context buffers and runtime costs can exceed the estimate. After single-worker trials the command can wait up to 15 seconds for host memory to be released, without relaxing the requirement or replaying jobs.

The JSON report covers the fixed public prompt `The capital of Italy is`. The trial runs CPU, full GPU offload and partial GPU offload in that order. Each mode gets one warm-up followed by 3–10 measured repetitions. Full placement requires a native loader report of all layers offloaded. Every generation must return exactly the same nonempty token IDs. Failure exits nonzero and withholds the ranking.

`ranking` orders the single-worker modes by median generated tokens per second including first-token delay. Inspect per-run `ttft_ms`, `decode_tps` and `elapsed_ms` separately. The independent-job comparison uses the CPU and full-offload workers with fresh KV caches. It alternates one-worker and scheduled batches of 2–16 copies of the same prompt. Check `independent.allocations` and `mixed_batches` to see whether both workers received jobs. The scheduler may leave a slow worker idle. These results apply to the tested checkpoint, settings and prompt only.
