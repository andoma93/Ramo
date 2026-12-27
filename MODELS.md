# Local models and peer expert storage

Ramo 0.6.0 can generate text with a local checkpoint on a Mac. Its Python client can also borrow memory for one layer of a trained mixture-of-experts model. The provider holds bytes. The requesting Mac runs the router, attention, expert computation and sampling. No runtime, model, credentials or cloud account are needed on the lender beyond the regular desktop app.

## Set up one backend

Use Python 3.13 and a trusted local checkpoint. Download the [SDK wheel](https://github.com/andoma93/Ramo/releases/download/v0.6.0/ramo_sdk-0.6.0-py3-none-any.whl) and work in its folder. The first install needs internet access for Python packages. Generation uses the files you select and works offline.

**Apple silicon with Metal** supports local MLX Qwen3, Qwen3 MoE and Llama folders with `config.json`, `tokenizer.json` and `model*.safetensors`. Use an existing checkpoint with a built-in architecture. Custom Python model files are disabled.

```sh
python3.13 -m venv ramo-mlx
ramo-mlx/bin/python -m pip install './ramo_sdk-0.6.0-py3-none-any.whl[mlx]'
```

**CPU with llama.cpp** accepts a single GGUF v2 or v3 file. Use a CPU build. A source build needs a C++ compiler and CMake. The following example is for macOS.

```sh
python3.13 -m venv ramo-llama
export CMAKE_ARGS="-DGGML_METAL=OFF -DGGML_ACCELERATE=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF"
ramo-llama/bin/python -m pip install './ramo_sdk-0.6.0-py3-none-any.whl[llama]'
```

A virtual environment runs code with your account's privileges. Use only a trusted environment and trusted checkpoints on a local disk. The separate worker process runs with the same OS privileges. Choose a model that leaves room for macOS, the KV cache and working buffers. Keep weights and environments outside the repository. Close the model before removing its environment.

## Use the Mac window

1. Install the [Mac app](README.md#mac-app) and finish any active sessions. Select **Local model…** in the sidebar. Discovery and sharing can stay off.
2. Choose a backend, then select the Python environment **folder** created above and the local MLX folder or GGUF file. Enter a plain completion prompt such as `The capital of Italy is`.
3. For large 4-bit Qwen3 MoE models, enable **Read some Qwen3 MoE experts from disk**. The first half of the expert layers stay resident. The rest use read-only memory maps and gather the selected records from local storage for each forward pass. Disk traffic can slow down generation. This option requires affine 4-bit expert tensors with group size 64 and BF16 scales and biases.
4. Choose 1–128 tokens, allow local CPU use and, for MLX, allow Metal. Select **Generate**. Read the text, first-token delay, decode rate, generation time and MLX peak allocation, if available. Use **Stop** to interrupt. The app closes the worker after one request or three minutes. A new run requires fresh resource consent.

The window sends one bounded request to the selected Python environment through private pipes. Only the SDK can request storage for experts. The desktop provider cannot invoke either backend. The existing remote CPU benchmark still uses its own synthetic Mini MoE model.

## Compare one layer with and without a peer

Use a trusted network and a model you have permission to share. A provider can inspect its stored weights and infer expert selection from the byte ranges and timing. Never send private weights to a device you do not trust. Ramo sends no prompt, generated text, tokenizer, path or executable to the provider. The operating system may swap pages.

1. On the lender, select a trusted interface, set **Sharing limit** to at least 384 MiB and enable **Offer memory**. Keep the computer awake and unlocked. No Python installation is needed there.
2. On the requesting Mac, install the matching Ramo app under Applications. Set `MODEL_DIR` to the local Qwen3 MoE folder. Run the command below. For local generation only, omit `--expert-layer 0 --share-weights`.
3. Enter a prompt. After the local result, review the disclosure. Choose one trusted interface and provider. Compare the full fingerprints on both screens before confirming the request and choosing **Allow once** for **SDK application data**. This client has a fresh identity on every launch.
4. The SDK repeats the same generation, compares every output ID and checks that used storage returns to zero. A mismatch fails the comparison. A disconnect, timeout, invalid record or revocation terminates the operation. No automatic retry sends data to another provider.

```sh
ramo-mlx/bin/python -m ramo generate --backend mlx --model "$MODEL_DIR" \
  --cpu --gpu --stream-experts --max-tokens 8 --expert-layer 0 --share-weights
```

The layer number is zero-based. Choose a resident expert layer. A single bank must fit in one grant. Each of up to 256 experts may occupy up to 16 MiB. The client packs the three projections and their quantization parameters without changing precision. It stores one SHA-256 digest per expert locally. Before using any returned record it checks the exact length and digest. During a forward pass the client reads each distinct routed expert once, preserving the original router slot order. No expert cache persists between passes.

The bank starts on the requester. The experiment measures steady-state placement after uploading it. It cannot yet admit a model solely because another computer has more free memory. MLX-LM may evaluate one extra token ahead, so traffic includes that work. See the [API](sdk/README.md#generate-locally) for token-ID inputs and direct lease control.

## Measurements

The test uses one Apple M5 with 24 GB, MLX 0.33.0 and MLX-LM 0.32.2. The checkpoint is `mlx-community/Qwen3-30B-A3B-4bit`, revision `d388dead1515f5e085ef7a0431dd8fadf0886c57`. All 48 layers participate. In both modes the final 24 expert banks use local disk streaming. A fully resident load triggered memory pressure on this Mac and was stopped. The local baseline below measures this lower-memory configuration.

A test provider with a separate storage worker on the **same Mac** used the Wi-Fi interface and a real storage grant. Traffic stayed on the host. This measures SDK, process, serialization and storage costs. It cannot predict physical Wi-Fi or Thunderbolt performance.

The prompt was `The capital of Italy is`. Each mode ran one warm-up and ten fresh greedy completions of eight tokens. All local trials ran before moving layer zero to the provider. Each mode reports medians. Generation starts before tokenization and ends after decoding the final text. Decode speed measures seven token intervals after the first token. MLX peak covers allocations during generation. It excludes mapped files, other process memory and the provider.

| Mode | First token | Decode | Generation | MLX peak |
| --- | ---: | ---: | ---: | ---: |
| Local with disk streaming | 252.7 ms | 24.37 tokens/s | 543.1 ms | 8.49 GiB |
| Same settings, layer 0 experts in Ramo | 814.3 ms | 6.93 tokens/s | 1,825.1 ms | 8.17 GiB |

All 22 completions produced the same eight IDs. Model load took 2.25 s. Uploading the 128 experts took 2.32 s and occupied 324 MiB. The requester read 253.125 MiB per completion on average. Read calls and digest checks took 12.36 s in total across the eleven peer runs. Both endpoints reported zero bytes after release.

Moving the bank reduced measured MLX peak by 324 MiB and cut median decode speed by 72%. Total host memory also includes the provider's 324 MiB allocation. Shipping selected weights in the decode loop is expensive even on one host. This experiment provides no evidence of a speedup over resident inference or another distributed runtime.

### First generation and repeated use

A separate 32-token local check with the same prompt and streaming option gave 4.0 tokens/s in the Mac window, with 3.10 s to the first token. The app closes the worker after each run. Three requests in one fresh SDK session returned the same 32 IDs as one another. The first reached 5.64 tokens/s and the next two reached 21.19 and 22.36 tokens/s. First-token delays were 3.17 s, 447 ms and 276 ms. No KV state was reused. The OS file cache was uncontrolled. These observations illustrate startup variability and do not isolate its causes.

### Reproduce the storage test

The [opt-in integration test](agent/trained_test.go) checks the selected endpoints using temporary fingerprints, compares every output ID, and verifies allocation and release on both sides. To reproduce it, export `RAMO_SDK_PYTHON` for the installed MLX environment's interpreter, `RAMO_TEST_QWEN` for the checkpoint folder and `RAMO_SDK_AGENT` and `RAMO_WORKER` for the two executables in the installed app. Use absolute paths. Set `RAMO_TEST_LINK` to a trusted local interface ID from `ramo info`. This test advertises one temporary provider on that interface.

```sh
cd agent
RAMO_TEST_METAL=1 go test -count=1 -run '^TestTrainedExpertStorage$' -v -timeout 11m .
```

For an offline functional check with small generated weights, create a new model with [fixture.py](backends/fixture.py) and select it instead. Its timing and output have no relevance to language model quality.
