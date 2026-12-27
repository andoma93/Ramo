# Optional local model checks

For real checkpoints and the macOS model window, use [local model setup](../MODELS.md). For an offline MLX test checkpoint, run `python backends/fixture.py models/test` in the optional MLX environment after creating the parent directory. The destination must be new. This makes a small Qwen3 MoE fixture with deterministic, untrained 4-bit experts.

These standalone checks exercise [MLX](https://github.com/ml-explore/mlx) on Apple silicon and [llama.cpp](https://github.com/ggml-org/llama.cpp) via [llama-cpp-python](https://github.com/abetlen/llama-cpp-python) on CPU. The desktop and Python SDK do not require these packages. Neither adapter listens for connections or accepts weights from a peer.

The fixture is a two-layer FP32 Llama model with deterministic, untrained parameters. The script runs a NumPy reference and one backend in a child process with a 60-second timeout. The llama.cpp check creates a temporary GGUF file and removes it when finished. The MLX check uses the same tensors directly. This model is separate from the [network MoE experiment](../BENCHMARKS.md).

## Run on Apple silicon

Start in the repository root with Python 3.13, CMake and a C++ compiler. The first install downloads packages and may build llama.cpp. No trained model is needed.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
export CMAKE_ARGS="-DGGML_METAL=OFF -DGGML_ACCELERATE=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF"
python -m pip install -r backends/requirements.txt
python backends/check.py --backend mlx --model ramo-tiny-llama-v1 --cpu
python backends/check.py --backend llama --model ramo-tiny-llama-v1 --cpu
```

Choose the model and allow CPU use for each run. To opt in to a local MLX Metal comparison, add `--gpu` to the MLX command. GPU use through Ramo leases is unavailable. Use `--tokens` followed by 1–64 integers from 0 to 63 to change the input. The test checks finite logits, a maximum absolute error of 0.001 and identical top predictions at every position. It exits with an error on mismatch or timeout.

On an Apple M5, both CPU runs returned `[12, 57, 57, 57, 57, 0, 53, 5]` for the eight default inputs. The largest absolute differences from NumPy were 0.000000254 for MLX and 0.000146 for llama.cpp, rounded up. This check covers numerical compatibility on that fixture only. GPU, Vulkan and physical multi-computer execution remain unverified.
