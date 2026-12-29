# Run a local Ramo API

Ramo serves one checkpoint on `127.0.0.1`. A local app can use the OpenAI client with a custom base URL. Inference uses your computer and any provider you explicitly select at startup. The API does not call a cloud model. The desktop app does not open an HTTP port.

## Start locally

1. [Install the SDK and a backend](../MODELS.md#set-up-one-backend). For this example use a local MLX Qwen3 MoE checkpoint and set `MODEL_DIR` to its directory.
2. In your terminal create a temporary local key. Run your API client from the same environment or provide that value in the client's local key setting. Keep it private. Do not use a cloud API key.
3. Start the server and wait for **Ramo ready**. Each request gets fresh conversation state. Stop with Control-C and unset the key when finished.

```sh
export RAMO_API_KEY="$(ramo-mlx/bin/python -c 'import secrets; print(secrets.token_urlsafe(32))')"
ramo-mlx/bin/python -m ramo serve --backend mlx --model "$MODEL_DIR" \
  --cpu --gpu --stream-experts --resident-layers 10
```

For a local-only test in one terminal, append `&` to the server command, run the client in that shell, then use `fg` and Control-C to stop Ramo. Run `unset RAMO_API_KEY` when finished. A second terminal needs the same key, which you can supply using your own secret manager.

For CPU inference with GGUF use `ramo-llama/bin/python -m ramo serve --backend llama --model "$GGUF_FILE" --cpu`. Optional `--gpu --gpu-layers -1` requires a working GPU backend. For dense MLX models omit both expert streaming options.

For streamed Qwen3 MoE on this Mac, replace `--resident-layers 10` with `--expert-cache-mib 3240` to keep a shared local pool across requests. Optionally add `--async-experts`. Choose a budget within available memory. This mode excludes peer delegation. Authenticated `GET /v1/cluster` includes cumulative `expert_cache` counters while the pool is active. The counters expose aggregate usage across requests. Only give the key to clients you trust with this information. HTTP callers cannot change the pool size or loading policy.

With a positive local expert cache, the operator can also set `--adaptive-cache`. The worker applies its [memory policy](../MODELS.md#adapt-the-cache-to-available-memory) between requests. The configured ceiling remains unchanged. Read `active_bytes` and `resizes` inside `expert_cache` to track the active allocation. The API client cannot change these settings.

For cached local 4-bit Qwen3-30B-A3B on Apple silicon, choose the execution mode when starting the server. You can combine mapped layers, native Metal, the two retention options and packed experts. Adaptive Metal, experimental Metal and mixed precision each run separately. Omit the following flags for standard cached MLX decoding. HTTP clients cannot change modes or supply weight files.

- `--adaptive-metal` automatically selects Metal optimizations and adjusts expert retention as the topic changes. The loaded checkpoint verifies bounded speculative continuations from token sequences in the current request. No additional model is downloaded. Speculative token history is discarded between requests.
- `--experimental-metal` enables the [device router, predictive reads and fused kernel](../METAL.md) together.
- `--mapped-layers N` maps 1–47 layers. The minimum budget is 324 MiB per mapped layer plus 32 MiB for the shared pool.
- `--native-metal` enables native Metal execution and can run with mapped layers.
- `--reserve-round` leaves room for one decode pass of new experts when the cache is large enough.
- `--prefill-guard` uses frequency and recency to limit how many experts gain protected status as each layer processes the prompt.
- `--packed-experts PATH` opens a [trusted local `.ramopack` file](README.md) prepared from the original 4-bit checkpoint. Keep the checkpoint available too.
- `--mixed-experts PATH` opens a [local sidecar](README.md) with lower-precision cold experts. The original model remains required. Allow at least 324 MiB of cache. The reduced precision can change responses.

All these options require `--backend mlx --cpu --gpu --stream-experts` and a positive `--expert-cache-mib` budget. All exclude peer delegation. Check available memory before loading the model.

| Client setting | Value |
| --- | --- |
| Base URL | `http://127.0.0.1:8080/v1` |
| API key | Value of `RAMO_API_KEY`, 16–256 printable ASCII characters without spaces |
| Model | `ramo` unless started with `--name` |
| Temperature | `0` or omitted |
| Tools and automatic retries | Off |

With the optional `openai` Python client installed in your client environment, try a public test prompt.

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key=os.environ["RAMO_API_KEY"], max_retries=0)
for event in client.chat.completions.create(
    model="ramo", messages=[{"role": "user", "content": "What is the capital of Italy?"}],
    max_tokens=16, stream=True,
):
    if event.choices:
        print(event.choices[0].delta.content or "", end="", flush=True)
print()
```

## Add a provider

Only the requester needs the checkpoint and Python. On the other Apple silicon Mac, select a trusted network and check for at least 768 MiB of [sharing capacity](../RESOURCES.md#choose-a-limit). On the requester, [pair the provider and enable SDK & benchmarks](README.md#use-one-computer-identity). Keep the app open with the same network selected. Use `ramo --persistent info` to identify a selected interface. Use the same key setup as above. Run this command in the foreground so you can select the provider and compare fingerprints if prompted.

```sh
ramo-mlx/bin/python -m ramo serve --backend mlx --model "$MODEL_DIR" \
  --cpu --gpu --stream-experts --resident-layers 10 --link "$LINK_ID" \
  --auto-stage 2 --target-mib 600 --share-weights --share-activations
```

**Use only trusted clients, providers and public test prompts.** When a stage is attached the peer receives model weights and hidden states for every request. These states can reveal tokens. The provider retains the attention cache during generation. A provider can return incorrect results. The HTTP client cannot choose peers, paths, workloads or permissions.

Ramo [sizes the stage](../MODELS.md#choose-a-stage-automatically) once before upload. A local decision closes the unused grant. A remote decision uses the same stage for all requests until shutdown, expiry or revocation. A failed transfer or interrupted model operation stops this runtime. Start a new session to replan. The default request is 600 seconds. Add `--unlimited` after `serve` to request an open-ended grant from a [trusted computer](README.md#stay-connected-to-a-trusted-provider). For a temporary caller, put `--temporary` before `serve`. Each client holding the local bearer key can use this grant through the runtime.

## Supported requests

Send `Authorization: Bearer` followed by the local key on every endpoint. Use native clients with `Content-Type: application/json` and a known content length for POST. Browser origins are rejected. The server handles one request at a time. A disconnected stream can finish its bounded generation before the next request.

| Method and path | Behavior |
| --- | --- |
| `GET /health` | Readiness of the current runtime |
| `GET /v1/models` | The configured public alias, without a model path |
| `POST /v1/completions` | One text `prompt` |
| `POST /v1/chat/completions` | Text `messages`. MLX Qwen3 accepts an optional system message and alternating user and assistant messages ending with a user. Thinking is disabled in the prompt template. Other models accept one user message as raw text. |
| `GET /v1/cluster` | Runtime counters, remote layer count and the placement decision recorded at startup. No peer identities, prompts or output. |

Both generation endpoints require `model` and support `stream`, `stream_options.include_usage`, `n=1`, `temperature=0` and either `max_tokens` or `max_completion_tokens`. The output limit defaults to 64 and can be set from 1 to 1024. The context defaults to 2048 tokens, configurable with `--context`. The prompt after formatting must fit in 32 KiB of UTF-8. Each JSON body must fit in 128 KiB. Streamed text arrives as server-sent events ending in `[DONE]` on success. A stream interrupted by an error is incomplete.

This is a subset of the API. Tools, multimodal content, structured output, the Responses API and sampling controls beyond greedy decoding are unsupported. Unsupported parameters return an error. Ramo suppresses HTTP access logs. Local applications and terminal software may keep their own history.
