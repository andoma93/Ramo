# Use Ramo in OpenCode

The default **ramo** profile answers short questions on one or two Apple silicon Macs, or runs DeepSeek on a Mac with a [Linux AMD GPU provider](../../linux-vulkan/README.md). It uses the [Ramo app's model permissions](../../CLUSTER_MODELS.md). A separate Python server is unnecessary. The profile targets **OpenCode 1.18.35**. Check [OpenCode provider settings](https://opencode.ai/docs/providers/) if you use a different release.

The [Ramo Agents source preview](AGENT_TASKS.md) adds [parallel OpenCode child sessions](AGENT_TASKS.md#run-independent-opencode-subagents), **ramo-team** for two perspectives on one question and a batch client for separate tasks. **A selected worker can read the entire prompt**, including conversation history or explicitly shared file contents. Use these modes only with a cluster you trust with that text. The default profile remains **ramo**.

For code tasks with longer replies, the [isolated DeepSeek Q4 profile](AGENT_TASKS.md#longer-answers-with-q4) supports up to 512 reply tokens per child. It requires a source build and verified Q4 experts. Use the [quality benchmark](QUALITY.md) to compare correctly solved tasks per minute alongside latency, truncation and answer parity.

For [Qwen Coder](QWEN_CODER.md) select **ramo-coder** for 7B or [**ramo-qwen35** for 9B](QWEN_CODER.md#use-qwen35-9b) in the source preview. It can distribute concurrent text requests across an Apple silicon Mac and Linux AMD providers using Ramo's own connection. Each provider sees the full conversation for its assignment.

## Connect

1. Ramo 0.39.0 supports the default profile. For a cluster, install Ramo on both computers and set up mutual trust. In **Cluster models** enable and prepare the same model on each Mac. On Linux use **Settings → DeepSeek V2 Lite · AMD GPU**. Select a [cluster](../../RESOURCES.md#create-a-cluster) on the requesting Mac. Ramo can run locally or select one eligible member with at least 2 GiB of capacity. See [automatic routing](../../CLUSTER_MODELS.md#automatic-routing).
2. Select a trusted network and enable **Settings → OpenCode → Enable OpenCode**. Keep Ramo open. The service listens only on `127.0.0.1:19427`. Programs on that Mac can submit requests while access is active. The opt-in persists. Turn off OpenCode access from the same panel to end requests.
3. To use the dedicated [profile](opencode.json) without changing your default provider, start in an empty directory and point `OPENCODE_CONFIG` at this file. From the repository root, try the following in a terminal.

```sh
profile="$PWD/integrations/opencode/opencode.json"
(
  cd "$(mktemp -d)" || exit 1
  OPENCODE_CONFIG="$profile" opencode run --agent ramo \
    --model ramo/deepseek-v2-lite-chat-bf16 "What is 2 + 2?"
)
```

For Qwen, select `ramo/qwen3-30b-a3b-instruct-2507-8bit`. Enable the model on each computer you want to use. You can also merge just `provider.ramo` and `agent.ramo` from the profile into your existing OpenCode configuration. Keep your current provider entries. Choose the **ramo** agent and a **Ramo** model. The profile disables automatic titles and summaries for the dedicated session.

## Default profile limits

- Text only, one generation at a time, greedy decoding. The agent has no tool permissions. It cannot inspect a repository, edit files or run commands. Paste a short snippet to discuss it.
- Up to 448 input tokens including the system message, project instructions, formatting and conversation history. Replies can contain 64 tokens. Start a fresh session or use an empty working directory if the context is too long. Ramo rejects oversized inputs.
- OpenCode can store sessions locally and load other settings or plugins. Review that configuration before using private code. Split generation sends intermediate values to the trusted computer. Treat them as sensitive.
- OpenCode's provider list is static. To check which models Ramo has enabled locally, run `curl --noproxy '*' http://127.0.0.1:19427/v1/models`. An enabled model may still need verification or preparation. A successful response does not imply a provider is online.
- Ramo accepts JSON requests at `POST /v1/chat/completions`, with streaming or a single response. The endpoint accepts local non-browser clients only. Keep the port private. Closing Ramo, disconnecting the network or withdrawing access stops the service. No hosted fallback is configured by the Ramo profile.
