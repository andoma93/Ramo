"""Generate a small, untrained Qwen3 MoE checkpoint offline for MLX integration tests."""

import argparse
import json
import os
from pathlib import Path


def create(output: Path) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.qwen3_moe import Model, ModelArgs
    from mlx_lm.utils import save_config, save_model
    from tokenizers import Tokenizer, models, pre_tokenizers

    words = ["<pad>", "<unk>", "<bos>", "<eos>", "The", "capital", "of", "Italy", "is", "Rome", "."]
    words.extend(f"word{i}" for i in range(len(words), 256))
    vocab = {word: i for i, word in enumerate(words)}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.add_special_tokens(words[:4])

    config = dict(
        architectures=["Qwen3MoeForCausalLM"], model_type="qwen3_moe",
        num_hidden_layers=2, hidden_size=128, intermediate_size=128, moe_intermediate_size=128,
        num_attention_heads=2, num_key_value_heads=1, head_dim=64,
        num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1, mlp_only_layers=[],
        norm_topk_prob=True, rms_norm_eps=1e-6, rope_theta=1000000.0, max_position_embeddings=2048,
        hidden_act="silu", tie_word_embeddings=False, vocab_size=len(words),
        bos_token_id=vocab["<bos>"], eos_token_id=vocab["<eos>"], pad_token_id=vocab["<pad>"],
        torch_dtype="bfloat16", quantization=dict(group_size=64, bits=4, mode="affine"),
    )
    tokenizer_config = dict(
        tokenizer_class="PreTrainedTokenizerFast", model_max_length=config["max_position_embeddings"],
        pad_token="<pad>", unk_token="<unk>", bos_token="<bos>", eos_token="<eos>",
    )

    # Keep every matrix, including the routers, on the same 4-bit format.
    with mx.stream(mx.cpu):
        mx.random.seed(42)
        model = Model(ModelArgs.from_dict(config))
        model.set_dtype(mx.bfloat16)
        nn.quantize(model, **config["quantization"])
        mx.eval(model.parameters())
        output.mkdir(mode=0o700, exist_ok=False)
        save_model(output, model)
    save_config(config, output / "config.json")
    tokenizer.save(str(output / "tokenizer.json"))
    (output / "tokenizer_config.json").write_text(json.dumps(tokenizer_config, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New local directory under an existing parent")
    args = parser.parse_args()
    try:
        create(args.output)
    except FileExistsError:
        parser.error("Choose a new directory. Existing files and directories are never overwritten.")
    print("Created an untrained two-layer MLX checkpoint and a 256-token vocabulary.")


if __name__ == "__main__":
    main()
