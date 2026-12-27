"""Count expert selections on independent public prompts for local mixed precision."""

import argparse
import json
import os
from pathlib import Path

CALIBRATION = (
    "An effective way to organize a neighborhood library is to",
    "Thick clouds covered the mountain pass as the hikers prepared to",
    "Write three concise test cases for a function that reverses a string.",
    "Describe the relationship between a circle's diameter and its circumference.",
    "A museum has twenty rooms. If each room contains five paintings, the total is",
    "La struttura di una cellula vegetale si distingue per",
    "Explain how a compiler translates source code into machine instructions.",
    "In the early morning the baker lined up trays of pastry and began to",
    "Give two examples of renewable energy sources and describe their limitations.",
    "Translate into German: The package should arrive before the first day of school.",
    "A good way to compare the cost of two train routes is",
    "List the steps required to create a new table with a primary key in SQL.",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true", required=True)
    parser.add_argument("--gpu", action="store_true", required=True)
    parser.add_argument("--cache-mib", type=int, default=6000)
    args = parser.parse_args()
    if args.output.exists() or not 32 <= args.cache_mib <= 65536:
        parser.error("Use a new output file and a cache size of 32–65536 MiB.")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    from ramo._mlx import MLXBackend

    model = MLXBackend(args.model.resolve(), 2048, stream=True, expert_cache_mib=args.cache_mib,
                       async_experts=True, adaptive_cache=True)
    counts = [[0] * 128 for _ in range(48)]

    def observe(layer, route):
        for expert in route:
            counts[layer][expert] += 1

    try:
        model.experimental_decode(fused=True)
        for block in model.model.model.layers:
            block.mlp.switch_mlp.observe = observe
        for prompt in CALIBRATION:
            for _ in model.tokens(model.encode(prompt), 32):
                pass
    finally:
        model.close()
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(counts, file)


if __name__ == "__main__":
    main()
