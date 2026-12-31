"""Measure local, offline MLX generation on twelve or sixteen 512-token tasks.

Use MLX-LM 0.32.2, a trusted local mlx-community/Qwen3-4B-Instruct-2507-4bit
snapshot and an existing Docker grading image. Generation timing excludes
loading, warm-up, tokenization and grading. This is a local model check only.
It cannot establish an OpenCode or cluster speedup.
"""

import argparse
import contextlib
import glob
import hashlib
import io
import json
import os
from pathlib import Path
import time

import coder_holdout
import coder_transfer
import coder_validation
import native_coder
import quality_trials


MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
DIGEST = "2a73c6c248601ab904e035548abd8e6abb65ea27dcb5f342fb0a8910eb44173f"
CAP = 512
STANDARD = ("Complete the task in full. Write clean, correct code using plain loops and built-ins. "
            "Preserve original input and carefully handle ordering, ties, duplicates and boundaries. "
            "Use a short docstring with complexity if requested. No extra commentary.")
CONCISE = ("Write a correct and concise Python solution. Follow the requested return types and ordering "
           "exactly. Use exactly one short one-line docstring with complexity if requested. No other comments, "
           "examples, imports or explanation. Return only code.")


def checkpoint(directory):
    root = Path(directory).expanduser().resolve(strict=True)
    file = root / "model.safetensors"
    # MLX-LM loads every model*.safetensors file. A snapshot can link into
    # the local Hugging Face blob cache, but must have exactly the pinned file.
    if (not root.is_dir() or glob.has_magic(str(root)) or not file.is_file()
            or list(root.glob("model*.safetensors")) != [file]):
        raise ValueError("Invalid local checkpoint.")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if (config.get("model_type") != "qwen3" or config.get("model_file") is not None
            or config.get("quantization", {}).get("bits") != 4):
        raise ValueError("Expected the four-bit Qwen3 checkpoint.")
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("Wrong checkpoint digest.")
    return root


def runtime(root):
    # Apply offline mode before loading MLX-LM and its Hub dependencies.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from mlx_lm import load
    from mlx_lm.generate import batch_generate
    from mlx_lm.sample_utils import greedy_sampler

    model, tokenizer = load(str(root), trust_remote_code=False,
                            tokenizer_config={"trust_remote_code": False, "local_files_only": True})

    def generate(inputs, cap):
        return batch_generate(model, tokenizer, inputs, max_tokens=cap,
                              sampler=greedy_sampler, return_token_ids=True)

    return tokenizer, generate


def measure(prompts, encode, generate):
    inputs = [encode(p) for p in prompts]
    if len(inputs) != 4 or any(not 1 <= len(ids) <= 1536 for ids in inputs):
        raise ValueError("Expected four bounded inputs.")
    start = time.monotonic_ns()
    result = generate(inputs, CAP)
    elapsed = max(1, round((time.monotonic_ns() - start) / 1e6))
    rows = []
    for text, tokens, prompt in zip(result.texts, result.token_ids, inputs, strict=True):
        # MLX-LM batch_generate omits EOS and includes the final token when
        # stopped by the length limit. Never count EOS as generated code.
        if not isinstance(text, str) or not text.strip() or not 1 <= len(tokens) <= CAP:
            raise ValueError("Invalid generation result.")
        rows.append(dict(text=text, completion_tokens=len(tokens), prompt_tokens=len(prompt),
                         finish="length" if len(tokens) == CAP else "stop", placement="local"))
    return elapsed, rows


def totals(tasks, elapsed):
    counts = native_coder.total(tasks, elapsed)
    return dict(**counts, solved_per_minute=round(counts["solved"] * 60000 / elapsed, 6))


def run(directory, image, concise, *, transfer=False):
    digest, _ = quality_trials.resolve_image(image)
    tokenizer, generate = runtime(checkpoint(directory))
    instruction = CONCISE if concise else STANDARD

    def encode(prompt):
        return tokenizer.apply_chat_template([dict(role="system", content=instruction),
                                              dict(role="user", content=prompt)],
                                             add_generation_prompt=True, tokenize=True)

    generate([encode("Reply OK")], 10)
    suites = {"public": (quality_trials.workload(CAP), None),
              "holdout": (coder_holdout.PROMPTS, coder_holdout),
              "validation": (coder_validation.PROMPTS, coder_validation)}
    if transfer:
        suites["transfer"] = (coder_transfer.PROMPTS, coder_transfer)
    measured = {key: measure(prompts, encode, generate) for key, (prompts, _) in suites.items()}
    groups = {}
    for key, (prompts, dataset) in suites.items():
        elapsed, rows = measured[key]
        if dataset is None:
            grades = quality_trials.score_group(CAP, rows, elapsed, digest)["tasks"]
            details = [dict(grade, completion_tokens=row["completion_tokens"], prompt_tokens=row["prompt_tokens"],
                            placement="local") for grade, row in zip(grades, rows, strict=True)]
        else:
            details = [coder_holdout.grade(digest, name, row, dataset=dataset)
                       for name, row in zip(dataset.TASKS, rows, strict=True)]
        groups[key] = dict(prompt_digest=quality_trials.prompt_digest(prompts), details=details,
                           **totals(details, elapsed))

    def combine(keys):
        return totals([task for key in keys for task in groups[key]["details"]],
                      sum(groups[key]["elapsed_ms"] for key in keys))

    return dict(model=MODEL, weights_sha256=DIGEST, profile="concise" if concise else "standard",
                cap=CAP, batch_size=4, timing="local_mlx_generation_only", groups=groups,
                summary=combine(groups), new_tasks=combine(("holdout", "validation")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True, help="Local snapshot directory")
    parser.add_argument("--image", required=True, help="Existing local Linux Python image")
    parser.add_argument("--concise", action="store_true")
    parser.add_argument("--transfer", action="store_true", help="Also score four independent tasks.")
    args = parser.parse_args(argv)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            report = run(args.model, args.image, args.concise, transfer=args.transfer)
    except (ValueError, KeyError, TypeError, ImportError, AttributeError, OSError, RuntimeError):
        parser.error("Check the local model, MLX-LM version, generated receipts and Docker image.")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
