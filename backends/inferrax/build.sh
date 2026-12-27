#!/bin/bash
# Keep the optional backend separate from Ramo's dependency-free Rust project.
set -euo pipefail
if [ "$#" -ne 2 ] || [ -z "$1" ] || [ -z "$2" ]; then
    echo 'Usage: bash build.sh INFERRAX_SOURCE BUILD_DIR' >&2
    exit 2
fi
if [ "$(uname -s)/$(uname -m)" != Darwin/arm64 ]; then
    echo 'Build on an Apple silicon Mac with Metal and the Xcode tools.' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd -P)
src=$(cd "$1" && pwd -P)
pin=122c14fdf2414d1f97b5277ca21e477320c1ff1d
head=$(git -C "$src" rev-parse HEAD)
changes=$(git -C "$src" status --porcelain --untracked-files=all)
if [ "$head" != "$pin" ] || [ -n "$changes" ]; then
    echo 'Use a clean checkout of the pinned Inferrax v0.1.1 source.' >&2
    exit 2
fi
mkdir -p "$2"
out=$(cd "$2" && pwd -P)
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$out/target}"
# Resolve the exact artifacts from this locked build. Do not select arbitrary
# matching rlibs that happen to be present in a reused Cargo target directory.
cargo build --manifest-path "$src/Cargo.toml" --lib --release --locked --offline \
    --jobs 2 --message-format=json-render-diagnostics > "$out/artifacts.jsonl"
python3 -B -I "$here/link.py" "$out"
