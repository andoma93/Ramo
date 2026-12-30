#!/bin/sh
# Build the same deterministic offline converter used by the Linux provider.
set -eu
cd "$(dirname "$0")/.."
out=${1:-dist}
mkdir -p "$out"
xcrun clang++ -std=c++20 -O3 -ffp-contract=off -fstack-protector-strong \
    -Wall -Wextra -Werror -fobjc-arc -framework Foundation \
    linux-vulkan/q4_pack.cpp macOS/ExpertWorker/LargeCheckpoint.mm macOS/ExpertWorker/Checkpoint.mm -o "$out/ramo-pack-q4"
