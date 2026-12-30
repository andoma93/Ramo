#!/bin/sh
# Compile both variants once. The deployed helper only needs the Vulkan loader.
set -eu
out=${1:?Pass an output directory}
src=$(dirname "$0")/matvec.comp
mkdir -p "$out"
tmp=$(mktemp -d "$out/shaders.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
glslangValidator -V --target-env vulkan1.1 --vn ramoPortable -o "$tmp/portable.hpp" "$src"
glslangValidator -V --target-env vulkan1.1 -DWAVE64 --vn ramoWave64 -o "$tmp/wave.hpp" "$src"
glslangValidator -V --target-env vulkan1.1 --vn ramoRouted -o "$tmp/routed.hpp" "$(dirname "$0")/routed.comp"
cat "$tmp/portable.hpp" "$tmp/wave.hpp" "$tmp/routed.hpp" > "$tmp/matvec_spv.hpp"
mv "$tmp/matvec_spv.hpp" "$out/matvec_spv.hpp"
