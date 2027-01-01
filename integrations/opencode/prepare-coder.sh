#!/bin/sh
# Install only the runtime for an existing, verified Qwen Coder model.
set -eu
umask 077
root="$HOME/.ramo-coder"
model=qwen2.5-coder-7b-instruct-q4_k_m.gguf
digest=509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c
if [ "${1:-}" = --qwen35 ]; then
  shift
  model=qwen3.5-9b-q4_k_m.gguf
  digest=03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8
fi
[ "$#" -le 1 ] || { echo 'Usage: prepare-coder.sh [--qwen35] [archive]' >&2; exit 1; }
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64)
    arch=macos-arm64
    checksum() { shasum -a 256 -c -; }
    runtime=b43bb212f0c573e2912521107c1ab6cabb42ea26773da54722c3e62f9c7b2814 ;;
  Linux-x86_64)
    arch=ubuntu-vulkan-x64
    checksum() { sha256sum -c -; }
    runtime=0f0ccbd9046249daf5d5681dc1dedc1f33760c69e7df5c1c119193ae718ebf7d ;;
  *) echo 'Use an Apple silicon Mac or an x86-64 Linux computer with Vulkan.' >&2; exit 1 ;;
esac
test -d "$root" && test ! -L "$root" && test -f "$root/$model" && test ! -L "$root/$model" || {
  echo "Place the official $model file in ~/.ramo-coder first." >&2; exit 1;
}
cd "$root"
printf '%s  %s\n' "$digest" "$model" | checksum
test ! -e b13837 && test ! -L b13837 || { echo 'Runtime folder already exists. No changes made.' >&2; exit 1; }
stage=$(mktemp -d .runtime.XXXXXXXX)
trap 'rm -rf -- "$stage"' EXIT
file=llama-b13837-bin-$arch.tar.gz
if [ "$#" -eq 1 ]; then
  cp "$1" "$stage/archive"
else
  curl -fsSL --proto '=https' --proto-redir '=https' --retry 3 "https://github.com/ggml-org/llama.cpp/releases/download/b13837/$file" -o "$stage/archive"
fi
printf '%s  %s\n' "$runtime" "$stage/archive" | checksum
mkdir "$stage/files"
tar -xzf "$stage/archive" -C "$stage/files" --strip-components=1
test -x "$stage/files/llama-server" && test ! -L "$stage/files/llama-server" || exit 1
chmod -R go-w "$stage/files"
mv "$stage/files" b13837
echo 'Verified runtime prepared. Model permission is separate.'
