#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
out=${1:-dist}
test "$(uname -s)" = Linux && test "$(uname -m)" = x86_64
mkdir -p "$out"
build=$(mktemp -d "$out/build-vulkan.XXXXXXXX")
trap 'rm -rf "$build"' EXIT
sh linux-vulkan/build-device.sh "$build"
compile() {
    "${CXX:-c++}" -std=c++20 -O3 -ffp-contract=off -fstack-protector-strong \
        -Wall -Wextra -Werror -pthread -I"$build" "$@"
}
for object in checkpoint device stage stream; do
    compile -c "linux-vulkan/$object.cpp" -o "$build/$object.o"
done
compile linux-vulkan/main.cpp "$build/"*.o -lvulkan -lcrypto -o "$build/ramo-vulkan"
install -m 755 "$build/ramo-vulkan" "$out/ramo-vulkan"
compile linux-vulkan/q4_pack.cpp "$build/checkpoint.o" -lcrypto -o "$build/ramo-pack-q4"
install -m 755 "$build/ramo-pack-q4" "$out/ramo-pack-q4"
if [ "${2:-}" = test ]; then
    for target in device stage stream; do
        compile "linux-vulkan/${target}_test.cpp" "$build/$target.o" -lvulkan -o "$build/test-$target"
        if [ "$target" = device ]; then
            "$build/test-device" --software --head
        else
            "$build/test-$target"
        fi
    done
    compile -DRAMO_SOFTWARE_TEST linux-vulkan/main.cpp "$build/"*.o -lvulkan -lcrypto -o "$build/test-vulkan"
    test "$("$build/test-vulkan" --probe)" = RAMO_SOFTWARE_TEST
    test "$("$build/test-vulkan" --probe-q4)" = RAMO_SOFTWARE_TEST
    if [ -n "${RAMO_TEST_DEEPSEEK:-}" ]; then
        python3 -IB linux-vulkan/verify-agent.py --helper "$build/test-vulkan" --checkpoint "$RAMO_TEST_DEEPSEEK"
    fi
    if "$out/ramo-vulkan" --probe 2>/dev/null; then
        echo 'A software GPU was accepted as a production provider.' >&2
        exit 1
    fi
fi
