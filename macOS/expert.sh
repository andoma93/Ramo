#!/bin/sh
# Build the fixed provider from pinned Apple silicon MLX headers and libraries.
# No Python interpreter, Python package or model is installed on the provider.
set -eu
cd "$(dirname "$0")/.."
app=$1
case "$app" in
    */Ramo.app) ;;
    *) echo 'Pass the staged Ramo.app path.' >&2; exit 1 ;;
esac
test "$(uname -m)" = arm64
cache=dist/dependencies
mkdir -p "$cache"
stage=$(mktemp -d "$cache/ramo-mlx.XXXXXX")
trap 'rm -rf "$stage"' EXIT

fetch() {
    file="$cache/$1"
    if [ ! -f "$file" ]; then
        curl -fsSL --proto '=https' --proto-redir '=https' --retry 2 \
            "https://files.pythonhosted.org/packages/$3/$1" -o "$stage/download"
        printf '%s  %s\n' "$2" "$stage/download" | shasum -a 256 -c -
        mv "$stage/download" "$file"
    fi
    printf '%s  %s\n' "$2" "$file" | shasum -a 256 -c -
}

metal=mlx_metal-0.33.0-py3-none-macosx_15_0_arm64.whl
fetch "$metal" fa23fed91f314ab5582aafc3aef731d16b4f0ac311322363fa604817cdbaa193 \
    40/38/cf323af2368b4475c7d61fec941e39c7d70f5c0f1d2908abbb3ee32209a7
unzip -q "$cache/$metal" 'mlx/include/*' mlx/lib/libmlx.dylib mlx/lib/mlx.metallib \
    'mlx_metal-*.dist-info/licenses/LICENSE' -d "$stage"

# Optional local GPU regression. Never bundle the test executable.
if [ "${RAMO_TEST_PREFILL:-0}" = 1 ]; then
    xcrun clang++ -std=c++20 -O2 -Wall -Wextra -Werror -arch arm64 \
        -mmacosx-version-min=15.0 -isystem "$stage/mlx/include" macOS/Tests/PrefillTests.cpp \
        -L"$stage/mlx/lib" -lmlx -Wl,-rpath,@executable_path/mlx/lib -o "$stage/test-prefill"
    "$stage/test-prefill"
fi
if [ "${RAMO_TEST_DEEPSEEK_Q4:-0}" = 1 ]; then
    xcrun clang++ -std=c++20 -O2 -Wall -Wextra -Werror -arch arm64 \
        -mmacosx-version-min=15.0 -isystem "$stage/mlx/include" macOS/Tests/DeepSeekQ4Tests.cpp \
        -L"$stage/mlx/lib" -lmlx -Wl,-rpath,@executable_path/mlx/lib -o "$stage/test-q4"
    "$stage/test-q4"
fi

helper="$app/Contents/Helpers/RamoExpert.app"
contents="$helper/Contents"
mkdir -p "$contents/MacOS" "$contents/Frameworks" "$contents/Resources"
cp macOS/ExpertWorker/Info.plist "$contents/"
cp "$stage/mlx/include/metal_cpp/LICENSE.txt" "$contents/Resources/Metal-CPP-LICENSE.txt"
cp "$stage"/mlx_metal-*.dist-info/licenses/LICENSE "$contents/Resources/MLX-Metal-LICENSE.txt"
cp "$stage/mlx/lib/libmlx.dylib" "$contents/Frameworks/"
cp "$stage/mlx/lib/mlx.metallib" "$contents/Resources/"
# MLX looks next to its dylib. Seal the shader as a resource in the same bundle.
ln -s ../Resources/mlx.metallib "$contents/Frameworks/mlx.metallib"
xcrun clang++ -std=c++20 -DNDEBUG -O2 -Wall -Wextra -Werror -arch arm64 \
    -mmacosx-version-min=15.0 -ffile-prefix-map="$PWD"=. -isystem "$stage/mlx/include" \
    macOS/ExpertWorker/main.cpp macOS/ExpertWorker/Checkpoint.mm macOS/ExpertWorker/LargeCheckpoint.mm -framework Foundation \
    -L"$stage/mlx/lib" -lmlx \
    -Wl,-rpath,@executable_path/../Frameworks -o "$contents/MacOS/ramo-expert"
codesign --force --sign - --timestamp=none "$contents/Frameworks/libmlx.dylib"
codesign --force --sign - --timestamp=none --entitlements macOS/ExpertWorker/Worker.entitlements "$helper"
codesign --verify --deep --strict "$helper"
codesign -d --entitlements :- "$helper" 2>/dev/null | python3 -c '
import plistlib, sys
if plistlib.loads(sys.stdin.buffer.read()) != {"com.apple.security.app-sandbox": True}:
    raise SystemExit("Unexpected expert sandbox entitlements")
'
