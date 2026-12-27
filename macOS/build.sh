#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
sh macOS/sparkle.sh
cargo build --offline --locked --release --bin ramo-worker
(cd agent && go mod download && go mod verify && go build -mod=readonly -trimpath -buildvcs=false -ldflags="-s -w" -o ../dist/ramo-agent .)
python3 agent/licenses.py
sparkle=dist/dependencies/Sparkle
stage=$(mktemp -d dist/ramo-build.XXXXXX)
trap 'rm -rf "$stage"' EXIT
app="$stage/Ramo.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Frameworks" "$app/Contents/Resources"
sh macOS/expert.sh "$app"
ditto --noextattr --norsrc "$sparkle/Sparkle.framework" "$app/Contents/Frameworks/Sparkle.framework"
cp "$sparkle/LICENSE" "$app/Contents/Resources/Sparkle-LICENSE.txt"
cp LICENSE "$app/Contents/Resources/Ramo-LICENSE.txt"
cp dist/THIRD_PARTY.txt "$app/Contents/Resources/"
cp brand/Ramo.icns brand/Mark.png "$app/Contents/Resources/"
cp dist/ramo-agent "$app/Contents/MacOS/"
cp "${CARGO_TARGET_DIR:-target}/release/ramo-worker" "$app/Contents/MacOS/"
for helper in ramo-agent ramo-worker; do
    codesign --force --sign - --timestamp=none "$app/Contents/MacOS/$helper"
done
plutil -lint macOS/Info.plist
cp macOS/Info.plist "$app/Contents/Info.plist"
xcrun swiftc -swift-version 5 -parse-as-library -target "$(uname -m)-apple-macosx14.0" \
    -O -warnings-as-errors -module-name Ramo -file-prefix-map "$PWD"=. \
    -F "$sparkle" -framework Sparkle -Xlinker -rpath -Xlinker @executable_path/../Frameworks \
    macOS/Sources/*.swift -o "$app/Contents/MacOS/Ramo"
codesign --force --sign - --timestamp=none "$app"
codesign --verify --deep --strict "$app"
ditto -c -k --keepParent --norsrc "$app" "$stage/Ramo-macOS.zip"
if [ -e dist/Ramo.app ]; then
    mv dist/Ramo.app "$stage/previous.app"
fi
mv "$app" dist/Ramo.app
mv "$stage/Ramo-macOS.zip" dist/Ramo-macOS.zip
echo "Ready in dist/Ramo.app and dist/Ramo-macOS.zip"
