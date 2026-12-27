#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
sh macOS/sparkle.sh
sparkle=dist/dependencies/Sparkle
stage=$(mktemp -d dist/ramo-build.XXXXXX)
trap 'rm -rf "$stage"' EXIT
app="$stage/Ramo.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Frameworks" "$app/Contents/Resources"
ditto --noextattr --norsrc "$sparkle/Sparkle.framework" "$app/Contents/Frameworks/Sparkle.framework"
cp "$sparkle/LICENSE" "$app/Contents/Resources/Sparkle-LICENSE.txt"
cp LICENSE "$app/Contents/Resources/Ramo-LICENSE.txt"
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
