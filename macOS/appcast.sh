#!/bin/sh
# Run only on the release Mac. No signing secret is read by this script.
set -eu
cd "$(dirname "$0")/.."
bin=dist/dependencies/Sparkle/bin
account=org.ramo.local.discovery.updates
version=$(plutil -extract CFBundleShortVersionString raw -o - macOS/Info.plist)
case "$version" in
    ''|*[!0-9.]*|.*|*.|*..*) echo "Invalid version" >&2; exit 1 ;;
esac
stage=$(mktemp -d "$PWD/dist/ramo-feed.XXXXXX")
trap 'rm -rf "$stage"' EXIT
base="Ramo-$version-arm64"
archive="$base.zip"
cp dist/Ramo-macOS.zip "$stage/$archive"
# Check the actual archive before asking for signing access. A stale build
# must never be published under a newer version's download URL.
unzip -p "$stage/$archive" Ramo.app/Contents/Info.plist > "$stage/archive.plist"
for field in CFBundleIdentifier CFBundleShortVersionString CFBundleVersion SUFeedURL SUPublicEDKey; do
    expected=$(plutil -extract "$field" raw -o - macOS/Info.plist)
    actual=$(plutil -extract "$field" raw -o - "$stage/archive.plist")
    if [ "$actual" != "$expected" ]; then
        echo "Rebuild Ramo before signing. Archive mismatch in $field." >&2
        exit 1
    fi
done
rm "$stage/archive.plist"
test "$(plutil -extract SUPublicEDKey raw -o - macOS/Info.plist)" = "$("$bin/generate_keys" --account "$account" -p)" || {
    echo 'The release key does not match the application.' >&2
    exit 1
}
"$bin/generate_appcast" --account "$account" --maximum-deltas 0 \
    --download-url-prefix "https://github.com/andoma93/Ramo/releases/download/v$version/" "$stage"
feed="$stage/appcast.xml"
"$bin/sign_update" --account "$account" --verify "$feed"
signature=$(xmllint --xpath 'string(//*[local-name()="enclosure"]/@*[local-name()="edSignature"])' "$feed")
"$bin/sign_update" --account "$account" --verify "$stage/$archive" "$signature"
grep -q "https://github.com/andoma93/Ramo/releases/download/v$version/$archive" "$feed"
grep -q '<sparkle:bundleIdentifier>org.ramo.local.discovery</sparkle:bundleIdentifier>' "$feed"
mkdir -p updates
cp "$feed" updates/appcast.xml
cp "$stage/$archive" "dist/$archive"
echo "Verified signed feed and update archive for version $version."
