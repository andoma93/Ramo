#!/bin/sh
# Run only on the release Mac. No signing secret is read by this script.
set -eu
cd "$(dirname "$0")/.."
. macOS/signing.sh
configure_signing
[ "$signing_mode" = release ] || signing_error 'Only notarized Developer ID releases can generate updates.'
bin=dist/dependencies/Sparkle/bin
account=org.ramo.local.discovery.updates
version=$(plutil -extract CFBundleShortVersionString raw -o - macOS/Info.plist)
case "$version" in
    ''|*[!0-9.]*|.*|*.|*..*) echo "Invalid version" >&2; exit 1 ;;
esac
stage=$(mktemp -d "$PWD/dist/ramo-feed.XXXXXX")
volume="$stage/volume"
feed_dir="$stage/feed"
trap cleanup_image_stage EXIT
trap 'exit 1' HUP INT TERM
mkdir "$volume" "$feed_dir"
base="Ramo-$version-arm64"
archive="$base.zip"
cp dist/Ramo-macOS.zip "$feed_dir/$archive"
# Check the actual ZIP and DMG before accessing the Sparkle signing identity.
image="dist/$base.dmg"
codesign --verify --strict -R="$signing_requirement" "$image"
xcrun stapler validate "$image"
ditto -x -k "$feed_dir/$archive" "$stage/unpacked"
verify_app "$stage/unpacked/Ramo.app"
xcrun stapler validate "$stage/unpacked/Ramo.app"
syspolicy_check distribution "$stage/unpacked/Ramo.app"
# A valid team signature alone cannot rule out a stale image from another build.
hdiutil attach -quiet -readonly -nobrowse -noautoopen -mountpoint "$volume" "$image"
[ -d "$volume/Ramo.app" ] && [ ! -L "$volume/Ramo.app" ] || signing_error 'Missing app in DMG.'
verify_app "$volume/Ramo.app"
xcrun stapler validate "$volume/Ramo.app"
diff -qr --no-dereference "$stage/unpacked/Ramo.app" "$volume/Ramo.app" ||
    signing_error 'The DMG and Sparkle ZIP contain different apps.'
hdiutil detach -quiet "$volume"

# Check the actual archive before asking for signing access. A stale build
# must never be published under a newer version's download URL.
for field in CFBundleIdentifier CFBundleShortVersionString CFBundleVersion SUFeedURL SUPublicEDKey; do
    expected=$(plutil -extract "$field" raw -o - macOS/Info.plist)
    actual=$(plutil -extract "$field" raw -o - "$stage/unpacked/Ramo.app/Contents/Info.plist")
    if [ "$actual" != "$expected" ]; then
        echo "Rebuild Ramo before signing. Archive mismatch in $field." >&2
        exit 1
    fi
done
test "$(plutil -extract SUPublicEDKey raw -o - macOS/Info.plist)" = "$("$bin/generate_keys" --account "$account" -p)" || {
    echo 'The release key does not match the application.' >&2
    exit 1
}
"$bin/generate_appcast" --account "$account" --maximum-deltas 0 \
    --download-url-prefix "https://github.com/andoma93/Ramo/releases/download/v$version/" "$feed_dir"
feed="$feed_dir/appcast.xml"
"$bin/sign_update" --account "$account" --verify "$feed"
signature=$(xmllint --xpath 'string(//*[local-name()="enclosure"]/@*[local-name()="edSignature"])' "$feed")
"$bin/sign_update" --account "$account" --verify "$feed_dir/$archive" "$signature"
grep -q "https://github.com/andoma93/Ramo/releases/download/v$version/$archive" "$feed"
grep -q '<sparkle:bundleIdentifier>org.ramo.local.discovery</sparkle:bundleIdentifier>' "$feed"
mkdir -p updates
cp "$feed" updates/appcast.xml
cp "$feed_dir/$archive" "dist/$archive"
echo "Verified signed feed and update archive for version $version."
