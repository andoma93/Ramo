#!/bin/sh
# Package the existing Apple silicon build. Publish only after a read-only check.
set -eu
export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C
umask 022
cd "$(dirname "$0")/.."
. macOS/signing.sh
configure_signing

fail() {
    printf '%s\n' "$1" >&2
    exit 1
}

source_app=dist/Ramo.app
suffix=
if [ "$signing_mode" = unnotarized ]; then
    source_app=dist/Ramo-unnotarized.app
    suffix=-unnotarized
fi
[ -d "$source_app" ] && [ ! -L "$source_app" ] && [ ! -L dist ] ||
    fail "Build $source_app before packaging."
version=$(plutil -extract CFBundleShortVersionString raw -o - "$source_app/Contents/Info.plist")
case "$version" in
    ''|*[!0-9.]*|.*|*.|*..*) fail "Invalid bundle version." ;;
esac
output="dist/Ramo-$version-arm64$suffix.dmg"
[ ! -d "$output" ] && [ ! -L "$output" ] || fail "Unexpected destination type."
[ "$(lipo -archs "$source_app/Contents/MacOS/Ramo")" = arm64 ] ||
    fail "The Ramo executable must be arm64 only."
verify_app "$source_app"
if [ "$signing_mode" = release ]; then
    xcrun stapler validate "$source_app"
fi

stage=$(mktemp -d "$PWD/dist/ramo-dmg.XXXXXX")
payload="$stage/payload"
volume="$stage/volume"
image="$stage/Ramo.dmg"

trap cleanup_image_stage EXIT
trap 'exit 1' HUP INT TERM

mkdir "$payload" "$volume"
ditto --norsrc --noextattr --noacl "$source_app" "$payload/Ramo.app"
find "$payload/Ramo.app" -type f \( -name .DS_Store -o -name '._*' \) -delete
ln -s /Applications "$payload/Applications"
codesign --verify --deep --strict "$payload/Ramo.app"

# Copy files as the current user into our own blank image. This avoids
# prompting for administrator access to preserve source ownership.
size_kib=$(du -sk "$payload" | awk '{ print $1 }')
size_mib=$((32 + 2 * (size_kib / 1024 + 1)))
writable="$stage/working.dmg"
hdiutil create -quiet -size "${size_mib}m" -volname Ramo -fs HFS+ "$writable"
hdiutil attach -quiet -nobrowse -noautoopen -mountpoint "$volume" "$writable"
ditto --noextattr --norsrc --noacl "$payload/Ramo.app" "$volume/Ramo.app"
ln -s /Applications "$volume/Applications"
hdiutil detach -quiet "$volume"
hdiutil convert -quiet "$writable" -format UDZO -o "$image"
if [ "$signing_mode" != adhoc ]; then
    codesign --force --sign "$signing_hash" --timestamp --identifier org.ramo.local.discovery.dmg "$image"
    codesign --verify --strict -R="$signing_requirement" "$image"
fi
if [ "$signing_mode" = release ]; then
    notarize "$image" "$image"
    codesign --verify --strict -R="$signing_requirement" "$image"
    spctl --assess --type open --context context:primary-signature "$image"
fi
hdiutil verify "$image"
hdiutil attach -quiet -readonly -nobrowse -noautoopen -mountpoint "$volume" "$image"

[ -d "$volume/Ramo.app" ] && [ ! -L "$volume/Ramo.app" ] ||
    fail "Missing application in the mounted image."
[ -L "$volume/Applications" ] && [ "$(readlink "$volume/Applications")" = /Applications ] ||
    fail "Invalid Applications link."
# HFS+ may add its own hidden bookkeeping directories.
unexpected=$(find "$volume" -mindepth 1 -maxdepth 1 \
    ! -name Ramo.app ! -name Applications ! -name .fseventsd \
    ! -name .Trashes ! -name .metadata_never_index ! -name .Spotlight-V100 -print)
[ -z "$unexpected" ] || fail "Unexpected content in the mounted image."
expert=Contents/Helpers/RamoExpert.app/Contents
for item in Contents/MacOS/Ramo Contents/MacOS/ramo-agent Contents/MacOS/ramo-worker Contents/_CodeSignature/CodeResources \
    Contents/Resources/Ramo.icns Contents/Resources/Mark.png \
    "$expert/MacOS/ramo-expert" "$expert/Frameworks/libmlx.dylib" "$expert/Frameworks/mlx.metallib"; do
    cmp "$payload/Ramo.app/$item" "$volume/Ramo.app/$item"
done
verify_app "$volume/Ramo.app"
if [ "$signing_mode" = release ]; then
    xcrun stapler validate "$volume/Ramo.app"
    syspolicy_check distribution "$volume/Ramo.app"
fi
hdiutil detach -quiet "$volume"

mv -f "$image" "$output"
printf 'Ready in %s (%s)\n' "$output" "$signing_mode"
