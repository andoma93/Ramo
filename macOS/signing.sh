#!/bin/sh
# Sourced by the three packaging steps. Normal development needs no credentials.
signing_error() {
    printf '%s\n' "$1" >&2
    exit 1
}

configure_signing() {
    signing_mode=adhoc
    if [ -z "${RAMO_DEVELOPER_ID+x}${RAMO_TEAM_ID+x}${RAMO_NOTARY_PROFILE+x}${RAMO_SIGN_ONLY+x}" ]; then
        return
    fi
    case "${RAMO_SIGN_ONLY:-0}" in
        0) signing_mode=release
           [ -n "${RAMO_NOTARY_PROFILE:-}" ] || signing_error 'Set RAMO_NOTARY_PROFILE for notarization.' ;;
        1) signing_mode=unnotarized
           [ -z "${RAMO_NOTARY_PROFILE:-}" ] || signing_error 'Unset RAMO_NOTARY_PROFILE for signing only.' ;;
        *) signing_error 'RAMO_SIGN_ONLY must be 0 or 1.' ;;
    esac
    [ -n "${RAMO_TEAM_ID:-}" ] || signing_error 'Set RAMO_TEAM_ID.'
    case "$RAMO_TEAM_ID" in
        *[!A-Z0-9]*) signing_error 'Invalid RAMO_TEAM_ID.' ;;
    esac
    [ "${#RAMO_TEAM_ID}" = 10 ] || signing_error 'Set a ten-character RAMO_TEAM_ID.'
    case "${RAMO_DEVELOPER_ID:-}" in
        "Developer ID Application: "?*" ($RAMO_TEAM_ID)") ;;
        *) signing_error 'Set RAMO_DEVELOPER_ID to the full Developer ID Application name for this team.' ;;
    esac
    # Match the entire certificate name and pin the selected identity for this invocation.
    signing_hash=$(/usr/bin/security find-identity -v -p codesigning | python3 -c '
import os, re, sys
matches = [m[1] for line in sys.stdin
           if (m := re.fullmatch(r"\s*\d+\) ([0-9A-Fa-f]{40}) \"(.*)\"\s*", line))
           and m[2] == os.environ["RAMO_DEVELOPER_ID"]]
if len(matches) != 1:
    raise SystemExit("Expected one valid matching Developer ID Application identity in Keychain.")
print(matches[0])
')
    signing_requirement="anchor apple generic and certificate leaf[subject.OU] = \"$RAMO_TEAM_ID\" and certificate leaf[field.1.2.840.113635.100.6.1.13] exists"
}

# Use --deep only for verification. Preserve Sparkle Downloader's own entitlements.
# https://sparkle-project.org/documentation/sandboxing/
sign_code() {
    codesign --force --sign "$signing_hash" --timestamp --options runtime "$@"
}

sign_app() (
    app=$1
    if [ "$signing_mode" = adhoc ]; then
        for helper in ramo-agent ramo-worker; do
            codesign --force --sign - --timestamp=none "$app/Contents/MacOS/$helper"
        done
        codesign --force --sign - --timestamp=none "$app"
        return
    fi
    expert="$app/Contents/Helpers/RamoExpert.app"
    sparkle="$app/Contents/Frameworks/Sparkle.framework"
    version="$sparkle/Versions/B"
    sign_code "$expert/Contents/Frameworks/libmlx.dylib"
    sign_code --entitlements macOS/ExpertWorker/Worker.entitlements "$expert"
    sign_code "$version/XPCServices/Installer.xpc"
    sign_code --preserve-metadata=entitlements "$version/XPCServices/Downloader.xpc"
    sign_code "$version/Autoupdate"
    sign_code "$version/Updater.app"
    sign_code "$sparkle"
    for helper in ramo-agent ramo-worker; do
        sign_code --identifier "org.ramo.local.discovery.$helper" "$app/Contents/MacOS/$helper"
    done
    sign_code "$app"
)

verify_app() (
    app=$1
    codesign --verify --deep --strict "$app"
    if [ "$signing_mode" = adhoc ]; then
        codesign -dv "$app" 2>&1 | grep -qx 'Signature=adhoc' ||
            signing_error 'Set the signing variables again to package a distribution build.'
        return
    fi
    expert="$app/Contents/Helpers/RamoExpert.app"
    sparkle="$app/Contents/Frameworks/Sparkle.framework"
    version="$sparkle/Versions/B"
    codesign --verify --strict --all-architectures -R="$signing_requirement" \
        "$expert/Contents/Frameworks/libmlx.dylib" "$expert" \
        "$version/XPCServices/Installer.xpc" "$version/XPCServices/Downloader.xpc" \
        "$version/Autoupdate" "$version/Updater.app" "$sparkle" \
        "$app/Contents/MacOS/ramo-agent" "$app/Contents/MacOS/ramo-worker" "$app"
    codesign -d --entitlements - --xml "$expert" 2>/dev/null | python3 -c '
import plistlib, sys
if plistlib.loads(sys.stdin.buffer.read()) != {"com.apple.security.app-sandbox": True}:
    raise SystemExit("Unexpected expert sandbox entitlements")
'
)

# The first argument is an uploadable archive, the second is the item to staple.
notarize() (
    [ "$signing_mode" = release ] || signing_error 'Notarization requires release mode.'
    result="$stage/notary-result.plist"
    status=0
    xcrun notarytool submit "$1" --keychain-profile "$RAMO_NOTARY_PROFILE" \
        --wait --output-format plist > "$result" || status=$?
    request=$(plutil -extract id raw -o - "$result" 2>/dev/null || true)
    printf 'Apple notarization request %s\n' "${request:-unavailable}"
    [ "$status" -eq 0 ] && [ "$(plutil -extract status raw -o - "$result")" = Accepted ] ||
        signing_error 'Notarization failed. Inspect the submission with notarytool log.'
    xcrun stapler staple "$2"
    xcrun stapler validate "$2"
)

cleanup_image_stage() {
    # Also handle interruption while hdiutil is still attaching the image.
    if [ -d "$volume" ] && [ "$(stat -f %d "$volume")" != "$(stat -f %d "$stage")" ]; then
        hdiutil detach "$volume" -quiet ||
            signing_error "Could not detach the verification volume. Kept the temporary directory at $stage."
    fi
    rm -rf "$stage"
}
