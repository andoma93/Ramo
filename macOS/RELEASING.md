# Release guide

Only the maintainer signs and publishes official builds. A normal build needs no private key.

Publish every Mac release, including a preview, through the signed Sparkle update feed by default. Use a manual-only release only when the maintainer explicitly requests that exception for that version. Publishing a DMG on GitHub alone does not deliver an update. Leave each user's automatic check, download and restart preferences unchanged.

## Before publishing

- Build on Apple silicon. Keep the bundle identifier stable. Increase both the short version and the integer build number in [Info.plist](Info.plist). Sparkle compares build numbers. Match `appVersion` in [discovery.go](../agent/discovery.go) and the [SDK version](../sdk/pyproject.toml) to the short version.
- Use the dedicated Sparkle signing identity in the macOS login Keychain. Keep a secure backup outside this repository. Only the public verification key belongs in the app. A lost signing key can strand existing installations.
- Forks must replace the bundle identifier, keychain account, public verification key, feed URL and GitHub download prefix before distribution. A separate fork should never subscribe to the official update channel.
- Public releases require both [Apple Developer ID signing and notarization](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution) and a separate Sparkle signature. Keep the release Keychain on a trusted Mac. Build from a reviewed checkout, outside the CI runner account.

## Choose a build

Run commands from the repository root. Stop on any error. Keep local builds and release artifacts in separate checkouts because the local and release commands use the same output names.

| Mode | App and disk image | Apple submission | Sparkle update |
| --- | --- | --- | --- |
| Local development | Ad hoc app, unsigned DMG | None | Blocked |
| Signing only | Developer ID app and DMG with `unnotarized` in the filenames | None | Blocked |
| Release | Developer ID app and DMG, both with stapled tickets | App archive and DMG | Signed ZIP and feed |

### Local development

No signing identity or notary credentials are needed. The ZIP is for local checks only.

```sh
unset RAMO_DEVELOPER_ID RAMO_TEAM_ID RAMO_SIGN_ONLY RAMO_NOTARY_PROFILE
sh macOS/build.sh
sh macOS/dmg.sh
```

### Select a Developer ID

Use an Apple silicon Mac with the [build tools](../GUIDE.md#build-on-a-mac) and full Xcode selected. Install the [Developer ID Application certificate](https://developer.apple.com/help/account/certificates/create-developer-id-certificates/) with its private key in your Keychain. Apple Distribution and Developer ID Installer certificates cannot sign this release. A secure timestamp requires internet access even in signing-only mode.

In the release terminal, list available identities and enter the full Developer ID Application name between the quotes, including the team suffix but omitting the quotes. Then enter the ten-character team identifier by itself. Keep both values local.

```sh
security find-identity -v -p codesigning
printf 'Full Developer ID Application name\n'
read -r RAMO_DEVELOPER_ID
printf 'Team identifier\n'
read -r RAMO_TEAM_ID
export RAMO_DEVELOPER_ID RAMO_TEAM_ID
```

[The signing script](signing.sh) requires exactly one valid matching identity for the selected team. It signs nested components first, including MLX, the sandboxed expert, [Sparkle and its services](https://sparkle-project.org/documentation/sandboxing/), the agent and the memory worker. It signs the outer app last. The code uses hardened runtime and secure timestamps. Verification checks the team and the expert’s sandbox entitlements.

### Signing only

After selecting the identity, run this optional check in a subshell. It leaves `dist/Ramo-unnotarized.app` and `dist/Ramo-<version>-arm64-unnotarized.dmg`. It creates no update ZIP. Keep these files private and rebuild in release mode for distribution.

```sh
(
  set -e
  unset RAMO_NOTARY_PROFILE
  export RAMO_SIGN_ONLY=1
  sh macOS/build.sh
  sh macOS/dmg.sh
)
```

### Set up notarization

Choose a local profile name. Run the following once for a new profile. Enter the Apple account and app-specific password only at the interactive prompts from [Apple’s notary tool](https://developer.apple.com/documentation/security/customizing-the-notarization-workflow). Select the same team as the signing identity. Keep passwords, keys and submission logs out of the repository and CI.

```sh
printf 'Keychain profile name\n'
read -r RAMO_NOTARY_PROFILE
export RAMO_NOTARY_PROFILE
xcrun notarytool store-credentials "$RAMO_NOTARY_PROFILE"
```

For an existing profile, repeat only the first three lines. The profile name selects credentials stored in Keychain.

## Prepare a release

Select the Developer ID and Keychain profile in the same terminal first. The following commands submit the signed app archive and disk image to Apple. Each submission waits for acceptance.

```sh
(
  set -e
  unset RAMO_SIGN_ONLY
  : "${RAMO_DEVELOPER_ID:?Select a Developer ID}"
  : "${RAMO_TEAM_ID:?Select a team}"
  : "${RAMO_NOTARY_PROFILE:?Select a Keychain profile}"
  xcrun notarytool history --keychain-profile "$RAMO_NOTARY_PROFILE" >/dev/null
  cargo test --locked --offline
  sh macOS/test.sh
  sh macOS/build.sh
  export RAMO_WORKER="$PWD/dist/Ramo.app/Contents/MacOS/ramo-worker"
  (cd agent && go test -count=1 -timeout 120s ./...)
  sh macOS/dmg.sh
  sh macOS/appcast.sh
)
```

1. [Build](build.sh) signs the app, submits a temporary ZIP, staples the accepted ticket to the app and checks distribution policy. It then creates `dist/Ramo-macOS.zip` from the stapled app.
2. [Package](dmg.sh) signs and submits the final compressed DMG, staples its ticket and checks the signature, Gatekeeper assessment and mounted app.
3. [Generate the update](appcast.sh) verifies both tickets and compares the extracted ZIP app with the app on the read-only disk image. It checks the bundle and version against the source before using [Sparkle’s release tools](https://sparkle-project.org/documentation/publishing/). Approve Keychain access locally if needed. The script checks the public key, signs the ZIP and feed, and verifies both. Keep the generated XML byte-for-byte intact. Do not edit the ZIP after signing.

If Apple rejects a submission, use its request identifier to inspect the log privately. If the terminal closed before printing the identifier, check `xcrun notarytool history --keychain-profile "$RAMO_NOTARY_PROFILE"`.

```sh
printf 'Notarization request identifier\n'
read -r request
xcrun notarytool log "$request" --keychain-profile "$RAMO_NOTARY_PROFILE"
```

### First upgrade from an ad hoc build

Keep the existing bundle identifier, Sparkle public key, signing account and feed URL. Increase both version fields. Test a new installation from the downloaded DMG and an in-place Sparkle upgrade from a previous ad hoc build on a separate test account. Check that the upgraded app launches, retains the expected peer fingerprint and reconnects to a test peer. macOS may ask to confirm Keychain access after the signing identity changes. Stop and investigate an unexpected fingerprint before granting trust again.

## Publish in order

1. Commit and push the source after reviewing the diff. Leave the existing feed unchanged. Wait for all three desktop CI jobs at the exact source commit. For cross-platform releases, download both archives as raw artifacts and compare their SHA-256 digests with GitHub before attaching them. Include all desktop packages in the checksum list.
2. Create a GitHub release tagged with a lowercase `v` followed by the short version. Attach the versioned ARM64 DMG, versioned ARM64 ZIP, the signed XML and checksums from the same build. The DMG is for first installs. Sparkle uses the ZIP.
3. Confirm unauthenticated downloads match the local SHA-256 checksums. Then publish only the matching [appcast](../updates/appcast.xml) in a separate commit directly on top of the tested source on the main branch. This order keeps a feed from pointing at a missing update.
4. Verify the feed at the URL embedded in the installed app. Check for updates in the released build. Exercise the upgrade on a separate older copy before claiming end-to-end update support.

The feed is a single preview channel. A GitHub prerelease included in the feed is available to every Ramo user who opted into checks. Publish a higher build number for a corrective release. Keep older download URLs intact.

## Desktop checks

The [Desktop workflow](../.github/workflows/desktop.yml) checks a tag against its exact commit and a feed-only push against its parent. It verifies the signed feed and version, waits briefly for a source build in progress and requires all three platform checks and both unexpired archives. Use the original run for Linux and Windows downloads. Documentation-only pushes and pull requests skip the platform builds. A manual run requests every platform on GitHub.

Hosted jobs use macOS 26 first and macOS 15 on retry. Both use Apple silicon. For repository pushes, [runner recovery](../.github/workflows/retry-mac.yml) retries only an isolated allocation failure with no assigned runner, no steps and a matching GitHub annotation. A late owner check triggers a fresh plan. Otherwise GitHub gets one more attempt. The original failure can still trigger a notification. Pull requests always stay on GitHub. Investigate any actual test failure.

### Optional owner Mac fallback

The repository owner can approve one reviewed local commit on `main` for one push. This requires an Apple silicon Mac, Xcode, stable Rust, Go 1.27, Python 3.13 and GitHub CLI signed in as the owner with access to Actions and commit statuses. Review the entire tree, including dependencies and scripts. The tests run with the local user's permissions. A temporary home and a clean source archive keep workstation settings out of the results but provide no security boundary. Keep production credentials separate.

After reviewing the commit and the fallback scripts, run these commands from the repository root within six minutes of each other.

```sh
sha=$(git rev-parse refs/heads/main)
git show --stat "$sha"
python3.13 -IB .github/scripts/mac_fallback.py --approve "$sha" --background
git push origin "${sha}:refs/heads/main"
```

The [watcher](../.github/scripts/mac_fallback.py) accepts only the owner's matching push and the exact local Git object. It never fetches code, registers a runner or accepts pull requests. A confirmed hosted outage in the last hour lets it start during planning. Otherwise it waits for an unassigned Mac job to queue for three minutes or for GitHub to confirm an allocation failure. If a hosted Mac starts first, the watcher exits. The two paths use the same [test script](../.github/scripts/test-core.sh). The owner publishes only the result for that commit and Desktop run. The [verification job](../.github/scripts/mac_status.py) requires success. Logs stay under `~/Library/Logs/Ramo-CI/`. Each future push needs its own approval.
