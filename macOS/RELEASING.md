# Release guide

Only the maintainer signs and publishes official builds. A normal build needs no private key.

Publish every Mac release, including a preview, through the signed Sparkle update feed by default. Use a manual-only release only when the maintainer explicitly requests that exception for that version. Publishing a DMG on GitHub alone does not deliver an update. Leave each user's automatic check, download and restart preferences unchanged.

## Before publishing

- Build on Apple silicon. Keep the bundle identifier stable. Increase both the short version and the integer build number in [Info.plist](Info.plist). Sparkle compares build numbers. Match `appVersion` in [discovery.go](../agent/discovery.go) and the [SDK version](../sdk/pyproject.toml) to the short version.
- Use the dedicated Sparkle signing identity in the macOS login Keychain. Keep a secure backup outside this repository. Only the public verification key belongs in the app. A lost signing key can strand existing installations.
- Forks must replace the bundle identifier, keychain account, public verification key, feed URL and GitHub download prefix before distribution. A separate fork should never subscribe to the official update channel.
- An ad hoc build is a developer preview. Public production distribution requires a separate Developer ID signing and notarization process. Sparkle verification covers subsequent updates.

## Prepare a release

Run these commands from the repository root.

```sh
cargo test --locked --offline
sh macOS/test.sh
sh macOS/build.sh
export RAMO_WORKER="$PWD/dist/Ramo.app/Contents/MacOS/ramo-worker"
(cd agent && go test -count=1 -timeout 120s ./...)
sh macOS/dmg.sh
sh macOS/appcast.sh
```

The last step uses Sparkle's [release tools](https://sparkle-project.org/documentation/publishing/). Approve Keychain access locally if needed. The script checks the public key, signs the ZIP and feed, and verifies both. Keep the generated XML byte-for-byte intact. Do not edit the ZIP after signing.

## Publish in order

1. Commit and push the source after reviewing the diff. Leave the existing feed unchanged. Wait for all three desktop CI jobs at the exact source commit. For cross-platform releases, download both archives as raw artifacts and compare their SHA-256 digests with GitHub before attaching them. Include all desktop packages in the checksum list.
2. Create a GitHub release tagged with a lowercase `v` followed by the short version. Attach the versioned ARM64 DMG, versioned ARM64 ZIP, the signed XML and checksums from the same build. The DMG is for first installs. Sparkle uses the ZIP.
3. Confirm unauthenticated downloads match the local SHA-256 checksums. Then publish only the matching [appcast](../updates/appcast.xml) in a separate commit directly on top of the tested source on the main branch. This order keeps a feed from pointing at a missing update.
4. Verify the feed at the URL embedded in the installed app. Check for updates in the released build. Exercise the upgrade on a separate older copy before claiming end-to-end update support.

The feed is a single preview channel. A GitHub prerelease included in the feed is available to every Ramo user who opted into checks. Publish a higher build number for a corrective release. Keep older download URLs intact.

## Desktop checks

The [Desktop workflow](../.github/workflows/desktop.yml) checks a tag against its exact commit and a feed-only push against its parent. It reuses an earlier push only when all three platform jobs passed. The release check also verifies the signed feed and version on a feed-only push. Use the original run for the Linux and Windows archives. Pull requests and manual runs always build all three platforms.

The first attempt uses macOS 26. A re-run requests macOS 15. Both use Apple silicon. For repository pushes, [runner recovery](../.github/workflows/retry-mac.yml) requests one retry if GitHub confirms that no Mac was assigned, no step ran and all other jobs passed. The original failure can still trigger a GitHub notification. For a pull request, use **Re-run failed jobs** after checking the annotations. A test failure requires investigation.
