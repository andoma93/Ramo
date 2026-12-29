# Contributing to Ramo

Start with a change you can test. A small, reproducible example of a connection dropping, a memory budget being exceeded or an unexpected placement decision helps as much as a patch.

## Before opening an issue

- Report security issues through the [private reporting process](SECURITY.md).
- For a bug, include the Ramo versions on both computers, OS family, hardware class, connection type, expected behavior and steps using synthetic data.
- For performance, compare identical prompts, model revisions and output IDs. Include the local control, setup time, first token, completion time and memory use. Separate simulated and physical peers. See the [measurement notes](RESULTS.md) and [benchmark plan](ROADMAP.md#benchmarks).
- Keep documentation and examples in English. Leave private prompts, credentials, device names, network addresses, fingerprints, machine-specific paths, model files and raw diagnostics out of issues and commits.

## Run locally

Install [stable Rust with Cargo](https://rust-lang.github.io/rustup/installation/index.html) if needed. Open a terminal in the project folder. The core uses only the Rust standard library.

```sh
cargo run --offline --locked --example peers
cargo test --offline --locked
```

The [example](examples/peers.rs) asks for 8 KiB, accepts a smaller 4 KiB offer, and verifies all 4,096 bytes. The other peer borrows 1 KiB in the opposite direction. During a simulated outage, one owner revokes access. After reconnection, the reverse grant still works. The last line confirms both peers released all memory.

### Rust simulation

| Component | Behavior |
| --- | --- |
| [Peer](src/peer.rs) | Each device owns its incoming decision and quota. A zero quota disables lending. Each direction has one pending request or active lease at a time. |
| [Direct link](src/simulation.rs) | The simulator delivers calls directly between two peers. A manual clock controls deadlines. Route names are labels for tests. The simulator opens no sockets. |
| [Memory store](src/store.rs) | Each lease holds up to 256 live, zero-initialized blocks. The byte limit covers payloads. Allocator overhead and the caller's buffers are separate. |
| [Permission tests](tests/permissions.rs) | Verify denial, expiry, replay handling, byte limits, endpoint checks, and offline revocation. |
| [Peer tests](tests/peer_to_peer.rs) | Verify reciprocal grants, independent revocation, transfers, and reconnection. |

Use positive request IDs that increase in each direction and positive block IDs that increase within each lease. Retrying the latest identical request returns its current decision. A live block allocation can be retried with the same size without overwriting its data. Each write commits one slice. The separate desktop worker publishes a block after its entire contents have arrived.

The simulator trusts its in-process endpoints. Identifiers are local to one simulation. They carry no proof of device identity. A disconnect cancels pending requests and pauses active transfers. The original lease deadline and the 15-second grace period both apply. The earlier deadline wins.

## First contribution

Run the local example and tests. For a first change, add a deterministic test case to the existing simulation. Use generated data, advance the clock explicitly, and check both the operation result and each peer's remaining allocation. Before submitting, run the formatting and lint checks with Rustfmt and Clippy installed.

```sh
cargo fmt --all -- --check
cargo clippy --offline --locked --all-targets -- -D warnings
```

## Test the component you changed

Run commands from the repository root. See the [desktop workflow](.github/workflows/desktop.yml) for the full OS matrix, pinned actions and build steps.

| Component | Check |
| --- | --- |
| Go agent | Build the Rust worker, then run the commands below with Go 1.26 or later. |
| Python SDK and examples | With Python 3.13 run `python3 -B -m unittest discover -s sdk/tests` and `python3 -B -m unittest discover -s examples`. Some backend tests require extra dependencies. |
| Mac app | [Build and test on Apple silicon](GUIDE.md#build-on-a-mac) |
| Linux and Windows | [Desktop build and tests](desktop/README.md#run-from-source) |
| AMD worker | [Vulkan reference tests](linux-vulkan/README.md#test-and-reproduce) |
| Documentation | Check relative links against files in Git, verify UI labels and try the documented commands. |

For the Go tests on macOS or Linux, use the default Cargo output directory.

```sh
cargo build --offline --locked --release --bin ramo-worker
(cd agent && RAMO_WORKER="$PWD/../target/release/ramo-worker" go test -timeout 120s ./...)
```

Include the exact checks you ran and identify the checks that still need hardware. Keep pull requests focused and keep unrelated local changes out. See [validation](VALIDATION.md) for existing coverage and [the roadmap](ROADMAP.md) for open experiments.
