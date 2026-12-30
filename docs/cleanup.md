# Saved-session build outputs

This is a local producer contract. It does not add a daemon command, send telemetry about user files or change who owns sessions. The companion desktop guard is the separate consumer. Never install a watcher, run a per-chat maintenance task or fill a disk to test this integration.

## Picking a destination

- Use the project’s own output/cache layout for anything the next command will use. Existing destinations, user-supplied paths, checkouts and temporary directories are **not** disposable by default.
- For throwaway output produced and consumed by **one** ordinary `bash()` invocation in a saved POSIX session, use `"$PRIME_BUILD_OUT"`. With the variable unset, an explicit expansion requests a new private directory. A preconfigured nonempty value is user-owned. Do not use the variable in persistent commands, rely on it in a nested script that the launcher cannot see, or assume older runtimes define it. A script shared across versions should refuse an empty expansion, e.g. `: "${PRIME_BUILD_OUT:?}"` before using `"$PRIME_BUILD_OUT"`.
- For several cooperating operations, `with rlm.cleanup.scratch("test artifacts") as out:` creates a new private directory. Wait for **all** writers and check their outcomes before exiting. Normal exit seals it for the native guard. `on_exit="remove"` is explicit immediate owner disposal, not a pressure pass. Never put sources, environments, accounts, private keys, history, releases or other durable work there. Never reopen a released destination.

## Contract and failure handling

The saved session supplies `PRIME_AGENT_CODING_AGENT_DIR` and `RLM_SESSION_ID`. `build-outputs` is shared across projects in that agent profile. Subdirectories are owner-only (0700); JSON records are bounded to 16 KiB, owner-only (0600), and published by a same-directory replacement. Resolve system aliases above the store but refuse symlinks inside it. Discovery is best effort; inability to prepare requested private storage must not run a command with an empty path.

| Record | Meaning |
| --- | --- |
| `v1/projects/<hash>.json` | Backwards-compatible project hint. Not a grant. |
| `v2/observed/<hash>.json` | Latest observed activity per session and canonical directory (`SHA-256(session + NUL + path)`), job, project, kind, device/inode, time, process identity and state. No commands, free-form environment or chat text. Not proof that a command wrote a file. |
| `v2/writers/<job>.json` | Independent in-flight path veto for a relevant runtime shell. One job finishing cannot release another. Uncertain completion does not confer rights. |
| `v2/owned/<job>/owner.json` | Scratch generation bound to a newly created payload, never adoption of a caller path. `active` or `blocked` with `data` is a hold. `released` requires the pinned payload renamed to `sealed` and the final receipt. |
| `v2/generated/<hash>.json` | Separate observation of a **new** default Cargo incremental directory. Pressure-only verification by the consumer; not approval of the complete target. |
| `v2/lifecycle/<job>.json`, `v2/ready` | Compact terminal receipt and coalescing release signal. Never authority. The reader can compact terminal events into its bounded local history. |

Managed ownership is established before yielding the directory. Writers share an advisory lock on the envelope directory. The kernel holds a launch duplicate until group settlement, passing descriptors through ordinary shells, the persistent runner and its child, and sandbox checks. Private shell scopes do not capture another job's private scratch. Close rather than unlock duplicated file descriptions. Finalization needs a fresh exclusive nonblocking lock. A foreground status, shell `.rc`, producer PID, successful Git check, detached UI or missing wake cannot substitute for release. Unconfirmed background writers, interrupted scopes and failed finalizers hold data. If the registry is full or replaced, an active or mismatched record can remain: the consumer must never promote it to released.

Immediate disposal rechecks a descriptor-relative manifest, including link bytes and inode metadata. Only internal simple relative links resolved against that manifest may be unlinked as leaves. It never follows link targets. Limits: 150,000 entries including the root, depth 64, 32 link hops and 4,096 target bytes. On macOS an independent local open-file identity check is also required (4 seconds, 8 MiB). Byte estimates count successful originally single-link regular unlinks, capped by allocated blocks. A late interruption can leave a partial result. This is not a sandbox for hostile same-UID processes. Tools that deliberately close descriptors and escape process groups can evade cooperative tracking; never hand off a private output without waiting for the recipient.

## Discovery boundaries

The runtime inspects bounded literal shell hints (16 KiB, 512 words, 16 requested roots before fixed probes), narrow physical working directory reports and known output markers. It does not evaluate shell input again or run a tool to discover its project. Custom targets, generic output-directory flags, reusable outputs and ordinary release builds are for review. Runtime `tempfile.mkdtemp` observations are pre-call audit events buffered until an activity flush; only directories still present and verified are published. At most 64 pending events survive a burst. A named sandbox or linked checkout retains its own lifecycle. On Unix the daemon’s direct saved shell routes also record marked launch projects; transient and unsaved routes are excluded. These are not syscall traces. Dynamic redirections, subprocess-internal temporary creation, commands outside these routes and unregistered legacy trees may be invisible.

Roll out the consumer first. V2 writes no new v1 release or compiler grants. Older guards can see the project hints but cannot retire new payloads. Running kernels keep the code they imported. On rollback keep the registry; do not move receipts between versions. The v2 reader must verify the exact generation, inactivity, private ancestors, limits and exceptions again before removing anything.

## Verification

Run `uv run --locked --python 3.11 python -m unittest discover -s test` from `prime-agent-runtime`, then `cargo test --locked -p pa-daemon --lib user_bash:: -- --test-threads=1` at the repository root. The companion desktop checks run a disposable protocol-7 daemon with three real saved sessions, actual kernels, a local faux provider, isolated toolchains and the Rust guard. Use a separate prepared kernel environment, never the account kernel or live socket.
