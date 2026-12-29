# Polaris fork sync and release operations

## Polaris Space

`yatharth-kakkad/polaris-space-d01c7c-prime-agent` integrates changes through pull requests against `main`. This is not a clean mirror. Do not create a `polaris` branch or reset `main` to follow the instructions below. The Space skips the scheduled sync before checkout. Manual dispatch still expects the legacy branch and is not the Space release process.

Polaris checks [Space releases](https://github.com/yatharth-kakkad/polaris-space-d01c7c-prime-agent/releases) using `latest.json`. A `manifest.json` alone is not the updater feed.

## Legacy fork only

The rest of this guide describes `yatharth-kakkad/prime-agent`, where the `polaris` branch tracks canonical `PrimeIntellect-ai/prime-agent` releases with local integration commits.

## Branch model

- `main`: Clean mirror of `PrimeIntellect-ai/prime-agent` `main`. Never commit Polaris-specific patches directly to `main`.
- `polaris`: Integration branch rebased onto the latest canonical upstream release tag (`vX.Y.Z`). Each Polaris extension lives as a small, self-contained commit above the upstream tag so rebases stay conflict-free and individual fixes can be upstreamed cleanly.
- `polaris-sync/<tag>`: Ephemeral staging branch pushed by CI during an automated rebase. CI runs verification and release builds against this staging commit and only advances `polaris` (via `--force-with-lease`) after all checks pass, then deletes the staging branch.

One-time bootstrap if `polaris` does not exist yet on `origin`:

```bash
git fetch upstream --tags
git checkout -b polaris v0.10.8
# Cherry-pick or apply the modular Polaris commits, then:
git push -u origin polaris
```

## Automated upstream sync

`.github/workflows/polaris-upstream-sync.yml` runs on three triggers:

- `schedule` (`0 */6 * * *`): Checks `PrimeIntellect-ai/prime-agent` every 6 hours for new stable `vX.Y.Z` tags (excluding `-beta` and `-rc` prereleases).
- `workflow_dispatch`: Manual run with optional `upstream_ref` (pin a specific tag such as `v0.10.9` or `v0.10.9-beta.1`), `publish_release` (default `true`; set `false` for a dry-run rebase + verification on `polaris-sync/<tag>`), and `build_linux` (default `false`; set `true` to also build and attach the GLIBC 2.17 `linux-x64` archive).
- `push` to `polaris`: Runs build and test verification (`verify`) without rebasing or cutting a release.

### Pipeline stages

1. **`sync-upstream` (`ubuntu-24.04`):** Fetches `PrimeIntellect-ai/prime-agent` `main` and `v*` tags into an isolated `refs/upstream-tags/` namespace. If `origin/polaris` already contains the resolved upstream tag and a published `<tag>-polaris.<n>` release already targets the current `polaris` tip, the job exits cleanly in seconds with zero downstream runner usage. Otherwise, it rebases `origin/polaris` onto the upstream tag on a temporary branch and pushes `polaris-sync/<tag>`.
2. **`verify` (`ubuntu-24.04`):** Checks full workspace compilation (`cargo check --workspace --all-targets --locked`), runs targeted Rust tests (`pa-types`, `pa-core`, `pa-daemon`, `pa-cli`), and runs the `prime-agent-runtime` Python 3.11 `unittest` suite via `uv`.
3. **`build-linux-x64` (optional, `ubuntu-24.04` inside pinned `ubuntu:22.04` container):** Runs only when `build_linux` is `true` on `yatharth-kakkad/prime-agent`. Compiles `x86_64-unknown-linux-gnu` against GLIBC 2.17 via pinned `zig` + `cargo-zigbuild`, splits DWARF debug info (`scripts/release/split_debug.py`), bundles catalog assets (`scripts/release/bundle_catalog.py`), and packs the tarball via `scripts/release/assemble_artifacts.py`.
4. **`build-and-release` (`macos-15`, only after `verify` passes and only on `yatharth-kakkad/prime-agent`):** Builds `aarch64-apple-darwin` (`darwin-arm64`), livechecks both the raw binary and the unpacked tarball's `--version`, emits `<archive>.archive-sha256`, `SHA256SUMS`, and `manifest.json`, atomically updates `origin/polaris` using `--force-with-lease` against the pre-sync tip, deletes the staging branch, publishes GitHub Release `<tag>-polaris.<n>`, and closes any open `upstream-sync-conflict` issue.

## Resolving a conflict issue (~2 minutes)

When an upstream refactor collides with a Polaris commit, `sync-upstream` aborts the rebase cleanly, leaves `polaris` untouched, and opens or updates a single GitHub Issue labeled `upstream-sync-conflict` listing the conflicting files, stopped commit, and diff excerpt. Repeated 6-hour runs deduplicate against `(upstream_tag, polaris_tip)` so the issue is not spammed.

Resolve locally and push:

```bash
git fetch origin polaris && git fetch upstream --tags
git checkout polaris
git rebase v0.10.9
# Resolve the listed conflicting files, then:
git add <resolved-files>
git rebase --continue
# Run targeted checks locally before pushing:
cargo test --locked -p pa-types
cargo test --locked -p pa-core -p pa-daemon -p pa-cli --lib --bins
git push --force-with-lease origin polaris
```

The push to `polaris` triggers `verify` immediately. On the next scheduled run (or an immediate `workflow_dispatch` with `publish_release: true`), CI verifies, builds, publishes `<tag>-polaris.1`, and closes the `upstream-sync-conflict` issue automatically.

## Upstreaming individual commits to `PrimeIntellect-ai/prime-agent`

Because Polaris changes live as focused commits above the upstream tag, any individual improvement can be upstreamed without carrying fork-only commits:

```bash
git fetch upstream main
git log --oneline upstream/main..origin/polaris
git checkout -b feat/<short-topic> upstream/main
git cherry-pick <commit-sha>
make check
git push -u origin feat/<short-topic>
gh pr create --repo PrimeIntellect-ai/prime-agent --base main
```

Once the PR lands in an upstream release, the next automated rebase detects the equivalent patch and drops the duplicate commit from `polaris` cleanly.

## Legacy fork release format

Each published release on `yatharth-kakkad/prime-agent` uses tag `<upstreamTag>-polaris.<n>` (for example `v0.10.8-polaris.1`, incrementing `<n>` if additional Polaris patches ship on the same upstream tag). Stable upstream tags publish as standard releases; explicit prerelease `upstream_ref` runs publish with `--prerelease`.

### Release assets

| Asset | Purpose |
| --- | --- |
| `prime-agent-<version>-darwin-arm64.tar.gz` | Deterministic Apple Silicon tarball assembled by `scripts/release/assemble_artifacts.py` containing `prime-agent`, `prime-agent-runtime/`, `skills/`, `package.json`, `LICENSE`, `THIRD-PARTY-NOTICES.txt`, `README.md`, and bundled catalog JSONs. |
| `prime-agent-<version>-darwin-arm64.tar.gz.archive-sha256` | Single-line SHA-256 checksum (`<sha256>  <filename>`) for the `darwin-arm64` archive. |
| `prime-agent-<version>-linux-x64.tar.gz` (optional) | GLIBC 2.17 `linux-x64` tarball when `build_linux: true`, paired with its `.archive-sha256` sidecar and `.debug.gz` split-debug decoder. |
| `SHA256SUMS` | Combined SHA-256 checksums for every published archive and decoder in the release. |
| `manifest.json` | Machine-readable provenance and artifact manifest for Polaris's updater and component packaging tooling. |

### `manifest.json` schema

```json
{
  "version": "v0.10.8-polaris.1",
  "releaseTag": "v0.10.8-polaris.1",
  "upstreamTag": "v0.10.8",
  "upstreamCommit": "<40-char-sha>",
  "forkCommit": "<40-char-sha>",
  "archiveFile": "prime-agent-0.10.8-polaris.1-darwin-arm64.tar.gz",
  "archiveSha256": "<64-char-hex>",
  "archiveBytes": 42000000,
  "executableSha256": "<64-char-hex>",
  "toolchain": "1.98.1",
  "catalogRef": "<40-char-sha>",
  "builtAt": "2026-12-13T06:00:00Z",
  "binaries": [
    {
      "version": "v0.10.8-polaris.1",
      "platform": "darwin-arm64",
      "target": "aarch64-apple-darwin",
      "file": "prime-agent-0.10.8-polaris.1-darwin-arm64.tar.gz",
      "sha256": "<64-char-hex>",
      "executableSha256": "<64-char-hex>",
      "archiveBytes": 42000000
    }
  ]
}
```

For a legacy build, use `manifest.json` to check the source commits and archive metadata. Compare the archive hash with `<archive>.archive-sha256` or `SHA256SUMS`, and verify that `<extracted>/prime-agent --version` agrees with the packaged `package.json`.
