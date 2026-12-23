#!/usr/bin/env python3
"""Verify a staged Polaris fork release directory against the exact Polaris updater contract.

Checks enforced (mirroring Polaris `src-tauri/src/updates.rs` and `crates/prime-bridge/src/compatibility.rs`):
1. `manifest.json` and `latest.json` exist, match verbatim, and declare `v<expected_version>`.
2. `SHA256SUMS` and `<archive>.archive-sha256` match exact SHA-256 digests on disk.
3. Archive SHA-256 and byte length match `manifest.json` (`archiveSha256`, `archiveBytes`, `binaries[]`).
4. Extracted archive contains all required release layout files (`prime-agent`, `package.json`,
   `prime-agent-runtime`, `skills`, `models.bundled.json`, `mcp-services.bundled.json`,
   `THIRD-PARTY-NOTICES.txt`, `export-html`, `theme`, `photon_rs_bg.wasm`, `install.sh`).
5. Extracted `package.json["version"]` equals `<expected_version>` (never bare upstream `X.Y.Z`).
6. Extracted `prime-agent` binary SHA-256 equals `manifest.json["executableSha256"]`.
7. Extracted `prime-agent --version` equals `<expected_version>` (`version_mismatch` gate).
8. Live daemon probe (`prime-agent --mode daemon --daemon-socket <sock>`) emits `daemon_hello`
   whose `appVersion` equals `<expected_version>` (`candidate_version` gate).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REQUIRED_ARCHIVE_ENTRIES = (
    "prime-agent",
    "package.json",
    "prime-agent-runtime",
    "skills",
    "models.bundled.json",
    "mcp-services.bundled.json",
    "THIRD-PARTY-NOTICES.txt",
    "export-html",
    "theme",
    "photon_rs_bg.wasm",
    "install.sh",
)


class ReleaseVerificationError(RuntimeError):
    """Raised when a staged Polaris release violates the Polaris updater contract."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def probe_daemon_hello(binary: Path, timeout_s: float = 10.0) -> dict:
    """Mirror Polaris `prime_bridge::probe_binary` against an extracted candidate binary."""
    with tempfile.TemporaryDirectory(prefix="pw-probe-", dir="/tmp") as tmp:
        tmp_path = Path(tmp)
        sock = tmp_path / "daemon.sock"
        agent = tmp_path / "agent"
        agent.mkdir()
        (agent / "settings.json").write_text('{"telemetry":{"enabled":false}}', encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin"),
            "PRIME_AGENT_CODING_AGENT_DIR": str(agent),
            "PRIME_AGENT_SESSION_DIR": str(tmp_path / "sessions"),
            "PI_OFFLINE": "1",
            "TMPDIR": str(tmp_path),
        }
        proc = subprocess.Popen(
            [str(binary), "--mode", "daemon", "--daemon-socket", str(sock)],
            env=env,
            cwd=str(tmp_path),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        try:
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    stderr = (proc.stderr.read() or b"").decode("utf-8", errors="replace").strip()
                    raise ReleaseVerificationError(
                        f"candidate_probe_exited: daemon exited early ({proc.returncode}): {stderr}"
                    )
                if sock.exists():
                    try:
                        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                        s.settimeout(2.0)
                        s.connect(str(sock))
                        line = s.makefile("r", encoding="utf-8").readline()
                        s.close()
                        if line:
                            return json.loads(line)
                    except OSError:
                        pass
                time.sleep(0.05)
            raise ReleaseVerificationError(
                f"candidate_probe_timeout: daemon did not emit daemon_hello within {timeout_s:.1f}s"
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)


def verify_release_dir(
    release_dir: Path,
    expected_version: str,
    *,
    platform: str = "darwin-arm64",
    run_daemon_probe: bool = True,
) -> dict:
    clean_version = expected_version.strip().lstrip("v")
    if not clean_version:
        raise ReleaseVerificationError("expected_version must be non-empty")
    expected_tag = f"v{clean_version}"

    manifest_path = release_dir / "manifest.json"
    latest_path = release_dir / "latest.json"
    sums_path = release_dir / "SHA256SUMS"
    for required in (manifest_path, latest_path, sums_path):
        if not required.is_file():
            raise ReleaseVerificationError(f"missing required release file: {required.name}")

    manifest_raw = manifest_path.read_text(encoding="utf-8")
    latest_raw = latest_path.read_text(encoding="utf-8")
    if manifest_raw != latest_raw:
        raise ReleaseVerificationError("latest.json differs from manifest.json")

    manifest = json.loads(manifest_raw)
    if manifest.get("version") != expected_tag or manifest.get("releaseTag") != expected_tag:
        raise ReleaseVerificationError(
            f"manifest version/releaseTag mismatch: got version={manifest.get('version')!r}, "
            f"releaseTag={manifest.get('releaseTag')!r}, expected {expected_tag!r}"
        )

    binaries = manifest.get("binaries")
    if not isinstance(binaries, list) or not binaries:
        raise ReleaseVerificationError("manifest.json has no binaries entries")

    entry = next((b for b in binaries if b.get("platform") == platform), None)
    if entry is None:
        raise ReleaseVerificationError(f"manifest.json missing platform entry {platform!r}")

    expected_archive_name = f"prime-agent-{clean_version}-{platform}.tar.gz"
    if manifest.get("archiveFile") != expected_archive_name or entry.get("file") != expected_archive_name:
        raise ReleaseVerificationError(
            f"archive filename mismatch: manifest={manifest.get('archiveFile')!r}, "
            f"entry={entry.get('file')!r}, expected={expected_archive_name!r}"
        )

    archive_path = release_dir / expected_archive_name
    if not archive_path.is_file():
        raise ReleaseVerificationError(f"missing archive file: {expected_archive_name}")

    actual_archive_sha = sha256_file(archive_path)
    actual_archive_bytes = archive_path.stat().st_size
    if manifest.get("archiveSha256") != actual_archive_sha or entry.get("sha256") != actual_archive_sha:
        raise ReleaseVerificationError(
            f"archiveSha256 mismatch: actual={actual_archive_sha}, "
            f"manifest={manifest.get('archiveSha256')}, entry={entry.get('sha256')}"
        )
    if manifest.get("archiveBytes") != actual_archive_bytes or entry.get("archiveBytes") != actual_archive_bytes:
        raise ReleaseVerificationError(
            f"archiveBytes mismatch: actual={actual_archive_bytes}, "
            f"manifest={manifest.get('archiveBytes')}, entry={entry.get('archiveBytes')}"
        )

    sidecar_path = release_dir / f"{expected_archive_name}.archive-sha256"
    if not sidecar_path.is_file():
        raise ReleaseVerificationError(f"missing sidecar: {sidecar_path.name}")
    sidecar_hash = sidecar_path.read_text(encoding="utf-8").strip().split()[0]
    if sidecar_hash != actual_archive_sha:
        raise ReleaseVerificationError(
            f"{sidecar_path.name} hash mismatch: got {sidecar_hash}, expected {actual_archive_sha}"
        )

    # Verify SHA256SUMS covers archive, sidecar, manifest.json, and latest.json accurately.
    sum_entries: dict[str, str] = {}
    for raw_line in sums_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ReleaseVerificationError(f"malformed SHA256SUMS line: {raw_line!r}")
        digest, fname = parts[0], parts[1].strip().lstrip("*")
        sum_entries[fname] = digest
    for must_hash in (expected_archive_name, sidecar_path.name, "manifest.json", "latest.json"):
        if must_hash not in sum_entries:
            raise ReleaseVerificationError(f"SHA256SUMS missing entry for {must_hash}")
        actual = sha256_file(release_dir / must_hash)
        if sum_entries[must_hash] != actual:
            raise ReleaseVerificationError(
                f"SHA256SUMS mismatch for {must_hash}: recorded={sum_entries[must_hash]}, actual={actual}"
            )

    # Extract archive and enforce exact Polaris updater binary checks.
    with tempfile.TemporaryDirectory(prefix="pa-release-verify-") as extract_tmp:
        extract_dir = Path(extract_tmp)
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(extract_dir, filter="data")

        for rel_name in REQUIRED_ARCHIVE_ENTRIES:
            if not (extract_dir / rel_name).exists():
                raise ReleaseVerificationError(
                    f"release_payload: archive is missing required entry {rel_name!r} "
                    "(use scripts/release/assemble_artifacts.py, never scripts/package_release.py)"
                )

        pkg = json.loads((extract_dir / "package.json").read_text(encoding="utf-8"))
        if pkg.get("version") != clean_version:
            raise ReleaseVerificationError(
                f"version_mismatch: packaged package.json reports {pkg.get('version')!r}, "
                f"expected {clean_version!r}"
            )

        binary = extract_dir / "prime-agent"
        actual_exe_sha = sha256_file(binary)
        if manifest.get("executableSha256") != actual_exe_sha or entry.get("executableSha256") != actual_exe_sha:
            raise ReleaseVerificationError(
                f"executableSha256 mismatch: actual={actual_exe_sha}, "
                f"manifest={manifest.get('executableSha256')}, entry={entry.get('executableSha256')}"
            )

        ver_proc = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if ver_proc.returncode != 0:
            raise ReleaseVerificationError(
                f"binary --version failed ({ver_proc.returncode}): {ver_proc.stderr.strip()}"
            )
        reported_version = ver_proc.stdout.strip().lstrip("v")
        if reported_version != clean_version:
            raise ReleaseVerificationError(
                f"version_mismatch: candidate binary --version reports {reported_version!r}, "
                f"expected {clean_version!r} (Polaris rejects with 'The candidate binary does not match the release manifest.')"
            )

        daemon_app_version = None
        if run_daemon_probe:
            hello = probe_daemon_hello(binary)
            daemon_app_version = hello.get("appVersion")
            if daemon_app_version != clean_version:
                raise ReleaseVerificationError(
                    f"candidate_version: daemon_hello.appVersion reports {daemon_app_version!r}, "
                    f"expected {clean_version!r} (Polaris rejects with 'The candidate daemon reports a different version.')"
                )

    return {
        "version": expected_tag,
        "archiveFile": expected_archive_name,
        "archiveSha256": actual_archive_sha,
        "executableSha256": actual_exe_sha,
        "reportedVersion": reported_version,
        "daemonAppVersion": daemon_app_version,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify a staged Polaris prime-agent release directory before publishing."
    )
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--expected-version", required=True)
    parser.add_argument("--platform", default="darwin-arm64")
    parser.add_argument("--skip-daemon-probe", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = verify_release_dir(
            args.release_dir,
            args.expected_version,
            platform=args.platform,
            run_daemon_probe=not args.skip_daemon_probe,
        )
    except ReleaseVerificationError as exc:
        print(f"ERROR: Polaris release verification failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
