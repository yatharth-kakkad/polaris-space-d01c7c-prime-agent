#!/usr/bin/env python3
"""Regression tests for scripts/release/verify_polaris_release.py.

Guards against the v0.10.10-polaris.8 failure mode where a release archive's
manifest declared `v0.10.10-polaris.8` while the packaged binary / `package.json`
reported bare upstream `0.10.10` (causing Polaris's updater to reject with
'The candidate binary does not match the release manifest.').
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import sys
import tarfile
import tempfile
import textwrap
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_polaris_release as verifier  # noqa: E402


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _fake_prime_agent_script(
    *,
    cli_version: str | None = None,
    daemon_version: str | None = None,
) -> str:
    """Return a tiny executable Python script mimicking prime-agent's version & daemon_hello behavior.

    When cli_version/daemon_version are None, reads `package.json` beside the binary
    just like the real Rust `prime-agent` release binary does.
    """
    return f"#!{sys.executable}\n" + textwrap.dedent(
        f"""
        import json, pathlib, socket, sys

        pkg = json.loads((pathlib.Path(__file__).resolve().parent / "package.json").read_text())
        cli_ver = {cli_version!r} if {cli_version is not None!r} else pkg["version"]
        daemon_ver = {daemon_version!r} if {daemon_version is not None!r} else pkg["version"]

        args = sys.argv[1:]
        if args == ["--version"]:
            print(cli_ver)
            raise SystemExit(0)
        if len(args) >= 4 and args[0] == "--mode" and args[1] == "daemon" and args[2] == "--daemon-socket":
            sock_path = args[3]
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(sock_path)
            srv.listen(1)
            conn, _ = srv.accept()
            conn.sendall((json.dumps({{"type": "daemon_hello", "appVersion": daemon_ver}}) + chr(10)).encode())
            conn.close()
            srv.close()
            raise SystemExit(0)
        raise SystemExit(2)
        """
    )


def _stage_synthetic_release(
    root: Path,
    *,
    manifest_version: str = "0.10.10-polaris.8",
    package_json_version: str = "0.10.10-polaris.8",
    cli_version: str | None = None,
    daemon_version: str | None = None,
    omit_entry: str | None = None,
    corrupt_exe_sha: bool = False,
    corrupt_latest: bool = False,
    corrupt_sums: bool = False,
) -> Path:
    release_dir = root / "release-out"
    release_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = root / "stage"
    stage_dir.mkdir(parents=True, exist_ok=True)

    binary = stage_dir / "prime-agent"
    binary.write_text(
        _fake_prime_agent_script(cli_version=cli_version, daemon_version=daemon_version),
        encoding="utf-8",
    )
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    exe_sha = _sha256_file(binary)

    (stage_dir / "package.json").write_text(
        json.dumps({"name": "prime-agent", "version": package_json_version}),
        encoding="utf-8",
    )
    for dir_name in ("prime-agent-runtime", "skills", "export-html", "theme"):
        (stage_dir / dir_name).mkdir()
        (stage_dir / dir_name / ".keep").write_text("ok", encoding="utf-8")
    for file_name in (
        "models.bundled.json",
        "mcp-services.bundled.json",
        "THIRD-PARTY-NOTICES.txt",
        "photon_rs_bg.wasm",
        "install.sh",
    ):
        (stage_dir / file_name).write_text("ok", encoding="utf-8")

    if omit_entry:
        target = stage_dir / omit_entry
        if target.is_dir():
            for child in target.rglob("*"):
                if child.is_file():
                    child.unlink()
            target.rmdir()
        elif target.exists():
            target.unlink()

    archive_name = f"prime-agent-{manifest_version}-darwin-arm64.tar.gz"
    archive_path = release_dir / archive_name
    with tarfile.open(archive_path, "w:gz") as tf:
        for item in sorted(stage_dir.iterdir()):
            tf.add(item, arcname=item.name)

    archive_sha = _sha256_file(archive_path)
    archive_bytes = archive_path.stat().st_size
    sidecar_name = f"{archive_name}.archive-sha256"
    (release_dir / sidecar_name).write_text(f"{archive_sha}  {archive_name}\n", encoding="utf-8")

    recorded_exe_sha = ("0" * 64) if corrupt_exe_sha else exe_sha
    tag = f"v{manifest_version}"
    manifest = {
        "version": tag,
        "releaseTag": tag,
        "archiveFile": archive_name,
        "archiveSha256": archive_sha,
        "archiveBytes": archive_bytes,
        "executableSha256": recorded_exe_sha,
        "binaries": [
            {
                "version": tag,
                "platform": "darwin-arm64",
                "target": "aarch64-apple-darwin",
                "file": archive_name,
                "sha256": archive_sha,
                "executableSha256": recorded_exe_sha,
                "archiveBytes": archive_bytes,
            }
        ],
    }
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    (release_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")
    (release_dir / "latest.json").write_text(
        manifest_text.replace(tag, "v0.0.0") if corrupt_latest else manifest_text,
        encoding="utf-8",
    )

    sums_lines = []
    for fname in (archive_name, sidecar_name, "manifest.json", "latest.json"):
        digest = ("f" * 64) if (corrupt_sums and fname == "manifest.json") else _sha256_file(release_dir / fname)
        sums_lines.append(f"{digest}  {fname}")
    (release_dir / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    return release_dir


class VerifyPolarisReleaseTests(unittest.TestCase):
    def test_valid_polaris_release_passes_full_contract_including_daemon_probe(self):
        with tempfile.TemporaryDirectory() as tmp:
            rel_dir = _stage_synthetic_release(Path(tmp))
            report = verifier.verify_release_dir(rel_dir, "0.10.10-polaris.8")
            self.assertEqual(report["version"], "v0.10.10-polaris.8")
            self.assertEqual(report["reportedVersion"], "0.10.10-polaris.8")
            self.assertEqual(report["daemonAppVersion"], "0.10.10-polaris.8")

    def test_regression_rejects_bare_upstream_version_in_polaris_release(self):
        """Reproduces the exact v0.10.10-polaris.8 bug: tarball renamed to polaris.8 while package.json/binary report 0.10.10."""
        with tempfile.TemporaryDirectory() as tmp:
            rel_dir = _stage_synthetic_release(
                Path(tmp),
                manifest_version="0.10.10-polaris.8",
                package_json_version="0.10.10",
            )
            with self.assertRaisesRegex(verifier.ReleaseVerificationError, "version_mismatch"):
                verifier.verify_release_dir(rel_dir, "0.10.10-polaris.8")

    def test_regression_rejects_binary_cli_version_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            rel_dir = _stage_synthetic_release(
                Path(tmp),
                manifest_version="0.10.10-polaris.8",
                package_json_version="0.10.10-polaris.8",
                cli_version="0.10.10",
            )
            with self.assertRaisesRegex(verifier.ReleaseVerificationError, "version_mismatch"):
                verifier.verify_release_dir(rel_dir, "0.10.10-polaris.8")

    def test_regression_rejects_daemon_hello_app_version_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            rel_dir = _stage_synthetic_release(
                Path(tmp),
                manifest_version="0.10.10-polaris.8",
                package_json_version="0.10.10-polaris.8",
                cli_version="0.10.10-polaris.8",
                daemon_version="0.10.10",
            )
            with self.assertRaisesRegex(verifier.ReleaseVerificationError, "candidate_version"):
                verifier.verify_release_dir(rel_dir, "0.10.10-polaris.8")

    def test_rejects_missing_release_payload_assets_from_package_release_py(self):
        with tempfile.TemporaryDirectory() as tmp:
            rel_dir = _stage_synthetic_release(Path(tmp), omit_entry="THIRD-PARTY-NOTICES.txt")
            with self.assertRaisesRegex(verifier.ReleaseVerificationError, "release_payload"):
                verifier.verify_release_dir(rel_dir, "0.10.10-polaris.8")

    def test_rejects_executable_sha256_latest_and_sums_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            rel_dir = _stage_synthetic_release(Path(tmp) / "a", corrupt_exe_sha=True)
            with self.assertRaisesRegex(verifier.ReleaseVerificationError, "executableSha256"):
                verifier.verify_release_dir(rel_dir, "0.10.10-polaris.8")

            rel_dir_b = _stage_synthetic_release(Path(tmp) / "b", corrupt_latest=True)
            with self.assertRaisesRegex(verifier.ReleaseVerificationError, "latest.json"):
                verifier.verify_release_dir(rel_dir_b, "0.10.10-polaris.8")

            rel_dir_c = _stage_synthetic_release(Path(tmp) / "c", corrupt_sums=True)
            with self.assertRaisesRegex(verifier.ReleaseVerificationError, "SHA256SUMS"):
                verifier.verify_release_dir(rel_dir_c, "0.10.10-polaris.8")


if __name__ == "__main__":
    unittest.main()
