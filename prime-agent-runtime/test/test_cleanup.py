"""Exercise the native cleanup receipt contract with saved sessions in temporary stores."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import tempfile
import unittest
from contextlib import ExitStack, chdir
from pathlib import Path
from unittest.mock import patch

import rlm


@unittest.skipUnless(os.name == "posix", "cleanup receipts require POSIX descriptors")
class CleanupTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.agent = self.root / "agent"
        self.agent.mkdir(mode=0o700)
        self.store = self.agent / "build-outputs" / "v1"
        self.project = self.root / "project λ"
        self.project.mkdir()
        self.enterContext(chdir(self.project))
        self.enterContext(patch.dict(os.environ, {
            "PRIME_AGENT_CODING_AGENT_DIR": str(self.agent), "RLM_SESSION_ID": "saved",
            "PRIME_AGENT_INTERNAL_ORPHAN_PROCESS_JOURNAL": str(self.root / "journal.jsonl"),
        }))
        os.environ.pop("CARGO_TARGET_DIR", None)

    def test_new_private_scratch_is_active_until_success(self):
        old_mask = os.umask(0)
        try:
            with rlm.rlm.cleanup.scratch("cargo", on_exit="release") as data:
                identity = data.parent.name
                self.assertRegex(identity, r"^[0-9a-f]{32}$")
                self.assertEqual(data, self.store / "owned" / identity / "data")
                for folder in (data, data.parent, self.store / "owned", self.store, self.store.parent):
                    self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o700)
                info = data.stat()
                expected = {
                    "version": 1, "id": identity, "session": "saved", "project": str(self.project),
                    "label": "cargo", "state": "active", "device": info.st_dev, "inode": info.st_ino,
                }
                owner = data.parent / "owner.json"
                self.assertEqual(json.loads(owner.read_bytes()), expected)
                self.assertFalse((self.store / "ready").exists())
                (data / "binary").write_bytes(b"generated")
                active = self.enterContext(owner.open("rb"))
                before = os.fstat(active.fileno())
        finally:
            os.umask(old_mask)
        self.assertEqual(json.loads(owner.read_bytes()), {**expected, "state": "released"})
        self.assertEqual(stat.S_IMODE((self.store / "ready").stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(owner.stat().st_mode), 0o600)
        self.assertFalse(os.path.samestat(before, owner.stat()))
        sealed = data.with_name("sealed")
        self.assertFalse(data.exists())
        self.assertTrue(os.path.samestat(info, sealed.stat()))
        self.assertEqual((sealed / "binary").read_bytes(), b"generated")

    def test_release_failure_keeps_original_data_and_active_receipt(self):
        for operation, location in (("write", "data"), ("replace", "sealed")):
            with self.subTest(operation=operation):
                failure = OSError(errno.ENOSPC, "disk full")
                directories_at_failure = []
                with ExitStack() as faults, self.assertRaises(OSError) as raised:
                    with rlm.cleanup.scratch("build") as data:
                        owner = data.parent / "owner.json"
                        info, active = data.stat(), owner.stat()
                        receipt = owner.read_bytes()
                        (data / "binary").write_bytes(b"generated")

                        def fail(*args, **kwargs):
                            directories_at_failure.extend(p.name for p in data.parent.iterdir() if p.is_dir())
                            raise failure

                        faults.enter_context(patch.object(os, operation, side_effect=fail))
                self.assertIs(raised.exception, failure)
                self.assertEqual(directories_at_failure, [location])
                self.assertEqual(set(data.parent.iterdir()), {data, owner})
                self.assertTrue(os.path.samestat(info, data.stat()))
                self.assertTrue(os.path.samestat(active, owner.stat()))
                self.assertEqual(owner.read_bytes(), receipt)
                self.assertEqual((data / "binary").read_bytes(), b"generated")
                self.assertFalse((self.store / "ready").exists())

    def test_unsafe_wake_marker_cannot_redirect_or_prevent_release(self):
        keep = self.project / "keep"
        keep.write_bytes(b"original")
        with rlm.cleanup.scratch("build") as data:
            ready = self.store / "ready"
            ready.symlink_to(keep)
        self.assertTrue(ready.is_symlink())
        self.assertEqual(keep.read_bytes(), b"original")
        self.assertEqual(json.loads((data.parent / "owner.json").read_bytes())["state"], "released")

    def test_release_never_replaces_an_existing_empty_sealed_directory(self):
        with self.assertRaises(PermissionError):
            with rlm.cleanup.scratch("build") as data:
                sealed = data.with_name("sealed")
                sealed.mkdir()
                before = sealed.stat()
        self.assertTrue(os.path.samestat(before, sealed.stat()))
        self.assertTrue(data.is_dir())
        self.assertEqual(json.loads((data.parent / "owner.json").read_bytes())["state"], "active")

    def test_remove_only_unlinks_entries_in_this_new_scratch(self):
        source = self.project / "original"
        source.write_bytes(b"keep")
        with rlm.cleanup.scratch("build", on_exit="remove") as data:
            nested = data / "nested"
            nested.mkdir()
            (nested / "copied").hardlink_to(source)
            (nested / "generated").touch()
        self.assertFalse(data.parent.exists())
        self.assertFalse((self.store / "ready").exists())
        self.assertEqual(source.read_bytes(), b"keep")

    def test_exception_retains_active_scratch_for_both_policies(self):
        for policy in ("remove", "release"):
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, "build failed"):
                with rlm.cleanup.scratch("build", on_exit=policy) as data:
                    (data / "partial").touch()
                    raise ValueError("build failed")
            self.assertTrue((data / "partial").exists())
            self.assertFalse((self.store / "ready").exists())
            self.assertEqual(json.loads((data.parent / "owner.json").read_bytes())["state"], "active")

    def test_cannot_handoff_or_remove_a_swapped_directory(self):
        for policy in ("remove", "release"):
            with self.subTest(policy=policy), self.assertRaises(PermissionError):
                with rlm.cleanup.scratch("build", on_exit=policy) as data:
                    data.rename(self.root / policy)
                    data.mkdir(mode=0o700)
                    (data / "unrelated").touch()
            self.assertTrue((data / "unrelated").exists())
            self.assertEqual(json.loads((data.parent / "owner.json").read_bytes())["state"], "active")

    def test_modified_owner_prevents_release(self):
        with self.assertRaises(PermissionError):
            with rlm.cleanup.scratch("build") as data:
                owner = data.parent / "owner.json"
                owner.write_bytes(owner.read_bytes().replace(b"saved", b"other"))
        self.assertTrue(data.is_dir())
        self.assertEqual(json.loads(owner.read_bytes())["state"], "active")

    def test_insecure_existing_directory_is_not_adopted_or_repaired(self):
        self.store.parent.mkdir()
        self.store.parent.chmod(0o755)
        with self.assertRaises(PermissionError):
            rlm.cleanup.tag(self.project)
        self.assertEqual(stat.S_IMODE(self.store.parent.stat().st_mode), 0o755)
        self.assertFalse(self.store.exists())

    def test_remove_rejects_links_and_protected_files(self):
        keep = self.project / "keep"
        keep.touch()
        for name in (
            "symlink", ".git", "signing.PEM", "keystore.properties", "local.properties", "signing.key.old",
        ):
            with self.subTest(name=name), self.assertRaises(PermissionError):
                with rlm.cleanup.scratch("build", on_exit="remove") as data:
                    sibling = data / "generated"
                    sibling.touch()
                    protected = data / "nested" / name
                    protected.parent.mkdir()
                    if name == "symlink":
                        protected.symlink_to(self.project)
                    else:
                        protected.touch()
            self.assertTrue(sibling.exists())
            self.assertTrue(protected.exists())
            self.assertTrue(keep.exists())
            self.assertEqual(json.loads((data.parent / "owner.json").read_bytes())["state"], "active")

    def test_tag_is_only_a_private_hint_for_an_existing_project(self):
        alias = self.root / "alias"
        alias.symlink_to(self.project)
        self.assertEqual(rlm.cleanup.tag(alias), self.project)
        name = hashlib.sha256(str(self.project).encode()).hexdigest() + ".json"
        hint = self.store / "projects" / name
        info = self.project.stat()
        self.assertEqual(json.loads(hint.read_bytes()), {
            "version": 1, "session": "saved", "project": str(self.project),
            "device": info.st_dev, "inode": info.st_ino,
        })
        self.assertEqual(stat.S_IMODE(hint.stat().st_mode), 0o600)
        self.assertFalse((self.store / "owned").exists())
        self.assertEqual(list(self.project.iterdir()), [])
        with self.assertRaises(FileNotFoundError):
            rlm.cleanup.tag(self.project / "missing")

    def test_temporary_sandbox_hints_require_an_explicit_tag(self):
        workspace = self.root / "pa-sandboxes" / "pid-1" / "sb-one" / "workspace"
        workspace.mkdir(parents=True)
        (workspace / "Cargo.toml").touch()
        rlm.cleanup.note_project(str(workspace))
        self.assertFalse(self.store.parent.exists())
        self.assertEqual(rlm.cleanup.tag(workspace), workspace)

    def test_sandbox_notes_its_real_source_without_adopting_it(self):
        (self.project / "pyproject.toml").touch()
        with patch.object(tempfile, "gettempdir", return_value=str(self.root)):
            with rlm.sandbox.create(self.project):
                hint, = (self.store / "projects").iterdir()
                self.assertEqual(json.loads(hint.read_bytes())["project"], str(self.project))
                self.assertFalse((self.store / "owned").exists())
        self.assertTrue(self.project.is_dir())

    async def test_callable_verification_writes_only_a_discovery_hint(self):
        (self.project / "pyproject.toml").touch()
        declaration = {}

        async def request(command, data):
            if command == "verify_declare":
                declaration.update(data)
            if command == "verify_begin":
                return {"runId": "test"}
            return {"obligations": [declaration]}

        with patch.object(rlm, "host_request", request):
            await rlm.verify.expect("hint", "sample", check=lambda: True, run_now=True)
        hint, = (self.store / "projects").iterdir()
        self.assertEqual(json.loads(hint.read_bytes())["project"], str(self.project))
        self.assertFalse((self.store / "owned").exists())

    async def test_shell_records_only_project_cwd_once_per_saved_session(self):
        (self.root / ".git").mkdir()
        await rlm.bash("cd ..")
        self.assertFalse(self.store.parent.exists())
        (self.project / "Cargo.toml").touch()
        result = await rlm.bash("cd .. && printf first")
        self.assertEqual(result.output, "first")
        hint, = (self.store / "projects").iterdir()
        self.assertEqual(json.loads(hint.read_bytes())["project"], str(self.project))
        with hint.open("rb") as original:
            await rlm.bash("printf second")
            self.assertTrue(os.path.samestat(os.fstat(original.fileno()), hint.stat()))
        os.environ["RLM_SESSION_ID"] = "next"
        await rlm.bash("printf third")
        self.assertEqual(json.loads(hint.read_bytes())["session"], "next")

    async def test_shell_records_only_the_new_cargo_cache_even_on_nonzero_exit(self):
        (self.project / "Cargo.toml").touch()
        result = await rlm.bash(
            "mkdir -p target/debug/incremental && touch target/CACHEDIR.TAG target/debug/.cargo-lock; exit 7"
        )
        self.assertEqual(result.exit_code, 7)
        root, cache = self.project.stat(), (self.project / "target/debug/incremental").stat()
        receipt = self.store / "generated" / (hashlib.sha256(str(self.project).encode()).hexdigest() + ".json")
        self.assertEqual(json.loads(receipt.read_bytes()), {
            "version": 1, "session": "saved", "project": str(self.project),
            "device": root.st_dev, "inode": root.st_ino,
            "cacheDevice": cache.st_dev, "cacheInode": cache.st_ino,
        })
        self.assertEqual(stat.S_IMODE(receipt.stat().st_mode), 0o600)
        self.assertFalse((self.store / "ready").exists())
        os.environ["RLM_SESSION_ID"] = "other"
        with receipt.open("rb") as original:
            await rlm.bash("true")
            self.assertTrue(os.path.samestat(os.fstat(original.fileno()), receipt.stat()))

    async def test_shell_skips_redirected_incomplete_or_custom_target(self):
        for name, setup in (
            ("redirect", "ln -s .. target;"),
            ("missing marker", ""),
            ("custom", "export CARGO_TARGET_DIR=elsewhere;"),
        ):
            folder = self.project / name
            folder.mkdir()
            (folder / "Cargo.toml").touch()
            with self.subTest(name=name), chdir(folder):
                result = await rlm.bash(
                    f"{setup} mkdir -p target/debug/incremental && touch target/CACHEDIR.TAG"
                    + (" target/debug/.cargo-lock" if setup else "")
                )
                self.assertEqual(result.exit_code, 0)
                self.assertFalse((self.store / "generated").exists())

    async def test_unsafe_store_cannot_redirect_writes_or_change_shell_outcome(self):
        (self.project / ".git").touch()
        self.store.parent.symlink_to(self.project)
        with self.assertRaises(OSError):
            rlm.cleanup.tag(self.project)
        result = await rlm.bash("printf ok; exit 7")
        self.assertEqual((result.output, result.exit_code), ("ok", 7))
        self.assertFalse((self.project / "v1").exists())

    async def test_unsaved_session_creates_no_receipts(self):
        del os.environ["RLM_SESSION_ID"]
        (self.project / "package.json").touch()
        with self.assertRaises(RuntimeError):
            rlm.cleanup.tag(self.project)
        self.assertEqual((await rlm.bash("printf ok")).output, "ok")
        self.assertFalse(self.store.parent.exists())
