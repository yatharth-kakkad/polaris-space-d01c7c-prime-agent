"""Exercise the native cleanup receipt contract with saved sessions in temporary stores."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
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
        self.v2 = self.store.with_name("v2")
        self.project = self.root / "project λ"
        self.project.mkdir()
        self.enterContext(chdir(self.project))
        self.enterContext(patch.dict(os.environ, {
            "PRIME_AGENT_CODING_AGENT_DIR": str(self.agent), "RLM_SESSION_ID": "saved",
            "PRIME_AGENT_INTERNAL_ORPHAN_PROCESS_JOURNAL": str(self.root / "journal.jsonl"),
        }))
        os.environ.pop("CARGO_TARGET_DIR", None)

    def assert_event(self, data, action, created, *, reason=None, unlinked=0):
        entry = self.v2 / "lifecycle" / f"{data.parent.name}.json"
        self.assertEqual(stat.S_IMODE(entry.parent.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(entry.stat().st_mode), 0o600)
        event = json.loads(entry.read_bytes())
        self.assertGreaterEqual(event["at"], created)
        self.assertEqual(event, {
            "version": 2, "jobId": data.parent.name, "action": action, "reason": reason,
            "createdAt": created, "at": event["at"], "unlinkedBytes": unlinked,
        })

    def test_new_private_scratch_is_active_until_success(self):
        old_mask = os.umask(0)
        before_ms = time.time_ns() // 1_000_000
        try:
            with rlm.rlm.cleanup.scratch("cargo", on_exit="release") as data:
                identity = data.parent.name
                self.assertRegex(identity, r"^[0-9a-f]{32}$")
                self.assertEqual(data, self.v2 / "owned" / identity / "data")
                for folder in (data, data.parent, self.v2 / "owned", self.v2, self.v2.parent):
                    self.assertEqual(stat.S_IMODE(folder.stat().st_mode), 0o700)
                info = data.stat()
                owner = data.parent / "owner.json"
                created = json.loads(owner.read_bytes())["createdAt"]
                self.assertGreaterEqual(created, before_ms)
                self.assertLessEqual(created, time.time_ns() // 1_000_000)
                expected = {
                    "version": 2, "id": identity, "session": "saved", "project": str(self.project),
                    "label": "cargo", "state": "active", "device": info.st_dev, "inode": info.st_ino,
                    "createdAt": created, "updatedAt": created, "pid": os.getpid(),
                    "processStart": rlm.cleanup._kernel_start(os.getpid()), "reason": None,
                }
                self.assertEqual(json.loads(owner.read_bytes()), expected)
                self.assertFalse((self.v2 / "ready").exists())
                (data / "binary").write_bytes(b"generated")
                active = self.enterContext(owner.open("rb"))
                before = os.fstat(active.fileno())
        finally:
            os.umask(old_mask)
        released = json.loads(owner.read_bytes())
        self.assertGreaterEqual(released["updatedAt"], created)
        self.assertEqual(released, {**expected, "state": "released", "updatedAt": released["updatedAt"]})
        self.assertFalse(self.store.exists())
        self.assertEqual(stat.S_IMODE((self.v2 / "ready").stat().st_mode), 0o600)
        self.assert_event(data, "released", created)
        self.assertEqual(stat.S_IMODE(owner.stat().st_mode), 0o600)
        self.assertFalse(os.path.samestat(before, owner.stat()))
        sealed = data.with_name("sealed")
        self.assertFalse(data.exists())
        self.assertTrue(os.path.samestat(info, sealed.stat()))
        self.assertGreaterEqual(owner.stat().st_ctime_ns, sealed.stat().st_ctime_ns)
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
                self.assertEqual(directories_at_failure[0], location)
                # A best-effort hold/event write must follow rollback.
                self.assertTrue(all(name == "data" for name in directories_at_failure[1:]))
                self.assertEqual(set(data.parent.iterdir()), {data, owner})
                self.assertTrue(os.path.samestat(info, data.stat()))
                self.assertTrue(os.path.samestat(active, owner.stat()))
                self.assertEqual(owner.read_bytes(), receipt)
                self.assertEqual((data / "binary").read_bytes(), b"generated")
                self.assertFalse((self.v2 / "ready").exists())
                with rlm.cleanup.writer_fds() as leases:
                    self.assertEqual(leases, ())

    def test_unsafe_wake_marker_cannot_redirect_or_prevent_release(self):
        keep = self.project / "keep"
        keep.write_bytes(b"original")
        with rlm.cleanup.scratch("build") as data:
            ready = self.v2 / "ready"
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

    def test_advisory_writes_do_not_populate_a_replaced_registry(self):
        with self.assertRaises(PermissionError):
            with rlm.cleanup.scratch("build"):
                self.v2.rename(self.root / "original")
                self.v2.mkdir(mode=0o700)
        self.assertEqual(list(self.v2.iterdir()), [])

    def test_unsafe_event_store_cannot_redirect_writes_or_prevent_wake_up(self):
        with rlm.cleanup.scratch("build"):
            (self.v2 / "lifecycle").symlink_to(self.project)
        self.assertEqual(list(self.project.iterdir()), [])
        self.assertTrue((self.v2 / "ready").is_file())

    def test_blocking_does_not_resolve_a_replaced_agent_or_mask_the_original_error(self):
        with self.assertRaisesRegex(ValueError, "build failed"):
            with rlm.cleanup.scratch("build"):
                self.agent.rename(self.root / "original")
                self.agent.symlink_to(self.agent)
                raise ValueError("build failed")

    def test_remove_only_unlinks_entries_in_this_new_scratch(self):
        source = self.project / "original"
        source.write_bytes(b"keep")
        with rlm.cleanup.scratch("build", on_exit="remove") as data:
            created = json.loads((data.parent / "owner.json").read_bytes())["createdAt"]
            nested = data / "nested"
            nested.mkdir()
            (nested / "copied").hardlink_to(source)
            (nested / "alias").hardlink_to(source)
            (nested / "generated").write_bytes(b"generated")
            info = (nested / "generated").stat()
        self.assertFalse(data.parent.exists())
        self.assertFalse((self.v2 / "ready").exists())
        self.assert_event(data, "removed", created, unlinked=min(info.st_size, info.st_blocks * 512))
        self.assertEqual(source.read_bytes(), b"keep")

    def test_exception_blocks_scratch_for_both_policies(self):
        for policy in ("remove", "release"):
            with self.subTest(policy=policy), self.assertRaisesRegex(ValueError, "build failed"):
                with rlm.cleanup.scratch("build", on_exit=policy) as data:
                    (data / "partial").touch()
                    raise ValueError("build failed")
            self.assertTrue((data / "partial").exists())
            self.assertFalse((self.v2 / "ready").exists())
            record = json.loads((data.parent / "owner.json").read_bytes())
            self.assertEqual((record["state"], record["reason"]), ("blocked", "body_exception"))
            self.assert_event(data, "blocked", record["createdAt"], reason="body_exception")

    def test_writer_inheriting_shared_lease_blocks_both_finalizers(self):
        child = "import sys, os; os.fstat(int(sys.argv[1])); print('ready', flush=True); sys.stdin.read()"
        for policy in ("release", "remove"):
            with self.subTest(policy=policy), ExitStack() as jobs:
                with self.assertRaisesRegex(PermissionError, "writer_busy"):
                    with rlm.cleanup.scratch("build", on_exit=policy) as data:
                        with rlm.cleanup.writer_fds() as (fd,):
                            self.assertGreaterEqual(fd, 10)
                            self.assertFalse(os.get_inheritable(fd))
                            self.assertTrue(os.path.samestat(data.parent.stat(), os.fstat(fd)))
                            proc = jobs.enter_context(subprocess.Popen(
                                [sys.executable, "-B", "-c", child, str(fd)], pass_fds=(fd,),
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            ))
                        self.assertEqual(proc.stdout.readline(), b"ready\n")
                        with self.assertRaises(OSError):
                            os.fstat(fd)
                self.assertIsNone(proc.poll())
                self.assertTrue(data.is_dir())
                proc.stdin.close()
                self.assertEqual(proc.wait(), 0)
                record = json.loads((data.parent / "owner.json").read_bytes())
                self.assertEqual((record["state"], record["reason"]), ("blocked", "writer_busy"))
                self.assert_event(data, "blocked", record["createdAt"], reason="writer_busy")

    def test_job_leases_are_local_to_one_launch_and_can_finish_on_another_thread(self):
        with rlm.cleanup.scratch("user") as user, ExitStack() as job:
            managed = job.enter_context(rlm.cleanup._scratch("shell", scope="job"))
            with rlm.cleanup.writer_fds(managed) as fds:
                self.assertEqual(
                    {os.fstat(fd).st_ino for fd in fds},
                    {user.parent.stat().st_ino, managed.parent.stat().st_ino},
                )
            with rlm.cleanup.writer_fds() as (fd,), ThreadPoolExecutor(max_workers=1) as pool:
                self.assertTrue(os.path.samestat(os.fstat(fd), user.parent.stat()))
                pool.submit(job.close).result()
                self.assertTrue(managed.with_name("sealed").is_dir())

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

    @unittest.skipUnless(sys.platform == "darwin", "native open-handle check")
    def test_direct_discard_checks_unleased_open_files(self):
        with self.assertRaisesRegex(PermissionError, "writer_busy"):
            with rlm.cleanup.scratch("unleased writer", on_exit="remove") as data:
                self.enterContext((data / "partial").open("wb"))
        self.assertTrue((data / "partial").exists())
        self.assertEqual(json.loads((data.parent / "owner.json").read_bytes())["state"], "blocked")

    def test_partial_direct_removal_credits_only_successful_unlinks(self):
        unlink = os.unlink
        removed = []

        def fail_second(name, **kwargs):
            if name in ("one", "two") and removed:
                raise PermissionError("late failure")
            unlink(name, **kwargs)
            removed.append(name)

        with patch.object(os, "unlink", side_effect=fail_second), self.assertRaises(PermissionError):
            with rlm.cleanup.scratch("partial", on_exit="remove") as data:
                for name in ("one", "two"):
                    (data / name).write_bytes(b"X" * 4096)
        self.assertEqual(len(list(data.iterdir())), 1)
        self.assertEqual(json.loads((self.v2 / "lifecycle" / f"{data.parent.name}.json").read_bytes())["unlinkedBytes"], 4096)

    def test_remove_framework_links_as_leaves(self):
        with rlm.cleanup.scratch("bundle", on_exit="remove") as data:
            framework = data / "App.framework"
            versions = framework / "Versions"
            (versions / "A" / "Resources").mkdir(parents=True)
            (versions / "A" / "App").write_bytes(b"test")
            (versions / "Current").symlink_to("A")
            (framework / "Resources").symlink_to("Versions/Current/Resources")
            (framework / "App").symlink_to("Versions/Current/App")
        self.assertFalse(data.parent.exists())

    def test_remove_preflights_every_link_before_deleting_siblings(self):
        for target in ("../generated", "missing", "cycle", "file/child", "./file", "file//child"):
            with self.subTest(target=target), self.assertRaises(PermissionError):
                with rlm.cleanup.scratch("bundle", on_exit="remove") as data:
                    (data / "generated").touch()
                    nested = data / "nested"
                    nested.mkdir()
                    (nested / "file").touch()
                    (nested / "cycle").symlink_to("link")
                    (nested / "link").symlink_to(target)
            self.assertTrue((data / "generated").exists())
            self.assertTrue((nested / "link").is_symlink())
            record = json.loads((data.parent / "owner.json").read_bytes())
            self.assertEqual((record["state"], record["reason"]), ("blocked", "unsafe_link"))

    def test_remove_rejects_external_links_special_and_protected_files(self):
        keep = self.project / "keep"
        keep.touch()
        for name in (
            "symlink", ".git", "signing.PEM", "keystore.properties", "local.properties", "signing.key.old",
            "fifo", ".prime", "sessions", ".bash_history", ".gitmodules", "updater.token.bak",
        ):
            with self.subTest(name=name), self.assertRaises(PermissionError):
                with rlm.cleanup.scratch("build", on_exit="remove") as data:
                    sibling = data / "generated"
                    sibling.touch()
                    protected = data / "nested" / name
                    protected.parent.mkdir()
                    if name == "symlink":
                        protected.symlink_to(self.project)
                    elif name == "fifo":
                        os.mkfifo(protected)
                    else:
                        protected.touch()
            self.assertTrue(sibling.exists())
            self.assertTrue(protected.exists())
            self.assertTrue(keep.exists())
            self.assertEqual(json.loads((data.parent / "owner.json").read_bytes())["state"], "blocked")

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
        receipt = self.v2 / "generated" / (hashlib.sha256(str(self.project).encode()).hexdigest() + ".json")
        published = json.loads(receipt.read_bytes())
        self.assertFalse((self.store / "generated").exists())
        self.assertRegex(published["jobId"], "^[a-f0-9]{32}$")
        self.assertGreater(published["updatedAt"], 0)
        self.assertEqual(published, {
            "version": 2, "session": "saved", "project": str(self.project),
            "jobId": published["jobId"], "updatedAt": published["updatedAt"],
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
                self.assertFalse((self.v2 / "generated").exists())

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
