"""Review-only tempfile and sandbox discovery, using isolated saved-session stores."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from rlm import cleanup, file_guard, sandbox


@unittest.skipUnless(os.name == "posix", "cleanup receipts require POSIX descriptors")
class TempDiscoveryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(tempfile, "tempdir", str(self.root)))
        agent = self.root / "agent"
        agent.mkdir(mode=0o700)
        self.observed = agent / "build-outputs" / "v2" / "observed"
        self.project = self.root / "project λ"
        self.project.mkdir()
        self.enterContext(chdir(self.project))
        self.enterContext(patch.dict(os.environ, {
            **{k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
            "PRIME_AGENT_CODING_AGENT_DIR": str(agent), "RLM_SESSION_ID": "saved",
            "GIT_CEILING_DIRECTORIES": str(self.root), "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        }, clear=True))
        file_guard.install()
        file_guard.reset()
        self.addCleanup(file_guard.disable)

    def records(self) -> dict[Path, dict]:
        rows = (json.loads(path.read_bytes()) for path in self.observed.glob("*.json"))
        return {Path(row["path"]): row for row in rows}

    def test_tempfile_audit_defers_until_flush_and_keeps_the_launch_cwd(self) -> None:
        cwd = self.project / "nested"
        cwd.mkdir()
        with chdir(cwd):
            raw = Path(os.fsdecode(tempfile.mkdtemp(dir=b"."))).resolve()
            swapped = Path(tempfile.mkdtemp())
            swapped.rmdir()
            swapped.symlink_to(self.project, target_is_directory=True)
            Path(tempfile.mkdtemp()).rmdir()
            with file_guard.suppress():
                tempfile.mkdtemp()
            with patch.dict(os.environ, {"RLM_SESSION_ID": "another"}):
                tempfile.mkdtemp()
        self.assertFalse(self.observed.exists())
        before = file_guard.write_generation()
        file_guard.flush_activity(writes_only=True)
        self.assertEqual(file_guard.write_generation(), before)
        rows = self.records()
        self.assertEqual(set(rows), {raw})
        info, row = raw.stat(), rows[raw]
        self.assertEqual(
            (row["kind"], row["state"], row["project"], row["device"], row["inode"]),
            ("temporary", "retained", str(cwd), info.st_dev, info.st_ino),
        )
        file_guard.flush_activity()
        self.assertEqual(self.records(), rows)

    def test_tempfile_burst_is_bounded_between_cells(self) -> None:
        for _ in range(file_guard.MAX_ACTIVITY_ITEMS + 1):
            tempfile.mkdtemp()
        file_guard.flush_activity()
        self.assertEqual(len(self.records()), file_guard.MAX_ACTIVITY_ITEMS)

    def test_named_copy_shares_one_job_without_a_generic_tempfile_record(self) -> None:
        with sandbox.create(self.project, label="copy") as sb:
            work = Path(sb.sandbox_dir)
            file_guard.flush_activity()
            rows = self.records()
            job = rows[work]["jobId"]
            self.assertEqual(
                {p: (r["kind"], r["state"], r["jobId"]) for p, r in rows.items()},
                {p: ("sandbox", "running", job) for p in (work, work.parent)},
            )
            with patch.dict(os.environ, {"RLM_SESSION_ID": "another"}):
                sb.apply(cleanup_after=False)
            self.assertEqual(len(list(self.observed.glob("*.json"))), 2)
            sb.apply(cleanup_after=False)
            self.assertEqual({r["state"] for r in self.records().values()}, {"retained"})
        self.assertFalse(work.parent.exists())
        self.assertEqual(
            {p: (r["jobId"], r["state"]) for p, r in self.records().items()},
            {p: (job, "finished") for p in (work, work.parent)},
        )

    @unittest.skipUnless(shutil.which("git"), "requires Git worktrees")
    def test_failed_worktree_disposal_keeps_a_reviewable_checkout(self) -> None:
        def git(*args: str) -> None:
            subprocess.run(["git", "-c", f"core.hooksPath={os.devnull}", *args], check=True)

        git("init", "-q")
        git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "base", "--allow-empty")
        with sandbox.create(self.project, label="worker") as sb:
            work = Path(sb.sandbox_dir)
            job = self.records()[work.parent]["jobId"]
            git("worktree", "lock", str(work))
            try:
                with self.assertRaises(RuntimeError):
                    sb.cleanup()
                row = self.records()[work]
                self.assertEqual((row["kind"], row["state"], row["jobId"]), ("worktree", "retained", job))
                self.assertTrue(work.is_dir())
            finally:
                git("worktree", "unlock", str(work))
        self.assertEqual(self.records()[work]["state"], "finished")

    @unittest.skipUnless(Path("/dev/fd").is_dir(), "requires descriptor enumeration")
    def test_check_exec_inherits_managed_writer_lease(self) -> None:
        with sandbox.create(self.project) as sb, cleanup.scratch("check", on_exit="remove"):
            with cleanup.writer_fds() as fds:
                identity = os.fstat(fds[0])
            probe = textwrap.dedent(f"""\
                import os
                for fd in os.listdir('/dev/fd'):
                    try:
                        info = os.fstat(int(fd))
                    except (OSError, ValueError):
                        continue
                    if (info.st_dev, info.st_ino) == ({identity.st_dev}, {identity.st_ino}):
                        break
                else:
                    raise SystemExit('managed writer lease missing')
            """)
            result = asyncio.run(sb.run_check(shlex.join([sys.executable, "-c", probe])))
            self.assertTrue(result["passed"], result["output_tail"])
