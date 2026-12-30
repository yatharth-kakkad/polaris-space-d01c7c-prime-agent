"""Exercise the real filesystem, shell and Git worktree boundaries of rlm.sandbox."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import rlm
from rlm.sandbox import sandbox


class SandboxTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(tempfile, "gettempdir", return_value=str(self.root)))
        self.source = self.root / "project with spaces"
        self.source.mkdir()
        self.pid_dir = self.root / "pa-sandboxes" / f"owner-{os.getpid()}"
        self.addCleanup(sandbox.cleanup_all)

    def git(self, *args: str, cwd: Path | None = None) -> str:
        return subprocess.check_output(
            ["git", "-c", f"core.hooksPath={os.devnull}", *args], cwd=cwd or self.source, text=True
        ).strip()

    def init_repo(self) -> None:
        self.git("init", "-q")
        self.git("add", ".")
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "base")

    def put_artifacts(self, directory: Path) -> None:
        for name in ("target", "node_modules", ".venv", "venv", "__pycache__", "build", "dist",
                     ".pytest_cache", ".mypy_cache", ".ruff_cache"):
            (directory / name).mkdir()
            (directory / name / "artifact").write_bytes(b"ignored")
        with (directory / "oversize").open("wb") as output:
            output.truncate(5 * 1024 * 1024 + 1)

    @unittest.skipUnless(shutil.which("git"), "requires Git worktrees")
    def test_dirty_subdirectory_worktree_applies_only_child_changes(self) -> None:
        src = self.source / "pkg"
        src.mkdir()
        (self.source / ".gitignore").write_text("ignored\n")
        (src / "value").write_text("clean\n")
        (src / "deleted").write_text("obsolete\n")
        self.init_repo()
        self.git("config", "diff.noprefix", "true")
        (src / "value").write_text("staged\n")
        (src / "staged").write_text("new\n")
        self.git("add", "pkg")
        (src / "value").write_text("dirty\n")
        (src / "deleted").unlink()
        (src / "untracked").write_text("local\n")
        (src / "ignored").write_text("ignored\n")
        self.put_artifacts(src)
        before = self.git("worktree", "list", "--porcelain")
        staged = self.git("diff", "--cached")
        objects = set((self.source / ".git/objects").rglob("*"))

        sb = sandbox.create(src, label="solution")
        work = Path(sb.sandbox_dir)
        self.assertTrue(work.is_relative_to(self.pid_dir / sb.sandbox_id))
        self.assertEqual((sb.kind, sb.repo_root, sb.source_dir, sb.rel_subdir),
                         ("git_worktree", str(self.source), str(src), "pkg"))
        self.assertEqual(self.git("rev-parse", "--abbrev-ref", "HEAD", cwd=work), "HEAD")
        self.assertEqual({p.name for p in work.iterdir()}, {"value", "staged", "untracked"})
        self.assertEqual((work / "value").read_text(), "dirty\n")
        self.assertEqual(sb.diff(), {"diff_stat": "", "patch": "", "changed_files": []})

        (work / "value").write_text("winner\n")
        (work / "untracked").unlink()
        (work / "new file").write_bytes(b"\0binary\xff")
        delta = sandbox.diff(sb.sandbox_id)
        self.assertEqual(delta["changed_files"], ["pkg/new file", "pkg/untracked", "pkg/value"])
        self.assertIn("-dirty\n+winner", delta["patch"])
        self.assertIn("3 files changed", delta["diff_stat"])
        self.assertEqual((src / "value").read_text(), "dirty\n")
        self.assertTrue(sandbox.apply(sb.sandbox_id)["applied"])
        self.assertEqual((src / "value").read_text(), "winner\n")
        self.assertFalse((src / "untracked").exists())
        self.assertEqual((src / "new file").read_bytes(), b"\0binary\xff")
        self.assertEqual(self.git("diff", "--cached"), staged)
        self.assertEqual(self.git("worktree", "list", "--porcelain"), before)
        self.assertEqual(set((self.source / ".git/objects").rglob("*")), objects)
        self.assertFalse(self.pid_dir.exists())

    @unittest.skipUnless(shutil.which("git"), "requires Git worktrees")
    def test_spawn_baseline_includes_tracked_edits_after_the_name_scan(self) -> None:
        first = self.source / "first"
        late = self.source / "another file"
        first.write_text("head\n")
        late.write_bytes(b"\0head")
        self.init_repo()
        first.write_text("local\n")
        module = sys.modules["rlm.sandbox"]
        git = module._git

        async def snapshot():
            loop = asyncio.get_running_loop()
            ready = asyncio.Event()
            release = threading.Event()

            def gated_git(cwd, *args, **kwargs):
                if cwd == self.source and args[0] == "diff" and "--binary" in args:
                    loop.call_soon_threadsafe(ready.set)
                    if not release.wait(timeout=5):
                        raise AssertionError("snapshot blocked the event loop")
                return git(cwd, *args, **kwargs)

            with patch.object(module, "_git", gated_git):
                task = asyncio.create_task(module._create_for_spawn(str(self.source), label="worker"))
                try:
                    await asyncio.wait_for(ready.wait(), timeout=5)
                    late.write_bytes(b"\0concurrent")
                finally:
                    release.set()
                return await task

        with asyncio.run(snapshot()) as sb:
            work = Path(sb.sandbox_dir)
            self.assertEqual((work / first.name).read_text(), "local\n")
            self.assertEqual((work / late.name).read_bytes(), b"\0concurrent")
            self.assertEqual(sb.diff(), {"diff_stat": "", "patch": "", "changed_files": []})

    @unittest.skipUnless(shutil.which("git"), "requires Git worktrees")
    def test_head_baseline_and_candidate_are_isolated_and_cleaned_on_error(self) -> None:
        (self.source / ".gitignore").write_text("ignored/\n")
        (self.source / "value").write_text("head\n")
        (self.source / "deleted").write_text("at head\n")
        self.init_repo()
        (self.source / "value").write_text("staged\n")
        (self.source / "staged").write_text("new staged\n")
        self.git("add", "value", "staged")
        (self.source / "value").write_text("candidate\n")
        (self.source / "deleted").unlink()
        (self.source / "local").write_text("untracked\n")
        (self.source / "ignored").mkdir()
        (self.source / "ignored/cache").write_text("keep\n")
        self.put_artifacts(self.source)
        before_status = self.git("status", "--porcelain=v1", "--untracked-files=all")
        before_index = self.git("diff", "--cached", "--binary")
        before_worktrees = self.git("worktree", "list", "--porcelain")
        module = sys.modules["rlm.sandbox"]

        with self.assertRaisesRegex(RuntimeError, "simulated failure"):
            with patch.object(module, "_untracked", wraps=module._untracked) as untracked, \
                 patch.object(module, "_git_delta", wraps=module._git_delta) as delta:
                with sandbox.create(self.source, include_local_changes=False) as head:
                    self.assertEqual((untracked.call_count, delta.call_count), (0, 0))
                    with sandbox.create(self.source) as candidate:
                        self.assertEqual((untracked.call_count, delta.call_count), (1, 1))
                        baseline, modified = Path(head.sandbox_dir), Path(candidate.sandbox_dir)
                        self.assertEqual(self.git("status", "--porcelain", cwd=baseline), "")
                        self.assertEqual((baseline / "value").read_text(), "head\n")
                        self.assertEqual((modified / "value").read_text(), "candidate\n")
                        self.assertTrue((baseline / "deleted").exists())
                        self.assertFalse((modified / "deleted").exists())
                        for name in ("staged", "local", "ignored", "node_modules", "oversize"):
                            self.assertFalse((baseline / name).exists(), name)
                        self.assertEqual((modified / "local").read_text(), "untracked\n")
                        self.assertEqual(head.diff()["changed_files"], [])
                        self.assertEqual(candidate.diff()["changed_files"], [])
                        outputs = []
                        for sb in (head, candidate):
                            result = asyncio.run(sb.run_check("cat value; echo check > check-output"))
                            self.assertTrue(result["passed"])
                            outputs.append(result["output_tail"])
                        self.assertEqual(outputs, ["head", "candidate"])
                        raise RuntimeError("simulated failure")

        self.assertEqual(self.git("status", "--porcelain=v1", "--untracked-files=all"), before_status)
        self.assertEqual(self.git("diff", "--cached", "--binary"), before_index)
        self.assertEqual(self.git("worktree", "list", "--porcelain"), before_worktrees)
        self.assertEqual((self.source / "value").read_text(), "candidate\n")
        self.assertEqual((self.source / "local").read_text(), "untracked\n")
        self.assertEqual((self.source / "ignored/cache").read_text(), "keep\n")
        self.assertEqual((self.source / "node_modules/artifact").read_bytes(), b"ignored")
        self.assertFalse((self.source / "check-output").exists())
        self.assertFalse(self.pid_dir.exists())

    def test_head_baseline_requires_a_git_repository(self) -> None:
        with self.assertRaisesRegex(ValueError, "Git repository"):
            sandbox.create(self.source, include_local_changes=False)
        self.assertEqual(sandbox.list(), [])
        self.assertFalse(self.pid_dir.exists())

    def test_non_git_fallback_has_exact_baseline_and_preflights_all_writes(self) -> None:
        nested = self.source / "nested"
        nested.mkdir()
        self.put_artifacts(nested)
        (self.source / "remove").write_text("old\n")
        (nested / "value").write_text("one")
        with patch.object(sys, "platform", "linux"):
            sb = sandbox.create(self.source)
        work = Path(sb.sandbox_dir)
        self.assertEqual([p.name for p in (work / "nested").iterdir()], ["value"])
        (work / "nested/value").write_text("two")
        (work / "remove").unlink()
        (work / "added").write_text("new\n")
        (nested / "value").write_text("concurrent edit")
        delta = sb.diff()
        self.assertEqual(delta["changed_files"], ["added", "nested/value", "remove"])
        self.assertIn("-one\n\\ No newline at end of file\n+two", delta["patch"])
        with self.assertRaisesRegex(RuntimeError, "changed"):
            sb.apply()
        self.assertFalse((self.source / "added").exists())
        self.assertEqual((nested / "value").read_text(), "concurrent edit")
        (nested / "value").write_text("one")
        self.assertTrue(sb.apply(cleanup_after=False)["applied"])
        self.assertEqual((nested / "value").read_text(), "two")
        self.assertEqual((self.source / "added").read_text(), "new\n")
        self.assertFalse((self.source / "remove").exists())
        self.assertEqual(sandbox.list(), [sb])
        sandbox.cleanup_all()
        sandbox.cleanup(sb)
        self.assertFalse(self.pid_dir.exists())

    @unittest.skipUnless(shutil.which("git"), "requires Git worktrees")
    def test_git_preflight_conflict_does_not_copy_new_files(self) -> None:
        (self.source / "value").write_text("original\n")
        self.init_repo()
        with sandbox.create(self.source) as sb:
            work = Path(sb.sandbox_dir)
            (work / "added").write_text("new\n")
            (work / "value").write_text("solution\n")
            (self.source / "value").write_text("concurrent\n")
            with self.assertRaisesRegex(RuntimeError, "git apply"):
                sb.apply()
            self.assertFalse((self.source / "added").exists())
            self.assertEqual((self.source / "value").read_text(), "concurrent\n")
            self.assertTrue(work.exists())

    def test_non_git_mid_apply_io_error_rolls_back_files_and_directories(self) -> None:
        (self.source / "a").write_text("before")
        with sandbox.create(self.source) as sb:
            work = Path(sb.sandbox_dir)
            (work / "a").write_text("after")
            for name in ("new/sub1", "new/sub2"):
                (work / name).mkdir(parents=True)
                (work / name / "b").write_text("extra")
            (work / "z").write_text("cannot write")
            replace = os.replace

            def fail_last(src, dest):
                if dest == self.source / "z":
                    raise OSError("failed write")
                replace(src, dest)

            with patch.object(os, "replace", new=fail_last), self.assertRaisesRegex(OSError, "failed write"):
                sb.apply()
            self.assertEqual(list(self.source.iterdir()), [self.source / "a"])
            self.assertEqual((self.source / "a").read_text(), "before")

    @unittest.skipUnless(os.name == "posix", "POSIX process groups and pipes")
    def test_check_cwd_pipefail_bounded_tail_and_timeout(self) -> None:
        (self.source / "answer").write_text("0")
        with sandbox.create(self.source) as sb:
            (Path(sb.sandbox_dir) / "answer").write_text("42")
            command = 'test "$(cat answer)" = 42 && printf "%050000dok" 1'
            good = asyncio.run(sandbox.run_check(sb.sandbox_id, command))
            self.assertTrue(good["passed"])
            self.assertTrue(good["output_tail"].endswith("ok"))
            self.assertLess(len(good["output_tail"]), 5000)
            failure = asyncio.run(sb.run_check("false | true"))
            self.assertEqual((failure["passed"], failure["exit_code"]), (False, 1))
            timeout = asyncio.run(sb.run_check("sleep 60 | cat", timeout_s=0.1))
            self.assertEqual((timeout["passed"], timeout["exit_code"]), (False, 124))
            self.assertIn("timed out", timeout["output_tail"])
        self.assertFalse(self.pid_dir.exists())
        self.assertEqual((self.source / "answer").read_text(), "0")

    @unittest.skipUnless(os.name == "posix", "POSIX symlinks")
    def test_replaced_sandbox_cannot_redirect_a_check_into_the_source(self) -> None:
        with sandbox.create(self.source) as sb:
            work = Path(sb.sandbox_dir)
            work.rename(work.with_name("moved"))
            work.symlink_to(self.source, target_is_directory=True)
            with self.assertRaisesRegex(RuntimeError, "symlink"):
                asyncio.run(sb.run_check("touch escaped"))
        self.assertFalse((self.source / "escaped").exists())

    @unittest.skipUnless(os.name == "posix" and shutil.which("git"), "requires Git worktrees and symlinks")
    def test_cleanup_unlinks_a_replaced_workspace_without_touching_source(self) -> None:
        (self.source / "value").write_text("user data\n")
        self.init_repo()
        linked = self.root / "user-worktree"
        self.git("worktree", "add", "--quiet", "--detach", str(linked), "HEAD")
        before = self.git("worktree", "list", "--porcelain")
        with sandbox.create(linked, include_local_changes=False) as sb:
            work = Path(sb.sandbox_dir)
            work.rename(work.with_name("moved"))
            work.symlink_to(linked, target_is_directory=True)
            with self.assertRaisesRegex(RuntimeError, "symlink"):
                asyncio.run(sb.run_check("touch escaped"))
        self.assertEqual((linked / "value").read_text(), "user data\n")
        self.assertFalse((linked / "escaped").exists())
        self.assertEqual(self.git("worktree", "list", "--porcelain"), before)
        self.assertFalse(self.pid_dir.exists())

    @unittest.skipUnless(shutil.which("git"), "requires Git worktrees")
    def test_locked_worktree_survives_cleanup_and_can_be_retried_by_child_id(self) -> None:
        (self.source / "value").write_text("original")
        self.init_repo()
        sb = sandbox.create(self.source, label="worker")
        sandbox.attach_child("child", sb.sandbox_id)
        work = Path(sb.sandbox_dir)
        (work / "value").write_text("child edit")
        self.git("worktree", "lock", str(work))
        try:
            with self.assertRaises(RuntimeError):
                sandbox.cleanup_child("child")
            self.assertEqual((work / "value").read_text(), "child edit")
            self.assertEqual(sandbox.list(), [sb])
        finally:
            self.git("worktree", "unlock", str(work))
        sandbox.cleanup_child("child")
        self.assertFalse(work.exists())

    def exited_sandbox(self, *, crash: bool, setup: str = "") -> Path:
        script = ("import os, sys; from pathlib import Path; from rlm.sandbox import sandbox; "
                  "sb = sandbox.create(sys.argv[1]); work = Path(sb.sandbox_dir); print(work, flush=True)\n"
                  f"{setup}\n")
        env = {**os.environ, "TMPDIR": str(self.root), "TMP": str(self.root), "TEMP": str(self.root),
               "PYTHONPATH": str(Path(rlm.__file__).resolve().parents[1])}
        return Path(subprocess.check_output(
            [sys.executable, "-c", script + ("os._exit(0)" if crash else ""), str(self.source)],
            env=env, text=True,
        ).strip())

    @unittest.skipUnless(shutil.which("git"), "requires Git worktrees")
    def test_normal_exit_and_orphan_sweep_release_git_metadata(self) -> None:
        (self.source / "value").write_text("v\n")
        self.init_repo()
        # A registered checkout on an offline volume is not a sandbox orphan.
        offline = self.root / "offline"
        self.git("worktree", "add", "--quiet", "--detach", str(offline), "HEAD")
        shutil.rmtree(offline)
        before = self.git("worktree", "list", "--porcelain")
        for crash in (False, True):
            with self.subTest(crash=crash):
                work = self.exited_sandbox(crash=crash)
                self.assertEqual(work.exists(), crash)
                self.assertEqual(sandbox.sweep_orphans(), int(crash))
                self.assertEqual(self.git("worktree", "list", "--porcelain"), before)
                self.assertFalse(work.parent.parent.exists())
                self.assertFalse((self.root / "pa-sandboxes").exists())

    @unittest.skipUnless(shutil.which("git"), "requires Git worktrees")
    def test_automatic_cleanup_preserves_child_claims_and_local_work(self) -> None:
        (self.source / "value").write_text("v\n")
        (self.source / ".gitignore").write_text("ignored\n")
        self.init_repo()
        for setup in ("sandbox.attach_child('worker', sb.sandbox_id)", "(work / 'value').write_text('edit')"):
            with self.subTest(setup=setup):
                work = self.exited_sandbox(crash=False, setup=setup)
                self.assertTrue(work.is_dir())
                self.assertEqual(sandbox.sweep_orphans(), 0)
                self.assertTrue(work.is_dir())

        for change in ("untracked", "ignored", "branch", "commit"):
            with self.subTest(change=change):
                work = self.exited_sandbox(crash=True)
                if change == "branch":
                    self.git("checkout", "-qb", "saved", cwd=work)
                elif change == "commit":
                    self.git("-c", "user.name=Test", "-c", "user.email=test@example.org",
                             "commit", "-qm", "detached work", "--allow-empty", cwd=work)
                else:
                    (work / change).write_text("keep")
                before = self.git("worktree", "list", "--porcelain")
                self.assertEqual(sandbox.sweep_orphans(), 0)
                self.assertTrue(work.is_dir())
                self.assertEqual(self.git("worktree", "list", "--porcelain"), before)

    @unittest.skipUnless(os.name == "posix" and shutil.which("git"), "requires Git worktrees and symlinks")
    def test_orphan_sweep_leaves_replaced_workspace_and_unknown_siblings_alone(self) -> None:
        (self.source / "value").write_text("v\n")
        self.init_repo()
        work = self.exited_sandbox(crash=True)
        saved = work.with_name("saved")
        work.rename(saved)
        work.symlink_to(self.source, target_is_directory=True)
        sibling = work.parent.parent / "notes"
        sibling.write_text("keep")
        self.assertEqual(sandbox.sweep_orphans(), 0)
        self.assertTrue(work.is_symlink())
        self.assertEqual((saved / "value").read_text(), "v\n")
        self.assertEqual(sibling.read_text(), "keep")

    def test_spawn_isolate_creates_worktree_applies_by_handle_and_cleans_on_delete(self) -> None:
        import asyncio
        from unittest.mock import AsyncMock, patch
        import rlm

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
            subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=repo, check=True)
            (repo / "app.txt").write_text("v1\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

            seen_kw: list[dict] = []

            async def fake_host(req_type: str, payload: dict | None = None):
                if req_type == "rlm.run":
                    seen_kw.append(dict((payload or {}).get("kwargs") or {}))
                    return {
                        "rlm_child_id": "sub-iso-1",
                        "name": "worker-a",
                        "session_dir": str(Path(tmp) / "sess"),
                        "model": "test/model",
                    }
                if req_type == "rlm.delete_subagent":
                    return {
                        "subagent": {
                            "rlm_child_id": "sub-iso-1",
                            "session_name": "worker-a",
                            "session_dir": str(Path(tmp) / "sess"),
                            "status": "completed",
                        }
                    }
                return {}

            async def exercise() -> None:
                with patch.object(rlm, "host_request", new=AsyncMock(side_effect=fake_host)):
                    handle = await rlm.spawn(
                        "Edit app.txt", name="worker-a", cwd=str(repo), isolate=True
                    )
                    self.assertIsNotNone(handle.sandbox_id)
                    self.assertIsNotNone(handle.sandbox_dir)
                    self.assertEqual(seen_kw[0]["cwd"], handle.sandbox_dir)
                    # Simulate child edit inside isolated worktree
                    (Path(handle.sandbox_dir) / "app.txt").write_text("v2\n", encoding="utf-8")
                    self.assertEqual((repo / "app.txt").read_text(encoding="utf-8"), "v1\n")
                    # Inspect & apply directly using handle (cleanup_after=False to also verify delete_subagent cleanup)
                    d = rlm.sandbox.diff(handle)
                    self.assertIn("app.txt", d["changed_files"])
                    rlm.sandbox.apply(handle, cleanup_after=False)
                    self.assertEqual((repo / "app.txt").read_text(encoding="utf-8"), "v2\n")
                    await rlm.delete_subagent(handle)
                    self.assertFalse(Path(handle.sandbox_dir).exists())

            asyncio.run(exercise())
