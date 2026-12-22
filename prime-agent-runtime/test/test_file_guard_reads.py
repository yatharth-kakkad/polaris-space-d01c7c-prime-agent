"""Unit tests for cross-session read tracking in `rlm.file_guard`."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from rlm import file_guard


class FileGuardCrossSessionReadsTest(unittest.TestCase):
    def setUp(self) -> None:
        file_guard.install()
        file_guard.reset()
        self.events: list[dict] = []
        self.event_arrived = threading.Event()

        def _sink(payload: dict) -> None:
            self.events.append(payload)
            self.event_arrived.set()

        file_guard.set_activity_emitter(_sink, debounce_seconds=0.05)

    def tearDown(self) -> None:
        file_guard.set_activity_emitter(None, debounce_seconds=file_guard.ACTIVITY_DEBOUNCE_SECONDS)
        file_guard.disable(clear=True)

    def test_cross_session_ignore_filter(self) -> None:
        home_prime = os.path.normcase(os.path.realpath(os.path.expanduser("~/.prime")))
        ignored_paths = [
            "/tmp/scratch.py",
            "/private/tmp/scratch.py",
            "/var/folders/ab/cd/T/foo.txt",
            os.path.join(home_prime, "agent", "state.json"),
            "/workspace/repo/.git/HEAD",
            "/workspace/repo/node_modules/pkg/index.js",
            "/workspace/repo/target/debug/app",
            "/workspace/repo/.venv/lib/x.py",
            "/workspace/repo/venv/lib/x.py",
            "/workspace/repo/.cargo/config.toml",
            "/workspace/repo/dist/bundle.js",
            "/workspace/repo/build/out.o",
            "/workspace/repo/.next/cache/a.json",
            "/workspace/repo/.pytest_cache/v/cache",
            "/workspace/repo/.mypy_cache/3.12/a.json",
            "/workspace/repo/.ruff_cache/0.1/a",
        ]
        for path in ignored_paths:
            self.assertTrue(
                file_guard._is_cross_session_ignored(path),
                f"expected ignored: {path}",
            )

        self.assertFalse(file_guard._is_cross_session_ignored("/workspace/repo/src/lib.rs"))
        self.assertFalse(file_guard._is_cross_session_ignored("/Users/dev/project/app.py"))

        with patch.dict(
            os.environ,
            {
                "PRIME_AGENT_DIR": "/custom/prime-state",
                "PI_CODING_AGENT_DIR": "/custom/pi-state",
            },
        ):
            self.assertTrue(file_guard._is_cross_session_ignored("/custom/prime-state/sessions/a.jsonl"))
            self.assertTrue(file_guard._is_cross_session_ignored("/custom/pi-state/config.json"))

    def test_reads_emit_once_per_revision_and_flush_on_debounce_timer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace_file = Path(tmp) / "src" / "app.py"
            workspace_file.parent.mkdir(parents=True)
            workspace_file.write_text("v1\n", encoding="utf-8")
            file_guard.flush_activity()
            self.events.clear()
            self.event_arrived.clear()

            # Allow this temp workspace path through the cross-session filter while keeping
            # segment/agent-dir filtering intact.
            with (
                patch.object(file_guard, "_CROSS_SESSION_IGNORED_POSIX_PREFIXES", ()),
                patch.object(file_guard, "_get_cross_session_ignored_prefixes", return_value=()),
            ):
                _ = workspace_file.read_text(encoding="utf-8")
                self.assertTrue(
                    self.event_arrived.wait(timeout=1.0),
                    "debounced read activity did not fire",
                )
                canonical = os.path.normcase(os.path.realpath(workspace_file))
                self.assertEqual(len(self.events), 1)
                self.assertEqual(self.events[0], {"paths": [], "cwds": [], "reads": [canonical]})

                # Second read of the unchanged file must NOT re-emit.
                self.events.clear()
                self.event_arrived.clear()
                _ = workspace_file.read_text(encoding="utf-8")
                file_guard.flush_activity()
                self.assertEqual(self.events, [])

                # Once the file changes on disk (size/mtime), the next read emits again.
                with file_guard.suppress():
                    workspace_file.write_text("v2 with different length\n", encoding="utf-8")
                    st = os.stat(workspace_file)
                    os.utime(workspace_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
                _ = workspace_file.read_text(encoding="utf-8")
                file_guard.flush_activity()
                self.assertEqual(len(self.events), 1)
                self.assertEqual(self.events[0]["reads"], [canonical])

                # Local read-before-edit snapshot remains intact.
                file_guard.check_before_edit(workspace_file)

    def test_ignored_segments_do_not_emit_reads_and_writes_omit_empty_reads_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            git_file = Path(tmp) / ".git" / "HEAD"
            git_file.parent.mkdir(parents=True)
            git_file.write_text("ref: refs/heads/main\n", encoding="utf-8")
            regular_file = Path(tmp) / "main.rs"
            regular_file.write_text("fn main() {}\n", encoding="utf-8")
            file_guard.flush_activity()
            self.events.clear()

            with (
                patch.object(file_guard, "_CROSS_SESSION_IGNORED_POSIX_PREFIXES", ()),
                patch.object(file_guard, "_get_cross_session_ignored_prefixes", return_value=()),
            ):
                _ = git_file.read_text(encoding="utf-8")
                file_guard.flush_activity()
                self.assertEqual(self.events, [])

                # Pure write omits the "reads" key.
                regular_file.write_text("fn main() { println!(\"hi\"); }\n", encoding="utf-8")
                file_guard.flush_activity()
                self.assertEqual(len(self.events), 1)
                self.assertNotIn("reads", self.events[0])

    def test_tmp_and_prime_reads_never_emit_even_without_patch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ephemeral.txt"
            p.write_text("hello", encoding="utf-8")
            file_guard.flush_activity()
            self.events.clear()

            _ = p.read_text(encoding="utf-8")
            file_guard.flush_activity()
            self.assertEqual(self.events, [])

    def test_emitted_reads_lru_is_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            file_guard.set_activity_emitter(self.events.append, debounce_seconds=5.0)
            with (
                patch.object(file_guard, "_CROSS_SESSION_IGNORED_POSIX_PREFIXES", ()),
                patch.object(file_guard, "_get_cross_session_ignored_prefixes", return_value=()),
                patch.object(file_guard, "MAX_EMITTED_READS", 4),
            ):
                files = []
                for idx in range(6):
                    p = Path(tmp) / f"f{idx}.txt"
                    with file_guard.suppress():
                        p.write_text(f"v{idx}", encoding="utf-8")
                    files.append(p)
                for p in files:
                    _ = p.read_text(encoding="utf-8")
                file_guard.flush_activity()
                self.assertEqual(len(file_guard._emitted_reads), 4)
                self.events.clear()

                # Evicted oldest file (f0) re-emits when read again; newest (f5) stays deduped.
                _ = files[5].read_text(encoding="utf-8")
                file_guard.flush_activity()
                self.assertEqual(self.events, [])

                _ = files[0].read_text(encoding="utf-8")
                file_guard.flush_activity()
                self.assertEqual(len(self.events), 1)
                self.assertEqual(
                    self.events[0]["reads"],
                    [os.path.normcase(os.path.realpath(files[0]))],
                )


if __name__ == "__main__":
    unittest.main()
