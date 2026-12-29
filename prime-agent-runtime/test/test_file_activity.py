"""Unit tests for coalesced file-write & bash cwd activity in `rlm.file_guard`."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from rlm import bash as rlm_bash
from rlm import file_guard


class FileActivityUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        # Do not count tempfile's initial directory probe as a test edit.
        tempfile.gettempdir()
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

    def test_install_registers_only_one_audit_hook(self) -> None:
        with patch.object(sys, "addaudithook") as add_hook:
            file_guard.install()
            file_guard.install()
            add_hook.assert_not_called()

    def test_reads_do_not_emit_but_writes_coalesce_and_dedupe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.txt"
            p2 = Path(tmp) / "b.txt"
            p1.write_text("seed", encoding="utf-8")
            file_guard.flush_activity()
            self.events.clear()
            self.event_arrived.clear()

            # Read-only open should NOT trigger file-write activity.
            _ = p1.read_text(encoding="utf-8")
            file_guard.flush_activity()
            self.assertEqual(self.events, [])

            # Coalesce duplicates in last-write order for the host's bounded watch list.
            p2.write_text("first", encoding="utf-8")
            p1.write_text("v1", encoding="utf-8")
            p1.write_text("v2", encoding="utf-8")
            p2.write_text("hello", encoding="utf-8")

            self.assertTrue(self.event_arrived.wait(timeout=1.0), "debounced activity did not fire")
            self.assertEqual(len(self.events), 1)
            expected = [
                os.path.normcase(os.path.realpath(p1)),
                os.path.normcase(os.path.realpath(p2)),
            ]
            self.assertEqual(self.events[0]["paths"], expected)
            self.assertEqual(self.events[0]["cwds"], [])

    def test_rename_and_unlink_on_opposite_sides_of_a_launch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp).resolve() / "source.py"
            target = source.with_name("target.py")
            with file_guard.suppress():
                source.touch()
            before = file_guard.write_generation()
            source.rename(target)
            launch = file_guard.write_generation()
            file_guard.flush_activity(writes_only=True)
            self.assertGreater(launch, before)
            self.assertEqual(file_guard.write_generation(), launch)

            target.unlink()
            file_guard.flush_activity()
            self.assertGreater(file_guard.write_generation(), launch)
            self.assertEqual(
                self.events,
                [
                    {"paths": [os.path.normcase(source), os.path.normcase(target)], "cwds": []},
                    {"paths": [os.path.normcase(target)], "cwds": []},
                ],
            )

    def test_patch_replace_tracks_only_the_committed_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp).resolve() / ".ap-notes.tmp"
            before = file_guard.write_generation()
            fd, staging = tempfile.mkstemp(prefix=f".ap-{os.getpid()}-", suffix=".tmp", dir=tmp)
            os.close(fd)
            self.assertEqual(file_guard.write_generation(), before)
            os.replace(staging, target)
            file_guard.flush_activity()
            self.assertGreater(file_guard.write_generation(), before)
            self.assertEqual(self.events, [{"paths": [os.path.normcase(target)], "cwds": []}])

    @unittest.skipUnless(os.rename in os.supports_dir_fd, "requires rename with dir_fd")
    def test_rename_skips_only_the_fd_relative_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp).resolve() / "target.py"
            with file_guard.suppress():
                (Path(tmp) / "source.py").touch()
                directory = os.open(tmp, os.O_RDONLY)
            try:
                os.rename("source.py", target, src_dir_fd=directory)
            finally:
                os.close(directory)
            file_guard.flush_activity()
            self.assertEqual(self.events, [{"paths": [os.path.normcase(target)], "cwds": []}])

    def test_distinct_path_cap_is_bounded_at_64(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            file_guard.set_activity_emitter(self.events.append, debounce_seconds=5.0)
            for idx in range(80):
                (Path(tmp) / f"f{idx}.txt").write_text("x", encoding="utf-8")
            file_guard.flush_activity()
            self.assertEqual(len(self.events), 1)
            self.assertEqual(len(self.events[0]["paths"]), file_guard.MAX_ACTIVITY_ITEMS)

    def test_suppressed_writes_are_not_reported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "internal.txt"
            before = file_guard.write_generation()
            with file_guard.suppress():
                target.write_text("hidden", encoding="utf-8")
                target.replace(Path(tmp) / "committed.txt").unlink()
            file_guard.flush_activity()
            self.assertEqual(file_guard.write_generation(), before)
            self.assertEqual(self.events, [])

    def test_bash_spawn_records_cwd_activity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            prev = os.getcwd()
            try:
                os.chdir(tmp)
                file_guard.set_activity_emitter(self.events.append, debounce_seconds=5.0)
                handle = rlm_bash("true")
                # Wait briefly for command exit and flush buffered cwd.
                while handle.running:
                    pass
                file_guard.flush_activity()
            finally:
                os.chdir(prev)
            expected_cwd = os.path.normcase(os.path.realpath(tmp))
            all_cwds = [cwd for ev in self.events for cwd in ev["cwds"]]
            self.assertIn(expected_cwd, all_cwds)


if __name__ == "__main__":
    unittest.main()
