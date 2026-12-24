"""Tests for native bash output-inactivity stall detection and rlm.bash_watchdog."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import importlib

import rlm
from rlm import bash, bash_watchdog
from rlm import repl

bash_module = importlib.import_module("rlm.bash")


async def _wait_until(predicate, *, timeout: float = 5.0, interval: float = 0.01) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("condition not met before timeout")
        await asyncio.sleep(interval)


class BashStallWatchdogTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._handles: list[bash_module.BashHandle] = []

    async def asyncTearDown(self) -> None:
        for handle in self._handles:
            if handle.running:
                handle.kill()
            try:
                await asyncio.wait_for(handle._wait_reaped(), timeout=5.0)
            except Exception:
                pass

    def _track(self, handle: bash_module.BashHandle) -> bash_module.BashHandle:
        self._handles.append(handle)
        return handle

    async def test_silent_background_command_triggers_bash_stalled_with_tail_and_idle(self) -> None:
        calls: list[dict] = []

        async def host_request(payload: dict) -> dict:
            calls.append(payload)
            return {"status": "ok"}

        # Emit 25 lines then go silent so we also verify the 20-line tail cap.
        cmd = "for i in $(seq 1 25); do echo line-$i; done; sleep 10"
        with (
            mock.patch.object(repl, "is_active", return_value=True),
            mock.patch.object(repl, "host_request", side_effect=host_request),
        ):
            handle = self._track(bash(cmd, stall_timeout_s=0.15))
            await _wait_until(lambda: any(c.get("type") == "bash.stalled" for c in calls))

            stall_calls = [c for c in calls if c.get("type") == "bash.stalled"]
            self.assertEqual(len(stall_calls), 1)
            notice = stall_calls[0]
            self.assertEqual(notice["pid"], handle.pid)
            self.assertEqual(notice["command"], cmd)
            self.assertGreaterEqual(notice["idleSeconds"], 0.12)
            self.assertGreaterEqual(notice["durationSeconds"], 0.12)
            self.assertEqual(notice["activityId"], handle._activity_id)
            tail_lines = notice["outputTail"].splitlines()
            self.assertEqual(len(tail_lines), 20)
            self.assertEqual(tail_lines[0], "line-6")
            self.assertEqual(tail_lines[-1], "line-25")

            self.assertTrue(handle.stalled)
            self.assertGreaterEqual(handle.last_output_at, handle.started_at)

            st = rlm.bash_watchdog.status()
            self.assertGreaterEqual(st["stalled_count"], 1)
            by_pid = {row["pid"]: row for row in st["stalled"]}
            self.assertIn(handle.pid, by_pid)
            self.assertTrue(by_pid[handle.pid]["stalled"])
            self.assertIn("line-25", by_pid[handle.pid]["tail"])

            # activity_request("list") surfaces stalled=True on the stalled row.
            act_rows = {
                row["pid"]: row for row in bash_module.activity_request("list")["activities"]
            }
            self.assertTrue(act_rows[handle.pid].get("stalled"))

            # Killing / exiting clears stall state automatically.
            handle.kill()
            await asyncio.wait_for(handle._wait(), timeout=5.0)
            self.assertFalse(handle.stalled)
            self.assertIsNone(handle.snoozed_until)
            self.assertFalse(handle.stall_resolved)
            st_after = bash_watchdog.status()
            self.assertNotIn(handle.pid, {row["pid"] for row in st_after["stalled"]})

    async def test_active_command_emitting_periodic_output_does_not_stall(self) -> None:
        calls: list[dict] = []

        async def host_request(payload: dict) -> dict:
            calls.append(payload)
            return {"status": "ok"}

        cmd = "for i in 1 2 3 4 5 6; do echo tick-$i; sleep 0.06; done"
        with (
            mock.patch.object(repl, "is_active", return_value=True),
            mock.patch.object(repl, "host_request", side_effect=host_request),
        ):
            handle = self._track(bash(cmd, stall_timeout_s=0.30))
            result = await asyncio.wait_for(handle._wait(), timeout=5.0)

        self.assertEqual(result.exit_code, 0)
        self.assertIn("tick-6", result.output)
        self.assertFalse(handle.stalled)
        self.assertGreater(handle.last_output_at, handle.started_at)
        self.assertEqual([c for c in calls if c.get("type") == "bash.stalled"], [])

    async def test_snooze_defers_next_alert_and_realerts_after_expiry(self) -> None:
        calls: list[dict] = []

        async def host_request(payload: dict) -> dict:
            calls.append(payload)
            return {"status": "ok"}

        with (
            mock.patch.object(repl, "is_active", return_value=True),
            mock.patch.object(repl, "host_request", side_effect=host_request),
        ):
            handle = self._track(bash("sleep 10", stall_timeout_s=0.12))
            await _wait_until(lambda: len(calls) == 1)
            self.assertTrue(handle.stalled)

            # Snooze for 0.30s (0.005 minutes) via rlm.bash_watchdog.snooze(pid, ...)
            snooze_started = time.monotonic()
            res = rlm.bash_watchdog.snooze(handle.pid, minutes=0.005, reason="silent compile")
            self.assertTrue(res["snoozed"])
            self.assertFalse(handle.stalled)
            self.assertIsNotNone(handle.snoozed_until)

            st = bash_watchdog.status()
            row = next(r for r in st["handles"] if r["pid"] == handle.pid)
            self.assertTrue(row["snoozed"])
            self.assertFalse(row["stalled"])
            self.assertEqual(row["snooze_reason"], "silent compile")

            # Wait for the second stall alert after snooze expires.
            await _wait_until(lambda: len(calls) == 2, timeout=5.0)
            elapsed = time.monotonic() - snooze_started
            self.assertGreaterEqual(elapsed, 0.24)
            self.assertTrue(handle.stalled)

    async def test_new_output_clears_stall_and_resolve_rearms_on_output(self) -> None:
        calls: list[dict] = []

        async def host_request(payload: dict) -> dict:
            calls.append(payload)
            return {"status": "ok"}

        with tempfile.TemporaryDirectory() as tmpdir:
            gate1 = os.path.join(tmpdir, "gate1")
            gate2 = os.path.join(tmpdir, "gate2")
            cmd = (
                f"echo phase1; "
                f"while [ ! -f '{gate1}' ]; do sleep 0.02; done; "
                f"echo phase2; "
                f"while [ ! -f '{gate2}' ]; do sleep 0.02; done; "
                f"echo done"
            )
            with (
                mock.patch.object(repl, "is_active", return_value=True),
                mock.patch.object(repl, "host_request", side_effect=host_request),
            ):
                handle = self._track(bash(cmd, stall_timeout_s=0.12))
                # 1. Stalls while waiting on gate1.
                await _wait_until(lambda: handle.stalled and len(calls) == 1)

                # 2. Resolve the stall via rlm.bash_watchdog.resolve(pid).
                resolved = rlm.bash_watchdog.resolve(handle.pid, note="waiting on gate1")
                self.assertTrue(resolved["resolved"])
                self.assertTrue(resolved["was_stalled"])
                self.assertFalse(handle.stalled)
                self.assertTrue(handle.stall_resolved)

                # Wait longer than stall_timeout_s: must stay quiet while resolved.
                await asyncio.sleep(0.22)
                self.assertEqual(len(calls), 1)
                self.assertFalse(handle.stalled)
                self.assertTrue(handle.stall_resolved)

                # 3. Release gate1 -> new output clears stall_resolved and re-arms watching.
                open(gate1, "w").close()
                await _wait_until(lambda: "phase2" in handle.output())
                self.assertFalse(handle.stall_resolved)
                self.assertFalse(handle.stalled)

                # 4. Because it is now silent waiting on gate2, a fresh stall alert fires.
                await _wait_until(lambda: handle.stalled and len(calls) == 2)

                # 5. Release gate2 -> process prints "done" and exits, clearing stall automatically.
                open(gate2, "w").close()
                result = await asyncio.wait_for(handle._wait(), timeout=5.0)
                self.assertEqual(result.exit_code, 0)
                self.assertFalse(handle.stalled)

    @unittest.skipUnless(os.name == "posix", "persistent shells are POSIX-only")
    async def test_resolved_persistent_stall_resumes_detecting_subsequent_output(self) -> None:
        calls: list[dict] = []

        async def host_request(payload: dict) -> dict:
            calls.append(payload)
            return {"status": "ok"}

        with tempfile.TemporaryDirectory() as tmpdir:
            gate1 = os.path.join(tmpdir, "gate1")
            gate2 = os.path.join(tmpdir, "gate2")
            cmd = (
                f"echo phase1; "
                f"while [ ! -f '{gate1}' ]; do sleep 0.02; done; "
                f"echo phase2; "
                f"while [ ! -f '{gate2}' ]; do sleep 0.02; done; "
                f"echo done"
            )
            with (
                mock.patch.dict(
                    os.environ,
                    {"PRIME_AGENT_CODING_AGENT_DIR": tmpdir, "RLM_SESSION_ID": "wd-persistent"},
                ),
                mock.patch.object(repl, "is_active", return_value=True),
                mock.patch.object(repl, "host_request", side_effect=host_request),
            ):
                handle = self._track(bash(cmd, persistent=True, stall_timeout_s=0.12))
                await _wait_until(lambda: len(calls) == 1)
                rlm.bash_watchdog.resolve(handle.pid, note="waiting on gate1")
                self.assertTrue(handle.stall_resolved)

                # Release gate1 without calling status(); watchdog must self-poll,
                # detect phase2 output, clear stall_resolved, and fire alert #2 on gate2.
                open(gate1, "w").close()
                await _wait_until(lambda: len(calls) == 2, timeout=4.0)
                self.assertFalse(handle.stall_resolved)
                self.assertTrue(handle.stalled)

                open(gate2, "w").close()
                result = await asyncio.wait_for(handle._wait(), timeout=5.0)
                self.assertEqual(result.exit_code, 0)

    async def test_env_threshold_and_disable_and_validation(self) -> None:
        # Env override works when per-call stall_timeout_s is omitted.
        with mock.patch.dict(os.environ, {"PRIME_AGENT_BASH_STALL_TIMEOUT_S": "0.12"}):
            handle = self._track(bash("sleep 10"))
            self.assertEqual(handle.stall_timeout_s, 0.12)
            await _wait_until(lambda: handle.stalled)

        # Disabled when <= 0 (both per-call and env).
        handle_off = self._track(bash("sleep 10", stall_timeout_s=0))
        self.assertIsNone(handle_off.stall_timeout_s)
        await asyncio.sleep(0.18)
        self.assertFalse(handle_off.stalled)

        with mock.patch.dict(os.environ, {"PRIME_AGENT_BASH_STALL_TIMEOUT_S": "0"}):
            handle_env_off = self._track(bash("sleep 10"))
            self.assertIsNone(handle_env_off.stall_timeout_s)

        # Validation rejects invalid stall_timeout_s and snooze minutes.
        with self.assertRaises(TypeError):
            bash("true", stall_timeout_s="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            bash("true", stall_timeout_s=float("nan"))
        with self.assertRaises(ValueError):
            handle_off.snooze(0)
        with self.assertRaises(TypeError):
            handle_off.snooze(True)  # type: ignore[arg-type]
        with self.assertRaises(KeyError):
            bash_watchdog.resolve(999_999_999)


    async def test_unhandled_stall_re_alerts_bounded_times_until_resolved(self) -> None:
        stalls: list[dict] = []

        async def fake_host_request(payload: dict) -> dict:
            if payload.get("type") == "bash.stalled":
                stalls.append(payload)
            return {"status": "ok", "result": {}}

        with (
            mock.patch.object(repl, "is_active", return_value=True),
            mock.patch.object(repl, "host_request", side_effect=fake_host_request),
        ):
            handle = self._track(bash("sleep 5", stall_timeout_s=0.12))
            await _wait_until(lambda: len(stalls) >= 2, timeout=2.0)
            self.assertLessEqual(len(stalls), 3)
            handle.resolve_stall(note="handled")
            count_after_resolve = len(stalls)
            await asyncio.sleep(0.35)
            self.assertEqual(len(stalls), count_after_resolve)

if __name__ == "__main__":
    unittest.main()
