"""Unit tests for the native `rlm.verify` Python API (Prototype A + B)."""

from __future__ import annotations

import asyncio
import importlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import rlm
from rlm.verify import build_clean_room_prompt, parse_challenge_verdict


class VerifyApiUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        verify_mod = importlib.import_module("rlm.verify")
        verify_mod._LOCAL_PROBES.clear()
        verify_mod._LOCAL_WATCH.clear()

    def test_expect_run_traceback_and_local_staleness_detection(self) -> None:
        calls: list[tuple[str, dict | None]] = []

        with tempfile.TemporaryDirectory() as tmp:
            watched = Path(tmp) / "module.py"
            watched.write_text("x = 1\n", encoding="utf-8")
            state_store: dict = {"obligations": [], "revision": 0, "challengeRuns": 0}

            async def fake_host_request(request_type: str, payload: dict | None = None):
                calls.append((request_type, payload))
                if request_type == "verify_declare":
                    state_store["obligations"] = [
                        {
                            "id": payload["id"],
                            "statement": payload["statement"],
                            "status": "pending",
                            "scope": payload.get("scope", "real"),
                            "probeHash": payload.get("probeHash"),
                            "watchFiles": payload.get("watchFiles", []),
                            "artifactDigest": None,
                        }
                    ]
                    return dict(state_store)
                if request_type == "verify_record":
                    item = state_store["obligations"][0]
                    item["status"] = (
                        "passed"
                        if payload["passed"] and not payload.get("hadTraceback")
                        else "failed"
                    )
                    item["artifactDigest"] = payload.get("artifactDigest")
                    return dict(state_store)
                if request_type == "verify_invalidate":
                    state_store["obligations"][0]["status"] = "stale"
                    return dict(state_store)
                return dict(state_store)

            async def exercise() -> None:
                with patch.object(
                    rlm, "host_request", new=AsyncMock(side_effect=fake_host_request)
                ):
                    def check_ok() -> bool:
                        return watched.read_text(encoding="utf-8").strip() == "x = 1"

                    await rlm.verify.expect(
                        "value_check",
                        "module defines x = 1",
                        check=check_ok,
                        watch=[str(watched)],
                    )
                    rec = await rlm.verify.run("value_check")
                    self.assertEqual(rec["obligations"][0]["status"], "passed")

                    # Mutate watched file -> status() detects digest drift and invalidates.
                    watched.write_text("x = 2\n", encoding="utf-8")
                    st = await rlm.verify.status()
                    self.assertEqual(st["obligations"][0]["status"], "stale")

                    # Re-running the same locked probe catches the regression (returns False).
                    rec2 = await rlm.verify.run("value_check")
                    self.assertEqual(rec2["obligations"][0]["status"], "failed")

            asyncio.run(exercise())

        req_types = [c[0] for c in calls]
        self.assertEqual(
            req_types,
            ["verify_declare", "verify_record", "verify_get", "verify_invalidate", "verify_record"],
        )

    def test_shell_probe_wraps_with_pipefail_and_captures_nonzero_exit(self) -> None:
        recorded: list[dict] = []

        async def fake_host(request_type: str, payload: dict | None = None):
            if request_type == "verify_record":
                recorded.append(payload or {})
            return {"obligations": [], "revision": 1}

        async def fake_bash(cmd: str):
            self.assertIn("set -o pipefail", cmd)
            return SimpleNamespace(exit_code=127, output="wget: not found")

        async def exercise() -> None:
            with (
                patch.object(rlm, "host_request", new=AsyncMock(side_effect=fake_host)),
                patch.object(rlm, "bash", new=AsyncMock(side_effect=fake_bash)),
            ):
                await rlm.verify.expect(
                    "wget_bin",
                    "wget exists in target runtime",
                    check="wget --version | head -1",
                )
                await rlm.verify.run("wget_bin")

        asyncio.run(exercise())
        self.assertEqual(len(recorded), 1)
        self.assertFalse(recorded[0]["passed"])
        self.assertIn("exit 127", recorded[0]["observation"])

    def test_clean_room_challenge_prompt_and_verdict_parsing(self) -> None:
        prompt = build_clean_room_prompt(
            "Distance between 2D and 3D points pads missing coords with 0.",
            {"diff": "+ return sqrt(5)"},
            focus="Check mixed-dimension ordering",
        )
        self.assertIn("blind, independent clean-room verifier", prompt)
        self.assertIn("Read-only: do NOT edit or modify repository files.", prompt)
        self.assertIn("ambiguous", prompt)
        self.assertIn("Check mixed-dimension ordering", prompt)

        verdict = parse_challenge_verdict(
            'Findings:\n```json\n{"verdict": "falsified", "counterexamples": [{"input": "w=[7]", "expected": "0.375", "observed": "ValueError"}], "ambiguities": [], "checks_run": ["singleton weight"]}\n```'
        )
        self.assertEqual(verdict["verdict"], "falsified")
        self.assertEqual(len(verdict["counterexamples"]), 1)
        self.assertEqual(verdict["counterexamples"][0]["input"], "w=[7]")

    def test_challenge_calls_budget_gate_and_collects_verdict(self) -> None:
        fake_handle = SimpleNamespace(
            name="verify-repro-1",
            rlm_child_id="sub-123",
            model="test/model",
        )
        fake_result = SimpleNamespace(
            status="done",
            settled=True,
            answer_text='{"verdict": "held", "counterexamples": [], "ambiguities": [], "checks_run": ["edge case"]}',
            answer_preview=None,
        )

        async def fake_host(request_type: str, payload: dict | None = None):
            self.assertEqual(request_type, "verify_challenge_begin")
            return {"challengeRuns": 1, "obligations": []}

        async def exercise() -> dict:
            with (
                patch.object(rlm, "host_request", new=AsyncMock(side_effect=fake_host)),
                patch.object(rlm, "spawn", new=AsyncMock(return_value=fake_handle)) as mock_spawn,
                patch.object(rlm, "collect", new=AsyncMock(return_value=[fake_result])),
            ):
                res = await rlm.verify.challenge(
                    "Function must accept both DataFrame and ndarray.",
                    ["solution.py"],
                    obligation="repro",
                )
                # Confirm model is NOT forced so session settings govern.
                self.assertNotIn("model", mock_spawn.call_args.kwargs)
                return res

        out = asyncio.run(exercise())
        self.assertEqual(out["verdict"], "held")
        self.assertTrue(out["settled"])
        self.assertEqual(out["challenge_runs"], 1)
