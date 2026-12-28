"""Unit tests for the native `rlm.verify` Python API (Prototype A + B)."""

from __future__ import annotations

import asyncio
import importlib
import json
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
            [
                "verify_declare",
                "verify_get",
                "verify_record",
                "verify_get",
                "verify_invalidate",
                "verify_get",
                "verify_record",
            ],
        )

    def test_callable_requires_local_evidence_on_unchanged_inputs(self) -> None:
        async def exercise(watched):
            obligations: list[dict] = []

            async def fake_host(request_type: str, payload: dict | None = None):
                payload = payload or {}
                if request_type == "verify_declare":
                    obligations[:] = [
                        o for o in obligations if o["id"] != payload["id"]
                    ] + [{
                        "id": payload["id"],
                        "status": "pending",
                        "probeHash": payload.get("probeHash"),
                        "watchFiles": list(payload.get("watchFiles", [])),
                    }]
                    return {"obligations": list(obligations)}
                if request_type in ("verify_get", "verify_record"):
                    return {"obligations": list(obligations)}
                return {"value": True}

            host = AsyncMock(side_effect=fake_host)

            def changing_check():
                watched.write_text("changed", encoding="utf-8")
                return True

            with patch.object(rlm, "host_request", host):
                for name, check in [
                    ("prose", lambda: "passed"),
                    ("slots", lambda: [{"ok": False}]),
                    ("model", lambda: rlm.query("Is it correct?", schema={"type": "boolean"})),
                    ("drift", changing_check),
                ]:
                    await rlm.verify.expect(name, name, watch=[str(watched)], check=check)
                    await rlm.verify.run(name)
                    self.assertFalse(host.await_args.args[1]["passed"], name)
                self.assertNotIn("rlm.query", [c.args[0] for c in host.await_args_list])
                self.assertTrue(await rlm.query("outside", schema={"type": "boolean"}))

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(Path(directory) / "watched"))

    def test_shell_probe_records_the_exit_not_the_await_snapshot(self) -> None:
        shell = importlib.import_module("rlm.bash")

        async def exercise():
            with tempfile.TemporaryDirectory() as tmp, patch.object(
                shell, "_completion_notices_wired", True
            ), patch.object(shell, "_effective_yield_after_seconds", return_value=0), patch.object(
                rlm, "host_request", new_callable=AsyncMock
            ) as host:
                gate = Path(tmp) / "release"
                started = asyncio.Event()
                launch = rlm.bash

                def start(command):
                    handle = launch(command)
                    started.set()
                    return handle

                command = f'while [ ! -f "{gate}" ]; do sleep 0.01; done; echo verified'
                obligations: list[dict] = []

                async def fake_host(request_type: str, payload: dict | None = None):
                    payload = payload or {}
                    if request_type == "verify_declare":
                        obligations[:] = [{
                            "id": payload["id"],
                            "status": "pending",
                            "probeHash": payload.get("probeHash"),
                            "watchFiles": list(payload.get("watchFiles", [])),
                        }]
                    return {"obligations": list(obligations)}

                host.side_effect = fake_host
                await rlm.verify.expect("slow", "check the exit", check=command)
                host.reset_mock()
                with patch.object(rlm, "bash", start):
                    task = asyncio.create_task(rlm.verify.run("slow"))
                    await asyncio.wait_for(started.wait(), timeout=5)
                    try:
                        # A concurrent ordinary command must still yield normally.
                        ordinary = await launch(command)
                        self.assertIsInstance(ordinary, rlm.BashSnapshot)
                    finally:
                        gate.touch()
                    await asyncio.wait_for(task, timeout=5)
                    await asyncio.wait_for(ordinary.handle._wait(), timeout=5)
                self.assertEqual([c.args[0] for c in host.await_args_list], ["verify_get", "verify_record"])
                receipt = host.await_args_list[-1].args[1]
                self.assertEqual((receipt["passed"], receipt["observation"]), (True, "exit 0: verified"))

        asyncio.run(exercise())

    def test_shell_probe_wraps_with_pipefail_and_captures_nonzero_exit(self) -> None:
        recorded: list[dict] = []
        obligations: list[dict] = []

        async def fake_host(request_type: str, payload: dict | None = None):
            payload = payload or {}
            if request_type == "verify_declare":
                obligations[:] = [{
                    "id": payload["id"],
                    "status": "pending",
                    "probeHash": payload.get("probeHash"),
                    "watchFiles": list(payload.get("watchFiles", [])),
                }]
            if request_type == "verify_record":
                recorded.append(payload)
            return {"obligations": list(obligations), "revision": 1}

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

    def test_warm_branch_switch_binds_execution_to_active_host_contract(self) -> None:
        executed: list[str] = []
        active: dict[str, list[dict]] = {"obligations": []}

        async def fake_host(request_type: str, payload: dict | None = None):
            payload = payload or {}
            if request_type == "verify_get":
                return {"obligations": [dict(o) for o in active["obligations"]], "revision": 1}
            if request_type == "verify_declare":
                for item in active["obligations"]:
                    if item["id"] == payload["id"]:
                        merged = list(dict.fromkeys([*item.get("watchFiles", []), *payload.get("watchFiles", [])]))
                        item["watchFiles"] = merged
                        if payload.get("probeHash") and not item.get("probeHash"):
                            item["probeHash"] = payload["probeHash"]
                        return {"obligations": [dict(o) for o in active["obligations"]], "revision": 2}
                active["obligations"].append({
                    "id": payload["id"],
                    "statement": payload["statement"],
                    "status": "pending",
                    "scope": payload.get("scope", "real"),
                    "probeHash": payload.get("probeHash"),
                    "watchFiles": list(payload.get("watchFiles", [])),
                    "artifactDigest": None,
                })
                return {"obligations": [dict(o) for o in active["obligations"]], "revision": 2}
            if request_type == "verify_record":
                for item in active["obligations"]:
                    if item["id"] == payload["id"]:
                        item["status"] = "passed" if payload["passed"] else "failed"
                        item["artifactDigest"] = payload.get("artifactDigest")
                return {"obligations": [dict(o) for o in active["obligations"]], "revision": 3}
            return {"obligations": [dict(o) for o in active["obligations"]], "revision": 1}

        async def fake_bash(cmd: str):
            executed.append(cmd)
            return SimpleNamespace(exit_code=0, output="ok")

        verify_mod = importlib.import_module("rlm.verify")
        cmd_a = "echo branch-a"
        cmd_b = "echo branch-b"
        hash_a = verify_mod._hash_probe(cmd_a)

        async def exercise() -> None:
            with (
                patch.object(rlm, "host_request", new=AsyncMock(side_effect=fake_host)),
                patch.object(rlm, "bash", new=AsyncMock(side_effect=fake_bash)),
            ):
                # Branch B caches cmd_b under "shared".
                await rlm.verify.expect("shared", "branch B", check=cmd_b, watch=["second"])

                # Switch host to Branch A where "shared" is locked to cmd_a (not cached yet).
                branch_a = {
                    "id": "shared",
                    "statement": "branch A",
                    "status": "failed",
                    "scope": "real",
                    "probeHash": hash_a,
                    "watchFiles": ["first"],
                    "artifactDigest": None,
                }
                active["obligations"] = [dict(branch_a)]
                with self.assertRaisesRegex(ValueError, "No check registered"):
                    await rlm.verify.run("shared")
                self.assertEqual(executed, [])

                # Redeclaring without check must not pair Branch B's executable with Branch A's lock.
                await rlm.verify.expect("shared", "branch A", watch=["first"])
                with self.assertRaisesRegex(ValueError, "No check registered"):
                    await rlm.verify.run("shared")
                self.assertEqual(executed, [])

                # Passing Branch B's command explicitly is rejected before execution.
                with self.assertRaisesRegex(ValueError, "Probe hash mismatch"):
                    await rlm.verify.run("shared", check=cmd_b)
                self.assertEqual(executed, [])

                # Missing, waived, or unlocked contracts on the active branch never execute Branch B's check.
                for state in (
                    [],
                    [{**branch_a, "status": "waived"}],
                    [{**branch_a, "probeHash": None}],
                ):
                    active["obligations"] = state
                    with self.assertRaises(ValueError):
                        await rlm.verify.run("shared")
                    self.assertEqual(executed, [])

                # Supplying Branch A's genuine check runs it, then same-kernel A -> B -> A runs cmd_a, not cmd_b.
                active["obligations"] = [dict(branch_a)]
                await rlm.verify.run("shared", check=cmd_a)
                self.assertEqual(len(executed), 1)
                self.assertIn(cmd_a, executed[-1])

                active["obligations"] = []
                await rlm.verify.expect("shared", "branch B", check=cmd_b, watch=["second"])
                active["obligations"] = [dict(branch_a)]
                await rlm.verify.run("shared")
                self.assertEqual(len(executed), 2)
                self.assertIn(cmd_a, executed[-1])
                self.assertNotIn(cmd_b, executed[-1])

        asyncio.run(exercise())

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

    def test_contract_challenge_checks_conventions_and_proposed_tests(self) -> None:
        prompt = build_clean_room_prompt(
            "Compute the distance between points of different dimensions.",
            {"assumptions": "Missing coordinates are zero.", "test plan": ["empty", "singleton"]},
            focus="Coordinate ordering",
            mode="contract",
        )
        for fragment in (
            "## Contract Challenge",
            "Missing coordinates are zero.",
            "empty",
            "singleton",
            "Coordinate ordering",
            "conventions",
            "boundary",
            "concrete",
            "rlm.verify.expect",
            "missing planned tests as counterexamples",
            "not run",
        ):
            self.assertIn(fragment, prompt)
        self.assertNotIn("## Artifact Challenge", prompt)
        self.assertIn("Do not inspect repository files", prompt)

    def test_artifact_challenge_checks_implementation_and_test_oracles(self) -> None:
        diff = "diff --git a/math.py b/math.py\n@@ -1 +1 @@\n- return 0\n+ return 1"
        prompt = build_clean_room_prompt("Return zero for empty input.", {"diff": diff}, mode="artifact")
        for fragment in (
            "## Artifact Challenge",
            diff,
            "concrete",
            "sibling",
            "callers",
            "invariants",
            "circular",
            "weak assertions",
        ):
            self.assertIn(fragment, prompt)
        self.assertNotIn("## Contract Challenge", prompt)

    def test_auto_mode_distinguishes_contracts_from_artifacts(self) -> None:
        cases = [
            (None, "Contract"),
            ({"assumptions": "zero padded", "edge cases": ["empty", "one point"]}, "Contract"),
            ({"assumptions": "zero padded", "output": "a scalar"}, "Contract"),
            ("Assume zero padding; test empty and singleton inputs.", "Contract"),
            ("Assumptions:\n- return zero for an empty list\n- assert x > 0", "Contract"),
            ("Test plan:\n```python\nassert f([]) == 0\n```", "Contract"),
            ("Draft contract\nAssumptions:\n- return zero", "Contract"),
            ("x = y", "Contract"),
            ({"test plan": "assert solve([]) == 0"}, "Contract"),
            ({"proposed_test_plan": "def test_empty(): assert solve([]) == 0"}, "Contract"),
            ("solution.py", "Artifact"),
            (Path("src/solution.py"), "Artifact"),
            ("C:\\tmp\\my solution.py", "Artifact"),
            (["src/solution.py", "tests/test_solution.py"], "Artifact"),
            ("diff --git a/solution.py b/solution.py\n@@ -1 +1 @@\n-x\n+y", "Artifact"),
            ("-x = 1\n+x = 2", "Artifact"),
            ("Assumptions:\n- zero padding\ndiff --git a/f.py b/f.py", "Artifact"),
            ("def solve(items):\n    return sum(items)", "Artifact"),
            ("def f(x):\n    # Assumptions: x is nonnegative\n    return x", "Artifact"),
            ("```python\n# Assumptions: x >= 0\ndef f(x): return x\n```", "Artifact"),
            ("print(solve([]))", "Artifact"),
            ("```\nsolve([])\n```", "Artifact"),
            ("FAILED tests/test_math.py::test_empty - AssertionError", "Artifact"),
            ("stdout:\n42\nstderr:\nNone", "Artifact"),
            ("output: 42", "Artifact"),
            ("Assumptions:\noutput: 42", "Contract"),
            ({"stdout": "42"}, "Artifact"),
            ({"result": "42"}, "Artifact"),
            ({"diff": "+ return 1"}, "Artifact"),
            ({"assumptions": "zero padded", "diff": "+ return 1"}, "Artifact"),
            ({"assumptions": "zero padded", "solution.py": "def f(): return 1"}, "Artifact"),
            ({"test_plan": ["empty"], "stdout": "AssertionError: 42"}, "Artifact"),
            ({"solution.py": "return 1"}, "Artifact"),
        ]
        for artifacts, expected in cases:
            with self.subTest(artifacts=artifacts):
                prompt = build_clean_room_prompt("spec", artifacts)
                self.assertIn(f"## {expected} Challenge", prompt)

        # Explicit modes are the escape hatch for inherently ambiguous inputs.
        self.assertIn(
            "## Contract Challenge",
            build_clean_room_prompt("spec", "solution.py", mode="contract"),
        )
        self.assertIn(
            "## Artifact Challenge",
            build_clean_room_prompt("spec", "An otherwise ambiguous output", mode="artifact"),
        )

    def test_challenge_name_budget_precedes_admission_and_preserves_obligation_id(self) -> None:
        handle = SimpleNamespace(name="verify-review-the-ui-1", rlm_child_id="sub-1", model="test/model")
        with (
            patch.object(rlm, "host_request", AsyncMock(return_value={"challengeRuns": 1})) as host,
            patch.object(rlm, "spawn", AsyncMock(return_value=handle)) as spawn,
        ):
            with self.assertRaisesRegex(ValueError, "1–2 words"):
                asyncio.run(rlm.verify.challenge("spec", name="Review the UI", wait=False))
            host.assert_not_awaited()
            asyncio.run(rlm.verify.challenge("spec", obligation="review the ui", wait=False))
            self.assertEqual(host.await_args.args[1]["obligationId"], "review the ui")
            self.assertEqual(spawn.await_args.kwargs["name"], handle.name)

    def test_challenge_without_artifacts_is_clean_room_contract_review(self) -> None:
        fake_handle = SimpleNamespace(name="verify-check-1", rlm_child_id="sub-123", model="test/model")

        async def exercise() -> None:
            with (
                patch.object(
                    rlm,
                    "host_request",
                    new=AsyncMock(return_value={"challengeRuns": 1, "private": "SECRET_LEDGER"}),
                ) as mock_host,
                patch.object(rlm, "spawn", new=AsyncMock(return_value=fake_handle)) as mock_spawn,
                patch.object(rlm, "collect", new=AsyncMock()) as mock_collect,
            ):
                result = await rlm.verify.challenge("Raw problem specification", wait=False)
                prompt = mock_spawn.await_args.args[0]
                self.assertIn("## Contract Challenge", prompt)
                self.assertIn("Raw problem specification", prompt)
                self.assertNotIn("SECRET_LEDGER", prompt)
                self.assertEqual(
                    mock_host.await_args.args, ("verify_challenge_begin", {"overrideLimit": False})
                )
                mock_collect.assert_not_awaited()
                self.assertEqual(result["status"], "running")
                self.assertIs(result["handle"], fake_handle)

                await rlm.verify.challenge("spec", "solution.py", mode="contract", wait=False)
                self.assertIn("## Contract Challenge", mock_spawn.await_args.args[0])
                await rlm.verify.challenge("spec", {"assumptions": "x"}, mode="artifact", wait=False)
                self.assertIn("## Artifact Challenge", mock_spawn.await_args.args[0])

        asyncio.run(exercise())

    def test_invalid_challenge_mode_does_not_consume_budget(self) -> None:
        async def exercise() -> None:
            with (
                patch.object(rlm, "host_request", new=AsyncMock()) as mock_host,
                patch.object(rlm, "spawn", new=AsyncMock()) as mock_spawn,
            ):
                with self.assertRaisesRegex(ValueError, "mode"):
                    await rlm.verify.challenge("spec", "solution.py", mode="invalid")
                mock_host.assert_not_awaited()
                mock_spawn.assert_not_awaited()

        asyncio.run(exercise())

    def test_artifact_challenge_needs_a_target_before_consuming_budget(self) -> None:
        async def exercise() -> None:
            with (
                patch.object(rlm, "host_request", new=AsyncMock()) as mock_host,
                patch.object(rlm, "spawn", new=AsyncMock()) as mock_spawn,
            ):
                for missing in (None, "", "  ", [], {}, [" ", ""], {"path": ""}, {"diff": ""}):
                    with self.subTest(artifacts=missing), self.assertRaisesRegex(ValueError, "artifact"):
                        await rlm.verify.challenge("spec", missing, mode="artifact")
                mock_host.assert_not_awaited()
                mock_spawn.assert_not_awaited()

                await rlm.verify.challenge("spec", {"solution.py": ""}, mode="artifact", wait=False)
                mock_host.assert_awaited_once()
                # Existing positional calls still work when an inferred artifact is empty.
                await rlm.verify.challenge("spec", {"diff": ""}, wait=False)
                self.assertEqual(mock_host.await_count, 2)

        asyncio.run(exercise())

    def test_challenge_runs_through_the_real_repl_host_protocol(self) -> None:
        try:
            from test_repl import ReplProcess, stream_text, wait_for_host_request
        except ImportError:
            from .test_repl import ReplProcess, stream_text, wait_for_host_request

        repl = ReplProcess()
        self.addCleanup(repl.close)
        repl.ready()
        cases = [
            (
                "early",
                "import rlm; result = await rlm.verify.challenge("
                "'Raw spec', {'assumptions': 'zero padded'}, mode='contract', wait=False); "
                "print(result['status'])",
                "## Contract Challenge",
                "running",
            ),
            (
                "late",
                "import rlm; result = await rlm.verify.challenge("
                "'Return zero for empty input', {'diff': '+ return 1'}, mode='artifact'); "
                "print(result['verdict'], result['counterexamples'][0]['input'])",
                "## Artifact Challenge",
                "falsified []",
            ),
        ]
        for run_num, (cell, code, heading, output) in enumerate(cases, 1):
            with self.subTest(cell=cell):
                repl.send({"type": "execute", "id": cell, "code": code})
                begin = wait_for_host_request(repl, [])
                self.assertEqual(begin["data"]["type"], "verify_challenge_begin")
                repl.send({"type": "host_reply", "id": begin["id"], "data": {
                    "status": "ok", "result": {"challengeRuns": run_num, "private": "SECRET_LEDGER"},
                }})

                spawn = wait_for_host_request(repl, [])
                self.assertEqual(spawn["data"]["type"], "rlm.run")
                self.assertIn(heading, spawn["data"]["prompt"])
                self.assertNotIn("SECRET_LEDGER", spawn["data"]["prompt"])
                self.assertNotIn("model", spawn["data"]["kwargs"])
                repl.send({"type": "host_reply", "id": spawn["id"], "data": {
                    "status": "ok", "result": {
                        "rlm_child_id": f"sub-{run_num}", "name": f"verify-check-{run_num}",
                        "session_dir": "/tmp", "model": "test/model",
                    },
                }})

                if cell == "late":
                    collect = wait_for_host_request(repl, [])
                    self.assertEqual(collect["data"]["type"], "rlm.collect")
                    verdict = (
                        '{"verdict":"falsified","counterexamples":'
                        '[{"input":"[]","expected":"0","observed":"1"}]}'
                    )
                    repl.send({"type": "host_reply", "id": collect["id"], "data": {
                        "status": "ok", "result": {"results": [{
                            "rlm_child_id": f"sub-{run_num}", "status": "done", "settled": True,
                            "answer_text": verdict,
                        }]},
                    }})
                events = repl.until_done(cell)
                self.assertEqual(events[-1]["status"], "ok")
                self.assertIn(output, stream_text(events, "stdout"))

        self.assertEqual(repl.shutdown(), 0)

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
                patch.object(rlm, "host_request", new=AsyncMock(side_effect=fake_host)) as mock_host,
                patch.object(rlm, "spawn", new=AsyncMock(return_value=fake_handle)) as mock_spawn,
                patch.object(rlm, "collect", new=AsyncMock(return_value=[fake_result])) as mock_collect,
            ):
                res = await rlm.verify.challenge(
                    "Function must accept both DataFrame and ndarray.",
                    ["solution.py"],
                    focus="Empty inputs",
                    obligation="repro",
                    name="verify-repro-1",
                    thinking="high",
                    cwd="/tmp/example",
                    timeout_ms=1234,
                    override_limit=True,
                )
                # Confirm model is NOT forced so session settings govern.
                self.assertNotIn("model", mock_spawn.call_args.kwargs)
                self.assertIn("## Artifact Challenge", mock_spawn.await_args.args[0])
                self.assertIn("Empty inputs", mock_spawn.await_args.args[0])
                self.assertEqual(
                    mock_spawn.await_args.kwargs,
                    {"name": "verify-repro-1", "thinking": "high", "cwd": "/tmp/example"},
                )
                self.assertEqual(
                    mock_host.await_args.args,
                    ("verify_challenge_begin", {"overrideLimit": True, "obligationId": "repro"}),
                )
                self.assertEqual(mock_collect.await_args.kwargs, {"timeout_ms": 1234})
                return res

        out = asyncio.run(exercise())
        self.assertEqual(out["verdict"], "held")
        self.assertTrue(out["settled"])
        self.assertEqual(out["challenge_runs"], 1)

    def test_unexecuted_examples_cannot_falsify_even_in_a_mixed_verdict(self) -> None:
        claims = [{"input": 1, "expected": 2, "observed": value}
                  for value in (None, "", "  NOT RUN ", "untested", "N/A", "none")]
        claims.append({"input": 0, "expected": 1})
        body = {"verdict": "falsified", "counterexamples": claims}
        rejected = parse_challenge_verdict(json.dumps(body))
        self.assertEqual(rejected["verdict"], "unverified")
        self.assertEqual(rejected["counterexamples"], [])
        self.assertEqual(rejected["unverified_claims"], claims)
        observed = {"input": 0, "expected": 1, "observed": 0}
        mixed = parse_challenge_verdict(json.dumps({**body, "counterexamples": [*claims, observed]}))
        self.assertEqual(mixed["verdict"], "falsified")
        self.assertEqual(mixed["counterexamples"], [observed])
        self.assertEqual(mixed["unverified_claims"], claims)

    def test_artifact_challenge_rechecks_claim_in_caller_cwd(self) -> None:
        handle = SimpleNamespace(name="review", rlm_child_id="sub-review")
        claim = {"input": "value", "expected": 1, "observed": 0}
        answer = json.dumps({"verdict": "falsified", "counterexamples": [claim]})
        result = SimpleNamespace(status="done", settled=True, answer_text=answer)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(rlm, "host_request", new=AsyncMock(return_value={"challengeRuns": 1})),
            patch.object(rlm, "spawn", new=AsyncMock(return_value=handle)) as spawn,
            patch.object(rlm, "collect", new=AsyncMock(return_value=[result])),
        ):
            for value, verdict in [("1", "unverified"), ("0", "falsified")]:
                (Path(tmp) / "value").write_text(value)
                out = asyncio.run(rlm.verify.challenge(
                    "Value must be one.", {"path": "value"}, cwd=tmp,
                    verify_cmd='test "$(cat value)" = 1',
                ))
                self.assertIn("execute", spawn.await_args.args[0])
                self.assertEqual(out["verdict"], verdict)
                self.assertEqual(out["counterexamples"], [claim] if value == "0" else [])
                self.assertEqual(out["verification"]["passed"], value == "1")

    def test_artifact_ambiguity_cannot_substitute_for_execution(self) -> None:
        handle = SimpleNamespace(name="review", rlm_child_id="sub-review")
        claim = {"input": "[]", "expected": 1, "observed": "not run"}
        answer = json.dumps({
            "verdict": "ambiguous", "counterexamples": [claim], "checks_run": ["not run"],
        })
        row = SimpleNamespace(status="done", settled=True, answer_text=answer)
        with (
            patch.object(rlm, "host_request", new=AsyncMock(return_value={"challengeRuns": 1})),
            patch.object(rlm, "spawn", new=AsyncMock(return_value=handle)),
            patch.object(rlm, "collect", new=AsyncMock(return_value=[row])),
        ):
            out = asyncio.run(rlm.verify.challenge("Return 1 for empty input.", "solution.py"))
            self.assertEqual(out["verdict"], "unverified")
            self.assertEqual(out["counterexamples"], [])
            self.assertEqual(out["unverified_claims"], [claim])
