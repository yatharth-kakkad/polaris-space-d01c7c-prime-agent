"""Unit tests for the native `rlm.verify` Python API (Prototype A + B)."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import tempfile
import unittest
from contextlib import chdir
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, call, patch

import rlm
from rlm.verify import build_clean_room_prompt, parse_challenge_verdict


class VerifyApiUnitTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.verify = importlib.import_module("rlm.verify")
        self.verify._LOCAL_PROBES.clear()
        self.addCleanup(self.verify._LOCAL_PROBES.clear)
        self.obligations: dict[str, dict] = {}
        self.host = self.enterContext(patch.object(rlm, "host_request", side_effect=self.request))

    def request(self, method: str, payload: dict):
        if method == "verify_declare":
            self.obligations.setdefault(payload["id"], {"status": "pending"}).update(payload)
        elif method == "verify_begin":
            return {"runId": "host-run"}
        elif method == "rlm.query":
            return {"value": True}
        return {"obligations": list(self.obligations.values())}

    async def test_run_binds_host_watches_and_reports_execution_not_a_verdict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            watched = Path(tmp) / "module.py"
            watched.write_text("x = 1", encoding="utf-8")

            def check():
                return watched.read_text(encoding="utf-8") == "x = 1"

            await rlm.verify.expect("value", "x = 1", check=check, watch=str(watched), scope="static")
            item = self.obligations["value"]
            item["watchFiles"].append("second.py")
            self.host.reset_mock()
            await rlm.verify.run("value", scope="static")
            identity = {"id": "value", "scope": "static", "probeHash": item["probeHash"]}
            self.assertEqual(self.host.await_args_list, [
                call("verify_get", {}),
                call("verify_begin", {
                    **identity, "watchFiles": [str(watched), "second.py"], "cwd": os.getcwd(),
                }),
                call("verify_complete", {
                    **identity, "runId": "host-run", "returned": True, "shellFailed": False,
                    "hadTraceback": False, "observation": "ok",
                }),
            ])

            watched.write_text("x = 2", encoding="utf-8")
            await rlm.verify.run("value")
            self.assertFalse(self.host.await_args.args[1]["returned"])

    async def test_directory_changes_during_begin_or_before_completion_veto_the_check(self) -> None:
        initial = os.getcwd()
        ran = []
        with tempfile.TemporaryDirectory() as tmp, chdir(initial):
            def move_on_begin(method, payload):
                if method == "verify_begin":
                    os.chdir(tmp)
                return self.request(method, payload)

            self.host.side_effect = move_on_begin
            await rlm.verify.expect("begin", "check here", check=lambda: ran.append(True), run_now=True)
            self.assertEqual((self.obligations["begin"]["cwd"], ran, self.host.await_args.args[1]["hadTraceback"]),
                             (initial, [], True))

            self.host.side_effect = self.request
            os.chdir(initial)
            await rlm.verify.expect("end", "stay here", check=lambda: os.chdir(tmp), run_now=True)
            self.assertTrue(self.host.await_args.args[1]["hadTraceback"])

    async def test_watch_preserves_filenames_and_rejects_missing_paths(self) -> None:
        paths = [".//relative", " leading", "trailing ", r"a\b"]
        await rlm.verify.expect("literal", "watch these files", watch=paths)
        self.assertEqual(self.obligations["literal"]["watchFiles"], paths)
        for invalid in ("", "  ", ".", "./", "././"):
            with self.subTest(path=invalid), self.assertRaises(ValueError):
                await rlm.verify.expect("invalid", "watch a file", watch=invalid)

    async def test_status_does_not_invalidate_parent_watches_from_local_files(self) -> None:
        self.obligations["parent"] = {
            "id": "parent", "status": "passed", "watchFiles": ["module.py"],
            "artifactDigest": "parent-worktree",
        }
        state = await rlm.verify.status()
        self.host.assert_awaited_once_with("verify_get", {})
        self.assertEqual(state["obligations"], [self.obligations["parent"]])

    async def test_no_manual_pass_unlocked_execution_or_scope_promotion(self) -> None:
        ran = []

        def check():
            ran.append(True)

        await rlm.verify.expect("spec", "sample", scope="mock")
        with self.assertRaises(ValueError):
            await rlm.verify.record("spec", passed=True)
        with self.assertRaises(ValueError):
            await rlm.verify.run("spec", check=check)
        await rlm.verify.expect("spec", "sample", check=check, scope="mock")
        with self.assertRaises(ValueError):
            await rlm.verify.run("spec", scope="real")
        self.assertEqual(ran, [])
        self.assertNotIn("verify_begin", [c.args[0] for c in self.host.await_args_list])
        await rlm.verify.record("spec", passed=False, observation="not ready")
        self.host.assert_awaited_with("verify_record", {
            "id": "spec", "passed": False, "observation": "not ready", "hadTraceback": False,
        })

    async def test_callable_lock_binds_code_and_parameters_across_cache_loss(self) -> None:
        def comparison(actual, expected="green", strict=True):
            def check(want=expected, *, exact=strict):
                return not exact or actual == want
            return check

        red, green = (lambda: False), (lambda: True)  # Same source line, distinct code.
        for name, original, substitute in [
            ("closure", comparison("red"), comparison("green")),
            ("default", comparison("red"), comparison("red", "red")),
            ("keyword", comparison("red"), comparison("red", strict=False)),
            ("bound", partial(comparison("red"), "green"), partial(comparison("red"), "red")),
            ("code", red, green),
        ]:
            await rlm.verify.expect(name, "compare", check=original)
            self.verify._LOCAL_PROBES.clear()
            with self.assertRaisesRegex(ValueError, "Probe hash mismatch", msg=name):
                await rlm.verify.run(name, check=substitute)
        self.assertNotIn("verify_begin", [c.args[0] for c in self.host.await_args_list])
        self.assertRegex(self.obligations["closure"]["probeHash"], r"^py:[0-9a-f]{64}$")
        await rlm.verify.run("closure", check=comparison("red"))
        self.assertFalse(self.host.await_args.args[1]["returned"])

    async def test_opaque_receiver_cannot_supply_a_probe_identity(self) -> None:
        class Receiver:
            def __call__(self):
                return True

        receiver = Receiver()
        for check in (receiver, receiver.__call__):
            with self.assertRaises(TypeError):
                await rlm.verify.expect("opaque", "receiver state", check=check)
        self.host.assert_not_awaited()

    async def test_callable_requires_local_evidence(self) -> None:
        def comparison(actual=0):
            actual == 1  # Missing return or assert.

        def direct(actual=1):
            assert actual == 1

        def explicit_predicate(actual=1):
            if actual != 1:
                raise AssertionError(actual)

        def delegated_assertion():
            direct()

        def predicate(actual=1):
            return actual == 1

        def delegated_boolean():
            return predicate()

        for name, check in [
            ("direct", direct),
            ("partial", partial(direct, 1)),
            ("explicit", explicit_predicate),
            ("delegated_boolean", delegated_boolean),
        ]:
            await rlm.verify.expect(name, name, check=check, run_now=True)
            receipt = self.host.await_args.args[1]
            self.assertEqual((receipt["returned"], receipt["hadTraceback"]), (True, False), name)
        for name, check in [
            ("empty", lambda: None),
            ("forgotten", comparison),
            ("printed", lambda: print("passed")),
            ("delegated_assertion", delegated_assertion),
            ("failed_partial", partial(direct, 0)),
            ("prose", lambda: "passed"),
            ("slots", lambda: [{"ok": False}]),
            ("model", lambda: rlm.query("Is it correct?", schema={"type": "boolean"})),
        ]:
            await rlm.verify.expect(name, name, check=check, run_now=True)
            receipt = self.host.await_args.args[1]
            self.assertFalse(receipt["returned"], name)
            self.assertTrue(receipt["hadTraceback"], name)
        self.assertNotIn("rlm.query", [c.args[0] for c in self.host.await_args_list])
        self.assertTrue(await rlm.query("outside", schema={"type": "boolean"}))

    async def test_optimized_away_assertion_is_not_local_evidence(self) -> None:
        # The assignment remains after optimization removes the only assertion.
        code = compile(
            "def optimized():\n    actual = 1\n    assert actual == 1\n",
            "<synthetic>", "exec", optimize=1,
        )
        namespace = {}
        exec(code, namespace)
        await rlm.verify.expect(
            "optimized", "check with assertions disabled", check=namespace["optimized"], run_now=True,
        )
        receipt = self.host.await_args.args[1]
        self.assertEqual((receipt["returned"], receipt["hadTraceback"]), (False, True))

    async def test_callable_cannot_ignore_failed_or_unfinished_shells(self) -> None:
        handles = []

        async def failed():
            await asyncio.gather(rlm.bash("exit 7"), rlm.bash("exit 0"))
            return True

        def pending():
            handles.append(rlm.bash("exit 0"))

        async def clean():
            await rlm.bash("exit 0")

        try:
            for check, veto in [(failed, True), (pending, True), (clean, False)]:
                await rlm.verify.expect(check.__name__, "exit status", check=check, run_now=True)
                receipt = self.host.await_args.args[1]
                self.assertEqual((receipt["returned"], receipt["shellFailed"]), (True, veto), check.__name__)
                self.assertNotIn("activityId", receipt)
        finally:
            for handle in handles:
                await handle

    async def test_caught_launch_error_still_vetoes_the_callable(self) -> None:
        async def check():
            try:
                await rlm.bash("exit 0")
            except OSError:
                return True
            return False

        with tempfile.TemporaryDirectory() as folder, patch.dict(
            os.environ, PRIME_AGENT_BASH_SHELL=os.path.join(folder, "missing-shell"),
        ):
            await rlm.verify.expect("launch", "runs a command", check=check, run_now=True)
        receipt = self.host.await_args.args[1]
        self.assertEqual((receipt["returned"], receipt["hadTraceback"], receipt["shellFailed"]), (True, False, True))

    async def test_delayed_child_shell_vetoes_only_the_run_that_created_it(self) -> None:
        children = []

        async def check():
            gate = asyncio.Event()
            started = asyncio.Event()

            async def delayed():
                started.set()
                await gate.wait()
                return await rlm.bash("exit 9")

            children.append((gate, asyncio.create_task(delayed())))
            await started.wait()

        try:
            await rlm.verify.expect("early", "wait for exit", check=check, run_now=True)
            early = self.host.await_args.args[1]
            self.assertEqual(len(children), 1)
            await rlm.verify.expect("other", "independent", check=lambda: True, run_now=True)
            other = self.host.await_args.args[1]
            self.assertEqual((early["returned"], early["hadTraceback"], other["returned"], other["hadTraceback"]),
                             (False, True, True, False))
        finally:
            for gate, task in children:
                gate.set()
                self.assertEqual((await task).exit_code, 9)

    async def test_cancelled_callable_is_not_a_pass_and_restores_context(self) -> None:
        async def interrupted():
            raise asyncio.CancelledError()

        with self.assertRaises(asyncio.CancelledError):
            await rlm.verify.expect("cancel", "interrupted", check=interrupted, run_now=True)
        self.assertFalse(self.verify._in_probe.get())
        method, receipt = self.host.await_args.args
        self.assertEqual((method, receipt["returned"], receipt["hadTraceback"]),
                         ("verify_complete", False, True))

    async def test_callable_cleanup_cannot_turn_a_pending_cancellation_into_a_pass(self) -> None:
        async def check():
            asyncio.current_task().cancel()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                return True

        with self.assertRaises(asyncio.CancelledError):
            await asyncio.create_task(rlm.verify.expect("cleanup", "must finish", check=check, run_now=True))
        method, receipt = self.host.await_args.args
        self.assertEqual((method, receipt["returned"], receipt["hadTraceback"]),
                         ("verify_complete", False, True))

    async def test_shell_probe_records_the_exit_not_the_await_snapshot(self) -> None:
        shell = importlib.import_module("rlm.bash")
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            shell, "_completion_notices_wired", True
        ), patch.object(shell, "_effective_yield_after_seconds", return_value=0):
            gate = Path(tmp) / "release"
            started = asyncio.Event()
            launch = rlm.bash
            handles = []

            def start(command):
                handles.append(launch(command))
                started.set()
                return handles[0]

            command = f'while [ ! -f "{gate}" ]; do sleep 0.01; done; echo verified'
            await rlm.verify.expect("slow", "check the exit", check=command)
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
            method, receipt = self.host.await_args.args
            self.assertEqual((method, receipt["activityId"], receipt["exitCode"], receipt["shellFailed"],
                              receipt["observation"]),
                             ("verify_complete", handles[0]._activity_id, 0, False, "exit 0: verified"))

    async def test_shell_probe_wraps_with_pipefail_and_captures_nonzero_exit(self) -> None:
        for name, command, expected in [("pipeline", "exit 127 | true", 127), ("sequence", "false\nprintf done", 1)]:
            await rlm.verify.expect(name, "every stage succeeds", check=command, run_now=True)
            receipt = self.host.await_args.args[1]
            self.assertEqual(receipt["exitCode"], expected)
            self.assertIn(f"exit {expected}", receipt["observation"])

    async def test_shell_identity_preserves_quoted_spaces_and_command_boundaries(self) -> None:
        with patch.object(rlm, "bash") as launch:
            for name, original, replacement in [
                ("quoted", 'echo "a  b"', 'echo "a b"'),
                ("multiline", "true\nfalse", "true false"),
            ]:
                await rlm.verify.expect(name, name, check=original)
                self.verify._LOCAL_PROBES.clear()
                with self.assertRaisesRegex(ValueError, "Probe hash mismatch"):
                    await rlm.verify.run(name, check=replacement)
            with patch.dict(os.environ, PRIME_AGENT_BASH_COMMAND_PREFIX="echo first"):
                await rlm.verify.expect("prefix", "same launch", check="true")
                os.environ["PRIME_AGENT_BASH_COMMAND_PREFIX"] = "echo second"
                with self.assertRaisesRegex(ValueError, "Probe hash mismatch"):
                    await rlm.verify.run("prefix")
            launch.assert_not_called()

    async def test_warm_branch_switch_binds_execution_to_active_host_contract(self) -> None:
        cmd_a, cmd_b = "echo branch-a", "echo branch-b"
        branch_a = {
            "id": "shared", "statement": "branch A", "status": "failed", "scope": "real",
            "probeHash": self.verify._hash_probe(cmd_a), "watchFiles": ["first"],
        }
        with patch.object(rlm, "bash", wraps=rlm.bash) as launch:
            await rlm.verify.expect("shared", "branch B", check=cmd_b, watch="second")
            self.obligations = {"shared": dict(branch_a)}
            with self.assertRaisesRegex(ValueError, "No check registered"):
                await rlm.verify.run("shared")
            await rlm.verify.expect("shared", "branch A", watch="first")
            with self.assertRaisesRegex(ValueError, "No check registered"):
                await rlm.verify.run("shared")
            with self.assertRaisesRegex(ValueError, "Probe hash mismatch"):
                await rlm.verify.run("shared", check=cmd_b)
            for obligations in (
                {}, {"shared": {**branch_a, "status": "waived"}},
                {"shared": {**branch_a, "probeHash": None}},
            ):
                self.obligations = obligations
                with self.assertRaises(ValueError):
                    await rlm.verify.run("shared")
            launch.assert_not_called()

            self.obligations = {"shared": dict(branch_a)}
            await rlm.verify.run("shared", check=cmd_a)
            self.obligations.clear()
            await rlm.verify.expect("shared", "branch B", check=cmd_b, watch="second")
            self.obligations = {"shared": dict(branch_a)}
            await rlm.verify.run("shared")
            self.assertEqual(launch.call_args_list, [call(self.verify._wrap_shell_command(cmd_a))] * 2)


class VerifyChallengeApiUnitTest(unittest.TestCase):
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
            with self.assertRaisesRegex(ValueError, "balance brackets"):
                asyncio.run(rlm.verify.challenge("spec", name="Review (unfinished", wait=False))
            host.assert_not_awaited()
            asyncio.run(rlm.verify.challenge("spec", obligation="review the ui", wait=False))
            self.assertEqual(host.await_args.args[1]["obligationId"], "review the ui")
            self.assertEqual(spawn.await_args.kwargs["name"], handle.name)

    def test_generated_challenge_labels_pass_spawn_admission(self) -> None:
        obligations = (
            "refresh-token (reconnect)",
            'retest ["' + "x" * 30 + '"]',
            "review “" + "x" * 30 + "”",
            "...",
            "…",
            "review the ui",
            "review (docs)",
        )
        begins: list[dict] = []
        admitted: list[str] = []

        async def request(kind: str, payload: dict) -> dict:
            if kind == "verify_challenge_begin":
                begins.append(payload)
                return {"challengeRuns": len(begins)}
            self.assertEqual(kind, "rlm.run")
            label = payload["kwargs"]["name"]
            admitted.append(label)
            return {
                "rlm_child_id": f"sub-{len(admitted)}", "name": label,
                "session_dir": "/tmp", "model": "test/model",
            }

        async def exercise() -> None:
            for run_num, obligation in enumerate(obligations, 1):
                with self.subTest(obligation=obligation):
                    result = await rlm.verify.challenge(
                        "spec", obligation=obligation, wait=False, override_limit=True,
                    )
                    self.assertEqual(result["name"], admitted[-1])
                    self.assertEqual(result["challenge_runs"], run_num)
                    self.assertEqual(begins[-1]["obligationId"], obligation)
                    self.assertTrue(result["name"].endswith(f"-{run_num}"))

        with patch.object(rlm, "host_request", new=request):
            asyncio.run(exercise())

        self.assertIn("refresh-token", admitted[0])
        self.assertEqual(admitted[3], "verify-check-4")
        self.assertEqual(admitted[4], "verify-check-5")
        self.assertEqual(admitted[5], "verify-review-the-ui-6")
        self.assertEqual(admitted[6], "verify-review-(docs)-7")
        self.assertEqual(len(set(admitted)), len(obligations))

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
