"""Unit tests for the native `rlm.plan` Python API."""

from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import rlm


class PlanApiUnitTest(unittest.TestCase):
    def test_write_show_clear_and_incremental_ops(self) -> None:
        calls: list[tuple[str, dict | None]] = []
        review = {"title": "Review", "content": "Inspect the staged changes"}

        async def fake_host_request(request_type: str, payload: dict | None = None):
            calls.append((request_type, payload))
            if request_type == "plan_clear":
                return None
            return {"schema": 2, "items": [], "revision": len(calls)}

        async def exercise() -> None:
            with patch.object(rlm, "host_request", new=AsyncMock(side_effect=fake_host_request)):
                await rlm.plan.write(["Inspect", "Implement", "Test"])
                await rlm.plan.sync(["Inspect", review])
                await rlm.plan.set(["Fresh"], replace=True)
                await rlm.plan.done(1, start_next=True)
                await rlm.plan.start(2, complete_previous=True)
                await rlm.plan.move_to(3)
                await rlm.plan.advance()
                await rlm.plan.advance(2)
                await rlm.plan.skip(3, reason="not needed")
                await rlm.plan.append("Docs")
                await rlm.plan.insert(2, "Extra")
                await rlm.plan.insert_next("Review")
                await rlm.plan.append("Publish", start=True)
                await rlm.plan.insert(3, "Check", start=True)
                await rlm.plan.insert_next(review, "Revise", start=True)
                await rlm.plan.edit(1, "Inspect deeply", active_form="Inspecting", note="fast")
                await rlm.plan.edit(1, **review)
                await rlm.plan.remove(4)
                await rlm.plan.show()
                res = await rlm.plan.clear()
                self.assertIsNone(res)

        asyncio.run(exercise())

        self.assertEqual(
            calls,
            [
                ("plan_write", {"op": "write", "items": ["Inspect", "Implement", "Test"]}),
                ("plan_write", {"op": "write", "items": ["Inspect", review]}),
                ("plan_write", {"op": "set", "items": ["Fresh"], "replace": True}),
                ("plan_write", {"op": "done", "steps": [1], "startNext": True}),
                ("plan_write", {"op": "start", "steps": [2], "completePrevious": True}),
                ("plan_write", {"op": "move_to", "steps": [3]}),
                ("plan_write", {"op": "advance"}),
                ("plan_write", {"op": "advance", "steps": [2]}),
                ("plan_write", {"op": "skip", "steps": [3], "reason": "not needed"}),
                ("plan_write", {"op": "append", "items": ["Docs"]}),
                ("plan_write", {"op": "insert", "steps": [2], "items": ["Extra"]}),
                ("plan_write", {"op": "insert_next", "items": ["Review"]}),
                ("plan_write", {"op": "append", "items": ["Publish"], "start": True}),
                ("plan_write", {"op": "insert", "steps": [3], "items": ["Check"], "start": True}),
                ("plan_write", {"op": "insert_next", "items": [review, "Revise"], "start": True}),
                (
                    "plan_write",
                    {
                        "op": "edit",
                        "steps": [1],
                        "content": "Inspect deeply",
                        "activeForm": "Inspecting",
                        "note": "fast",
                    },
                ),
                ("plan_write", {"op": "edit", "steps": [1], **review}),
                ("plan_write", {"op": "remove", "steps": [4]}),
                ("plan_get", {}),
                ("plan_clear", {}),
            ],
        )

    def test_ready_assignments_preflight_before_plan_and_require_acceptance(self) -> None:
        workers = [{"name": "reader", "prompt": "Inspect"}, {"name": "editor", "prompt": "Edit", "isolate": True}]
        with patch.object(rlm, "host_request", new=AsyncMock(side_effect=RuntimeError("read only"))) as host:
            with self.assertRaises(ValueError):
                asyncio.run(rlm.plan.write(["Inspect"], workers=[workers[0], workers[0]]))
            with self.assertRaisesRegex(ValueError, "prompt"):
                asyncio.run(rlm.plan.write(["Inspect"], workers=[workers[0], {**workers[1], "prompt": " \t\n"}]))
            host.assert_not_awaited()
            with self.assertRaisesRegex(RuntimeError, "read only"):
                asyncio.run(rlm.plan.write(["Inspect", "Edit"], workers=workers))
            host.assert_awaited_once_with("plan_write", {"op": "write", "items": ["Inspect", "Edit"]})

    def test_new_scopes_launch_once_and_do_not_turn_plan_text_into_commands(self) -> None:
        requests = []

        async def host(kind, data):
            requests.append(kind)
            if kind == "rlm.run":
                name = data["kwargs"]["name"]
                return {"rlm_child_id": name, "name": name, "session_dir": "/test", "model": "local"}
            self.assertNotIn("workers", data)
            return {"revision": 1}

        async def exercise():
            with patch.object(rlm, "host_request", host):
                first = await rlm.plan.start(2, workers=[{"name": "unit", "prompt": "check"}])
                self.assertEqual(first["workers"][0].name, "unit")
                added = await rlm.plan.insert_next("Review", workers=[{"name": "review", "prompt": "review"}])
                self.assertEqual(added["workers"][0].name, "review")
                self.assertNotIn("workers", await rlm.plan.show())
                await rlm.plan.done(2)

        asyncio.run(exercise())
        self.assertEqual(requests, ["plan_write", "rlm.run", "plan_write", "rlm.run", "plan_get", "plan_write"])

    def test_bool_flags_reject_non_bools(self) -> None:
        async def exercise() -> None:
            with self.assertRaises(TypeError):
                await rlm.plan.set(["a"], replace="yes")  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.plan.done(1, start_next=1)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.plan.start(1, complete_previous=0)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.plan.append("a", start="yes")  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.plan.insert(1, "b", start=1)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.plan.insert_next("c", start=0)  # type: ignore[arg-type]

        with patch.object(rlm, "host_request", new_callable=AsyncMock) as request:
            asyncio.run(exercise())
            request.assert_not_called()


if __name__ == "__main__":
    unittest.main()
