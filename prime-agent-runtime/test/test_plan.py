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
