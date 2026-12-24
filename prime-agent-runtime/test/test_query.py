from __future__ import annotations

import unittest
from unittest.mock import AsyncMock, patch

from rlm.query import map_queries, query


class QueryTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        patcher = patch("rlm.host_request", new_callable=AsyncMock)
        self.host = patcher.start()
        self.addCleanup(patcher.stop)

    async def test_query_text_and_metadata(self) -> None:
        reply = {"text": "three", "value": None, "model": "m", "usage": {"output": 1}}
        self.host.return_value = reply
        self.assertEqual(await query("Count", data=[1, 2, 3]), "three")
        self.host.assert_awaited_once_with("rlm.query", {"prompt": "Count", "data": [1, 2, 3]})
        self.assertEqual(await query("Count", return_meta=True), reply)

    async def test_query_uses_parsed_value_even_for_an_empty_schema(self) -> None:
        self.host.return_value = {"text": "false", "value": False}
        result = await query("Check", schema={}, system="Decide.", max_tokens=32)
        self.assertIs(result, False)
        self.host.assert_awaited_once_with(
            "rlm.query", {"prompt": "Check", "schema": {}, "system": "Decide.", "maxTokens": 32}
        )

    async def test_map_plain_prompt_batches_data_and_preserves_failed_slots(self) -> None:
        schema = {"n": "integer"}
        error = {"ok": False, "error": "invalid JSON"}
        self.host.return_value = {"results": [{"value": {"n": 2}}, error, {"value": {"n": 1}}]}
        items = [[1, 2], [], [1]]
        result = await map_queries(items, "Count", schema=schema, max_concurrency=2)
        self.assertEqual(result, [{"n": 2}, error, {"n": 1}])
        self.host.assert_awaited_once_with(
            "rlm.map",
            {
                "requests": [{"prompt": "Count", "data": item, "schema": schema} for item in items],
                "maxConcurrency": 2,
            },
        )

    async def test_map_callable_and_templates_format_each_prompt_once(self) -> None:
        self.host.return_value = {"results": [{"text": "B"}, {"text": "A"}]}
        for prompt in (lambda item: f"Read {item}", "Read {item}", "Read {}", "Read {0}"):
            with self.subTest(prompt=prompt):
                result = await map_queries(["b", "a"], prompt, max_tokens=20)
                self.assertEqual(result, ["B", "A"])
                self.host.assert_awaited_with(
                    "rlm.map",
                    {
                        "requests": [
                            {"prompt": "Read b", "maxTokens": 20},
                            {"prompt": "Read a", "maxTokens": 20},
                        ],
                        "maxConcurrency": 8,
                    },
                )

    async def test_map_metadata_is_per_item(self) -> None:
        replies = [{"text": "a", "value": None, "model": "m", "usage": {"output": 1}}]
        self.host.return_value = {"results": replies, "totalUsage": {"output": 1}}
        self.assertEqual(await map_queries(["a"], "Echo", return_meta=True), replies)

    async def test_empty_map_does_not_call_the_host(self) -> None:
        self.assertEqual(await map_queries([], "Count"), [])
        self.host.assert_not_awaited()

    async def test_invalid_requests_fail_before_dispatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "prompt"):
            await query(" ")
        with self.assertRaisesRegex(TypeError, "schema"):
            await query("Read", schema=[])
        with self.assertRaisesRegex(TypeError, "max_tokens"):
            await query("Read", max_tokens=True)
        with self.assertRaisesRegex(ValueError, "max_concurrency"):
            await map_queries([1], "Read", max_concurrency=0)
        with self.assertRaisesRegex(ValueError, "64"):
            await map_queries(range(65), "Read")
        with self.assertRaisesRegex(ValueError, "prompt"):
            await map_queries(["ok", ""], lambda item: item)
        self.host.assert_not_awaited()
