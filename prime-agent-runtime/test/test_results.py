from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import AsyncMock, call, patch

import rlm
from rlm import repl
from test_repl import ReplProcess


REFERENCE = "0123456789abcdef0123456789abcdef"


class ResultsTest(unittest.IsolatedAsyncioTestCase):
    async def test_public_paths_return_host_text_without_implicit_output(self) -> None:
        transport = AsyncMock(side_effect=[
            {"status": "ok", "result": {"text": "Aé😀B"}},
            {"status": "ok", "result": {"text": "😀B"}},
            {"status": "ok", "result": {"text": ""}},
        ])
        out, err = io.StringIO(), io.StringIO()
        with patch.object(repl, "host_request", transport), patch.object(rlm, "emit") as emit:
            with redirect_stdout(out), redirect_stderr(err):
                from rlm import results

                first = await rlm.results.read(REFERENCE)
                page = await rlm.rlm.results.read(REFERENCE, 2, 2)
                empty = await results.read(REFERENCE, start=0, limit=0)

        self.assertEqual((first, page, empty), ("Aé😀B", "😀B", ""))
        self.assertEqual(
            transport.await_args_list,
            [
                call({"type": "result_read", "reference": REFERENCE, "start": 0, "limit": 12288}),
                call({"type": "result_read", "reference": REFERENCE, "start": 2, "limit": 2}),
                call({"type": "result_read", "reference": REFERENCE, "start": 0, "limit": 0}),
            ],
        )
        emit.assert_not_called()
        self.assertEqual((out.getvalue(), err.getvalue()), ("", ""))

    async def test_rejects_invalid_arguments_before_host_request(self) -> None:
        transport = AsyncMock()
        with patch.object(repl, "host_request", transport):
            for value in (None, True, 1, b"0" * 32):
                with self.subTest(reference=value), self.assertRaises(TypeError):
                    await rlm.results.read(value)
            for value in ("", "0" * 31, "0" * 33, "A" * 32, "g" * 32, "0" * 31 + "é", "../" + "0" * 32):
                with self.subTest(reference=value), self.assertRaises(ValueError):
                    await rlm.results.read(value)
            for name in ("start", "limit"):
                for value in (None, True, 1.5, "1"):
                    with self.subTest(argument=name, value=value), self.assertRaises(TypeError):
                        await rlm.results.read(REFERENCE, **{name: value})
                maximum = 2**63 - 1 if name == "start" else 12288
                for value in (-1, maximum + 1):
                    with self.subTest(argument=name, value=value), self.assertRaises(ValueError):
                        await rlm.results.read(REFERENCE, **{name: value})
            for name in ("session", "target", "path"):
                with self.subTest(argument=name), self.assertRaises(TypeError):
                    await rlm.results.read(REFERENCE, **{name: "other"})
        transport.assert_not_awaited()

    async def test_accepts_maximum_character_bounds(self) -> None:
        transport = AsyncMock(return_value={"status": "ok", "result": {"text": ""}})
        with patch.object(repl, "host_request", transport):
            self.assertEqual(await rlm.results.read(REFERENCE, start=2**63 - 1, limit=12288), "")
        transport.assert_awaited_once_with({
            "type": "result_read", "reference": REFERENCE, "start": 2**63 - 1, "limit": 12288,
        })

    async def test_host_errors_and_invalid_responses_are_not_returned_as_text(self) -> None:
        for reply in ({}, {"text": None}, {"text": 1}, None, []):
            transport = AsyncMock(return_value={"status": "ok", "result": reply})
            with self.subTest(reply=reply), patch.object(repl, "host_request", transport):
                with self.assertRaisesRegex(RuntimeError, "result_read returned invalid text"):
                    await rlm.results.read(REFERENCE)
        transport = AsyncMock(return_value={"status": "ok", "result": {"text": "too long"}})
        with patch.object(repl, "host_request", transport):
            with self.assertRaisesRegex(RuntimeError, "result_read returned invalid text"):
                await rlm.results.read(REFERENCE, limit=1)
        transport = AsyncMock(return_value={"status": "error", "error": "unknown result reference"})
        with patch.object(repl, "host_request", transport):
            with self.assertRaisesRegex(RuntimeError, "unknown result reference"):
                await rlm.results.read(REFERENCE)


class ResultsKernelTest(unittest.TestCase):
    def test_read_round_trips_through_the_live_kernel(self) -> None:
        kernel = ReplProcess(env={
            "RLM_SESSION_ID": "",
            "PRIME_AGENT_KERNEL_OWNER_PID": "",
            "PYTHONDONTWRITEBYTECODE": "1",
        })
        self.addCleanup(kernel.close)
        ready, _ = kernel.ready()
        self.assertEqual(ready["event"], "ready")
        kernel.send({
            "type": "execute",
            "id": "read",
            "code": f'import rlm\npage = await rlm.results.read("{REFERENCE}", start=2, limit=2)',
        })
        events = []
        while True:
            request = kernel.read_event()
            events.append(request)
            if request.get("event") == "host_request":
                break
        self.assertEqual(request["data"], {
            "type": "result_read", "reference": REFERENCE, "start": 2, "limit": 2,
        })
        kernel.send({
            "type": "host_reply", "id": request["id"],
            "data": {"status": "ok", "result": {"text": "😀B"}},
        })
        events.extend(kernel.until_done("read"))
        self.assertEqual(events[-1]["status"], "ok")
        self.assertFalse(any(e.get("event") in ("stdout", "stderr", "display", "result", "error") for e in events))
        page = kernel.execute("page", "page")
        self.assertEqual(next(e["text"] for e in page if e.get("event") == "result"), repr("😀B"))


if __name__ == "__main__":
    unittest.main()
