from __future__ import annotations

import asyncio
import importlib
import unittest
from unittest.mock import patch


rlm_module = importlib.import_module("rlm")


class FakeHost:
    """Records each host_request call and returns a configured reply."""

    def __init__(self, reply: dict) -> None:
        self.reply = reply
        self.requests: list[tuple[str, dict]] = []

    async def __call__(self, request_type: str, payload: dict | None = None) -> dict:
        self.requests.append((request_type, payload if payload is not None else {}))
        return self.reply


def run(host: FakeHost, call):
    with patch.object(rlm_module, "host_request", host):
        return asyncio.run(call(rlm_module.rlm.session))


class SessionModelTest(unittest.TestCase):
    def test_get_model_calls_host_request(self) -> None:
        expected = {
            "model": "openai/gpt-5.4",
            "provider": "openai",
            "model_id": "gpt-5.4",
            "model_name": "GPT-5.4",
            "thinking": "high",
            "available_thinking_levels": ["off", "low", "medium", "high"],
            "subagent_model": None,
            "subagent_depth": 2,
            "service_tier": "auto",
            "busy": False,
            "pending": None,
        }
        host = FakeHost(expected)

        result = run(host, lambda session: session.get_model())

        self.assertEqual(result, expected)
        self.assertEqual(host.requests, [("rlm.session.get_model", {})])

    def test_set_model_marshals_and_normalizes_all_fields(self) -> None:
        reply = {"status": "scheduled_on_turn_end", "current": {}, "pending": {"model": "openai/gpt-5.4"}, "note": None}
        host = FakeHost(reply)

        result = run(
            host,
            lambda session: session.set_model(
                model="  openai/gpt-5.4  ",
                thinking="  HIGH ",
                subagent_model="  fireworks/kimi  ",
                subagent_depth=3,
                service_tier=" Priority ",
            ),
        )

        self.assertEqual(result, reply)
        self.assertEqual(
            host.requests,
            [
                (
                    "rlm.session.set_model",
                    {
                        "model": "openai/gpt-5.4",
                        "thinking": "high",
                        "subagent_model": "fireworks/kimi",
                        "subagent_depth": 3,
                        "service_tier": "priority",
                    },
                )
            ],
        )

    def test_set_model_subagent_model_omitted_vs_cleared(self) -> None:
        host = FakeHost({"status": "applied", "current": {}, "pending": None, "note": None})

        # Omitted subagent_model must not send the key at all.
        run(host, lambda session: session.set_model(thinking="medium"))
        # None and inherit/default/none/"" explicitly clear the override to None.
        run(host, lambda session: session.set_model(subagent_model=None))
        run(host, lambda session: session.set_model(subagent_model="inherit"))
        run(host, lambda session: session.set_model(subagent_model="  DEFAULT "))
        run(host, lambda session: session.set_model(subagent_model="none"))
        run(host, lambda session: session.set_model(subagent_model="   "))

        self.assertEqual(
            host.requests,
            [
                ("rlm.session.set_model", {"thinking": "medium"}),
                ("rlm.session.set_model", {"subagent_model": None}),
                ("rlm.session.set_model", {"subagent_model": None}),
                ("rlm.session.set_model", {"subagent_model": None}),
                ("rlm.session.set_model", {"subagent_model": None}),
                ("rlm.session.set_model", {"subagent_model": None}),
            ],
        )

    def test_set_model_rejects_invalid_inputs_locally(self) -> None:
        host = FakeHost({})

        with self.assertRaises(ValueError):
            run(host, lambda session: session.set_model())
        with self.assertRaises(ValueError):
            run(host, lambda session: session.set_model(model="   "))
        with self.assertRaises(ValueError):
            run(host, lambda session: session.set_model(thinking=""))
        with self.assertRaises(ValueError):
            run(host, lambda session: session.set_model(service_tier="  "))
        with self.assertRaises(ValueError):
            run(host, lambda session: session.set_model(subagent_depth=-1))
        with self.assertRaises(TypeError):
            run(host, lambda session: session.set_model(subagent_depth=True))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            run(host, lambda session: session.set_model(subagent_depth="2"))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            run(host, lambda session: session.set_model(subagent_model=123))

        self.assertEqual(host.requests, [])


if __name__ == "__main__":
    unittest.main()
