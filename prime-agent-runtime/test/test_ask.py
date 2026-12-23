from __future__ import annotations

import asyncio
import importlib
import unittest
from unittest.mock import AsyncMock, patch


rlm_module = importlib.import_module("rlm")


class RlmAskTest(unittest.TestCase):
    def test_normalizes_shorthand_options_and_sends_ask_request(self) -> None:
        host_request = AsyncMock(
            return_value={
                "answers": {"q1": "option_a", "notes": "yes"},
                "custom": {"notes": "ship at 5pm"},
                "dismissed": False,
            }
        )

        with patch.object(rlm_module, "host_request", host_request):
            result = asyncio.run(
                rlm_module.rlm.ask(
                    "  Deploy release  ",
                    [
                        {
                            "prompt": "Pick environment",
                            "options": ["Option A", "Option A", {"label": "Prod", "description": "Live"}],
                            "multi_select": True,
                            "allow_other": False,
                            "placeholder": "Pick one",
                        },
                        {
                            "id": "notes",
                            "question": "Any deployment notes?",
                        },
                    ],
                    timeout_s=30.5,
                )
            )

        host_request.assert_awaited_once_with(
            "ask_request",
            {
                "title": "Deploy release",
                "questions": [
                    {
                        "id": "q1",
                        "prompt": "Pick environment",
                        "options": [
                            {"id": "option_a", "label": "Option A"},
                            {"id": "option_a_2", "label": "Option A"},
                            {"id": "prod", "label": "Prod", "description": "Live"},
                        ],
                        "multiSelect": True,
                        "allowOther": False,
                        "placeholder": "Pick one",
                    },
                    {
                        "id": "notes",
                        "prompt": "Any deployment notes?",
                        "options": [],
                        "multiSelect": False,
                        "allowOther": True,
                    },
                ],
                "timeoutMs": 30_500,
            },
        )
        self.assertEqual(
            result,
            {
                "answers": {"q1": "option_a", "notes": "yes"},
                "custom": {"notes": "ship at 5pm"},
                "dismissed": False,
            },
        )

    def test_accepts_single_string_question_and_dismissed_response(self) -> None:
        host_request = AsyncMock(
            return_value={
                "answers": {},
                "custom": {},
                "dismissed": True,
                "reason": "timeout",
            }
        )

        with patch.object(rlm_module, "host_request", host_request):
            result = asyncio.run(rlm_module.rlm.ask_question("Quick check", "Continue?"))

        host_request.assert_awaited_once_with(
            "ask_request",
            {
                "title": "Quick check",
                "questions": [
                    {
                        "id": "q1",
                        "prompt": "Continue?",
                        "options": [],
                        "multiSelect": False,
                        "allowOther": True,
                    }
                ],
            },
        )
        self.assertEqual(
            result,
            {"answers": {}, "custom": {}, "dismissed": True, "reason": "timeout"},
        )

    def test_module_level_export_and_predeclared_id_collision_avoidance(self) -> None:
        host_request = AsyncMock(return_value={"answers": {"q1_2": "x"}, "custom": {}, "dismissed": False})

        with patch.object(rlm_module, "host_request", host_request):
            asyncio.run(
                rlm_module.ask(
                    "Collision check",
                    [
                        {"prompt": "First (auto id)"},
                        {"id": "q1", "prompt": "Second (explicit q1)", "options": ["Opt", {"id": "opt", "label": "Explicit opt"}]},
                    ],
                )
            )

        payload = host_request.call_args.args[1]
        self.assertEqual([q["id"] for q in payload["questions"]], ["q1_2", "q1"])
        self.assertEqual([o["id"] for o in payload["questions"][1]["options"]], ["opt_2", "opt"])

    def test_validation_error_paths(self) -> None:
        with self.assertRaises(ValueError):
            asyncio.run(rlm_module.rlm.ask("   ", ["ok"]))
        with self.assertRaises(TypeError):
            asyncio.run(rlm_module.rlm.ask(123, ["ok"]))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            asyncio.run(rlm_module.rlm.ask("Title", []))
        with self.assertRaises(ValueError):
            asyncio.run(rlm_module.rlm.ask("Title", [f"q{i}" for i in range(11)]))
        with self.assertRaises(ValueError):
            asyncio.run(
                rlm_module.rlm.ask(
                    "Title",
                    [{"id": "a", "prompt": "one"}, {"id": "a", "prompt": "two"}],
                )
            )
        with self.assertRaises(ValueError):
            asyncio.run(
                rlm_module.rlm.ask(
                    "Title",
                    [{"prompt": "no choices", "options": [], "allow_other": False}],
                )
            )
        with self.assertRaises(TypeError):
            asyncio.run(rlm_module.rlm.ask("Title", ["ok"], timeout_s=True))
        with self.assertRaises(ValueError):
            asyncio.run(rlm_module.rlm.ask("Title", ["ok"], timeout_s=0))
        with self.assertRaises(ValueError):
            asyncio.run(rlm_module.rlm.ask("Title", ["ok"], timeout_s=float("inf")))

        bad_reply = AsyncMock(return_value="not-a-dict")
        with patch.object(rlm_module, "host_request", bad_reply):
            with self.assertRaises(RuntimeError):
                asyncio.run(rlm_module.rlm.ask("Title", ["ok"]))

    def test_single_arg_shorthand_uses_title_as_prompt(self) -> None:
        host_request = AsyncMock(
            return_value={"answers": {"q1": "yes"}, "custom": {}, "dismissed": False}
        )

        with patch.object(rlm_module, "host_request", host_request):
            result = asyncio.run(rlm_module.rlm.ask("  Should I deploy to production?  "))

        host_request.assert_awaited_once_with(
            "ask_request",
            {
                "title": "Should I deploy to production?",
                "questions": [
                    {
                        "id": "q1",
                        "prompt": "Should I deploy to production?",
                        "options": [],
                        "multiSelect": False,
                        "allowOther": True,
                    }
                ],
            },
        )
        self.assertEqual(result, {"answers": {"q1": "yes"}, "custom": {}, "dismissed": False})

    def test_title_with_options_shorthand(self) -> None:
        host_request = AsyncMock(
            return_value={"answers": {"q1": "yes"}, "custom": {}, "dismissed": False}
        )

        with patch.object(rlm_module, "host_request", host_request):
            asyncio.run(
                rlm_module.rlm.ask(
                    "Deploy",
                    options=["Yes", "No"],
                    allow_other=False,
                    placeholder="Choose one",
                    timeout_s=15,
                )
            )

        host_request.assert_awaited_once_with(
            "ask_request",
            {
                "title": "Deploy",
                "questions": [
                    {
                        "id": "q1",
                        "prompt": "Deploy",
                        "options": [
                            {"id": "yes", "label": "Yes"},
                            {"id": "no", "label": "No"},
                        ],
                        "multiSelect": False,
                        "allowOther": False,
                        "placeholder": "Choose one",
                    }
                ],
                "timeoutMs": 15_000,
            },
        )

    def test_string_question_with_options_and_multi_select_shorthand(self) -> None:
        host_request = AsyncMock(
            return_value={"answers": {"q1": ["yes"]}, "custom": {}, "dismissed": False}
        )

        with patch.object(rlm_module, "host_request", host_request):
            asyncio.run(
                rlm_module.rlm.ask(
                    "Deploy",
                    "Should I deploy?",
                    options=["Yes", {"id": "staging", "label": "Staging only", "description": "Safe"}],
                    multi_select=True,
                    allow_other=False,
                    placeholder="Pick targets",
                )
            )

        host_request.assert_awaited_once_with(
            "ask_request",
            {
                "title": "Deploy",
                "questions": [
                    {
                        "id": "q1",
                        "prompt": "Should I deploy?",
                        "options": [
                            {"id": "yes", "label": "Yes"},
                            {"id": "staging", "label": "Staging only", "description": "Safe"},
                        ],
                        "multiSelect": True,
                        "allowOther": False,
                        "placeholder": "Pick targets",
                    }
                ],
            },
        )

    def test_single_dict_and_ask_question_shorthand_compatibility(self) -> None:
        host_request = AsyncMock(
            return_value={"answers": {"confirm": "yes"}, "custom": {}, "dismissed": False}
        )

        with patch.object(rlm_module, "host_request", host_request):
            asyncio.run(
                rlm_module.rlm.ask(
                    "Deploy",
                    {"id": "confirm", "prompt": "Proceed?", "options": ["Yes", "No"]},
                )
            )
            asyncio.run(
                rlm_module.rlm.ask_question(
                    "Deploy",
                    options=["Yes", "No"],
                    multi_select=True,
                )
            )

        first_payload = host_request.call_args_list[0].args[1]
        self.assertEqual(first_payload["questions"][0]["id"], "confirm")
        self.assertEqual(first_payload["questions"][0]["prompt"], "Proceed?")

        second_payload = host_request.call_args_list[1].args[1]
        self.assertEqual(second_payload["questions"][0]["prompt"], "Deploy")
        self.assertTrue(second_payload["questions"][0]["multiSelect"])
        self.assertEqual(
            second_payload["questions"][0]["options"],
            [{"id": "yes", "label": "Yes"}, {"id": "no", "label": "No"}],
        )

    def test_shorthand_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            asyncio.run(rlm_module.rlm.ask("Deploy", allow_other=False))
        with self.assertRaises(ValueError):
            asyncio.run(rlm_module.rlm.ask("Deploy", "Proceed?", allow_other=False))
        with self.assertRaises(TypeError):
            asyncio.run(rlm_module.rlm.ask("Deploy", options="Yes"))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            asyncio.run(
                rlm_module.rlm.ask("Deploy", options=["Yes"], multi_select="yes")  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            asyncio.run(
                rlm_module.rlm.ask("Deploy", [{"prompt": "Q1"}], options=["Yes", "No"])
            )
        with self.assertRaises(ValueError):
            asyncio.run(
                rlm_module.rlm.ask("Deploy", {"prompt": "Q1"}, multi_select=True)
            )


if __name__ == "__main__":
    unittest.main()
