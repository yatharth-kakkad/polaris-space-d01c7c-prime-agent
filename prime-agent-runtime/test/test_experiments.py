"""Unit tests for the native `rlm.experiments` Python API."""

from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import rlm


class ExperimentsApiUnitTest(unittest.TestCase):
    def test_write_kwargs_single_dict_get_and_clear(self) -> None:
        calls: list[tuple[str, dict | None]] = []

        async def fake_host_request(request_type: str, payload: dict | None = None):
            calls.append((request_type, payload))
            if request_type == "experiment_board_clear":
                return None
            return {"schema": 2, "objective": "Track arms", "entries": [], "revision": len(calls)}

        async def exercise() -> None:
            with patch.object(rlm, "host_request", new=AsyncMock(side_effect=fake_host_request)):
                # Keyword-argument form via module attribute.
                await rlm.experiments.write(
                    "Optimize pass_rate",
                    entries=[{"id": "baseline", "status": "kept", "metrics": {"pass_rate": 0.67}}],
                    baseline="baseline",
                    primary_metric={"key": "pass_rate", "higher_is_better": True, "unit": "%"},
                    source={"path": "runs/summary.json", "id_field": "arm"},
                    decisions=[{"choice": "Keep baseline", "why": "Cheapest"}],
                )
                # Single-dict form via _RLMNamespace (`rlm.rlm.experiments`, as bound in kernel).
                await rlm.rlm.experiments.write(
                    {
                        "objective": "Single dict write",
                        "baseline": "arm-a",
                        "entries": [{"id": "arm-a", "status": "running"}],
                    }
                )
                got = await rlm.experiments.get()
                self.assertEqual(got["schema"], 2)
                cleared = await rlm.experiments.clear()
                self.assertIsNone(cleared)

        asyncio.run(exercise())

        self.assertEqual(
            calls,
            [
                (
                    "experiment_board_write",
                    {
                        "op": "write",
                        "objective": "Optimize pass_rate",
                        "entries": [
                            {"id": "baseline", "status": "kept", "metrics": {"pass_rate": 0.67}}
                        ],
                        "baseline": "baseline",
                        "primary_metric": {
                            "key": "pass_rate",
                            "higher_is_better": True,
                            "unit": "%",
                        },
                        "source": {"path": "runs/summary.json", "id_field": "arm"},
                        "decisions": [{"choice": "Keep baseline", "why": "Cheapest"}],
                    },
                ),
                (
                    "experiment_board_write",
                    {
                        "op": "write",
                        "objective": "Single dict write",
                        "baseline": "arm-a",
                        "entries": [{"id": "arm-a", "status": "running"}],
                    },
                ),
                ("experiment_board_get", {}),
                ("experiment_board_clear", {}),
            ],
        )

    def test_invalid_argument_types_raise_type_error(self) -> None:
        async def exercise() -> None:
            with self.assertRaises(TypeError):
                await rlm.experiments.write(123)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.experiments.write("ok", entries="not-a-seq")  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.experiments.write("ok", baseline=42)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.experiments.write("ok", primary_metric=42)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.experiments.write("ok", source="runs/summary.json")  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.experiments.write("ok", decisions="not-a-seq")  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.experiments.update(123, status="done")  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.experiments.update("arm-1", status=1)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.experiments.update("arm-1", note=1)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.experiments.update("arm-1", metrics=["not", "mapping"])  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.experiments.update("arm-1", label=1)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.experiments.update("arm-1", parent=1)  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.experiments.update("arm-1", files="runs/a.json")  # type: ignore[arg-type]
            with self.assertRaises(TypeError):
                await rlm.experiments.update("arm-1", worktree=1)  # type: ignore[arg-type]

        asyncio.run(exercise())

    def test_update_incremental_patch_and_docstrings(self) -> None:
        calls: list[tuple[str, dict | None]] = []

        async def fake_host_request(request_type: str, payload: dict | None = None):
            calls.append((request_type, payload))
            return {"schema": 2, "objective": "Track arms", "entries": [], "revision": len(calls)}

        async def exercise() -> None:
            with patch.object(rlm, "host_request", new=AsyncMock(side_effect=fake_host_request)):
                await rlm.experiments.update(
                    "arm/v2",
                    status="kept",
                    note="Beat baseline",
                    metrics={"f1": 0.84, "old_metric": None},
                    label="Arm v2",
                    parent="baseline",
                    files=("runs/v2.json",),
                    worktree="/tmp/wt-v2",
                )
                await rlm.rlm.experiments.update("arm/v3")

        asyncio.run(exercise())

        self.assertEqual(
            calls,
            [
                (
                    "experiment_board_write",
                    {
                        "entry_id": "arm/v2",
                        "status": "kept",
                        "note": "Beat baseline",
                        "metrics": {"f1": 0.84, "old_metric": None},
                        "label": "Arm v2",
                        "parent": "baseline",
                        "files": ["runs/v2.json"],
                        "worktree": "/tmp/wt-v2",
                    },
                ),
                (
                    "experiment_board_write",
                    {
                        "entry_id": "arm/v3",
                    },
                ),
            ],
        )

        import rlm.experiments as exp_mod

        for key in ("entries", "primary_metric", "source", "decisions"):
            self.assertIn(key, exp_mod.write.__doc__ or "")
        self.assertIn("running|done|kept|pruned|deferred|failed", exp_mod.write.__doc__ or "")
        self.assertIn("running|done|kept|pruned|deferred|failed", exp_mod.update.__doc__ or "")
        self.assertTrue(exp_mod.get.__doc__)
        self.assertTrue(exp_mod.clear.__doc__)


if __name__ == "__main__":
    unittest.main()
