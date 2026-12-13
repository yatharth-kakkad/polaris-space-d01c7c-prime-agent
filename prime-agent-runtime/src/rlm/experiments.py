"""Native durable declarative experiment board API (`rlm.experiments`).

Backed by the Prime Agent host's `experiment_board_write`,
`experiment_board_get`, and `experiment_board_clear` host requests, which
persist board snapshots durably in the session JSONL and broadcast
`experiment_board_changed` daemon events. Only the coordinator conversation
(depth 0) may mutate the board; child sessions may read it via `get()`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _normalize_sequence(value: Any, name: str) -> list[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be a sequence.")
    return list(value)


def _normalize_primary_metric(value: Any) -> str | dict[str, Any]:
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError("primary_metric must be a str or mapping.")


def _normalize_source(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError("source must be a mapping.")


async def write(
    objective: str | Mapping[str, Any],
    *,
    entries: Sequence[Any] | None = None,
    baseline: str | None = None,
    primary_metric: str | Mapping[str, Any] | None = None,
    source: Mapping[str, Any] | None = None,
    decisions: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Atomically write the full declarative experiment board.

    Accepts either ``write(objective, *, entries=..., baseline=..., primary_metric=...,
    source=..., decisions=...)`` or a single mapping ``write({...})`` describing the
    board fields.
    """
    from . import host_request

    if isinstance(objective, Mapping):
        payload: dict[str, Any] = dict(objective)
        payload.setdefault("op", "write")
    elif isinstance(objective, str):
        payload = {"op": "write", "objective": objective}
    else:
        raise TypeError(f"objective must be a str or mapping, got {type(objective).__name__}")

    if entries is not None:
        payload["entries"] = _normalize_sequence(entries, "entries")
    if baseline is not None:
        if not isinstance(baseline, str):
            raise TypeError(f"baseline must be a str, got {type(baseline).__name__}")
        payload["baseline"] = baseline
    if primary_metric is not None:
        payload["primary_metric"] = _normalize_primary_metric(primary_metric)
    if source is not None:
        payload["source"] = _normalize_source(source)
    if decisions is not None:
        payload["decisions"] = _normalize_sequence(decisions, "decisions")

    return await host_request("experiment_board_write", payload)


async def get() -> dict[str, Any] | None:
    """Return the current session experiment board, or None if no board is active."""
    from . import host_request

    return await host_request("experiment_board_get", {})


async def clear() -> None:
    """Clear the active session experiment board."""
    from . import host_request

    return await host_request("experiment_board_clear", {})


class _RLMExperimentsNamespace:
    """Native durable declarative experiment board namespace exposed as `rlm.experiments`."""

    async def write(
        self,
        objective: str | Mapping[str, Any],
        *,
        entries: Sequence[Any] | None = None,
        baseline: str | None = None,
        primary_metric: str | Mapping[str, Any] | None = None,
        source: Mapping[str, Any] | None = None,
        decisions: Sequence[Any] | None = None,
    ) -> dict[str, Any]:
        return await write(
            objective,
            entries=entries,
            baseline=baseline,
            primary_metric=primary_metric,
            source=source,
            decisions=decisions,
        )

    async def get(self) -> dict[str, Any] | None:
        return await get()

    async def clear(self) -> None:
        return await clear()


experiments = _RLMExperimentsNamespace()
