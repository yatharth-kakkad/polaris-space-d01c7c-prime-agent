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

    Accepts ``write(objective, *, entries=..., baseline=..., primary_metric=...,
    source=..., decisions=...)`` or a single mapping ``write({...})``.

    Expected dict keys:
    - ``entries``: list of ``{id, label?, parent?, status?, metrics?, files?, worktree?, note?}``
      where ``status`` is one of ``running|done|kept|pruned|deferred|failed`` (default ``running``).
    - ``primary_metric``: metric key string or ``{key, higher_is_better?, direction?, unit?}``.
    - ``source``: ``{path, id_field?, label_field?, status_field?, metrics?}`` projected from JSON/JSONL/CSV.
    - ``decisions``: list of ``{choice, why?, at?}``.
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


async def update(
    entry_id: str,
    *,
    status: str | None = None,
    note: str | None = None,
    metrics: Mapping[str, Any] | None = None,
    label: str | None = None,
    parent: str | None = None,
    files: Sequence[str] | None = None,
    worktree: str | None = None,
) -> dict[str, Any]:
    """Incrementally update an existing entry or upsert a new entry by ``entry_id``.

    Valid ``status`` values: ``running|done|kept|pruned|deferred|failed``.
    ``metrics`` merges into existing keys (a ``None`` value removes that key).
    New entries default to ``status="running"`` and ``label=entry_id``.
    """
    from . import host_request

    if not isinstance(entry_id, str):
        raise TypeError(f"entry_id must be a str, got {type(entry_id).__name__}")
    payload: dict[str, Any] = {"entry_id": entry_id}

    if status is not None:
        if not isinstance(status, str):
            raise TypeError(f"status must be a str, got {type(status).__name__}")
        payload["status"] = status
    if note is not None:
        if not isinstance(note, str):
            raise TypeError(f"note must be a str, got {type(note).__name__}")
        payload["note"] = note
    if metrics is not None:
        if not isinstance(metrics, Mapping):
            raise TypeError(f"metrics must be a mapping, got {type(metrics).__name__}")
        payload["metrics"] = dict(metrics)
    if label is not None:
        if not isinstance(label, str):
            raise TypeError(f"label must be a str, got {type(label).__name__}")
        payload["label"] = label
    if parent is not None:
        if not isinstance(parent, str):
            raise TypeError(f"parent must be a str, got {type(parent).__name__}")
        payload["parent"] = parent
    if files is not None:
        payload["files"] = _normalize_sequence(files, "files")
    if worktree is not None:
        if not isinstance(worktree, str):
            raise TypeError(f"worktree must be a str, got {type(worktree).__name__}")
        payload["worktree"] = worktree

    return await host_request("experiment_board_write", payload)


async def get() -> dict[str, Any] | None:
    """Return the active experiment board (keys: ``objective``, ``entries``, ``baseline``, ``primary_metric``/``primaryMetric``, ``source``, ``decisions``, ``counts``), or ``None`` if inactive."""
    from . import host_request

    return await host_request("experiment_board_get", {})


async def clear() -> None:
    """Clear the active experiment board (coordinator-only; persists a clear tombstone)."""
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
        """Atomically write the full experiment board (keys: ``entries``, ``primary_metric``, ``source``, ``decisions``; ``status`` in ``running|done|kept|pruned|deferred|failed``)."""
        return await write(
            objective,
            entries=entries,
            baseline=baseline,
            primary_metric=primary_metric,
            source=source,
            decisions=decisions,
        )

    async def update(
        self,
        entry_id: str,
        *,
        status: str | None = None,
        note: str | None = None,
        metrics: Mapping[str, Any] | None = None,
        label: str | None = None,
        parent: str | None = None,
        files: Sequence[str] | None = None,
        worktree: str | None = None,
    ) -> dict[str, Any]:
        """Update or upsert one entry by ``entry_id`` (``status`` in ``running|done|kept|pruned|deferred|failed``; ``metrics`` merges keys and ``None`` deletes a key)."""
        return await update(
            entry_id,
            status=status,
            note=note,
            metrics=metrics,
            label=label,
            parent=parent,
            files=files,
            worktree=worktree,
        )

    async def get(self) -> dict[str, Any] | None:
        """Return the active experiment board (``entries``, ``primary_metric``, ``source``, ``decisions``), or ``None``."""
        return await get()

    async def clear(self) -> None:
        """Clear the active experiment board (coordinator-only)."""
        return await clear()


experiments = _RLMExperimentsNamespace()
