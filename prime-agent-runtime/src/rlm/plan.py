"""Native durable session plan API (`rlm.plan`).

Backed by the Prime Agent host's `plan_write`, `plan_get`, and `plan_clear`
host requests, which persist plan snapshots durably in the session JSONL and
broadcast `plan_changed` daemon events. Only the coordinator conversation
(depth 0) may mutate the plan; child sessions may read it via `show()`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be True or False.")
    return value


_Workers = Sequence[Mapping[str, Any]]


async def _commit(payload: dict[str, Any], workers: _Workers | None) -> dict[str, Any]:
    # Only an explicit assignment on a fresh mutation can start a worker. Never
    # execute a saved, human-edited or replayed plan or send its text as a job.
    from . import _DEFAULT_ADMISSIONS, _admit_batch, _prepare_batch, host_request

    batch = _prepare_batch(workers, _DEFAULT_ADMISSIONS) if workers is not None else None
    if batch is not None:
        for index, spec in enumerate(batch):
            if spec.get("kind") != "decision" and not spec["prompt"].strip():
                raise ValueError(f"workers[{index}] prompt must describe a task")
    snapshot = await host_request("plan_write", payload)
    if batch is None:
        return snapshot
    # A rejected plan admits nothing. Host refusals after commit have exactly
    # spawn_many semantics: keep accepted children and recover via list_subagents.
    handles = await _admit_batch(batch, _DEFAULT_ADMISSIONS)
    return {**snapshot, "workers": handles}


async def write(steps: Sequence[Any], *, workers: _Workers | None = None) -> dict[str, Any]:
    """Write the plan, then launch ready scopes and return their handles in `workers`.

    The optional list uses spawn_many specs. Prompts and handles stay out of
    the roadmap. Admission is not completion; collect and verify the results.
    """
    return await _commit({"op": "write", "items": list(steps)}, workers)


sync = write


async def set(steps: Sequence[Any], replace: bool = False) -> dict[str, Any]:
    """Set the whole ordered plan (requires `replace=True` when an active plan exists)."""
    _validate_bool(replace, "replace")
    from . import host_request

    payload: dict[str, Any] = {"op": "set", "items": list(steps)}
    if replace:
        payload["replace"] = True
    return await host_request("plan_write", payload)


async def advance(step: int | None = None) -> dict[str, Any]:
    """Complete a step and start the next pending step after it."""
    from . import host_request

    payload: dict[str, Any] = {"op": "advance"}
    if step is not None:
        payload["steps"] = [step]
    return await host_request("plan_write", payload)


async def done(*steps: int, start_next: bool = False) -> dict[str, Any]:
    """Mark the given 1-based steps completed; optionally start the next pending step."""
    _validate_bool(start_next, "start_next")
    from . import host_request

    payload: dict[str, Any] = {"op": "done", "steps": list(steps)}
    if start_next:
        payload["startNext"] = True
    return await host_request("plan_write", payload)


async def start(*steps: int, complete_previous: bool = False, workers: _Workers | None = None) -> dict[str, Any]:
    """Mark 1-based step(s) in_progress without demoting other active steps."""
    _validate_bool(complete_previous, "complete_previous")
    payload: dict[str, Any] = {"op": "start", "steps": list(steps)}
    if complete_previous:
        payload["completePrevious"] = True
    return await _commit(payload, workers)


async def move_to(step: int) -> dict[str, Any]:
    """Mark any current in_progress steps completed and start the 1-based `step`."""
    from . import host_request

    return await host_request("plan_write", {"op": "move_to", "steps": [step]})


async def skip(*steps: int, reason: str | None = None) -> dict[str, Any]:
    """Mark 1-based pending or in_progress step(s) skipped, with an optional note."""
    from . import host_request

    payload: dict[str, Any] = {"op": "skip", "steps": list(steps)}
    if reason is not None:
        payload["reason"] = reason
    return await host_request("plan_write", payload)


async def _add_steps(payload: dict[str, Any], *, start: bool, workers: _Workers | None) -> dict[str, Any]:
    _validate_bool(start, "start")
    if start or workers is not None:
        payload["start"] = True
    return await _commit(payload, workers)


async def append(*steps: Any, start: bool = False, workers: _Workers | None = None) -> dict[str, Any]:
    """Append steps, optionally starting all new non-terminal steps."""
    return await _add_steps({"op": "append", "items": list(steps)}, start=start, workers=workers)


async def insert(step: int, *steps: Any, start: bool = False, workers: _Workers | None = None) -> dict[str, Any]:
    """Insert before a 1-based position, optionally starting all new non-terminal steps."""
    return await _add_steps({"op": "insert", "steps": [step], "items": list(steps)}, start=start, workers=workers)


async def insert_next(*steps: Any, start: bool = False, workers: _Workers | None = None) -> dict[str, Any]:
    """Insert before the first pending step, or append if none are pending.

    Set `start=True` to start all new non-terminal steps.
    """
    return await _add_steps({"op": "insert_next", "items": list(steps)}, start=start, workers=workers)


async def edit(
    step: int,
    content: str,
    *,
    title: str | None = None,
    active_form: str | None = None,
    note: str | None = None,
) -> dict[str, Any]:
    """Replace a 1-based step's content and any supplied title, active_form or note, keeping its status."""
    from . import host_request

    payload: dict[str, Any] = {"op": "edit", "steps": [step], "content": content}
    if title is not None:
        payload["title"] = title
    if active_form is not None:
        payload["activeForm"] = active_form
    if note is not None:
        payload["note"] = note
    return await host_request("plan_write", payload)


async def remove(*steps: int) -> dict[str, Any]:
    """Remove 1-based pending or skipped steps."""
    from . import host_request

    return await host_request("plan_write", {"op": "remove", "steps": list(steps)})


async def show() -> dict[str, Any] | None:
    """Return the current session plan, or None if no plan is active."""
    from . import host_request

    return await host_request("plan_get", {})


async def clear() -> None:
    """Clear the active session plan."""
    from . import host_request

    return await host_request("plan_clear", {})


class _RLMPlanNamespace:
    """Native durable session plan namespace exposed as `rlm.plan`."""

    async def write(self, steps: Sequence[Any], *, workers: _Workers | None = None) -> dict[str, Any]:
        return await write(steps, workers=workers)

    async def sync(self, steps: Sequence[Any]) -> dict[str, Any]:
        return await write(steps)

    async def set(self, steps: Sequence[Any], replace: bool = False) -> dict[str, Any]:
        return await set(steps, replace=replace)

    async def advance(self, step: int | None = None) -> dict[str, Any]:
        return await advance(step)

    async def done(self, *steps: int, start_next: bool = False) -> dict[str, Any]:
        return await done(*steps, start_next=start_next)

    async def start(self, *steps: int, complete_previous: bool = False, workers: _Workers | None = None) -> dict[str, Any]:
        return await start(*steps, complete_previous=complete_previous, workers=workers)

    async def move_to(self, step: int) -> dict[str, Any]:
        return await move_to(step)

    async def skip(self, *steps: int, reason: str | None = None) -> dict[str, Any]:
        return await skip(*steps, reason=reason)

    async def append(self, *steps: Any, start: bool = False, workers: _Workers | None = None) -> dict[str, Any]:
        return await append(*steps, start=start, workers=workers)

    async def insert(self, step: int, *steps: Any, start: bool = False, workers: _Workers | None = None) -> dict[str, Any]:
        return await insert(step, *steps, start=start, workers=workers)

    async def insert_next(self, *steps: Any, start: bool = False, workers: _Workers | None = None) -> dict[str, Any]:
        return await insert_next(*steps, start=start, workers=workers)

    async def edit(
        self,
        step: int,
        content: str,
        *,
        title: str | None = None,
        active_form: str | None = None,
        note: str | None = None,
    ) -> dict[str, Any]:
        return await edit(step, content, title=title, active_form=active_form, note=note)

    async def remove(self, *steps: int) -> dict[str, Any]:
        return await remove(*steps)

    async def show(self) -> dict[str, Any] | None:
        return await show()

    async def clear(self) -> None:
        return await clear()


plan = _RLMPlanNamespace()
