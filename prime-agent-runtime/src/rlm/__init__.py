"""Tiny rlm-compatible kernel shim for Prime Agent."""

from __future__ import annotations

import asyncio
import sys
import types
from collections.abc import Mapping, Sequence
from contextlib import AsyncExitStack, nullcontext
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from .bash import (
    BashHandle,
    BashResult,
    BashSnapshot,
    _set_completion_notices_wired,
    bash,
    bash_watchdog,
    persistent_shells,
)
from .factory import (
    FACTORY_HELP,
    FactoryEmitError,
    emit_factory_outputs,
    factory_inputs,
    graph_factory,
    resume_factory,
    run_factory,
    status_factory,
    stop_factory,
    watch_factory,
)
from .board import board
from .plan import plan
from .query import map_queries, query
from .sandbox import Sandbox as _Sandbox, _cleanup_spawn, _create_for_spawn, sandbox
from .verify import verify
from .skills import skills
from .harness import HarnessEntry, HarnessScope, HarnessState, RefinementEvent, get_harness_state
from .user_question import ask, ask_question

_NOT_CALLABLE_MESSAGE = "'rlm' is not callable; spawn a child with: handle = await rlm.spawn('sub-task', name='worker')"
_RENAMED_RUN_MESSAGE = "rlm.run was renamed; spawn a child with: handle = await rlm.spawn('sub-task', name='worker')"


@dataclass(frozen=True)
class RLMSpawnHandle:
    rlm_child_id: str
    name: str
    session_dir: Path
    model: str
    sandbox_id: str | None = None
    sandbox_dir: str | None = None


@dataclass(frozen=True)
class RLMCreateSessionHandle:
    active_session_id: str
    session_id: str
    name: str
    session_file: Path
    model: str


@dataclass(frozen=True)
class RLMModel:
    provider: str
    id: str
    name: str
    selector: str


@dataclass(frozen=True)
class RLMSubagentActivity:
    kind: str
    tool_name: str | None = None


@dataclass(frozen=True)
class RLMSubagent:
    """One direct child row: `status` is `running` | `completed` | `error` |
    `cancelled` (a cancelled child keeps its status verbatim in the
    registry row, the TS-era semantics)."""

    rlm_child_id: str
    active_session_id: str | None
    session_id: str | None
    session_name: str
    session_dir: Path
    status: str
    activity: RLMSubagentActivity | None = None
    tool_use_count: int | None = None
    duration_ms: int | None = None
    answer_preview: str | None = None
    replied_since_task: bool | None = None
    progress_note: str | None = None
    label: str | None = None
    last_activity_at: float | None = None
    activity_stale_ms: float | None = None

    @property
    def name(self) -> str:
        return self.session_name


@dataclass(frozen=True)
class RLMProgressNoteResult:
    accepted: bool
    retry_after_ms: int | None = None


@dataclass(frozen=True)
class RLMMessage:
    """One message of this session's transcript, from `rlm.session.messages()`.

    `index` is the message's position among the messages the same `role` filter
    keeps. `raw` is the stored message (tool calls, thinking, tool-result details).
    """

    index: int
    id: str
    role: str
    text: str
    timestamp: int | None
    raw: dict[str, Any]


@dataclass(frozen=True)
class RLMChildResult:
    """Terminal or in-progress state of one direct child, from `collect()`.

    `answer_text` is the child's full final answer (the settle-binding
    lane, host-bounded); `answer_preview` is the compact roster preview.
    `factory_task_busy` reports factory-only background work separately from
    turn settlement: `None` means the activity was not observed.

    The telemetry fields (`tool_uses`, `duration_ms`, `input_tokens`,
    `output_tokens`, `cost_usd`, `board_posts`) are per-child usage and
    contribution signals for credit assignment and idle-worker pruning;
    each is `None` until the host observed it.
    """

    rlm_child_id: str
    session_name: str | None
    session_dir: Path | None
    status: str
    settled: bool
    answer_preview: str | None
    answer_text: str | None = None
    error: str | None = None
    duration_ms: int | None = None
    tool_uses: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
    board_posts: int | None = None
    replied_since_task: bool | None = None
    factory_task_busy: bool | None = None

    @property
    def name(self) -> str | None:
        return self.session_name

    @property
    def answer(self) -> str | None:
        """The settled answer, never a truncated roster preview."""
        return self.answer_text


@dataclass(frozen=True)
class RLMInboxMessage:
    """One machine-generated notice waiting in the session inbox.

    `inbox_class` is `bash-done`, `bash-stalled`, `factory-progress`, `agent-message`,
    `child-exited`, `child-failed`, or `heartbeat`; `arrived_at_ms` is
    the epoch-ms arrival time; `sender` is the agent name of an agent
    message (None for the other classes); `key` is the other classes'
    own key: the command of a bash completion, the run id of a factory
    milestone, the cell id of a background cell completion, the child's
    session name of a child lifecycle notice, or the job id of a
    heartbeat fire; `meta` carries the notice's metadata
    (pid/command/exitCode/exitClass, with exitClass `success`,
    `failure`, or `stopped` after an explicit kill; the run's fields,
    the message id, sender and family relationship, the child's status
    and ids, or the fired heartbeat's job fields).
    """

    id: str
    inbox_class: str
    arrived_at_ms: int
    sender: str | None
    key: str | None
    text: str
    meta: dict[str, Any]


@dataclass(frozen=True)
class RLMInboxCount:
    """The inbox snapshot `count()` returns: the waiting count, the oldest
    arrival time, and the per-class breakdown."""

    count: int
    oldest_arrived_at_ms: int | None
    classes: dict[str, int]


def _spawn_handle_from_payload(payload: Any) -> RLMSpawnHandle:
    if not isinstance(payload, dict):
        raise RuntimeError("rlm.spawn returned an invalid spawn handle")
    child_id = payload.get("rlm_child_id")
    name = payload.get("name")
    session_dir = payload.get("session_dir")
    model = payload.get("model")
    if not all(isinstance(value, str) and value for value in (child_id, name, session_dir, model)):
        raise RuntimeError("rlm.spawn returned an invalid spawn handle")
    return RLMSpawnHandle(
        rlm_child_id=child_id,
        name=name,
        session_dir=Path(session_dir),
        model=model,
    )


def _create_session_handle_from_payload(payload: Any) -> RLMCreateSessionHandle:
    if not isinstance(payload, dict):
        raise RuntimeError("rlm.create_session returned an invalid payload")
    active_session_id = payload.get("active_session_id")
    session_id = payload.get("session_id")
    name = payload.get("name")
    session_file = payload.get("session_file")
    model = payload.get("model")
    if not all(isinstance(value, str) and value for value in (active_session_id, session_id, name, session_file, model)):
        raise RuntimeError("rlm.create_session returned an invalid payload structure")
    return RLMCreateSessionHandle(
        active_session_id=active_session_id,
        session_id=session_id,
        name=name,
        session_file=Path(session_file),
        model=model,
    )


class _SpawnRefused(RuntimeError):
    """A negative admission reply, not a transport failure or invalid handle."""


def _parse_host_reply(request_type: str, reply: dict[str, Any]) -> dict[str, Any]:
    status = reply.get("status")
    if status == "ok":
        return reply["result"]
    if status == "error":
        error = reply.get("error")
        # The supervisor may have admitted the child before the host lost its reply.
        if (request_type == "rlm.run" and reply.get("admitted") is False
                and isinstance(error, str) and error.strip() and "result" not in reply):
            raise _SpawnRefused(error)
        raise RuntimeError(str(error or f"host request {request_type} failed"))
    raise RuntimeError(f"host request {request_type} returned unexpected status: {status!r}")


async def host_request(request_type: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Send a typed request to the Prime Agent host and await its reply.

    This is the kernel side of the generic host bridge: Python skills call
    ``await host_request("<type>", {...})`` and the TypeScript host dispatches
    on the type. Raises RuntimeError when the host reports an error or when no
    handler for the type is registered in this session.
    """
    if not isinstance(request_type, str) or not request_type:
        raise TypeError("request_type must be a non-empty str")
    if payload is not None and not isinstance(payload, dict):
        raise TypeError(f"payload must be a dict or None, got {type(payload).__name__}")
    from . import repl

    # request_type goes last so a payload "type" key cannot reroute the request.
    reply = await repl.host_request({**(payload or {}), "type": request_type})
    return _parse_host_reply(request_type, reply)


def host_request_sync(request_type: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """``host_request`` for synchronous callers (harness writes): blocks the
    calling thread until the host replies. Raises RuntimeError when the host
    reports an error or no host is serving."""
    from . import repl

    reply = repl.host_request_sync({**(payload or {}), "type": request_type})
    return _parse_host_reply(request_type, reply)


def emit(data: dict[str, Any]) -> None:
    """Ship one display event (dict of MIME type -> JSON payload) to the host."""
    from . import repl

    repl.emit(data)


async def end_turn() -> dict[str, Any]:
    """Hand back control without submitting an answer. Cell output stays tool output.

    The host marks the calling cell (a task the cell started counts as that
    cell, also when another cell runs beside it), the cell's tool result
    confirms the turn ended, and no further assistant response is streamed
    for the run. A call from a backgrounded cell, or after the calling cell
    finished, raises: its turn already returned. Other tool calls in the
    same message still execute first; the turn ends when the batch's
    end-turn call finishes Ok (one is enough). The turn returns to the user
    while background work keeps running: the remaining jobs keep running
    and their completion notices collect the results. Raises where the host
    does not support the call (a foreign harness): it never silently no-ops.
    """
    from . import repl

    return await host_request("rlm.end_turn", {"cell": repl.current_cell_id()})


def _validate_spawn_model(model: str | None, kind: str | None) -> None:
    if model is None:
        return
    if kind == "decision":
        raise ValueError("The decision child's model comes from the decisionModel setting. Omit model.")
    raise ValueError(
        "Child model is managed by the session. Omit model; choose a fixed model, Inherit, or Auto in Model settings."
    )


def _is_complete_title(name: str) -> bool:
    """Match the host's structural title check without applying a length budget."""
    name = name.strip()
    if not any(char.isalnum() for char in name) or "..." in name or "…" in name:
        return False

    brackets: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    double_quote = False
    backtick = False
    smart_quote = False
    for char in name:
        if char in "([{":
            brackets.append(char)
        elif char in pairs:
            if not brackets or brackets.pop() != pairs[char]:
                return False
        if char == '"':
            double_quote = not double_quote
        elif char == "`":
            backtick = not backtick
        elif char == "“":
            if smart_quote:
                return False
            smart_quote = True
        elif char == "”":
            if not smart_quote:
                return False
            smart_quote = False
    if brackets or double_quote or backtick or smart_quote:
        return False

    end = name
    while True:
        before = end
        end = end.rstrip(')]}"`”!?').rstrip()
        if end.endswith(".."):
            return False
        if end.endswith("."):
            end = end[:-1].rstrip()
        if end == before:
            break
    if not end or end[-1] in "&/\\|=-–—:;,":
        return False
    if end[-1] in "+#<>*^~":
        stem = end.rstrip("+#<>*^~")
        if not stem or stem[-1].isspace():
            return False

    word = end.split()[-1].lstrip('([{"`“')
    if word.isascii() and word.lower() in {"and", "or", "but", "of", "to", "for", "with", "from"}:
        return len(name.split()) == 1 and word.isupper()
    return True


def _validate_agent_name(
    name: str,
    *,
    operation: str,
    max_chars: int,
    max_words: int,
    label: str = "name",
    index: int | None = None,
) -> None:
    prefix = f"specs[{index}] " if index is not None else ""
    if not isinstance(name, str) or not name.strip():
        raise TypeError(f"{prefix}{operation} name must be a non-empty str")
    if len(name.strip()) > max_chars:
        raise RuntimeError(
            f"{prefix}{operation} name must be at most {max_chars} characters; "
            "compose a shorter complete name"
        )
    if len(name.split()) > max_words:
        raise ValueError(
            f"{prefix}{operation} {label} must be 1–{max_words} words (whitespace-delimited); "
            "compose a shorter complete name"
        )
    if not _is_complete_title(name):
        raise ValueError(
            f"{prefix}{operation} name must be complete: balance brackets and quotes, and avoid "
            "punctuation-only text, dangling connectors or operators, and ellipses; compose a shorter "
            "complete name without cutting words"
        )
    if name.strip().lower() in {"all", "broadcast"}:
        raise ValueError(f"{prefix}{operation} name is reserved for broadcast; choose another name")


def _validate_subagent_name(name: str, *, operation: str, index: int | None = None) -> None:
    _validate_agent_name(
        name, operation=operation, max_chars=64, max_words=2, label="subagent name", index=index
    )


def _sandbox_source(cwd: str | None) -> str:
    # Capture the caller's cwd before another cell can change it. Leave strict
    # resolution (including symlinks and ..) to the snapshot worker.
    return str(Path(cwd or ".").expanduser().absolute())


async def spawn(
    prompt: str,
    *,
    name: str,
    model: str | None = None,
    thinking: str | None = None,
    cwd: str | None = None,
    kind: str | None = None,
    isolate: bool = False,
) -> RLMSpawnHandle:
    """Spawn a recursive Prime Agent child and return once its task is admitted.

    ``name`` is required, must be complete, contain 1–2 whitespace-delimited
    words and be at most 64 characters after trimming, and be unique among siblings.
    Omit ``model``. The host uses session settings; ``handle.model`` reports its selection.
    ``thinking`` defaults to the parent level, subject to the selected model's support.
    ``cwd`` starts the child in that directory (relative to the session cwd); defaults
    to the session cwd.
    ``isolate=True`` uses a temporary Git worktree or a directory copy. It isolates
    edits, not untrusted code. Inspect and apply eligible changes with
    ``rlm.sandbox.diff(handle)`` and ``rlm.sandbox.apply(handle)``.
    ``kind`` selects a dedicated child kind; ``"decision"`` spawns the Decision API
    child (the model comes from the ``decisionModel`` setting).
    """
    _validate_spawn_model(model, kind)
    if not isinstance(isolate, bool):
        raise TypeError("isolate must be a bool")
    if not isinstance(prompt, str):
        raise TypeError(f"prompt must be str, got {type(prompt).__name__}")
    _validate_subagent_name(name, operation="rlm.spawn")
    sb = await _create_for_spawn(_sandbox_source(cwd), label=name) if isolate else None
    try:
        return await _admit_spawn(
            sb, prompt, name=name, thinking=thinking, cwd=cwd, kind=kind,
        )
    except _SpawnRefused:
        if sb is not None:
            await _cleanup_spawn(sb)
        raise


async def _admit_spawn(
    sb: _Sandbox | None, prompt: str, *, cwd: str | None = None, **kwargs: Any,
) -> RLMSpawnHandle:
    if sb is None:
        return await _spawn(prompt, cwd=cwd, **kwargs)
    # Interrupts and lost or malformed replies can follow admission. Keep the
    # named workspace in sandbox.list() unless the host explicitly refused it.
    handle = await _spawn(prompt, cwd=sb.sandbox_dir, **kwargs)
    sandbox.attach_child(handle.rlm_child_id, sb.sandbox_id)
    return replace(handle, sandbox_id=sb.sandbox_id, sandbox_dir=sb.sandbox_dir)


async def _spawn(
    prompt: str,
    *,
    name: str,
    model: str | None = None,
    thinking: str | None = None,
    cwd: str | None = None,
    factory: dict[str, str] | None = None,
    factory_admission: str | None = None,
    factory_contract: dict[str, Any] | None = None,
    kind: str | None = None,
) -> RLMSpawnHandle:
    """``spawn`` plus the factory executor's run tag (``{runId, specId,
    stateId}``), which the host records on the child's ledger spawn edge,
    and the state's output contract, which the child's ``factory.emit``
    checks against."""
    if not isinstance(prompt, str):
        raise TypeError(f"prompt must be str, got {type(prompt).__name__}")
    kwargs: dict[str, Any] = {"name": name}
    if model is not None:
        kwargs["model"] = model
    if thinking is not None:
        kwargs["thinking"] = thinking
    if cwd is not None:
        kwargs["cwd"] = cwd
    if factory is not None:
        kwargs["factory"] = factory
    if factory_contract is not None:
        kwargs["factoryContract"] = factory_contract
    if kind is not None:
        kwargs["kind"] = kind
    # Wire type stays "rlm.run" so kernels and hosts of different versions stay compatible.
    payload = {"prompt": prompt, "kwargs": kwargs}
    if factory_admission is not None:
        payload["factoryAdmission"] = factory_admission
    return _spawn_handle_from_payload(await host_request("rlm.run", payload))


# The spawn kwargs `spawn_many` specs accept (everything `spawn` takes).
_SPAWN_MANY_KWARGS = frozenset(
    {
        "prompt",
        "name",
        "model",
        "thinking",
        "cwd",
        "kind",
        "isolate",
    }
)

def _validate_spawn_spec(index: int, spec: Mapping[str, Any]) -> None:
    """Preflight one ``spawn_many`` spec's optional kwargs.

    Reject malformed fields and model overrides before admitting any child.
    """
    for kwarg in ("model", "thinking", "cwd", "kind"):
        value = spec.get(kwarg)
        if value is not None and not isinstance(value, str):
            raise TypeError(f"specs[{index}] {kwarg} must be a str")
    if not isinstance(spec.get("isolate", False), bool):
        raise TypeError(f"specs[{index}] isolate must be a bool")
    _validate_spawn_model(spec.get("model"), spec.get("kind"))


_DEFAULT_ADMISSIONS = 8


async def spawn_many(
    specs: Sequence[Mapping[str, Any]],
    *,
    max_concurrency: int = _DEFAULT_ADMISSIONS,
) -> list[RLMSpawnHandle]:
    """Spawn a fan-out of children from ``specs`` and await every admission.

    Each spec is a mapping with the required ``prompt`` and ``name`` plus
    optional ``thinking``, ``cwd``, ``kind`` or ``isolate``.
    Omit ``model`` in every spec: the host selects each child's model.
    Each spec's shape, name completeness, 1–2-word and 64-character limits,
    and batch name uniqueness are validated before the first spawn runs; remaining
    checks — thinking levels and live sibling collisions —
    are validated by the host and surface from the individual ``spawn`` calls. At most
    ``max_concurrency`` spawns are in flight at once, the returned handles
    keep input order. On failure, pending admissions are cancelled. Already
    admitted children may still run; recover them with ``list_subagents()``.
    If a host wait was interrupted, check ``sandbox.list()`` for its workspace.
    """
    return await _admit_batch(_prepare_batch(specs, max_concurrency), max_concurrency)


def _prepare_batch(specs: Sequence[Mapping[str, Any]], max_concurrency: int) -> list[dict[str, Any]]:
    """Validate the whole batch and freeze sources before any side effect."""
    if isinstance(specs, (str, bytes)) or not isinstance(specs, Sequence):
        raise TypeError(f"specs must be a sequence of mappings, got {type(specs).__name__}")
    if (
        not isinstance(max_concurrency, int)
        or isinstance(max_concurrency, bool)
        or max_concurrency < 1
    ):
        raise TypeError("max_concurrency must be an int of at least 1")
    if not specs:
        raise ValueError("specs must not be empty")
    names: set[str] = set()
    batch: list[dict[str, Any]] = []
    for index, spec in enumerate(specs):
        if not isinstance(spec, Mapping):
            raise TypeError(f"specs[{index}] must be a mapping, got {type(spec).__name__}")
        spec = dict(spec)
        batch.append(spec)
        unknown = set(spec) - _SPAWN_MANY_KWARGS
        if unknown:
            raise TypeError(f"specs[{index}] has unknown spawn kwargs: {sorted(unknown)}")
        if not isinstance(spec.get("prompt"), str):
            raise TypeError(f"specs[{index}] prompt must be str")
        if not isinstance(spec.get("name"), str) or not spec["name"].strip():
            raise TypeError(f"specs[{index}] name must be a non-empty str")
        name = spec["name"].strip()
        _validate_spawn_spec(index, spec)
        if name in names:
            raise ValueError(
                f"specs[{index}] duplicates the spawn name {name!r}; names must be unique within the batch"
            )
        names.add(name)
    for index, spec in enumerate(batch):
        _validate_subagent_name(spec["name"], operation="rlm.spawn", index=index)
        if spec.get("isolate"):
            spec["cwd"] = _sandbox_source(spec.get("cwd"))
    return batch


async def _admit_batch(batch: list[dict[str, Any]], max_concurrency: int) -> list[RLMSpawnHandle]:
    semaphore = asyncio.Semaphore(max_concurrency)
    preparation = asyncio.Lock()
    unadmitted: list[_Sandbox] = []
    failed = False

    async def spawn_one(spec: dict[str, Any]) -> RLMSpawnHandle:
        nonlocal failed
        isolate = spec.pop("isolate", False)
        sb = None
        # Only one snapshot can run, so queue it before taking a slot. Other
        # admissions can pass waiting copies. A serial batch stays FIFO.
        gate = preparation if isolate and max_concurrency > 1 else nullcontext()
        try:
            async with AsyncExitStack() as slot:
                async with gate:
                    await slot.enter_async_context(semaphore)
                    if failed:
                        raise RuntimeError("spawn_many stopped: an earlier spawn failed")
                    if isolate:
                        sb = await _create_for_spawn(spec["cwd"], label=spec["name"])
                        if failed:
                            unadmitted.append(sb)
                            raise RuntimeError("spawn_many stopped: an earlier spawn failed")
                return await _admit_spawn(sb, **spec)
        except BaseException as error:
            failed = True
            if sb is not None and isinstance(error, _SpawnRefused):
                unadmitted.append(sb)
            raise

    tasks = [asyncio.ensure_future(spawn_one(spec)) for spec in batch]
    try:
        # gather keeps the input order and raises the first failure; the
        # spawns already admitted keep running as ordinary children.
        return list(await asyncio.gather(*tasks))
    except BaseException:
        # The first failure stops the batch: every remaining task —
        # semaphore waiters included — is cancelled and awaited, so a
        # failed spawn never leaves later coroutines admitting more
        # `rlm.run` requests without returned handles.
        failed = True
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        # Stop new admissions before waiting for disk work on the snapshot worker.
        for sb in unadmitted:
            await _cleanup_spawn(sb)
        raise


def _model_from_payload(payload: Any) -> RLMModel:
    if not isinstance(payload, dict):
        raise RuntimeError("rlm.find_models returned an invalid model entry")
    provider = payload.get("provider")
    model_id = payload.get("id")
    name = payload.get("name")
    selector = payload.get("selector")
    if not all(isinstance(value, str) and value for value in (provider, model_id, name, selector)):
        raise RuntimeError("rlm.find_models returned an invalid model entry")
    return RLMModel(provider=provider, id=model_id, name=name, selector=selector)


async def create_session(
    prompt: str,
    name: str | None = None,
    model: str | None = None,
    thinking: str | None = None,
    cwd: str | None = None,
) -> RLMCreateSessionHandle:
    """Create and prompt a resident depth-0 daemon session.

    Only daemon-backed depth-0 sessions support this operation. The optional
    arguments set the session name, model, thinking level, and working directory.
    """
    if not isinstance(prompt, str):
        raise TypeError(f"prompt must be str, got {type(prompt).__name__}")
    kwargs: dict[str, Any] = {}
    if name is not None:
        _validate_agent_name(name, operation="rlm.create_session", max_chars=36, max_words=3)
        kwargs["name"] = name
    if model is not None:
        kwargs["model"] = model
    if thinking is not None:
        kwargs["thinking"] = thinking
    if cwd is not None:
        kwargs["cwd"] = cwd
    payload = await host_request("rlm.create_session", {"prompt": prompt, "kwargs": kwargs})
    return _create_session_handle_from_payload(payload)


async def find_models(query: str = "", limit: int = 8) -> list[RLMModel]:
    """Search a bounded list of models backed by active user credentials."""
    if not isinstance(query, str):
        raise TypeError(f"query must be str, got {type(query).__name__}")
    if not isinstance(limit, int):
        raise TypeError(f"limit must be int, got {type(limit).__name__}")
    payload = await host_request("rlm.find_models", {"query": query, "limit": limit})
    models = payload.get("models")
    if not isinstance(models, list):
        raise RuntimeError("rlm.find_models returned an invalid models list")
    return [_model_from_payload(model) for model in models]


def _optional_str_field(payload: dict[str, Any], field: str, operation: str) -> str | None:
    value = payload.get(field)
    if value is None:
        return None
    if not isinstance(value, str):
        raise RuntimeError(f"{operation} entry has invalid {field}")
    return value


def _optional_int_field(payload: dict[str, Any], field: str, operation: str) -> int | None:
    value = payload.get(field)
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool):
        raise RuntimeError(f"{operation} entry has invalid {field}")
    return value


def _optional_bool_field(payload: dict[str, Any], field: str, operation: str) -> bool | None:
    value = payload.get(field)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise RuntimeError(f"{operation} entry has invalid {field}")
    return value


def _optional_activity_field(payload: dict[str, Any], operation: str) -> RLMSubagentActivity | None:
    value = payload.get("activity")
    if value is None:
        return None
    if not isinstance(value, dict):
        raise RuntimeError(f"{operation} entry has invalid activity")
    kind = value.get("kind")
    if kind not in {"waiting", "writing", "executing"}:
        raise RuntimeError(f"{operation} entry has invalid activity kind")
    tool_name = value.get("tool_name")
    if tool_name is not None and not isinstance(tool_name, str):
        raise RuntimeError(f"{operation} entry has invalid activity tool_name")
    return RLMSubagentActivity(kind=kind, tool_name=tool_name)


def _subagent_from_payload(payload: Any, operation: str = "rlm.list_subagents") -> RLMSubagent:
    if not isinstance(payload, dict):
        raise RuntimeError(f"{operation} returned an invalid subagent entry")
    child_id = payload.get("rlm_child_id")
    active_session_id = payload.get("active_session_id")
    session_id = payload.get("session_id")
    session_name = payload.get("session_name")
    session_dir = payload.get("session_dir")
    status = payload.get("status")
    if not isinstance(child_id, str) or not child_id:
        raise RuntimeError(f"{operation} entry is missing rlm_child_id")
    if active_session_id is not None and not isinstance(active_session_id, str):
        raise RuntimeError(f"{operation} entry has invalid active_session_id")
    if session_id is not None and not isinstance(session_id, str):
        raise RuntimeError(f"{operation} entry has invalid session_id")
    if not isinstance(session_name, str) or not session_name:
        raise RuntimeError(f"{operation} entry is missing session_name")
    if not isinstance(session_dir, str) or not session_dir:
        raise RuntimeError(f"{operation} entry is missing session_dir")
    if status not in {"running", "completed", "error", "cancelled"}:
        raise RuntimeError(f"{operation} entry has invalid status")
    return RLMSubagent(
        rlm_child_id=child_id,
        active_session_id=active_session_id,
        session_id=session_id,
        session_name=session_name,
        session_dir=Path(session_dir),
        status=status,
        activity=_optional_activity_field(payload, operation),
        tool_use_count=_optional_int_field(payload, "tool_use_count", operation),
        duration_ms=_optional_int_field(payload, "duration_ms", operation),
        answer_preview=_optional_str_field(payload, "answer_preview", operation),
        replied_since_task=_optional_bool_field(payload, "replied_since_task", operation),
        progress_note=_optional_str_field(payload, "progress_note", operation),
        label=_optional_str_field(payload, "label", operation),
        last_activity_at=_optional_int_field(payload, "last_activity_at", operation),
        activity_stale_ms=_optional_int_field(payload, "activity_stale_ms", operation),
    )


async def list_subagents() -> list[RLMSubagent]:
    """List direct RLM children retained by the current parent session."""
    payload = await host_request("rlm.list_subagents")
    entries = payload.get("subagents")
    if not isinstance(entries, list):
        raise RuntimeError("rlm.list_subagents returned an invalid subagents registry")
    return [_subagent_from_payload(entry) for entry in entries]


def _collect_target_selector(target: Any, what: str = "collect target") -> str:
    """Normalize a child selector: spawn handle, subagent row, or a name/id string."""
    if isinstance(target, RLMSpawnHandle):
        return target.rlm_child_id
    if isinstance(target, RLMSubagent):
        return target.rlm_child_id
    if isinstance(target, str) and target.strip():
        return target.strip()
    raise TypeError(
        f"{what} must be RLMSpawnHandle, RLMSubagent, or non-empty str, got {type(target).__name__}"
    )


def _child_result_from_payload(payload: Any) -> RLMChildResult:
    if not isinstance(payload, dict):
        raise RuntimeError("rlm.collect returned an invalid result entry")
    child_id = payload.get("rlm_child_id")
    if not isinstance(child_id, str) or not child_id:
        raise RuntimeError("rlm.collect entry is missing rlm_child_id")
    status = payload.get("status")
    if status not in {"queued", "running", "done", "error", "cancelled"}:
        raise RuntimeError("rlm.collect entry has invalid status")
    settled = payload.get("settled")
    if not isinstance(settled, bool):
        raise RuntimeError("rlm.collect entry has invalid settled flag")

    def _optional_str(field: str) -> str | None:
        value = payload.get(field)
        if value is None:
            return None
        if not isinstance(value, str):
            raise RuntimeError(f"rlm.collect entry has invalid {field}")
        return value

    def _optional_int(field: str) -> int | None:
        value = payload.get(field)
        if value is None:
            return None
        if not isinstance(value, int) or isinstance(value, bool):
            raise RuntimeError(f"rlm.collect entry has invalid {field}")
        return value

    def _optional_float(field: str) -> float | None:
        value = payload.get(field)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RuntimeError(f"rlm.collect entry has invalid {field}")
        return float(value)

    session_dir = _optional_str("session_dir")
    replied = payload.get("replied_since_task")
    if replied is not None and not isinstance(replied, bool):
        raise RuntimeError("rlm.collect entry has invalid replied_since_task")
    factory_task_busy = payload.get("factory_task_busy")
    if factory_task_busy is not None and not isinstance(factory_task_busy, bool):
        raise RuntimeError("rlm.collect entry has invalid factory_task_busy")
    # `tool_uses` renamed the collect envelope's older `tool_use_count`
    # key: a payload from an older host still parses through it.
    tool_uses = _optional_int("tool_uses")
    if tool_uses is None and "tool_uses" not in payload:
        tool_uses = _optional_int("tool_use_count")
    return RLMChildResult(
        rlm_child_id=child_id,
        session_name=_optional_str("session_name"),
        session_dir=Path(session_dir) if session_dir else None,
        status=status,
        settled=settled,
        answer_preview=_optional_str("answer_preview"),
        answer_text=_optional_str("answer_text"),
        error=_optional_str("error"),
        duration_ms=_optional_int("duration_ms"),
        tool_uses=tool_uses,
        input_tokens=_optional_int("input_tokens"),
        output_tokens=_optional_int("output_tokens"),
        cost_usd=_optional_float("cost_usd"),
        board_posts=_optional_int("board_posts"),
        replied_since_task=replied,
        factory_task_busy=factory_task_busy,
    )


async def collect(
    targets: Any = None,
    *,
    timeout_ms: int = 0,
    wait_any: bool = False,
) -> list[RLMChildResult]:
    """Collect typed results from direct RLM children.

    ``targets`` selects children: spawn handles, subagent rows, name strings,
    or a list mixing all three. ``None`` (or an empty list) selects every
    direct child that is not being deleted.

    ``timeout_ms`` bounds the wait for the selected children to settle:
    0 returns a non-blocking snapshot immediately; a positive value blocks
    only this kernel call until the runs settle or the timeout elapses —
    a timeout returns current snapshots, never an error, and the parent
    session is never steered. Completed children keep their result until
    deleted, so a later ``collect`` re-reads them without waiting.

    ``wait_any`` (default False) turns a positive-timeout wait into a
    first-settlement wait: while children are running, it returns on the
    first settlement not already reported by collect. All selected children
    are still included in the snapshot.
    """
    if not isinstance(timeout_ms, int) or isinstance(timeout_ms, bool) or timeout_ms < 0:
        raise TypeError("timeout_ms must be a non-negative int")
    if not isinstance(wait_any, bool):
        raise TypeError("wait_any must be bool")
    if targets is None:
        selectors: list[str] = []
    elif isinstance(targets, (RLMSpawnHandle, RLMSubagent, str)):
        selectors = [_collect_target_selector(targets)]
    elif isinstance(targets, (list, tuple)):
        selectors = [_collect_target_selector(target) for target in targets]
    else:
        raise TypeError(
            f"targets must be None, a target, or a list of targets, got {type(targets).__name__}"
        )
    request: dict[str, Any] = {"targets": selectors, "timeout_ms": timeout_ms}
    from . import repl

    cell = repl.current_cell_id()
    if cell is not None and repl._accept_collect_receipts():
        request.update(cell=cell, acceptReceipt=True)
    elif cell is not None and timeout_ms > 0:
        request["cell"] = cell
    if wait_any:
        request["wait_any"] = True
    payload = await host_request("rlm.collect", request)
    token = payload.get("collectReceipt")
    decoded = False
    try:
        results = payload.get("results")
        if not isinstance(results, list):
            raise RuntimeError("rlm.collect returned an invalid results list")
        rows = [_child_result_from_payload(entry) for entry in results]
        decoded = True
        return rows
    finally:
        # One synchronous frame after the entire list decodes: no extra await
        # at which cancellation could overtake delivery of the snapshot.
        if cell is not None and request.get("acceptReceipt") and isinstance(token, str):
            repl._collect_receipt(cell, token, delivered=decoded)


RLM_PROGRESS_NOTE_MAX_LENGTH = 512


async def progress_note(message: str) -> RLMProgressNoteResult:
    """Report brief in-flight progress to the parent orchestrator.

    The note (at most 512 UTF-16 code units, about one per 10 seconds) reaches the
    parent's child snapshots and roster entries without steering the parent
    or requiring an explicit reply. A throttled note returns
    ``accepted=False`` with a ``retry_after_ms`` hint instead of raising.
    """
    if not isinstance(message, str):
        raise TypeError(f"message must be str, got {type(message).__name__}")
    stripped = message.strip()
    if not stripped:
        raise ValueError("message must not be empty")
    # The host measures message.length in UTF-16 code units, so 512 astral
    # characters are 1024 units there and would fail its check after Python
    # accepted them. Measure the stripped message the same way; surrogatepass
    # counts a lone surrogate as one unit, matching the host's length.
    if len(stripped.encode("utf-16-le", "surrogatepass")) // 2 > RLM_PROGRESS_NOTE_MAX_LENGTH:
        raise ValueError(f"message must be at most {RLM_PROGRESS_NOTE_MAX_LENGTH} characters")
    payload = await host_request("rlm.progress.note", {"message": stripped})
    accepted = payload.get("accepted")
    if not isinstance(accepted, bool):
        raise RuntimeError("rlm.progress.note returned an invalid accepted flag")
    retry_after_ms = payload.get("retry_after_ms")
    if retry_after_ms is not None and (not isinstance(retry_after_ms, int) or isinstance(retry_after_ms, bool)):
        raise RuntimeError("rlm.progress.note returned an invalid retry_after_ms")
    return RLMProgressNoteResult(accepted=accepted, retry_after_ms=retry_after_ms)


# Display MIME the host collects into the cell card: one per message a read returned.
_INBOX_MESSAGE_MIME = "application/vnd.prime-agent.inbox-message+json"


def _inbox_message_from_payload(payload: dict[str, Any]) -> RLMInboxMessage:
    return RLMInboxMessage(
        id=payload["id"],
        inbox_class=payload["class"],
        arrived_at_ms=payload["arrivedAtMs"],
        sender=payload.get("sender"),
        key=payload.get("key"),
        text=payload["text"],
        meta=payload["meta"],
    )


async def inbox_read(
    sender: str | None = None,
    inbox_class: str | None = None,
    since_ms: int | None = None,
    before_ms: int | None = None,
    key: str | None = None,
) -> list[RLMInboxMessage]:
    """Read and drain the session inbox: the waiting machine-generated
    notices (bash completions, factory milestones, agent messages,
    child lifecycle terminals, heartbeat fires) return in arrival order
    with their arrival time, and the inbox empties. Read messages are gone,
    so assign the result: ``msgs = await rlm.inbox.read()``.

    Every argument narrows the read (ANDed); no argument drains
    everything. ``sender`` matches an agent message's sender exactly;
    ``inbox_class`` matches the message class (``bash-done``,
    ``bash-stalled``, ``factory-progress``, ``agent-message``, ``child-exited``,
    ``child-failed``, ``heartbeat``); ``key`` matches the class's own
    key exactly (a command, a run id, a cell id, a child's session name,
    or a heartbeat job id) and needs ``inbox_class``; ``since_ms`` is the inclusive
    arrival lower bound and ``before_ms`` the exclusive upper bound
    (epoch milliseconds). Only the matching messages leave the inbox.

    Machine notices accumulate in the daemon-owned inbox instead of
    steering their full rows; a short steering notice announces their
    arrival, and this call is how the agent reads them.
    """
    if sender is not None and (not isinstance(sender, str) or not sender):
        raise TypeError("sender must be a non-empty str or None")
    if inbox_class is not None and (not isinstance(inbox_class, str) or not inbox_class):
        raise TypeError("inbox_class must be a non-empty str or None")
    if since_ms is not None and (not isinstance(since_ms, int) or isinstance(since_ms, bool)):
        raise TypeError("since_ms must be an int or None")
    if before_ms is not None and (not isinstance(before_ms, int) or isinstance(before_ms, bool)):
        raise TypeError("before_ms must be an int or None")
    if key is not None and (not isinstance(key, str) or not key):
        raise TypeError("key must be a non-empty str or None")
    filter_payload: dict[str, Any] = {}
    if sender is not None:
        filter_payload["sender"] = sender
    if inbox_class is not None:
        filter_payload["class"] = inbox_class
    if key is not None:
        filter_payload["key"] = key
    if since_ms is not None:
        filter_payload["sinceMs"] = since_ms
    if before_ms is not None:
        filter_payload["beforeMs"] = before_ms
    payload = await host_request("rlm.inbox.read", filter_payload)
    messages = payload["messages"]
    read = [_inbox_message_from_payload(entry) for entry in messages]
    for entry in messages:
        emit({_INBOX_MESSAGE_MIME: entry})
    return read


async def inbox_count() -> RLMInboxCount:
    """Count the session inbox's waiting messages without draining them:
    the total, the oldest arrival's epoch-ms time, and the per-class
    breakdown (`bash-done`, `factory-progress`, ...)."""
    payload = await host_request("rlm.inbox.count")
    count = payload.get("count")
    if not isinstance(count, int) or isinstance(count, bool):
        raise RuntimeError("rlm.inbox.count returned an invalid count")
    oldest_arrived_at_ms = payload.get("oldestArrivedAtMs")
    if oldest_arrived_at_ms is not None and (
        not isinstance(oldest_arrived_at_ms, int) or isinstance(oldest_arrived_at_ms, bool)
    ):
        raise RuntimeError("rlm.inbox.count returned an invalid oldestArrivedAtMs")
    classes = payload.get("classes")
    if not isinstance(classes, dict) or not all(
        isinstance(value, int) and not isinstance(value, bool) for value in classes.values()
    ):
        raise RuntimeError("rlm.inbox.count returned an invalid classes breakdown")
    return RLMInboxCount(
        count=count,
        oldest_arrived_at_ms=oldest_arrived_at_ms,
        classes=classes,
    )


async def delete_subagent(target: str | RLMSubagent | RLMSpawnHandle) -> RLMSubagent:
    """Delete one running or retained direct child from the current parent session.

    ``target`` selects the child: the spawn handle returned by ``rlm.spawn``, a
    subagent row from ``list_subagents()``, or a child id/session name string.
    """
    if isinstance(target, RLMSpawnHandle):
        selector = target.rlm_child_id
    elif isinstance(target, RLMSubagent):
        selector = target.rlm_child_id
    elif isinstance(target, str):
        selector = target.strip()
        if not selector:
            raise ValueError("target must not be empty")
    else:
        raise TypeError(
            f"target must be RLMSpawnHandle, RLMSubagent, or str, got {type(target).__name__}"
        )
    payload = await host_request("rlm.delete_subagent", {"target": selector})
    result = _subagent_from_payload(payload.get("subagent"), "rlm.delete_subagent")
    await _cleanup_spawn(result)
    if isinstance(target, RLMSpawnHandle) and target.sandbox_id:
        await _cleanup_spawn(target)
    return result


async def rename(new_name: str, *, session_id: str | RLMSpawnHandle | RLMSubagent | None = None) -> str:
    """Rename this session or one of its direct children.

    Omitting ``session_id`` or supplying the caller's own session id renames
    the current session. A spawn handle, a ``list_subagents()`` row, or a
    session id string can select a direct child; child names are not selectors.
    Names must be complete. Root names have 1–3 words and at most 36 characters;
    child names have 1–2 words and at most 64 characters after trimming and must
    be unique among siblings. The renamed session sees a transcript notice.
    """
    if not isinstance(new_name, str):
        raise TypeError(f"new_name must be str, got {type(new_name).__name__}")
    if isinstance(session_id, (RLMSpawnHandle, RLMSubagent)):
        _validate_subagent_name(new_name, operation="rlm.rename")
    else:
        # A string selector or self-rename can refer to a root or a child. The
        # host applies the tighter target-specific budget after resolving it.
        _validate_agent_name(new_name, operation="rlm.rename", max_chars=64, max_words=3)
    payload: dict[str, Any] = {"name": new_name}
    if session_id is not None:
        payload["session_id"] = _collect_target_selector(session_id, "session_id")
    reply = await host_request("rlm.rename", payload)
    name = reply.get("name")
    if not isinstance(name, str):
        raise RuntimeError("rlm.rename returned an invalid name")
    return name


class _HarnessProxy:
    """Resolve the harness state against the current environment on every access.

    Session env vars may be applied after import, so a state bound at import
    time could freeze an env-less resolution. Resolution must never raise (a
    failure inside the kernel namespace would take down the kernel). When the
    local store is genuinely unconfigured (no session env, e.g. --no-session)
    reads see an empty view but local writes raise instructively instead of
    vanishing on kernel exit; any other resolution failure degrades to a shared
    in-memory store until local resolution starts succeeding.
    """

    _fallback: HarnessState | None = None
    _unpersisted: HarnessState | None = None

    def _resolve(self) -> HarnessState:
        try:
            return get_harness_state()
        except RuntimeError as exc:
            if "Local harness state requires" in str(exc):
                if _HarnessProxy._unpersisted is None:
                    _HarnessProxy._unpersisted = HarnessState(
                        in_memory=True,
                        local_write_error=(
                            f"{exc} This session has no persistent local harness store; "
                            "pass global_=True to persist across sessions."
                        ),
                    )
                return _HarnessProxy._unpersisted
            return self._degraded()
        except Exception:  # pragma: no cover - harness access must never raise
            return self._degraded()

    @staticmethod
    def _degraded() -> HarnessState:
        if _HarnessProxy._fallback is None:
            _HarnessProxy._fallback = HarnessState(in_memory=True)
        return _HarnessProxy._fallback

    def __getattr__(self, name: str) -> Any:
        return getattr(self._resolve(), name)

    def __dir__(self) -> list[str]:
        return sorted({*super().__dir__(), *(name for name in dir(self._resolve()) if not name.startswith("_"))})

    def __repr__(self) -> str:
        return repr(self._resolve())


_harness_state = _HarnessProxy()


class _RLMInboxNamespace:
    """The session inbox of machine-generated notices:
    ``msgs = await rlm.inbox.read()`` drains and returns the waiting messages
    (optionally narrowed by sender, inbox_class, key, and arrival window); read
    messages are gone, so assign the result; ``await rlm.inbox.count()``
    counts them without draining.
    """

    async def read(
        self,
        sender: str | None = None,
        inbox_class: str | None = None,
        since_ms: int | None = None,
        before_ms: int | None = None,
        key: str | None = None,
    ) -> list[RLMInboxMessage]:
        return await inbox_read(
            sender=sender,
            inbox_class=inbox_class,
            since_ms=since_ms,
            before_ms=before_ms,
            key=key,
        )

    async def count(self) -> RLMInboxCount:
        return await inbox_count()


class _RLMFactoryNamespace:
    """Run stored state-machine factories: rlm.factory.run/status/stop/resume,
    plus graph/watch for live monitoring.

    ``run('<spec_id>')`` validates a stored factory entry (machine form, or
    dag sugar that compiles to one), enters the entry states up to the
    spec's max_parallel, and returns immediately; a kernel asyncio task
    continues the run (nonblocking control loop). Runs live in kernel
    memory only; children stay supervisor-owned. Every call is async, so
    always await it: ``await rlm.factory.run('<id>')``.

    When no stored entry carries the id, ``run`` falls back to the machine
    library: the bundled seeds ship inside the runtime (the personal
    library lives under the agent dir), and the template runs directly
    without creating a harness entry:
    ``await rlm.factory.run('review-sweep')``.
    ``prime-agent factory list | import | export`` manages the library (a
    broken machine names its exact errors; a missing one lists what the
    library has).

    ``graph()`` returns the machine structure fused with live runtime state
    (``status()``'s data plus the static graph): pass a live run id for one
    run's snapshot, a stored spec id for the static structure, or nothing
    for every live run. ``watch('<run_id>', timeout)`` blocks until the
    run's state/instance shape changes or the timeout elapses (bounded),
    then returns the same snapshot with ``changed`` — an agent can stream
    progress and drive orchestration programmatically, and the emitted
    graph model renders as ASCII or genuine Mermaid from one shape.

    The factory is opt-in: while the ``factory.enabled`` setting is off (the
    default; the user turns it on with ``/factory on``), every call above
    refuses with one clean message and only ``help()`` answers, so the
    guide stays readable before opting in.

    ``help()`` returns the full embedded authoring reference and API guide
    (states, ports, guards, joins, foreach, budgets, the machine library,
    and the API with worked examples): ``rlm.factory.help()``.
    """

    async def run(
        self, spec_id: str, *, name: str | None = None, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        return await run_factory(spec_id, name=name, params=params)

    async def status(self, run_id: str) -> dict[str, Any]:
        return await status_factory(run_id)

    async def stop(self, run_id: str) -> dict[str, Any]:
        return await stop_factory(run_id)

    async def resume(self, run_id: str) -> dict[str, Any]:
        return await resume_factory(run_id)

    async def graph(self, ref: str | None = None) -> dict[str, Any]:
        return graph_factory(ref)

    async def watch(self, run_id: str, timeout: float = 0.0) -> dict[str, Any]:
        return await watch_factory(run_id, timeout)

    async def emit(self, /, **outputs: Any) -> dict[str, Any]:
        """Hand this factory child's outputs back: ``await
        rlm.factory.emit(verdict={...})``. A wrong value raises
        ``FactoryEmitError`` naming the field; fix it and call again."""
        return await emit_factory_outputs(outputs)

    async def inputs(self) -> dict[str, Any]:
        """This factory child's bound inputs (and the machine's params) as values."""
        return await factory_inputs()

    def help(self) -> str:
        """Return the embedded factory authoring reference and API guide."""
        return FACTORY_HELP


# Display MIME the host collects into the cell card's transcript row: one per read.
_TRANSCRIPT_READ_MIME = "application/vnd.prime-agent.transcript-read+json"


def _message_text(message: dict[str, Any]) -> str:
    role = message["role"]
    if role in ("compactionSummary", "branchSummary"):
        return message.get("summary", "")
    if role == "bashExecution":
        return "\n".join(part for part in (message.get("command"), message.get("output")) if part)
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "\n".join(block["text"] for block in content or [] if block.get("type") == "text")


def _message_timestamp(message: dict[str, Any]) -> int | None:
    value = message.get("timestamp")
    if isinstance(value, str):
        # Custom rows carry their row's ISO time; every other row carries epoch ms.
        return round(datetime.fromisoformat(value).timestamp() * 1000)
    return None if value is None else int(value)


def _roles(role: str | tuple[str, ...]) -> list[str]:
    return [role] if isinstance(role, str) else list(role)


_UNSET: Any = object()


def _non_empty_str_arg(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value.strip()


_RESULT_READ_LIMIT = 12_288


class _RLMResultsNamespace:
    async def read(self, reference: str, start: int = 0, limit: int = _RESULT_READ_LIMIT) -> str:
        """Return a character slice of a result from this session, without printing it.

        ``start`` and ``limit`` count Unicode characters; ``limit`` is at most
        12,288. For example, ``await rlm.results.read(reference, start=12288,
        limit=12288)`` reads the next page.
        """
        if not isinstance(reference, str):
            raise TypeError("reference must be a string")
        if len(reference) != 32 or any(ch not in "0123456789abcdef" for ch in reference):
            raise ValueError("reference must be a 32-character lowercase hexadecimal string")
        for name, value, maximum in (("start", start, 2**63 - 1), ("limit", limit, _RESULT_READ_LIMIT)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            if not 0 <= value <= maximum:
                raise ValueError(f"{name} must be between 0 and {maximum}")

        reply = await host_request("result_read", {"reference": reference, "start": start, "limit": limit})
        text = reply.get("text") if isinstance(reply, dict) else None
        if not isinstance(text, str) or len(text) > limit:
            raise RuntimeError("result_read returned invalid text")
        return text


class _RLMSessionNamespace:
    """Session transcript and model controls: ``await rlm.session.messages()``, ``get_model()``, ``set_model()``."""

    async def messages(
        self,
        start: int = -10,
        limit: int = 10,
        *,
        role: str | tuple[str, ...] = "*",
        agent: str | RLMSpawnHandle | RLMSubagent | None = None,
    ) -> list[RLMMessage]:
        """Return ``rows[start:][:limit]`` of a session's transcript on the active branch.

        ``rows`` are the messages whose role matches ``role`` (an fnmatch glob or a
        tuple of globs), oldest first, including the messages compaction summarized
        away (each compaction appears in place as a ``compactionSummary`` message).
        ``start`` counts from the end when negative. Each message's ``index`` is its
        position in ``rows``. ``agent`` reads a nuclear-family member's transcript
        instead of this session's: a name, child id, session id, spawn handle, or
        ``list_subagents()`` row.
        """
        if limit < 0:
            raise ValueError("limit must not be negative")
        roles = _roles(role)
        reply = await _read_transcript(start, limit, roles, agent)
        messages = [
            RLMMessage(
                index=row["index"],
                id=row["id"],
                role=row["message"]["role"],
                text=_message_text(row["message"]),
                timestamp=_message_timestamp(row["message"]),
                raw=row["message"],
            )
            for row in reply["messages"]
        ]
        first = messages[0].index if messages else None
        read = {"returned": len(messages), "first": first, "total": reply["total"], "roles": roles}
        if agent is not None:
            read["agent"] = reply["agent"]
        emit({_TRANSCRIPT_READ_MIME: read})
        return messages

    async def count(
        self,
        role: str | tuple[str, ...] = "*",
        *,
        agent: str | RLMSpawnHandle | RLMSubagent | None = None,
    ) -> int:
        """Return how many messages of the transcript match ``role`` (``agent`` as in ``messages``)."""
        reply = await _read_transcript(0, 0, _roles(role), agent)
        return reply["total"]

    async def get_model(self) -> dict[str, Any]:
        """Return this session's current model, thinking, subagent, and service-tier state.

        Read-only; works in both coordinator (depth 0) and child sessions.
        Returns ``{model, provider, model_id, model_name, thinking,
        available_thinking_levels, subagent_model, subagent_depth,
        service_tier, busy, pending}``.
        """
        return await host_request("rlm.session.get_model", {})

    async def set_model(
        self,
        *,
        model: str | None = None,
        thinking: str | None = None,
        subagent_model: Any = _UNSET,
        subagent_depth: int | None = None,
        service_tier: str | None = None,
    ) -> dict[str, Any]:
        """Inspect/validate and change this session's model, thinking, subagent, or tier settings.

        Coordinator-only (depth 0; child agents fail with a clear error).
        Validates target models against the live catalog immediately and
        dynamically clamps unsupported ``thinking`` levels to the target
        model's supported range with an explanatory ``note``. Applies
        immediately when idle, or merges onto the turn-boundary queue when busy
        and returns ``status: "scheduled_on_turn_end"`` with ``pending``.

        Pass ``subagent_model=None`` or ``subagent_model="inherit"`` to clear a
        subagent model override back to inheriting the session model.
        """
        payload: dict[str, Any] = {}
        if model is not None:
            payload["model"] = _non_empty_str_arg(model, "model")
        if thinking is not None:
            payload["thinking"] = _non_empty_str_arg(thinking, "thinking").lower()
        if subagent_model is not _UNSET:
            if subagent_model is None:
                payload["subagent_model"] = None
            elif isinstance(subagent_model, str):
                cleaned = subagent_model.strip()
                if cleaned.lower() in ("", "inherit", "default", "none"):
                    payload["subagent_model"] = None
                else:
                    payload["subagent_model"] = cleaned
            else:
                raise TypeError(
                    "subagent_model must be a 'provider/model' string, 'inherit', or None."
                )
        if subagent_depth is not None:
            if isinstance(subagent_depth, bool) or not isinstance(subagent_depth, int):
                raise TypeError("subagent_depth must be a non-negative integer.")
            if subagent_depth < 0:
                raise ValueError("subagent_depth must be a non-negative integer.")
            payload["subagent_depth"] = subagent_depth
        if service_tier is not None:
            payload["service_tier"] = _non_empty_str_arg(service_tier, "service_tier").lower()
        if not payload:
            raise ValueError(
                "Specify at least one setting to change: model, thinking, subagent_model, subagent_depth, or service_tier."
            )
        return await host_request("rlm.session.set_model", payload)


async def _read_transcript(
    start: int, limit: int, roles: list[str], agent: str | RLMSpawnHandle | RLMSubagent | None
) -> dict[str, Any]:
    request = {"start": start, "limit": limit, "roles": roles}
    if agent is None:
        return await host_request("rlm.session.messages", request)
    target = _collect_target_selector(agent, "agent")
    return await host_request("agent_observe.session_messages", {**request, "target": target})


class _RLMNamespace:
    harness = _harness_state
    session = _RLMSessionNamespace()
    results = _RLMResultsNamespace()
    get_harness_state = staticmethod(get_harness_state)

    async def spawn(
        self,
        prompt: str,
        *,
        name: str,
        model: str | None = None,
        thinking: str | None = None,
        cwd: str | None = None,
        kind: str | None = None,
        isolate: bool = False,
    ) -> RLMSpawnHandle:
        return await spawn(
            prompt,
            name=name,
            model=model,
            thinking=thinking,
            cwd=cwd,
            kind=kind,
            isolate=isolate,
        )

    async def create_session(
        self,
        prompt: str,
        name: str | None = None,
        model: str | None = None,
        thinking: str | None = None,
        cwd: str | None = None,
    ) -> RLMCreateSessionHandle:
        return await create_session(prompt, name=name, model=model, thinking=thinking, cwd=cwd)

    async def find_models(self, query: str = "", limit: int = 8) -> list[RLMModel]:
        return await find_models(query, limit)

    async def list_subagents(self) -> list[RLMSubagent]:
        return await list_subagents()

    async def progress_note(self, message: str) -> RLMProgressNoteResult:
        return await progress_note(message)

    async def delete_subagent(self, target: str | RLMSubagent | RLMSpawnHandle) -> RLMSubagent:
        return await delete_subagent(target)

    async def rename(
        self,
        new_name: str,
        *,
        session_id: str | RLMSpawnHandle | RLMSubagent | None = None,
    ) -> str:
        return await rename(new_name, session_id=session_id)

    async def collect(
        self, targets: Any = None, *, timeout_ms: int = 0, wait_any: bool = False
    ) -> list[RLMChildResult]:
        return await collect(targets, timeout_ms=timeout_ms, wait_any=wait_any)

    async def spawn_many(
        self, specs: Sequence[Mapping[str, Any]], *, max_concurrency: int = _DEFAULT_ADMISSIONS
    ) -> list[RLMSpawnHandle]:
        return await spawn_many(specs, max_concurrency=max_concurrency)

    async def end_turn(self) -> dict[str, Any]:
        return await end_turn()

    async def ask(
        self,
        title: str,
        questions: list[dict[str, Any]] | dict[str, Any] | str | None = None,
        *,
        options: Sequence[Any] | None = None,
        multi_select: bool = False,
        allow_other: bool = True,
        placeholder: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        return await ask(
            title,
            questions,
            options=options,
            multi_select=multi_select,
            allow_other=allow_other,
            placeholder=placeholder,
            timeout_s=timeout_s,
        )

    async def ask_question(
        self,
        title: str,
        questions: list[dict[str, Any]] | dict[str, Any] | str | None = None,
        *,
        options: Sequence[Any] | None = None,
        multi_select: bool = False,
        allow_other: bool = True,
        placeholder: str | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        return await ask_question(
            title,
            questions,
            options=options,
            multi_select=multi_select,
            allow_other=allow_other,
            placeholder=placeholder,
            timeout_s=timeout_s,
        )

    factory = _RLMFactoryNamespace()
    inbox = _RLMInboxNamespace()
    board = board
    plan = plan
    query = staticmethod(query)
    map = staticmethod(map_queries)
    sandbox = sandbox
    verify = verify
    bash_watchdog = bash_watchdog
    skills = skills

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(_NOT_CALLABLE_MESSAGE)

    # AttributeError keeps hasattr() semantics intact while still naming the replacement.
    def __getattr__(self, name: str) -> Any:
        if name == "run":
            raise AttributeError(_RENAMED_RUN_MESSAGE)
        raise AttributeError(f"'rlm' object has no attribute {name!r}")


rlm = _RLMNamespace()
harness = _harness_state
factory = rlm.factory
results = rlm.results


class _NotCallableModule(types.ModuleType):
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(_NOT_CALLABLE_MESSAGE)


sys.modules[__name__].__class__ = _NotCallableModule

__all__ = [
    "BashHandle",
    "BashResult",
    "HarnessEntry",
    "HarnessScope",
    "HarnessState",
    "McpIntegration",
    "McpToolError",
    "NotEnabled",
    "RLMCreateSessionHandle",
    "RLMInboxCount",
    "RLMInboxMessage",
    "RLMMessage",
    "RLMModel",
    "RLMProgressNoteResult",
    "RLMSpawnHandle",
    "RLMSubagent",
    "RLMSubagentActivity",
    "create_session",
    "RefinementEvent",
    "ask",
    "ask_question",
    "bash",
    "bash_watchdog",
    "board",
    "delete_subagent",
    "emit",
    "end_turn",
    "find_models",
    "get_harness_state",
    "harness",
    "host_request",
    "inbox_count",
    "inbox_read",
    "list_subagents",
    "map_queries",
    "persistent_shells",
    "plan",
    "query",
    "results",
    "sandbox",
    "verify",
    "progress_note",
    "rename",
    "rlm",
    "skills",
    "spawn",
    "spawn_many",
]

# Lazily re-export the MCP base class. Kept lazy so `import rlm` never requires
# the optional `mcp` SDK — only integration packages that subclass it do.
_LAZY_MCP = {"McpIntegration", "McpToolError", "NotEnabled"}


def __getattr__(name: str) -> Any:  # noqa: D401 - module-level lazy attr hook
    if name in _LAZY_MCP:
        from . import mcp_base

        return getattr(mcp_base, name)
    return getattr(rlm, name)
