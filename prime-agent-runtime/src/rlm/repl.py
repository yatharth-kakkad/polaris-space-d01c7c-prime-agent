"""Minimal CPython REPL runtime speaking newline-delimited JSON over stdio.

Entry point: ``python -m rlm.repl``. The protocol is documented in repl.md
next to this file. Cells execute with top-level await in one persistent
``__main__`` namespace on a single asyncio event loop.
"""

from __future__ import annotations

import _thread
import ast
import asyncio
import codecs
import contextvars
import ctypes
import functools
import hashlib
import inspect
import io
import json
import linecache
import os
import pickle
import platform
import re
import select
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
import types
import uuid
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from . import file_guard
from ._search import rg_mode, rg_summary, web_preview_matches
from .bash import (
    BashResult, _BASH_COMMAND_MIME, _has_live_opaque_shell, _kill_live_handles, _rehydrate_persistent_shells,
)
from .factory import schedule_activity

PROTOCOL_VERSION = 3

DEFAULT_SNAPSHOT_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_SNAPSHOT_MAX_VARIABLE_BYTES = 16 * 1024 * 1024

# Plain ASCII, never a pickle start: _restore_state sniffs it to tell v2 framed
# payloads from legacy (single dill-pickled dict) ones.
_SNAPSHOT_MAGIC = b"PRIME-AGENT-KERNEL-SNAPSHOT-V2\n"

# Stream writes must fit one protocol frame: the host buffers whole lines
# before its per-execution truncation, and raw fd writes already arrive as
# 64 KiB pump chunks.
_STREAM_FRAME_TEXT_CAP = 64 * 1024
# The host truncates results at a smaller per-execution maxChars, so this only
# bounds a pathological repr or exception text in transit.
_RESULT_TEXT_CAP = 1_048_576
_RESULT_TRUNCATION_MARKER = f"\n[... result truncated at {_RESULT_TEXT_CAP} characters ...]"
# Oversized display and host_request payloads fail the cell instead of wedging host memory.
_PAYLOAD_CAP = 16 * 1024 * 1024
# Mirrors pa-core `DEFAULT_MAX_OUTPUT_CHARS`: when a cell's stdout or stderr exceeds the
# active cap, the full stream (up to `_LAST_OUT_CAP`) is saved in `_last_out` / `_last_err`.
_DEFAULT_MAX_OUTPUT_CHARS = 12_288
_LAST_OUT_CAP = 2 * 1024 * 1024
_SEARCH_MIN_BYTES = 2_048
_SEARCH_PREVIEW_BYTES = 8_192
_SEARCH_MARKER_BYTES = 200
_BASH_RESULT_REPR = BashResult.__repr__
_ACTIVITY_MIMES = {
    _BASH_COMMAND_MIME, "application/vnd.prime-agent.bash-activity+json", file_guard.FILE_ACTIVITY_DISPLAY_MIME,
}

# Names the session bootstrap re-creates on every start; never snapshotted.
_ALWAYS_SKIP = {"rlm", "mcp", "bash", "asyncio", "In", "Out", "get_ipython", "exit", "quit", "open"}
# IPython-injected names that may appear in a snapshot payload; never restored.
_RESTORE_SKIP = {"In", "Out", "get_ipython"}
# The target of the last successful snapshot, remembered so an EOF shutdown
# (the host process died without a graceful dispose) can flush the final
# namespace before exit. `None` until this process has committed a snapshot:
# an EOF before that must not overwrite the on-disk payload with a namespace
# the host never considered durable.
_last_snapshot_target: dict[str, Any] | None = None

_protocol_fd: int = -1
# The host's stderr before _setup_fds captures fd 2: the only channel that can
# report a dropped protocol frame without feeding it back into the protocol.
_host_stderr_fd: int = -1
_write_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_serve_task: asyncio.Task[Any] | None = None


# Only simple direct runners and a literal `cd ... &&` prefix. Shell syntax,
# including a second line, can make a different command own the final status.
_TEST_COMMAND = re.compile(
    r"(?:cd[ \t]+(?:[\w./:~+-]+|([\"'])[\w./:~+ -]+\1)[ \t]*&&[ \t]*)?(?:uv run )?"
    r"(?:pytest|python(?:3(?:\.\d+)?)? -m (?:pytest|unittest)|cargo test|go test|"
    r"npm test|pnpm test|make test|ctest|lake build|lean)(?:[ \t][\w./:=+@,\t -]*)?"
)
_DRY_RUN = re.compile(
    r"(?:^|\s)(?:--(?:no-run|co|collect-?only|dry-run|help|list|version|show-only|"
    r"setup-plan|fixtures(?:-per-test)?|markers|just-print|recon|question|touch)|-[hVN])(?:[\s=]|$)"
    r"|\bmake test\b.*\s-[a-zA-Z]*[nqt]|\bgo test\b.*\s-(?:n|c|list)(?:[\s=]|$)"
)
_MAX_COMMANDS = 64


def _constant_truth(node: ast.expr) -> bool | None:
    """Return a known truth value without executing an assertion expression."""
    if isinstance(node, ast.Constant):
        return bool(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        truth = _constant_truth(node.operand)
        return None if truth is None else not truth
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        if not node.elts:
            return False
        return True if any(not isinstance(elt, ast.Starred) for elt in node.elts) else None
    if isinstance(node, ast.Dict):
        if not node.keys:
            return False
        return True if any(key is not None for key in node.keys) else None
    if isinstance(node, ast.BoolOp):
        conjunction = isinstance(node.op, ast.And)
        unknown = False
        for value in node.values:
            truth = _constant_truth(value)
            if truth is not None and truth != conjunction:
                return truth
            unknown |= truth is None
        return None if unknown else conjunction
    if isinstance(node, ast.IfExp):
        condition = _constant_truth(node.test)
        if condition is not None:
            return _constant_truth(node.body if condition else node.orelse)
        body = _constant_truth(node.body)
        other = _constant_truth(node.orelse)
        return body if body is not None and body == other else None
    return None


def _constant_expression(node: ast.expr) -> bool:
    """Identify literal-only expressions, including a statically selected branch."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.IfExp):
        condition = _constant_truth(node.test)
        if condition is not None:
            return _constant_expression(node.body if condition else node.orelse)
    if not isinstance(node, (ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare, ast.IfExp,
                             ast.Tuple, ast.List, ast.Set, ast.Dict, ast.Subscript, ast.Slice)):
        return False
    return all(_constant_expression(child) for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr))


@dataclass
class _Command:
    probe: str
    runner: bool
    generation: int | None
    exit_code: int | None = None
    output_digest: str | None = None


@dataclass(frozen=True)
class _WebSearch:
    output: str
    preview: str
    count: int
    generation: int


class _CellExecution:
    def __init__(self, *, capture_output: bool = True, collect_receipts: bool = False) -> None:
        self.finished = asyncio.Event()
        self.collect_receipts = collect_receipts
        self.owner: asyncio.Task[Any] | None = None
        self._capture_output = capture_output
        self._out_lock = threading.Lock()
        self.stdout_chunks: list[str] = []
        self.stdout_buffered = 0
        self.stdout_chars = 0
        self.stderr_chunks: list[str] = []
        self.stderr_buffered = 0
        self.stderr_chars = 0
        self.commands: dict[str, _Command] = {}
        self.commands_clipped = False
        self.runner_digest = None
        self.assertion: str | None = None
        self.assertion_lines: set[int] = set()
        self.assertion_failed = False
        self.assertion_can_verify = False
        self.first_assertion: tuple[int, int] | None = None
        self.body_frame: types.FrameType | None = None
        self.external_verdict = False
        self.rg_mode: str | None = None
        self.search: BashResult | _WebSearch | None = None
        self.search_veto = False

    def owns_search(self) -> bool:
        # Detached tasks and to_thread inherit the context, not ownership.
        return (
            self._capture_output and not self.search_veto and self.owner is not None
            and threading.current_thread() is threading.main_thread() and asyncio.current_task() is self.owner
        )

    def record_search(self, search: BashResult | _WebSearch) -> None:
        if (
            not self.owns_search() or self.search is not None or self.stdout_chars or self.stderr_chars
            or len(search.output) > _DEFAULT_MAX_OUTPUT_CHARS
        ):
            self.search_veto = True
        else:
            self.search = search

    def add_evidence(self, done: dict[str, Any], generation: int | None, *, search_render: str | None = None) -> None:
        commands = list(self.commands.values())
        if commands:
            done["commands"] = [
                {
                    "probe": cmd.probe,
                    "runner": cmd.runner,
                    "exitCode": cmd.exit_code,
                    "fresh": generation is not None and cmd.generation == generation,
                    **({"outputDigest": cmd.output_digest} if cmd.output_digest else {}),
                }
                for cmd in commands
            ]
        if self.commands_clipped:
            done["commandsClipped"] = True

        # A pending, stale or foreign handle cannot certify the cell, but must
        # not erase a completed failure from the legacy aggregate either.
        failed = any(cmd.exit_code not in (None, 0) for cmd in commands)
        incomplete = generation is None or self.commands_clipped or any(
            cmd.exit_code is None or cmd.generation != generation for cmd in commands
        )
        ok = done["status"] == "ok"
        passed = ok and not failed and not incomplete
        if self.runner_digest is not None and (passed or failed):
            done["check"] = {"passed": passed, "probe": self.runner_digest.hexdigest()}

        # Presentation only. Never promote a search to a check or mix it with one.
        search = self.search
        if (
            search is not None and search_render is not None and not self.search_veto and passed
            and not self.assertion and self.runner_digest is None and not self.external_verdict
        ):
            raw = search.output.encode()
            if len(raw) < _SEARCH_MIN_BYTES:
                return
            digest = hashlib.sha256(raw).hexdigest()
            if isinstance(search, _WebSearch):
                if commands or search.generation != generation:
                    return
                preview, count = search.preview, search.count
                if not web_preview_matches(search.output, preview, count):
                    return
                source = {"kind": "web"}
            else:
                if not self.rg_mode or len(commands) != 1 or commands[0].runner or commands[0].output_digest != digest:
                    return
                summary = rg_summary(self.rg_mode, search.output)
                if summary is None:
                    return
                count, files, preview = summary
                source = {"kind": "repo", "files": files}
            size = len(preview.encode())
            if 0 < size <= _SEARCH_PREVIEW_BYTES and size + _SEARCH_MARKER_BYTES < len(raw):
                done["searchOutcome"] = {
                    **source, "complete": True, "count": count, "preview": preview, "outputDigest": digest,
                    "renderDigest": hashlib.sha256(search_render.encode()).hexdigest(),
                }

        # An external verdict cannot supply success. It cannot erase a
        # directly observed failed assertion in the same cell either.
        if not self.assertion or (self.external_verdict and not self.assertion_failed):
            return
        if self.runner_digest is not None:
            # An unrelated cell error or a failed shell isn't an assertion failure.
            if not self.assertion_failed and not (passed and self.assertion_can_verify):
                return
            field = "assertionCheck"
        else:
            if (incomplete and not failed and not self.assertion_failed) or (ok and not self.assertion_can_verify):
                return
            field = "check"
        try:
            cwd = os.getcwd()
        except OSError:
            # A deleted working directory cannot identify an assertion safely.
            return
        # `assert result.exit_code == 0` is only the same check with the same launches.
        scope = "\0".join(("assert", cwd, self.assertion, *(cmd.probe for cmd in commands)))
        probe = hashlib.sha256(scope.encode("utf-8", "surrogatepass")).hexdigest()
        done[field] = {"passed": passed, "probe": probe}

    def record_output(self, stream: str, text: str) -> None:
        if not self._capture_output or not text:
            return
        with self._out_lock:
            if self.search is not None and not self.search_veto:
                # One original str write, optionally followed by print's LF. In
                # particular, print(output[:-1]) can match the bytes by accident.
                output = self.search.output
                if not self.owns_search() or stream != "stdout" or not (
                    (not self.stdout_chars and text is output)
                    or (self.stdout_chars == len(output) and type(text) is str and text == "\n")
                ):
                    self.search_veto = True
            if stream == "stdout":
                self.stdout_chars += len(text)
                remaining = _LAST_OUT_CAP - self.stdout_buffered
                if remaining > 0:
                    chunk = text if len(text) <= remaining else text[:remaining]
                    self.stdout_chunks.append(chunk)
                    self.stdout_buffered += len(chunk)
            elif stream == "stderr":
                self.stderr_chars += len(text)
                remaining = _LAST_OUT_CAP - self.stderr_buffered
                if remaining > 0:
                    chunk = text if len(text) <= remaining else text[:remaining]
                    self.stderr_chunks.append(chunk)
                    self.stderr_buffered += len(chunk)

    def snapshot_captured_output(self) -> tuple[int, str, int, str]:
        with self._out_lock:
            return (
                self.stdout_chars,
                "".join(self.stdout_chunks),
                self.stderr_chars,
                "".join(self.stderr_chunks),
            )

    def clear_captured_output(self) -> None:
        with self._out_lock:
            self._capture_output = False
            self.search = None
            self.stdout_chunks.clear()
            self.stdout_buffered = 0
            self.stderr_chunks.clear()
            self.stderr_buffered = 0


# Asyncio tasks copy cell context at creation, so detached tasks retain their
# output attribution and completion barrier. Threads start with a fresh context.
_current_cell: contextvars.ContextVar[str | None] = contextvars.ContextVar("_current_cell", default=None)
_current_cell_execution: contextvars.ContextVar[_CellExecution | None] = contextvars.ContextVar(
    "_current_cell_execution", default=None
)
# Running cell body tasks by request id. A backgrounded cell keeps its entry
# while a newer cell runs beside it; both share the loop at await points.
_active: dict[str, asyncio.Task[Any]] = {}
_interrupted: set[str] = set()
_cell_counter = 0
_pending_host: dict[str, "asyncio.Future[dict[str, Any]]"] = {}
# Synchronous host requests by id: [reply-ready event, reply]. The reader
# thread fills them directly, so a blocked loop thread is no obstacle.
_pending_host_sync: dict[str, list[Any]] = {}
_host_sync_closed = False
# Set on the loop thread once stdin hits EOF or a shutdown request arrives; no
# host reply can arrive after that, so waiting (and future) host_request calls fail.
_host_closed = False

# In-flight dedicated-lane MCP status requests (the eager settle and the
# connections view ride this lane): the serve loop hands them off instead of
# awaiting them inline, so a hanging server bounds its own request while the
# execution queue stays free for the user's cells. Shutdown cancels the set
# before closing the MCP registry.
_mcp_status_tasks: "set[asyncio.Task[None]]" = set()

# Interrupt bookkeeping shared between the reader thread and the loop thread.
_interrupt_lock = threading.Lock()
_inflight: set[str] = set()
_pending_interrupts: dict[str, Any] = {"ids": set(), "any": False}
# Requests awaiting delivery by the SIGINT handler. A set, not one slot:
# the host stops every running cell at once, and SIGINTs sent before the
# handler runs coalesce into one handler call.
_sigint_targets: set[str] = set()
_finishing_rid: str | None = None
_handoff_interrupted: set[str] = set()
# Execute handlers run as tasks so a new cell can start while a backgrounded
# one waits at an await point; shutdown cancels the set.
_cell_tasks: "set[asyncio.Task[None]]" = set()
# The request behind each running cell's `<cell-N>` code file: names the cell
# that holds the kernel in a KernelBusy refusal.
_cell_files: dict[str, str] = {}
# Bounded history of finished `<cell-N>` linecache entries so cross-cell
# tracebacks remain readable without unbounded kernel lifetime growth.
_CELL_SOURCE_MAX_ENTRIES = 256
_CELL_SOURCE_MAX_BYTES = 4 * 1024 * 1024
_cell_source_sizes: OrderedDict[str, int] = OrderedDict()
_cell_source_bytes = 0
# How long a new cell waits for a running cell's synchronous code to reach
# an await point before the kernel refuses it.
_SYNC_CELL_ADMISSION_WAIT_S = 5.0
_KERNEL_BUSY_SYNC_CELL = (
    "cell '{holder}' is running blocking code and holds the kernel, so this cell did not run. "
    'Retry with `stop_cell: "{holder}"` to stop it and run this cell.'
)
_KERNEL_BUSY_UNKNOWN_CELL = (
    "a backgrounded cell is running blocking code and holds the kernel, so this cell did not run. "
    "Retry with `stop_cell` set to the cell id from its auto-background notice to stop it and run this cell."
)


def _send(event: dict[str, Any]) -> None:
    """Write one protocol frame; the locked single write keeps frames atomic.

    The frame is atomic against the interrupt path too: SIGINT is blocked on
    the main thread for the write, so an abort signal that
    arrives meanwhile stays pending and lands after the last byte. Without
    that mask, a KeyboardInterrupt raised inside the write loop leaves a
    partial frame on the wire, and the next frame's bytes complete a corrupt
    line that the host answers by replacing the kernel. The interrupt path
    targets the main thread, so other threads need no mask; platforms without
    `pthread_sigmask` (Windows) park the Python SIGINT handler across the
    write and re-deliver any deferred interrupt once the frame finishes.
    """
    data = (json.dumps(event, separators=(",", ":")) + "\n").encode()
    on_main = threading.current_thread() is threading.main_thread()
    mask_sigint = on_main and hasattr(signal, "pthread_sigmask")
    defer_sigint = (
        on_main
        and not mask_sigint
        and hasattr(signal, "signal")
        and hasattr(signal, "SIGINT")
    )
    deferred = False
    deferred_frame: types.FrameType | None = None
    previous_handler: Any = None
    with _write_lock:
        view = memoryview(data)
        previous_mask = (
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT}) if mask_sigint else None
        )
        if defer_sigint:

            def _defer_sigint(signum: int, frame: types.FrameType | None) -> None:
                nonlocal deferred, deferred_frame
                deferred = True
                deferred_frame = frame

            previous_handler = signal.signal(signal.SIGINT, _defer_sigint)
        try:
            while view:
                view = view[os.write(_protocol_fd, view) :]
        except OSError as err:
            try:
                os.write(_host_stderr_fd, f"rlm.repl: dropped protocol frame: {err}\n".encode())
            except OSError:
                pass
        finally:
            if previous_mask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
            if defer_sigint and previous_handler is not None:
                signal.signal(signal.SIGINT, previous_handler)
    if deferred:
        if callable(previous_handler):
            previous_handler(signal.SIGINT, deferred_frame)
        elif previous_handler is not getattr(signal, "SIG_IGN", None):
            _thread.interrupt_main()


def _check_payload(event: str, data: dict[str, Any]) -> None:
    """Fail the calling cell when a `data` payload would not fit one protocol frame.

    Strict-dumps validation: default allow_nan=True would let NaN/Infinity
    serialize as non-JSON text and tear the host's protocol framing (a
    non-serializable value raises TypeError here before any bytes are
    written, so NaN is the only corruption vector). The encoded length
    enforces the frame cap; _send re-serializes.
    """
    if len(json.dumps(data, allow_nan=False)) > _PAYLOAD_CAP:
        raise ValueError(f"{event} payload exceeds the {_PAYLOAD_CAP}-character frame cap")


def emit(data: dict[str, Any]) -> None:
    """Ship one display event carrying a dict of MIME type -> JSON payload.

    Thread-safe; the event is tagged with the cell running at call time.
    """
    if not isinstance(data, dict) or not data or not all(isinstance(k, str) for k in data):
        raise TypeError("emit() requires a non-empty dict keyed by MIME type strings")
    _check_payload("display", data)
    if (cell := _current_cell_execution.get()) and not data.keys() <= _ACTIVITY_MIMES:
        cell.search_veto = True
    _send({"event": "display", "id": _current_cell.get(), "data": data})


def is_active() -> bool:
    """True when this process serves the repl protocol (not merely imported)."""
    return _protocol_fd >= 0


def _record_web_search(text: str, preview: str, count: int) -> None:
    """Observe a producer's complete result, not a claim inferred from arbitrary stdout."""
    cell = _current_cell_execution.get()
    if cell is None or cell.finished.is_set():
        return
    if (
        cell.commands or type(count) is not int or not 1 <= count <= 20
        or type(text) is not str or len(text) > _DEFAULT_MAX_OUTPUT_CHARS
        or type(preview) is not str or len(preview) > _SEARCH_PREVIEW_BYTES
        or "\ufffd" in text or not text.replace("\n", "").isprintable()
    ):
        cell.search_veto = True
        return
    cell.record_search(_WebSearch(text, preview, count, file_guard.write_generation()))


def _is_test_command(command: str) -> bool:
    stripped = command.strip(" \t")
    return bool(_TEST_COMMAND.fullmatch(stripped) and not _DRY_RUN.search(stripped))


def record_launch(
    activity_id: str, command: str, generation: int, *,
    launch_cwd: str, prior_overlap: bool, rg_configured: bool | None = None,
) -> str | None:
    """Register a shell and return its probe for late failure reporting if it is a test."""
    runner = _is_test_command(command)
    # Neither a launch cwd nor a shell argv entry can contain NUL.
    raw = f"{launch_cwd}\0{command}".encode("utf-8", "surrogatepass")
    probe = hashlib.sha256(raw).hexdigest()
    cell = _current_cell_execution.get()
    if cell is None or cell.finished.is_set():
        # Inherited contexts cannot certify success, but can still report a late failure.
        return probe if runner else None
    if len(cell.commands) >= _MAX_COMMANDS:
        cell.commands_clipped = True
    else:
        if rg_configured is not None and not runner and not cell.commands and cell.owns_search():
            cell.rg_mode = rg_mode(command, configured=rg_configured)
        # An earlier opaque shell can write after the test reads its inputs.
        # Launch order alone is not a fence; require its terminal await first.
        overlap = runner and (
            prior_overlap or any(not cmd.runner and cmd.exit_code is None for cmd in cell.commands.values())
        )
        cell.commands[activity_id] = _Command(probe, runner, None if overlap else generation)
        if runner:
            if cell.runner_digest is None:
                cell.runner_digest = hashlib.sha256()
            else:
                cell.runner_digest.update(b"\0")
            cell.runner_digest.update(raw)
    return probe if runner else None


def record_check(
    activity_id: str | None, *, exit_code: int | None = None, output: str | None = None, result: BashResult | None = None
) -> bool:
    """Only a terminal await supplies an exit. Failed launches have no activity ID."""
    cell = _current_cell_execution.get()
    if cell is None or cell.finished.is_set():
        return False
    cmd = cell.commands.get(activity_id) if activity_id is not None else None
    if cmd is None:
        cell.commands_clipped = True
        return False
    if exit_code is not None:
        if cmd.exit_code is None and cell.first_assertion and cell.assertion_can_verify:
            # Even a passing test can rewrite an artifact. Only processes
            # joined before the first assertion leave its evidence current.
            # A trailing expression has no body frame.
            frame = cell.body_frame
            line, col = cell.first_assertion
            before = frame is not None and frame.f_lineno is not None and frame.f_lineno < line
            if frame is not None and frame.f_lineno == line and col:
                pos = inspect.getframeinfo(frame, context=0).positions
                before = bool(pos and pos.end_lineno == line and pos.end_col_offset is not None and pos.end_col_offset <= col)
            if not before:
                cell.assertion_can_verify = False
        cmd.exit_code = exit_code
        if output is not None:
            cmd.output_digest = hashlib.sha256(output.encode("utf-8")).hexdigest()
    if cell.rg_mode is not None:
        if (
            len(cell.commands) == 1 and exit_code == 0 and type(result) is BashResult
            and type(output) is str and output is result.output
        ):
            cell.record_search(result)
        else:
            cell.search_veto = True
    return True


def current_cell_id() -> str | None:
    """The id of the cell whose code (or a task it started) is running here."""
    return _current_cell.get()


def current_cell_completion_context() -> tuple[asyncio.Event, asyncio.Task[Any] | None] | None:
    """Return the calling cell's completion barrier and owning execution task."""
    execution = _current_cell_execution.get()
    if execution is None:
        return None
    return execution.finished, execution.owner


def active_cell_task() -> asyncio.Task[Any] | None:
    """A live cell body task, the newest when cells run side by side, or None
    between cells (global state, not the cell contextvar — detached tasks keep
    stale context copies)."""
    with _interrupt_lock:
        tasks = list(_active.values())
    return next((task for task in reversed(tasks) if not task.done()), None)


def _loop_cell_files() -> list[str]:
    """The `<cell-N>` code files on the loop thread's stack, innermost first.

    A cell waiting at an await point has no frame on the main thread's
    stack; a cell running synchronous code (or blocked in a sync call) does.
    Read from the reader thread, so the answer is a snapshot.
    """
    files: list[str] = []
    frame = sys._current_frames().get(threading.main_thread().ident)  # noqa: SLF001
    while frame is not None:
        if frame.f_code.co_filename.startswith("<cell-"):
            files.append(frame.f_code.co_filename)
        frame = frame.f_back
    return files


def _beside_sync_cell() -> bool:
    """Whether a cell is running and the loop thread is inside cell code."""
    with _interrupt_lock:
        if not _active:
            return False
    return bool(_loop_cell_files())


def _kernel_busy_message() -> str:
    """The refusal naming the cell whose code holds the loop thread.

    The outermost running cell's frame names it: inner frames can belong to
    functions defined by earlier cells, finished or still running.
    """
    files = _loop_cell_files()
    with _interrupt_lock:
        holders = [_cell_files[name] for name in files if name in _cell_files]
    if not holders:
        return _KERNEL_BUSY_UNKNOWN_CELL
    return _KERNEL_BUSY_SYNC_CELL.format(holder=holders[-1])


def _admit_beside_sync_cell(req: dict[str, Any], queue: asyncio.Queue[dict[str, Any]]) -> None:
    """The one guard on concurrent cells, on its own thread.

    The loop thread is inside a running cell's synchronous code, so a new
    cell cannot start until that code reaches an await point. Wait a bounded
    time for it, then refuse instead of queueing behind code that may never
    yield. An interrupt for the waiting cell ends the wait at once.
    """
    assert _loop is not None
    rid = req["id"]
    deadline = time.monotonic() + _SYNC_CELL_ADMISSION_WAIT_S
    while _beside_sync_cell():
        with _interrupt_lock:
            interrupted = rid in _pending_interrupts["ids"]
        if interrupted or time.monotonic() >= deadline:
            _finish_request(rid)
            if interrupted:
                _send({"event": "error", "id": rid, "ename": "KeyboardInterrupt", "evalue": "", "traceback": ["KeyboardInterrupt\n"]})
            else:
                _send({"event": "error", "id": rid, "ename": "KernelBusy", "evalue": _kernel_busy_message(), "traceback": []})
            _send({"event": "done", "id": rid, "status": "error"})
            return
        time.sleep(0.02)
    _loop.call_soon_threadsafe(queue.put_nowait, req)


def _accept_collect_receipts() -> bool:
    execution = _current_cell_execution.get()
    return execution is not None and execution.collect_receipts and not execution.finished.is_set()


def _collect_receipt(cell: str, request: str, *, delivered: bool) -> None:
    _send({"event": "collect_receipt", "id": cell, "requestId": request, "delivered": delivered})


async def host_request(data: dict[str, Any]) -> dict[str, Any]:
    """Send one typed request to the host and await its raw reply dict."""
    if _loop is None:
        raise RuntimeError("repl runtime is not serving")
    if _host_closed:
        raise RuntimeError("host connection closed; host_request cannot be answered")
    _check_payload("host_request", data)
    if data.get("type") in ("rlm.query", "rlm.map", "verify_begin") and (cell := _current_cell_execution.get()):
        cell.external_verdict = True
    rid = uuid.uuid4().hex
    future: asyncio.Future[dict[str, Any]] = _loop.create_future()
    _pending_host[rid] = future
    try:
        _send({"event": "host_request", "id": rid, "data": data})
        reply = await future
        if data.get("type") == "rlm.collect" and isinstance(body := reply.get("result"), dict):
            # Never let a response claim delivery of a different request.
            if body.get("collectReceipt") != rid:
                body.pop("collectReceipt", None)
        return reply
    except asyncio.CancelledError:
        # A timed-out gather may leave its creating cell alive. Explicitly
        # release the pending collection instead of holding notices until done.
        if data.get("type") == "rlm.collect" and data.get("acceptReceipt") and _accept_collect_receipts():
            if cell := current_cell_id():
                _collect_receipt(cell, rid, delivered=False)
        raise
    finally:
        _pending_host.pop(rid, None)


def host_request_sync(data: dict[str, Any]) -> dict[str, Any]:
    """Send one typed request to the host and block until its raw reply.

    For synchronous APIs (a harness write in a cell): the reader thread
    resolves the reply without the event loop, so blocking the loop thread
    here cannot deadlock."""
    if _loop is None:
        raise RuntimeError("repl runtime is not serving")
    if _host_closed:
        raise RuntimeError("host connection closed; host_request cannot be answered")
    _check_payload("host_request", data)
    rid = uuid.uuid4().hex
    slot: list[Any] = [threading.Event(), None]
    _pending_host_sync[rid] = slot
    try:
        if _host_sync_closed:
            raise RuntimeError("host connection closed; host_request cannot be answered")
        _send({"event": "host_request", "id": rid, "data": data})
        slot[0].wait()
        return slot[1]
    finally:
        _pending_host_sync.pop(rid, None)


def _fail_pending_sync_host_requests() -> None:
    """Reader-thread half of teardown for synchronous waiters: no reply can
    arrive anymore, and their thread may be the loop thread itself."""
    global _host_sync_closed
    _host_sync_closed = True
    for slot in list(_pending_host_sync.values()):
        if slot[0].is_set():
            continue  # its reply already arrived
        slot[1] = {"status": "error", "error": "host connection closed; host_request cannot be answered"}
        slot[0].set()


def _fail_pending_host_requests() -> None:
    """Loop-thread half of teardown: no host reply can arrive anymore, so every
    awaiting cell must unblock or the queued shutdown would never be served."""
    global _host_closed
    _host_closed = True
    for future in _pending_host.values():
        if not future.done():
            future.set_exception(RuntimeError("host connection closed; host_request cannot be answered"))


def teardown_started() -> bool:
    """Whether the kernel's shutdown teardown already began: an explicit
    shutdown request or a host EOF, both of which set the flag BEFORE any
    pending host request is failed (the loop thread's teardown half), so a
    transport failure that arrives after it is host loss, not a business
    verdict. The flag is set only on the kernel's real shutdown path, never
    by an exception handler."""
    return _host_closed


def _resolve_host_reply(rid: str, data: dict[str, Any]) -> None:
    """Reader-thread half of the host bridge; late/unknown replies are dropped."""
    assert _loop is not None
    slot = _pending_host_sync.get(rid)
    if slot is not None:
        slot[1] = data
        slot[0].set()
        return

    def deliver() -> None:
        future = _pending_host.get(rid)
        if future is not None and not future.done():
            future.set_result(data)

    _loop.call_soon_threadsafe(deliver)


class _Pump:
    """Reads one captured-output pipe and ships its bytes as stream events."""

    def __init__(self, read_fd: int, write_fd: int, stream: str) -> None:
        self._read_fd = read_fd
        # Private write end: a cell closing/reclaiming fd 1/2 cannot hijack drain tokens.
        self._token_fd = os.dup(write_fd)
        self._stream = stream
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._lock = threading.Lock()
        self._watch: tuple[bytes, threading.Event] | None = None
        self._buf = b""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def drain(self) -> None:
        """Block until every byte written to the fd so far has been shipped."""
        token = b"\xff<drain:" + uuid.uuid4().hex.encode() + b">\xff"
        seen = threading.Event()
        with self._lock:
            self._watch = (token, seen)
        try:
            os.write(self._token_fd, token)
            # Backstop only: a dead pump (read end closed under it) can never set seen.
            while not seen.wait(0.1):
                if not self._thread.is_alive():
                    return
        except OSError:
            return
        finally:
            with self._lock:
                self._watch = None

    def _run(self) -> None:
        while True:
            try:
                chunk = os.read(self._read_fd, 65536)
            except OSError:
                break
            if not chunk:
                break
            self._feed(chunk)

    def _feed(self, chunk: bytes) -> None:
        data = self._buf + chunk
        self._buf = b""
        with self._lock:
            watch = self._watch
        if watch is None:
            self._emit(data)
            return
        token, seen = watch
        while True:
            i = data.find(token)
            if i == -1:
                break
            self._emit(data[:i])
            self._finish_decode()
            seen.set()
            data = data[i + len(token) :]
        # Hold back a tail that could be the start of a token split across reads.
        hold = 0
        for k in range(min(len(data), len(token) - 1), 0, -1):
            if data.endswith(token[:k]):
                hold = k
                break
        if hold:
            self._buf = data[len(data) - hold :]
            data = data[: len(data) - hold]
        self._emit(data)

    def _emit(self, data: bytes) -> None:
        if not data:
            return
        text = self._decoder.decode(data)
        if text:
            # Raw fd bytes have no provable owner (os.write, C extensions,
            # subprocesses, threads from earlier cells): never credit a cell.
            _send({"event": self._stream, "id": None, "text": text})

    def _finish_decode(self) -> None:
        text = self._decoder.decode(b"", final=True)
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        if text:
            _send({"event": self._stream, "id": None, "text": text})


class _TaggedBuffer(io.RawIOBase):
    """Binary proxy for _TaggedWriter.buffer: bytes go to the raw fd channel.

    Byte ownership cannot be proven at this layer, so buffer writes ride the
    captured pipe and surface as id:null stream events (drained before done
    like any other raw fd write).
    """

    def __init__(self, fallback_fd: int) -> None:
        self._fallback_fd = fallback_fd

    def write(self, data: Any) -> int:
        # memoryview (unlike bytes()) rejects int, matching a real buffer's TypeError.
        view = memoryview(data).cast("B")
        total = len(view)
        # Pipe writes can be short for payloads above the pipe capacity.
        while view:
            view = view[os.write(self._fallback_fd, view) :]
        return total

    def flush(self) -> None:
        pass

    def fileno(self) -> int:
        return self._fallback_fd

    def writable(self) -> bool:
        return True


class _TaggedWriter(io.TextIOBase):
    """sys.stdout/sys.stderr replacement tagging writes with the writer's cell id.

    Python-level writes carry write-time provenance from the _current_cell
    contextvar (asyncio tasks inherit the spawning cell's id; user threads see
    None) and ship straight to the protocol, bypassing the fd pipe. fileno()
    and .buffer expose the captured pipe so subprocesses, C-level writers, and
    sys.stdout.buffer.write() keep working through the raw channel
    (null-attributed).
    """

    def __init__(self, stream: str, fallback_fd: int) -> None:
        self._stream = stream
        self._fallback_fd = fallback_fd
        # Keeps one write()'s frames contiguous under concurrent writers.
        self._frame_lock = threading.Lock()
        self._buffer = _TaggedBuffer(fallback_fd)

    def write(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError(f"write() argument must be str, not {type(text).__name__}")
        if text:
            cell_id = _current_cell.get()
            execution = _current_cell_execution.get()
            if execution is not None:
                execution.record_output(self._stream, text)
            with self._frame_lock:
                for start in range(0, len(text), _STREAM_FRAME_TEXT_CAP):
                    _send(
                        {
                            "event": self._stream,
                            "id": cell_id,
                            "text": text[start : start + _STREAM_FRAME_TEXT_CAP],
                        }
                    )
        return len(text)

    def flush(self) -> None:
        pass

    def fileno(self) -> int:
        return self._fallback_fd

    def writable(self) -> bool:
        return True

    @property
    def buffer(self) -> _TaggedBuffer:
        return self._buffer

    @property
    def encoding(self) -> str:
        return "utf-8"

    @property
    def errors(self) -> str:
        return "replace"


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    """Retrieve a killed task's exception so no never-retrieved noise is logged."""
    if not task.cancelled():
        task.exception()


def _sigint_handler(signum: int, frame: types.FrameType | None) -> None:
    # Handler runs in the main (loop) thread: current_task is whose step the signal interrupted.
    running = asyncio.current_task(_loop) if _loop is not None else None
    raise_now = False
    # No lock (the main thread may hold it). A nested SIGINT can raise through
    # this handler, so leave each target pending until delivery. Never clear
    # the whole set: the reader may have added more targets in the meantime.
    for target in tuple(_sigint_targets):
        if target not in _sigint_targets:
            continue  # A nested handler consumed this snapshot entry.
        task = _active.get(target)
        if task is None or task.done():
            if task is not None:
                # Handoff: the task is done but _run_guarded's finally has not run
                # yet, so the main thread may be inside loop internals where raising
                # would kill the serve loop. Record it; the finishing phase consumes it.
                _handoff_interrupted.add(target)
            elif target == _finishing_rid:
                # Post-run repr/drain is synchronous main-thread work: raise into it.
                raise_now = True
            _sigint_targets.discard(target)
            continue
        _interrupted.add(target)
        if running is task:
            # The active request's own step (sync bytecode or an EINTR-woken syscall): raise into it.
            raise_now = True
            _sigint_targets.discard(target)
            continue
        # A nested handler can also deliver this target during task.done().
        if target not in _sigint_targets:
            continue
        # Loop idle in select() or another task mid-step: cancel the active task (same thread, safe).
        task.cancel()
        _sigint_targets.discard(target)
        if (
            running is not None
            and running is not _serve_task
            and running not in _cell_tasks
            and running not in _active.values()
        ):
            # A background task blocked in sync code occupies the only thread and would keep the
            # cancel from ever running: raise into it to unwind its step; it dies with the KI.
            # Another cell's body is never such a task: the cancel runs when that cell yields.
            running.add_done_callback(_consume_task_exception)
            raise_now = True
    if raise_now:
        raise KeyboardInterrupt


def _request_interrupt(target: str | None) -> None:
    """Deliver an interrupt now, or park it for the request it targets.

    Runs on the reader thread. Without a target id the interrupt applies to
    the newest running request, else to the next queued one; with a target id
    it applies to that request only. A request finishing its post-run repr/drain
    is still interrupted (never parked: parking would hit the NEXT request).
    Interrupts for finished or unknown requests are dropped.
    """
    with _interrupt_lock:
        rid = next(reversed(_active), None) if target is None else target
        task = _active.get(rid) if rid is not None else None
        if task is not None:
            # Active, or in the done-task handoff before _run_guarded's finally:
            # either way the rid still owns the interrupt (parking here would
            # leak it onto the next request); the handler decides delivery.
            _sigint_targets.add(rid)
        elif _finishing_rid is not None and (target is None or target == _finishing_rid):
            _sigint_targets.add(_finishing_rid)
        elif target is not None:
            if target in _inflight:
                _pending_interrupts["ids"].add(target)
            return
        elif _inflight:
            _pending_interrupts["any"] = True
            return
        else:
            return
    # SIGINT must land on the main thread, where cells execute. POSIX sends it
    # via signal.pthread_kill; Windows lacks pthread_kill, so _thread.interrupt_main
    # trips the same main-thread _sigint_handler (breaking pure-Python sync cells
    # and the finishing repr/drain while preserving _sigint_targets revalidation
    # and snapshot/restore SIGINT parking). It only sets the pending flag, so a
    # blocking call such as time.sleep breaks only once it returns.
    if hasattr(signal, "pthread_kill"):
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
    else:
        _thread.interrupt_main()
    if _loop is not None:
        # Wake the selector so a cancel scheduled by the handler runs promptly.
        _loop.call_soon_threadsafe(lambda: None)


def _consume_pending_interrupt(rid: str) -> bool:
    """Check-and-clear any interrupt parked for this request."""
    pending = _pending_interrupts["any"] or rid in _pending_interrupts["ids"]
    _pending_interrupts["any"] = False
    _pending_interrupts["ids"].discard(rid)
    return pending


def _consume_handoff_interrupt(rid: str) -> bool:
    """Check-and-clear an interrupt that landed in the done-task handoff."""
    with _interrupt_lock:
        pending = rid in _handoff_interrupted
        _handoff_interrupted.discard(rid)
        return pending


def _finish_locked(rid: str) -> None:
    """Drop a finished request; a parked untargeted interrupt survives while others are inflight."""
    global _finishing_rid
    if _finishing_rid == rid:
        _finishing_rid = None
    # An unconsumed handoff interrupt dies with its request (state requests
    # have no cancellable post-run work); it must never hit the next request.
    _handoff_interrupted.discard(rid)
    _interrupted.discard(rid)
    # Drop any undelivered target (e.g. SIGINT parked during a state commit)
    # so a delayed signal cannot interrupt a later request reusing this id.
    _sigint_targets.discard(rid)
    _inflight.discard(rid)
    _pending_interrupts["ids"].discard(rid)
    if not _inflight:
        _pending_interrupts["any"] = False


def _finish_request(rid: str) -> None:
    with _interrupt_lock:
        _finish_locked(rid)


_RUNTIME_FILE = __file__


def _cell_stack(stack: traceback.StackSummary) -> traceback.StackSummary | None:
    """Frames from the first cell frame on, minus runtime-internal frames.

    Returns None when no cell frame exists (e.g. a compile-time SyntaxError).
    """
    start = next((i for i, f in enumerate(stack) if f.filename.startswith("<cell-")), None)
    if start is None:
        return None
    return traceback.StackSummary.from_list([f for f in stack[start:] if f.filename != _RUNTIME_FILE])


def _safe_str(exc: BaseException) -> str:
    try:
        return str(exc)
    except BaseException:  # noqa: BLE001 - a broken __str__ must not kill the runtime
        return "<exception str() failed>"


def _cap_text(text: str) -> str:
    if len(text) > _RESULT_TEXT_CAP:
        return text[:_RESULT_TEXT_CAP] + _RESULT_TRUNCATION_MARKER
    return text


def _cap_traceback_lines(lines: list[str]) -> list[str]:
    """Bound the aggregate, not just each entry: an exception chain can carry
    thousands of entries, and per-entry caps alone would still let one error
    event exceed the host's protocol line limit. Keep the newest entries — the
    outermost exception carries the actionable failure — and lead with a
    truncation marker."""
    total = sum(len(line) for line in lines)
    if total <= _RESULT_TEXT_CAP:
        return lines
    kept: list[str] = []
    remaining = _RESULT_TEXT_CAP
    for line in reversed(lines):
        if len(line) > remaining:
            if not kept:
                # Never drop the newest entry: it names the raised exception.
                kept.append(line)
            break
        kept.append(line)
        remaining -= len(line)
    kept.reverse()
    kept.insert(
        0,
        f"[... traceback truncated: kept the newest {len(kept)} of {len(lines)} entries "
        f"to fit {_RESULT_TEXT_CAP} characters ...]\n",
    )
    return kept


def _error_event(cell_id: str, exc: BaseException) -> dict[str, Any]:
    # Defer source reads until runtime-internal frames have been filtered, so
    # formatting an error does not report those reads as user file activity.
    # No cell frame (e.g. SyntaxError): exception-only keeps filename, source, and caret.
    te = traceback.TracebackException.from_exception(exc, lookup_lines=False)
    stack = _cell_stack(te.stack)
    if (
        isinstance(exc, AssertionError) and stack and len(stack) == 1
        and stack[0].name == "<module>" and (cell := _current_cell_execution.get())
        and stack[0].lineno in cell.assertion_lines
    ):
        cell.assertion_failed = True
    if stack is None:
        lines = traceback.format_exception_only(type(exc), exc)
    else:
        te.stack = stack
        lines = list(te.format())
    return {
        "event": "error",
        "id": cell_id,
        "ename": type(exc).__name__,
        "evalue": _cap_text(_safe_str(exc)),
        "traceback": _cap_traceback_lines([_cap_text(line) for line in lines]),
    }


def _interrupt_event(cell_id: str, exc: BaseException) -> dict[str, Any]:
    """Report a cancelled await-suspended cell as a KeyboardInterrupt."""
    stack = _cell_stack(traceback.extract_tb(exc.__traceback__))
    lines = []
    if stack:
        lines = ["Traceback (most recent call last):\n"]
        lines.extend(stack.format())
    lines.append("KeyboardInterrupt\n")
    return {"event": "error", "id": cell_id, "ename": "KeyboardInterrupt", "evalue": "", "traceback": lines}


def _prune_cell_source_cache_locked() -> None:
    global _cell_source_bytes
    if len(_cell_source_sizes) <= _CELL_SOURCE_MAX_ENTRIES and _cell_source_bytes <= _CELL_SOURCE_MAX_BYTES:
        return
    for cached_name in list(_cell_source_sizes.keys()):
        if len(_cell_source_sizes) <= _CELL_SOURCE_MAX_ENTRIES and _cell_source_bytes <= _CELL_SOURCE_MAX_BYTES:
            break
        if cached_name in _cell_files:
            continue
        _cell_source_bytes -= _cell_source_sizes.pop(cached_name)
        linecache.cache.pop(cached_name, None)


def _record_cell_source(filename: str, code: str) -> None:
    global _cell_source_bytes
    linecache.cache[filename] = (len(code), None, code.splitlines(keepends=True), filename)
    with _interrupt_lock:
        old = _cell_source_sizes.pop(filename, 0)
        _cell_source_bytes += len(code) - old
        _cell_source_sizes[filename] = len(code)
        _prune_cell_source_cache_locked()


def _compile_cell(code: str, filename: str) -> tuple[list[types.CodeType], bool]:
    """Compile a cell; a trailing expression compiles separately in eval mode."""
    _record_cell_source(code=code, filename=filename)
    tree = ast.parse(code, filename)
    if __debug__ and "assert" in code and (cell := _current_cell_execution.get()):
        # Top-level assertions must execute for the cell to return successfully.
        checks = [stmt for stmt in tree.body if isinstance(stmt, ast.Assert)]
        if checks:
            cell.assertion_lines = {stmt.lineno for stmt in checks}
            cell.first_assertion = (checks[0].lineno, checks[0].col_offset)
            cell.assertion = "\n".join(ast.dump(stmt.test) for stmt in checks)
            cell.assertion_can_verify = any(
                _constant_truth(stmt.test) is not True and not _constant_expression(stmt.test) for stmt in checks
            ) and not _has_live_opaque_shell()
    trailing: ast.Expression | None = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        trailing = ast.Expression(tree.body.pop().value)
    flags = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
    codes: list[types.CodeType] = []
    if tree.body:
        codes.append(compile(tree, filename, "exec", flags=flags, dont_inherit=True))
    if trailing is not None:
        codes.append(compile(trailing, filename, "eval", flags=flags, dont_inherit=True))
    return codes, trailing is not None


class _CellSystemExit:
    __slots__ = ("exc",)

    def __init__(self, exc: SystemExit) -> None:
        self.exc = exc


async def _run_codes(codes: list[types.CodeType], ns: dict[str, Any]) -> Any:
    value: Any = None
    try:
        for code_obj in codes:
            value = eval(code_obj, ns)  # noqa: S307 - executing the model's cell is the runtime's job
            if code_obj.co_flags & inspect.CO_COROUTINE:
                cell = _current_cell_execution.get()
                if code_obj is codes[0] and cell is not None and cell.first_assertion:
                    cell.body_frame = value.cr_frame
                    try:
                        value = await value
                    finally:
                        cell.body_frame = None
                else:
                    value = await value
    except SystemExit as exc:
        return _CellSystemExit(exc)
    return value


async def _run_guarded(task: asyncio.Task[Any], rid: str) -> tuple[str, Any, dict[str, Any] | None]:
    """Await a request task; returns (status, value, error event or None)."""
    with _interrupt_lock:
        _interrupted.discard(rid)
        _active[rid] = task
        if _consume_pending_interrupt(rid):
            # Interrupt parked before activation: cancel before the first step.
            _interrupted.add(rid)
            task.cancel()
    try:
        value = await task
        if isinstance(value, _CellSystemExit):
            return "error", None, _error_event(rid, value.exc)
        return "ok", value, None
    except asyncio.CancelledError as exc:
        if rid in _interrupted:
            return "error", None, _interrupt_event(rid, exc)
        return "error", None, _error_event(rid, exc)
    except BaseException as exc:  # noqa: BLE001 - every cell failure becomes an error event
        return "error", None, _error_event(rid, exc)
    finally:
        with _interrupt_lock:
            global _finishing_rid
            # The rid stays inflight and interrupt-targetable through the
            # post-run repr/drain; the handler closes the window via _finish_request.
            # Set before clearing _active: the lock-free handler must always see
            # the rid in one of the two slots, never a torn in-between state.
            _finishing_rid = rid
            _active.pop(rid, None)


async def _handle_execute(req: dict[str, Any], ns: dict[str, Any]) -> None:
    global _cell_counter
    # The runtime's OWN bootstrap execute never counts as the host's
    # release: the provisioner sends it after every restore attempt
    # (a refused restore included), so arming on it would collect
    # persisted runs before the host's gates permitted any command.
    runtime_bootstrap = bool(req.get("runtime_bootstrap"))
    if not runtime_bootstrap:
        # The first executed command the host dispatches is the
        # factory arm's release: no restore ran (a fresh namespace)
        # or the restore already proved itself, and the host only
        # dispatches past the gates it owns — the persisted runs may
        # arm now that execution is permitted. This replaces the
        # boot-time arm (a reader boot that never executes must never
        # collect runs).
        from .factory import boot_arm_persisted_runs

        boot_arm_persisted_runs()
    cell_id = req["id"]
    _cell_counter += 1
    filename = f"<cell-{_cell_counter}>"
    with _interrupt_lock:
        _cell_files[filename] = cell_id
    raw_cap = req.get("max_output_chars")
    if isinstance(raw_cap, int) and not isinstance(raw_cap, bool) and raw_cap >= 0:
        max_output_chars = raw_cap
    else:
        max_output_chars = _DEFAULT_MAX_OUTPUT_CHARS
    execution = _CellExecution(
        capture_output=not runtime_bootstrap, collect_receipts=req.get("collectReceipts") is True,
    )
    cell_token = _current_cell.set(cell_id)
    execution_token = _current_cell_execution.set(execution)
    suppress_token = file_guard.enter_suppress() if runtime_bootstrap else None
    try:
        codes, has_trailing = _compile_cell(req["code"], filename)
        assert _loop is not None
        task = _loop.create_task(_run_codes(codes, ns))
        execution.owner = task
        status, value, error = await _run_guarded(task, cell_id)
        task = None
        result_text: str | None = None
        search_render: str | None = None
        try:
            if _consume_handoff_interrupt(cell_id) and status == "ok":
                # SIGINT landed between the task's completion and the finishing
                # phase: it targeted this request, so cancel its remaining work.
                status, error = "error", _error_event(cell_id, KeyboardInterrupt())
            if status == "ok" and has_trailing and value is not None:
                try:
                    ns["_"] = value
                    result_text = repr(value)
                    search = execution.search
                    if search is not None and not execution.stdout_chars and (
                        value is search.output
                        or (type(search) is BashResult and value is search and BashResult.__repr__ is _BASH_RESULT_REPR)
                    ):
                        search_render = result_text
                except BaseException as exc:  # noqa: BLE001 - a broken __repr__ is a cell error
                    status, error = "error", _error_event(cell_id, exc)
            value = None
            if result_text is not None:
                result_text = _cap_text(result_text)
            _drain_output()
            if not runtime_bootstrap:
                stdout_chars, stdout_full, stderr_chars, stderr_full = (
                    execution.snapshot_captured_output()
                )
                if execution.search is not None and result_text is None and stdout_chars:
                    search_render = stdout_full
                if search_render is not None and len(search_render) > min(max_output_chars, _DEFAULT_MAX_OUTPUT_CHARS):
                    search_render = None
                if stdout_chars > max_output_chars:
                    ns["_last_out"] = stdout_full
                if stderr_chars > max_output_chars:
                    ns["_last_err"] = stderr_full
        finally:
            # Close the interrupt window before the protocol sends so a
            # handler-raised KeyboardInterrupt can never tear a frame mid-_send.
            _finish_request(cell_id)
        if result_text is not None:
            _send({"event": "result", "id": cell_id, "text": result_text})
        if error is not None:
            _send(error)
        generation = None
        try:
            file_guard.flush_activity()
            generation = file_guard.write_generation()
        except Exception:
            pass
        done = {"event": "done", "id": cell_id, "status": status}
        execution.add_evidence(done, generation, search_render=search_render)
        _send(done)
    finally:
        if suppress_token is not None:
            file_guard.exit_suppress(suppress_token)
        execution.clear_captured_output()
        execution.owner = None
        execution.finished.set()
        with _interrupt_lock:
            del _cell_files[filename]
            _prune_cell_source_cache_locked()
        _current_cell_execution.reset(execution_token)
        _current_cell.reset(cell_token)


def _drain_output() -> None:
    # Per-stream, and ValueError too: a cell may close sys.stdout/sys.stderr, and
    # flushing a closed file raises ValueError, or rebind them to a flush-less
    # object (AttributeError); neither may kill the serve loop nor skip flushing
    # the other stream.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except (OSError, ValueError, AttributeError):
            pass
    _pump_out.drain()
    _pump_err.drain()


class _SnapshotSizeLimitExceeded(Exception):
    pass


class _CappedWriter:
    def __init__(self, sink: Any, limit: int) -> None:
        self._sink = sink
        self._limit = limit
        self.written = 0

    def write(self, chunk: Any) -> int:
        size = len(chunk)
        if self.written + size > self._limit:
            raise _SnapshotSizeLimitExceeded()
        self._sink.write(chunk)
        self.written += size
        return size


def _read_snapshot_records(fh: Any, max_bytes: int, max_variable_bytes: int) -> dict[str, bytes]:
    """Framing damage is a corrupt snapshot: a restore error, never a partial namespace.
    Length fields are bounds-checked before their reads, so a corrupt header cannot force a huge
    allocation; the writer's own per-record and aggregate caps bound every blob read, so a
    sparse multi-gigabyte file cannot OOM the process either."""
    fh.seek(0, os.SEEK_END)
    size = fh.tell()
    fh.seek(len(_SNAPSHOT_MAGIC))
    records: dict[str, bytes] = {}
    total = 0
    while fh.tell() < size:
        header = fh.read(4)
        if len(header) < 4:
            raise ValueError("truncated snapshot record")
        name_len = int.from_bytes(header, "little")
        if fh.tell() + name_len + 8 > size:
            raise ValueError("truncated snapshot record")
        # The name is bounded by the same aggregate cap as the blobs: a
        # corrupt or sparse snapshot declaring a multi-gigabyte name must
        # fail the cap BEFORE the read allocates it (the same OOM class
        # the blob caps close).
        if name_len > max_bytes:
            raise ValueError("snapshot record name exceeds the aggregate byte cap")
        name = fh.read(name_len)
        raw_len = fh.read(8)
        blob_len = int.from_bytes(raw_len, "little")
        if len(raw_len) < 8 or fh.tell() + blob_len > size:
            raise ValueError("truncated snapshot record")
        if blob_len > max_variable_bytes:
            raise ValueError("snapshot record exceeds the per-variable byte cap")
        total += blob_len
        if total > max_bytes:
            raise ValueError("snapshot payload exceeds the aggregate byte cap")
        blob = fh.read(blob_len)
        if len(blob) < blob_len:
            raise ValueError("truncated snapshot record")
        records[name.decode("utf-8")] = blob
    return records


def _snapshot_state(
    ns: dict[str, Any],
    path: str,
    manifest_path: str,
    max_bytes: int,
    max_variable_bytes: int,
    prune_oversized: bool,
    committed: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    import datetime

    try:
        import dill
    except Exception as err:  # noqa: BLE001 - dill is provisioned by the host, not a hard dep
        return {"error": f"dill unavailable: {err}"}
    dill.settings["recurse"] = True

    saved: list[str] = []
    skipped: list[dict[str, str]] = []
    oversized: dict[str, Any] = {}
    missing = object()

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temps: list[str] = []

    def stage_temp(target: str, mode: str):
        # Unique same-directory temps: a fixed '.tmp' name could alias the other
        # final path (clobbering it) or collide with a concurrent snapshot.
        fd, name = tempfile.mkstemp(
            dir=os.path.dirname(target) or ".", prefix=os.path.basename(target) + ".", suffix=".tmp"
        )
        temps.append(name)
        try:
            return os.fdopen(fd, mode), name
        except BaseException:
            os.close(fd)  # fdopen never took ownership: the raw fd would leak
            raise

    def discard_temps() -> None:
        for stale in temps:
            try:
                os.remove(stale)
            except OSError:
                pass

    # Stage both temps before replacing anything: any failure up to the first
    # replace leaves the previous payload+manifest pair fully intact.
    stage = "write"
    parked: list[int] = []
    handler_installed = False
    previous = None
    try:
        try:
            if max_bytes < len(_SNAPSHOT_MAGIC):
                # Even the header alone busts the cap: keep the committed-payload <= cap invariant.
                return {"error": "write failed: snapshot exceeds aggregate snapshot size cap"}
            fh, tmp = stage_temp(path, "wb")
            with fh:
                # Single pass: each variable is dill-serialized exactly once, streamed
                # into the staged temp. The record header is charged against the aggregate
                # cap up front, so a completed record can never overflow it (no prefix re-dump).
                total = fh.write(_SNAPSHOT_MAGIC)
                for name in list(ns.keys()):
                    if name.startswith("_") or name in _ALWAYS_SKIP:
                        continue
                    value = ns.get(name, missing)
                    if value is missing:
                        # A background thread deleted the name after the key listing.
                        skipped.append({"name": name, "reason": "deleted during snapshot"})
                        continue
                    try:
                        encoded = name.encode("utf-8")
                    except UnicodeEncodeError as err:
                        # A lone-surrogate name (e.g. "\ud800") cannot ride the
                        # v2 record header; skip it like any other unserializable
                        # name instead of failing the whole snapshot.
                        skipped.append({"name": name, "reason": f"{type(err).__name__}: {_safe_str(err)[:200]}"})
                        continue
                    # Record header: 4-byte name length + 8-byte blob length, plus the name itself.
                    budget = max_bytes - total - 12 - len(encoded)
                    # Prune mode measures at the full per-variable cap: only that cap decides
                    # pruned-ness, and the write always re-measures — in-place mutation
                    # defeats any name-based size tracking from an earlier dump.
                    limit = max_variable_bytes if prune_oversized else min(max_variable_bytes, budget)
                    buffer = io.BytesIO()
                    try:
                        dill.dump(value, _CappedWriter(buffer, limit))
                        blob = buffer.getvalue()
                    except _SnapshotSizeLimitExceeded:
                        if not prune_oversized and budget < max_variable_bytes:
                            skipped.append({"name": name, "reason": "exceeds aggregate snapshot size cap"})
                        else:
                            skipped.append({"name": name, "reason": "exceeds per-variable snapshot size cap"})
                            if prune_oversized:
                                oversized[name] = value
                        continue
                    except Exception as err:  # noqa: BLE001 - one unpicklable name must not abort the snapshot
                        skipped.append({"name": name, "reason": f"{type(err).__name__}: {_safe_str(err)[:200]}"})
                        continue
                    if total + 12 + len(encoded) + len(blob) > max_bytes:
                        # Only reachable in prune mode, where the measurement cap ignores the budget.
                        skipped.append({"name": name, "reason": "exceeds aggregate snapshot size cap"})
                        continue
                    fh.write(len(encoded).to_bytes(4, "little"))
                    fh.write(encoded)
                    fh.write(len(blob).to_bytes(8, "little"))
                    fh.write(blob)
                    total += 12 + len(encoded) + len(blob)
                    saved.append(name)
                saved.sort()
                candidate_pruned = (
                    sorted(name for name, measured in oversized.items() if ns.get(name, missing) is measured)
                    if prune_oversized
                    else []
                )
                manifest = {
                    "version": 1,
                    "savedNames": saved,
                    "skipped": skipped,
                    "pruned": candidate_pruned,
                    "bytes": total,
                    "pythonVersion": sys.version.split()[0],
                    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                }
                stage = "manifest write"
                fh, manifest_tmp = stage_temp(manifest_path, "w")
                with fh:
                    json.dump(manifest, fh)
        except BaseException as err:  # noqa: BLE001 - Exception -> error dict, rest propagates
            if not isinstance(err, Exception):
                raise  # e.g. KeyboardInterrupt: clean up (outer finally), then propagate
            return {"error": f"{stage} failed: {err}"}

        # A SIGINT-raised KeyboardInterrupt anywhere from the first commit through the
        # last cleanup removal would desync payload/manifest/namespace or misreport a
        # committed snapshot: park SIGINT until the end; it is consumed, see below.
        previous = signal.signal(signal.SIGINT, lambda signum, frame: parked.append(signum))
        handler_installed = True
        backup_tmp = f"{tmp}.prev"
        temps.append(backup_tmp)
        had_prior_payload = False
        try:
            os.link(path, backup_tmp)
            had_prior_payload = True
        except FileNotFoundError:
            pass
        except OSError:
            try:
                shutil.copy2(path, backup_tmp)
                had_prior_payload = True
            except FileNotFoundError:
                pass
            except OSError as err:
                return {"error": f"write failed: {err}"}
        try:
            os.replace(tmp, path)
        except OSError as err:
            return {"error": f"write failed: {err}"}
        try:
            os.replace(manifest_tmp, manifest_path)
        except OSError as err:
            # Roll back the payload replace and fail before prune deletions so the
            # previous payload+manifest recovery pair and live namespace stay intact.
            if had_prior_payload:
                try:
                    os.replace(backup_tmp, path)
                except OSError:
                    pass
            else:
                try:
                    os.remove(path)
                except OSError:
                    pass
            return {"error": f"manifest write failed: {err}"}
        pruned: list[str] = []
        for name in candidate_pruned:
            if ns.get(name, missing) is oversized[name]:
                ns.pop(name, None)
                pruned.append(name)
        oversized.clear()
        if pruned != candidate_pruned:
            manifest["pruned"] = pruned
            try:
                fh, refresh_tmp = stage_temp(manifest_path, "w")
                with fh:
                    json.dump(manifest, fh)
                os.replace(refresh_tmp, manifest_path)
            except OSError:
                pass
        result = {"saved": saved, "skipped": skipped, "pruned": pruned, "bytes": total}
        # Publish while still parked: a later KeyboardInterrupt into this task finds the committed result (see _handle_state).
        if committed is not None:
            committed.append(result)
    finally:
        oversized.clear()
        # The one guaranteed cleanup point (unique owned names: after a successful
        # commit the renamed temps no longer exist, so this is a no-op). It runs with
        # SIGINT still parked; the nested finally makes the restore the guaranteed
        # last action even when cleanup itself fails.
        try:
            discard_temps()
        finally:
            if handler_installed:
                signal.signal(signal.SIGINT, previous)
                # The parked SIGINT is consumed, not re-raised: with the manifest committed and
                # the namespace pruned, the destructive snapshot has succeeded, and re-raising
                # would misreport it as failed and risk the host discarding the only copy of
                # the pruned variables. The interrupt targeted this now-complete request.
    return result


def _revive_with_live_globals(
    value: Any,
    ns: dict[str, Any],
    backfill: list[tuple[str, Any]] | None = None,
    memo: dict[int, Any] | None = None,
) -> Any:
    """Rebind restored __main__ callables onto the live namespace, collecting
    names their saved globals carry but ns lacks as backfill for the caller
    to apply at commit (live ns values always win)."""
    import functools

    if memo is None:
        memo = {}
    if id(value) in memo:
        return memo[id(value)]

    def revive(dep: Any) -> Any:
        return _revive_with_live_globals(dep, ns, backfill, memo)

    if isinstance(value, functools.partial):
        # No placeholder memo entry: a partial is immutable, so it could never be patched;
        # every cycle passes through a function, which is memoized before recursing.
        rebuilt = revive(value.func)
        changed = rebuilt is not value.func
        args = []
        keywords = {}
        for arg in value.args:
            revived = revive(arg)
            changed = changed or revived is not arg
            args.append(revived)
        for key, arg in value.keywords.items():
            revived = revive(arg)
            changed = changed or revived is not arg
            keywords[key] = revived
        if not changed:
            # An unchanged partial still carries its original attributes:
            # __main__ callables there would keep frozen snapshot globals, so
            # revive them in place. Memoize first — an attribute can cycle
            # back to this partial.
            memo[id(value)] = value
            value.__dict__.update({key: revive(attr) for key, attr in value.__dict__.items()})
            return value
        rebuilt_partial = functools.partial(rebuilt, *args, **keywords)
        # Memoize before the attribute walk: attributes can hold the partial
        # itself (a self-cycle or mutual partials), and unlike the function
        # branch below there is no outer memo entry yet. Once set, the
        # not-changed fast path also returns the rebuilt one.
        memo[id(value)] = rebuilt_partial
        rebuilt_partial.__dict__.update({key: revive(attr) for key, attr in value.__dict__.items()})
        return rebuilt_partial
    atoms = (int, float, str, bytes, bool, type(None))
    # dill loads __main__.__dict__ by reference, so a saved globals() IS the live ns: never walk it.
    if value is ns:
        return value
    if isinstance(value, (list, dict, set)):
        # Memoized before recursing and revived in place: cycles and identity come for free.
        # Skipping atoms keeps the walk over million-element containers near dill.loads cost.
        memo[id(value)] = value
        if isinstance(value, set):
            # Iterate a snapshot: discard+add during iteration would skip members.
            for item in list(value):
                revived = item if type(item) in atoms else revive(item)
                if revived is not item:
                    value.discard(item)
                    value.add(revived)
        elif isinstance(value, list):
            for key, item in enumerate(value):
                revived = item if type(item) in atoms else revive(item)
                if revived is not item:
                    value[key] = revived
        else:
            # Keys can be __main__ callables too: revive them, or lookups
            # through the dict keep observing frozen globals. The snapshot
            # tolerates the delete+reinsert a rebuilt key needs.
            for key, item in list(value.items()):
                revived = item if type(item) in atoms else revive(item)
                revived_key = key if type(key) in atoms else revive(key)
                if revived_key is not key:
                    del value[key]
                    value[revived_key] = revived
                elif revived is not item:
                    value[key] = revived
        return value
    if type(value) is tuple:
        items = tuple(item if type(item) in atoms else revive(item) for item in value)
        if all(new is old for new, old in zip(items, value)):
            items = value
        return memo.setdefault(id(value), items)
    if type(value) is frozenset:
        # Immutable: rebuild when any member revived (identity equality makes
        # the comparison exact — a rebuilt function never equals the original).
        items = frozenset(item if type(item) in atoms else revive(item) for item in value)
        if items == value:
            items = value
        return memo.setdefault(id(value), items)
    if not isinstance(value, types.FunctionType) or value.__module__ != "__main__":
        return value
    # Defaults and cell contents are revived only after the rebound function is memoized, so a
    # function reachable from its own defaults or closure resolves to it. Cells are revived in
    # place: holders this walk never sees (attribute-held siblings) must keep sharing them.
    rebound = types.FunctionType(value.__code__, ns, value.__name__, None, value.__closure__)
    memo[id(value)] = rebound
    if backfill is not None:
        for name, dep in value.__globals__.items():
            # Snapshots never save _-prefixed or skip-listed names; backfill must not smuggle them past that policy.
            if name in ns or name.startswith("_") or name in _ALWAYS_SKIP or name in _RESTORE_SKIP:
                continue
            backfill.append((name, revive(dep)))
    if value.__defaults__:
        rebound.__defaults__ = tuple(revive(dep) for dep in value.__defaults__)
    if value.__kwdefaults__:
        rebound.__kwdefaults__ = {key: revive(dep) for key, dep in value.__kwdefaults__.items()}
    for cell in value.__closure__ or ():
        if id(cell) in memo:
            continue
        memo[id(cell)] = cell
        try:
            contents = cell.cell_contents
        except ValueError:
            continue
        cell.cell_contents = revive(contents)
    rebound.__doc__ = value.__doc__
    rebound.__dict__.update({key: revive(attr) for key, attr in value.__dict__.items()})
    rebound.__annotations__ = value.__annotations__
    rebound.__qualname__ = value.__qualname__
    rebound.__module__ = value.__module__
    # PEP 695 generics carry their type params here on 3.12+; plain 3.11
    # functions lack the attribute entirely, hence the getattr guard.
    params = getattr(value, "__type_params__", None)
    if params is not None:
        rebound.__type_params__ = params
    return rebound


class _RestoredFileStub(io.IOBase):
    """Closed placeholder for a file handle that a snapshot restore revived.

    Keeps the saved name and mode for inspection; read, write and the other
    I/O calls raise ValueError("I/O operation on closed file.") like any
    closed file. It never touches the path it names.
    """

    def __init__(self, name: Any, mode: Any) -> None:
        super().__init__()
        self.name = name
        self.mode = mode
        self.close()

    def read(self, size: int = -1) -> Any:
        self._checkClosed()

    def write(self, data: Any) -> Any:
        self._checkClosed()

    def __repr__(self) -> str:
        return f"<closed file {self.name!r} mode={self.mode!r} (restored from snapshot)>"


def _snapshot_unpickler(dill: Any) -> type:
    """Unpickler that never reopens a pickled file handle in this kernel.

    dill saves a file object as _create_filehandle(name, mode, ...), and its
    revival reopens name with the saved mode: "w"/"w+" truncate the user's
    file (even for a handle that was closed when saved), "x" fails the name
    when the file exists and creates it when it does not, and a pipe/socket-backed
    file comes back as its raw fd NUMBER, which reopening and closing kills
    for whatever owns that fd now (e.g. the event loop's self-pipe). Raw fd
    records fail just that name; path records revive as a closed stub.
    """
    create_filehandle = dill._dill._create_filehandle

    def stub_filehandle(name: Any, mode: Any, *args: Any) -> Any:
        if isinstance(name, int):
            raise pickle.UnpicklingError(
                f"refusing to reopen raw file descriptor {name} from a snapshot"
            )
        return _RestoredFileStub(name, mode)

    class GuardedUnpickler(dill.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            target = super().find_class(module, name)
            return stub_filehandle if target is create_filehandle else target

    return GuardedUnpickler


def _restore_state(
    ns: dict[str, Any],
    path: str,
    committed: list[dict[str, Any]] | None = None,
    max_bytes: int | None = None,
    max_variable_bytes: int | None = None,
) -> dict[str, Any]:
    if not os.path.exists(path):
        return {"restored": [], "failed": [], "reason": "snapshot not found"}
    try:
        import dill
    except Exception as err:  # noqa: BLE001
        return {"error": f"dill unavailable: {err}"}
    unpickler = _snapshot_unpickler(dill)
    try:
        with open(path, "rb") as fh:
            if fh.read(len(_SNAPSHOT_MAGIC)) == _SNAPSHOT_MAGIC:
                payload = _read_snapshot_records(
                    fh,
                    max_bytes if max_bytes is not None else DEFAULT_SNAPSHOT_MAX_BYTES,
                    (
                        max_variable_bytes
                        if max_variable_bytes is not None
                        else DEFAULT_SNAPSHOT_MAX_VARIABLE_BYTES
                    ),
                )
            else:
                # Legacy: one dill-pickled dict; old snapshot files must keep restoring.
                fh.seek(0)
                payload = unpickler(fh).load()
    except Exception as err:  # noqa: BLE001 - a corrupt snapshot yields an empty restore
        return {"error": f"load failed: {_safe_str(err)}"}
    if not isinstance(payload, dict):
        return {"error": "corrupt snapshot: not a dict"}

    staged: dict[str, Any] = {}
    failed: list[dict[str, str]] = []
    for name, blob in payload.items():
        if name in _RESTORE_SKIP:
            continue
        try:
            staged[name] = unpickler(io.BytesIO(blob)).load()
        except Exception as err:  # noqa: BLE001 - revive every other name regardless
            failed.append({"name": name, "reason": f"{type(err).__name__}: {_safe_str(err)[:200]}"})
    # Revive every staged name before parking: a failure must never abort the
    # apply halfway and leave the namespace half old, half new.
    prepared: dict[str, Any] = {}
    backfill: list[tuple[str, Any]] = []
    revive_failed: list[dict[str, str]] = []
    for name, value in staged.items():
        # The backfill entries a name's revival produced merge only if THAT
        # name revives: a failed revival adds nothing (its saved globals
        # would partially restore state the failure report says failed).
        name_backfill: list[tuple[str, Any]] = []
        try:
            prepared[name] = _revive_with_live_globals(value, ns, name_backfill)
        except Exception as err:  # noqa: BLE001 - one broken revival must not abort the restore
            revive_failed.append({"name": name, "reason": f"{type(err).__name__}: {_safe_str(err)[:200]}"})
            continue
        backfill.extend(name_backfill)
    result = {"restored": sorted(prepared), "failed": failed + revive_failed}
    # Park SIGINT across the whole apply so it is all-or-nothing; the parked interrupt is consumed by the commit (as in snapshot).
    previous = signal.signal(signal.SIGINT, lambda signum, frame: None)
    try:
        for name, value in prepared.items():
            ns[name] = value
        for name, value in backfill:
            # prepared names already sit in ns here: a restored value always beats backfill.
            if name not in ns:
                ns[name] = value
        # Publish while still parked: a later KeyboardInterrupt into this task finds the committed result (see _handle_state).
        if committed is not None:
            committed.append(result)
    finally:
        signal.signal(signal.SIGINT, previous)
    return result


async def _handle_state(req: dict[str, Any], ns: dict[str, Any]) -> None:
    """Run snapshot/restore as an interruptible task and reply in the done event."""
    rid = req["id"]
    committed: list[dict[str, Any]] = []

    async def run() -> dict[str, Any]:
        if req["type"] == "snapshot":
            prune = req.get("prune_oversized", False)
            if not isinstance(prune, bool):
                return {"error": "prune_oversized must be a boolean"}
            for field in ("max_bytes", "max_variable_bytes"):
                # Any present value must be a non-negative int; a JSON null is not a valid way to ask
                # for the default, and a negative cap would prune every user variable from ns.
                if field in req and (
                    isinstance(req[field], bool) or not isinstance(req[field], int) or req[field] < 0
                ):
                    return {"error": f"{field} must be a non-negative integer"}
            # realpath resolves symlinks, so aliased paths cannot silently clobber the payload.
            if os.path.realpath(req["path"]) == os.path.realpath(req["manifest_path"]):
                return {"error": "path and manifest_path must differ"}
            with file_guard.suppress():
                return _snapshot_state(
                    ns,
                    req["path"],
                    req["manifest_path"],
                    req.get("max_bytes", DEFAULT_SNAPSHOT_MAX_BYTES),
                    req.get("max_variable_bytes", DEFAULT_SNAPSHOT_MAX_VARIABLE_BYTES),
                    prune,
                    committed,
                )
        with file_guard.suppress():
            return _restore_state(
                ns,
                req["path"],
                committed,
                req.get("max_bytes", DEFAULT_SNAPSHOT_MAX_BYTES),
                req.get("max_variable_bytes", DEFAULT_SNAPSHOT_MAX_VARIABLE_BYTES),
            )

    assert _loop is not None
    task = _loop.create_task(run())
    outcome: tuple[str, Any, dict[str, Any] | None] | None = None
    try:
        outcome = await _run_guarded(task, rid)
        interrupted = rid in _interrupted
        _finish_request(rid)  # no post-run repr/drain: close the interrupt window now
    except KeyboardInterrupt:
        # A finishing-targeted SIGINT can raise anywhere between _run_guarded's
        # finally publishing _finishing_rid and _finish_request clearing it; the
        # handler only raises once _finishing_rid is set, so the task is already
        # complete (destructively so for a pruning snapshot). Consume the
        # interrupt and report the task's real outcome; escaping to the backstop
        # would misreport a committed snapshot as failed.
        interrupted = rid in _interrupted
        _finish_request(rid)
        if outcome is None:
            # The KeyboardInterrupt pre-empted _run_guarded's return: recover
            # the completed task's outcome with _run_guarded's failure mapping.
            try:
                outcome = ("ok", task.result(), None)
            except asyncio.CancelledError as exc:
                event = _interrupt_event(rid, exc) if interrupted else _error_event(rid, exc)
                outcome = ("error", None, event)
            except BaseException as exc:  # noqa: BLE001 - every request failure becomes an error event
                outcome = ("error", None, _error_event(rid, exc))
    status, result, error = outcome
    if (
        committed
        and interrupted
        and error is not None
        and error.get("ename") == "KeyboardInterrupt"
    ):
        # Recover only a protocol interrupt that landed after the commit; a user KeyboardInterrupt keeps interrupted reporting.
        status, result, error = "ok", committed[0], None
    if status != "ok":
        reason = "interrupted" if error and error.get("ename") == "KeyboardInterrupt" else (
            f"{error.get('ename')}: {error.get('evalue')}" if error else "failed"
        )
        _send({"event": "done", "id": rid, "status": "error", "reason": reason})
        return
    if "error" in result:
        _send({"event": "done", "id": rid, "status": "error", "reason": result["error"]})
        return
    if req["type"] == "snapshot":
        global _last_snapshot_target
        _last_snapshot_target = {
            "path": req["path"],
            "manifest_path": req["manifest_path"],
            "max_bytes": req.get("max_bytes", DEFAULT_SNAPSHOT_MAX_BYTES),
            "max_variable_bytes": req.get("max_variable_bytes", DEFAULT_SNAPSHOT_MAX_VARIABLE_BYTES),
        }
    elif not result.get("failed"):
        # A clean restore completion is the factory arm's FIRST release:
        # every saved name revived, so the persisted runs may arm. A
        # partial restore (lost names) leaves them frozen — the resumed
        # namespace is degraded and the runs wait for an explicit
        # command. This replaces the boot-time arm (a kernel booted to
        # read a payload must never collect runs before the read is
        # proven; the first execute below is the other release).
        from .factory import boot_arm_persisted_runs

        boot_arm_persisted_runs()
    _send({"event": "done", "id": rid, "status": "ok", **result})


def _flush_final_snapshot(ns: dict[str, Any]) -> None:
    """EOF-only best-effort final snapshot before exit.

    The host died without a graceful dispose (crash, SIGKILL, worker exit
    path that skipped `shutdown`), so its debounced snapshots stop at the
    last one. Flush the current namespace to the last-known target so a
    resume revives state up to the EOF instead of up to the debounce.
    Atomic staging (temp + rename) means an interrupted flush leaves the
    previous payload intact, never a torn one.
    """
    target = _last_snapshot_target
    if target is None:
        return
    try:
        with file_guard.suppress():
            _snapshot_state(
                ns,
                target["path"],
                target["manifest_path"],
                target["max_bytes"],
                target["max_variable_bytes"],
                False,
                None,
            )
    except BaseException:  # noqa: BLE001 - never block or crash the shutdown path
        pass


def _list_names(ns: dict[str, Any]) -> list[str]:
    """User-defined top-level names, filtered like the snapshot."""
    # Non-string keys (globals()[1] = 1) are not user-listable names.
    return sorted(
        name for name in ns if isinstance(name, str) and not name.startswith("_") and name not in _ALWAYS_SKIP
    )


async def _handle_list_names(req: dict[str, Any], ns: dict[str, Any]) -> None:
    _send({"event": "done", "id": req["id"], "status": "ok", "names": _list_names(ns)})


async def _handle_mcp_status(req: dict[str, Any], ns: dict[str, Any]) -> None:
    from . import mcp as mcp_mod

    servers = req.get("servers")
    if not isinstance(servers, list) or not all(isinstance(name, str) for name in servers):
        raise ValueError("mcp_status requires a list of server names")
    timeout_ms = req.get("timeout_ms", 10_000)
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, (int, float)) or timeout_ms <= 0:
        raise ValueError("mcp_status timeout_ms must be a positive number")
    connections = await mcp_mod.status(servers, float(timeout_ms))
    _send({"event": "done", "id": req["id"], "status": "ok", "connections": connections})


async def _handle_request(
    handler: Callable[[dict[str, Any], dict[str, Any]], Awaitable[None]],
    req: dict[str, Any],
    ns: dict[str, Any],
) -> None:
    # Backstop: one broken request (e.g. RecursionError in compile) fails alone, never the serve loop.
    try:
        await handler(req, ns)
    except BaseException as exc:  # noqa: BLE001 - any per-request failure becomes error+done
        rid = req["id"]
        with _interrupt_lock:
            # Only a still-inflight request (never reached _run_guarded, e.g. compile
            # failure) owns a parked interrupt; after _run_guarded finished it, a parked
            # "any" belongs to the next request and must survive.
            if rid in _inflight:
                _consume_pending_interrupt(rid)
            _finish_locked(rid)
        _send(_error_event(rid, exc))
        _send({"event": "done", "id": rid, "status": "error"})


async def _mcp_status_lane(req: dict[str, Any], ns: dict[str, Any]) -> None:
    """One dedicated-lane `mcp_status` request.

    The failure shape mirrors `_handle_request`'s backstop (one broken
    request fails alone, never the lane, never the serve loop); a
    shutdown cancellation is silent by design — the host is already
    tearing the kernel down and owns the deadline.
    """
    try:
        await _handle_mcp_status(req, ns)
    except asyncio.CancelledError:
        raise
    except BaseException as exc:  # noqa: BLE001 - one broken lane request fails alone
        rid = req["id"]
        try:
            _send(_error_event(rid, exc))
            _send({"event": "done", "id": rid, "status": "error"})
        except BaseException:
            pass


def _spawn_mcp_status_lane(req: dict[str, Any], ns: dict[str, Any]) -> None:
    """Hand one `mcp_status` request to the dedicated lane.

    `mcp_status` opens and lists the configured generic servers (the eager
    background settle and the connections view both ride it), and a slow or
    unreachable server can hold it for the whole per-server timeout. Awaiting
    it inline on the execution queue would park the user's first python cell
    behind a server handshake that no cell asked for (finding: the eager
    settle must never contend with the user's first-turn path; the join point
    stays at first use through the registry's per-server locks). The lane task
    runs on the same loop (the registry dispatch joins concurrent listings
    and an early user call onto the same in-flight open), so ordering between
    cells is untouched — only status work stops occupying the cell queue.
    """
    task = asyncio.get_running_loop().create_task(_mcp_status_lane(req, ns))
    _mcp_status_tasks.add(task)
    task.add_done_callback(_mcp_status_tasks.discard)


async def _serve(queue: asyncio.Queue[dict[str, Any]], ns: dict[str, Any]) -> None:
    while True:
        req = await queue.get()
        # A cell (or a snapshot-restored prior handler) may have rebound SIGINT; the
        # protocol handler must own it before each request. Mid-cell rebinds remain
        # that cell's own problem for that cell only.
        signal.signal(signal.SIGINT, _sigint_handler)
        rtype = req.get("type")
        if rtype == "shutdown":
            rid = req.get("id")
            # Captured before any await: a cell that settles during the waits
            # below leaves `_cell_tasks` but still needs the second flush.
            cells = set(_cell_tasks)
            if req.get("eof"):
                # Host stdin closed without a shutdown request: the host
                # process is gone, so this is the last chance to persist.
                _flush_final_snapshot(ns)
            # The dedicated MCP status lane goes first: a still-listing
            # server is cancelled (bounded, silent) so the registry close
            # below cannot race an in-flight open under the host's 5s
            # shutdown deadline.
            if _mcp_status_tasks:
                for task in list(_mcp_status_tasks):
                    task.cancel()
                await asyncio.wait(set(_mcp_status_tasks), timeout=1.0)
                _mcp_status_tasks.clear()
            # A cell still running at shutdown gets a short grace (a cell
            # whose host request just failed finishes with that error), then
            # its handler reports the cancellation as its error and done.
            if cells:
                await asyncio.wait(cells, timeout=0.5)
                if _cell_tasks:
                    for task in list(_cell_tasks):
                        task.cancel()
                    await asyncio.wait(set(_cell_tasks), timeout=0.5)
                if req.get("eof"):
                    # The first flush ran before these cells settled; it stays
                    # first because the owner watchdog may exit at any moment.
                    # Persist the settled cells' last writes too.
                    _flush_final_snapshot(ns)
            # MCP children must close before the loop dies; close() is internally bounded under the host's 5s deadline.
            mcp_mod = sys.modules.get("rlm.mcp")
            if mcp_mod is not None:
                try:
                    await mcp_mod.close()
                except BaseException as exc:
                    print(f"MCP shutdown failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            # Kill live bash children now; atexit would wait on parked executor threads.
            _kill_live_handles()
            if isinstance(rid, str):
                _send({"event": "done", "id": rid, "status": "ok"})
            return
        if rtype == "execute":
            # A task, not an inline await: a new cell may start while a
            # backgrounded one waits at an await point. The host admits a
            # second execute only beside a backgrounded cell.
            task = asyncio.get_running_loop().create_task(_handle_request(_handle_execute, req, ns))
            _cell_tasks.add(task)
            task.add_done_callback(_cell_tasks.discard)
        elif rtype in ("snapshot", "restore"):
            await _handle_request(_handle_state, req, ns)
        elif rtype == "list_names":
            await _handle_request(_handle_list_names, req, ns)
        elif rtype == "mcp_status":
            # The dedicated lane (see `_spawn_mcp_status_lane`): status/open
            # work never occupies the execution queue.
            _spawn_mcp_status_lane(req, ns)


def _handle_bash_activity(req: dict[str, Any]) -> None:
    """Out-of-band: a running cell must not block inspection or cancellation."""
    from .bash import activity_request

    rid = req["id"]
    try:
        response = activity_request(req["action"], req.get("activityId"), req.get("lines", 50))
        frame = {"event": "done", "id": rid, "status": "ok", **response}
        _cap_bash_activity_frame(frame)
        _send(frame)
    except (KeyError, ValueError) as exc:
        _send({"event": "done", "id": rid, "status": "error", "reason": str(exc)})


def _cap_bash_activity_frame(frame: dict[str, Any]) -> None:
    """Keep the serialized response under the 16 KiB wire cap.

    json escaping can expand one character to six bytes (uXXXX-style), so
    the byte slices in `activity_request` cannot bound the frame alone. Trim
    from the oldest end: a tail keeps its newest lines, a list keeps its
    newest rows.
    """
    from .bash import _cap_activity_rows, _cap_tail_text

    tail = frame.get("tail")
    if isinstance(tail, str):
        frame["tail"] = _cap_tail_text(frame, tail)
        return
    rows = frame.get("activities")
    if isinstance(rows, list):
        _cap_activity_rows(frame, rows)



_REQUIRED_FIELDS = {
    "execute": ("id", "code"),
    "snapshot": ("id", "path", "manifest_path"),
    "restore": ("id", "path"),
    "list_names": ("id",),
    # mcp_status's server list is a JSON array, so only its id is a
    # string-required field; the handler validates the list itself.
    "mcp_status": ("id",),
    "bash_activity": ("id", "action"),
    "factory_activity": ("id", "action"),
    "shutdown": (),
}


def _protocol_error(message: str) -> None:
    _send({"event": "error", "id": None, "ename": "ProtocolError", "evalue": message, "traceback": []})


def _handle_request_line(raw: bytes, queue: asyncio.Queue[dict[str, Any]]) -> None:
    assert _loop is not None
    req = json.loads(raw)
    if not isinstance(req, dict):
        raise ValueError("request is not a JSON object")
    rtype = req.get("type")
    if rtype == "interrupt":
        if "id" in req and not isinstance(req["id"], str):
            _protocol_error("interrupt request id must be a string")
            return
        _request_interrupt(req.get("id"))
        return
    if rtype == "host_reply":
        # Bypass the FIFO queue: the awaiting cell IS the in-flight
        # execute, so a queued reply would deadlock behind it.
        rid = req.get("id")
        data = req.get("data")
        if isinstance(rid, str) and isinstance(data, dict):
            _resolve_host_reply(rid, data)
        else:
            _protocol_error("host_reply request needs string id and dict data")
        return
    if not isinstance(rtype, str) or rtype not in _REQUIRED_FIELDS:
        _protocol_error(f"unknown request type: {rtype!r}")
        return
    missing = [f for f in _REQUIRED_FIELDS[rtype] if not isinstance(req.get(f), str)]
    if missing:
        _protocol_error(f"{rtype} request needs string fields: {', '.join(missing)}")
        return
    if rtype == "bash_activity":
        if req["action"] not in ("list", "tail", "kill"):
            _protocol_error("unknown bash activity action")
            return
        if req["action"] != "list" and not isinstance(req.get("activityId"), str):
            _protocol_error("bash activity tail/kill requires string activityId")
            return
        if len(req["id"]) > 256 or len(req.get("activityId") or "") > 256:
            # Frame metadata rides every response: an unbounded id would
            # leave no room for the capped payload.
            _protocol_error("bash activity ids must stay under 256 characters")
            return
        # Like host_reply, this bypasses the cell FIFO. Handles remain owned
        # by the runtime, not by an arbitrary PID supplied by the client.
        _handle_bash_activity(req)
        return
    if rtype == "factory_activity":
        from .factory import ACTIVITY_ACTIONS, ACTIVITY_TIMEOUT_MS_CAP

        if req["action"] not in ACTIVITY_ACTIONS:
            _protocol_error(f"unknown factory activity action: {req['action']!r}")
            return
        for field in ("runId", "specId"):
            value = req.get(field)
            if value is not None and not isinstance(value, str):
                _protocol_error(f"factory activity {field} must be a string when provided")
                return
        timeout_ms = req.get("timeoutMs")
        if timeout_ms is not None and (
            not isinstance(timeout_ms, int) or isinstance(timeout_ms, bool)
            or not 0 <= timeout_ms <= ACTIVITY_TIMEOUT_MS_CAP
        ):
            _protocol_error(
                f"factory activity timeoutMs must be an integer between 0 and {ACTIVITY_TIMEOUT_MS_CAP}"
            )
            return
        if len(req["id"]) > 256:
            _protocol_error("factory activity ids must stay under 256 characters")
            return
        # Like bash_activity, this bypasses the cell FIFO: the factory view
        # must answer while a cell runs. The handler schedules the async
        # activity on this loop and replies when it settles.
        _loop.call_soon_threadsafe(schedule_activity, req)
        return
    if rtype in ("execute", "snapshot", "restore"):
        with _interrupt_lock:
            # A reused in-flight id would corrupt interrupt/finish bookkeeping.
            duplicate = req["id"] in _inflight
            if not duplicate:
                _inflight.add(req["id"])
        # The protocol write can block on backpressure: never send under the lock.
        if duplicate:
            _protocol_error(f"duplicate in-flight request id: {req['id']!r}")
            return
    if rtype == "execute" and _beside_sync_cell():
        threading.Thread(target=_admit_beside_sync_cell, args=(req, queue), daemon=True).start()
        return
    if rtype == "shutdown":
        # No host reply follows a shutdown; a cell awaiting host_request
        # must fail now or it would block _serve from ever consuming this.
        _fail_pending_sync_host_requests()
        _loop.call_soon_threadsafe(_fail_pending_host_requests)
    _loop.call_soon_threadsafe(queue.put_nowait, req)


def _read_requests(stdin_fd: int, queue: asyncio.Queue[dict[str, Any]]) -> None:
    assert _loop is not None
    with os.fdopen(stdin_fd, "rb") as stream:
        for raw in stream:
            raw = raw.strip()
            if not raw:
                continue
            try:
                # The whole per-line handling sits inside the backstop: hostile
                # input (RecursionError from pathological nesting, unhashable
                # field types, ...) must never kill the reader thread.
                _handle_request_line(raw, queue)
            except BaseException as err:  # noqa: BLE001
                _protocol_error(f"{type(err).__name__}: {_safe_str(err)}")
    # Host closed stdin: shut the runtime down. The marker distinguishes
    # this from the host's explicit shutdown request (which runs after the
    # host flushed its own final snapshot, so no runtime-side flush runs).
    _fail_pending_sync_host_requests()
    _loop.call_soon_threadsafe(_fail_pending_host_requests)
    _loop.call_soon_threadsafe(queue.put_nowait, {"type": "shutdown", "eof": True})


def _resolve_owner_pid() -> int:
    raw = os.environ.get("PRIME_AGENT_KERNEL_OWNER_PID", "")
    try:
        owner = int(raw)
    except ValueError:
        owner = 0
    return owner if owner > 0 else os.getppid()


def _owner_alive_posix(owner: int, initial_ppid: int) -> bool:
    # Reparenting is the race-free parent-death signal when the owner is the
    # parent; the kill-0 probe covers an env-designated non-parent owner.
    if initial_ppid == owner and os.getppid() != initial_ppid:
        return False
    try:
        os.kill(owner, 0)
    except ProcessLookupError:
        return False
    except OSError:
        pass  # EPERM etc.: alive but unprobeable
    return True


def _wait_owner_posix(owner: int, initial_ppid: int) -> None:
    # Blocks until the owner exits: the OS exit notification (kqueue NOTE_EXIT
    # on macOS/BSD, a pidfd on Linux) wakes this thread once, with no polling.
    # Registration binds whichever process holds the pid right now, so the
    # liveness check after it catches a parent owner that died (and whose pid
    # may be reused) before the watch existed.
    try:
        if hasattr(select, "kqueue"):
            kq = select.kqueue()
            # max_events=0 makes a registration error raise (ESRCH for a gone
            # owner) instead of arriving as an EV_ERROR event.
            kq.control(
                [select.kevent(owner, select.KQ_FILTER_PROC, select.KQ_EV_ADD, select.KQ_NOTE_EXIT)],
                0,
                0,
            )
            wait_for_exit = functools.partial(kq.control, None, 1)
        else:
            poller = select.poll()
            poller.register(os.pidfd_open(owner), select.POLLIN)
            wait_for_exit = poller.poll
    except ProcessLookupError:
        return  # already gone
    except (AttributeError, OSError):
        # Slow fallback, only where exit notification is unavailable: Linux
        # before 5.3, a seccomp filter denying pidfd_open, a CPython built
        # without os.pidfd_open.
        while _owner_alive_posix(owner, initial_ppid):
            time.sleep(30.0)
        return
    if _owner_alive_posix(owner, initial_ppid):
        wait_for_exit()


def _wait_owner_windows(owner: int) -> None:
    # Blocks until the owner exits. os.kill(pid, 0) on Windows TERMINATES the
    # target, so a SYNCHRONIZE handle wait is the only sound probe.
    from ctypes import wintypes

    SYNCHRONIZE = 0x00100000
    INFINITE = 0xFFFFFFFF
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.WaitForSingleObject.restype = wintypes.DWORD
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    handle = k32.OpenProcess(SYNCHRONIZE, False, owner)
    if not handle:
        return  # already gone (or unprobeable): exit rather than run ownerless
    try:
        k32.WaitForSingleObject(handle, INFINITE)
    finally:
        k32.CloseHandle(handle)


def _owner_watchdog(owner: int, initial_ppid: int) -> None:
    if os.name == "nt":
        _wait_owner_windows(owner)
    else:
        _wait_owner_posix(owner, initial_ppid)
    # Event-loop-independent by design: a synchronous cell monopolizes the
    # loop, so the queued EOF shutdown can never run; hard-exit from here.
    try:
        _kill_live_handles()
    except BaseException:  # noqa: BLE001
        pass
    os._exit(1)


def _start_owner_watchdog() -> None:
    threading.Thread(
        target=_owner_watchdog, args=(_resolve_owner_pid(), os.getppid()), daemon=True
    ).start()


_pump_out: _Pump
_pump_err: _Pump


def _setup_fds() -> int:
    """Reserve stdout for the protocol; route fds 1/2 through captured pipes."""
    global _protocol_fd, _pump_out, _pump_err, _host_stderr_fd
    _protocol_fd = os.dup(1)
    os.set_inheritable(_protocol_fd, False)
    _host_stderr_fd = os.dup(2)
    os.set_inheritable(_host_stderr_fd, False)
    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    os.dup2(out_w, 1)
    os.dup2(err_w, 2)
    os.close(out_w)
    os.close(err_w)
    sys.stdout = _TaggedWriter("stdout", fallback_fd=os.dup(1))
    sys.stderr = _TaggedWriter("stderr", fallback_fd=os.dup(2))
    stdin_fd = os.dup(0)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    os.close(devnull)
    sys.stdin = open(os.devnull, "r")  # user input() sees EOF, never protocol frames
    _pump_out = _Pump(out_r, 1, "stdout")
    _pump_err = _Pump(err_r, 2, "stderr")
    return stdin_fd


def main() -> None:
    global _loop, _serve_task
    stdin_fd = _setup_fds()
    _start_owner_watchdog()

    # Alias the executing module so an in-cell `from rlm.repl import emit`
    # binds the live module, not a second copy.
    sys.modules.setdefault("rlm.repl", sys.modules[__name__])
    # A real __main__ module makes dill pickle user functions/classes by value.
    user_module = types.ModuleType("__main__")
    user_module.__dict__["__builtins__"] = __builtins__
    sys.modules["__main__"] = user_module

    _loop = asyncio.new_event_loop()
    asyncio.set_event_loop(_loop)
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    # The kernel owns its signal mask. A host that blocks SIGINT on the
    # spawning thread (tokio-style signal handling) leaks that mask through
    # fork+exec — an inherited-blocked SIGINT silences the whole interrupt
    # machinery: a user interrupt raises a signal that never delivers, and a
    # stuck cell wedges the session until the agent clock. Unblock before
    # arming the handler.
    if hasattr(signal, "pthread_sigmask"):
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})
    signal.signal(signal.SIGINT, _sigint_handler)
    file_guard.install()
    threading.Thread(target=_read_requests, args=(stdin_fd, queue), daemon=True).start()

    _send({"event": "ready", "protocol": PROTOCOL_VERSION, "python": platform.python_version()})

    _serve_task = _loop.create_task(_serve(queue, user_module.__dict__))
    # On the loop, so re-attached shells can deliver their completion notices.
    _loop.call_soon(_rehydrate_persistent_shells)
    # A KeyboardInterrupt escaping a cell or background task stops
    # run_until_complete; the interrupt is already recorded, so resume serving.
    while not _serve_task.done():
        try:
            _loop.run_until_complete(_serve_task)
        except (KeyboardInterrupt, SystemExit):
            continue
    _loop.close()


if __name__ == "__main__":
    main()
