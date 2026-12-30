"""Async-by-default shell execution: bash() spawns immediately and returns a live handle."""

from __future__ import annotations

import asyncio
import atexit
import functools
import hashlib
import json
import math
import os
import secrets
import selectors
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import weakref
from collections import deque
from collections.abc import Awaitable, Callable, Coroutine, Generator
from contextlib import AbstractContextManager
from contextvars import copy_context
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NoReturn, cast

from . import _winjob, cleanup, file_guard, observations
from .inbox_lifecycle import NoticeLifecycle
from .verify import _in_probe, _track_shell

_IS_POSIX = os.name == "posix"

if _IS_POSIX:
    import fcntl
    import termios

_HEAD_CAP = 512 * 1024
_TAIL_CAP = 3 * 512 * 1024
_READ_CHUNK = 65536
# Fixed child-side fd for the status channel; POSIX shells (notably dash) only
# guarantee single-digit fds in redirection syntax.
_STATUS_FD = 9
_OUTPUT_FD = 8
_COMPLETION_PREFIX = b"\x1eprime-agent-complete:"
_COMPLETION_SUFFIX = b"\x1f"
# Cancelled one-shot awaits: TERM grace before the group KILL, then the bounded
# wait for a confirmed group exit before CancelledError propagates.
_CANCEL_TERM_GRACE = 0.5
_CANCEL_KILL_WAIT = 2.0
_COMPLETION_NOTICE_COMMAND_CAP = 1000
# The output tail a [bash-done] wake row shows (the daemon caps it further).
_COMPLETION_NOTICE_TAIL_CAP = 400
# Display MIME the host aggregates into a per-cell summary of the bash()
# commands the cell ran (first capped command, count, line total).
_BASH_COMMAND_MIME = "application/vnd.prime-agent.bash-command+json"
# Signals whose POSIX default disposition does not terminate the target
# (job-control and ignored informational signals); delivering them via kill()
# must not mark a subsequent nonzero exit as an explicit stop.
_NON_TERMINATING_SIGNALS = frozenset(
    sig
    for name in (
        "SIGCONT",
        "SIGSTOP",
        "SIGTSTP",
        "SIGTTIN",
        "SIGTTOU",
        "SIGCHLD",
        "SIGURG",
        "SIGWINCH",
        "SIGINFO",
    )
    if (sig := getattr(signal, name, None)) is not None
)
_ASYNCIO_WRAPPER_CALLBACKS = {
    ("asyncio.tasks", "gather.<locals>._done_callback"),
    ("asyncio.tasks", "shield.<locals>._inner_done_callback"),
    ("asyncio.tasks", "_wait.<locals>._on_completion"),
    ("asyncio.tasks", "as_completed.<locals>._on_completion"),
    ("asyncio.tasks", "_release_waiter"),
}

# Bounded awaits: in sessions whose host registers the bash.completed handler,
# an await still running after the dynamic yield window degrades to returning a
# BashSnapshot instead of blocking while the command keeps running. The default
# quiet window is 30 seconds (covering 82%+ of commands in a single turn with no
# yield turn) and tightens progressively under active concurrent background jobs
# or subagents down to 1-10 seconds. Explicit config overrides (`bashAwaitTimeoutMs`
# via PRIME_AGENT_BASH_AWAIT_TIMEOUT_MS) always take precedence.
_completion_notices_wired = False
_YIELD_AFTER_SECONDS = 30.0
_BASH_AWAIT_TIMEOUT_MS_ENV = "PRIME_AGENT_BASH_AWAIT_TIMEOUT_MS"
_BASH_STALL_TIMEOUT_S_ENV = "PRIME_AGENT_BASH_STALL_TIMEOUT_S"
_DEFAULT_BASH_STALL_TIMEOUT_S = 120.0
_MAX_STALL_ALERTS = 3
_STALL_NOTICE_TAIL_LINES = 20
_STALL_NOTICE_TAIL_CAP = 2000


def _resolve_stall_timeout_seconds(stall_timeout_s: float | None = None) -> float | None:
    """Resolve the output-inactivity stall threshold in seconds, or None when disabled."""
    if stall_timeout_s is not None:
        if isinstance(stall_timeout_s, bool) or not isinstance(stall_timeout_s, (int, float)):
            raise TypeError("stall_timeout_s must be a number or None")
        value = float(stall_timeout_s)
        if not math.isfinite(value):
            raise ValueError("stall_timeout_s must be finite")
        return None if value <= 0 else value
    raw = os.environ.get(_BASH_STALL_TIMEOUT_S_ENV, "").strip()
    if raw:
        try:
            value = float(raw)
        except ValueError:
            return _DEFAULT_BASH_STALL_TIMEOUT_S
        if not math.isfinite(value):
            return _DEFAULT_BASH_STALL_TIMEOUT_S
        return None if value <= 0 else value
    return _DEFAULT_BASH_STALL_TIMEOUT_S


def _validate_snooze_minutes(minutes: float) -> float:
    if isinstance(minutes, bool) or not isinstance(minutes, (int, float)):
        raise TypeError("minutes must be a positive number")
    value = float(minutes)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("minutes must be a positive finite number")
    return value


def _cap_stall_tail(text: str) -> str:
    """Return at most the last 20 lines and 2,000 characters of command output."""
    if not text:
        return ""
    lines = text.rstrip("\n").splitlines()[-_STALL_NOTICE_TAIL_LINES:]
    tail = "\n".join(lines)
    if len(tail) > _STALL_NOTICE_TAIL_CAP:
        tail = tail[-_STALL_NOTICE_TAIL_CAP:]
    return tail


def _set_completion_notices_wired(wired: bool) -> None:
    """Record whether the host wires bash completion notices.

    Called by the kernel bootstrap only when the `bash.completed` host handler
    is registered. Sessions without the notice keep unbounded awaits: nothing
    would wake a cell that ended its turn on a degraded command.
    """
    global _completion_notices_wired
    _completion_notices_wired = wired


def _has_live_opaque_shell() -> bool:
    """Check this launch directory without consuming results or completion notices."""
    try:
        cwd = os.getcwd()
    except OSError:
        return True  # Cannot establish a clean launch scope.
    with _live_lock:
        # A foreground result can precede the last background job. Reattached
        # persistent shells have no recorded launch directory.
        return any(
            getattr(handle, "_launch_cwd", None) == cwd and not handle._reaped and handle._pending_probe is None
            for handle in _activity_handles.values()
        )


def _other_running_bash_count(exclude: "BashHandle | None" = None) -> int:
    """Count other running bash/persistent handles."""
    with _live_lock:
        running_ids = {
            id(handle) for handle in _live_handles if handle is not exclude and handle._result is None
        }
        for handle in _activity_handles.values():
            if handle is not exclude and handle._result is None:
                running_ids.add(id(handle))
        return len(running_ids)


async def _query_host_active_subagent_count() -> int:
    """Ask the host for its authoritative count of active direct subagents."""
    from . import host_request as _host_request
    from . import repl as _repl

    if _repl._loop is None or _repl._host_closed:
        return 0
    reply = await _host_request("rlm.active_subagent_count")
    count = reply.get("count") if isinstance(reply, dict) else None
    return int(count) if isinstance(count, int) and not isinstance(count, bool) and count > 0 else 0


async def _active_background_concurrency(exclude: "BashHandle | None" = None) -> int:
    """Count active concurrent work (other running bash/persistent handles + active subagents)."""
    other_running_bash = _other_running_bash_count(exclude=exclude)
    subagents = await _query_host_active_subagent_count()
    return other_running_bash + subagents


def _configured_yield_override_seconds() -> float | None:
    """Return an explicit positive timeout override from PRIME_AGENT_BASH_AWAIT_TIMEOUT_MS."""
    raw_ms = os.environ.get(_BASH_AWAIT_TIMEOUT_MS_ENV, "").strip()
    if raw_ms:
        try:
            ms = float(raw_ms)
            if ms > 0:
                return ms / 1000.0
        except ValueError:
            pass
    return None


def _compute_yield_after_seconds(
    active_concurrency: int,
    *,
    base_seconds: float | None = None,
    override_seconds: float | None = None,
) -> float:
    """Scale the bounded `await bash()` window by active concurrency.

    - Explicit override (`bashAwaitTimeoutMs` / env): returned verbatim.
    - Quiet / low concurrency (`<= 2` active jobs/subagents): `base` (30.0s).
    - Moderate concurrency (`3..5`): `min(base, 10.0)` seconds.
    - Elevated concurrency (`6..11`): `min(base, 4.0)` seconds.
    - Heavy concurrency (`12..15`): `min(base, 2.0)` seconds.
    - Large burst / swarm (`>= 16`): `min(base, 1.0)` seconds.
    """
    if override_seconds is not None and override_seconds > 0:
        return float(override_seconds)
    base = float(_YIELD_AFTER_SECONDS if base_seconds is None else base_seconds)
    conc = max(0, int(active_concurrency))
    if conc <= 2:
        return base
    if conc <= 5:
        return min(base, 10.0)
    if conc <= 11:
        return min(base, 4.0)
    if conc <= 15:
        return min(base, 2.0)
    return min(base, 1.0)


async def _effective_yield_after_seconds(exclude: "BashHandle | None" = None) -> float:
    """Resolve the active bounded-await timeout for this `await bash()` call."""
    override = _configured_yield_override_seconds()
    if override is not None:
        return override
    return _compute_yield_after_seconds(
        await _active_background_concurrency(exclude=exclude),
        base_seconds=_YIELD_AFTER_SECONDS,
    )


# The machine-facing directive every degraded await carries: the command is
# backgrounded, so this turn's work on it is done. Shared by the stderr note
# and the snapshot repr so both tell the same story.
_DEGRADE_DIRECTIVE = (
    "The command continues running in the background: do not await it again this turn; "
    "end the turn and wait for the harness completion notice. "
    "End your turn now with one short plain-text line — the harness keeps the session "
    "open and will automatically wake you when it finishes. Do NOT emit print(...), "
    "pass, ls /proc, .done(), or rlm.inbox.read() polling cells."
)


def _note_degrade(snapshot: "BashSnapshot") -> None:
    """Write the snapshot's directive to the awaiting cell's stderr.

    One note per degrade of the cell's own await, never budgeted: for an
    assignment-form await the note is the model's only feedback (no trailing
    expression means no repr in the tool result), and a quiet repeat reads as
    progress. The note is
    what makes the re-await loop visible: every repeat shows the pid, the
    growing elapsed, and the end-the-turn contract.
    """
    sys.stderr.write(f"{snapshot.directive()}\n")


async def _bounded_wait(
    handle: "BashHandle", *, owned: bool, bound: float | None
) -> BashResult | None:
    """Await a command wait, returning None on yield-window degrade.

    Wait tasks and done callbacks are cleaned up immediately on both degrade
    and cancellation; owned commands are terminated only when the caller's own
    await is cancelled, never on a yield-window degrade.
    """
    if bound is None:
        try:
            return await handle._wait()
        except asyncio.CancelledError:
            if owned:
                await handle._terminate_owned_on_cancel()
            raise
    wait_task = asyncio.ensure_future(handle._wait())
    try:
        done, _pending = await asyncio.wait({wait_task}, timeout=bound)
    except asyncio.CancelledError:
        wait_task.cancel()
        while not wait_task.done():
            try:
                await asyncio.shield(wait_task)
            except asyncio.CancelledError:
                continue
        if owned:
            await handle._terminate_owned_on_cancel()
        raise
    if wait_task in done or wait_task.done():
        return wait_task.result()
    caller = asyncio.current_task()
    cancelling_before = caller.cancelling() if caller is not None else 0
    wait_task.cancel()
    while not wait_task.done():
        try:
            await asyncio.shield(wait_task)
        except asyncio.CancelledError:
            continue
    if caller is not None and caller.cancelling() > cancelling_before:
        if owned:
            await handle._terminate_owned_on_cancel()
        raise asyncio.CancelledError()
    if not wait_task.cancelled():
        return wait_task.result()
    # Publication can beat the cancelled waiter's wakeup. Once set, _wait()
    # cannot suspend and still propagates persistent-shell completion errors.
    if handle._done.is_set():
        return await handle._wait()
    return None


_live_handles: set["BashHandle"] = set()
# Kernel-owned opaque IDs: retained results are bounded, never resolved by PID.
_activity_handles: dict[str, "BashHandle"] = {}
_activity_order: deque[str] = deque()
_ACTIVITY_HISTORY_CAP = 64
_live_lock = threading.Lock()
_hook_installed = False
_hook_lock = threading.Lock()

# bash(persistent=True): every session's persistent shells live in one home
# under the agent dir (the cross-language contract pa-daemon reads): per shell
# a <id>.json record assigned to its session (RLM_SESSION_ID, the durable
# session id the host exports), plus <id>.out and <id>.rc.
_PERSISTENT_DIR = "persistent-shells"
_PERSISTENT_POLL = 1.0
# Self-contained runner for persistent shells: gates on stdin, executes the
# shell script in the persistent process group, keeps on-disk `<id>.out`
# bounded to `head_cap + marker + tail_cap` even across kernel restarts, and
# atomically records `<id>.rc` on normal exit.
_PERSISTENT_RUNNER = """\
import os, selectors, signal, subprocess, sys, threading, time
from collections import deque

shell, script, head_cap_s, tail_cap_s, out_path, rc_path = sys.argv[1:7]
writers = tuple(map(int, sys.argv[7:]))
head_cap = int(head_cap_s)
tail_cap = int(tail_cap_s)
cap = head_cap + tail_cap

if not sys.stdin.buffer.readline():
    os._exit(127)
try:
    sys.stdin.close()
except OSError:
    pass

out_fd = os.open(out_path, os.O_WRONLY | os.O_CREAT, 0o600)
r_fd, w_fd = os.pipe()
wake_r, wake_w = os.pipe()
os.set_blocking(r_fd, False)
os.set_blocking(wake_r, False)

sigs = [
    s for name in ("SIGTERM", "SIGINT", "SIGHUP", "SIGQUIT")
    if (s := getattr(signal, name, None)) is not None
]
for s in sigs:
    signal.signal(s, signal.SIG_IGN)

def _restore_signals():
    for s in sigs:
        signal.signal(s, signal.SIG_DFL)

try:
    child = subprocess.Popen(
        [shell, "-c", script],
        stdin=subprocess.DEVNULL,
        stdout=w_fd,
        stderr=w_fd,
        close_fds=True,
        pass_fds=writers,
        preexec_fn=_restore_signals,
    )
except BaseException:
    for fd in (w_fd, r_fd, wake_r, wake_w, out_fd):
        try:
            os.close(fd)
        except OSError:
            pass
    os._exit(127)
os.close(w_fd)

def _pwrite_all(fd, data, offset):
    view = memoryview(data)
    while view:
        n = os.pwrite(fd, view, offset)
        view = view[n:]
        offset += n

def _pump():
    written_raw = 0
    capped = False
    tail_chunks = deque()
    tail_size = 0
    dropped = 0
    dirty = False
    last_flush = 0.0

    def flush_capped():
        nonlocal dirty, last_flush
        marker = f"\\n... [{dropped} bytes dropped] ...\\n".encode("ascii")
        _pwrite_all(out_fd, marker + b"".join(tail_chunks), head_cap)
        dirty = False
        last_flush = time.monotonic()

    def ingest(chunk):
        nonlocal written_raw, capped, tail_size, dropped, dirty
        if not capped:
            if written_raw + len(chunk) <= cap:
                start = written_raw
                _pwrite_all(out_fd, chunk, start)
                written_raw += len(chunk)
                if written_raw > head_cap:
                    tail_part = chunk[max(0, head_cap - start):]
                    if tail_part:
                        tail_chunks.append(tail_part)
                        tail_size += len(tail_part)
                return
            if written_raw < head_cap:
                need_head = head_cap - written_raw
                _pwrite_all(out_fd, chunk[:need_head], written_raw)
                written_raw = head_cap
                chunk = chunk[need_head:]
            capped = True
        if chunk:
            tail_chunks.append(chunk)
            tail_size += len(chunk)
            while tail_size > tail_cap:
                excess = tail_size - tail_cap
                oldest = tail_chunks[0]
                if len(oldest) <= excess:
                    tail_chunks.popleft()
                    tail_size -= len(oldest)
                    dropped += len(oldest)
                else:
                    tail_chunks[0] = oldest[excess:]
                    tail_size -= excess
                    dropped += excess
            dirty = True

    def drain_available():
        while True:
            try:
                chunk = os.read(r_fd, 65536)
            except BlockingIOError:
                return False
            except OSError:
                return True
            if not chunk:
                return True
            ingest(chunk)
            if dirty and time.monotonic() - last_flush >= 0.05:
                flush_capped()

    with selectors.DefaultSelector() as sel:
        sel.register(r_fd, selectors.EVENT_READ)
        sel.register(wake_r, selectors.EVENT_READ)
        while True:
            ready = {key.fd for key, _ in sel.select(0.05 if dirty else None)}
            eof = False
            if r_fd in ready:
                eof = drain_available()
            if eof:
                if dirty:
                    flush_capped()
                break
            if wake_r in ready:
                deadline = time.monotonic() + 0.02
                while not drain_available():
                    rem = deadline - time.monotonic()
                    if rem <= 0 or not sel.select(rem):
                        break
                if dirty:
                    flush_capped()
                break
            if dirty and (not ready or time.monotonic() - last_flush >= 0.05):
                flush_capped()

pump_thread = threading.Thread(target=_pump, daemon=True)
pump_thread.start()
rc = child.wait()
try:
    os.write(wake_w, b"x")
except OSError:
    pass
os.close(wake_w)
pump_thread.join()
for fd in (r_fd, wake_r, out_fd):
    try:
        os.close(fd)
    except OSError:
        pass

if rc >= 0:
    tmp_rc = f"{rc_path}.tmp"
    rc_fd = os.open(tmp_rc, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(rc_fd, f"{rc}\\n".encode("ascii"))
    finally:
        os.close(rc_fd)
    os.replace(tmp_rc, rc_path)
    os._exit(0)

sig = -rc
try:
    signal.signal(sig, signal.SIG_DFL)
    os.kill(os.getpid(), sig)
except OSError:
    pass
os._exit(128 + sig)
"""


def _current_cell_completion_context() -> tuple[asyncio.Event, asyncio.Task[Any] | None] | None:
    """Get the creating REPL cell's lifecycle without coupling standalone use to repl."""
    try:
        from . import repl

        if repl.is_active():
            return repl.current_cell_completion_context()
    except (ImportError, RuntimeError):
        pass
    return None


def _notice_task(loop: asyncio.AbstractEventLoop, coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
    # Retain the cell routing, but do not attribute internal notification
    # tasks (or their completion callbacks) to a user verification probe.
    context = copy_context()
    context.run(_in_probe.set, None)
    task = loop.create_task(coro, context=context)
    task.add_done_callback(_consume_notice_task, context=context)
    return task


def _consume_notice_task(task: asyncio.Task[None]) -> None:
    """Retrieve detached notifier failures so they never become loop warnings."""
    if not task.cancelled():
        task.exception()


def _capped(command: str) -> str:
    if len(command) > _COMPLETION_NOTICE_COMMAND_CAP:
        return command[:_COMPLETION_NOTICE_COMMAND_CAP] + "\n... [command truncated]"
    return command




def _completion_reaches(
    start: asyncio.Future[Any], targets: tuple[asyncio.Future[Any], ...]
) -> bool:
    """Follow asyncio's wrapper and TaskGroup ownership callbacks."""
    pending = [start]
    seen_futures: set[int] = set()
    seen_values: set[int] = set()

    def collect(value: Any, depth: int = 0) -> None:
        if isinstance(value, asyncio.Future):
            pending.append(value)
            return
        identity = id(value)
        if depth >= 4 or identity in seen_values:
            return
        seen_values.add(identity)

        nested: list[Any] = []
        if isinstance(value, asyncio.Queue):
            pending.extend(value._getters)
        elif isinstance(value, functools.partial):
            nested.extend((value.func, value.args, value.keywords))
        elif isinstance(value, dict):
            nested.extend(value.keys())
            nested.extend(value.values())
        elif isinstance(value, (tuple, list, set, frozenset)):
            nested.extend(value)
        else:
            closure = getattr(value, "__closure__", None) or ()
            for cell in closure:
                try:
                    nested.append(cell.cell_contents)
                except ValueError:
                    pass
            bound_self = getattr(value, "__self__", None)
            if bound_self is not None:
                nested.append(bound_self)
        for item in nested:
            collect(item, depth + 1)

    while pending:
        future = pending.pop()
        if any(future is target for target in targets):
            return True
        if id(future) in seen_futures:
            continue
        seen_futures.add(id(future))
        for entry in getattr(future, "_callbacks", None) or ():
            callback = entry[0] if isinstance(entry, tuple) else entry
            base = callback.func if isinstance(callback, functools.partial) else callback
            identity = (getattr(base, "__module__", None), getattr(base, "__qualname__", None))
            if identity in _ASYNCIO_WRAPPER_CALLBACKS:
                collect(callback)
            elif identity == ("asyncio.tasks", "_AsCompletedIterator._handle_completion"):
                collect(base.__self__._done)
            elif identity == (None, "Task.task_wakeup"):
                task = getattr(callback, "__self__", None)
                if isinstance(task, asyncio.Task):
                    pending.append(task)
            elif identity == ("asyncio.taskgroups", "TaskGroup._on_task_done"):
                parent = getattr(getattr(callback, "__self__", None), "_parent_task", None)
                if isinstance(parent, asyncio.Future):
                    pending.append(parent)
    return False


def _creating_cell_waits_for(
    owner: asyncio.Task[Any] | None, awaiter: asyncio.Task[Any] | None
) -> bool:
    """Return whether the cell owner directly or transitively waits for awaiter."""
    if owner is None or awaiter is None:
        return False
    if owner is awaiter:
        return True
    waiter = getattr(owner, "_fut_waiter", None)
    targets: tuple[asyncio.Future[Any], ...] = (owner,)
    if isinstance(waiter, asyncio.Future):
        targets += (waiter,)
    return _completion_reaches(awaiter, targets)


def _live_cell_owner() -> asyncio.Task[Any] | None:
    """Body task of the cell executing right now, ignoring detached context copies."""
    try:
        from . import repl

        if repl.is_active():
            return repl.active_cell_task()
    except (ImportError, RuntimeError):
        pass
    return None


@dataclass(frozen=True)
class BashResult:
    exit_code: int
    output: str
    duration: float

    @property
    def running(self) -> bool:
        # The discriminator the prompt teaches: a finished result is never
        # running (BashSnapshot.running is True). A property, not a field, so
        # repr, equality, and positional construction stay unchanged.
        return False


@dataclass(frozen=True)
class BashSnapshot:
    """A degraded await's live view of its still-running command
    (`BashHandle.__await__`).

    `r.output` is the plain `str` output so far at the snapshot moment
    (pickle/dill-safe without retaining a live handle), `r.duration` is the
    command's elapsed running time then, and `r.result_time` (UTC) is the
    wall-clock moment the snapshot was taken. Live delegation stays on
    `r.running`, `r.exit_code`, `r.poll()`, `r.tail()`, `r.kill()`, and
    `await r` (plus `r.handle.output()` for the live output buffer), so a
    polling loop (`while r.running: await asyncio.sleep(...)`) observes the
    command finish instead of spinning forever on frozen snapshot liveness.
    The delegated public readers keep the handle's notice contract: a read of
    the finished result from a live cell counts as consumed and withdraws the
    [bash-done] notice, exactly like the same read on the handle itself.
    `r.handle` is the live handle: collect the final result on the
    [bash-done] notification. The repr carries the background directive so a
    bare-expression await states it in the tool result.
    """

    output: str
    duration: float
    result_time: datetime
    handle: "BashHandle"

    @property
    def running(self) -> bool:
        """Live running state of the underlying handle."""
        return self.handle.running

    @property
    def exit_code(self) -> int | None:
        """The finished command's exit code, or None while it still runs:
        the handle's poll() decides, so this flips from None the moment the
        result settles."""
        result = self.poll()
        return result.exit_code if result is not None else None

    def poll(self) -> "BashResult | None":
        """The handle's poll(): the final `BashResult` once the command
        finished, None while it runs."""
        return self.handle.poll()

    def tail(self, n: int = 50) -> str:
        """The handle's tail(): the last `n` lines of the live output."""
        return self.handle.tail(n)

    def kill(self, sig: int = signal.SIGTERM, grace: float = 5.0) -> None:
        """The handle's kill(): signal the process group; a no-op once the
        group is already reaped."""
        self.handle.kill(sig, grace=grace)

    def snooze(self, minutes: float = 10.0, *, reason: str = "") -> dict[str, Any]:
        """Suppress stall alerts on the underlying handle for `minutes`."""
        if self.handle is None:
            raise RuntimeError("cannot snooze a BashSnapshot without a live handle")
        return self.handle.snooze(minutes, reason=reason)

    def resolve_stall(self, *, note: str = "") -> dict[str, Any]:
        """Mark the underlying handle's stall alert handled until output resumes or exit."""
        if self.handle is None:
            raise RuntimeError("cannot resolve stall on a BashSnapshot without a live handle")
        return self.handle.resolve_stall(note=note)

    def __await__(self) -> Generator[Any, None, "BashResult | BashSnapshot"]:
        """Awaiting the snapshot awaits its handle: a later await of a
        degraded handle only waits — bounded by the yield window while the
        command still runs, the final `BashResult` once it finished — never
        the kill-on-cancel of a first await."""
        return self.handle.__await__()

    def directive(self) -> str:
        """The model-facing note for this snapshot: elapsed, result time,
        and the end-the-turn directive, in the stderr note's exact wording."""
        return (
            f"bash: still running after {self.duration:g}s "
            f"(pid {self.handle._pid}, snapshot at "
            f"{self.result_time.strftime('%Y-%m-%dT%H:%M:%SZ')}). {_DEGRADE_DIRECTIVE}"
        )

    def __repr__(self) -> str:
        return (
            f"<BashSnapshot running pid={self.handle._pid} "
            f"after {self.duration:g}s at "
            f"{self.result_time.strftime('%Y-%m-%dT%H:%M:%SZ')}: {_DEGRADE_DIRECTIVE}>"
        )


class _BoundedBuffer:
    """First _HEAD_CAP bytes plus a rolling _TAIL_CAP-byte tail; the middle is dropped."""

    def __init__(self) -> None:
        self._head = bytearray()
        self._tail: deque[bytes] = deque()
        self._tail_size = 0
        self._dropped = 0
        self._lock = threading.Lock()

    def write(self, chunk: bytes) -> None:
        with self._lock:
            if len(self._head) < _HEAD_CAP:
                take = _HEAD_CAP - len(self._head)
                self._head.extend(chunk[:take])
                chunk = chunk[take:]
            if not chunk:
                return
            self._tail.append(chunk)
            self._tail_size += len(chunk)
            # Trim the oldest chunk instead of dropping it whole so exactly _TAIL_CAP bytes stay.
            while self._tail_size > _TAIL_CAP:
                excess = self._tail_size - _TAIL_CAP
                oldest = self._tail[0]
                if len(oldest) <= excess:
                    self._tail.popleft()
                    self._tail_size -= len(oldest)
                    self._dropped += len(oldest)
                else:
                    self._tail[0] = oldest[excess:]
                    self._tail_size -= excess
                    self._dropped += excess

    def size(self) -> int:
        with self._lock:
            return len(self._head) + self._tail_size

    def text(self) -> str:
        return self.snapshot()[0]

    def snapshot(self) -> tuple[str, bool]:
        """Return the display text and whether it preserves every output byte."""
        with self._lock:
            head = bytes(self._head)
            tail = b"".join(self._tail)
            dropped = self._dropped
        if not dropped:
            raw = head + tail
            try:
                return raw.decode("utf-8"), True
            except UnicodeDecodeError:
                return raw.decode("utf-8", errors="replace"), False
        marker = f"\n... [{dropped} bytes dropped] ...\n"
        return head.decode("utf-8", errors="replace") + marker + tail.decode("utf-8", errors="replace"), False


class BashHandle:
    """Live handle to a shell command; await it for the BashResult.

    A handle awaited before any other API use (the `await bash(cmd)` one-shot
    form, including `h = bash(cmd)` awaited immediately) owns the command:
    cancelling that await kills the process group. Touching .pid/.running/
    .output()/.tail()/.poll()/.kill() first marks the handle as a background
    handle; later awaits only wait and cancelling them leaves it running.
    """

    _completion_intact = False
    _rg_configured: bool | None = None
    _pending_probe: str | None = None
    _explicit_probe: tuple[str, str] | None = None
    _discovery: observations.Job | None = None
    _managed: AbstractContextManager[Path] | None = None
    _writer_lease: AbstractContextManager[tuple[int, ...]] | None = None
    _writer_interrupted = False
    _writer_ack = False
    _completion_cwd: str | None = None
    _gate_opened = False

    def __init__(self, command: str, *, stall_timeout_s: float | None = None) -> None:
        self.command = command
        self._activity_id = secrets.token_hex(16)
        completion_context = _current_cell_completion_context()
        self._creating_cell_finished = completion_context[0] if completion_context else None
        self._creating_cell_task_ref: weakref.ReferenceType[asyncio.Task[Any]] | None = (
            weakref.ref(completion_context[1])
            if completion_context and completion_context[1] is not None
            else None
        )
        self._awaited_by_creating_cell = False
        self._buffer = _BoundedBuffer()
        self._done = threading.Event()
        self._eof = threading.Event()
        self._completion_terminal = threading.Event()
        self._completion_output: str | None = None
        self._completion_lock = threading.Lock()
        self._completion_pending = b""
        self._status: int | None = None
        self._status_known = threading.Event()
        self._reaped = False
        self._stop_requested = False
        self._stop_signals: set[int] = set()
        self._stopped = False
        self._result: BashResult | None = None
        self._callbacks: list[Callable[[], None]] = []
        self._reap_callback: Callable[[], None] | None = None
        self._notice_state = NoticeLifecycle.QUEUED
        self._consumed_notice: Callable[[], None] | None = None
        self._callback_lock = threading.Lock()
        # Serializes kill/reap so a pid fallback can never outlive the process handle.
        self._kill_lock = threading.Lock()
        self._started = time.monotonic()
        self._started_at = datetime.now(timezone.utc).isoformat()
        self._init_stall_state(stall_timeout_s)
        # POSIX: own process group so kill() signals the whole pipeline; Windows
        # contains the tree in a kill-on-close job object.
        self._status_read = -1
        self._wake_read = -1
        self._wake_write = -1
        # True only while the pump moves a chunk from the pipe into the buffer.
        self._pump_transfer = False
        self._job: int | None = None
        self._completion_marker: bytes | None = None
        self._launch_command = _with_prefix(command)
        env = _child_env()
        needs_output = _needs_build_output(self._launch_command, env, persistent=False)
        status_write = -1
        if _IS_POSIX:
            # Full-duplex status channel: the child end rides in as stdin (fd 0)
            # and the script remaps it to _STATUS_FD before swapping in /dev/null
            # (dash rejects multi-digit fds in redirections at parse time). The
            # parent end doubles as the gate: the child blocks on it until the
            # pid is journaled, so a kernel kill in that window cannot leak an
            # unjournaled command (parent death closes the socket -> child exits).
            parent_sock, child_sock = socket.socketpair()
            self._status_read = parent_sock.detach()
            status_write = child_sock.detach()
            try:
                self._wake_read, self._wake_write = os.pipe()
            except BaseException:
                os.close(self._status_read)
                os.close(status_write)
                raise
            completion_token = secrets.token_hex(32)
            # Halves stop passive echoes; a deliberate forgery freezes only this call while later bytes stay live.
            token_midpoint = len(completion_token) // 2
            self._completion_marker = (
                _COMPLETION_PREFIX + completion_token.encode("ascii") + _COMPLETION_SUFFIX
            )
        else:
            # Windows lacks a foreground-status channel, so its exit drain stays best-effort.
            script = self._launch_command
            self._job = _winjob.create_job()
            if self._job is None:
                # Nothing spawned yet, so nothing can leak: refuse to start.
                raise RuntimeError("bash(): Windows job containment could not be established")
        self._launch_cwd = os.getcwd()
        file_guard.record_cwd(self._launch_cwd)
        try:
            self._proc: subprocess.Popen[bytes] | _winjob.JobProcess
            if _IS_POSIX:
                data = None
                if needs_output:
                    managed = cleanup._scratch("Shell build output", scope="job")
                    data = managed.__enter__()
                    self._managed = managed
                self._cargo_cwd = observations.cargo_cwd(self._launch_cwd, self._launch_command, env)
                self._cargo_finished = (
                    cleanup.watch_cargo(self._cargo_cwd, env, self._launch_command, self._activity_id)
                    if self._cargo_cwd else None
                )
                self._discovery = observations.start(
                    self._launch_cwd, self._launch_command, env, data.parent.name if data else self._activity_id,
                )
                if data is not None:
                    env["PRIME_BUILD_OUT"] = str(data)
                script = _status_script(
                    self._launch_command,
                    completion_token[:token_midpoint],
                    completion_token[token_midpoint:],
                    report_cwd=self._discovery is not None and self._discovery.report_cwd,
                    managed=data is not None,
                )
                if not any(env.get(k) for k in ("BASH_ENV", "ENV", "BASH_FUNC_rg%%")):
                    self._rg_configured = bool(env.get("RIPGREP_CONFIG_PATH"))
                # Keep the kernel's copies through reap, even when exec'd tools
                # close all inherited descriptors before their first write.
                lease = cleanup.writer_fds(data)
                writers = lease.__enter__()
                self._writer_lease = lease
                self._proc = subprocess.Popen(
                    [_shell(), "-c", script],
                    cwd=self._launch_cwd,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    stdin=status_write,
                    pass_fds=writers,
                )
            else:
                self._proc = _winjob.spawn_in_job(
                    self._job, [_shell(), "-c", script], cwd=self._launch_cwd, env=env
                )
        except BaseException:
            self._finish_build(completed=False)
            for fd in (self._status_read, self._wake_read, self._wake_write):
                if fd >= 0:
                    os.close(fd)
            if self._job is not None:
                job, self._job = self._job, None
                _winjob.close(job)
            raise
        finally:
            if status_write >= 0:
                os.close(status_write)
        self._pid: int = self._proc.pid
        self._released = False
        with _live_lock:
            _live_handles.add(self)
            _activity_handles[self._activity_id] = self
        try:
            enrolled = _record_journal(self._pid, active=True)
        except BaseException:
            self._abort_spawn()
            raise
        if not enrolled:
            # Fail closed: a configured journal that cannot enroll the pid must
            # not let the command run (the host reaper would never see it).
            self._abort_spawn()
            raise RuntimeError(
                "bash(): orphan-journal enrollment failed (journal configured but the "
                "pid could not be recorded); the spawned process was killed"
            )
        if _IS_POSIX:
            # Journal first, then open the gate: the child does not run the user
            # command until this byte arrives. A failed write means the child
            # already died; the status/EOF paths report that normally.
            try:
                self._gate_opened = os.write(self._status_read, b"\n") == 1
            except OSError:
                pass
        else:
            # The child is already job-contained and journaled; resume is the
            # last step. A failed resume would strand a permanently suspended
            # child: fail closed via the assigned job.
            if not cast("_winjob.JobProcess", self._proc).resume():
                self._abort_spawn()
                raise RuntimeError("bash(): Windows job containment could not be established")
        try:
            threading.Thread(target=self._pump, daemon=True).start()
            threading.Thread(target=self._report, daemon=True).start()
            threading.Thread(target=self._watch, daemon=True).start()
        except BaseException:
            self._finish_build(completed=False)
            raise
        self._schedule_background_completion_notice()
        self._schedule_stall_watcher()

    @property
    def pid(self) -> int:
        self._released = True
        return self._pid

    def _init_stall_state(self, stall_timeout_s: float | None) -> None:
        self._stall_lock = threading.Lock()
        self._stall_timeout_s: float | None = _resolve_stall_timeout_seconds(stall_timeout_s)
        self._last_output_at: float = self._started
        self._stalled: bool = False
        self._stall_detected_at: float | None = None
        self._stall_alerted: bool = False
        self._stall_alert_count: int = 0
        self._stall_last_alert_at: float | None = None
        self._snoozed_until: float | None = None
        self._snooze_reason: str = ""
        self._stall_resolved: bool = False
        self._stall_resolve_note: str = ""
        self._stall_loop: asyncio.AbstractEventLoop | None = None
        self._stall_wakeup: asyncio.Event | None = None
        self._stall_watcher_task: asyncio.Task[None] | None = None

    @property
    def _creating_cell_task(self) -> asyncio.Task[Any] | None:
        ref = getattr(self, "_creating_cell_task_ref", None)
        if ref is None:
            return None
        task = ref()
        if task is None or task.done():
            self._creating_cell_task_ref = None
            return None
        return task

    @property
    def started_at(self) -> float:
        """Monotonic start timestamp for this command."""
        return self._started

    @property
    def last_output_at(self) -> float:
        """Monotonic timestamp of the most recent stdout/stderr bytes (or start time)."""
        with self._stall_lock:
            return self._last_output_at

    @property
    def stall_timeout_s(self) -> float | None:
        """Configured output-inactivity stall threshold in seconds, or None if disabled."""
        return self._stall_timeout_s

    @property
    def stalled(self) -> bool:
        """Whether this running command is currently flagged as output-stalled."""
        if self._done.is_set() or self._reaped:
            return False
        with self._stall_lock:
            return self._stalled

    @property
    def snoozed_until(self) -> float | None:
        """Monotonic timestamp until which stall alerts are snoozed, or None."""
        if self._done.is_set() or self._reaped:
            return None
        now = time.monotonic()
        with self._stall_lock:
            if self._snoozed_until is not None and self._snoozed_until > now:
                return self._snoozed_until
            return None

    @property
    def stall_resolved(self) -> bool:
        """Whether the current stall stretch has been marked resolved."""
        if self._done.is_set() or self._reaped:
            return False
        with self._stall_lock:
            return self._stall_resolved

    def snooze(self, minutes: float = 10.0, *, reason: str = "") -> dict[str, Any]:
        """Clear any active stall alert and suppress re-alerting for `minutes`."""
        valid_minutes = _validate_snooze_minutes(minutes)
        if not isinstance(reason, str):
            raise TypeError("reason must be a str")
        clean_reason = reason.strip()[:240]
        if self._done.is_set() or self._reaped:
            return {
                "pid": self._pid,
                "activity_id": self._activity_id,
                "command": _capped(self.command),
                "running": False,
                "snoozed": False,
                "minutes": valid_minutes,
                "snoozed_until": None,
                "reason": clean_reason,
            }
        until = time.monotonic() + valid_minutes * 60.0
        with self._stall_lock:
            self._stalled = False
            self._stall_alerted = False
            self._stall_alert_count = 0
            self._stall_last_alert_at = None
            self._stall_detected_at = None
            self._stall_resolved = False
            self._stall_resolve_note = ""
            self._snoozed_until = until
            self._snooze_reason = clean_reason
        self._wake_stall_watcher()
        return {
            "pid": self._pid,
            "activity_id": self._activity_id,
            "command": _capped(self.command),
            "running": True,
            "snoozed": True,
            "minutes": valid_minutes,
            "snoozed_until": until,
            "reason": clean_reason,
        }

    def resolve_stall(self, *, note: str = "") -> dict[str, Any]:
        """Mark the current stall handled until new output arrives or the process exits."""
        if not isinstance(note, str):
            raise TypeError("note must be a str")
        clean_note = note.strip()[:240]
        running = not (self._done.is_set() or self._reaped)
        with self._stall_lock:
            was_stalled = self._stalled
            self._stalled = False
            self._stall_alerted = False
            self._stall_detected_at = None
            self._snoozed_until = None
            self._snooze_reason = ""
            if running:
                self._stall_resolved = True
                self._stall_resolve_note = clean_note
            else:
                self._stall_resolved = False
                self._stall_resolve_note = ""
        self._wake_stall_watcher()
        return {
            "pid": self._pid,
            "activity_id": self._activity_id,
            "command": _capped(self.command),
            "running": running,
            "resolved": True,
            "was_stalled": was_stalled,
            "note": clean_note,
        }

    def _wake_stall_watcher(self) -> None:
        with self._stall_lock:
            loop = self._stall_loop
            wakeup = self._stall_wakeup
        if loop is not None and wakeup is not None:
            try:
                loop.call_soon_threadsafe(wakeup.set)
            except RuntimeError:
                pass

    def _note_output_activity(self) -> None:
        """Record real stdout/stderr bytes and clear stall/resolved state if set."""
        now = time.monotonic()
        should_wake = False
        with self._stall_lock:
            if now > self._last_output_at:
                self._last_output_at = now
            if self._stalled or self._stall_alerted or self._stall_resolved:
                self._stalled = False
                self._stall_alerted = False
                self._stall_alert_count = 0
                self._stall_last_alert_at = None
                self._stall_detected_at = None
                self._stall_resolved = False
                self._stall_resolve_note = ""
                should_wake = True
        if should_wake:
            self._wake_stall_watcher()

    def _clear_stall_on_exit(self) -> None:
        with self._stall_lock:
            self._stalled = False
            self._stall_alerted = False
            self._stall_alert_count = 0
            self._stall_last_alert_at = None
            self._stall_detected_at = None
            self._snoozed_until = None
            self._snooze_reason = ""
            self._stall_resolved = False
            self._stall_resolve_note = ""
        self._wake_stall_watcher()
        self._stall_watcher_task = None

    def _refresh_persistent_output_activity(self, now: float) -> None:
        del now

    def _passive_stall_poll_interval(self) -> float | None:
        return None

    def _schedule_stall_watcher(self) -> None:
        if self._stall_timeout_s is None or self._done.is_set() or self._reaped:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._stall_watcher_task = _notice_task(loop, self._watch_stall())

    async def _watch_stall(self) -> None:
        timeout_s = self._stall_timeout_s
        if timeout_s is None:
            return
        loop = asyncio.get_running_loop()
        wakeup = asyncio.Event()
        with self._stall_lock:
            self._stall_loop = loop
            self._stall_wakeup = wakeup
        repeat_s = max(timeout_s * 3.0, 300.0) if timeout_s >= 5.0 else timeout_s * 2.0
        try:
            while not self._done.is_set() and not self._reaped:
                wakeup.clear()
                now = time.monotonic()
                self._refresh_persistent_output_activity(now)
                with self._stall_lock:
                    if self._done.is_set() or self._reaped:
                        return
                    if self._stall_resolved or self._stall_alert_count >= _MAX_STALL_ALERTS:
                        sleep_s = self._passive_stall_poll_interval()
                    else:
                        if self._stall_alerted and self._stall_last_alert_at is not None:
                            deadline = self._stall_last_alert_at + repeat_s
                        else:
                            deadline = self._last_output_at + timeout_s
                        if self._snoozed_until is not None:
                            if self._snoozed_until > now:
                                deadline = max(deadline, self._snoozed_until)
                            else:
                                self._snoozed_until = None
                                self._snooze_reason = ""
                        sleep_s = deadline - now
                if sleep_s is None:
                    await wakeup.wait()
                    continue
                if sleep_s > 0:
                    try:
                        await asyncio.wait_for(wakeup.wait(), timeout=sleep_s)
                    except asyncio.TimeoutError:
                        pass
                    continue
                now = time.monotonic()
                self._refresh_persistent_output_activity(now)
                with self._stall_lock:
                    if self._done.is_set() or self._reaped:
                        return
                    if self._stall_resolved or self._stall_alert_count >= _MAX_STALL_ALERTS:
                        continue
                    if self._snoozed_until is not None:
                        if self._snoozed_until > now:
                            continue
                        self._snoozed_until = None
                        self._snooze_reason = ""
                    if self._stall_alerted and self._stall_last_alert_at is not None:
                        if now - self._stall_last_alert_at < repeat_s:
                            continue
                    elif now - self._last_output_at < timeout_s:
                        continue
                    self._stalled = True
                    self._stall_alerted = True
                    self._stall_alert_count += 1
                    self._stall_last_alert_at = now
                    if self._stall_detected_at is None:
                        self._stall_detected_at = now
                    idle_s = max(0.0, now - self._last_output_at)
                    duration_s = max(0.0, now - self._started)
                await self._emit_stall_notice(idle_s=idle_s, duration_s=duration_s)
        except asyncio.CancelledError:
            return
        finally:
            with self._stall_lock:
                self._stall_loop = None
                self._stall_wakeup = None
            self._stall_watcher_task = None

    async def _emit_stall_notice(self, *, idle_s: float, duration_s: float) -> None:
        from . import repl

        if not repl.is_active():
            return
        tail_snippet = _cap_stall_tail(self._buffer.text())
        payload: dict[str, Any] = {
            "type": "bash.stalled",
            "pid": self._pid,
            "command": _capped(self.command),
            "idleSeconds": round(idle_s, 3),
            "durationSeconds": round(duration_s, 3),
            "outputTail": tail_snippet,
            "activityId": self._activity_id,
        }
        # A foreground await can finish after a stall but before its queued
        # warning is delivered. Such a handle never emits bash.completed.
        # Arm the same withdrawal before yielding to the awaiting cell.
        with self._callback_lock:
            if self._notice_state is not NoticeLifecycle.QUEUED:
                return
            self._consumed_notice = functools.partial(self._notify_result_consumed, payload["command"])
        try:
            await repl.host_request(payload)
        except (OSError, RuntimeError):
            # Standalone runtimes or older hosts without bash.stalled stay usable.
            return

    def _stall_status_row(self, now: float) -> dict[str, Any]:
        self._refresh_persistent_output_activity(now)
        with self._stall_lock:
            last_output_at = self._last_output_at
            stalled = self._stalled
            snoozed_until = (
                self._snoozed_until
                if self._snoozed_until is not None and self._snoozed_until > now
                else None
            )
            snooze_reason = self._snooze_reason if snoozed_until is not None else ""
            stall_resolved = self._stall_resolved
            resolve_note = self._stall_resolve_note if stall_resolved else ""
        row: dict[str, Any] = {
            "pid": self._pid,
            "activity_id": self._activity_id,
            "command": _capped(self.command),
            "started_at": self._started,
            "last_output_at": last_output_at,
            "duration_s": round(max(0.0, now - self._started), 3),
            "idle_s": round(max(0.0, now - last_output_at), 3),
            "stall_timeout_s": self._stall_timeout_s,
            "stalled": stalled,
            "snoozed": snoozed_until is not None,
            "snoozed_until": snoozed_until,
            "snooze_remaining_s": round(max(0.0, snoozed_until - now), 3) if snoozed_until is not None else None,
            "snooze_reason": snooze_reason,
            "stall_resolved": stall_resolved,
            "resolve_note": resolve_note,
            "persistent": isinstance(self, PersistentBashHandle),
        }
        if stalled:
            row["tail"] = _cap_stall_tail(self._buffer.text())
        return row

    @property
    def running(self) -> bool:
        """False only once the group is reaped and the foreground result is ready."""
        # Reaping must disarm kill() before the final output drains. Conversely,
        # `cmd &` can publish a result while the group is still live.
        self._released = True
        self._observe_result()
        return not (self._reaped and self._done.is_set())

    def output(self) -> str:
        self._released = True
        self._observe_result()
        self._note_result_consumed()
        return self._buffer.text()

    def tail(self, n: int = 50) -> str:
        self._released = True
        self._observe_result()
        self._note_result_consumed()
        return "\n".join(self._buffer.text().splitlines()[-n:])

    def poll(self) -> BashResult | None:
        self._released = True
        self._observe_result()
        self._note_result_consumed()
        return self._result if self._done.is_set() else None

    def kill(self, sig: int = signal.SIGTERM, grace: float = 5.0) -> None:
        # Guard on group death, not _done: kill() must still reach a lingering
        # background group after the foreground result was already delivered.
        self._released = True
        if self._reaped:
            return
        if not _IS_POSIX:
            with self._kill_lock:
                if self._reaped:  # re-check: _watch may have reaped while we waited
                    return
                # Check liveness before terminating so a late kill() racing with
                # natural exit does not relabel an already-exited command as stopped.
                already_exited = self._done.is_set()
                if not already_exited:
                    try:
                        already_exited = self._proc.poll() is not None
                    except OSError:
                        already_exited = True
                if self._job is not None and _winjob.terminate(self._job):
                    if not already_exited:
                        with self._callback_lock:
                            if not self._done.is_set():
                                self._stop_requested = True
                    return
                # TerminateJobObject failed or reap raced: taskkill fallback.
                # _watch() acquires _kill_lock before finalizing on Windows, so
                # _stop_requested can wait until termination is confirmed.
                killed = _taskkill_tree(self._pid)
                if not killed:
                    still_alive = not self._done.is_set()
                    if still_alive:
                        try:
                            still_alive = self._proc.poll() is None
                        except OSError:
                            still_alive = False
                    if still_alive:
                        try:
                            # JobProcess.kill() returns True only when
                            # TerminateProcess terminated a live process;
                            # Popen.kill() returns None.
                            killed = self._proc.kill() is not False
                        except OSError:
                            pass
                if killed and not already_exited:
                    with self._callback_lock:
                        if not self._done.is_set():
                            self._stop_requested = True
            return
        already_exited = self._proc is not None and self._proc.returncode is not None
        if isinstance(self, PersistentBashHandle) and not already_exited:
            already_exited = os.path.exists(self._rc_path)
        with self._callback_lock:
            if self._reaped:
                return
            delivered = _deliver_signal_group(self._pid, sig)
            if delivered and sig != 0 and sig not in _NON_TERMINATING_SIGNALS:
                # Even a stop after the foreground result can interrupt a writer.
                self._writer_interrupted = True
            if (
                delivered
                and sig != 0
                and sig not in _NON_TERMINATING_SIGNALS
                and not already_exited
                and not self._done.is_set()
                and self._status is None
            ):
                self._stop_signals.add(int(sig))
        if sig == signal.SIGTERM:
            timer = threading.Timer(grace, self._force_kill)
            timer.daemon = True
            timer.start()

    def _force_kill(self) -> None:
        already_exited = self._proc is not None and self._proc.returncode is not None
        with self._callback_lock:
            if self._reaped:
                return
            delivered = _deliver_signal_group(self._pid, signal.SIGKILL)
            if delivered:
                self._writer_interrupted = True
            if (
                delivered
                and not already_exited
                and not self._done.is_set()
                and self._status is None
            ):
                self._stop_signals.add(int(signal.SIGKILL))

    def _pump(self) -> None:
        stdout = self._proc.stdout
        assert stdout is not None
        if not _IS_POSIX:
            try:
                while chunk := stdout.read1(_READ_CHUNK):
                    self._pump_transfer = True
                    try:
                        self._buffer.write(chunk)
                        self._note_output_activity()
                    finally:
                        self._pump_transfer = False
            except (OSError, ValueError):
                pass
            finally:
                try:
                    stdout.close()
                except OSError:
                    pass
                self._eof.set()
            return
        fd = stdout.fileno()
        try:
            with selectors.DefaultSelector() as sel:
                sel.register(fd, selectors.EVENT_READ)
                while True:
                    sel.select()
                    self._pump_transfer = True
                    try:
                        chunk = os.read(fd, _READ_CHUNK)
                        if not chunk:
                            break
                        self._consume_output(chunk)
                    finally:
                        self._pump_transfer = False
        except (OSError, ValueError):
            pass
        self._abandon_completion()
        try:
            stdout.close()
        except OSError:
            pass
        self._eof.set()

    def _consume_output(self, chunk: bytes) -> None:
        marker = self._completion_marker
        assert marker is not None
        got_user_bytes = False
        with self._completion_lock:
            if self._completion_terminal.is_set():
                if chunk:
                    self._buffer.write(chunk)
                    got_user_bytes = True
            else:
                data = self._completion_pending + chunk
                marker_at = data.find(marker)
                if marker_at >= 0:
                    pre = data[:marker_at]
                    post = data[marker_at + len(marker) :]
                    if pre:
                        self._buffer.write(pre)
                        got_user_bytes = True
                    self._completion_pending = b""
                    self._completion_output, self._completion_intact = self._buffer.snapshot()
                    self._completion_terminal.set()
                    if post:
                        self._buffer.write(post)
                        got_user_bytes = True
                else:
                    retained = 0
                    for size in range(min(len(data), len(marker) - 1), 0, -1):
                        if data.endswith(marker[:size]):
                            retained = size
                            break
                    emitted = data[:-retained] if retained else data
                    if emitted:
                        self._buffer.write(emitted)
                        got_user_bytes = True
                    self._completion_pending = data[-retained:] if retained else b""
        if got_user_bytes:
            self._note_output_activity()

    def _abandon_completion(self) -> None:
        with self._completion_lock:
            if self._completion_terminal.is_set():
                return
            self._buffer.write(self._completion_pending)
            self._completion_pending = b""
            self._completion_terminal.set()

    def _wait_for_completion(self) -> str | None:
        self._completion_terminal.wait()
        return self._completion_output

    def _report(self) -> None:
        # Finalize at foreground completion (status channel), not EOF, so
        # `cmd &` does not hang the await; the shell then `wait`s for its
        # background jobs, keeping the journaled group identity alive.
        status: int | None = None
        try:
            status = self._read_status()
            # Reserve the delivered status before draining so a shell death during
            # the drain window cannot override it with wait()'s signal exit code.
            with self._callback_lock:
                self._status = status
        finally:
            # _watch blocks on this event without a timeout, so every exit path
            # (parsed status, EOF, garbage, exception) must set it.
            self._status_known.set()
        if status is not None:
            output = self._wait_for_completion()
            if output is None:
                self._drain_grace()
            self._finalize(status, output)

    def _finish_build(self, *, completed: bool, success: bool = False) -> None:
        # Only the watcher can commit a successful exit. On any uncertain
        # launch or stop tell scratch to block, without changing the shell rc.
        lease, self._writer_lease = self._writer_lease, None
        if lease is not None:
            try:
                lease.__exit__(None, None, None)
            except OSError:
                completed = False
        managed, self._managed = self._managed, None
        if managed is not None:
            try:
                if completed and success and self._writer_ack:
                    managed.__exit__(None, None, None)
                else:
                    managed.__exit__(RuntimeError, RuntimeError("unfinished shell build"), None)
            except Exception:
                # scratch records the hold (e.g. an inherited writer lease).
                completed = False
        if self._discovery is not None:
            # A normally reaped nonzero exit ends discovery, not cleanup consent.
            self._discovery.publish("finished" if completed else "interrupted", cwd=self._completion_cwd)
            self._discovery = None

    def _watch(self) -> None:
        # Observe shell death independently of the status socket: an early
        # `exit`/`exec`/`set -e`/fatal signal skips `printf`, and background
        # children can hold the socket open past the shell's lifetime.
        try:
            exit_code = self._proc.wait()
        except BaseException:
            self._finish_build(completed=False)
            raise
        if self._wake_write >= 0:
            # Unblock _read_status: background children can hold the status socket
            # open past the shell's lifetime via bash's saved-fd duplicate.
            try:
                os.write(self._wake_write, b"x")
            except OSError:
                pass
            os.close(self._wake_write)
        # _report always sets _status_known (try/finally), so wait indefinitely:
        # a slow reporter can never lose a delivered status to wait()'s code.
        self._status_known.wait()
        with self._callback_lock:
            delivered = self._status
        finalize_callbacks: list[Callable[[], None]] = []
        needs_finalize = delivered is None and not self._done.is_set()
        with self._kill_lock:
            reaped = self._reap_group()
            self._reaped = True
            if not _IS_POSIX:
                # Reaped: pid fallbacks are gone, so the handle may finally close.
                cast("_winjob.JobProcess", self._proc).close()
        # Only the actual shell exit counts, not a foreground result or a bounded await.
        if _IS_POSIX:
            if self._managed is not None:
                # A background status can arrive well before the writer ack.
                # After wait() any ack is already buffered; never wait for EOF
                # from a descendant that inherited a copy of the socket.
                try:
                    if delivered is not None and not self._writer_ack:
                        os.set_blocking(self._status_read, False)
                        self._writer_ack = os.read(self._status_read, 1) == b"!"
                except OSError:
                    self._writer_ack = False
                finally:
                    os.close(self._status_read)
            with self._callback_lock:
                completed = reaped and self._gate_opened and not self._writer_interrupted and exit_code >= 0
            self._finish_build(completed=completed, success=exit_code == 0 and delivered in (None, 0))
            if (
                completed and self._cargo_finished is not None
                and self._cargo_cwd in (self._launch_cwd, self._completion_cwd)
            ):
                self._cargo_finished()
        if needs_finalize:
            if not _IS_POSIX:
                # All job members are now terminated; drain final pipe bytes
                # before abandoning completion framing and freezing the result.
                self._drain_grace()
                self._abandon_completion()
                with self._kill_lock:
                    # Serialize finalization with any in-flight Windows kill() so
                    # _stop_requested reflects confirmed termination before _stopped
                    # freezes, without holding _kill_lock across done callbacks.
                    finalize_callbacks = self._finalize_locked(exit_code)
            else:
                # All group members are now reaped, so let _pump() consume any
                # completion marker or EOF before abandoning completion framing.
                with self._completion_lock:
                    output = (
                        self._completion_output
                        if self._completion_terminal.is_set()
                        else None
                    )
                if output is None:
                    self._drain_grace()
                    with self._completion_lock:
                        output = (
                            self._completion_output
                            if self._completion_terminal.is_set()
                            else None
                        )
                    if output is None:
                        self._abandon_completion()
                finalize_callbacks = self._finalize_locked(exit_code, output)
        for callback in finalize_callbacks:
            callback()
        self._clear_stall_on_exit()
        with self._callback_lock:
            callback, self._reap_callback = self._reap_callback, None
        if callback is not None:
            callback()
        if reaped:
            _record_journal(self._pid, active=False)
        self._creating_cell_task_ref = None
        self._stall_watcher_task = None
        with _live_lock:
            _live_handles.discard(self)
            _activity_order.append(self._activity_id)
            while len(_activity_order) > _ACTIVITY_HISTORY_CAP:
                _activity_handles.pop(_activity_order.popleft(), None)

    def _reap_group(self) -> bool:
        # Group liveness, not leader death, gates the inactive record: members
        # that outlive the leader would leak behind a stale journal anchor.
        if not _IS_POSIX:
            # Terminate then close the last handle: kill-on-close reaps
            # stragglers. An unproven terminate falls back to taskkill; if
            # that also fails the record stays active for the host reaper.
            delivered = False
            if self._job is not None:
                delivered = _winjob.terminate(self._job)
                job, self._job = self._job, None
                _winjob.close(job)
            return delivered or _taskkill_tree(self._pid)
        if not self._group_alive():
            return True  # group already gone
        self._writer_interrupted = True
        return _signal_group(self._pid, signal.SIGKILL)

    def _read_status(self) -> int | None:
        if self._status_read < 0:
            return None
        try:
            # DefaultSelector (kqueue/epoll) instead of select(): select() rejects
            # fds >= FD_SETSIZE (1024) even when the process fd limit is higher.
            with selectors.DefaultSelector() as sel:
                sel.register(self._status_read, selectors.EVENT_READ)
                sel.register(self._wake_read, selectors.EVENT_READ)
                reading_cwd = self._discovery is not None and self._discovery.report_cwd
                cwd = b""
                line = b""
                while b"\n" not in line:
                    ready = {key.fd for key, _ in sel.select()}
                    # Prefer status bytes: any status write happens before shell exit,
                    # so it is already readable whenever the wake fd fires.
                    if self._status_read not in ready:
                        break  # shell died without writing a status
                    chunk = os.read(self._status_read, 64)
                    if not chunk:
                        break  # EOF without a full status line
                    if reading_cwd:
                        # Paths can contain newlines but never NUL. Drain an
                        # overlong path without losing a background status.
                        prefix, separator, chunk = chunk.partition(b"\0")
                        if len(cwd) <= 4097:
                            cwd += prefix
                        reading_cwd = not separator
                    line += chunk
            if not reading_cwd and len(cwd) <= 4097 and cwd.startswith(b"/") and cwd.endswith(b"\n"):
                self._completion_cwd = os.fsdecode(cwd[:-1])
            # A fast managed job can send the writer ack in the same read as
            # its foreground status, or with no status when it has no jobs.
            ack = self._managed is not None and line.endswith(b"!")
            if ack:
                line = line[:-1]
            status = int(line) if line else None
            self._writer_ack = ack
            return status
        except (OSError, ValueError):
            return None
        finally:
            if self._managed is None:
                os.close(self._status_read)
            os.close(self._wake_read)

    def _drain_grace(self) -> None:
        # Best-effort fallback when process exit/EOF arrives without a sentinel.
        deadline = time.monotonic() + 0.5
        size = self._buffer.size()
        while time.monotonic() < deadline:
            if self._completion_terminal.is_set() or self._eof.wait(0.05):
                return
            if self._completion_terminal.is_set():
                return
            # A chunk between pipe read and buffer commit (transfer flag) is
            # invisible to both FIONREAD and the buffer size; wait it out.
            if self._pump_transfer:
                deadline = time.monotonic() + 0.5
                size = self._buffer.size()
                continue
            if self._pipe_pending():
                size = self._buffer.size()
                continue
            current = self._buffer.size()
            if current == size:
                return
            size = current

    def _pipe_pending(self) -> bool:
        # POSIX only: FIONREAD on the capture pipe; Windows keeps the
        # quiescence heuristic (best-effort parity).
        if not _IS_POSIX or self._eof.is_set():
            return False
        stdout = self._proc.stdout
        if stdout is None:
            return False
        try:
            pending = struct.unpack("i", fcntl.ioctl(stdout.fileno(), termios.FIONREAD, struct.pack("i", 0)))[0]
        except (OSError, ValueError):
            return False
        return pending > 0

    def _finalize_locked(
        self,
        exit_code: int,
        output: str | None = None,
        *,
        killed_without_rc: bool = False,
    ) -> list[Callable[[], None]]:
        with self._callback_lock:
            if self._done.is_set():
                return []
            # Freeze explicit-stop provenance when the foreground result settles:
            # exit 0 always remains a normal finish, later descendant cleanup
            # kills cannot retroactively relabel an already-settled result, and
            # POSIX requires observed signal termination matching a signal we
            # delivered (so ignored signals followed by a natural nonzero exit
            # are not misclassified as stopped).
            if exit_code == 0:
                self._stopped = False
            elif not _IS_POSIX:
                self._stopped = self._stop_requested
            else:
                self._stopped = (
                    (exit_code < 0 and -exit_code in self._stop_signals)
                    or (exit_code > 128 and (exit_code - 128) in self._stop_signals)
                    or (killed_without_rc and bool(self._stop_signals))
                )
            self._result = BashResult(
                exit_code=exit_code,
                output=self._buffer.text() if output is None else output,
                duration=time.monotonic() - self._started,
            )
            self._done.set()
            callbacks = self._callbacks
            self._callbacks = []
        self._clear_stall_on_exit()
        return callbacks

    def _finalize(
        self,
        exit_code: int,
        output: str | None = None,
        *,
        killed_without_rc: bool = False,
    ) -> None:
        for callback in self._finalize_locked(
            exit_code, output, killed_without_rc=killed_without_rc
        ):
            callback()

    def _add_done_callback(self, callback: Callable[[], None]) -> None:
        with self._callback_lock:
            if not self._done.is_set():
                self._callbacks.append(callback)
                return
        callback()

    def _remove_done_callback(self, callback: Callable[[], None]) -> None:
        with self._callback_lock:
            try:
                self._callbacks.remove(callback)
            except ValueError:
                pass

    def _observe_result(
        self, result: BashResult | None = None, *, awaiter: asyncio.Task[Any] | None = None
    ) -> None:
        """Reads and snapshots can veto a check; only a terminal await can supply an exit."""
        from . import repl

        # The POSIX status channel reports only the foreground when jobs remain.
        # Even after reap, that result cannot tell us how those jobs exited.
        foreground_only = self._status is not None
        if foreground_only:
            result = None
        if probe := _in_probe.get():
            if result is None:
                if foreground_only or (
                    self._activity_id not in probe.pending and self._activity_id not in probe.observed
                ):
                    probe.failed = True
                return
            _track_shell(self._activity_id, result.exit_code)
            if (
                self._explicit_probe is not None
                and self._explicit_probe[0] == probe.run_id
                and (context := _current_cell_completion_context()) is not None
                and context[0] is self._creating_cell_finished
                and not context[0].is_set()
            ):
                repl._send({
                    "event": "verify_exit",
                    "id": repl.current_cell_id(),
                    "data": {
                        "runId": probe.run_id,
                        "activityId": self._activity_id,
                        "commandDigest": self._explicit_probe[1],
                        "exitCode": result.exit_code,
                    },
                })
                self._explicit_probe = None
            return
        # A wrapper can stop waiting after entry. Unlike notice suppression,
        # success requires the cell to still be joined at the terminal await.
        # Reaping may already have cleared the handle's weak task reference.
        if result is not None and result.exit_code == 0:
            context = _current_cell_completion_context()
            if (
                context is None or context[0] is not self._creating_cell_finished
                or not _creating_cell_waits_for(context[1], awaiter)
            ):
                result = None
        delivered = repl.record_check(
            self._activity_id,
            exit_code=result.exit_code if result is not None else None,
            output=result.output if result is not None and self._completion_intact else None,
            result=result,
        )
        if delivered and result is not None:
            self._pending_probe = None

    def _note_result_consumed(self) -> None:
        """Record a read of the finished result from any cell or task while a
        cell is live: a read before completion does not count, and neither does
        a read with no live cell (it reaches nobody, and the notice is the idle
        session's only wake-up). Read before the notice left the kernel, the
        notice is never sent; read after, the host is asked to withdraw it."""
        if not self._done.is_set():
            return
        if _live_cell_owner() is None:
            return
        with self._callback_lock:
            if self._notice_state is NoticeLifecycle.QUEUED:
                self._notice_state = NoticeLifecycle.CONSUMED
            elif self._notice_state is NoticeLifecycle.SENT:
                self._notice_state = NoticeLifecycle.WITHDRAWN
            else:
                return
            notice, self._consumed_notice = self._consumed_notice, None
        if notice is not None:
            notice()

    def _claim_notice(self) -> bool:
        """Mark the notice as sent unless a read already consumed it."""
        with self._callback_lock:
            if self._notice_state is not NoticeLifecycle.QUEUED:
                return False
            self._notice_state = NoticeLifecycle.SENT
            return True

    def _schedule_background_completion_notice(self) -> None:
        cell_finished = self._creating_cell_finished
        if cell_finished is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        from . import repl

        activity = {"id": self._activity_id, "pid": self._pid, "active": True}
        # Publish synchronously before bash() returns and the creating cell can end.
        repl.emit({"application/vnd.prime-agent.bash-activity+json": activity})
        notice = self._notify_background_completion(cell_finished, activity)
        try:
            _notice_task(loop, notice)
        except BaseException:
            self.kill(signal.SIGKILL if _IS_POSIX else signal.SIGTERM)
            notice.close()
            repl.emit({"application/vnd.prime-agent.bash-activity+json": {**activity, "active": False}})
            raise

    async def _notify_background_completion(
        self, cell_finished: asyncio.Event, activity: dict[str, Any]
    ) -> None:
        from . import repl

        try:
            result = await self._wait()
            await self._wait_reaped()
            # The cell may do other work before awaiting this handle. Do not classify
            # it as detached until that whole cell has crossed its completion barrier.
            await cell_finished.wait()
            # An await of THIS handle that is still in flight owns the
            # completion: let it resolve and count the result as consumed
            # before deciding whether anything must be announced. A notice
            # fired between the exit and the await would interrupt the
            # awaiting cell and lose the result.
            await self._awaiters_free_event().wait()
            if self._awaited_by_creating_cell or not repl.is_active() or not self._claim_notice():
                return
            command = _capped(self.command)
            payload: dict[str, Any] = {
                "type": "bash.completed",
                "pid": self._pid,
                "command": command,
                "exitCode": result.exit_code,
                "outputTail": result.output[-_COMPLETION_NOTICE_TAIL_CAP:],
            }
            if self._stopped:
                payload["stopped"] = True
            reply = await repl.host_request(payload)
            if isinstance(reply, dict) and reply.get("status") == "ok":
                # Notice accepted by the host; later reads must ask it to withdraw.
                self._arm_consumed_notice(command)
            else:
                sys.stderr.write(
                    f"Background bash completion follow-up for pid {self._pid} was not accepted. "
                    "Inspect the saved handle with poll(), output(), or tail().\n"
                )
        except (OSError, RuntimeError):
            # Standalone runtimes have no host handler, and teardown can close
            # the bridge while a process is finishing. Shell results stay usable.
            return
        finally:
            if self._done.is_set():
                self._creating_cell_finished = None
            # Reap and deliver (or report rejection) before releasing kernel residency.
            release = {**activity, "active": False}
            # Reading a detached handle can suppress its notice, not its failure.
            if (
                self._pending_probe is not None and self._result is not None and self._result.exit_code != 0
                and not self._stopped and cell_finished.is_set()
            ):
                release.update(failedProbe=self._pending_probe, exitCode=self._result.exit_code)
            repl.emit({"application/vnd.prime-agent.bash-activity+json": release})

    def _arm_consumed_notice(self, command: str) -> None:
        # Armed only post-acceptance: the withdrawal can never overtake its notice.
        dispatch = functools.partial(self._notify_result_consumed, command)

        with self._callback_lock:
            if self._notice_state is NoticeLifecycle.SENT:
                self._consumed_notice = dispatch
                return
        dispatch()

    def _notify_result_consumed(self, command: str) -> None:
        """Ship the withdrawal inside the read, ahead of the cell's done event.

        The host delivers a queued notice at the reading cell's turn boundary,
        which begins when that cell's done event is processed: a withdrawal
        frame that leaves the kernel after done arrives too late, and the stale
        notice wakes the model anyway. Reads happen inside a live cell, so
        writing the frame right here puts it ahead of done on the wire, where
        the host must withdraw before it can dispatch. The reply never matters
        (unknown reply ids are dropped), so the request is fire-and-forget:
        no future to await, no event-loop hop that could run after the cell.
        """
        from . import repl

        if not repl.is_active():
            return
        repl._send(
            {
                "event": "host_request",
                "id": uuid.uuid4().hex,
                "data": {"type": "bash.consumed", "pid": self._pid, "command": command},
            }
        )

    async def _wait_reaped(self) -> None:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[None] = loop.create_future()

        def wake() -> None:
            try:
                loop.call_soon_threadsafe(lambda: future.done() or future.set_result(None))
            except RuntimeError:
                pass

        with self._callback_lock:
            if self._reaped:
                return
            self._reap_callback = wake
        try:
            await future
        finally:
            with self._callback_lock:
                if self._reap_callback is wake:
                    self._reap_callback = None

    async def _wait(self) -> BashResult:
        # Asyncio-native wakeup: no executor thread is parked for the command's
        # duration, so many concurrent awaits cannot exhaust the default pool.
        if self._done.is_set():
            assert self._result is not None
            return self._result
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()

        def _wake() -> None:
            try:
                loop.call_soon_threadsafe(lambda: fut.done() or fut.set_result(None))
            except RuntimeError:
                pass  # awaiting loop already closed

        self._add_done_callback(_wake)
        try:
            await fut
        finally:
            self._remove_done_callback(_wake)
        assert self._result is not None
        return self._result

    async def _terminate_owned_on_cancel(self) -> None:
        # Signal synchronously first: even if the cleanup awaits below are
        # re-cancelled, TERM is already delivered and the escalation timer
        # armed. The confirm wait runs as a shielded task so repeated
        # cancels of this task cannot skip it (they re-raise into awaits
        # inside this except block); the loop re-awaits until it finishes
        # (the confirm coroutine itself is bounded).
        self.kill(grace=_CANCEL_TERM_GRACE)
        confirm = asyncio.ensure_future(self._confirm_group_exit())
        while not confirm.done():
            try:
                await asyncio.shield(confirm)
            except asyncio.CancelledError:
                continue

    async def _wait_owned(self) -> BashResult:
        # One-shot `await bash(cmd)` owns the process: a cancelled await (e.g.
        # a kernel interrupt) must not leave the command running. TERM, bounded
        # grace, group KILL, then a bounded confirmed-exit wait before the
        # CancelledError propagates, so no side effect can land after it.
        try:
            return await self._wait()
        except asyncio.CancelledError:
            await self._terminate_owned_on_cancel()
            raise

    async def _confirm_group_exit(self) -> None:
        if not await self._await_group_death(_CANCEL_TERM_GRACE):
            if _IS_POSIX:
                _signal_group(self._pid, signal.SIGKILL)
            else:
                # kill() holds the escalation lock; to_thread keeps the loop free.
                await asyncio.to_thread(self.kill)
            await self._await_group_death(_CANCEL_KILL_WAIT)

    def _group_alive(self) -> bool:
        if not _IS_POSIX:
            job = self._job  # snapshot: _watch may clear it concurrently
            if job is not None:
                # Job accounting sees detached descendants a dead leader hides.
                empty = _winjob.is_empty(job)
                if empty is not None:
                    return not empty
            return self._proc.poll() is None
        try:
            os.killpg(self._pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            pass
        return True

    async def _await_group_death(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while self._group_alive():
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(0.02)
        return True

    def _abort_spawn(self) -> None:
        # Enrollment or containment failed before the gate opened (POSIX) or
        # while the child is still suspended, before resume (Windows): kill
        # the child and unwind the handle before threads start.
        self._finish_build(completed=False)
        if _IS_POSIX:
            for fd in (self._status_read, self._wake_read, self._wake_write):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            self._status_read = self._wake_read = self._wake_write = -1
            delivered = _signal_group(self._pid, signal.SIGKILL)
        else:
            with self._kill_lock:
                delivered = False
                if self._job is not None:
                    delivered = _winjob.terminate(self._job)
                    job, self._job = self._job, None
                    _winjob.close(job)
                if not delivered:
                    # Pre-resume abort: the never-run leader has no descendants, so a
                    # delivered kill retires the journal record.
                    try:
                        self._proc.kill()
                        delivered = True
                    except OSError:
                        pass
        if self._proc.stdout is not None:
            self._proc.stdout.close()
        # The blocking wait stays outside the lock: hProcess is still open, so a
        # concurrent raw-pid fallback stays pinned to the right process.
        try:
            self._proc.wait(timeout=5)
        except (OSError, subprocess.SubprocessError):
            pass
        with self._kill_lock:
            self._reaped = True
            if not _IS_POSIX:
                # Reaped commits before close: later lock holders skip raw-pid fallbacks.
                cast("_winjob.JobProcess", self._proc).close()
        with _live_lock:
            _live_handles.discard(self)
            _activity_handles.pop(self._activity_id, None)
        if delivered:
            _record_journal(self._pid, active=False)

    # Awaiters of THIS handle, anywhere in the session: a later cell can
    # await a handle an earlier cell created, and the completion notice must
    # not fire between the process exit and the await that is resolving it —
    # that arrival would interrupt the awaiting cell and lose the result the
    # await was about to return. The event is set while no await is in
    # flight, so the notice waits for every awaiter to clear.
    def _awaiters_free_event(self) -> asyncio.Event:
        event = getattr(self, "_awaiter_free", None)
        if event is None:
            event = asyncio.Event()
            event.set()
            self._awaiter_free = event
        return event

    def _begin_await(self) -> None:
        self._awaiters = getattr(self, "_awaiters", 0) + 1
        self._awaiters_free_event().clear()

    def _end_await(self) -> None:
        self._awaiters = max(0, getattr(self, "_awaiters", 1) - 1)
        if self._awaiters == 0:
            self._awaiters_free_event().set()

    def __await__(self) -> Generator[Any, None, BashResult | BashSnapshot]:
        # A handle awaited before any other API use is a one-shot command tied
        # to the await (kill-on-cancel); touching the handle API first marks it
        # as a deliberate background handle whose awaits only wait. Both paths
        # wait at most the yield window, then degrade to this live handle.
        try:
            current_task = asyncio.current_task()
        except RuntimeError:
            current_task = None
        creating_cell_waited = _creating_cell_waits_for(self._creating_cell_task, current_task)
        owned = not self._released
        self._released = True
        completed = False
        degraded = False
        cancelled = False
        self._begin_await()
        try:
            # A verification probe owns the verdict. Its outer REPL cell can
            # detach normally while this await waits for a terminal exit.
            if _completion_notices_wired and self._result is None and not _in_probe.get():
                try:
                    bound: float | None = yield from _effective_yield_after_seconds(
                        exclude=self
                    ).__await__()
                except asyncio.CancelledError:
                    cancelled = True
                    if owned:
                        yield from self._terminate_owned_on_cancel().__await__()
                    raise
            else:
                bound = None
            try:
                result = yield from _bounded_wait(self, owned=owned, bound=bound).__await__()
            except asyncio.CancelledError:
                cancelled = True
                raise
            if result is None:
                degraded = True
            else:
                completed = True
        finally:
            # A degraded await — or one aborted by a non-cancellation error that
            # left the process running — never completed or killed the command,
            # so [bash-done] must still fire.
            if (
                not degraded
                and (completed or (owned and cancelled))
                and (
                    creating_cell_waited
                    or _creating_cell_waits_for(self._creating_cell_task, current_task)
                )
            ):
                self._awaited_by_creating_cell = True
            if completed:
                self._note_result_consumed()
            self._end_await()
        self._observe_result(result, awaiter=current_task)
        if degraded:
            snapshot = self._degrade_snapshot()
            self._mark_awaited_snapshot()
            # Only the calling cell's own await gets the note, while that cell
            # runs (beside a newer cell too): a background task's note would
            # land in a later, unrelated cell's output.
            context = _current_cell_completion_context()
            if context is not None and _creating_cell_waits_for(context[1], current_task):
                _note_degrade(snapshot)
            return snapshot
        return cast("BashResult", result)

    def _mark_awaited_snapshot(self) -> None:
        """Flag this handle's degraded await to the host.

        The marker rides the bash-activity lifecycle: the host pairs it
        with the handle's eventual `active: false`, so only handles that
        publish activity may mark (persistent shells never do — their
        completion path emits no activity frames, so a marker would strand
        a pending await the host can never release).
        """
        if self._creating_cell_finished is None:
            return
        from . import repl

        if not repl.is_active():
            return
        repl.emit(
            {
                "application/vnd.prime-agent.bash-activity+json": {
                    "id": self._activity_id,
                    "pid": self._pid,
                    "active": True,
                    "awaitedSnapshot": True,
                }
            }
        )

    def _degrade_snapshot(self) -> BashSnapshot:
        """Read the internal buffer directly: the public readers count as a
        result read, which would withdraw the [bash-done] notice the degrade
        must keep alive."""
        return BashSnapshot(
            output=self._buffer.text(),
            duration=time.monotonic() - self._started,
            result_time=datetime.now(timezone.utc),
            handle=self,
        )

    def __reduce__(self) -> NoReturn:
        # Reviving a handle would resurrect a stale pid and raw fd numbers: dill
        # restores the pickled pipe by reopening its fd number in the new kernel
        # (and closing it), so a snapshot must never persist a live handle.
        raise TypeError("cannot pickle 'BashHandle' object: live process handle")

    def __repr__(self) -> str:
        state = f"exit_code={self._result.exit_code}" if self._result else "running"
        return f"<BashHandle pid={self._pid} {state} command={self.command!r}>"


def _parse_dropped_marker(middle: bytes) -> int | None:
    if (
        len(middle) <= 128
        and middle.startswith(b"\n... [")
        and middle.endswith(b" bytes dropped] ...\n")
        and middle[6:-20].isdigit()
    ):
        return int(middle[6:-20])
    return None


def _persistent_output_total_bytes(path: str) -> int | None:
    try:
        f = open(path, "rb")
    except OSError:
        return None
    with f:
        size = os.fstat(f.fileno()).st_size
        if size <= _HEAD_CAP + _TAIL_CAP:
            return size
        extra = size - _HEAD_CAP - _TAIL_CAP
        if extra <= 128:
            middle = os.pread(f.fileno(), extra, _HEAD_CAP)
            dropped = _parse_dropped_marker(middle)
            if dropped is not None:
                return _HEAD_CAP + _TAIL_CAP + dropped
        return size


class _OutputFile:
    """Bounded view of a persistent shell's output file: first _HEAD_CAP plus last _TAIL_CAP bytes.

    keep() holds the final text in memory, so the file can be removed.
    """

    def __init__(self, path: str) -> None:
        self._path = path
        self._kept: str | None = None

    def keep(self) -> None:
        self._kept = self.text()

    def text(self) -> str:
        if self._kept is not None:
            return self._kept
        try:
            f = open(self._path, "rb")
        except FileNotFoundError:
            return ""
        with f:
            size = os.fstat(f.fileno()).st_size
            if size <= _HEAD_CAP + _TAIL_CAP:
                return f.read(size).decode("utf-8", errors="replace")
            head = f.read(_HEAD_CAP)
            extra = size - _HEAD_CAP - _TAIL_CAP
            dropped: int | None = None
            if extra <= 128:
                dropped = _parse_dropped_marker(f.read(extra))
            f.seek(size - _TAIL_CAP)
            tail = f.read(_TAIL_CAP)
        dropped_bytes = extra if dropped is None else dropped
        marker = f"\n... [{dropped_bytes} bytes dropped] ...\n"
        return head.decode("utf-8", errors="replace") + marker + tail.decode("utf-8", errors="replace")


class PersistentBashHandle(BashHandle):
    """bash(..., persistent=True); see bash() for its lifecycle.

    Its record (assigned to the session), output, and exit status are files in
    the agent dir's persistent-shells home instead of an orphan journal entry.
    Awaits never own it: cancelling an await leaves it running. Finished
    output is kept in memory. Files remain recoverable on read errors or when
    a leaderless group cannot be verified because no watcher saw its leader
    exit; such a group is never signalled using only its old numeric
    process-group id.
    """

    def __init__(
        self,
        command: str,
        shell_id: str,
        pid: int,
        start_id: str,
        started_at: str,
        home: str,
        proc: subprocess.Popen[bytes] | None,
        running: bool = True,
        *,
        stall_timeout_s: float | None = None,
        discovery: observations.Job | None = None,
    ) -> None:
        self.command = command
        self._activity_id = shell_id
        self._discovery = discovery
        completion_context = _current_cell_completion_context()
        self._creating_cell_finished = completion_context[0] if completion_context else None
        self._creating_cell_task_ref = (
            weakref.ref(completion_context[1])
            if completion_context and completion_context[1] is not None
            else None
        )
        self._awaited_by_creating_cell = False
        self._home = home
        self._buffer = _OutputFile(_persistent_file(home, shell_id, "out"))  # type: ignore[assignment]
        self._rc_path = _persistent_file(home, shell_id, "rc")
        self._done = threading.Event()
        self._status: int | None = None
        self._stop_requested = False
        self._stop_signals: set[int] = set()
        self._stopped = False
        self._result: BashResult | None = None
        self._completion_error: OSError | ValueError | None = None
        self._callbacks: list[Callable[[], None]] = []
        self._reap_callback: Callable[[], None] | None = None
        self._notice_state = NoticeLifecycle.QUEUED
        self._consumed_notice: Callable[[], None] | None = None
        self._callback_lock = threading.Lock()
        self._reaped = False
        self._kill_lock = threading.Lock()
        self._started_at = started_at
        self._started = time.monotonic() - max(
            0.0, (datetime.now(timezone.utc) - datetime.fromisoformat(started_at)).total_seconds()
        )
        self._init_stall_state(stall_timeout_s)
        initial_total = _persistent_output_total_bytes(cast("_OutputFile", self._buffer)._path)
        self._persistent_out_size = 0 if initial_total is None else initial_total
        self._pid = pid
        self._start_id = start_id
        self._proc = proc  # type: ignore[assignment]
        self._released = True
        with _live_lock:
            _activity_handles[shell_id] = self
        threading.Thread(target=self._watch, args=(running,), daemon=True).start()
        self._schedule_background_completion_notice()
        if running:
            self._schedule_stall_watcher()

    def _refresh_persistent_output_activity(self, now: float) -> None:
        del now
        if self._done.is_set() or self._reaped:
            return
        total = _persistent_output_total_bytes(cast("_OutputFile", self._buffer)._path)
        if total is None:
            return
        if total > self._persistent_out_size:
            self._persistent_out_size = total
            self._note_output_activity()

    def _passive_stall_poll_interval(self) -> float | None:
        if self._stall_timeout_s is None:
            return None
        return min(_PERSISTENT_POLL, max(0.05, self._stall_timeout_s / 2.0))

    def kill(self, sig: int = signal.SIGTERM, grace: float = 5.0) -> None:
        # Even a fresh Popen may have been reaped by the watcher before it
        # commits _reaped. Every persistent signal must check its identity.
        with self._kill_lock:
            if self._reaped or _shell_identity(self._pid, self._start_id) is not True:
                return
            super().kill(sig, grace)

    def _force_kill(self) -> None:
        with self._kill_lock:
            if self._reaped:
                return
            if _shell_identity(self._pid, self._start_id) is True:
                already_exited = (
                    (self._proc is not None and self._proc.returncode is not None)
                    or os.path.exists(self._rc_path)
                )
                with self._callback_lock:
                    if not self._reaped:
                        delivered = _deliver_signal_group(self._pid, signal.SIGKILL)
                        if delivered:
                            self._writer_interrupted = True
                        if (
                            delivered
                            and not already_exited
                            and not self._done.is_set()
                            and self._status is None
                        ):
                            self._stop_signals.add(int(signal.SIGKILL))
                        return
            _reap_persistent_group(self._pid, self._start_id)

    def _watch(self, running: bool) -> None:
        # running=False: the shell finished while no kernel ran; its pid may
        # since name another process, so it is never polled or signalled.
        exit_code = -1
        if self._proc is not None:
            exit_code = self._proc.wait()
        elif running:
            # Not our child, so nothing to wait() on: poll the rc file and the
            # pid identity (completion lags by up to _PERSISTENT_POLL seconds).
            while not os.path.exists(self._rc_path) and _shell_identity(self._pid, self._start_id) is not False:
                time.sleep(_PERSISTENT_POLL)
        rc_recorded = False
        try:
            with open(self._rc_path) as f:
                exit_code = int(f.read())
                rc_recorded = True
        except FileNotFoundError:
            pass  # killed before the wrapper recorded a status
        except (OSError, ValueError) as error:
            self._completion_error = error
        # A dead leader's group can still contain the shell's children. A live
        # recycled pid instead names a stranger's group and must not be signalled.
        with self._kill_lock:
            if self._discovery is not None and self._group_alive():
                self._writer_interrupted = True
            reaped = _reap_persistent_group(
                self._pid, self._start_id, leader_exit_witnessed=self._proc is not None or running
            )
            self._reaped = True
        try:
            cast("_OutputFile", self._buffer).keep()
        except OSError as error:
            self._completion_error = error
        if self._completion_error is None and reaped:
            _remove_shell_files(self._home, self._activity_id)
        self._finish_build(completed=(
            reaped and rc_recorded and exit_code >= 0 and not self._writer_interrupted and self._completion_error is None
        ))
        # Failed I/O must settle waiters too, without losing the recoverable files.
        self._finalize(
            exit_code,
            "" if self._completion_error is not None else None,
            killed_without_rc=(self._proc is None and not rc_recorded and exit_code == -1),
        )
        with self._callback_lock:
            callback, self._reap_callback = self._reap_callback, None
        if callback is not None:
            callback()
        self._creating_cell_task_ref = None
        self._stall_watcher_task = None
        with _live_lock:
            _activity_order.append(self._activity_id)
            while len(_activity_order) > _ACTIVITY_HISTORY_CAP:
                _activity_handles.pop(_activity_order.popleft(), None)

    async def _wait(self) -> BashResult:
        result = await super()._wait()
        if self._completion_error is not None:
            raise self._completion_error
        return result

    def poll(self) -> BashResult | None:
        result = super().poll()
        if result is not None and self._completion_error is not None:
            raise self._completion_error
        return result

    def _schedule_background_completion_notice(self) -> None:
        # No bash-activity residency hold: the shell survives kernel release.
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        _notice_task(loop, self._notify_completion())

    def _mark_awaited_snapshot(self) -> None:
        # A persistent shell keeps no bash-activity residency (its
        # completion path emits no `active: false`), so the awaited-
        # snapshot marker would strand a handle the host can never
        # release: headless completion would wait on it forever.
        return None

    async def _notify_completion(self) -> None:
        from . import repl

        try:
            result = await self._wait()
            if self._creating_cell_finished is not None:
                await self._creating_cell_finished.wait()
            # Same gate as a background command: an in-flight await owns the completion.
            await self._awaiters_free_event().wait()
            if self._awaited_by_creating_cell or not repl.is_active() or not self._claim_notice():
                return
            command = _capped(self.command)
            payload: dict[str, Any] = {
                "type": "bash.completed",
                "pid": self._pid,
                "command": command,
                "exitCode": result.exit_code,
                "outputTail": result.output[-_COMPLETION_NOTICE_TAIL_CAP:],
            }
            if self._stopped:
                payload["stopped"] = True
            reply = await repl.host_request(payload)
            if isinstance(reply, dict) and reply.get("status") == "ok":
                self._arm_consumed_notice(command)
        except (OSError, RuntimeError):
            return
        finally:
            if self._done.is_set():
                self._creating_cell_finished = None

    def __repr__(self) -> str:
        state = f"exit_code={self._result.exit_code}" if self._result else "running"
        return f"<BashHandle persistent pid={self._pid} {state} command={self.command!r}>"


def bash(
    command: str,
    persistent: bool = False,
    *,
    stall_timeout_s: float | None = None,
    **unknown: Any,
) -> BashHandle:
    """Start a shell command immediately; await the handle for the result.

    `await bash(cmd)` is a one-shot: cancelling the await (e.g. an interrupt)
    kills the command's process group. In sessions whose host wires completion
    notices (the kernel bootstrap turns the bound on), an await waits up to
    30 seconds when concurrency is low (tightening dynamically to 1-10 seconds
    under concurrent background jobs or subagents, or obeying an explicit
    timeout override). If still running when the window expires, it DEGRADES to
    a BashSnapshot (r.running True, r.output the output so far, r.handle the
    live handle) while the command keeps running, and its completion notice
    arrives when it finishes. In sessions without completion notices every await stays
    unbounded. `h = bash(cmd)` used as a background handle (any
    .pid/.running/.output()/.tail()/.poll()/.kill() access before the first
    await) survives cancellation; awaiting it only waits. Leak
    containment is per-platform: process groups plus the orphan journal on
    POSIX; a kill-on-close job object on Windows entered while the child is
    still suspended, so no descendant can escape it and kill()/crash cleanup
    are unconditional -- bash() raises if containment cannot be established.
    Output written after the completion fence (e.g. by an EXIT trap or a
    background job) is not in BashResult.output but stays visible via
    handle.output()/tail().

    persistent=True (POSIX, saved sessions only; use only when really
    required, e.g. a server or long job that must outlive a restart): the
    shell survives kernel, worker, and daemon restarts and its session's
    delete or archive (a deleted session's shells keep running as orphans);
    only its own exit or an explicit kill() ends it. Its output and exit
    status live in files under the agent dir, and awaits never own it: a
    bounded await degrades as for any handle and the shell runs on. After a
    restart, get the handles back with `from rlm import persistent_shells;
    persistent_shells()`; a shell that finished while no
    kernel ran is listed once, finished. Completion of a re-attached shell is
    polled, so its result and completion notice lag by up to a second; its
    exit_code is -1 when it was killed before recording a status.
    """
    if unknown:
        # Invented wait parameters (`timeout=`) are the recurring failure the
        # eval traces show: the model reaches for a common API shape, loses the
        # cell to a bare TypeError, and flails. Decline with the real
        # signature and the route this session can deliver: the parked-turn
        # notice exists only where the host wires it, and a notice-less await
        # waits for the command to finish.
        route = (
            "launch the command (bash() returns immediately and "
            "auto-backgrounds it) and end the turn; a [bash-done] "
            "notification resumes you. An await may return a snapshot while the command runs."
            if _completion_notices_wired
            else "launch the command (bash() returns immediately) and read "
            "the handle in a later cell; this session has no [bash-done] "
            "notice, so an await waits until the command finishes."
        )
        raise TypeError(
            "bash() takes command, persistent, stall_timeout_s — not "
            + ", ".join(f"{name!r}" for name in sorted(unknown))
            + ". There is no wait or timeout parameter: "
            + route
        )
    if not isinstance(command, str) or not command:
        raise TypeError("command must be a non-empty str")
    # Validate stall_timeout_s up front so invalid arguments never spawn a child.
    resolved_stall_timeout = _resolve_stall_timeout_seconds(stall_timeout_s)
    # Pass 0.0 when explicitly disabled so BashHandle does not re-read the env default.
    effective_stall_arg: float | None = (
        0.0 if (stall_timeout_s is not None and resolved_stall_timeout is None) else resolved_stall_timeout
    )
    from . import repl

    generation = file_guard.write_generation()
    file_guard.flush_activity(writes_only=True)
    # An earlier cell's writer can already be gone by the time the new
    # process returns from spawn. Sample before letting it run.
    prior_overlap = not _in_probe.get() and repl._is_test_command(command) and _has_live_opaque_shell()
    try:
        if persistent:
            handle: BashHandle = _spawn_persistent(command, stall_timeout_s=effective_stall_arg)
        else:
            _install_shutdown_hook()
            handle = BashHandle(command, stall_timeout_s=effective_stall_arg)
    except BaseException:
        # No handle will reach _track_shell if the callable catches this error.
        if probe := _in_probe.get():
            probe.failed = True
        else:
            repl.record_check(None)
        raise
    _track_shell(handle._activity_id, None)
    if probe := _in_probe.get():
        if probe.cwd and probe.cwd != handle._launch_cwd:
            probe.failed = True
        else:
            digest = hashlib.sha256(handle._launch_command.encode("utf-8", "surrogatepass")).hexdigest()
            handle._explicit_probe = (probe.run_id, digest)
    else:
        handle._pending_probe = repl.record_launch(
            handle._activity_id, handle._launch_command, generation,
            launch_cwd=handle._launch_cwd, prior_overlap=prior_overlap, rg_configured=handle._rg_configured,
        )
    repl.emit(
        {
            _BASH_COMMAND_MIME: {
                "command": _capped(command),
                "lines": sum(1 for line in command.splitlines() if line.strip()),
            }
        }
    )
    cleanup.note_project(handle._launch_cwd)
    return handle


def _shell() -> str:
    # Read per call so env changes made in the REPL apply to later commands.
    override = os.environ.get("PRIME_AGENT_BASH_SHELL")
    if override:
        if not os.path.isabs(override):
            raise ValueError("PRIME_AGENT_BASH_SHELL must be an absolute path")
        return override
    if not _IS_POSIX:
        # Never consult PATH on Windows: a repo-controlled PATH could supply
        # the shell. The host injects PRIME_AGENT_BASH_SHELL when one exists.
        raise RuntimeError(
            "bash() needs PRIME_AGENT_BASH_SHELL set to the absolute path of a "
            "POSIX shell on Windows (e.g. install Git Bash in its default "
            "location so the host injects it)"
        )
    # PATH fallback only serves bare/standalone POSIX runtime use: the host
    # always injects PRIME_AGENT_BASH_SHELL (an absolute path) when a shell exists.
    shell = shutil.which("bash")
    return shell or "/bin/sh"


def _with_prefix(command: str) -> str:
    prefix = os.environ.get("PRIME_AGENT_BASH_COMMAND_PREFIX")
    return f"{prefix}\n{command}" if prefix else command


def _needs_build_output(command: str, env: dict[str, str], *, persistent: bool) -> bool:
    if env.get("PRIME_BUILD_OUT") or not observations.uses_build_output(command):
        return False  # a caller-supplied directory is discovery only
    if "PRIME_BUILD_OUT" in env:
        raise RuntimeError("bash(): PRIME_BUILD_OUT is empty; supply a directory or unset it")
    if persistent or not _IS_POSIX or not env.get("RLM_SESSION_ID"):
        raise RuntimeError(
            "bash(): automatic PRIME_BUILD_OUT requires a saved, non-persistent POSIX shell; "
            "otherwise supply a nonempty directory"
        )
    return True


def _fence_printf() -> str:
    # `\command -p printf` defeats alias expansion but not a user-defined shell
    # function named `command`, which would swallow both fence frames and leave
    # the await hanging until the shell dies (wedged behind background jobs). A
    # slash-qualified command name bypasses function and alias lookup for
    # ordinary command names, so resolve printf on the system default utility PATH.
    path = shutil.which("printf", path=os.confstr("CS_PATH") or os.defpath)
    if path and "'" not in path:
        return f"'{path}'"
    return "\\command -p printf"


def _status_script(
    command: str, completion_a: str, completion_b: str, *, report_cwd: bool = False, managed: bool = False,
) -> str:
    # Only publish an early status for actual background jobs. Otherwise the
    # watcher finalizes after reap, so handle.running is false on return.
    emit = _fence_printf()
    report = ""
    if report_cwd:
        # On the normal Bash path use builtins, not two more processes per
        # nested build. Avoid invoking user-defined pwd/printf/command or
        # trusting PWD. Other shells keep the system-utility fallback.
        if os.path.basename(_shell()) in {"bash", "zsh"} and "builtin" not in command:
            report = (
                f"{{ \\unset -f builtin && \\builtin pwd -P; \\builtin printf '\\000' || {emit} '\\000'; }} "
                f">&{_STATUS_FD} 2>/dev/null || :\n"
            )
        else:
            pwd = shutil.which("pwd", path=os.confstr("CS_PATH") or os.defpath)
            if pwd and "'" not in pwd:
                report = f"'{pwd}' -P >&{_STATUS_FD} 2>/dev/null || :\n"
            report += f"{emit} '\\000' >&{_STATUS_FD} || :\n"

    setup = ""
    reset = "\\unset -f jobs 2>/dev/null || :\n\\unalias jobs 2>/dev/null || :\n"
    jobs = "$(\\jobs -p 2>/dev/null)"
    close = f"exec {_OUTPUT_FD}>&- {_STATUS_FD}>&-\n"
    wait = "wait\n"
    ack = ""
    if managed:
        # A bare wait discards failures. Snapshot the jobs before any further
        # external commands and acknowledge only after every PID succeeded.
        # If the last PID ($!) isn't listed, its status can't be confirmed.
        setup = (
            "__prime_writers_ok=1\n"
            "__prime_last=$!\n"
            "\\unset -f jobs wait 2>/dev/null || __prime_writers_ok=0\n"
            f"__prime_jobs={jobs} || __prime_writers_ok=0\n"
        )
        reset = ""
        jobs = "$__prime_jobs"
        close = f"exec {_OUTPUT_FD}>&-\n"
        wait = (
            "__prime_ifs=$IFS\nIFS='\n'\n"
            "for __prime_pid in $__prime_jobs; do\n"
            '    case "$__prime_pid" in "$__prime_last") __prime_last= ;; esac\n'
            '    \\wait "$__prime_pid" 2>/dev/null || __prime_writers_ok=0\n'
            "done\nIFS=$__prime_ifs\n"
        )
        ack = (
            'case "$__prime_writers_ok:$__prime_last" in\n'
            f"1:) {emit} '!' >&{_STATUS_FD} || : ;;\n"
            "esac\n"
            f"exec {_STATUS_FD}>&-\n"
        )
    return (
        f"exec {_STATUS_FD}>&0 {_OUTPUT_FD}>&1 0</dev/null\n"
        f"read -r _prime_agent_gate <&{_STATUS_FD} || exit 127\n"
        "{\n"
        f"{command}\n"
        f"}} {_OUTPUT_FD}>&- {_STATUS_FD}>&-\n"
        "__prime_status=$?\n"
        "\\set +e +u +x\n"
        f"{setup}"
        f"{emit} '\\036prime-agent-complete:%s%s\\037' "
        f"'{completion_a}' '{completion_b}' >&{_OUTPUT_FD} || exit \"$__prime_status\"\n"
        f"{reset}{report}"
        f'case "{jobs}" in\n'
        "*[0-9]*)\n"
        f"{emit} '%s\\n' \"$__prime_status\" >&{_STATUS_FD}\n"
        f"{close}{wait}"
        ";;\n"
        "*)\n"
        f"{close}"
        ";;\n"
        "esac\n"
        f"{ack}"
        'exit "$__prime_status"\n'
    )


def _child_env() -> dict[str, str]:
    """Environment for kernel-spawned shell commands.

    Same non-interactive guard as the coding-agent shell tool
    (packages/coding-agent/src/utils/shell.ts): agent shell commands have no
    usable stdin, so interactive prompts (git commit without -m opening
    $EDITOR, credential asks, pagers) can only hang. Fail fast or no-op
    instead. Deliberately overrides inherited terminal settings; a
    per-command inline assignment (`GIT_EDITOR=vim git commit`) still wins
    because it replaces the exported value for that command.
    """
    return {
        **os.environ,
        "NO_COLOR": "1",
        "TERM": "dumb",
        "CLICOLOR": "0",
        "FORCE_COLOR": "0",
        "GIT_EDITOR": "true",
        "GIT_SEQUENCE_EDITOR": "true",
        "GIT_TERMINAL_PROMPTS": "0",
        "GIT_ASKPASS": "true",
        "SSH_ASKPASS_REQUIRE": "never",
        "EDITOR": "true",
        "VISUAL": "true",
        "PAGER": "cat",
        "GIT_PAGER": "cat",
        "DEBIAN_FRONTEND": "noninteractive",
    }


def _deliver_signal_group(pid: int, sig: int) -> bool:
    """True only when the signal was delivered to a live process group."""
    try:
        os.killpg(pid, sig)
    except OSError:
        return False
    return True


def _signal_group(pid: int, sig: int) -> bool:
    """True when the signal was delivered or the group is already gone."""
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        return True  # already dead: safe to mark the journal record inactive
    except OSError:
        return False  # not delivered: the record must stay active for the host reaper
    return True


def _system32(*parts: str) -> str:
    # Absolute paths for Windows helper binaries: PATH (and CWD on Windows
    # CPython) lookup could resolve a planted taskkill.exe.
    root = os.environ.get("SystemRoot", r"C:\Windows")
    return os.path.join(root, "System32", *parts)


def _helper_env() -> dict[str, str]:
    return {**os.environ, "NoDefaultCurrentDirectoryInExePath": "1"}


def _persistent_home() -> str:
    return os.path.join(os.environ["PRIME_AGENT_CODING_AGENT_DIR"], _PERSISTENT_DIR)


def _persistent_file(home: str, shell_id: str, kind: str) -> str:
    return os.path.join(home, f"{shell_id}.{kind}")


def _remove_shell_files(home: str, shell_id: str) -> None:
    # The record goes last: until then, the next boot still finds and removes the rest.
    with file_guard.suppress():
        for kind in ("rc", "out", "json"):
            try:
                os.remove(_persistent_file(home, shell_id, kind))
            except OSError:
                pass


def _session_records(home: str, session_id: str) -> list[dict[str, Any]]:
    """The records assigned to session_id, oldest first."""
    try:
        names = os.listdir(home)
    except FileNotFoundError:
        return []
    records = []
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(home, name)) as f:
                record = json.load(f)
        except FileNotFoundError:
            continue  # its kernel removed the finished shell meanwhile
        if record["sessionId"] == session_id:
            records.append(record)
    return sorted(records, key=lambda record: record["startedAt"])


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    # kill(0) also accepts zombies. Match the host's liveness policy so a
    # reattached shell can finish without waiting for another process to reap it.
    try:
        if sys.platform.startswith("linux"):
            with open(f"/proc/{pid}/stat") as stat_file:
                stat = stat_file.read()
            return stat[stat.rindex(")") + 2:].split()[0] != "Z"
        if sys.platform == "darwin":
            state = subprocess.run(
                ["/bin/ps", "-p", str(pid), "-o", "stat="],
                capture_output=True, text=True, timeout=5,
                env={**os.environ, "LC_ALL": "C", "LANG": "C"},
            )
            return state.returncode != 0 or not state.stdout.lstrip().startswith("Z")
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass  # unknown state stays alive; never claim a recycled group
    return True


def _shell_identity(pid: int, start_id: str) -> bool | None:
    """True while pid still names the recorded shell, False once it is provably
    gone (dead, or recycled under a new start identity), None when unprovable."""
    if not _pid_alive(pid):
        return False
    current = _process_start_id(pid)
    return None if current is None else current == start_id


def _spawn_persistent(
    command: str, *, stall_timeout_s: float | None = None
) -> PersistentBashHandle:
    if not _IS_POSIX:
        raise RuntimeError("bash(persistent=True) is only supported on POSIX")
    session_id = os.environ.get("RLM_SESSION_ID")
    if not session_id:
        raise RuntimeError(
            "bash(persistent=True) needs a saved session (RLM_SESSION_ID is unset): "
            "the shell is assigned to the session that started it"
        )
    env = _child_env()
    launch_command = _with_prefix(command)
    _needs_build_output(launch_command, env, persistent=True)
    home = _persistent_home()
    shell_id = secrets.token_hex(16)
    os.makedirs(home, mode=0o700, exist_ok=True)
    shell = _shell()
    script = f'{{\n{launch_command}\n}}\n__prime_status=$?\nwait\nexit "$__prime_status"\n'
    out_path = _persistent_file(home, shell_id, "out")
    rc_path = _persistent_file(home, shell_id, "rc")
    launch_cwd = os.getcwd()
    with file_guard.suppress():
        out_fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(out_fd)
    file_guard.record_cwd(launch_cwd)
    try:
        with cleanup.writer_fds() as writers:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-S",
                    "-c",
                    _PERSISTENT_RUNNER,
                    shell,
                    script,
                    str(_HEAD_CAP),
                    str(_TAIL_CAP),
                    out_path,
                    rc_path,
                    *map(str, writers),
                ],
                cwd=launch_cwd,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                pass_fds=writers,
            )
    except BaseException:
        try:
            with file_guard.suppress():
                os.remove(out_path)
        except OSError:
            pass
        raise
    gate = cast("Any", proc.stdin)
    released = False
    discovery = None
    try:
        # The wrapper runs nothing until the shell is registered: a failure
        # (or a kernel death) before the gate byte closes the pipe instead.
        start_id = _process_start_id(proc.pid)
        if start_id is None:
            raise RuntimeError("bash(persistent=True): the shell's start identity is unreadable")
        started_at = datetime.now(timezone.utc).isoformat()
        record = {
            "id": shell_id, "pid": proc.pid, "startId": start_id, "command": command,
            "startedAt": started_at, "sessionId": session_id,
        }
        path = _persistent_file(home, shell_id, "json")
        with file_guard.suppress():
            fd, temp = tempfile.mkstemp(dir=home, suffix=".tmp")
            with open(fd, "w") as f:
                json.dump(record, f)
            os.replace(temp, path)
        discovery = observations.start(
            launch_cwd, launch_command, env, shell_id, pid=proc.pid, process_start=start_id,
        )
        gate.write(b"\n")
        gate.flush()
        released = True
    finally:
        gate.close()
        if not released:
            if discovery is not None:
                discovery.publish("interrupted")
            try:
                proc.wait(timeout=1.0)
            except subprocess.SubprocessError:
                pass
            _remove_shell_files(home, shell_id)
    handle = PersistentBashHandle(
        command,
        shell_id,
        proc.pid,
        start_id,
        started_at,
        home,
        proc,
        stall_timeout_s=stall_timeout_s,
        discovery=discovery,
    )
    handle._launch_command = launch_command
    handle._launch_cwd = launch_cwd
    return handle


def persistent_shells() -> list[BashHandle]:
    """This kernel's persistent bash() handles, including the ones re-attached at boot.

    After a kernel restart (or a worker/daemon restart), call this to get the
    session's persistent shells back. A shell that finished while no kernel ran
    is listed once, finished, in the first kernel after it ended.
    """
    with _live_lock:
        return [h for h in _activity_handles.values() if isinstance(h, PersistentBashHandle)]


def _rehydrate_persistent_shells() -> None:
    """Kernel boot: re-attach this session's live shells, surface the ones that
    finished while no kernel ran, and remove its dead ones. Records with an
    unprovable identity and other sessions' records stay untouched."""
    session_id = os.environ.get("RLM_SESSION_ID")
    if not session_id or not _IS_POSIX:
        return
    home = _persistent_home()
    for record in _session_records(home, session_id):
        identity = _shell_identity(record["pid"], record["startId"])
        if identity is None:
            continue
        if identity or os.path.exists(_persistent_file(home, record["id"], "rc")):
            PersistentBashHandle(
                record["command"], record["id"], record["pid"], record["startId"], record["startedAt"],
                home, None, identity,
            )
        elif _reap_persistent_group(record["pid"], record["startId"]):
            _remove_shell_files(home, record["id"])


def _reap_persistent_group(pid: int, start_id: str, leader_exit_witnessed: bool = False) -> bool:
    """Reap stragglers without ever signalling a live recycled or unverified pid."""
    # Existence is distinct from liveness: a recycled zombie can still own an
    # unrelated group. It must pass the same start-identity check as a live pid.
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        if leader_exit_witnessed:
            return _signal_group(pid, signal.SIGKILL)
        # A durable record can outlive its original group. An extant group
        # without the recorded leader may be a reused PGID: retain it, do not kill.
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return True
        except OSError:
            return False
        return False
    except PermissionError:
        pass
    current = _process_start_id(pid)
    if current == start_id:
        return _signal_group(pid, signal.SIGKILL)
    return current is not None


def _taskkill_tree(pid: int) -> bool:
    # Windows has no process groups to signal; taskkill /T kills the whole tree.
    try:
        return (
            subprocess.run(
                [_system32("taskkill.exe"), "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                timeout=10,
                env=_helper_env(),
            ).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        return False


def _process_start_id(pid: int) -> str | None:
    if os.name == "nt":
        # Mirrors process_start_id in pa-types platform/process.rs: raw Win32
        # FILETIME creation ticks (100ns units since 1601-01-01) read straight
        # from kernel32, so the journaled "win:" identity matches the host's
        # reaper byte-for-byte. The retired PowerShell probe read .NET
        # DateTime.Ticks (epoch 0001-01-01, 504,911,232,000,000,000 ticks
        # higher), which never compared equal to the host's FILETIME reading.
        ticks = _winjob.process_creation_ticks(pid)
        return None if ticks is None else f"win:{ticks}"
    try:
        with open(f"/proc/{pid}/stat", "r") as f:
            stat = f.read()
        fields = stat[stat.rindex(")") + 2 :].split(" ")
        if len(fields) > 19 and fields[19]:
            return f"proc:{fields[19]}"
    except (OSError, ValueError):
        pass
    try:
        # macOS has no /proc; /bin/ps is always present there, so use the
        # absolute path (bare `ps` stays only as the exotic-POSIX last resort).
        ps = "/bin/ps" if sys.platform == "darwin" else "ps"
        # `lstart` renders in the subprocess timezone and locale, so pin both
        # for a durable identity (TS getPsProcessStartId; the Rust host reads
        # the same pinned values - an unpinned match would drift on non-UTC
        # hosts and the identity comparison would never agree).
        out = subprocess.run(
            [ps, "-p", str(pid), "-o", "lstart="],
            capture_output=True,
            text=True,
            timeout=5,
            env={**os.environ, "LC_ALL": "C", "LC_TIME": "C", "LANG": "C", "TZ": "UTC"},
        ).stdout.strip()
        return f"ps:{out}" if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def _record_journal(pid: int, active: bool) -> bool:
    # Best-effort per the TS (core/orphan-process-journal.ts): journaling
    # failures never fail the spawn - a misconfigured owner pid is the only
    # hard False. Identity-free records (no processStartId) are valid and
    # still safely reaped on POSIX (the group-scoped kill).
    path = os.environ.get("PRIME_AGENT_INTERNAL_ORPHAN_PROCESS_JOURNAL")
    owner = os.environ.get("PRIME_AGENT_KERNEL_OWNER_PID")
    if not path or not owner:
        return True
    try:
        owner_pid = int(owner)
    except ValueError:
        return False
    start_id = _process_start_id(pid) if active else None
    record: dict[str, Any] = {
        "version": 1,
        "pid": pid,
        "ownerPid": owner_pid,
        # The host reaps bash children per kernel pid when it kills or loses this kernel.
        "kernelPid": os.getpid(),
        **({"processStartId": start_id} if start_id else {}),
        "active": active,
        "recordedAt": datetime.now(timezone.utc).isoformat(),
    }
    data = (json.dumps(record) + "\n").encode()
    # TS parity (core/orphan-process-journal.ts): process tracking must not
    # make a successfully spawned command fail - a journal that cannot be
    # written (a vanished dir, a full disk) means the command runs untracked,
    # never that the spawn dies. The short-write guard still drops truncated
    # lines (the host discards them) but returns True: the command is alive.
    try:
        # Enrollment and reaping are kernel bookkeeping, not workspace edits.
        with file_guard.suppress():
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            view = memoryview(data)
            while view:
                written = os.write(fd, view)
                if written <= 0:
                    break
                view = view[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass
    return True


def _kill_live_handles() -> None:
    with _live_lock:
        handles = list(_live_handles)
    for handle in handles:
        if _IS_POSIX:
            delivered = _signal_group(handle._pid, signal.SIGKILL)
        else:
            with handle._kill_lock:
                if handle._reaped:
                    continue
                delivered = handle._job is not None and _winjob.terminate(handle._job)
                if not delivered:
                    delivered = _taskkill_tree(handle._pid)
                if not delivered:
                    # Leader-only fallback cannot prove the tree died: never
                    # justifies an inactive record.
                    try:
                        handle._proc.kill()
                    except OSError:
                        pass
        if delivered:
            _record_journal(handle._pid, active=False)


def _install_shutdown_hook() -> None:
    global _hook_installed
    with _hook_lock:
        if _hook_installed:
            return
        _hook_installed = True
    atexit.register(_kill_live_handles)


_BASH_ACTIVITY_WIRE_CAP = 16_384


def _cap_activity_rows(
    frame: dict[str, Any],
    rows: list[dict[str, Any]],
    cap: int = _BASH_ACTIVITY_WIRE_CAP,
) -> None:
    """Drop rows in place so ``frame`` fits under ``cap`` in ``O(log N)`` encodes.

    Finished rows drop oldest-first before any running row; at least one row
    always remains. Removing ``k`` items from a non-singleton JSON array reduces
    the serialized size by exactly ``len(json.dumps(removed))``.
    """
    if len(rows) <= 1:
        return
    excess = len(json.dumps(frame)) - cap
    if excess <= 0:
        return
    eviction_order = [
        index for index, row in enumerate(rows) if row.get("status") != "running"
    ] + [
        index for index, row in enumerate(rows) if row.get("status") == "running"
    ]
    droppable = eviction_order[: len(rows) - 1]
    if len(json.dumps([rows[i] for i in droppable])) < excess:
        rows[:] = [rows[eviction_order[-1]]]
        return
    lo, hi = 1, len(droppable)
    while lo < hi:
        mid = (lo + hi) // 2
        if len(json.dumps([rows[i] for i in droppable[:mid]])) >= excess:
            hi = mid
        else:
            lo = mid + 1
    drop_set = set(droppable[:lo])
    rows[:] = [row for index, row in enumerate(rows) if index not in drop_set]


def _cap_tail_text(
    frame: dict[str, Any],
    tail: str,
    *,
    cap: int = _BASH_ACTIVITY_WIRE_CAP,
) -> str:
    """Trim ``tail`` from the oldest end via binary search so ``frame`` fits under ``cap``."""
    size = len(json.dumps(frame))
    if size <= cap or not tail:
        return tail
    overhead = size - len(json.dumps(tail))
    max_encoded_tail = cap - overhead
    if max_encoded_tail < 2:
        return ""
    lo, hi = 0, len(tail)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(json.dumps(tail[-mid:])) <= max_encoded_tail:
            lo = mid
        else:
            hi = mid - 1
    return tail[-lo:] if lo else ""


def activity_request(action: str, activity_id: str | None = None, lines: int = 50) -> dict[str, Any]:
    """Inspect/stop only handles created by this kernel; called off the cell queue."""
    with _live_lock:
        if action == "list":
            handles = list(_activity_handles.items())
        else:
            handle = _activity_handles.get(activity_id or "")
            if handle is None:
                raise KeyError("Unknown kernel bash activity")
    if action == "list":
        rows = [
            {
                "id": key,
                "command": handle.command[:512],
                "pid": handle._pid,
                "startedAt": handle._started_at,
                "durationMs": int((handle._result.duration if handle._result else time.monotonic() - handle._started) * 1000),
                "status": "finished" if handle._reaped else "running",
                "exitCode": handle._result.exit_code if handle._result else None,
                "persistent": isinstance(handle, PersistentBashHandle),
                **(
                    {"stalled": True}
                    if (not handle._reaped and getattr(handle, "_stalled", False))
                    else {}
                ),
                **(
                    {"stallResolved": True}
                    if (not handle._reaped and getattr(handle, "_stall_resolved", False))
                    else {}
                ),
            }
            for key, handle in handles
        ]
        # Long commands are truncated per row here; the repl handler caps
        # the complete response frame (`_cap_bash_activity_frame`).
        return {"activities": rows}
    if action == "tail":
        if isinstance(lines, bool) or not isinstance(lines, int) or not 1 <= lines <= 200:
            raise ValueError("lines must be an integer between 1 and 200")
        # Each retained buffer is bounded; the repl handler caps the
        # serialized response frame (`_cap_bash_activity_frame`).
        tail = "\n".join(handle._buffer.text().splitlines()[-lines:])
        payload = tail.encode("utf-8")[-_BASH_ACTIVITY_WIRE_CAP:].decode("utf-8", errors="replace")
        return {"activityId": activity_id, "tail": payload}
    if action == "kill":
        if handle._reaped:
            return {"activityId": activity_id, "killed": False}
        handle.kill()
        return {"activityId": activity_id, "killed": True}
    raise ValueError("Unknown kernel bash action")


def _resolve_watchdog_handle(target: int | str | BashHandle | BashSnapshot) -> BashHandle:
    if isinstance(target, BashHandle):
        return target
    if isinstance(target, BashSnapshot):
        if target.handle is None:
            raise KeyError("BashSnapshot has no live handle")
        return target.handle
    with _live_lock:
        handles = list(_activity_handles.values())
        live = list(_live_handles)
    # Prefer currently running handles when resolving by pid (pids can be reused).
    if isinstance(target, int) and not isinstance(target, bool):
        for candidate in live:
            if candidate._pid == target and not candidate._done.is_set() and not candidate._reaped:
                return candidate
        for candidate in reversed(handles):
            if candidate._pid == target and not candidate._done.is_set() and not candidate._reaped:
                return candidate
        for candidate in reversed(handles):
            if candidate._pid == target:
                return candidate
        raise KeyError(f"No tracked bash handle for pid {target}")
    if isinstance(target, str):
        key = target.strip()
        if not key:
            raise ValueError("target must be a non-empty activity id, pid, or BashHandle")
        with _live_lock:
            by_id = _activity_handles.get(key)
        if by_id is not None:
            return by_id
        if key.isdigit():
            return _resolve_watchdog_handle(int(key))
        raise KeyError(f"No tracked bash handle for {key!r}")
    raise TypeError("target must be a pid (int), activity id (str), BashHandle, or BashSnapshot")


class _BashWatchdogNamespace:
    """Overview and snooze/resolve controls for running bash handles."""

    def status(self) -> dict[str, Any]:
        """Return live bash handles and any currently stalled handles."""
        now = time.monotonic()
        with _live_lock:
            seen: dict[str, BashHandle] = {}
            for handle in _live_handles:
                seen[handle._activity_id] = handle
            for aid, handle in _activity_handles.items():
                if not handle._done.is_set() and not handle._reaped:
                    seen.setdefault(aid, handle)
            live_handles = [
                handle
                for handle in seen.values()
                if not handle._done.is_set() and not handle._reaped
            ]
        rows = [handle._stall_status_row(now) for handle in live_handles]
        rows.sort(key=lambda row: row["idle_s"], reverse=True)
        stalled = [row for row in rows if row["stalled"]]
        return {
            "default_timeout_s": _resolve_stall_timeout_seconds(None),
            "running_count": len(rows),
            "stalled_count": len(stalled),
            "stalled": stalled,
            "handles": rows,
        }

    def snooze(
        self,
        target: int | str | BashHandle | BashSnapshot,
        minutes: float = 10.0,
        *,
        reason: str = "",
    ) -> dict[str, Any]:
        """Suppress stall alerts for a live bash handle (by pid, activity id, or handle)."""
        return _resolve_watchdog_handle(target).snooze(minutes, reason=reason)

    def resolve(
        self,
        target: int | str | BashHandle | BashSnapshot,
        *,
        note: str = "",
    ) -> dict[str, Any]:
        """Mark a live bash handle's stall alert handled until output resumes or exit."""
        return _resolve_watchdog_handle(target).resolve_stall(note=note)


bash_watchdog = _BashWatchdogNamespace()
