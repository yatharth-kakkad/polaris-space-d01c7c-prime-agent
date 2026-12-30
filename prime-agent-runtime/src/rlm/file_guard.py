"""Read-before-edit and external-change guard for the Python REPL kernel.

Installs a lightweight ``sys.addaudithook`` observer on ``open`` events so that
``edit.run`` can refuse to modify an existing file that has never been read in
the current REPL session or whose ``(st_mtime_ns, st_size)`` changed on disk
since the last recorded read or edit. Writes, removals and renames also
invalidate verification evidence.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import stat
import sys
import sysconfig
import tempfile
import threading
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

FILE_ACTIVITY_DISPLAY_MIME = "application/vnd.prime-agent.file-activity+json"
ACTIVITY_DEBOUNCE_SECONDS = 0.5
MAX_ACTIVITY_ITEMS = 64
MAX_EMITTED_READS = 512

_O_ACCMODE = getattr(os, "O_ACCMODE", os.O_RDONLY | os.O_WRONLY | os.O_RDWR)
_O_TRUNC = getattr(os, "O_TRUNC", 0)
_O_CREAT = getattr(os, "O_CREAT", 0)
_O_APPEND = getattr(os, "O_APPEND", 0)
_WRITE_FLAGS = _O_TRUNC | _O_CREAT | _O_APPEND
_IGNORED_POSIX_PREFIXES = ("/dev/", "/proc/", "/sys/")
_IGNORED_SEGMENTS = (
    f"{os.sep}site-packages{os.sep}",
    f"{os.sep}dist-packages{os.sep}",
    f"{os.sep}__pycache__{os.sep}",
)
_CROSS_SESSION_IGNORED_POSIX_PREFIXES = ("/tmp/", "/private/tmp/", "/var/folders/")
_CROSS_SESSION_IGNORED_SEGMENTS = (
    f"{os.sep}.git{os.sep}",
    f"{os.sep}node_modules{os.sep}",
    f"{os.sep}target{os.sep}",
    f"{os.sep}.venv{os.sep}",
    f"{os.sep}venv{os.sep}",
    f"{os.sep}.cargo{os.sep}",
    f"{os.sep}dist{os.sep}",
    f"{os.sep}build{os.sep}",
    f"{os.sep}.next{os.sep}",
    f"{os.sep}.pytest_cache{os.sep}",
    f"{os.sep}.mypy_cache{os.sep}",
    f"{os.sep}.ruff_cache{os.sep}",
)

_lock = threading.Lock()
_flush_lock = threading.Lock()
_write_generation = 0
_hook_registered = False
_enabled = False
_read_snapshots: dict[str, tuple[int, int]] = {}
_pending_write_paths: dict[str, None] = {}
_pending_read_paths: dict[str, None] = {}
_emitted_reads: OrderedDict[str, tuple[int, int]] = OrderedDict()
_pending_cwds: dict[str, None] = {}
_TempOwner = tuple[int, str, str]
_pending_temps: deque[tuple[_TempOwner, Path, str]] = deque(maxlen=MAX_ACTIVITY_ITEMS)
_activity_timer: threading.Timer | None = None
_activity_debounce_s: float = ACTIVITY_DEBOUNCE_SECONDS
_activity_emitter: Callable[[dict[str, Any]], None] | None = None
_suppress_depth: contextvars.ContextVar[int] = contextvars.ContextVar(
    "_rlm_file_guard_suppress_depth",
    default=0,
)
_ignored_prefixes: tuple[str, ...] | None = None
_cross_session_ignored_cache: tuple[tuple[str | None, ...], tuple[str, ...]] | None = None


def _canonical_key(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.realpath(path))


def _get_ignored_prefixes() -> tuple[str, ...]:
    global _ignored_prefixes
    if _ignored_prefixes is not None:
        return _ignored_prefixes
    prefixes: set[str] = set()
    candidates: list[str] = []
    try:
        paths = sysconfig.get_paths()
        for key in ("stdlib", "platstdlib", "purelib", "platlib"):
            val = paths.get(key)
            if val:
                candidates.append(val)
    except Exception:
        pass
    os_file = getattr(os, "__file__", None)
    if os_file:
        candidates.append(os.path.dirname(os_file))
    for candidate in candidates:
        for variant in (candidate, os.path.realpath(candidate)):
            norm = os.path.normcase(variant).rstrip(os.sep)
            if norm:
                prefixes.add(norm + os.sep)
    _ignored_prefixes = tuple(sorted(prefixes))
    return _ignored_prefixes


def _is_read_open(mode: Any, flags: Any) -> bool:
    if isinstance(mode, str):
        return "r" in mode
    if mode is None and isinstance(flags, int):
        if flags & _O_TRUNC:
            return False
        access = flags & _O_ACCMODE
        return access in (os.O_RDONLY, os.O_RDWR)
    return False


def _is_write_open(mode: Any, flags: Any) -> bool:
    if isinstance(mode, str):
        return any(ch in mode for ch in ("w", "a", "x", "+"))
    if mode is None and isinstance(flags, int):
        access = flags & _O_ACCMODE
        if access in (os.O_WRONLY, os.O_RDWR):
            return True
        return bool(flags & _WRITE_FLAGS)
    return False


def _default_emit_activity(payload: dict[str, Any]) -> None:
    try:
        from . import repl

        if repl._loop is None:
            return
        repl.emit({FILE_ACTIVITY_DISPLAY_MIME: payload})
    except Exception:
        pass


def _arm_activity_timer_locked() -> None:
    global _activity_timer
    if _activity_timer is not None:
        return
    delay = _activity_debounce_s
    timer = threading.Timer(delay, flush_activity)
    timer.daemon = True
    _activity_timer = timer
    timer.start()


def _record_write_path_locked(canonical: str) -> None:
    global _write_generation
    # apply_patch stages each update next to its target. Only the final name
    # should consume a watch slot; other .tmp files are ordinary user files.
    if canonical.endswith(".tmp") and os.path.basename(canonical).startswith(f".ap-{os.getpid()}-"):
        return
    # A second write to a coalesced path still invalidates an in-flight check.
    _write_generation += 1
    # The host keeps the most recently written paths, not their first occurrences.
    _pending_write_paths.pop(canonical, None)
    if len(_pending_write_paths) >= MAX_ACTIVITY_ITEMS:
        return
    _pending_write_paths[canonical] = None
    _arm_activity_timer_locked()


def _record_read_path_locked(canonical: str, snapshot: tuple[int, int]) -> None:
    if _emitted_reads.get(canonical) == snapshot:
        _emitted_reads.move_to_end(canonical)
        return
    if canonical not in _pending_read_paths and len(_pending_read_paths) >= MAX_ACTIVITY_ITEMS:
        return
    _emitted_reads[canonical] = snapshot
    _emitted_reads.move_to_end(canonical)
    while len(_emitted_reads) > MAX_EMITTED_READS:
        _emitted_reads.popitem(last=False)
    _pending_read_paths[canonical] = None
    _arm_activity_timer_locked()


def _record_cwd_locked(canonical: str) -> None:
    if canonical in _pending_cwds:
        return
    if len(_pending_cwds) >= MAX_ACTIVITY_ITEMS:
        return
    _pending_cwds[canonical] = None
    _arm_activity_timer_locked()


def write_generation() -> int:
    """Return a monotonic cutoff for checks spanning one or more activity batches."""
    with _lock:
        return _write_generation


def _flush_activity(*, writes_only: bool) -> None:
    global _activity_timer
    with _lock:
        if writes_only and not _pending_write_paths:
            return
        timer = _activity_timer
        _activity_timer = None
        paths = list(_pending_write_paths.keys())
        cwds = list(_pending_cwds.keys())
        reads = list(_pending_read_paths.keys())
        _pending_write_paths.clear()
        _pending_cwds.clear()
        _pending_read_paths.clear()
        emitter = _activity_emitter or _default_emit_activity
    if timer is not None and timer is not threading.current_thread():
        timer.cancel()
    if not paths and not cwds and not reads:
        return
    payload: dict[str, Any] = {"paths": paths, "cwds": cwds}
    if reads:
        payload["reads"] = reads
    with suppress():
        try:
            emitter(payload)
        except Exception:
            pass


def _temp_owner() -> _TempOwner | None:
    """Pin pending directory observations to their originating saved kernel."""
    if os.name != "posix":
        return None
    session = os.environ.get("RLM_SESSION_ID")
    agent = os.environ.get("PRIME_AGENT_CODING_AGENT_DIR")
    return (os.getpid(), session, agent) if session and agent else None


def flush_activity(*, writes_only: bool = False) -> None:
    """Drain buffered activity, optionally skipping read/cwd-only batches."""
    # A timer can already have taken the paths. Wait through its emit, not just
    # its drain, without holding the audit hook's lock across protocol I/O.
    with _flush_lock:
        # The audit event precedes mkdir. Drain at an explicit cell/shell
        # boundary, not from the debounce timer racing the creating thread.
        temps = ()
        if _pending_temps and _activity_timer is not threading.current_thread():
            with _lock:
                temps = tuple(_pending_temps)
                _pending_temps.clear()
        _flush_activity(writes_only=writes_only)
    if temps:
        with suppress():
            from .observations import record

            current = _temp_owner()
            for owner, cwd, name in temps:
                if owner != current:
                    continue
                path = cwd / name
                try:
                    info = path.lstat()
                except (OSError, ValueError):
                    continue
                if stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid():
                    record(path, project=cwd, kind="temporary", state="retained")


def set_activity_emitter(
    emitter: Callable[[dict[str, Any]], None] | None,
    *,
    debounce_seconds: float | None = None,
) -> None:
    """Configure the file-activity notification sink and debounce window (primarily for tests)."""
    global _activity_emitter, _activity_debounce_s
    with _lock:
        _activity_emitter = emitter
        if debounce_seconds is not None:
            _activity_debounce_s = max(0.0, float(debounce_seconds))


def _activity_path(path: Any, *, dir_fd: int | None = None) -> str | None:
    try:
        path_str = os.fsdecode(path)
        if not path_str or _is_fast_ignored(path_str):
            return None
        # CPython reports -1 for an omitted dir_fd. A relative path under a
        # real descriptor is not relative to the kernel's working directory.
        if dir_fd not in (None, -1) and not os.path.isabs(path_str):
            return None
        canonical = _canonical_key(path_str)
    except (OSError, TypeError, ValueError):
        return None
    return None if _is_ignored_canonical(canonical) else canonical


def record_cwd(cwd: str | os.PathLike[str]) -> None:
    """Record a bash command working directory in the coalesced activity buffer."""
    if not _enabled or _suppress_depth.get() > 0:
        return
    canonical = _activity_path(cwd)
    if canonical is None:
        return
    with _lock:
        _record_cwd_locked(canonical)


def _is_fast_ignored(path_str: str) -> bool:
    lower = path_str.lower()
    if lower.endswith((".pyc", ".pyo")):
        return True
    if os.name == "posix" and path_str.startswith(_IGNORED_POSIX_PREFIXES):
        return True
    return False


def _is_ignored_canonical(canonical: str) -> bool:
    if canonical.lower().endswith((".pyc", ".pyo")):
        return True
    if os.name == "posix" and canonical.startswith(_IGNORED_POSIX_PREFIXES):
        return True
    for seg in _IGNORED_SEGMENTS:
        if seg in canonical:
            return True
    return canonical.startswith(_get_ignored_prefixes())


def _get_cross_session_ignored_prefixes() -> tuple[str, ...]:
    global _cross_session_ignored_cache
    env_key = (
        os.environ.get("HOME"),
        os.environ.get("USERPROFILE"),
        os.environ.get("TMPDIR"),
        os.environ.get("TEMP"),
        os.environ.get("TMP"),
        os.environ.get("PRIME_AGENT_DIR"),
        os.environ.get("PI_CODING_AGENT_DIR"),
        tempfile.tempdir,
    )
    cached = _cross_session_ignored_cache
    if cached is not None and cached[0] == env_key:
        return cached[1]
    candidates: list[str] = []
    try:
        # The first gettempdir() creates a probe file. It is not a user edit
        # and must not invalidate a check in progress.
        with suppress():
            candidates.append(tempfile.gettempdir())
    except Exception:
        pass
    try:
        home_prime = os.path.expanduser("~/.prime")
        if home_prime and home_prime != "~/.prime":
            candidates.append(home_prime)
    except Exception:
        pass
    for var in ("PRIME_AGENT_DIR", "PI_CODING_AGENT_DIR"):
        val = os.environ.get(var)
        if val:
            candidates.append(val)
    prefixes: set[str] = set()
    for candidate in candidates:
        for variant in (candidate, os.path.realpath(candidate)):
            norm = os.path.normcase(variant).rstrip(os.sep)
            if norm:
                prefixes.add(norm + os.sep)
    result = tuple(sorted(prefixes))
    _cross_session_ignored_cache = (env_key, result)
    return result


def _is_cross_session_ignored(canonical: str) -> bool:
    if os.name == "posix" and canonical.startswith(_CROSS_SESSION_IGNORED_POSIX_PREFIXES):
        return True
    for seg in _CROSS_SESSION_IGNORED_SEGMENTS:
        if seg in canonical:
            return True
    return canonical.startswith(_get_cross_session_ignored_prefixes())


def _stat_snapshot(canonical: str) -> tuple[int, int] | None:
    try:
        st = os.stat(canonical)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return (st.st_mtime_ns, st.st_size)


def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if (event not in ("open", "os.remove", "os.rename", "tempfile.mkdtemp")
            or not _enabled or _suppress_depth.get() > 0):
        return
    if event != "open":
        if event == "tempfile.mkdtemp":
            if len(args) != 1 or type(args[0]) not in (str, bytes) or not 0 < len(args[0]) <= 4096:
                return
            owner = _temp_owner()
            if owner is not None:
                # A relative dir and its project belong to the launch cwd,
                # not to whichever cwd the cell leaves behind at flush time.
                try:
                    cwd = Path.cwd()
                    name = os.fsdecode(args[0])
                except (OSError, ValueError):
                    return
                with _lock:
                    _pending_temps.append((owner, cwd, name))
            return
        # unlink emits os.remove; replace emits os.rename. Like open, these
        # are pre-call events, so conservatively invalidate on attempts.
        if event == "os.remove" and len(args) == 2:
            paths = (_activity_path(args[0], dir_fd=args[1]),)
        elif event == "os.rename" and len(args) == 4:
            src, dst, src_fd, dst_fd = args
            paths = (_activity_path(src, dir_fd=src_fd), _activity_path(dst, dir_fd=dst_fd))
        else:
            return
        with _lock:
            for changed in paths:
                if changed is not None:
                    _record_write_path_locked(changed)
        return
    if len(args) < 3:
        return
    path, mode, flags = args[0], args[1], args[2]
    if isinstance(path, int):
        return
    is_read = _is_read_open(mode, flags)
    is_write = _is_write_open(mode, flags)
    if not is_read and not is_write:
        return
    canonical = _activity_path(path)
    if canonical is None:
        return
    snapshot = _stat_snapshot(canonical) if is_read else None
    if snapshot is None and not is_write:
        return
    track_read = snapshot is not None and not is_write and not _is_cross_session_ignored(canonical)
    with _lock:
        if snapshot is not None:
            _read_snapshots[canonical] = snapshot
            if track_read:
                _record_read_path_locked(canonical, snapshot)
        if is_write:
            _record_write_path_locked(canonical)


def install() -> None:
    """Enable the read-before-edit tracker and register the audit hook once."""
    global _hook_registered, _enabled
    _get_ignored_prefixes()
    with _lock:
        if not _hook_registered:
            sys.addaudithook(_audit_hook)
            _hook_registered = True
        _enabled = True


def disable(*, clear: bool = True) -> None:
    """Disable tracking (primarily for test isolation)."""
    global _enabled, _activity_timer
    with _lock:
        _enabled = False
        timer = _activity_timer
        _activity_timer = None
        if clear:
            _read_snapshots.clear()
            _pending_write_paths.clear()
            _pending_read_paths.clear()
            _emitted_reads.clear()
            _pending_cwds.clear()
            _pending_temps.clear()
    if timer is not None:
        timer.cancel()


def reset() -> None:
    """Clear all recorded read snapshots and buffered activity while keeping guard state."""
    global _activity_timer
    with _lock:
        timer = _activity_timer
        _activity_timer = None
        _read_snapshots.clear()
        _pending_write_paths.clear()
        _pending_read_paths.clear()
        _emitted_reads.clear()
        _pending_cwds.clear()
        _pending_temps.clear()
    if timer is not None:
        timer.cancel()


def enter_suppress() -> contextvars.Token[int]:
    """Increment the per-context suppression depth (for bootstrap/snapshot I/O)."""
    return _suppress_depth.set(_suppress_depth.get() + 1)


def exit_suppress(token: contextvars.Token[int]) -> None:
    """Restore the per-context suppression depth."""
    _suppress_depth.reset(token)


@contextlib.contextmanager
def suppress() -> Iterator[None]:
    """Suppress read tracking for internal kernel I/O within this context."""
    token = enter_suppress()
    try:
        yield
    finally:
        exit_suppress(token)


def check_before_edit(
    path: str | os.PathLike[str],
    *,
    display_path: str | None = None,
) -> None:
    """Verify ``path`` was read in this REPL session and is unchanged on disk.

    No-op when the guard is not active (e.g., standalone CLI invocations of
    ``edit`` outside the REPL kernel).
    """
    if not _enabled:
        return
    label = display_path if display_path is not None else os.fspath(path)
    canonical = _canonical_key(path)
    if _is_ignored_canonical(canonical):
        return
    current = _stat_snapshot(canonical)
    if current is None:
        return
    with _lock:
        recorded = _read_snapshots.get(canonical)
    if recorded is None:
        raise RuntimeError(
            f"Read {label} before editing it so you edit current contents. Only reads in"
            " this Python kernel count (e.g. Path(p).read_text()); shell reads such as"
            " bash('cat ...') do not."
        )
    if current != recorded:
        raise RuntimeError(
            f"{label} changed on disk since it was last read; re-read it in the Python"
            " kernel before editing. Writes outside edit, including this kernel's own,"
            " count as changes."
        )


def record_written(path: str | os.PathLike[str]) -> None:
    """Refresh the recorded ``(mtime_ns, size)`` snapshot after ``edit.run``."""
    if not _enabled:
        return
    canonical = _canonical_key(path)
    if _is_ignored_canonical(canonical):
        return
    current = _stat_snapshot(canonical)
    with _lock:
        if current is not None:
            _read_snapshots[canonical] = current
        _record_write_path_locked(canonical)
