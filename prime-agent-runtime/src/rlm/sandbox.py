"""Ephemeral workspaces for competing RLM solutions.

This isolates edits, not hostile code. A command still runs as the current user.
Only the workspace is given to a child; its baseline and Git scratch index live
beside it, outside both the original project and the child's working tree.
"""

from __future__ import annotations

import asyncio
import atexit
import difflib
import hashlib
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import zlib
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from .bash import _child_env, _pid_alive, _shell, _signal_group

_EXCLUDE = frozenset({
    "target", "node_modules", ".venv", "venv", "__pycache__", ".git", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", "dist", "build", "pa-sandboxes",
})
_MAX_BYTES = 5 * 1024 * 1024
_TAIL_BYTES = 2048
_GIT_EXCLUDES = tuple(f":(exclude,glob)**/{name}/**" for name in sorted(_EXCLUDE))
_Manifest = dict[str, tuple[bytes, int]]


@dataclass(frozen=True)
class Sandbox:
    """A session-local handle. Use as a context manager for scoped cleanup."""

    sandbox_id: str
    label: str | None
    kind: Literal["git_worktree", "copy"]
    source_dir: str
    repo_root: str | None
    rel_subdir: str
    sandbox_dir: str
    _state: Path = field(repr=False)
    _baseline: _Manifest = field(repr=False)

    def diff(self) -> dict[str, Any]:
        return diff(self)

    async def run_check(self, check_cmd: str, *, timeout_s: float = 120.0) -> dict[str, Any]:
        return await run_check(self, check_cmd, timeout_s=timeout_s)

    def apply(self, *, cleanup_after: bool = True) -> dict[str, Any]:
        return apply(self, cleanup_after=cleanup_after)

    def cleanup(self) -> None:
        cleanup(self)

    def __enter__(self) -> Sandbox:
        return self

    def __exit__(self, *exc: object) -> None:
        cleanup(self)


_active: dict[str, Sandbox] = {}
_child_sandboxes: dict[str, str] = {}
_swept: Path | None = None


def list_sandboxes() -> list[Sandbox]:
    """Live handles in creation order. A fork does not own its parent's workspaces."""
    return [sb for sb in _active.values() if sb._state.parent.name == f"pid-{os.getpid()}"]


def attach_child(child_id: str, sandbox_id: str) -> None:
    """Associate a spawned child id with its ephemeral sandbox id for handle-based lookup."""
    _child_sandboxes[child_id] = sandbox_id


def cleanup_child(child_id: str) -> None:
    """Clean up any ephemeral sandbox owned by `child_id`."""
    sandbox_id = _child_sandboxes.pop(child_id, None)
    if sandbox_id:
        cleanup(sandbox_id)


def _resolve(value: Sandbox | str | Any) -> Sandbox:
    if isinstance(value, Sandbox):
        key = value.sandbox_id
    elif isinstance(value, str):
        key = _child_sandboxes.get(value, value)
    else:
        sb_id = getattr(value, "sandbox_id", None)
        if isinstance(sb_id, str) and sb_id:
            key = sb_id
        else:
            child_id = getattr(value, "rlm_child_id", None)
            if isinstance(child_id, str) and child_id in _child_sandboxes:
                key = _child_sandboxes[child_id]
            else:
                raise KeyError(f"No active sandbox associated with {value!r}")
    sb = _active.get(key)
    if sb is None or sb._state.parent.name != f"pid-{os.getpid()}":
        raise KeyError(f"No active sandbox {key!r}")
    return sb


def _env() -> dict[str, str]:
    # A kernel may itself be running under a Git hook or another worktree.
    env = _child_env()
    for key in ("GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE",
                "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES"):
        env.pop(key, None)
    return env


def _git(cwd: Path, *args: str, data: bytes | None = None, index: Path | None = None) -> bytes:
    env = _env()
    if index is not None:
        env.update(GIT_INDEX_FILE=str(index), GIT_OBJECT_DIRECTORY=str(index.parent / "objects"))
    result = subprocess.run(
        ["git", "-c", f"core.hooksPath={os.devnull}", *args], cwd=cwd, env=env,
        input=data or b"", capture_output=True,
    )
    if result.returncode:
        message = result.stderr.decode(errors="replace").strip()[-_TAIL_BYTES:]
        raise RuntimeError(f"git {args[0]} failed ({result.returncode}): {message}")
    return result.stdout


def _sandbox_root() -> Path:
    root = Path(tempfile.gettempdir()).resolve() / "pa-sandboxes"
    if root.is_symlink() or (root.exists() and hasattr(os, "getuid") and root.stat().st_uid != os.getuid()):
        raise RuntimeError(f"Unsafe sandbox root: {root}")
    return root


def _alive(pid: int) -> bool:
    if os.name == "posix":
        return _pid_alive(pid)
    # On Windows os.kill(pid, 0) terminates the process rather than probing it.
    import ctypes

    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if handle:
        kernel.CloseHandle(ctypes.c_void_p(handle))
        return True
    return kernel.GetLastError() != 87  # ERROR_INVALID_PARAMETER: no such process


def _remove_worktree(repo: Path, state: Path, *, orphan: bool = False) -> None:
    if not (repo / ".git").exists():
        return
    work = state / "workspace"
    # A replaced workspace must not resolve to a different registered worktree.
    if work.is_symlink():
        work.unlink()
    try:
        _git(repo, "worktree", "remove", "--force", str(work))
    except RuntimeError:
        # An interrupted checkout can have incomplete administrative files.
        orphan = True
    if orphan:
        # Target the known path above. Never expire other worktrees just because
        # their directories (e.g. an external drive) are temporarily unavailable.
        _git(repo, "worktree", "prune", "--expire=never")


def sweep_orphans() -> int:
    """Reclaim only this user's dead PID directories and prune their detached worktrees."""
    root = _sandbox_root()
    removed = 0
    for directory in root.glob("pid-*"):
        match = re.fullmatch(r"pid-([1-9][0-9]{0,9})", directory.name)
        if not match or directory.is_symlink() or not directory.is_dir():
            continue
        pid = int(match[1])
        if pid == os.getpid() or pid > 2**31 - 1 or _alive(pid):
            continue
        for origin in directory.glob("*/repo_root"):
            if origin.parent.is_symlink() or origin.is_symlink() or not origin.is_file():
                continue
            with suppress(FileNotFoundError):  # another kernel can sweep concurrently
                repo = Path(os.fsdecode(origin.read_bytes()))
                if repo.is_absolute():
                    _remove_worktree(repo, origin.parent, orphan=True)
        shutil.rmtree(directory, ignore_errors=True)
        removed += int(not directory.exists())
    if removed:
        with suppress(OSError):  # another PID may still own a sandbox
            root.rmdir()
    return removed


def _dispose(state: Path, repo: Path | None) -> None:
    try:
        if repo:
            _remove_worktree(repo, state)
    finally:
        shutil.rmtree(state, ignore_errors=True)
        for directory in (state.parent, state.parent.parent):
            with suppress(OSError):  # another sandbox or another live PID still owns it
                directory.rmdir()


def cleanup(sandbox_or_id: Sandbox | str) -> None:
    """Remove a registered sandbox. Repeated cleanup is harmless."""
    try:
        sb = _resolve(sandbox_or_id)
    except KeyError:
        return
    _dispose(sb._state, Path(sb.repo_root) if sb.repo_root else None)
    del _active[sb.sandbox_id]
    stale_children = [cid for cid, sid in _child_sandboxes.items() if sid == sb.sandbox_id]
    for cid in stale_children:
        _child_sandboxes.pop(cid, None)


def cleanup_all() -> None:
    for sb in list_sandboxes():
        cleanup(sb)


atexit.register(cleanup_all)


def _eligible(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISREG(info.st_mode) and info.st_size <= _MAX_BYTES


def _ignored(directory: str, names: list[str]) -> set[str]:
    ignored = set()
    for name in names:
        path = Path(directory) / name
        if (name in _EXCLUDE or path.is_symlink()
                or (not path.is_dir() and not _eligible(path))):
            ignored.add(name)
    return ignored


def _clone(source: Path, target: Path) -> bool:
    if sys.platform != "darwin":
        return False
    names = os.listdir(source)
    ignored = _ignored(str(source), names)
    items = [source / name for name in names if name not in ignored]
    # cp -cR cannot filter a nested cache. Never clone it even transiently.
    for item in items:
        for directory, dirs, files in os.walk(item):
            if _ignored(directory, dirs + files):
                return False
    target.mkdir()
    try:
        if items:
            subprocess.run(["cp", "-cR", *items, target], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError):
        shutil.rmtree(target)
        return False
    return True


def _signature(path: Path) -> tuple[bytes, int]:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise RuntimeError(f"Not a regular file: {path}")
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").digest(), info.st_mode & 0o777


def _manifest(work: Path) -> _Manifest:
    files = {}
    for directory, dirs, names in os.walk(work):
        ignored = _ignored(directory, dirs + names)
        dirs[:] = [name for name in dirs if name not in ignored]
        for name in names:
            if name not in ignored:
                path = Path(directory) / name
                files[path.relative_to(work).as_posix()] = _signature(path)
    return files


def _copy_baseline(source: Path, work: Path) -> _Manifest:
    if not _clone(source, work):
        shutil.copytree(source, work, ignore=_ignored)
    baseline = _manifest(work)
    # Hashes detect changes, but cannot reconstruct a unified diff if the caller
    # keeps editing. Preserve old bytes in APFS clones or compressed scratch files.
    if not _clone(work, work.parent / "original"):
        for name in baseline:
            saved = work.parent / "compressed" / name
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(zlib.compress((work / name).read_bytes(), level=1))
    return baseline


def _original(sb: Sandbox, name: str) -> bytes:
    clone = sb._state / "original"
    if clone.exists():
        return (clone / name).read_bytes()
    return zlib.decompress((sb._state / "compressed" / name).read_bytes())


def _untracked(directory: Path, index: Path | None = None) -> list[str]:
    entries = _git(directory, "ls-files", "--others", "--exclude-standard", "-z", "--", ".",
                   *_GIT_EXCLUDES, index=index)
    names = (os.fsdecode(raw) for raw in entries.split(b"\0") if raw)
    return [name for name in names if _eligible(directory / name)]


def _git_delta(directory: Path, index: Path | None = None) -> tuple[list[str], bytes]:
    base = ("HEAD",) if index is None else ("--ita-invisible-in-index",)
    args = ("diff", "--no-renames", "--no-ext-diff", "--no-textconv", "--no-color",
            "--src-prefix=a/", "--dst-prefix=b/", "--ignore-submodules=all", *base)
    names = _git(directory, *args, "--name-only", "-z", "--", ".", *_GIT_EXCLUDES, index=index)
    files = []
    exclusions = list(_GIT_EXCLUDES)
    for raw in names.split(b"\0"):
        if raw:
            name = os.fsdecode(raw)
            path = directory / name
            if path.exists() and path.lstat().st_size > _MAX_BYTES:
                exclusions.append(f":(exclude,literal){name}")
            else:
                files.append(name)
    patch = _git(directory, *args, "--binary", "--", ".", *exclusions, index=index) if files else b""
    return files, patch


def _checkout(repo: Path, work: Path, *, include_local_changes: bool) -> None:
    state = work.parent
    (state / "repo_root").write_bytes(os.fsencode(repo))
    _git(repo, "worktree", "add", "--detach", "--quiet", str(work), "HEAD")
    baseline_paths: list[str] = []
    if include_local_changes:
        baseline_paths, patch = _git_delta(repo)
        if patch:
            _git(work, "apply", "--whitespace=nowarn", data=patch)
        for name in _untracked(repo):
            target = work / name
            if target.parent.resolve() != target.parent or target.is_symlink():
                raise RuntimeError(f"Unsafe overlay path: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / name, target)
            baseline_paths.append(name)

    # Never git-add the caller's dirty files to the shared object database or
    # to the child's index. The scratch index is the exact pre-child baseline.
    objects = _git(repo, "rev-parse", "--path-format=absolute", "--git-path", "objects")
    info = state / "objects/info"
    info.mkdir(parents=True)
    (info / "alternates").write_bytes(objects)
    index = state / "index"
    _git(work, "read-tree", "HEAD", index=index)
    if baseline_paths:
        paths = b"".join(os.fsencode(name) + b"\0" for name in baseline_paths)
        _git(work, "update-index", "--add", "--remove", "-z", "--stdin", data=paths, index=index)


def create(
    source_dir: str | os.PathLike[str] | None = None, *, label: str | None = None,
    include_local_changes: bool = True,
) -> Sandbox:
    """Snapshot a checkout or directory. Set include_local_changes=False for Git HEAD.

    For Git checkouts, the default overlays eligible local changes; ignored
    untracked files, known cache paths and existing files over 5 MiB are not
    overlaid. A HEAD-only snapshot requires a Git repository and skips the local
    overlay entirely. Use the returned handle as a context manager for cleanup,
    including on error.
    """
    global _swept
    source = Path(source_dir or os.getcwd()).expanduser().resolve(strict=True)
    if not source.is_dir():
        raise NotADirectoryError(source)
    try:
        top = _git(source, "rev-parse", "--show-toplevel")
    except (FileNotFoundError, RuntimeError):
        repo = None
    else:
        repo = Path(os.fsdecode(top.rstrip(b"\n"))).resolve()
    if repo is None and not include_local_changes:
        raise ValueError("A Git repository is required for a HEAD-only sandbox")
    root = _sandbox_root()
    if root.is_relative_to(repo or source):
        raise ValueError("The temporary sandbox root must be outside the source project")
    pid_dir = root / f"pid-{os.getpid()}"
    if _swept != pid_dir:
        sweep_orphans()
        _swept = pid_dir
    root.mkdir(mode=0o700, exist_ok=True)
    if pid_dir.is_symlink():
        raise RuntimeError(f"Unsafe sandbox directory: {pid_dir}")
    pid_dir.mkdir(mode=0o700, exist_ok=True)
    state = Path(tempfile.mkdtemp(prefix="sb-", dir=pid_dir))
    work = state / "workspace"
    rel = source.relative_to(repo or source)
    try:
        baseline: _Manifest = {}
        if repo is not None:
            _checkout(repo, work, include_local_changes=include_local_changes)
            if (work / rel).resolve() != work / rel:
                raise RuntimeError("The sandbox working directory crosses a symlink")
            (work / rel).mkdir(parents=True, exist_ok=True)
        else:
            baseline = _copy_baseline(source, work)
        # Tag the durable source, not a soon-to-disappear child checkout.
        from .cleanup import note_project
        note_project(str(repo or source))
        sb = Sandbox(
            sandbox_id=state.name, label=label, kind="git_worktree" if repo else "copy",
            source_dir=str(source), repo_root=str(repo) if repo else None,
            rel_subdir=str(rel), sandbox_dir=str(work / rel), _state=state, _baseline=baseline,
        )
    except BaseException:
        _dispose(state, repo)
        raise
    _active[sb.sandbox_id] = sb
    return sb


def _copy_delta(sb: Sandbox, work: Path) -> tuple[list[str], bytes]:
    before, after = sb._baseline, _manifest(work)
    files = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    patch = bytearray()
    for name in files:
        path = work / name
        if path.parent.resolve() != path.parent or (name not in after and os.path.lexists(path)):
            raise RuntimeError(f"Refusing to treat an excluded file as a deletion: {name}")
        old = _original(sb, name) if name in before else b""
        new = path.read_bytes() if name in after else b""
        a = os.fsencode(f"a/{name}") if name in before else b"/dev/null"
        b = os.fsencode(f"b/{name}") if name in after else b"/dev/null"
        patch.extend(os.fsencode(f"diff --git a/{name} b/{name}\n"))
        if name not in before:
            patch.extend(f"new file mode 100{after[name][1]:03o}\n".encode())
        elif name not in after:
            patch.extend(f"deleted file mode 100{before[name][1]:03o}\n".encode())
        elif before[name][1] != after[name][1]:
            patch.extend(f"old mode 100{before[name][1]:03o}\nnew mode 100{after[name][1]:03o}\n".encode())
        if b"\0" in old or b"\0" in new:
            patch.extend(b"Binary files " + a + b" and " + b + b" differ\n")
            continue
        for line in difflib.diff_bytes(
            difflib.unified_diff, old.splitlines(True), new.splitlines(True), fromfile=a, tofile=b
        ):
            patch.extend(line)
            if not line.endswith(b"\n"):
                patch.extend(b"\n\\ No newline at end of file\n")
    return files, bytes(patch)


def _delta(sb: Sandbox) -> tuple[list[str], bytes]:
    work = sb._state / "workspace"
    if not work.is_dir() or work.resolve() != work:
        raise RuntimeError("Sandbox workspace is missing or has been replaced")
    if sb.repo_root is None:
        return _copy_delta(sb, work)
    preview = sb._state / "preview"
    shutil.copyfile(sb._state / "index", preview)
    added = _untracked(work, preview)
    if added:
        paths = b"".join(os.fsencode(name) + b"\0" for name in added)
        _git(work, "--literal-pathspecs", "add", "-N", "-f", "--pathspec-from-file=-",
             "--pathspec-file-nul", data=paths, index=preview)
    return _git_delta(work, preview)


def diff(sandbox_or_id: Sandbox | str) -> dict[str, Any]:
    """Return the complete child-only patch; only its display summary is bounded."""
    files, patch = _delta(_resolve(sandbox_or_id))
    summary = ""
    if files:
        count = len(files)
        names = ", ".join(files[:8])[:480]
        if count > 8 or len(names) == 480:
            names += "…"
        summary = f"{count} file{'s' if count != 1 else ''} changed: {names}"
    return {"diff_stat": summary, "patch": patch.decode(errors="replace"), "changed_files": files}


def _atomic_write(path: Path, data: bytes, mode: int) -> None:
    # Stage on the destination filesystem, even if the system temp dir is on
    # another volume. An interrupted write never leaves a partial destination.
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.chmod(temp, mode)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def _apply_copy(sb: Sandbox, files: list[str]) -> None:
    source = Path(sb.source_dir)
    for name in files:
        path = source / name
        if path.parent.resolve() != path.parent:
            raise RuntimeError(f"Source path crosses a symlink: {name}")
        current = _signature(path) if os.path.lexists(path) else None
        if sb._baseline.get(name) != current:
            raise RuntimeError(f"Source changed after sandbox creation: {name}")

    written: list[str] = []
    created: list[Path] = []
    try:
        for name in files:
            path = source / name
            incoming = Path(sb.sandbox_dir) / name
            if incoming.exists():
                parent = path.parent
                while not parent.exists():
                    created.append(parent)
                    parent = parent.parent
                path.parent.mkdir(parents=True, exist_ok=True)
                _atomic_write(path, incoming.read_bytes(), incoming.stat().st_mode & 0o777)
            else:
                path.unlink()
            written.append(name)
    except BaseException:
        for name in reversed(written):
            if name in sb._baseline:
                _atomic_write(source / name, _original(sb, name), sb._baseline[name][1])
            else:
                (source / name).unlink()
        for directory in sorted(created, key=lambda path: len(path.parts), reverse=True):
            with suppress(OSError):
                directory.rmdir()
        raise


def apply(sandbox_or_id: Sandbox | str, *, cleanup_after: bool = True) -> dict[str, Any]:
    """Install child edits without staging them. On conflicts, retain the sandbox."""
    sb = _resolve(sandbox_or_id)
    files, patch = _delta(sb)
    if sb.repo_root is None:
        _apply_copy(sb, files)
    elif patch:
        # --binary includes additions, so one checked application covers new
        # files as well as edits and deletions, without a second copy phase.
        repo = Path(sb.repo_root)
        _git(repo, "apply", "--check", "--whitespace=nowarn", data=patch)
        _git(repo, "apply", "--whitespace=nowarn", data=patch)
    if cleanup_after:
        cleanup(sb)
    return {"applied": True, "changed_files": files}


async def _run_check(cwd: str, check_cmd: str, *, timeout_s: float = 120.0) -> dict[str, Any]:
    if not isinstance(check_cmd, str) or not check_cmd.strip():
        raise ValueError("check_cmd must be a non-empty shell command")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be positive and finite")
    start = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        _shell(), "-c", f"set -o pipefail\n{check_cmd}", cwd=cwd, env=_env(),
        stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT, start_new_session=True,
    )
    tail = bytearray()

    async def drain() -> None:
        assert proc.stdout is not None
        while chunk := await proc.stdout.read(65536):
            tail.extend(chunk)
            del tail[:-_TAIL_BYTES]

    reader = asyncio.create_task(drain())
    timed_out = False
    try:
        code = await asyncio.wait_for(proc.wait(), timeout=timeout_s)
    except TimeoutError:
        code, timed_out = 124, True
    finally:
        # Do not leave processes writing into a sandbox after returning its receipt.
        if os.name == "posix":
            _signal_group(proc.pid, signal.SIGKILL)
        elif proc.returncode is None:
            proc.kill()
        await proc.wait()
        await reader
    if timed_out:
        tail.extend(f"\ncheck timed out after {timeout_s:g}s".encode())
    return {
        "passed": code == 0, "exit_code": code,
        "output_tail": tail[-_TAIL_BYTES:].decode(errors="replace").strip(),
        "duration_s": time.monotonic() - start,
    }


async def run_check(
    sandbox_or_id: Sandbox | str, check_cmd: str, *, timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Execute a caller-provided acceptance command in the sandbox's corresponding cwd."""
    cwd = Path(_resolve(sandbox_or_id).sandbox_dir)
    if cwd.resolve() != cwd:
        raise RuntimeError("The sandbox working directory crosses a symlink")
    return await _run_check(str(cwd), check_cmd, timeout_s=timeout_s)


class _RLMSandboxNamespace:
    create = staticmethod(create)
    diff = staticmethod(diff)
    run_check = staticmethod(run_check)
    apply = staticmethod(apply)
    cleanup = staticmethod(cleanup)
    cleanup_all = staticmethod(cleanup_all)
    list = staticmethod(list_sandboxes)
    sweep_orphans = staticmethod(sweep_orphans)
    attach_child = staticmethod(attach_child)
    cleanup_child = staticmethod(cleanup_child)


sandbox = _RLMSandboxNamespace()
