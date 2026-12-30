"""Private receipts for new disposable build outputs and discovery-only project hints."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import stat
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Literal

from . import file_guard

__all__ = ["scratch", "tag"]

_MAX_RECORD = 16 * 1024
_MARKERS = (".git", "Cargo.toml", "pyproject.toml", "package.json", "go.mod", "CMakeLists.txt")
_noted: deque[tuple[Path, str, str, int, int]] = deque(maxlen=128)
_PROTECTED = {
    ".git", ".gitmodules", ".gitconfig", ".git-credentials", "head", "packed-refs", ".ssh",
    ".gnupg", ".aws", ".azure", ".kube", ".docker", ".netrc", ".npmrc", ".pypirc", "auth.json",
    "models.json", "authorized_keys", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
    "keystore.properties", "key.properties", "local.properties",
}
_KEY_SUFFIXES = (
    ".env", ".key", ".pem", ".p8", ".p12", ".pfx", ".jks", ".keystore", ".kdbx", ".keychain",
    ".keychain-db", ".gpg", ".asc", ".ppk", ".mobileprovision",
)


def _plain(value: str, name: str, limit: int) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > limit or not value.isprintable():
        raise ValueError(f"{name} must be nonempty plain text of at most {limit} characters")


def _session() -> tuple[Path, str]:
    if (
        os.name != "posix" or os.open not in os.supports_dir_fd or os.scandir not in os.supports_fd
        or not all(hasattr(os, attr) for attr in ("O_DIRECTORY", "O_NOFOLLOW", "pread"))
    ):
        raise NotImplementedError("rlm.cleanup requires POSIX directory descriptors and O_NOFOLLOW")
    session = os.environ.get("RLM_SESSION_ID")
    if not session:
        raise RuntimeError("rlm.cleanup requires a saved session (RLM_SESSION_ID is unset)")
    _plain(session, "session", 128)
    agent = Path(os.environ.get("PRIME_AGENT_CODING_AGENT_DIR", ""))
    if not agent.is_absolute() or not agent.name:
        raise RuntimeError("rlm.cleanup requires an absolute PRIME_AGENT_CODING_AGENT_DIR")
    return agent, session


def _project(project: str | os.PathLike[str]) -> tuple[Path, os.stat_result]:
    path = Path(project).resolve(strict=True)
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(path)
    if not str(path).isprintable() or len(str(path).encode()) > 4096:
        raise ValueError("project must be a printable path of at most 4096 UTF-8 bytes")
    return path, info


def _check_directory(path: Path, fd: int, parent: int | None) -> None:
    info = os.fstat(fd)
    if parent is None:
        safe = not (info.st_mode & 0o022) and path.resolve(strict=True) == path
    else:
        safe = stat.S_IMODE(info.st_mode) == 0o700
    entry = os.stat(path if parent is None else path.name, dir_fd=parent, follow_symlinks=False)
    if not safe or info.st_uid != os.geteuid() or not os.path.samestat(info, entry):
        raise PermissionError(f"unsafe or replaced cleanup directory: {path}")


def _registry(
    stack: ExitStack, agent: Path, section: str, *fresh: str
) -> tuple[Path, dict[Path, int]]:
    # Resolve system aliases above the agent dir, never links inside the store.
    path = agent.parent.resolve(strict=True) / agent.name
    dirs: dict[Path, int] = {}
    for part in (None, "build-outputs", "v1", section, *fresh):
        parent = None if part is None else dirs[path]
        if part is not None:
            try:
                os.mkdir(part, 0o700, dir_fd=parent)
            except FileExistsError:
                if part in fresh:
                    raise
            path /= part
        fd = os.open(part or path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
        stack.callback(os.close, fd)
        _check_directory(path, fd, parent)
        dirs[path] = fd
    return path, dirs


def _private_file(info: os.stat_result) -> None:
    if (
        not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
        or info.st_uid != os.geteuid() or info.st_nlink != 1 or info.st_size > _MAX_RECORD
    ):
        raise PermissionError("unsafe cleanup receipt")


def _check_record(parent: int, name: str, fd: int, payload: bytes) -> None:
    entry = os.stat(name, dir_fd=parent, follow_symlinks=False)
    _private_file(entry)
    if not os.path.samestat(entry, os.fstat(fd)) or os.pread(fd, len(payload) + 1, 0) != payload:
        raise PermissionError("cleanup receipt was replaced or changed")


@contextmanager
def _stage(stack: ExitStack, parent: int, record: dict) -> Iterator[tuple[str, int, bytes]]:
    payload = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode()
    if len(payload) > _MAX_RECORD:
        raise ValueError("cleanup receipt exceeds 16 KiB")
    tmp = f".{secrets.token_hex(16)}.tmp"
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
    stack.callback(os.close, fd)
    try:
        if os.write(fd, payload) != len(payload):
            raise OSError("short write publishing cleanup receipt")
        _check_record(parent, tmp, fd, payload)
        yield tmp, fd, payload
    except BaseException:
        with suppress(FileNotFoundError):
            if os.path.samestat(os.fstat(fd), os.stat(tmp, dir_fd=parent, follow_symlinks=False)):
                os.unlink(tmp, dir_fd=parent)
        raise


def _publish(stack: ExitStack, parent: int, name: str, record: dict) -> tuple[int, bytes]:
    with _stage(stack, parent, record) as (tmp, fd, payload):
        with suppress(FileNotFoundError):
            _private_file(os.stat(name, dir_fd=parent, follow_symlinks=False))
            if name == "owner.json":
                raise FileExistsError("scratch already has an owner")
        os.replace(tmp, name, src_dir_fd=parent, dst_dir_fd=parent)
    return fd, payload


def _record_project(
    agent: Path, session: str, path: Path, info: os.stat_result, *, cache: os.stat_result | None = None
) -> None:
    name = hashlib.sha256(str(path).encode()).hexdigest() + ".json"
    record = {
        "version": 1, "session": session, "project": str(path),
        "device": info.st_dev, "inode": info.st_ino,
    }
    if cache is not None:
        record.update(cacheDevice=cache.st_dev, cacheInode=cache.st_ino)
    with file_guard.suppress(), ExitStack() as stack:
        folder, dirs = _registry(stack, agent, "generated" if cache is not None else "projects")
        _publish(stack, dirs[folder], name, record)


def tag(project: str | os.PathLike[str]) -> Path:
    """Record an existing project for discovery and review. This grants no deletion rights."""
    agent, session = _session()
    path, info = _project(project)
    _record_project(agent, session, path, info)
    _noted.append((agent, session, str(path), info.st_dev, info.st_ino))
    return path


def note_project(cwd: str) -> None:
    """Best-effort launch hint; check just the cwd, never parse commands or walk ancestors."""
    if os.name != "posix" or not os.environ.get("RLM_SESSION_ID"):
        return
    try:
        # Isolated workspaces disappear when their sandbox is cleaned up.
        if not os.path.isabs(cwd) or "/pa-sandboxes/" in cwd:
            return
        agent, session = _session()
        info = os.stat(cwd, follow_symlinks=False)
        if not stat.S_ISDIR(info.st_mode) or (agent, session, cwd, info.st_dev, info.st_ino) in _noted:
            return
        for marker in _MARKERS:
            try:
                mode = os.stat(os.path.join(cwd, marker), follow_symlinks=False).st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISREG(mode) or (marker == ".git" and stat.S_ISDIR(mode)):
                tag(cwd)
                return
    except Exception:
        # A missing, full or unsafe store must not change a shell's outcome.
        return


def _cargo_layout(cwd: str, *, require_markers: bool) -> tuple[list[os.stat_result], os.stat_result | None]:
    # Inspect only the fixed Cargo path, never the contents of a build tree.
    with file_guard.suppress(), ExitStack() as stack:
        def directory(name: str, parent: int | None = None) -> int:
            fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            stack.callback(os.close, fd)
            return fd

        def marker(parent: int, name: str) -> os.stat_result:
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                raise PermissionError("unsafe Cargo marker")
            return info

        root = directory(cwd)
        pinned = [os.fstat(root), marker(root, "Cargo.toml")]
        try:
            target = directory("target", root)
            pinned.append(os.fstat(target))
            debug = directory("debug", target)
            pinned.append(os.fstat(debug))
            cache = os.stat("incremental", dir_fd=debug, follow_symlinks=False)
        except FileNotFoundError:
            return pinned, None
        if require_markers:
            marker(target, "CACHEDIR.TAG")
            marker(debug, ".cargo-lock")
        return pinned, cache


def watch_cargo(cwd: str, env: dict[str, str], command: str) -> Callable[[], None] | None:
    """Observe a missing default Cargo cache before launch; only a new identity is a candidate."""
    if (
        not env.get("RLM_SESSION_ID") or "/pa-sandboxes/" in cwd or not os.path.isabs(cwd)
        or "CARGO_TARGET_DIR" in env or "CARGO_TARGET_DIR" in command or "--target-dir" in command
    ):
        return None
    try:
        # One metadata probe in the common non-Cargo case.
        if not stat.S_ISREG(os.stat(os.path.join(cwd, "Cargo.toml"), follow_symlinks=False).st_mode):
            return None
        agent, session = _session()
        before, existing = _cargo_layout(cwd, require_markers=False)
        if existing is not None:
            return None
    except Exception:
        return None

    def finished() -> None:
        # The worker can finish in a different cell, cwd or session. Use the launch snapshot.
        with suppress(Exception):
            after, cache = _cargo_layout(cwd, require_markers=True)
            if cache is None or not stat.S_ISDIR(cache.st_mode):
                return
            project, info = _project(cwd)
            if (
                str(project) != cwd or not os.path.samestat(info, after[0])
                or not all(os.path.samestat(old, new) for old, new in zip(before, after))
                or any(entry.st_dev != info.st_dev or entry.st_uid != os.geteuid() for entry in (*after, cache))
            ):
                return
            _record_project(agent, session, project, info, cache=cache)

    return finished


def _discard(fd: int, device: int, *, remove: bool) -> None:
    # Start from the original data descriptor, not a path that could have been swapped.
    with os.scandir(fd) as entries:
        for entry in entries:
            name = entry.name.casefold().rstrip("~")
            while name.endswith((".bak", ".old")):
                name = name[:-4].rstrip("~")
            if (
                not name.isprintable() or name in _PROTECTED or name.endswith(_KEY_SUFFIXES)
                or name.startswith((".env", "credentials", "secrets", "signing-key", "private-key"))
            ):
                raise PermissionError("protected entry in cleanup scratch")
            info = entry.stat(follow_symlinks=False)
            if info.st_dev != device or info.st_uid != os.geteuid():
                raise PermissionError("foreign entry in cleanup scratch")
            if stat.S_ISDIR(info.st_mode):
                child = os.open(entry.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                try:
                    _check_directory_entry(fd, entry.name, child, info)
                    _discard(child, device, remove=remove)
                    if remove:
                        _check_directory_entry(fd, entry.name, child, info)
                        os.rmdir(entry.name, dir_fd=fd)
                finally:
                    os.close(child)
            elif stat.S_ISREG(info.st_mode):
                # Build systems use hardlinks; unlink this name, never write the file.
                if remove:
                    os.unlink(entry.name, dir_fd=fd)
            else:
                raise PermissionError("symlink or special entry in cleanup scratch")


def _check_directory_entry(parent: int, name: str, fd: int, info: os.stat_result) -> None:
    entry = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if not os.path.samestat(info, entry) or not os.path.samestat(info, os.fstat(fd)):
        raise PermissionError("replaced directory in cleanup scratch")


@contextmanager
def scratch(label: str, *, on_exit: Literal["release", "remove"] = "release") -> Iterator[Path]:
    """Yield a NEW private directory for exclusively disposable outputs in a saved session.

    This context must be the sole owner; never allow untrusted concurrent writers.
    Wait for all writers before leaving the block. Normal exit renames the directory
    to ``sealed`` for native cleanup, or discards it with ``on_exit="remove"``. Exceptions
    leave the receipt active. No existing path can be adopted as scratch. Immediate
    discard refuses symlinks, special files, foreign devices and protected names.
    """
    agent, session = _session()
    _plain(label, "label", 80)
    if on_exit not in ("release", "remove"):
        raise ValueError("on_exit must be 'release' or 'remove'")
    project, _ = _project(Path.cwd())
    identity = secrets.token_hex(16)
    with ExitStack() as stack:
        with file_guard.suppress():
            path, dirs = _registry(stack, agent, "owned", identity, "data")
            owner, data = dirs[path.parent], dirs[path]
            info = os.fstat(data)
            record = {
                "version": 1, "id": identity, "session": session, "project": str(project),
                "label": label, "state": "active", "device": info.st_dev, "inode": info.st_ino,
            }
            active = _publish(stack, owner, "owner.json", record)

        yield path

        with file_guard.suppress():
            for directory, fd in dirs.items():
                _check_directory(directory, fd, dirs.get(directory.parent))
            with os.scandir(owner) as siblings:
                if any(entry.name not in {"owner.json", "data"} for entry in siblings):
                    raise PermissionError("unexpected entries beside cleanup scratch")
            _check_record(owner, "owner.json", *active)
            if on_exit == "release":
                def move(source: str, target: str) -> None:
                    _check_directory(path.parent, owner, dirs[path.parent.parent])
                    _check_record(owner, "owner.json", *active)
                    _check_directory_entry(owner, source, data, info)
                    # POSIX rename can replace an empty directory. Check both
                    # directions in this context's private, single-owner store.
                    with suppress(FileNotFoundError):
                        os.stat(target, dir_fd=owner, follow_symlinks=False)
                        raise FileExistsError(f"cleanup scratch already has {target}")
                    os.rename(source, target, src_dir_fd=owner, dst_dir_fd=owner)

                # Finish the fallible write before moving data. If the final
                # replace fails, restore only the original, still-active scratch.
                with _stage(stack, owner, {**record, "state": "released"}) as (tmp, fd, payload):
                    move("data", "sealed")
                    try:
                        _check_directory_entry(owner, "sealed", data, info)
                        _check_record(owner, tmp, fd, payload)
                        _check_record(owner, "owner.json", *active)
                        os.replace(tmp, "owner.json", src_dir_fd=owner, dst_dir_fd=owner)
                    except BaseException:
                        move("sealed", "data")
                        raise
                # Wake-up only: the sealed owner, not this marker, authorizes cleanup.
                with suppress(OSError):
                    _publish(stack, dirs[path.parents[2]], "ready", {"version": 1})
            else:
                # Preflight the whole tree before deleting any sibling, then
                # repeat the same checks while removing, without retaining a manifest.
                for remove in (False, True):
                    _discard(data, info.st_dev, remove=remove)
                    _check_directory(path.parent, owner, dirs[path.parent.parent])
                    _check_directory(path, data, owner)
                    _check_record(owner, "owner.json", *active)
                os.rmdir("data", dir_fd=owner)
                os.unlink("owner.json", dir_fd=owner)
                os.rmdir(identity, dir_fd=dirs[path.parent.parent])
