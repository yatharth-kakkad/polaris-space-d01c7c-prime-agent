"""Private receipts for new disposable build outputs and discovery-only project hints."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager, suppress
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from . import file_guard

if os.name == "posix":
    import fcntl

__all__ = ["scratch", "tag"]

_MAX_RECORD = 16 * 1024
_MAX_ENTRIES = 150_000
_MAX_DEPTH = 64
_MAX_LINKS = 32
_MARKERS = (".git", "Cargo.toml", "pyproject.toml", "package.json", "go.mod", "CMakeLists.txt")
_noted: deque[tuple[Path, str, str, int, int]] = deque(maxlen=128)
_lease_lock = threading.Lock()
_leases: dict[int, Path | None] = {}
_PROTECTED = {
    ".git", ".gitmodules", ".gitconfig", ".git-credentials", "head", "packed-refs", ".ssh",
    ".gnupg", ".aws", ".azure", ".kube", ".docker", ".netrc", ".npmrc", ".pypirc", "auth.json",
    "models.json", "authorized_keys", "keystore.properties", "key.properties", "local.properties",
    ".prime", ".hg", ".svn", "sessions", "session-artifacts", "histories", "history", ".history",
    ".bash_history", ".zsh_history", "keystores",
}
_EXTENSIONS = {
    "git", "env", "key", "pem", "p8", "p12", "pfx", "jks", "keystore", "kdbx", "keychain",
    "keychain-db", "gpg", "asc", "ppk", "mobileprovision", "provisionprofile",
}
_WORDS = {
    "credential", "credentials", "secret", "secrets", "password", "passwords", "token", "tokens",
    "signing", "privatekey", "signingkey",
}


@lru_cache(maxsize=1)
def _kernel_start(pid: int) -> str | None:
    # The shell module also imports this module. Cache its process probe per kernel PID.
    from .bash import _process_start_id

    return _process_start_id(pid)


@contextmanager
def writer_fds(data: Path | None = None) -> Iterator[tuple[int, ...]]:
    """Pin user scopes and this launch's private job through POSIX Popen(pass_fds=...)."""
    with ExitStack() as fds:
        copies = []
        with _lease_lock:
            if data is not None and data not in _leases.values():
                raise RuntimeError("managed shell scratch is no longer active")
            for fd, job in _leases.items():
                if job is None or job == data:
                    # Reserve single-digit shell redirections, including status and output.
                    duplicate = fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, 10)
                    fds.callback(os.close, duplicate)
                    copies.append(duplicate)
        yield tuple(copies)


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
    entry = os.stat(path if parent is None else path.name, dir_fd=parent, follow_symlinks=False)
    safe = info.st_uid == os.geteuid() and os.path.samestat(info, entry)
    if parent is None:
        safe = safe and not (info.st_mode & 0o022) and path.resolve(strict=True) == path
    else:
        safe = safe and stat.S_IMODE(info.st_mode) == 0o700
    if not safe:
        raise PermissionError(f"unsafe or replaced cleanup directory: {path}")


def _registry_dir(
    stack: ExitStack, path: Path, parent: int | None, *, create: Literal["shared", "fresh"] | None = None
) -> int:
    name = path if parent is None else path.name
    if create is not None:
        try:
            os.mkdir(name, 0o700, dir_fd=parent)
        except FileExistsError:
            if create == "fresh":
                raise
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    stack.callback(os.close, fd)
    _check_directory(path, fd, parent)
    return fd


def _registry(
    stack: ExitStack, agent: Path, section: str, *fresh: str, version: Literal["v1", "v2"] = "v1"
) -> tuple[Path, dict[Path, int]]:
    # Resolve system aliases above the agent dir, never links inside the store.
    path = agent.parent.resolve(strict=True) / agent.name
    dirs = {path: _registry_dir(stack, path, parent=None)}
    for part in ("build-outputs", version, section, *fresh):
        parent = dirs[path]
        path /= part
        dirs[path] = _registry_dir(stack, path, parent, create="fresh" if part in fresh else "shared")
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
    agent: Path, session: str, path: Path, info: os.stat_result, *,
    generated: tuple[os.stat_result, str] | None = None,
) -> None:
    name = hashlib.sha256(str(path).encode()).hexdigest() + ".json"
    record = {
        "version": 1, "session": session, "project": str(path),
        "device": info.st_dev, "inode": info.st_ino,
    }
    with file_guard.suppress(), ExitStack() as stack:
        if generated is None:
            folder, dirs = _registry(stack, agent, "projects")
        else:
            # An older guard cannot honor writer intents. It may discover the
            # project via v1, but must not receive a new removal capability.
            cache, job_id = generated
            record.update(version=2, jobId=job_id, updatedAt=time.time_ns() // 1_000_000,
                          cacheDevice=cache.st_dev, cacheInode=cache.st_ino)
            folder, dirs = _registry(stack, agent, "generated", version="v2")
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


def watch_cargo(cwd: str, env: dict[str, str], command: str, job_id: str) -> Callable[[], None] | None:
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
            _record_project(agent, session, project, info, generated=(cache, job_id))

    return finished


class _Blocked(PermissionError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(f"cleanup scratch blocked: {reason}")


def _busy_ids(data: int) -> set[tuple[int, int]]:
    """Independent identity check for immediate cleanup on the desktop OS.

    A detached helper may have closed its inherited lease but kept an output
    open. Request no file names, retain no output, and require our own anchor
    to be present so a restricted or partial response never means idle.
    """
    if sys.platform != "darwin":
        return set()
    import selectors
    import subprocess

    deadline = time.monotonic() + 4
    limit = 8 * 1024 * 1024
    ids = set()
    anchor = os.fstat(data)
    device = pid = descriptor = None
    seen = False
    command = ["/usr/sbin/lsof", "-nP", "-F0fDi", "-a", "-u", str(os.geteuid())]
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, env={}) as child:
        assert child.stdout and child.stderr
        try:
            result = bytearray()
            with selectors.DefaultSelector() as sel:
                sel.register(child.stdout, selectors.EVENT_READ)
                sel.register(child.stderr, selectors.EVENT_READ)
                while sel.get_map():
                    if not (events := sel.select(max(0, deadline - time.monotonic()))):
                        raise _Blocked("unknown_activity")
                    for key, _ in events:
                        chunk = os.read(key.fd, 65536)
                        if not chunk:
                            sel.unregister(key.fd)
                        elif key.fileobj is child.stderr or len(result) + len(chunk) > limit:
                            raise _Blocked("unknown_activity")
                        else:
                            result.extend(chunk)
            if child.wait(timeout=max(0, deadline - time.monotonic())) != 0:
                raise _Blocked("unknown_activity")
        except BaseException:
            child.kill()
            raise
    for field in result.split(b"\0"):
        field = field.removeprefix(b"\n")
        if field.startswith(b"p"):
            pid, descriptor, device = int(field[1:]), None, None
        elif field.startswith(b"f"):
            descriptor, device = field[1:], None
        elif field.startswith(b"D0x"):
            device = int(field[1:], 16)
        elif field.startswith(b"i") and device is not None:
            ident = (device, int(field[1:]))
            if pid == os.getpid() and descriptor == str(data).encode() and ident == (anchor.st_dev, anchor.st_ino):
                seen = True
            else:
                ids.add(ident)
    if not seen:
        raise _Blocked("unknown_activity")
    return ids


@dataclass(slots=True)
class _Removal:
    aliases: dict[int, int]
    unlinked: int = 0


@dataclass(slots=True)
class _Entry:
    """A bounded, no-follow manifest for immediate disposal of a newly owned v2 tree."""

    info: os.stat_result
    children: dict[str, _Entry] | None = None
    link: str | None = None

    def check(self, now: os.stat_result, *, aliases_removed: int = 0) -> None:
        # A successful unlink of another name for this inode changes ctime and nlink.
        pin = self.info
        if (
            not os.path.samestat(pin, now) or pin.st_mode != now.st_mode
            or pin.st_uid != now.st_uid or pin.st_gid != now.st_gid
            or pin.st_nlink - aliases_removed != now.st_nlink
            or pin.st_size != now.st_size or pin.st_blocks != now.st_blocks
            or pin.st_mtime_ns != now.st_mtime_ns
            or (not aliases_removed and pin.st_ctime_ns != now.st_ctime_ns)
        ):
            raise _Blocked("identity_changed")

    def scan(self, fd: int, remaining: int, depth: int = 0) -> int:
        self.check(os.fstat(fd))
        self.children = {}
        with os.scandir(fd) as entries:
            for entry in entries:
                if remaining == 0 or depth >= _MAX_DEPTH:
                    raise _Blocked("tree_limit")
                if entry.name in self.children:
                    raise _Blocked("identity_changed")
                remaining -= 1
                name = entry.name.casefold().rstrip(" .~")
                while name.endswith((".bak", ".old")):
                    name = name[:-4].rstrip(" .~")
                if (
                    not name or not name.isprintable() or name in _PROTECTED
                    or name.startswith((
                        ".env", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", "credentials", "secrets", "signing-key",
                    ))
                    or "private_key" in name or "private-key" in name
                    or _EXTENSIONS.intersection(name.split(".")[1:])
                    or _WORDS.intersection(re.split(r"[._-]", name))
                ):
                    raise _Blocked("protected_entry")
                info = entry.stat(follow_symlinks=False)
                if info.st_dev != self.info.st_dev or info.st_uid != os.geteuid() or not info.st_nlink:
                    raise _Blocked("unsafe_entry")
                child = self.children[entry.name] = _Entry(info)
                if stat.S_ISDIR(info.st_mode):
                    if info.st_mode & 0o022:
                        raise _Blocked("unsafe_entry")
                    directory = os.open(entry.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                    try:
                        remaining = child.scan(directory, remaining, depth + 1)
                    finally:
                        os.close(directory)
                    child.check(os.stat(entry.name, dir_fd=fd, follow_symlinks=False))
                elif stat.S_ISLNK(info.st_mode):
                    target = os.readlink(entry.name, dir_fd=fd)
                    if (
                        info.st_nlink != 1 or info.st_size > 4096 or info.st_size != len(os.fsencode(target))
                        or not target.isprintable() or any(p in ("", ".", "..") for p in target.split("/"))
                    ):
                        raise _Blocked("unsafe_link")
                    child.link = target
                elif not stat.S_ISREG(info.st_mode):
                    raise _Blocked("unsafe_entry")
        self.check(os.fstat(fd))

        # With no parent components, all possible targets are already in this subtree.
        # Resolve chains against exact manifest names only. Never open a link target.
        for name, child in self.children.items():
            if child.link is None:
                continue
            here, pending, hops = self, deque([name]), 0
            while pending:
                part = pending.popleft()
                if here.children is None or part not in here.children:
                    raise _Blocked("unsafe_link")
                target = here.children[part]
                if target.link is None:
                    here = target
                else:
                    hops += 1
                    if hops > _MAX_LINKS:
                        raise _Blocked("unsafe_link")
                    pending.extendleft(reversed(target.link.split("/")))
        return remaining

    def verify(self, fd: int, busy: set[tuple[int, int]], *, remove: _Removal | None = None) -> None:
        """Verify the complete manifest, then repeat with unlinking enabled."""
        self.check(os.fstat(fd))
        assert self.children is not None
        with os.scandir(fd) as entries:
            if any(entry.name not in self.children for entry in entries):
                raise _Blocked("identity_changed")
        if (self.info.st_dev, self.info.st_ino) in busy:
            raise _Blocked("writer_busy")
        for name, child in self.children.items():
            info = child.info
            if (info.st_dev, info.st_ino) in busy:
                raise _Blocked("writer_busy")
            aliases = remove.aliases.get(info.st_ino, 0) if remove else 0
            child.check(os.stat(name, dir_fd=fd, follow_symlinks=False), aliases_removed=aliases)
            if child.children is not None:
                directory = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                try:
                    child.verify(directory, busy, remove=remove)
                    if remove is not None:
                        _check_directory_entry(fd, name, directory, info)
                        os.rmdir(name, dir_fd=fd)
                finally:
                    os.close(directory)
            else:
                if child.link is not None and os.readlink(name, dir_fd=fd) != child.link:
                    raise _Blocked("identity_changed")
                if remove is not None:
                    os.unlink(name, dir_fd=fd)
                    if info.st_nlink > 1:
                        remove.aliases[info.st_ino] = aliases + 1
                    elif stat.S_ISREG(info.st_mode):
                        remove.unlinked += min(info.st_size, info.st_blocks * 512)
        if remove is None:
            self.check(os.fstat(fd))


def _check_directory_entry(parent: int, name: str, fd: int, info: os.stat_result) -> None:
    entry = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if not os.path.samestat(info, entry) or not os.path.samestat(info, os.fstat(fd)):
        raise PermissionError("replaced directory in cleanup scratch")


def scratch(label: str, *, on_exit: Literal["release", "remove"] = "release") -> AbstractContextManager[Path]:
    """Yield a NEW private directory for exclusively disposable outputs in a saved session.

    Wait for every writer before leaving; do not allow untrusted concurrent writers.
    On success, seal for native cleanup or discard immediately with ``on_exit="remove"``.
    Immediate disposal accepts only safe relative links within the pinned tree, as leaves.
    Errors and outstanding writer leases hold the directory for review. No existing path
    can be adopted as scratch.
    """
    return _scratch(label, on_exit=on_exit, scope="user")


@contextmanager
def _scratch(
    label: str, *, scope: Literal["user", "job"], on_exit: Literal["release", "remove"] = "release"
) -> Iterator[Path]:
    agent, session = _session()
    _plain(label, "label", 80)
    if on_exit not in ("release", "remove"):
        raise ValueError("on_exit must be 'release' or 'remove'")
    project, _ = _project(Path.cwd())
    identity = secrets.token_hex(16)
    event = None
    try:
        with ExitStack() as stack, ExitStack() as lease:
            with file_guard.suppress():
                path, dirs = _registry(stack, agent, "owned", identity, "data", version="v2")
                store = path.parents[2]
                store_info = os.fstat(dirs[store])
                owner, data = dirs[path.parent], dirs[path]
                info = os.fstat(data)
                flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
                shared = os.open(".", flags, dir_fd=owner)
                lease.callback(os.close, shared)
                fcntl.flock(shared, fcntl.LOCK_SH | fcntl.LOCK_NB)
                created, pid = time.time_ns() // 1_000_000, os.getpid()
                record = {
                    "version": 2, "id": identity, "session": session, "project": str(project),
                    "label": label, "state": "active", "device": info.st_dev, "inode": info.st_ino,
                    "createdAt": created, "updatedAt": created, "pid": pid,
                    "processStart": _kernel_start(pid), "reason": None,
                }
                active = _publish(stack, owner, "owner.json", record)
                event = {
                    "version": 2, "jobId": identity, "createdAt": created, "unlinkedBytes": 0,
                    "action": "blocked", "reason": "body_exception",
                }

            def check(source: str, staged: str | None = None) -> None:
                for directory, fd in dirs.items():
                    current = path.with_name(source) if directory == path else directory
                    _check_directory(current, fd, dirs.get(current.parent))
                _check_directory_entry(owner, source, data, info)
                with os.scandir(owner) as siblings:
                    if any(entry.name not in {"owner.json", source, staged} for entry in siblings):
                        raise _Blocked("identity_changed")
                _check_record(owner, "owner.json", *active)

            def move(source: str, target: str, staged: str) -> None:
                check(source, staged)
                # POSIX rename can replace an empty directory. Check both directions.
                with suppress(FileNotFoundError):
                    os.stat(target, dir_fd=owner, follow_symlinks=False)
                    raise FileExistsError(f"cleanup scratch already has {target}")
                os.rename(source, target, src_dir_fd=owner, dst_dir_fd=owner)

            def transition(state: Literal["released", "blocked"], reason: str | None = None) -> None:
                check("data")
                update = {
                    **record, "state": state, "reason": reason,
                    "updatedAt": max(created, time.time_ns() // 1_000_000),
                }
                # Finish the fallible write before moving data. Never replace an
                # untrusted owner or roll back anything but our own pinned directory.
                with _stage(stack, owner, update) as (tmp, fd, payload):
                    if state == "released":
                        move("data", "sealed", tmp)
                    try:
                        check("sealed" if state == "released" else "data", tmp)
                        _check_record(owner, tmp, fd, payload)
                        os.replace(tmp, "owner.json", src_dir_fd=owner, dst_dir_fd=owner)
                    except BaseException:
                        if state == "released":
                            move("sealed", "data", tmp)
                        raise

            try:
                with _lease_lock:
                    _leases[shared] = path if scope == "job" else None
                try:
                    yield path
                finally:
                    with _lease_lock:
                        del _leases[shared]
                    # Close, never unlock or upgrade: descendants may share this description.
                    lease.close()

                event["reason"] = "finalization_failed"
                with file_guard.suppress():
                    exclusive = os.open(".", flags, dir_fd=owner)
                    stack.callback(os.close, exclusive)
                    try:
                        fcntl.flock(exclusive, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as exc:
                        raise _Blocked("writer_busy") from exc
                    if on_exit == "release":
                        transition("released")
                        event["action"] = "released"
                    else:
                        check("data")
                        tree = _Entry(os.fstat(data))
                        tree.scan(data, _MAX_ENTRIES - 1)
                        busy = _busy_ids(data)
                        tree.verify(data, busy)
                        check("data")
                        removed = _Removal({})
                        try:
                            tree.verify(data, busy, remove=removed)
                        finally:
                            event["unlinkedBytes"] = removed.unlinked
                        check("data")
                        os.rmdir("data", dir_fd=owner)
                        _check_record(owner, "owner.json", *active)
                        os.unlink("owner.json", dir_fd=owner)
                        _check_directory(path.parent, owner, dirs[path.parent.parent])
                        os.rmdir(identity, dir_fd=dirs[path.parent.parent])
                        event["action"] = "removed"
                    event["reason"] = None
            except BaseException as exc:
                if event["reason"] != "body_exception":
                    if isinstance(exc, _Blocked):
                        event["reason"] = exc.reason
                    elif isinstance(exc, (PermissionError, FileNotFoundError)):
                        event["reason"] = "identity_changed"
                # A hold grants no deletion rights, even if a shared lease survives.
                # On a full store an unchanged active receipt loses its lease instead.
                with file_guard.suppress(), suppress(OSError):
                    transition("blocked", event["reason"])
                raise
    finally:
        # All owned descriptors must be closed before waking the native guard.
        # Neither this compact event nor the wake-up marker is cleanup authority.
        if event is not None:
            event["at"] = max(created, time.time_ns() // 1_000_000)
            with file_guard.suppress(), suppress(OSError), ExitStack() as notes:
                root = None
                for folder in (store.parent.parent, store.parent, store):
                    root = _registry_dir(notes, folder, root)
                if os.path.samestat(store_info, os.fstat(root)):
                    with suppress(OSError), ExitStack() as events:
                        history = _registry_dir(events, store / "lifecycle", root, create="shared")
                        _publish(events, history, f"{identity}.json", event)
                    if event["action"] == "released":
                        _publish(notes, root, "ready", {"version": 2})
