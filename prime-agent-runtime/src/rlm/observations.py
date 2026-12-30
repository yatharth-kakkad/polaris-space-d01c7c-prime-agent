"""Bounded POSIX discovery hints, never ownership or authority to delete a path."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shlex
import sys
import time
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path

from . import cleanup, file_guard

if os.name == "posix":
    import fcntl

_KINDS = {"project", "output", "temporary", "sandbox", "worktree", "release", "target"}
_STATES = {"running", "finished", "retained", "interrupted"}
_MAX_COMMAND = 16 * 1024
_MAX_WORDS = 512
_MAX_ROOTS = 16
_OUTPUTS = ("target", "release", "build", "dist", "out", ".next")
_TOOLS = {
    "cargo", "rustc", "make", "cmake", "ninja", "meson", "gradle", "gradlew", "xcodebuild",
    "npm", "yarn", "pnpm", "bun", "go", "dotnet", "pytest", "maturin", "uv", "swift",
}
_OUTPUT_FLAGS = {
    "--target-dir", "--out-dir", "--outDir", "--outdir", "--output-dir", "--outputDir",
    "--build-dir", "--buildDir", "--dist-dir", "--distDir", "--destdir",
}
_TARGETS = ("CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR")
_INTERESTING = re.compile(
    r"\b(?:cd|pushd|popd|worktree|build|target|release|dist|out|next|CARGO_TARGET_DIR|CARGO_BUILD_TARGET_DIR|"
    + "|".join(_TOOLS) + r")\b|--(?:out|build|target|dist|dest)"
)
_BUILD_REF = re.compile(r"\$(?:PRIME_BUILD_OUT(?![a-zA-Z0-9_])|\{PRIME_BUILD_OUT\})")
_CHANGE_DIR = re.compile(r"\b(?:cd|pushd|popd)\b")


def _directory(path: Path) -> tuple[Path, os.stat_result]:
    """Pin an existing directory without traversing a redirected output component."""
    if (
        path.anchor != "/" or not path.name or len(path.parts) > 64 or ".." in path.parts
        or not str(path).isprintable() or len(str(path).encode()) > 4096
    ):
        raise ValueError("not a plain absolute directory")
    # Darwin's system aliases sit above the per-user temp roots.
    if sys.platform == "darwin" and len(path.parts) > 2 and path.parts[1] in {"var", "tmp"}:
        if Path("/", path.parts[1]).resolve(strict=True) == Path("/private", path.parts[1]):
            path = Path("/private", *path.parts[1:])
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
    fd = os.open("/", flags)
    try:
        for name in path.parts[1:]:
            parent, fd = fd, os.open(name, flags, dir_fd=fd)
            os.close(parent)
        return path, os.fstat(fd)
    finally:
        os.close(fd)


@dataclass
class Job:
    agent: Path
    session: str
    project: Path
    job_id: str
    pid: int
    process_start: str | None
    roots: dict[Path, str]
    started_at: int = 0
    report_cwd: bool = False
    _writer: os.stat_result | None = None

    def announce(self) -> None:
        # The per-session destination record can be superseded. A *different*
        # shell finishing first must never erase this job's veto. Keep one
        # job-specific intent until the real watcher, not the foreground rc.
        with suppress(Exception), file_guard.suppress(), ExitStack() as stack:
            folder, dirs = cleanup._registry(stack, self.agent, "writers", version="v2")
            targets = [str(path) for path in self.roots if path.is_absolute()]
            fd, _ = cleanup._publish(stack, dirs[folder], f"{self.job_id}.json", {
                "version": 2, "jobId": self.job_id, "pid": self.pid, "processStart": self.process_start,
                "paths": targets or [str(self.project)],
            })
            self._writer = os.fstat(fd)

    def publish(self, state: str, *, cwd: str | None = None) -> None:
        self._publish(state, cwd)
        if state != "running" and self._writer is not None:
            with suppress(Exception), file_guard.suppress(), ExitStack() as stack:
                folder, dirs = cleanup._registry(stack, self.agent, "writers", version="v2")
                name = f"{self.job_id}.json"
                now = os.stat(name, dir_fd=dirs[folder], follow_symlinks=False)
                cleanup._private_file(now)
                if os.path.samestat(now, self._writer) and now.st_ctime_ns == self._writer.st_ctime_ns:
                    os.unlink(name, dir_fd=dirs[folder])

    def _publish(self, state: str, cwd: str | None) -> None:
        # Keep probes (including missing output directories) out of the registry lock.
        # Neither a vanished root nor a full, unsafe or busy store can fail a shell.
        with suppress(Exception), file_guard.suppress(), ExitStack() as stack:
            entries = {}
            for path, kind in self.roots.items():
                # Only an unresolved final cd gets the physical shell cwd. Never
                # re-interpret a rejected literal (e.g. a symlink) as its target.
                if not path.is_absolute():
                    if not cwd:
                        continue
                    path = Path(os.path.normpath(Path(cwd) / path))
                with suppress(OSError, ValueError):
                    canonical, info = _directory(path)
                    entries[canonical] = (kind, info)
            if not entries:
                return
            folder, dirs = cleanup._registry(stack, self.agent, "observed", version="v2")
            parent = dirs[folder]
            # Parallel cell flushes can collide even for unrelated roots.
            # Retry briefly, but never let a wedged peer stall a shell.
            until = time.monotonic() + 0.008
            while True:
                try:
                    fcntl.flock(parent, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= until:
                        return
                    time.sleep(0.00025)
            for path, (kind, info) in entries.items():
                name = hashlib.sha256(f"{self.session}\0{path}".encode()).hexdigest() + ".json"
                with suppress(Exception), ExitStack() as files:
                    # Serialize compare-and-replace with other kernels and daemon writers.
                    # A late completion must not mark a newer launch as finished.
                    if state != "running":
                        with suppress(FileNotFoundError):
                            old = os.stat(name, dir_fd=parent, follow_symlinks=False)
                            cleanup._private_file(old)
                            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
                            files.callback(os.close, fd)
                            if not os.path.samestat(old, os.fstat(fd)):
                                continue
                            prior = json.loads(os.pread(fd, old.st_size, 0))
                            if prior["jobId"] != self.job_id:
                                if prior["state"] == "running" or prior["updatedAt"] >= self.started_at:
                                    continue
                            elif (prior["device"], prior["inode"]) != (info.st_dev, info.st_ino):
                                continue
                    cleanup._publish(files, parent, name, {
                        "version": 2, "jobId": self.job_id, "session": self.session,
                        "project": str(self.project), "path": str(path), "kind": kind, "state": state,
                        "device": info.st_dev, "inode": info.st_ino, "pid": self.pid,
                        "processStart": self.process_start, "updatedAt": time.time_ns() // 1_000_000,
                    })


def record(path: Path, *, project: Path, kind: str, state: str, job_id: str | None = None) -> None:
    """Best-effort observation of an existing root; no path is adopted or removed."""
    if os.name != "posix" or not os.environ.get("RLM_SESSION_ID"):
        return
    with suppress(Exception), file_guard.suppress():
        if kind not in _KINDS or state not in _STATES:
            return
        if job_id is not None and not re.fullmatch(r"[a-f0-9]{32}", job_id):
            return
        agent, session = cleanup._session()
        project, _ = _directory(project)
        pid = os.getpid()
        Job(
            agent, session, project, job_id or secrets.token_hex(16),
            pid, cleanup._kernel_start(pid), {path: kind},
            started_at=0 if job_id else time.time_ns() // 1_000_000,
        ).publish(state)


def uses_build_output(command: str) -> bool:
    """Recognize an explicit shell expansion, not a comment, escaped dollar or quoted example."""
    if "PRIME_BUILD_OUT" not in command:
        return False
    quote = ""
    i = 0
    while i < len(command):
        c = command[i]
        if c == quote:
            quote = ""
        elif c == "\\" and quote != "'":
            i += 1
        elif not quote and c in "'\"":
            quote = c
        elif not quote and (not i or command[i - 1] in " \t\n;|&("):
            if c == "#":
                i = command.find("\n", i)
                if i < 0:
                    return False
            elif command.startswith("PRIME_BUILD_OUT=", i):
                return False
        if c == "$" and quote != "'" and _BUILD_REF.match(command, i):
            return True
        i += 1
    return False


def _literal(cwd: Path | None, word: str) -> Path | None:
    if not re.fullmatch(r"[\w./+@:= -]{1,4096}", word) or word.startswith("-"):
        return None
    return Path(os.path.normpath((cwd or Path(".")) / word))


def cargo_cwd(cwd: str, command: str, env: dict[str, str]) -> str | None:
    """Keep legacy launch eligibility separate from untrusted discovery hints."""
    if not env.get("RLM_SESSION_ID") or len(command) > _MAX_COMMAND:
        return None
    if any(k in env or k in command for k in _TARGETS) or "PRIME_BUILD_OUT" in command:
        return None
    if any(flag in command for flag in _OUTPUT_FLAGS) or "--release" in command:
        return None
    if not _CHANGE_DIR.search(command):
        return cwd
    # Require a literal leading cd to an existing physical directory. The caller
    # also requires the shell's physical completion cwd to match before enrolling.
    if (
        any(env.get(k) for k in ("CDPATH", "BASH_ENV", "ENV", "BASH_FUNC_cd%%"))
        or any(k in command for k in ("--config", "--manifest-path", "--profile", " -r"))
        or any(c in command for c in "$`|(){}\\")
    ):
        return None
    match = re.match(
        r'''\s*cd[ \t]+(?:--[ \t]+)?([\w./+@:-]+|"[\w./+@: -]+"|'[\w./+@: -]+')[ \t]*(?:&&|;|\n)\s*'''
        r"cargo\s+(?:build|test|check|run)\b",
        command,
    )
    if match and not _CHANGE_DIR.search(command, match.end()):
        with suppress(Exception), file_guard.suppress():
            path = Path(os.path.normpath(Path(cwd) / match[1].strip("'\"")))
            return str(_directory(path)[0])
    return None


def start(
    cwd: str, command: str, env: dict[str, str], job_id: str, *,
    pid: int | None = None, process_start: str | None = None,
) -> Job | None:
    """Observe bounded literal build hints before opening the launch gate. Never run shell input."""
    if not env.get("RLM_SESSION_ID") or len(command) > _MAX_COMMAND or "<<" in command:
        return None
    supplied = "PRIME_BUILD_OUT" in env and uses_build_output(command)
    if not supplied and not _INTERESTING.search(command):
        return None
    with suppress(Exception), file_guard.suppress():
        agent, session = cleanup._session()
        project, _ = _directory(Path(cwd))
        current: Path | None = project
        parents: list[Path | None] = []
        roots: dict[Path, str] = {}
        targets = {k: env[k] for k in _TARGETS if k in env}
        lexer = shlex.shlex(command + ";", posix=True, punctuation_chars=";&|()\n")
        lexer.whitespace = " \t\r"
        lexer.whitespace_split = True
        words: list[str] = []
        report_cwd = False
        for index, token in enumerate(lexer):
            if index >= _MAX_WORDS or len(roots) >= _MAX_ROOTS:
                break
            if not token or not all(c in ";&|()\n" for c in token):
                words.append(token)
                continue
            if words and words[0] in ("cd", "pushd", "popd"):
                report_cwd = True
                # Only the last unknown working directory can be resolved.
                if current is None:
                    roots = {p: kind for p, kind in roots.items() if p.is_absolute()}
                if words[0] == "popd":
                    current = parents.pop() if parents else None
                else:
                    if words[0] == "pushd":
                        parents.append(current)
                    current = _literal(current, words[-1]) if len(words) > 1 else None
                    if current is not None and not current.is_absolute():
                        current = None
            elif words:
                tool = os.path.basename(words[0])
                writes = tool in {"mkdir", "touch", "mv", "cp", "install"} or any(">" in w for w in words)
                build = tool in _TOOLS or "build" in tool or ("build" in words and tool not in {"echo", "printf"})
                known_output = report_cwd or any(part in word for part in _OUTPUTS for word in words)
                useful = (build and not {"--version", "--help"}.intersection(words)) or (writes and known_output)
                for i, word in enumerate(words):
                    option, sep, value = word.partition("=")
                    if option in _OUTPUT_FLAGS:
                        if not sep and i + 1 < len(words):
                            value = words[i + 1]
                    elif not (sep and option in _TARGETS):
                        continue
                    elif tool == "export" or len(words) == 1:
                        targets[option] = value
                    useful = True
                    if path := _literal(current, value):
                        roots[path] = "target" if option == "--target-dir" or option in _TARGETS else "output"
                    if len(roots) >= _MAX_ROOTS:
                        break
                if tool == "git" and words[1:3] == ["worktree", "add"]:
                    args = iter(words[3:])
                    for arg in args:
                        if arg in {"-b", "-B", "--reason"}:
                            next(args, None)
                        elif not arg.startswith("-"):
                            if path := _literal(current, arg):
                                roots[path] = "worktree"
                            break
                for key, value in targets.items():
                    if (useful or key in command) and (path := _literal(current, value)):
                        roots[path] = "target"
                        useful = True
                if supplied and (path := _literal(current, env["PRIME_BUILD_OUT"])):
                    roots[path] = "output"
                if useful:
                    roots.setdefault(current or Path("."), "project")
                    if current is None:
                        roots.setdefault(project, "project")
            words = []
            for op in token:
                if op == "(":
                    parents.append(current)
                elif op == ")" and parents:
                    current = parents.pop()
        if not roots:
            return None
        if pid is None:
            pid = os.getpid()
            process_start = cleanup._kernel_start(pid)
        job = Job(
            agent, session, project, job_id, pid, process_start, roots,
            started_at=time.time_ns() // 1_000_000, report_cwd=report_cwd,
        )
        job.announce()
        # Fixed names only. The native inventory owns cache marker checks.
        for root, kind in list(roots.items()):
            if kind == "project":
                for name in _OUTPUTS:
                    roots.setdefault(root / name, name if name in {"release", "target"} else "output")
                roots.setdefault(root / "target/release", "release")
            elif kind == "target":
                roots.setdefault(root / "release", "release")
        job.publish("running")
        return job
    return None
