"""Verification contracts and opt-in clean-room challenges (``rlm.verify``).

``expect`` declares a durable obligation. ``run`` executes the registered
probe, or accepts the same probe again after a kernel restart. The host stores
the probe identity and watches, not executable Python. ``record`` reports
failures only. ``status`` reads host-checked watches; ``waive`` records a reason.

``challenge`` starts a bounded independent review only when explicitly called.
A review is not a passing execution receipt.
"""

from __future__ import annotations

import asyncio
import gc
import dis
import hashlib
import inspect
import json
import os
import re
import traceback
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import Context, ContextVar
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path, PosixPath, WindowsPath
from types import CodeType, FunctionType
from typing import Any


@dataclass
class _Probe:
    run_id: str
    pending: set[str] = field(default_factory=set)
    observed: set[str] = field(default_factory=set)
    failed: bool = False
    launched: int = 0
    activity_id: str | None = None
    cwd: str | None = None


# Child tasks inherit the same tracker. It stays truthy even before the first
# command, so bash waits for exits and query/map cannot supply a verdict.
_in_probe: ContextVar[_Probe | None] = ContextVar("rlm_in_probe", default=None)


def _track_shell(activity_id: str, exit_code: int | None) -> None:
    probe = _in_probe.get()
    if probe is None:
        return
    if exit_code is None:
        probe.pending.add(activity_id)
        probe.launched += 1
        probe.activity_id = activity_id
    else:
        if activity_id not in probe.pending and activity_id not in probe.observed:
            probe.failed = True  # A pre-existing handle cannot certify this run.
        probe.pending.discard(activity_id)
        probe.observed.add(activity_id)
        if exit_code != 0:
            probe.failed = True


CheckFn = Callable[[], bool | None | Awaitable[bool | None]]

# The host owns the active contract (existence, watches, probeHash).
# Python caches only local executables keyed by obligation id and probeHash.
_LOCAL_PROBES: dict[str, dict[str, str | CheckFn]] = {}


def _cache_probe(key: str, probe_hash: str | None, check: str | CheckFn | None) -> None:
    if check is not None and probe_hash:
        _LOCAL_PROBES.setdefault(key, {})[probe_hash] = check


async def _contract(key: str, scope: str | None) -> tuple[list[str], str | None]:
    """Read the active, non-waived obligation contract from the host."""
    from . import host_request

    state = await host_request("verify_get", {})
    for item in state.get("obligations", ()):
        if item.get("id") == key and item.get("status") != "waived":
            if scope is not None and item.get("scope") != scope:
                raise ValueError(f"Verification scope mismatch for {key!r}; use the declared scope.")
            return list(item.get("watchFiles", [])), item.get("probeHash")
    raise ValueError(f"No active verification obligation {key!r}.")


def _obligation_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string.")
    return name.strip()


def _normalize_watch(watch: str | Sequence[str] | None) -> list[str]:
    if watch is None:
        return []
    if isinstance(watch, str):
        items = [watch]
    elif isinstance(watch, Sequence):
        items = list(watch)
    else:
        raise TypeError("watch must be a file path string or sequence of path strings.")
    out: list[str] = []
    for item in items:
        if not isinstance(item, str):
            raise TypeError("watch entries must be path strings.")
        if not item.strip() or not Path(item).parts:
            raise ValueError("A watch must name a file, not a blank path or the current directory.")
        # Let the host normalize its own paths. Stripping './' from './/file'
        # would turn a relative watch into an absolute one.
        if item not in out:
            out.append(item)
    return out


def _probe_value(value: Any) -> Any:
    """Canonical local hash input. Never inspect or serialize arbitrary object state."""
    kind = type(value)
    if value is None or kind in (bool, int, str):
        return value
    if value is Ellipsis:
        return ("ellipsis",)
    if kind is bytes:
        return ("bytes", value.hex())
    if kind in (float, complex):
        return (kind.__name__, value.real.hex(), value.imag.hex())
    if kind in (PosixPath, WindowsPath):
        return (kind.__name__, str(value))
    if kind in (tuple, list):
        return (kind.__name__, [_probe_value(item) for item in value])
    if kind is dict:
        return ("dict", [(_probe_value(k), _probe_value(v)) for k, v in value.items()])
    if kind is frozenset:
        return ("frozenset", sorted(map(_probe_value, value), key=json.dumps))
    if kind is CodeType:
        # Source lines can contain several lambdas or disappear from the REPL
        # cache. Bind executable code, including nested functions, not locations.
        return ("code", _probe_value((
            value.co_qualname, value.co_argcount, value.co_posonlyargcount,
            value.co_kwonlyargcount, value.co_flags, value.co_code, value.co_consts,
            value.co_names, value.co_varnames, value.co_freevars, value.co_cellvars,
            value.co_exceptiontable,
        )))
    if kind is FunctionType:
        return ("function", _probe_value((
            value.__module__, value.__qualname__, value.__code__, value.__defaults__,
            value.__kwdefaults__, tuple(cell.cell_contents for cell in value.__closure__ or ()),
        )))
    if kind is partial:
        return ("partial", _probe_value((value.func, value.args, value.keywords)))
    raise TypeError("Cannot lock opaque checks or captures. Use a Python function with plain data or paths.")


def _hash_probe(check: str | CheckFn) -> str:
    if isinstance(check, str):
        from .bash import _with_prefix

        if not check.strip():
            raise ValueError("A shell check cannot be empty.")
        # Match the command actually launched. Old whitespace-folded locks
        # cannot safely identify quoted spaces or command boundaries.
        command = _with_prefix(_wrap_shell_command(check)).encode("utf-8", "surrogatepass")
        return "cmd:" + hashlib.sha256(command).hexdigest()
    if callable(check):
        try:
            payload = json.dumps(_probe_value(check), separators=(",", ":"))
        except RecursionError as exc:
            raise TypeError("Cannot lock a recursive verification check.") from exc
        return "py:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()
    raise TypeError("check must be a shell command string or a zero-argument callable.")


def _wrap_shell_command(cmd: str) -> str:
    """Fail a named POSIX probe on a failed step or pipeline, not just the final echo."""
    if os.name == "nt":
        return cmd
    return f"set -eo pipefail\n{cmd}"


async def expect(
    name: str,
    statement: str,
    *,
    check: str | CheckFn | None = None,
    watch: str | Sequence[str] | None = None,
    scope: str = "real",
    run_now: bool = False,
) -> dict[str, Any]:
    """Declare an immutable verification obligation before editing or finalizing.

    Once declared, the obligation's statement and probe hash cannot be silently
    replaced. Use `waive(name, reason=...)` to retire an outdated expectation.
    Python functions lock their code, defaults, partial arguments and closed-over
    data at launch, not module globals. Use plain data or paths rather than opaque
    objects. Changing captured data prevents a later run under the same lock.
    """
    from . import host_request

    key = _obligation_name(name)
    if not isinstance(statement, str) or not statement.strip():
        raise ValueError("statement must be a non-empty string.")
    if run_now and check is None:
        raise ValueError("run_now=True requires check to be provided.")
    watch_files = _normalize_watch(watch)
    probe_hash = _hash_probe(check) if check is not None else None
    payload: dict[str, Any] = {
        "id": key,
        "statement": statement.strip(),
        "scope": scope,
        "watchFiles": watch_files,
        "cwd": os.getcwd(),
    }
    if probe_hash is not None:
        payload["probeHash"] = probe_hash
    state = await host_request("verify_declare", payload)
    _cache_probe(key, probe_hash, check)
    if run_now:
        return await run(key, scope=scope)
    return state


async def run(
    name: str,
    check: str | CheckFn | None = None,
    *,
    scope: str | None = None,
) -> dict[str, Any]:
    """Run the registered command or callable against the active host contract.

    Generate model inputs separately. A callable may return a boolean, or return
    None after a direct assertion, a local raise-on-failure check or a completed shell.
    A delegated assertion returning None is not enough; return the predicate's
    boolean result from the callback instead. Assertions removed by Python's
    optimization do not count. This structural check cannot prove an assertion
    ran or was meaningful.
    A callable must await its child tasks and finish every command successfully.
    """
    from . import bash as rlm_bash
    from . import file_guard, host_request

    key = _obligation_name(name)
    watch_files, locked = await _contract(key, scope)
    if not locked:
        raise ValueError(f"No probe locked for {key!r}; register one with expect(..., check=...).")
    active_check = _LOCAL_PROBES.get(key, {}).get(locked) if check is None else check
    if active_check is None:
        raise ValueError(f"No check registered in this kernel for obligation '{key}'; pass check=...")
    if _hash_probe(active_check) != locked:
        raise ValueError(f"Probe hash mismatch for {key!r}; run the exact registered check or declare a new obligation.")

    identity = {"id": key, "probeHash": locked}
    if scope is not None:
        identity["scope"] = scope
    file_guard.flush_activity()
    launch_cwd = os.getcwd()
    start = await host_request("verify_begin", {**identity, "watchFiles": watch_files, "cwd": launch_cwd})
    run_id = start.get("runId")
    if not isinstance(run_id, str) or not run_id:
        raise RuntimeError("Verification could not start without a host run ID.")

    # A check may run entirely in Python, with no shell launch. This is
    # discovery only: neither the verdict nor its watches authorize deletion.
    from .cleanup import note_project
    note_project(launch_cwd)
    probe = _Probe(run_id, cwd=launch_cwd)
    # Default to failure so cancellation propagates without leaving a successful receipt.
    shell = isinstance(active_check, str)
    outcome: dict[str, Any] = {"exitCode": None} if shell else {"returned": False}
    observation = "Probe interrupted."
    had_traceback = True
    token = _in_probe.set(probe)
    try:
        if os.getcwd() != launch_cwd or _hash_probe(active_check) != locked:
            raise RuntimeError("The check or working directory changed before launch.")
        if shell:
            res = await rlm_bash(_wrap_shell_command(active_check))
            if probe.launched != 1 or probe.pending:
                raise RuntimeError("Expected one completed shell command for this probe.")
            tail = res.output.strip()[-200:]
            observation = f"exit {res.exit_code}{(': ' + tail) if tail else ''}"
            outcome["exitCode"] = res.exit_code
        else:
            owner = asyncio.current_task()
            cancellations = owner.cancelling() if owner is not None else 0
            result = active_check()
            if inspect.isawaitable(result):
                result = await result
            # A callback can suppress CancelledError during cleanup. Do not
            # certify a still-cancelled run before the next suspension point.
            if owner is not None and owner.cancelling() > cancellations:
                raise asyncio.CancelledError
            if result is not None and not isinstance(result, bool):
                raise TypeError("Verification requires a boolean or a local assertion, not a model response or other data.")
            if result is None and not probe.launched:
                # A partial forwards to its function; other wrappers may not.
                fn = active_check
                while isinstance(fn, partial):
                    fn = fn.func
                # CPython emits a raise for an assert as well as explicit
                # exception checks. A missing predicate is not a passing result.
                if not any(op.opname == "RAISE_VARARGS" and op.arg for op in dis.get_instructions(fn)):
                    raise TypeError(
                        "A None check needs a local assertion, a raise on failure, or a completed shell. "
                        "Return a boolean for delegated checks; Python -O removes asserts."
                    )
            # A child can be suspended before its first bash() call. Check its
            # inherited marker, not unrelated concurrent tasks on the REPL loop.
            for task in asyncio.all_tasks() - {owner}:
                if hasattr(task, "get_context"):
                    contexts = (task.get_context(),)
                else:
                    # CPython 3.11 stores the context as a direct task referent.
                    contexts = (c for c in gc.get_referents(task) if isinstance(c, Context))
                if any(context.get(_in_probe) is probe for context in contexts):
                    raise RuntimeError("Verification must await all child tasks before returning.")
            outcome["returned"] = result is not False
            observation = "ok" if outcome["returned"] else "check returned False"
        if os.getcwd() != launch_cwd:
            raise RuntimeError("The working directory changed during the check.")
        had_traceback = False
    except Exception as exc:
        observation = traceback.format_exception_only(type(exc), exc)[-1].strip()[:220]
    finally:
        _in_probe.reset(token)
        file_guard.flush_activity()
        shell_failed = probe.failed or bool(probe.pending)
        if shell:
            outcome["activityId"] = probe.activity_id if probe.launched == 1 else None
            shell_failed = shell_failed or outcome["exitCode"] != 0
        else:
            from . import repl

            if shell_failed and outcome["returned"]:
                observation = "A shell command failed or did not finish during the check."
            if repl.is_active() and (cell_id := repl.current_cell_id()):
                repl._send({
                    "event": "verify_exit", "id": cell_id,
                    "data": {**identity, **outcome, "runId": run_id,
                             "hadTraceback": had_traceback, "shellFailed": shell_failed},
                })
        state = await host_request("verify_complete", {
            **identity, **outcome, "runId": run_id, "observation": observation,
            "hadTraceback": had_traceback, "shellFailed": shell_failed,
        })

    # Cache only a probe the host accepted.
    _cache_probe(key, locked, active_check)
    return state


async def record(
    name: str,
    *,
    passed: bool,
    observation: str = "",
    scope: str | None = None,
    had_traceback: bool = False,
) -> dict[str, Any]:
    """Report an external failure. Only run() can supply a positive result."""
    from . import host_request

    if not isinstance(passed, bool):
        raise TypeError("passed must be True or False.")
    if passed:
        raise ValueError("Manual reports cannot pass a check; use await rlm.verify.run(name).")
    key = _obligation_name(name)
    await _contract(key, scope)
    payload: dict[str, Any] = {
        "id": key, "passed": False, "observation": str(observation or ""),
        "hadTraceback": bool(had_traceback),
    }
    if scope is not None:
        payload["scope"] = scope
    return await host_request("verify_record", payload)


async def waive(name: str, reason: str) -> dict[str, Any]:
    """Explicitly waive an obligation with an audited reason (cannot silently delete/weaken)."""
    from . import host_request

    key = _obligation_name(name)
    state = await host_request("verify_waive", {"id": key, "reason": reason.strip()})
    item = next((o for o in state.get("obligations", ()) if o.get("id") == key), None)
    if item and item.get("probeHash"):
        entries = _LOCAL_PROBES.get(key)
        if entries is not None:
            entries.pop(item["probeHash"], None)
            if not entries:
                _LOCAL_PROBES.pop(key, None)
    else:
        _LOCAL_PROBES.pop(key, None)
    return state


async def invalidate(*paths: str) -> dict[str, Any]:
    """Mark any passing obligations watching `paths` as stale."""
    from . import host_request

    return await host_request("verify_invalidate", {"paths": _normalize_watch(list(paths))})


async def status() -> dict[str, Any]:
    """Read the host's verification state without resolving watches in a child's cwd."""
    from . import host_request

    return await host_request("verify_get", {})


async def clear() -> dict[str, Any]:
    """Clear all verification obligations when starting a fresh unrelated task."""
    from . import host_request

    state = await host_request("verify_clear", {})
    _LOCAL_PROBES.clear()
    return state


_ChallengeArtifacts = (
    str | os.PathLike[str] | Sequence[str | os.PathLike[str]] | Mapping[str, Any] | None
)
_ARTIFACT_LABELS = {
    "artifact", "artifacts", "code", "diff", "file", "files", "implementation",
    "patch", "path", "paths", "source", "stderr", "stdout", "test_file",
}
_CONTRACT_LABELS = {
    "assumption", "assumptions", "base_assumptions", "edge_case_plan", "edge_cases",
    "invariant", "invariants", "plan", "planned_edge_cases", "planned_tests",
    "proposed_assumptions", "proposed_invariants", "proposed_test_plan", "proposed_tests",
    "test_cases", "test_plan", "tests",
}
_OUTPUT_LABELS = {"output", "outputs", "result", "results"}


def _normalize_label(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_")


def _looks_like_path(value: Any) -> bool:
    if isinstance(value, os.PathLike):
        return True
    if not isinstance(value, str):
        return False
    text = value.strip()
    if not text or "\n" in text or "\r" in text:
        return False
    if text.startswith(("/", "./", "../", "~/")) or re.match(r"^[A-Za-z]:[/\\]", text):
        return True
    if re.fullmatch(r"[A-Za-z0-9_.@~+\\/:-]+", text) and (
        "/" in text
        or "\\" in text
        or re.search(r"\.[A-Za-z][A-Za-z0-9_]{0,15}$", text)
        or text in {"Makefile", "Dockerfile"}
    ):
        return True
    try:
        return len(text) <= 1024 and Path(text).is_file()
    except (OSError, ValueError):
        return False


def _looks_like_artifact(value: Any) -> bool:
    """Infer from recognizable paths, diffs, code, or labeled artifact data."""
    if isinstance(value, os.PathLike):
        return True
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return False
        if re.search(
            r"(?m)^(?:diff --git |Index: |--- (?:a/|/dev/null)|"
            r"\+\+\+ (?:b/|/dev/null)|@@(?:\s|$))",
            text,
        ) or re.search(r"(?im)^[ \t]*(?:stdout|stderr)[ \t]*:", text):
            return True
        heading = re.search(
            r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:proposed[ _-]+)?"
            r"(?:assumptions?|invariants?|test[ _-]+plan|planned[ _-]+tests?|edge[ _-]+cases?)"
            r"[ \t]*(?::|$)",
            text,
        )
        markers = [
            re.search(
                r"(?m)^(?:[+-]\s*(?:return|def|class|fn|let|assert)\b|"
                r"(?:-[^\n]*\n)+\+(?!\+\+)|(?:\+[^\n]*\n)+-(?!--)|"
                r"```(?:(?:diff|patch|python|py|rust|rs|javascript|js|typescript|ts)\b|[ \t]*(?:\n|$)))",
                text,
            ),
            re.search(
                r"(?m)^\s*(?:(?:async\s+)?def\s+\w+\s*\(|class\s+\w+|"
                r"(?:pub\s+)?(?:async\s+)?fn\s+\w+|impl(?:<[^>]+>)?\s+\w+|"
                r"function\s+\w+|(?:from\s+\S+\s+import|import\s+)|"
                r"(?:return|raise)\s+|(?:let|const|var)\s+\w+\s*=|"
                r"(?:print|println!|console\.log)\s*\(|"
                r"Traceback \(most recent call last\):|FAILED\s+\S+)",
                text,
            ),
            re.search(r"(?im)^[ \t]*(?:output|result)[ \t]*:", text),
        ]
        first_marker = min((match.start() for match in markers if match), default=None)
        if heading and (first_marker is None or heading.start() < first_marker):
            return False
        if first_marker is not None:
            return True
        return _looks_like_path(text)
    if isinstance(value, Mapping):
        labels = {_normalize_label(key) for key in value}
        if labels & _ARTIFACT_LABELS:
            return True
        if any(
            _looks_like_path(key)
            for key in value
            if _normalize_label(key) not in _CONTRACT_LABELS
        ):
            return True
        for key, item in value.items():
            if _normalize_label(key) in _CONTRACT_LABELS:
                if isinstance(item, os.PathLike) or (
                    isinstance(item, str)
                    and (_looks_like_path(item) or "diff --git " in item)
                ):
                    return True
            elif _looks_like_artifact(item):
                return True
        if labels & _CONTRACT_LABELS:
            return False
        if labels & _OUTPUT_LABELS:
            return True
        return any(
            _looks_like_artifact(key) or _looks_like_artifact(item)
            for key, item in value.items()
        )
    if isinstance(value, Sequence):
        return any(_looks_like_artifact(item) for item in value)
    return False


def _has_artifact_target(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, os.PathLike):
        raw = os.fspath(value)
        return isinstance(raw, str) and bool(raw.strip())
    if isinstance(value, (bytes, bytearray, bool, int, float)):
        return False
    if isinstance(value, Mapping):
        generic_labels = _ARTIFACT_LABELS | _CONTRACT_LABELS | _OUTPUT_LABELS
        return any(
            (_normalize_label(key) not in generic_labels and _looks_like_path(key))
            or _has_artifact_target(item)
            for key, item in value.items()
        )
    if isinstance(value, Sequence):
        return any(_has_artifact_target(item) for item in value)
    return value is not None


def _format_artifacts_block(artifacts: _ChallengeArtifacts) -> str:
    if artifacts is None:
        return "_None supplied._"
    if isinstance(artifacts, os.PathLike):
        return f"- {os.fspath(artifacts)}"
    if isinstance(artifacts, str):
        return f"- {artifacts}"
    if isinstance(artifacts, (bytes, bytearray)):
        raise TypeError("artifacts must be None, a string or path, a sequence, or a mapping.")
    if isinstance(artifacts, Mapping):
        parts: list[str] = []
        for label, content in artifacts.items():
            if isinstance(content, os.PathLike):
                content = str(os.fspath(content))
            elif not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False, indent=2, default=str)
            parts.append(f"### {label}\n```\n{content}\n```")
        return "\n\n".join(parts)
    if isinstance(artifacts, Sequence):
        return "\n".join(
            f"- {os.fspath(item) if isinstance(item, os.PathLike) else item}"
            for item in artifacts
        )
    raise TypeError("artifacts must be None, a string or path, a sequence, or a mapping.")


def _challenge_mode(mode: str, artifacts: _ChallengeArtifacts, verify_cmd: str | None) -> str:
    if mode not in ("auto", "contract", "artifact"):
        raise ValueError("mode must be 'auto', 'contract', or 'artifact'.")
    if verify_cmd is not None:
        if not isinstance(verify_cmd, str) or not verify_cmd.strip():
            raise ValueError("verify_cmd must be a non-empty executable command.")
        if mode == "contract":
            raise ValueError("verify_cmd requires an artifact challenge.")
        mode = "artifact"
    if mode == "artifact" and not _has_artifact_target(artifacts):
        raise ValueError("artifact mode requires a non-empty artifact or path.")
    if mode == "auto":
        return "artifact" if _looks_like_artifact(artifacts) and _has_artifact_target(artifacts) else "contract"
    return mode


def build_clean_room_prompt(
    spec: str,
    artifacts: _ChallengeArtifacts = None,
    *,
    focus: str | None = None,
    mode: str = "auto",
    verify_cmd: str | None = None,
) -> str:
    """Build an early contract or late artifact review without the author's reasoning.

    Auto mode uses input-shape heuristics; choose an explicit mode when ambiguous.
    Artifact mode needs a non-empty target. Supply the raw spec and a concise
    contract or artifact, not chain-of-thought.
    """
    selected_mode = _challenge_mode(mode, artifacts, verify_cmd)
    sections = [
        "You are a blind, independent clean-room verifier.",
        "Start ONLY with the specification, supplied material, and focus below. "
        "Do not consult the parent's messages, shared board, or reasoning.",
        "",
        "## Specification",
        spec.strip(),
    ]
    if selected_mode == "contract":
        sections.extend(
            [
                "",
                "## Proposed Assumptions and Test Plan",
                _format_artifacts_block(artifacts),
                "",
                "## Contract Challenge",
                "Do not inspect repository files or an implementation; "
                "independent small calculations are fine.",
                "Find unstated or ambiguous mathematical, API, and library conventions, "
                "and missing degenerate, boundary, or adversarial input shapes.",
                "Give concrete falsifying test cases and spec-derived expected results "
                "to lock into rlm.verify.expect before implementation. "
                "Do not report missing planned tests as counterexamples with observed 'not run'; "
                "list these proposals under unverified_claims instead.",
            ]
        )
    else:
        sections.extend(
            [
                "",
                "## Candidate Artifacts",
                _format_artifacts_block(artifacts),
                "",
                "## Artifact Challenge",
                "Inspect the supplied artifact or diff, reading file paths, and find concrete failing "
                "inputs or tests against the actual code. Inspect relevant sibling methods, callers, "
                "and state invariants for missed paths.",
                "Check existing tests for circular or weak assertions; "
                "derive an independent oracle from the specification, not from the implementation.",
                "You MUST execute checks against the actual candidate. Record exact commands in "
                "checks_run and concrete input, expected and observed values from each failing run. "
                'Never use "observed": "not run" as a counterexample. If execution is blocked, report '
                "'unverified' and explain the blocker in unverified_claims.",
            ]
        )
        if verify_cmd is not None:
            sections.extend(["Caller-supplied acceptance check (exit 0 means pass):", verify_cmd])
    if focus and focus.strip():
        sections.extend(["", "## Narrow Focus", focus.strip()])
    sections.extend(
        [
            "",
            "## Single-Shot Protocol (Strict)",
            "1. Read-only: do NOT edit or modify repository files.",
            "2. Verify each oracle against the specification; "
            "do not invent requirements or give vague style commentary.",
            "3. If interpretations diverge because a convention is unspecified, "
            "report verdict 'ambiguous' and the exact gap rather than guessing.",
            "4. Choose verdict 'falsified', 'ambiguous', 'unverified', or 'held' and output ONLY one "
            "JSON object; finish immediately, without debate:",
            '   `{"verdict": "...", "counterexamples": [{"input": "...", '
            '"expected": "...", "observed": "..."}], "ambiguities": ["..."], '
            '"checks_run": ["..."], "unverified_claims": []}`',
        ]
    )
    return "\n".join(sections)


def _unexecuted(value: Any) -> bool:
    # Zero and False are concrete observations, not missing data.
    if not isinstance(value, str):
        return value is None or value == [] or value == {}
    return not value.strip() or re.match(
        r"(?:not[ _-]+(?:run|executed|tested)|untested|n/a|none)(?:\W|$)",
        value.strip(), re.IGNORECASE,
    ) is not None


def parse_challenge_verdict(text: str | None) -> dict[str, Any]:
    """Separate concrete observations from unexecuted suggestions in a child reply."""
    raw = (text or "").strip()
    result: dict[str, Any] = {
        "verdict": "unknown", "counterexamples": [], "unverified_claims": [],
        "ambiguities": [], "checks_run": [], "raw_reply": raw,
    }
    candidates = [m.group(1) for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)]
    start, end = raw.find("{"), raw.rfind("}")
    if 0 <= start < end:
        candidates.append(raw[start:end + 1])
    for snippet in candidates:
        try:
            parsed = json.loads(snippet)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict) or "verdict" not in parsed:
            continue
        verdict = str(parsed["verdict"]).strip().lower()
        if verdict in {"falsified", "ambiguous", "held", "unverified"}:
            result["verdict"] = verdict
        for key in ("ambiguities", "checks_run", "unverified_claims"):
            if isinstance(parsed.get(key), list):
                result[key] = parsed[key]
        examples = parsed.get("counterexamples") or []
        for item in examples if isinstance(examples, list) else [examples]:
            observed = item.get("observed") if isinstance(item, dict) else None
            result["unverified_claims" if _unexecuted(observed) else "counterexamples"].append(item)
        if result["verdict"] == "falsified" and not result["counterexamples"]:
            result["verdict"] = "unverified"
        break
    return result


async def challenge(
    spec: str,
    artifacts: _ChallengeArtifacts = None,
    *,
    focus: str | None = None,
    obligation: str | None = None,
    mode: str = "auto",
    verify_cmd: str | None = None,
    name: str | None = None,
    thinking: str | None = None,
    cwd: str | None = None,
    wait: bool = True,
    timeout_ms: int = 180_000,
    override_limit: bool = False,
) -> dict[str, Any]:
    """Spawn a single-shot, blind clean-room challenger to hunt for concrete counterexamples.

    Use `mode="contract"` before implementing to challenge assumptions and planned
    tests, or `mode="artifact"` to challenge a candidate implementation. `"auto"`
    infers from the supplied material; set the mode explicitly if it is ambiguous.
    Pass only the raw spec and concise plan or artifacts, not chain-of-thought.

    Supply an acceptance ``verify_cmd`` to check an artifact in ``cwd`` after
    settlement. A passing check cannot support a falsification. No command
    quoted by a child is implicitly executed.

    Strictly bounded per obligation and per session on the host to prevent runaway
    agent-to-agent loops. Parent always adjudicates any returned counterexample locally.
    """
    from . import _is_complete_title, _validate_subagent_name, collect, host_request, spawn

    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("spec must be a non-empty string.")

    if verify_cmd is not None and not wait:
        raise ValueError("verify_cmd requires wait=True for runtime adjudication.")
    selected_mode = _challenge_mode(mode, artifacts, verify_cmd)
    prompt = build_clean_room_prompt(
        spec, artifacts, focus=focus, mode=selected_mode, verify_cmd=verify_cmd,
    )
    if name and name.strip():
        _validate_subagent_name(name, operation="rlm.verify.challenge")
    begin_payload: dict[str, Any] = {"overrideLimit": bool(override_limit)}
    if obligation is not None and obligation.strip():
        begin_payload["obligationId"] = obligation.strip()
    ledger = await host_request("verify_challenge_begin", begin_payload)
    run_num = int(ledger.get("challengeRuns", 1)) if isinstance(ledger, dict) else 1

    label = "-".join((obligation or "").split())[:24] or "check"
    # Clipping an obligation can split a balanced group or quote.
    if not _is_complete_title(f"verify-{label}-{run_num}"):
        label = re.sub(r"[^\w-]+", "-", obligation or "").strip("-")[:24].rstrip("-") or "check"
    child_name = (name or "").strip() or f"verify-{label}-{run_num}"
    handle = await spawn(prompt, name=child_name, thinking=thinking, cwd=cwd)
    if not wait:
        return {
            "status": "running",
            "settled": False,
            "handle": handle,
            "name": handle.name,
            "rlm_child_id": handle.rlm_child_id,
            "model": handle.model,
            "challenge_runs": run_num,
        }

    results = await collect([handle], timeout_ms=timeout_ms)
    row = results[0] if results else None
    reply_text = getattr(row, "answer_text", None) or getattr(row, "answer_preview", None)
    parsed = parse_challenge_verdict(reply_text)
    if parsed["verdict"] == "unknown":
        try:
            from . import inbox as rlm_inbox

            inbox_msgs = await rlm_inbox.read(sender=handle.name)
            for msg in reversed(inbox_msgs):
                candidate = parse_challenge_verdict(getattr(msg, "text", None))
                if candidate["verdict"] != "unknown":
                    parsed = candidate
                    break
        except Exception:  # noqa: BLE001 - inbox unavailable in daemonless/inline runs
            pass
    parsed["handle"] = handle
    parsed["name"] = handle.name
    parsed["status"] = getattr(row, "status", "unknown")
    parsed["settled"] = bool(getattr(row, "settled", False))
    parsed["challenge_runs"] = run_num
    if selected_mode == "artifact":
        # Only run the caller's command. A child reply is untrusted text, not shell input.
        if verify_cmd is not None:
            code = None
            if parsed["settled"]:
                from .sandbox import _run_check

                receipt = await _run_check(cwd or os.getcwd(), verify_cmd)
                parsed["verification"] = receipt
                code = receipt["exit_code"]
            # Passing, killed, timed-out and unavailable checks are not failing repros.
            if code is None or code <= 0 or code in (124, 126, 127):
                parsed["unverified_claims"].extend(parsed["counterexamples"])
                parsed["counterexamples"] = []
                if parsed["verdict"] == "falsified":
                    parsed["verdict"] = "unverified"
            if code != 0 and parsed["verdict"] == "held":
                parsed["verdict"] = "unverified"
        if parsed["verdict"] in {"held", "ambiguous"} and not any(
            not _unexecuted(check) for check in parsed["checks_run"]
        ):
            parsed["verdict"] = "unverified"
    return parsed


class _RLMVerifyNamespace:
    """Namespace bound at `rlm.verify`."""

    expect = staticmethod(expect)
    run = staticmethod(run)
    record = staticmethod(record)
    waive = staticmethod(waive)
    invalidate = staticmethod(invalidate)
    status = staticmethod(status)
    clear = staticmethod(clear)
    challenge = staticmethod(challenge)
    build_clean_room_prompt = staticmethod(build_clean_room_prompt)
    parse_challenge_verdict = staticmethod(parse_challenge_verdict)


verify = _RLMVerifyNamespace()
