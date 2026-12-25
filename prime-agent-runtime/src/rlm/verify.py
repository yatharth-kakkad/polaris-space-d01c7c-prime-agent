"""Native durable verification obligations and clean-room challenge API (`rlm.verify`).

Backed by the Prime Agent host's `verify_*` host requests, which persist
tamper-evident obligation ledgers (`session_verification_state`) durably across
compaction and broadcast `verification_changed` daemon events.

Two composable primitives:
1. Immutable acceptance contracts (`expect`, `run`, `record`, `waive`, `status`):
   lock requirements and probes before editing, catch silent test weakening,
   separate real-runtime checks from mocks, and invalidate passing checks when
   watched files change.
2. Single-shot blind clean-room challenge (`challenge`):
   spawns a fresh child given the raw spec and either a proposed test contract
   or candidate artifact(s), without the author's reasoning, to find concrete
   counterexamples or spec ambiguities. Challenges are bounded per
   obligation/session so agents never get stuck in ping-pong loops.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import traceback
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .query import _in_probe

CheckFn = Callable[[], bool | None | Awaitable[bool | None]]

# Session-local probe registry: obligation_id -> (check_callable_or_cmd, watch_files, probe_hash)
_LOCAL_PROBES: dict[str, tuple[Any, list[str], str]] = {}
# Session-local watch paths for obligations declared without an inline check
_LOCAL_WATCH: dict[str, list[str]] = {}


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
        norm = item.strip().replace("\\", "/")
        if norm.startswith("./"):
            norm = norm[2:]
        if norm and norm not in out:
            out.append(norm)
    return out


def _hash_probe(check: str | CheckFn) -> str:
    h = hashlib.sha256()
    if isinstance(check, str):
        normalized = " ".join(check.strip().split())
        h.update(b"cmd:")
        h.update(normalized.encode("utf-8"))
        return f"cmd:{h.hexdigest()[:16]}"
    if callable(check):
        h.update(b"py:")
        try:
            src = inspect.getsource(check).strip()
            h.update(src.encode("utf-8"))
        except (OSError, TypeError):
            code = getattr(check, "__code__", None)
            if code is not None:
                h.update(code.co_code)
                h.update(repr(code.co_consts).encode("utf-8"))
                h.update(repr(code.co_names).encode("utf-8"))
            else:
                h.update(repr(check).encode("utf-8"))
        return f"py:{h.hexdigest()[:16]}"
    raise TypeError("check must be a shell command string or a zero-argument callable.")


def _digest_files(watch_files: Sequence[str]) -> str | None:
    if not watch_files:
        return None
    h = hashlib.sha256()
    for rel in sorted(watch_files):
        p = Path(rel)
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        try:
            with p.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").digest()
            h.update(b"F:")
            h.update(digest)
        except OSError:
            h.update(b"M")
        h.update(b"\n")
    return f"files:{h.hexdigest()[:16]}"


def _wrap_shell_command(cmd: str) -> str:
    """Enable pipefail on POSIX shells so pipelines cannot mask a failed upstream command."""
    if os.name == "nt":
        return cmd
    return f"set -o pipefail\n{cmd}"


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
    """
    from . import host_request

    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string.")
    if not isinstance(statement, str) or not statement.strip():
        raise ValueError("statement must be a non-empty string.")
    watch_files = _normalize_watch(watch)
    probe_hash = _hash_probe(check) if check is not None else None
    payload: dict[str, Any] = {
        "id": name.strip(),
        "statement": statement.strip(),
        "scope": scope,
        "watchFiles": watch_files,
    }
    if probe_hash is not None:
        payload["probeHash"] = probe_hash
    state = await host_request("verify_declare", payload)
    key = name.strip()
    if check is not None and probe_hash is not None:
        _LOCAL_PROBES[key] = (check, watch_files, probe_hash)
    if watch_files:
        _LOCAL_WATCH[key] = watch_files
    if run_now:
        if check is None:
            raise ValueError("run_now=True requires check to be provided.")
        return await run(key, scope=scope)
    return state


async def run(
    name: str,
    check: str | CheckFn | None = None,
    *,
    scope: str | None = None,
) -> dict[str, Any]:
    """Run a locked shell command or local callable returning bool or raising on failure.

    Generate model inputs separately. A callable may return None after assertions.
    """
    from . import bash as rlm_bash
    from . import host_request

    key = name.strip() if isinstance(name, str) else ""
    if not key:
        raise ValueError("name must be a non-empty string.")

    stored = _LOCAL_PROBES.get(key)
    watch_files = list(stored[1]) if stored is not None else list(_LOCAL_WATCH.get(key, []))
    if check is None:
        if stored is None:
            raise ValueError(
                f"No check registered in this kernel for obligation '{key}'; pass check=..."
            )
        active_check = stored[0]
        probe_hash = stored[2]
    else:
        active_check = check
        probe_hash = _hash_probe(check)

    before = _digest_files(watch_files)
    passed = False
    had_traceback = False
    observation = ""

    if isinstance(active_check, str):
        wrapped = _wrap_shell_command(active_check)
        res = await rlm_bash(wrapped)
        exit_code = getattr(res, "exit_code", None)
        output = str(getattr(res, "output", "") or "").strip()
        tail = output[-200:] if len(output) > 200 else output
        if exit_code is None:
            passed = False
            observation = f"command still running / timed out: {tail}"
        elif exit_code == 0:
            passed = True
            observation = f"exit 0{(': ' + tail) if tail else ''}"
        else:
            passed = False
            observation = f"exit {exit_code}{(': ' + tail) if tail else ''}"
    elif callable(active_check):
        token = _in_probe.set(True)
        try:
            result = active_check()
            if inspect.isawaitable(result):
                result = await result
            if result is not None and not isinstance(result, bool):
                raise TypeError("Verification requires a boolean or a local assertion, not a model response or other data.")
            passed = result is not False
            observation = "ok" if passed else "check returned False"
        except Exception as exc:
            passed = False
            had_traceback = True
            tb_last = traceback.format_exception_only(type(exc), exc)[-1].strip()
            observation = tb_last[:220]
        finally:
            _in_probe.reset(token)
    else:
        raise TypeError("check must be a shell command string or a zero-argument callable.")

    digest = _digest_files(watch_files)
    if passed and before != digest:
        passed = False
        observation = "Watched files changed during the check; rerun on the final revision."
    payload: dict[str, Any] = {
        "id": key,
        "passed": passed,
        "hadTraceback": had_traceback,
        "probeHash": probe_hash,
        "observation": observation,
    }
    if scope is not None:
        payload["scope"] = scope
    if digest is not None:
        payload["artifactDigest"] = digest

    state = await host_request("verify_record", payload)
    # Keep local probe cache in sync once host accepted the probe hash.
    if key not in _LOCAL_PROBES:
        _LOCAL_PROBES[key] = (active_check, watch_files, probe_hash)
    return state


async def record(
    name: str,
    *,
    passed: bool,
    observation: str = "",
    scope: str | None = None,
    had_traceback: bool = False,
) -> dict[str, Any]:
    """Record a verification outcome observed from an external tool (e.g. Lean, pytest, cargo)."""
    from . import host_request

    if not isinstance(passed, bool):
        raise TypeError("passed must be True or False.")
    key = name.strip() if isinstance(name, str) else ""
    if not key:
        raise ValueError("name must be a non-empty string.")
    watch_files = _LOCAL_WATCH.get(key) or (
        _LOCAL_PROBES[key][1] if key in _LOCAL_PROBES else []
    )
    digest = _digest_files(watch_files)
    payload: dict[str, Any] = {
        "id": key,
        "passed": passed,
        "hadTraceback": bool(had_traceback),
        "observation": str(observation or ""),
    }
    if scope is not None:
        payload["scope"] = scope
    if digest is not None:
        payload["artifactDigest"] = digest
    return await host_request("verify_record", payload)


async def waive(name: str, reason: str) -> dict[str, Any]:
    """Explicitly waive an obligation with an audited reason (cannot silently delete/weaken)."""
    from . import host_request

    return await host_request("verify_waive", {"id": name.strip(), "reason": reason.strip()})


async def invalidate(*paths: str) -> dict[str, Any]:
    """Mark any passing obligations watching `paths` as stale."""
    from . import host_request

    return await host_request("verify_invalidate", {"paths": _normalize_watch(list(paths))})


async def status() -> dict[str, Any]:
    """Inspect current verification obligations, checking watched file digests for staleness."""
    from . import host_request

    state = await host_request("verify_get", {})
    obligations = state.get("obligations") if isinstance(state, dict) else None
    if isinstance(obligations, list):
        stale_paths: list[str] = []
        for item in obligations:
            if not isinstance(item, dict) or item.get("status") != "passed":
                continue
            watch_files = item.get("watchFiles") or []
            recorded_digest = item.get("artifactDigest")
            if watch_files and recorded_digest:
                current_digest = _digest_files(watch_files)
                if current_digest != recorded_digest:
                    stale_paths.extend(watch_files)
        if stale_paths:
            state = await host_request(
                "verify_invalidate", {"paths": _normalize_watch(stale_paths)}
            )
    return state


async def clear() -> dict[str, Any]:
    """Clear all verification obligations when starting a fresh unrelated task."""
    from . import host_request

    _LOCAL_PROBES.clear()
    _LOCAL_WATCH.clear()
    return await host_request("verify_clear", {})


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
    from . import collect, host_request, spawn

    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("spec must be a non-empty string.")

    if verify_cmd is not None and not wait:
        raise ValueError("verify_cmd requires wait=True for runtime adjudication.")
    selected_mode = _challenge_mode(mode, artifacts, verify_cmd)
    prompt = build_clean_room_prompt(
        spec, artifacts, focus=focus, mode=selected_mode, verify_cmd=verify_cmd,
    )
    begin_payload: dict[str, Any] = {"overrideLimit": bool(override_limit)}
    if obligation is not None and obligation.strip():
        begin_payload["obligationId"] = obligation.strip()
    ledger = await host_request("verify_challenge_begin", begin_payload)
    run_num = int(ledger.get("challengeRuns", 1)) if isinstance(ledger, dict) else 1

    child_name = (name or "").strip() or (
        f"verify-{obligation.strip()[:24]}-{run_num}" if obligation else f"verify-check-{run_num}"
    )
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
    reply_text = None
    if row is not None:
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
    parsed["status"] = getattr(row, "status", "unknown") if row is not None else "unknown"
    parsed["settled"] = bool(getattr(row, "settled", False)) if row is not None else False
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
