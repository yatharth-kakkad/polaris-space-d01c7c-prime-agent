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
   spawns a fresh, zero-CoT child given only the verbatim spec and candidate
   artifact(s) to construct concrete executable counterexamples or surface
   uncontracted spec ambiguities — bounded per obligation/session so agents
   never get stuck in ping-pong loops.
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

CheckFn = Callable[[], Any] | Callable[[], Awaitable[Any]]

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
            data = p.read_bytes()
            h.update(b"F:")
            h.update(hashlib.sha256(data).digest())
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
    """Execute a locked verification probe (Python callable or shell command) and record its receipt."""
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
        try:
            result = active_check()
            if inspect.isawaitable(result):
                result = await result
            if result is False:
                passed = False
                observation = "check returned False"
            else:
                passed = True
                observation = "ok" if result in (None, True) else str(result)[:200]
        except BaseException as exc:  # noqa: BLE001 - capture assertion/runtime check failures
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                raise
            passed = False
            had_traceback = True
            tb_last = traceback.format_exception_only(type(exc), exc)[-1].strip()
            observation = tb_last[:220]
    else:
        raise TypeError("check must be a shell command string or a zero-argument callable.")

    digest = _digest_files(watch_files)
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


def _format_artifacts_block(artifacts: str | Sequence[str] | Mapping[str, str]) -> str:
    if isinstance(artifacts, str):
        return f"- {artifacts}"
    if isinstance(artifacts, Mapping):
        parts: list[str] = []
        for label, content in artifacts.items():
            parts.append(f"### {label}\n```\n{content}\n```")
        return "\n\n".join(parts)
    if isinstance(artifacts, Sequence):
        return "\n".join(f"- {item}" for item in artifacts)
    raise TypeError("artifacts must be a path string, sequence of paths, or {label: content} mapping.")


def build_clean_room_prompt(
    spec: str,
    artifacts: str | Sequence[str] | Mapping[str, str],
    *,
    focus: str | None = None,
) -> str:
    """Build a strictly isolated, domain-general single-shot falsification brief.

    Never includes the coordinator's chain-of-thought, prior plan, or self-authored tests.
    """
    sections = [
        "You are a blind, independent clean-room verifier.",
        "You have ONLY the specification and the candidate artifact(s) below — none of the author's reasoning or self-tests.",
        "",
        "## Specification",
        spec.strip(),
        "",
        "## Candidate Artifacts",
        _format_artifacts_block(artifacts),
    ]
    if focus and focus.strip():
        sections.extend(["", "## Narrow Focus", focus.strip()])
    sections.extend(
        [
            "",
            "## Single-Shot Protocol (Strict)",
            "1. Read-only: do NOT edit or modify repository files.",
            "2. Construct small, fast, independent checks to try to FALSIFY the candidate against the specification: edge/boundary inputs, unassumed input types or shapes, independent alternative calculations or manufactured exact cases, structural invariants, and real unmocked execution boundaries.",
            "3. Verify your own counterexample oracle before reporting it. Do not invent requirements absent from the specification.",
            "4. If two valid interpretations diverge only because the specification omits a convention, do NOT guess or spin — stop and report `verdict: \"ambiguous\"` with the exact gap.",
            "5. Output ONLY a single JSON object as your final assistant message (and finish immediately — no multi-turn debate):",
            '   `{"verdict": "falsified" | "ambiguous" | "held", "counterexamples": [{"input": "...", "expected": "...", "observed": "..."}], "ambiguities": ["..."], "checks_run": ["..."]}`',
        ]
    )
    return "\n".join(sections)


def parse_challenge_verdict(text: str | None) -> dict[str, Any]:
    """Parse the structured JSON verdict from a clean-room challenger reply."""
    raw = (text or "").strip()
    if not raw:
        return {
            "verdict": "unknown",
            "counterexamples": [],
            "ambiguities": [],
            "checks_run": [],
            "raw_reply": "",
        }
    candidates: list[str] = []
    for match in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL):
        candidates.append(match.group(1))
    brace_start = raw.find("{")
    brace_end = raw.rfind("}")
    if brace_start != -1 and brace_end > brace_start:
        candidates.append(raw[brace_start : brace_end + 1])
    for snippet in candidates:
        try:
            parsed = json.loads(snippet)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "verdict" in parsed:
            verdict = str(parsed.get("verdict", "unknown")).strip().lower()
            if verdict not in {"falsified", "ambiguous", "held"}:
                verdict = "unknown"
            return {
                "verdict": verdict,
                "counterexamples": list(parsed.get("counterexamples") or []),
                "ambiguities": list(parsed.get("ambiguities") or []),
                "checks_run": list(parsed.get("checks_run") or []),
                "raw_reply": raw,
            }
    return {
        "verdict": "unknown",
        "counterexamples": [],
        "ambiguities": [],
        "checks_run": [],
        "raw_reply": raw,
    }


async def challenge(
    spec: str,
    artifacts: str | Sequence[str] | Mapping[str, str],
    *,
    focus: str | None = None,
    obligation: str | None = None,
    name: str | None = None,
    thinking: str | None = None,
    cwd: str | None = None,
    wait: bool = True,
    timeout_ms: int = 180_000,
    override_limit: bool = False,
) -> dict[str, Any]:
    """Spawn a single-shot, blind clean-room challenger to hunt for concrete counterexamples.

    Strictly bounded per obligation and per session on the host to prevent runaway
    agent-to-agent loops. Parent always adjudicates any returned counterexample locally.
    """
    from . import collect, host_request, spawn

    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("spec must be a non-empty string.")

    begin_payload: dict[str, Any] = {"overrideLimit": bool(override_limit)}
    if obligation is not None and obligation.strip():
        begin_payload["obligationId"] = obligation.strip()
    ledger = await host_request("verify_challenge_begin", begin_payload)
    run_num = int(ledger.get("challengeRuns", 1)) if isinstance(ledger, dict) else 1

    child_name = (name or "").strip() or (
        f"verify-{obligation.strip()[:24]}-{run_num}" if obligation else f"verify-check-{run_num}"
    )
    prompt = build_clean_room_prompt(spec, artifacts, focus=focus)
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
