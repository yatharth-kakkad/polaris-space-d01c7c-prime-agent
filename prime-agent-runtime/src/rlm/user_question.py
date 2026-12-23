"""Native structured user questions (`await rlm.ask(...)`).

Validates and normalizes question payloads (including string-shorthand options
and auto-generated option/question slugs), sends the native ``ask_request``
host request to the Prime Agent daemon, and awaits the structured response
``{"answers": ..., "custom": ..., "dismissed": bool}``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

_MAX_TITLE_CHARS = 256
_MAX_QUESTIONS = 10
_MAX_OPTIONS = 20
_MAX_ID_CHARS = 64
_MAX_PROMPT_CHARS = 2_048
_MAX_OPTION_LABEL_CHARS = 256
_MAX_OPTION_DESCRIPTION_CHARS = 512
_MAX_PLACEHOLDER_CHARS = 256
_MAX_TIMEOUT_MS = 24 * 60 * 60 * 1000

_FORBIDDEN_KEYS = frozenset(
    {
        "__proto__",
        "constructor",
        "prototype",
        "__prime_ui_other__",
        "toString",
        "valueOf",
        "hasOwnProperty",
    }
)


def _safe_slug(text: str, fallback: str, seen: set[str]) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")[:48]
    candidate = slug if slug and slug not in _FORBIDDEN_KEYS else fallback
    if candidate not in seen:
        seen.add(candidate)
        return candidate
    suffix = 2
    while f"{candidate}_{suffix}" in seen:
        suffix += 1
    unique = f"{candidate}_{suffix}"
    seen.add(unique)
    return unique


def _required_str(value: Any, name: str, max_chars: int) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    trimmed = value.strip()
    if not trimmed:
        raise ValueError(f"{name} must not be empty")
    if len(trimmed) > max_chars:
        raise ValueError(f"{name} must be at most {max_chars} characters")
    return trimmed


def _optional_str(value: Any, name: str, max_chars: int) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str or None, got {type(value).__name__}")
    trimmed = value.strip()
    if not trimmed:
        return None
    if len(trimmed) > max_chars:
        raise ValueError(f"{name} must be at most {max_chars} characters")
    return trimmed


def _optional_bool(mapping: Mapping[str, Any], keys: tuple[str, ...], default: bool, name: str) -> bool:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            val = mapping[key]
            if not isinstance(val, bool):
                raise TypeError(f"{name} must be a bool, got {type(val).__name__}")
            return val
    return default


def _normalize_option(opt: Any, index: int, seen: set[str], ctx: str) -> dict[str, Any]:
    if isinstance(opt, str):
        label = _required_str(opt, f"{ctx}.options[{index}]", _MAX_OPTION_LABEL_CHARS)
        return {
            "id": _safe_slug(label, f"option_{index + 1}", seen),
            "label": label,
        }
    if not isinstance(opt, Mapping):
        raise TypeError(
            f"{ctx}.options[{index}] must be a str or mapping, got {type(opt).__name__}"
        )
    raw_label = opt.get("label")
    if raw_label is None:
        for alias in ("text", "title", "name", "value"):
            if alias in opt and opt[alias] is not None:
                raw_label = opt[alias]
                break
    label = _required_str(raw_label, f"{ctx}.options[{index}].label", _MAX_OPTION_LABEL_CHARS)

    raw_id = opt.get("id")
    if raw_id is None or (isinstance(raw_id, str) and not raw_id.strip()):
        opt_id = _safe_slug(label, f"option_{index + 1}", seen)
    else:
        opt_id = _required_str(raw_id, f"{ctx}.options[{index}].id", _MAX_ID_CHARS)
        if opt_id in _FORBIDDEN_KEYS:
            raise ValueError(f"{ctx}.options[{index}].id uses a reserved key: {opt_id!r}")
        if opt_id in seen:
            raise ValueError(f"{ctx} contains duplicate option id {opt_id!r}")
        seen.add(opt_id)

    normalized: dict[str, Any] = {"id": opt_id, "label": label}
    description = _optional_str(
        opt.get("description"),
        f"{ctx}.options[{index}].description",
        _MAX_OPTION_DESCRIPTION_CHARS,
    )
    if description is not None:
        normalized["description"] = description
    return normalized


def _normalize_question(
    item: Any,
    index: int,
    seen_ids: set[str],
    predeclared_ids: set[str],
) -> dict[str, Any]:
    ctx = f"questions[{index}]"
    if isinstance(item, str):
        prompt = _required_str(item, f"{ctx}.prompt", _MAX_PROMPT_CHARS)
        qid = _safe_slug(f"q{index + 1}", f"q{index + 1}", seen_ids | predeclared_ids)
        seen_ids.add(qid)
        return {
            "id": qid,
            "prompt": prompt,
            "options": [],
            "multiSelect": False,
            "allowOther": True,
        }
    if not isinstance(item, Mapping):
        raise TypeError(f"{ctx} must be a dict or str, got {type(item).__name__}")

    raw_prompt = item.get("prompt")
    if raw_prompt is None:
        for alias in ("question", "text", "label"):
            if alias in item and item[alias] is not None:
                raw_prompt = item[alias]
                break
    prompt = _required_str(raw_prompt, f"{ctx}.prompt", _MAX_PROMPT_CHARS)

    raw_id = item.get("id")
    if raw_id is None or (isinstance(raw_id, str) and not raw_id.strip()):
        qid = _safe_slug(f"q{index + 1}", f"q{index + 1}", seen_ids | predeclared_ids)
        seen_ids.add(qid)
    else:
        qid = _required_str(raw_id, f"{ctx}.id", _MAX_ID_CHARS)
        if qid in _FORBIDDEN_KEYS:
            raise ValueError(f"{ctx}.id uses a reserved key: {qid!r}")
        if qid in seen_ids:
            raise ValueError(f"duplicate question id {qid!r}")
        seen_ids.add(qid)

    multi_select = _optional_bool(
        item,
        ("multi_select", "multiSelect", "allow_multiple", "allowMultiple"),
        False,
        f"{ctx}.multi_select",
    )
    allow_other = _optional_bool(
        item,
        ("allow_other", "allowOther"),
        True,
        f"{ctx}.allow_other",
    )
    placeholder = _optional_str(
        item.get("placeholder"),
        f"{ctx}.placeholder",
        _MAX_PLACEHOLDER_CHARS,
    )

    raw_options = item.get("options")
    if raw_options is None:
        options: list[dict[str, Any]] = []
    else:
        if isinstance(raw_options, (str, bytes)) or not isinstance(raw_options, Sequence):
            raise TypeError(f"{ctx}.options must be a sequence of options or None")
        if len(raw_options) > _MAX_OPTIONS:
            raise ValueError(f"{ctx}.options must contain at most {_MAX_OPTIONS} options")
        seen_opt_ids: set[str] = set()
        # Reserve explicit ids first so auto-slugged shorthand options never collide with them.
        predeclared_opt_ids: set[str] = {
            opt["id"].strip()
            for opt in raw_options
            if isinstance(opt, Mapping)
            and isinstance(opt.get("id"), str)
            and opt["id"].strip()
        }
        options = []
        for opt_idx, opt in enumerate(raw_options):
            if isinstance(opt, Mapping) and isinstance(opt.get("id"), str) and opt["id"].strip():
                options.append(_normalize_option(opt, opt_idx, seen_opt_ids, ctx))
            else:
                # Pass union of already-seen and predeclared explicit ids for collision avoidance.
                temp_seen = seen_opt_ids | predeclared_opt_ids
                normalized_opt = _normalize_option(opt, opt_idx, temp_seen, ctx)
                seen_opt_ids.add(normalized_opt["id"])
                options.append(normalized_opt)

    if not options and not allow_other:
        raise ValueError(f"{ctx} must provide options or allow_other=True")

    normalized: dict[str, Any] = {
        "id": qid,
        "prompt": prompt,
        "options": options,
        "multiSelect": multi_select,
        "allowOther": allow_other,
    }
    if placeholder is not None:
        normalized["placeholder"] = placeholder
    return normalized


def _normalize_timeout_ms(timeout_s: float | None) -> int | None:
    if timeout_s is None:
        return None
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
        raise TypeError(f"timeout_s must be a float, int, or None, got {type(timeout_s).__name__}")
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be a positive finite number")
    timeout_ms = max(1, round(timeout_s * 1000))
    if timeout_ms > _MAX_TIMEOUT_MS:
        raise ValueError(f"timeout_s must be at most {_MAX_TIMEOUT_MS // 1000} seconds")
    return int(timeout_ms)


def _build_shorthand_question(
    prompt: str,
    *,
    options: Sequence[Any] | None,
    multi_select: bool,
    allow_other: bool,
    placeholder: str | None,
) -> dict[str, Any]:
    question: dict[str, Any] = {
        "prompt": prompt,
        "multi_select": multi_select,
        "allow_other": allow_other,
    }
    if options is not None:
        question["options"] = options
    if placeholder is not None:
        question["placeholder"] = placeholder
    return question


def build_ask_request_payload(
    title: str,
    questions: list[dict[str, Any]] | dict[str, Any] | str | None = None,
    *,
    options: Sequence[Any] | None = None,
    multi_select: bool = False,
    allow_other: bool = True,
    placeholder: str | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Validate and normalize arguments into the native ``ask_request`` wire payload."""
    normalized_title = _required_str(title, "title", _MAX_TITLE_CHARS)
    has_shorthand = (
        options is not None
        or multi_select is not False
        or allow_other is not True
        or placeholder is not None
    )
    if questions is None:
        items: Sequence[Any] = [
            _build_shorthand_question(
                normalized_title,
                options=options,
                multi_select=multi_select,
                allow_other=allow_other,
                placeholder=placeholder,
            )
        ]
    elif isinstance(questions, str):
        items = [
            _build_shorthand_question(
                questions,
                options=options,
                multi_select=multi_select,
                allow_other=allow_other,
                placeholder=placeholder,
            )
        ]
    elif isinstance(questions, Mapping):
        if has_shorthand:
            raise ValueError(
                "options, multi_select, allow_other, and placeholder shorthand can only be used "
                "when questions is None or a single str"
            )
        items = [questions]
    elif isinstance(questions, Sequence) and not isinstance(questions, (bytes, bytearray)):
        if has_shorthand:
            raise ValueError(
                "options, multi_select, allow_other, and placeholder shorthand can only be used "
                "when questions is None or a single str"
            )
        items = questions
    else:
        raise TypeError(
            "questions must be a sequence of question dicts (or a single dict, str, or None), "
            f"got {type(questions).__name__}"
        )
    if len(items) == 0:
        raise ValueError("questions must contain at least 1 question")
    if len(items) > _MAX_QUESTIONS:
        raise ValueError(f"questions must contain at most {_MAX_QUESTIONS} questions")

    predeclared_ids: set[str] = {
        item["id"].strip()
        for item in items
        if isinstance(item, Mapping)
        and isinstance(item.get("id"), str)
        and item["id"].strip()
    }
    seen_ids: set[str] = set()
    normalized_questions = [
        _normalize_question(item, idx, seen_ids, predeclared_ids)
        for idx, item in enumerate(items)
    ]

    payload: dict[str, Any] = {
        "title": normalized_title,
        "questions": normalized_questions,
    }
    timeout_ms = _normalize_timeout_ms(timeout_s)
    if timeout_ms is not None:
        payload["timeoutMs"] = timeout_ms
    return payload


def _parse_ask_reply(reply: Any) -> dict[str, Any]:
    if not isinstance(reply, dict):
        raise RuntimeError("ask_request returned an invalid response payload")
    raw_answers = reply.get("answers")
    raw_custom = reply.get("custom")
    answers = dict(raw_answers) if isinstance(raw_answers, Mapping) else {}
    custom = dict(raw_custom) if isinstance(raw_custom, Mapping) else {}
    dismissed = bool(reply.get("dismissed", False))
    result: dict[str, Any] = {
        "answers": answers,
        "custom": custom,
        "dismissed": dismissed,
    }
    reason = reply.get("reason")
    if isinstance(reason, str) and reason:
        result["reason"] = reason
    return result


async def ask(
    title: str,
    questions: list[dict[str, Any]] | dict[str, Any] | str | None = None,
    *,
    options: Sequence[Any] | None = None,
    multi_select: bool = False,
    allow_other: bool = True,
    placeholder: str | None = None,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Ask the user 1-10 structured questions via the native Prime daemon protocol.

    ``questions`` may be omitted (using ``title`` as the single question prompt),
    a single string prompt, a single question dict, or a list of question dicts.
    When ``questions`` is omitted or a single string, shorthand keyword arguments
    (``options``, ``multi_select``, ``allow_other``, ``placeholder``) configure
    that single question. String-shorthand options (``options=["Option A", "Option B"]``)
    are normalized to structured ``{"id", "label"}`` dicts with unique slugs.

    Returns ``{"answers": ..., "custom": ..., "dismissed": bool}`` (plus
    ``"reason"`` when dismissed or timed out).
    """
    payload = build_ask_request_payload(
        title,
        questions,
        options=options,
        multi_select=multi_select,
        allow_other=allow_other,
        placeholder=placeholder,
        timeout_s=timeout_s,
    )
    from . import host_request

    reply = await host_request("ask_request", payload)
    return _parse_ask_reply(reply)


ask_question = ask
