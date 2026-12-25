"""Stateless, tool-free requests to the current session model."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextvars import ContextVar
from string import Formatter
from typing import Any
from uuid import uuid4

__all__ = ["query", "map_queries"]

# Local checks must not delegate their verdict back to a model.
_in_probe = ContextVar("rlm_in_probe", default=False)


def _request(
    prompt: str,
    *,
    data: Any,
    schema: dict[str, Any] | None,
    system: str | None,
    max_tokens: int | None,
    thinking: str | None = None,
) -> dict[str, Any]:
    if _in_probe.get():
        raise RuntimeError("Run query/map before verification; check their results locally.")
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a str")
    if not prompt.strip():
        raise ValueError("prompt must not be empty")
    if schema is not None and not isinstance(schema, dict):
        raise TypeError("schema must be a dict or None")
    if system is not None and not isinstance(system, str):
        raise TypeError("system must be a str or None")
    if max_tokens is not None:
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
            raise TypeError("max_tokens must be an int or None")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
    if thinking is not None and not isinstance(thinking, str):
        raise TypeError("thinking must be a str or None")
    fields = {
        "prompt": prompt,
        "data": data,
        "schema": schema,
        "system": system,
        "maxTokens": max_tokens,
        "thinking": thinking,
    }
    return {key: value for key, value in fields.items() if value is not None}


def _answer(reply: dict[str, Any], *, typed: bool, return_meta: bool) -> Any:
    if return_meta or reply.get("ok") is False:
        return reply
    return reply["value" if typed else "text"]


async def query(
    prompt: str,
    data: Any = None,
    *,
    schema: dict[str, Any] | None = None,
    system: str | None = None,
    max_tokens: int | None = None,
    thinking: str | None = None,
    return_meta: bool = False,
) -> Any:
    """Ask the active model once, without the session history or tools.

    ``data`` is a separate JSON input. Supply a JSON schema or a field spec
    such as ``{"count": "integer"}`` for a validated value instead of text.
    ``return_meta`` keeps the full ``{text, value, model, usage}`` reply.
    """
    from . import host_request

    request = _request(
        prompt,
        data=data,
        schema=schema,
        system=system,
        max_tokens=max_tokens,
        thinking=thinking,
    )
    reply = await host_request("rlm.query", request)
    return _answer(reply, typed=schema is not None, return_meta=return_meta)


async def map_queries(
    items: Sequence[Any],
    prompt: str | Callable[[Any], str] | None = None,
    *,
    schema: dict[str, Any] | None = None,
    system: str | None = None,
    max_concurrency: int = 8,
    max_tokens: int | None = None,
    thinking: str | None = None,
    return_meta: bool = False,
) -> list[Any]:
    """Batch independent queries in parallel (auto-chunked in groups of 64); results stay in input order.

    A plain prompt sends each item as ``data``. Alternatively use an
    ``{item}``, ``{0}`` or ``{}`` template, a callable returning a prompt, or omit
    ``prompt`` when ``items`` are already prompt strings or ``{"prompt": ...}`` dicts.
    Failed slots keep their ``{"ok": False, "error": ...}`` dictionaries.
    ``return_meta`` keeps each successful reply's model and usage as well.
    """
    if isinstance(items, (str, bytes)) or not isinstance(items, Sequence):
        raise TypeError("items must be a sequence of inputs")
    if not items:
        return []
    if not isinstance(max_concurrency, int) or isinstance(max_concurrency, bool):
        raise TypeError("max_concurrency must be an int")
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be positive")
    if prompt is not None and not isinstance(prompt, str) and not callable(prompt):
        raise TypeError("prompt must be a str, callable, or None")

    template = isinstance(prompt, str) and any(
        field in ("", "0", "item") or (field and field.startswith(("0[", "item[")))
        for _, field, _, _ in Formatter().parse(prompt)
    )
    requests = []
    for item in items:
        if prompt is None:
            if isinstance(item, str):
                text, data = item, None
            elif isinstance(item, dict) and isinstance(item.get("prompt"), str):
                text, data = item["prompt"], item.get("data")
            else:
                raise TypeError("when prompt is omitted, each item must be a str or {'prompt': str} dict")
        elif callable(prompt):
            text, data = prompt(item), None
        elif template:
            text, data = prompt.format(item, item=item), None
        else:
            text, data = prompt, item
        requests.append(
            _request(
                text,
                data=data,
                schema=schema,
                system=system,
                max_tokens=max_tokens,
                thinking=thinking,
            )
        )

    from . import host_request

    out: list[Any] = []
    chunk_size = 64
    # Single-chunk calls get their ID from the host. Preserve one logical map
    # and absolute slot numbers across otherwise independent host requests.
    map_id = uuid4().hex if len(requests) > chunk_size else None
    for start in range(0, len(requests), chunk_size):
        batch = requests[start : start + chunk_size]
        payload = {"requests": batch, "maxConcurrency": max_concurrency}
        if map_id is not None:
            payload.update(mapId=map_id, offset=start)
        reply = await host_request("rlm.map", payload)
        results = reply["results"]
        if not isinstance(results, list) or len(results) != len(batch):
            raise RuntimeError("rlm.map returned the wrong number of results")
        out.extend(_answer(result, typed=schema is not None, return_meta=return_meta) for result in results)
    return out
