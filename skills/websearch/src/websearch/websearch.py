"""Websearch skill implementation."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import stat
import sys
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

# httpx is imported inside each `_fetch_*` on first call: importing it at
# module level would put its full import cost on every kernel bootstrap, in
# every session, even when no search is ever run. `find_spec` keeps the
# import-time contract — importing this module still fails with the same
# "No module named 'httpx'" when httpx is absent, so a kernel without httpx
# reports the same unavailable-skill error as before.
if importlib.util.find_spec("httpx") is None:
    raise ModuleNotFoundError("No module named 'httpx'")


def _env_int(name: str, default: int) -> int:
    """Read an int from the environment, falling back to default on bad values."""
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


def _agent_dir() -> Path:
    """Resolve the Prime Agent config dir the same way the runtime does."""
    raw = (
        os.environ.get("PRIME_AGENT_CODING_AGENT_DIR")
        or os.environ.get("PI_CODING_AGENT_DIR")
        or str(Path.home() / ".prime" / "agent")
    )
    return Path(raw).expanduser()


# Per provider id (the host passes the /settings choice as PRIME_AGENT_WEBSEARCH_PROVIDER;
# the id is also the key's auth.json slot): the key's env var, the provider's name (its
# /mcp row is "<name> (web search)"), and where to get a key.
_PROVIDERS = {
    "serper": ("SERPER_API_KEY", "Serper", "https://serper.dev"),
    "eco": ("YOU_API_KEY", "You.com Eco", "https://you.com/platform"),
}


def _resolve_api_key(provider: str) -> str:
    # Read auth.json on each call (not just the injected env var) so a key added
    # via /login after the kernel started is still picked up. Env var wins.
    key_env, _, _ = _PROVIDERS[provider]
    env_key = os.environ.get(key_env, "").strip()
    if env_key:
        return env_key

    try:
        auth = json.loads((_agent_dir() / "auth.json").read_text())
        cred = auth.get(provider) if isinstance(auth, dict) else None
        if isinstance(cred, dict) and cred.get("type") == "api_key":
            return _resolve_config_value(str(cred.get("key") or ""))
    except (OSError, ValueError):
        pass
    return ""


def _resolve_config_value(value: str) -> str:
    # Stored keys may be a literal or an env-var name; "!command" refs can't be run
    # safely here, so skip them (the agent injects those resolved at build time).
    value = value.strip()
    if not value or value.startswith("!"):
        return ""
    return (os.environ.get(value) or value).strip()


class _Rendered(NamedTuple):
    text: str
    sources: list[str] | None


def _single_line(value: object, *, allow_empty: bool = False) -> bool:
    return (
        type(value) is str
        and (not value or value.isprintable())
        and "\ufffd" not in value
        and (allow_empty or bool(value.strip()))
    )


def _preview_rows(
    rows: object, num_results: int, *, link_key: str, snippet_keys: tuple[str, ...], allowed: set[str]
) -> bool:
    """Check source fields before projecting the caller's selected results."""
    if (
        type(rows) is not list
        or type(num_results) is not int
        or not 1 <= min(len(rows), num_results) <= 20
    ):
        return False
    for row in rows:
        if type(row) is not dict or row.keys() - allowed or not _single_line(row.get("title")):
            return False
        url = row.get(link_key)
        if not _single_line(url) or any(c.isspace() or c in '\\<>"{}|^`' for c in url):
            return False
        try:
            parts = urlsplit(url)
            if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
                return False
            _ = parts.port
        except ValueError:
            return False
        snippets = [row[key] for key in snippet_keys if row.get(key) is not None]
        if any(not _single_line(value, allow_empty=True) for value in snippets) or len(set(snippets)) > 1:
            return False
        for key, value in row.items():
            if key in {"title", link_key, *snippet_keys}:
                continue
            if key in {"engines", "parsed_url"}:
                if type(value) is not list or any(not _single_line(item, allow_empty=True) for item in value):
                    return False
            elif key == "positions":
                if type(value) is not list or any(type(item) is not int or item < 0 for item in value):
                    return False
            elif key == "position":
                if type(value) is not int or value < 0:
                    return False
            elif key == "score":
                if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
                    return False
            elif value is not None and not _single_line(value, allow_empty=True):
                return False
    return True


def _format_serper_results(data: dict, query: str, num_results: int = 5) -> _Rendered:
    """Format a Serper API response into readable text."""
    sections: list[str] = []
    sources: list[str] = []

    kg = data.get("knowledgeGraph")
    if kg:
        kg_lines: list[str] = []
        title = (kg.get("title") or "").strip()
        if title:
            kg_lines.append(f"Knowledge Graph: {title}")
        description = (kg.get("description") or "").strip()
        if description:
            kg_lines.append(description)
        for key, value in (kg.get("attributes") or {}).items():
            text = str(value).strip()
            if text:
                kg_lines.append(f"{key}: {text}")
        if kg_lines:
            sections.append("\n".join(kg_lines))

    for i, result in enumerate((data.get("organic") or [])[:num_results]):
        title = (result.get("title") or "").strip() or "Untitled"
        lines = [f"Result {i}: {title}"]
        link = (result.get("link") or "").strip()
        if link:
            lines.append(f"URL: {link}")
        sources.append("\n".join(lines))
        snippet = (result.get("snippet") or "").strip()
        if snippet:
            lines.append(snippet)
        sections.append("\n".join(lines))

    people_also_ask = data.get("peopleAlsoAsk") or []
    if people_also_ask:
        max_q = max(1, min(3, len(people_also_ask)))
        questions: list[str] = []
        for item in people_also_ask[:max_q]:
            question = (item.get("question") or "").strip()
            if not question:
                continue
            entry = f"Q: {question}"
            answer = (item.get("snippet") or "").strip()
            if answer:
                entry += f"\nA: {answer}"
            questions.append(entry)
        if questions:
            sections.append("People Also Ask:\n" + "\n".join(questions))

    if not sections:
        return _Rendered(f"No results returned for query: {query}", None)

    params = data.get("searchParameters", {})
    can_preview = (
        callable(getattr(sys.modules.get("rlm.repl"), "_record_web_search", None))
        and _single_line(query)
        and not data.keys() - {"organic", "searchParameters", "credits", "knowledgeGraph", "peopleAlsoAsk"}
        and data.get("knowledgeGraph", {}) == {}
        and data.get("peopleAlsoAsk", []) == []
        and ("credits" not in data or (type(data["credits"]) is int and data["credits"] >= 0))
        and type(params) is dict
        and not params.keys() - {"q", "type", "engine", "num", "gl", "hl", "location", "page", "tbs", "device", "autocorrect"}
        and all(_single_line(value, allow_empty=True) if type(value) is str else type(value) in (int, bool) for value in params.values())
        and ("q" not in params or params["q"] == query)
        and _preview_rows(
            data.get("organic"), num_results, link_key="link", snippet_keys=("snippet",),
            allowed={"title", "link", "snippet", "position", "date"},
        )
    )

    return _Rendered("\n\n---\n\n".join(sections), sources if can_preview else None)


async def _fetch_serper(query: str, api_key: str, timeout: int = 45, num_results: int = 5) -> _Rendered:
    """Execute a single Serper API search."""
    import httpx

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                "https://google.serper.dev/search",
                json={"q": query},
                headers={
                    "X-API-KEY": api_key,
                    "Content-Type": "application/json",
                },
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        body = e.response.text if e.response is not None else ""
        raise RuntimeError(f"Serper search error ({e.response.status_code}): {body}") from e

    return _format_serper_results(data, query, num_results=num_results)


def _format_eco_results(data: dict, query: str, num_results: int = 5) -> _Rendered:
    """Format a You.com Eco Search response like Serper's organic results."""
    organic = [
        {"title": item.get("title"), "link": item.get("url"), "snippet": item.get("description")}
        for item in (data.get("results") or {}).get("web") or []
    ]
    rendered = _format_serper_results({"organic": organic}, query, num_results=num_results)
    results = data.get("results")
    if (
        rendered.sources is None
        or data.keys() - {"results"}
        or type(results) is not dict
        or results.keys() - {"web"}
        or not _preview_rows(
            results.get("web"), num_results, link_key="url", snippet_keys=("description",),
            allowed={"title", "url", "description", "page_age", "thumbnail_url", "favicon_url"},
        )
    ):
        return _Rendered(rendered.text, None)
    return rendered


async def _fetch_eco(query: str, api_key: str, timeout: int = 45, num_results: int = 5) -> _Rendered:
    """Execute a single You.com Eco Search (at most 10 results per page)."""
    import httpx

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(
                "https://ydc-index.io/v1/eco_search",
                params={"query": query},
                headers={"X-API-Key": api_key},
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        body = e.response.text if e.response is not None else ""
        raise RuntimeError(f"Eco search error ({e.response.status_code}): {body}") from e

    return _format_eco_results(data, query, num_results=num_results)


def _resolve_searxng_target() -> tuple[str, str] | None:
    """Resolve an optional local SearXNG socket or URL from env or settings.json."""
    env_socket = os.environ.get("PRIME_AGENT_SEARXNG_SOCKET", "").strip()
    if env_socket:
        return ("socket", os.path.expanduser(env_socket))

    env_url = os.environ.get("PRIME_AGENT_SEARXNG_URL", "").strip()
    if env_url:
        return ("url", env_url)

    try:
        settings = json.loads((_agent_dir() / "settings.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(settings, dict):
        return None

    websearch = settings.get("websearch")
    if not isinstance(websearch, dict):
        return None

    socket_path = websearch.get("searxngSocket")
    if isinstance(socket_path, str) and socket_path.strip():
        return ("socket", os.path.expanduser(socket_path.strip()))

    base_url = websearch.get("searxngUrl")
    if isinstance(base_url, str) and base_url.strip():
        return ("url", base_url.strip())

    return None


def _verify_unix_socket(socket_path: str) -> None:
    """Verify a Unix domain socket exists and is owned by the current user."""
    if not hasattr(os, "getuid"):
        raise RuntimeError("SearXNG Unix domain sockets are only supported on POSIX systems.")
    try:
        info = os.lstat(socket_path)
    except OSError as e:
        raise RuntimeError(f"SearXNG socket is unreachable ({socket_path}): {e}") from e
    if not stat.S_ISSOCK(info.st_mode):
        raise RuntimeError(
            f"Refusing to connect to SearXNG socket ({socket_path}): path is not a Unix domain socket."
        )
    uid = os.getuid()
    if info.st_uid != uid:
        raise RuntimeError(
            f"Refusing to connect to SearXNG socket ({socket_path}): "
            f"socket owner uid {info.st_uid} does not match current uid {uid}."
        )


def _validate_searxng_url(base_url: str) -> str:
    """Validate an HTTP(S) SearXNG base URL."""
    cleaned = base_url.strip().rstrip("/")
    parts = urlsplit(cleaned)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.query
        or parts.fragment
    ):
        raise RuntimeError(f"Invalid SearXNG URL: {base_url!r}")
    return cleaned


def _format_searxng_results(data: object, query: str, num_results: int = 5) -> _Rendered:
    """Format a SearXNG JSON response into the standard websearch text shape."""
    if not isinstance(data, dict):
        raise RuntimeError("SearXNG returned an invalid JSON payload")
    raw_results = data.get("results")
    if raw_results is not None and not isinstance(raw_results, list):
        raise RuntimeError("SearXNG returned a malformed results list")

    organic = [
        {
            "title": item.get("title"),
            "link": item.get("url"),
            "snippet": item.get("content") if item.get("content") is not None else item.get("snippet"),
        }
        for item in (raw_results or [])
        if isinstance(item, dict)
    ]
    payload: dict = {"organic": organic}

    infoboxes = data.get("infoboxes")
    if isinstance(infoboxes, list) and infoboxes and isinstance(infoboxes[0], dict):
        box = infoboxes[0]
        attrs: dict = {}
        for attr in box.get("attributes") or []:
            if isinstance(attr, dict):
                label = (attr.get("label") or "").strip()
                value = attr.get("value")
                if label and value is not None:
                    attrs[label] = value
        kg = {
            "title": box.get("infobox"),
            "description": box.get("content"),
            "attributes": attrs,
        }
        if kg["title"] or kg["description"] or kg["attributes"]:
            payload["knowledgeGraph"] = kg

    rendered = _format_serper_results(payload, query, num_results=num_results)
    empty_sections = ("answers", "corrections", "infoboxes", "suggestions", "unresponsive_engines")
    if (
        rendered.sources is None
        or data.keys() - {"query", "number_of_results", "results", *empty_sections}
        or ("query" in data and data["query"] != query)
        or ("number_of_results" in data and (type(data["number_of_results"]) is not int or data["number_of_results"] < 0))
        or any(key in data and data[key] != [] for key in empty_sections)
        or not _preview_rows(
            raw_results, num_results, link_key="url", snippet_keys=("content", "snippet"),
            allowed={
                "title", "url", "content", "snippet", "engine", "engines", "positions",
                "score", "category", "parsed_url", "template", "publishedDate", "published_date",
            },
        )
    ):
        return _Rendered(rendered.text, None)
    return rendered


async def _fetch_searxng(
    query: str,
    target: tuple[str, str],
    timeout: int = 45,
    num_results: int = 5,
) -> _Rendered:
    """Execute a single SearXNG search over a Unix domain socket or HTTP(S) URL."""
    import httpx

    kind, value = target
    client_kwargs: dict = {
        "timeout": timeout,
        "trust_env": False,
        "follow_redirects": False,
        "headers": {"Accept": "application/json"},
    }
    if kind == "socket":
        _verify_unix_socket(value)
        client_kwargs["transport"] = httpx.AsyncHTTPTransport(uds=value, trust_env=False)
        endpoint = "http://localhost/search"
        label = f"SearXNG socket ({value})"
    else:
        base_url = _validate_searxng_url(value)
        endpoint = f"{base_url}/search"
        label = f"SearXNG ({base_url})"

    try:
        async with httpx.AsyncClient(**client_kwargs) as client:
            resp = await client.get(endpoint, params={"q": query, "format": "json"})
            resp.raise_for_status()
            data = resp.json()
    except httpx.HTTPStatusError as e:
        body = e.response.text if e.response is not None else ""
        raise RuntimeError(f"{label} search error ({e.response.status_code}): {body}") from e
    except httpx.TimeoutException as e:
        raise RuntimeError(f"{label} timed out after {timeout}s") from e
    except httpx.ConnectError as e:
        raise RuntimeError(f"{label} is unreachable: {e}") from e
    except httpx.HTTPError as e:
        raise RuntimeError(f"{label} request failed: {e}") from e
    except ValueError as e:
        raise RuntimeError(f"{label} returned invalid JSON: {e}") from e

    return _format_searxng_results(data, query, num_results=num_results)


async def run(
    query: str,
    *,
    max_output: int = 8192,
    timeout: int | None = None,
    num_results: int | None = None,
) -> str:
    """Run a web search with the configured backend and return formatted results.

    Args:
        query: Web search query.
        max_output: Truncate output to this many chars.
        timeout: HTTP timeout in seconds.
        num_results: Organic results to return.

    Returns:
        Formatted search results.
    """
    if timeout is None:
        timeout = _env_int("PRIME_AGENT_WEBSEARCH_TIMEOUT", 45)
    if num_results is None:
        num_results = _env_int("PRIME_AGENT_WEBSEARCH_NUM_RESULTS", 5)

    sources: list[str] | None = None
    searxng_target = _resolve_searxng_target()
    if searxng_target is not None:
        try:
            result, sources = await _fetch_searxng(
                query, searxng_target, timeout=timeout, num_results=num_results
            )
        except Exception as e:
            result = f"Error searching for '{query}': {e}"
    else:
        provider = os.environ.get("PRIME_AGENT_WEBSEARCH_PROVIDER") or "serper"
        api_key = _resolve_api_key(provider)
        if not api_key:
            _, name, signup_url = _PROVIDERS[provider]
            return (
                f"Web search is not set up yet: no {name} API key is configured.\n"
                "Tell the user how to enable it:\n"
                f"  1. Get a free API key at {signup_url} (sign up, copy the key).\n"
                f"  2. In Prime Agent, run /mcp, choose \"{name} (web search)\", and paste the key.\n"
                "Do not ask the user to set environment variables. Once the key is saved, web search works automatically."
            )

        fetch = _fetch_eco if provider == "eco" else _fetch_serper
        try:
            result, sources = await fetch(query, api_key, timeout=timeout, num_results=num_results)
        except Exception as e:
            result = f"Error searching for '{query}': {e}"

    header = f'Results for query "{query}":\n\n'
    output = f"{header}{result}"

    if len(output) > max_output:
        total = len(output)
        marker = f"\n... [output truncated, {total} chars total] ...\n"
        # Reserve room for the marker so the result stays within max_output.
        half = max(0, (max_output - len(marker)) // 2)
        output = output[:half] + marker + output[len(output) - half:]
        if len(output) > max_output:  # marker alone exceeds the budget
            output = output[:max_output]
    elif sources:
        record = getattr(sys.modules.get("rlm.repl"), "_record_web_search", None)
        if callable(record):
            try:
                record(output, header + "\n\n---\n\n".join(sources), len(sources))
            except Exception:
                pass  # Optional presentation cannot change the search result.

    return output
