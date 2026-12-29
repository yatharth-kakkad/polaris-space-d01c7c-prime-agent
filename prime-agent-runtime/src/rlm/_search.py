"""Conservative summaries of directly observed repository and web searches.

These helpers do not establish process identity, completion, freshness, or
that output was displayed. The caller must establish those facts separately.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from typing import Any


_MAX_COMMAND = 8192
_MAX_WORDS = 128
_MAX_OUTPUT = 12288
_MAX_PREVIEW_LINE_BYTES = 1024
_MAX_NUMBER = (1 << 63) - 1
_ROW = re.compile(r"([^:]+):([1-9][0-9]{0,18}):(.*)\Z")
_AMBIGUOUS_LINE = re.compile(r"(?:^|:)[1-9][0-9]*:")
_DIAGNOSTIC = re.compile(
    r"(?:error\b|warning\b|permission denied\b|no such file or directory\b|"
    r"binary file matches\b|failed to\b|could not\b)",
    re.IGNORECASE,
)
_UNSAFE_CATEGORIES = {"Cc", "Cf", "Cs", "Zl", "Zp"}


def _safe(text: str) -> bool:
    return all(unicodedata.category(char) not in _UNSAFE_CATEGORIES for char in text)


def web_preview_matches(text: str, preview: str, count: int) -> bool:
    """Check an observed producer's source list against its exact formatted result."""
    if text.startswith("websearch / "):
        return text.count("\n## ") == count and preview == "".join(
            line for line in text.splitlines(keepends=True) if not line.startswith("Snippet: ")
        )
    # The bundled skill prints unlabeled organic snippets. Keep the header,
    # every numbered title, URL and delimiter. Nothing else can be omitted.
    header, _, cards = text.partition("\n\n")
    if not re.fullmatch(r'Results for query ".+":', header):
        return False
    sources = []
    for index, card in enumerate(cards.split("\n\n---\n\n", count)):
        lines = card.split("\n", 3)
        if (
            len(lines) not in (2, 3) or not lines[0].startswith(f"Result {index}: ")
            or not lines[1].startswith(("URL: https://", "URL: http://"))
        ):
            return False
        sources.append("\n".join(lines[:2]))
    return len(sources) == count and preview == header + "\n\n" + "\n\n---\n\n".join(sources)


def _literal_words(command: str) -> list[str] | None:
    """Parse only shell words whose values cannot depend on shell expansion."""
    if not isinstance(command, str) or not command or len(command) > _MAX_COMMAND:
        return None
    words: list[str] = []
    word: list[str] = []
    quote = ""
    present = False
    index = 0
    while index < len(command):
        char = command[index]
        if char == "\t" and not quote:
            char = " "
        elif not _safe(char):
            return None
        if quote == "'":
            if char == "'":
                quote = ""
            else:
                word.append(char)
        elif quote == '"':
            if char == '"':
                quote = ""
            elif char in "$`":
                return None
            elif char == "\\":
                index += 1
                if index == len(command) or not _safe(command[index]):
                    return None
                escaped = command[index]
                if escaped not in '"\\$`':
                    word.append("\\")
                word.append(escaped)
            else:
                word.append(char)
        elif char == " ":
            if present:
                words.append("".join(word))
                if len(words) > _MAX_WORDS:
                    return None
                word = []
                present = False
        elif char in "'\"":
            quote = char
            present = True
        elif char in "\\$`|;&<>(){}*?[]~#!":
            return None
        else:
            word.append(char)
            present = True
        index += 1
    if quote:
        return None
    if present:
        words.append("".join(word))
    return words if len(words) <= _MAX_WORDS else None


def rg_mode(command: str, *, configured: bool | None = None) -> str | None:
    """Classify a direct, non-truncating rg invocation, not its result.

    ``configured`` is whether RIPGREP_CONFIG_PATH was nonempty in the child
    environment actually used for this launch. The default is for standalone
    callers that have not captured a child environment.
    """
    # Most bash calls aren't searches. Don't tokenize arbitrary programs.
    if not isinstance(command, str) or not command.lstrip(" \t").startswith(("rg ", "rg\t", "/")):
        return None
    words = _literal_words(command)
    if not words:
        return None
    executable = words[0]
    if executable != "rg" and not (executable.startswith("/") and executable.rsplit("/", 1)[-1] == "rg"):
        return None
    if configured is None:
        configured = bool(os.environ.get("RIPGREP_CONFIG_PATH"))
    elif type(configured) is not bool:
        return None

    numbered = False
    json_output = False
    no_config = False
    patterns = 0
    positionals: list[str] = []
    options = True
    index = 1
    long_flags = {
        "--line-number", "--with-filename", "--ignore-case", "--smart-case",
        "--fixed-strings", "--word-regexp", "--no-config", "--json",
        "--no-heading", "--hidden", "--no-ignore", "--sort=path", "--color=never",
    }
    while index < len(words):
        word = words[index]
        if options and word == "--":
            options = False
        elif options and word in long_flags:
            numbered |= word == "--line-number"
            json_output |= word == "--json"
            no_config |= word == "--no-config"
        elif options and word in ("--sort", "--color"):
            index += 1
            expected = "path" if word == "--sort" else "never"
            if index == len(words) or words[index] != expected:
                return None
        elif options and word in ("-g", "--glob", "-e", "--regexp"):
            index += 1
            if index == len(words) or not words[index] or words[index].startswith("-"):
                return None
            patterns += word in ("-e", "--regexp")
        elif options and (word.startswith("--glob=") or word.startswith("--regexp=")):
            flag, value = word.split("=", 1)
            if not value:
                return None
            patterns += flag == "--regexp"
        elif options and len(word) > 2 and word[:2] in ("-g", "-e"):
            patterns += word.startswith("-e")
        elif options and word.startswith("-") and word != "-":
            if not all(char in "nHiSFw" for char in word[1:]):
                return None
            numbered |= "n" in word[1:]
        else:
            positionals.append(word)
        index += 1
    if configured and not no_config:
        return None
    if not patterns and not positionals:
        return None
    paths = positionals if patterns else positionals[1:]
    for path in paths:
        path = os.path.normpath(path)
        if path in ("-", "/dev/stdin") or path.startswith(("/dev/fd/", "/proc/self/fd/", "/proc/thread-self/fd/")):
            return None
    if json_output:
        return "json"
    return "lines" if numbered else None


def _row_path(row: str) -> str | None:
    if not _safe(row):
        return None
    match = _ROW.fullmatch(row)
    if match is None:
        return None
    path, line, text = match.groups()
    if (
        not path.strip()
        or path != path.strip()
        or (path.isascii() and path.isdecimal())
        or path == "(standard input)"
        or int(line) > _MAX_NUMBER
        or _AMBIGUOUS_LINE.search(text)
        or _DIAGNOSTIC.match(text.lstrip())
        or re.search(r"\(os error [0-9]+\)\s*\Z", text, re.IGNORECASE)
    ):
        return None
    return path


def _preview_line(row: str) -> str:
    encoded = row.encode("utf-8")
    if len(encoded) <= _MAX_PREVIEW_LINE_BYTES:
        return row
    return encoded[:_MAX_PREVIEW_LINE_BYTES - 3].decode("utf-8", "ignore") + "…"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(_value: str) -> None:
    raise ValueError("non-finite JSON number")


def _json_text(value: Any) -> str | None:
    if type(value) is not dict or set(value) != {"text"} or not isinstance(value["text"], str):
        return None
    return value["text"]


def _uint(value: Any) -> bool:
    return type(value) is int and 0 <= value <= _MAX_NUMBER


def _elapsed(value: Any) -> bool:
    return (
        type(value) is dict
        and set(value) == {"secs", "nanos", "human"}
        and _uint(value["secs"])
        and _uint(value["nanos"])
        and value["nanos"] < 1_000_000_000
        and isinstance(value["human"], str)
        and bool(value["human"])
        and _safe(value["human"])
    )


def _stats(value: Any) -> dict[str, Any] | None:
    counters = {"searches", "searches_with_match", "bytes_searched", "bytes_printed", "matched_lines", "matches"}
    if (
        type(value) is not dict
        or set(value) != counters | {"elapsed"}
        or not _elapsed(value["elapsed"])
        or any(not _uint(value[key]) for key in counters)
    ):
        return None
    return value


def _json_summary(rows: list[str]) -> tuple[int, int, str] | None:
    files: set[str] = set()
    preview: list[str] = []
    count = matches = groups = 0
    current: str | None = None
    group_count = group_matches = last_line = last_end = 0
    last_terminated = True
    finished = False
    for row in rows:
        if not _safe(row):
            return None
        try:
            event = json.loads(row, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
        except (ValueError, RecursionError):
            return None
        if type(event) is not dict or set(event) != {"type", "data"} or type(event["data"]) is not dict or finished:
            return None
        kind, data = event["type"], event["data"]
        if kind == "begin":
            if current is not None or set(data) != {"path"}:
                return None
            current = _json_text(data["path"])
            if current is None or _row_path(f"{current}:1:") != current:
                return None
            group_count = group_matches = last_line = last_end = 0
            last_terminated = True
        elif kind == "match":
            if current is None or set(data) != {"path", "lines", "line_number", "absolute_offset", "submatches"}:
                return None
            raw = _json_text(data["lines"])
            number, offset, submatches = data["line_number"], data["absolute_offset"], data["submatches"]
            if (
                _json_text(data["path"]) != current
                or raw is None
                or not _uint(number)
                or number == 0
                or number <= last_line
                or not _uint(offset)
                or offset < last_end
                or not last_terminated
                or type(submatches) is not list
                or not submatches
            ):
                return None
            text = raw.removesuffix("\n")
            projected = f"{current}:{number}:{text}"
            if _row_path(projected) != current:
                return None
            raw_bytes = raw.encode("utf-8")
            previous_end = 0
            for submatch in submatches:
                if type(submatch) is not dict or set(submatch) != {"match", "start", "end"}:
                    return None
                matched = _json_text(submatch["match"])
                start, end = submatch["start"], submatch["end"]
                if (
                    matched is None
                    or not _safe(matched)
                    or not _uint(start)
                    or not _uint(end)
                    or start < previous_end
                    or end < start
                    or end > len(raw_bytes)
                    or raw_bytes[start:end] != matched.encode("utf-8")
                ):
                    return None
                previous_end = end
            group_count += 1
            group_matches += len(submatches)
            count += 1
            matches += len(submatches)
            files.add(current)
            if len(preview) < 3:
                preview.append(_preview_line(projected))
            last_line, last_end = number, offset + len(raw_bytes)
            last_terminated = raw.endswith("\n")
        elif kind == "end":
            if current is None or set(data) != {"path", "binary_offset", "stats"}:
                return None
            stats = _stats(data["stats"])
            if (
                _json_text(data["path"]) != current
                or data["binary_offset"] is not None
                or stats is None
                or not group_count
                or stats["searches"] != 1
                or stats["searches_with_match"] != 1
                or stats["matched_lines"] != group_count
                or stats["matches"] != group_matches
                or stats["bytes_searched"] < last_end
            ):
                return None
            groups += 1
            current = None
        elif kind == "summary":
            if current is not None or set(data) != {"elapsed_total", "stats"} or not _elapsed(data["elapsed_total"]):
                return None
            stats = _stats(data["stats"])
            if (
                stats is None
                or not count
                or stats["searches"] < groups
                or stats["searches_with_match"] != groups
                or stats["matched_lines"] != count
                or stats["matches"] != matches
            ):
                return None
            finished = True
        else:
            return None
    if not finished:
        return None
    return count, len(files), "\n".join(preview)


def rg_summary(mode: str, output: str) -> tuple[int, int, str] | None:
    """Count complete output lines/files and return a bounded three-line excerpt."""
    if (
        mode not in ("lines", "json")
        or not isinstance(output, str)
        or not output
        or len(output) > _MAX_OUTPUT
        or not output.endswith("\n")
    ):
        return None
    rows = output[:-1].split("\n")
    if mode == "json":
        return _json_summary(rows)
    files: set[str] = set()
    preview: list[str] = []
    for row in rows:
        path = _row_path(row)
        if path is None:
            return None
        files.add(path)
        if len(preview) < 3:
            preview.append(_preview_line(row))
    return len(rows), len(files), "\n".join(preview)
