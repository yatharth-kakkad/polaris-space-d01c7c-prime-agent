"""Exact single-occurrence string replacement for existing files."""

from __future__ import annotations

from pathlib import Path


async def run(path: str, old_str: str, new_str: str) -> str:
    """Replace a unique string in a file.

    ``old_str`` must appear exactly once in the file at ``path``; that match is
    replaced with ``new_str`` and the file is written back in place. Prefer this
    over rewriting a whole file for targeted edits.

    Args:
        path: File to edit, relative to the working directory, absolute, or
            `~`-prefixed (the leading `~`/`~user` is expanded to the home dir).
        old_str: Exact text to find. Must occur exactly once in the file.
        new_str: Replacement text.

    Returns:
        A short confirmation message.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        RuntimeError: In a REPL session, if ``path`` has not been read yet or
            changed on disk since it was last read.
        ValueError: If ``old_str`` is absent or matches more than once.
    """
    filepath = Path(path).expanduser()
    if not filepath.exists():
        raise FileNotFoundError(f"{path} not found")
    _check_before_edit(filepath, path)
    content = filepath.read_text(encoding="utf-8")
    count = content.count(old_str)
    if count == 0:
        raise ValueError(f"string not found in {path}{_nearby_lines(content, old_str)}")
    if count > 1:
        lines = []
        start = 0
        for _ in range(min(count, 5)):
            index = content.index(old_str, start)
            lines.append(str(content.count("\n", 0, index) + 1))
            start = index + max(1, len(old_str))
        more = f" (+{count - 5} more)" if count > 5 else ""
        raise ValueError(
            f"found {count} occurrences in {path}, need exactly 1 — "
            f"widen the snippet to make it unique. Matches at lines {', '.join(lines)}{more}"
        )
    match_index = content.index(old_str)
    start_line = content.count("\n", 0, match_index) + 1
    filepath.write_text(content.replace(old_str, new_str, 1), encoding="utf-8")
    _record_written(filepath)
    resolved_path = str(filepath.resolve())
    _emit_diff(resolved_path, old_str, new_str, start_line)
    return f"Edited {resolved_path}"


def _nearby_lines(content: str, old_str: str) -> str:
    from itertools import islice
    from re import finditer

    needle = old_str.lstrip()[:160].partition("\n")[0].rstrip()
    if not needle:
        return ""
    # Stop at the line cap without splitting the rest of a large file.
    boundary = next(islice(finditer("\n", content), 5_000 - 1, None), None)
    if boundary is not None and boundary.end() < len(content):
        return ""
    lines = content.removesuffix("\n").split("\n")
    stripped = [line.strip()[:160] for line in lines]
    if needle not in stripped:
        from difflib import get_close_matches
        from heapq import nlargest

        # A one-character change leaves one half intact. Use that to shortlist
        # candidates, then cap SequenceMatcher at 192 query characters in total.
        query = needle[:64]
        stripped = [line[:64] for line in stripped]
        mid = len(query) // 2
        left, right = query[:mid], query[mid:]

        def rank(line: str) -> tuple[int, int]:
            halves = (left in line) + (right in line)
            return halves + (line in query or query in line), -abs(len(line) - len(query))

        candidates = nlargest(192 // len(query), dict.fromkeys(stripped), key=rank)
        matches = get_close_matches(query, candidates, n=1, cutoff=0.55)
        if not matches:
            return ""
        needle = matches[0]
    near = stripped.index(needle)
    return "\nNearby lines:\n" + "\n".join(
        f"L{i + 1}: {lines[i][:160]}"[:160]
        for i in range(max(0, near - 2), min(len(lines), near + 3))
    )


def _check_before_edit(filepath: Path, display_path: str) -> None:
    """Enforce read-before-edit and external-change guard inside the REPL."""
    try:
        from rlm.file_guard import check_before_edit
    except ImportError:
        return
    check_before_edit(filepath, display_path=display_path)


def _record_written(filepath: Path) -> None:
    """Refresh the REPL read snapshot after a successful edit."""
    try:
        from rlm.file_guard import record_written
    except ImportError:
        return
    record_written(filepath)


# Keep in sync with DIFF_DISPLAY_MIME in src/core/kernel/index.ts.
_DIFF_DISPLAY_MIME = "application/vnd.prime-agent.diff+json"


def _emit_diff(path: str, old_str: str, new_str: str, start_line: int) -> None:
    """Stream a diff to the host as a display event; best-effort outside the kernel."""
    try:
        from rlm import emit

        emit(
            {
                _DIFF_DISPLAY_MIME: {
                    "path": path,
                    "old_str": old_str,
                    "new_str": new_str,
                    "start_line": start_line,
                },
                "text/plain": f"Edited {path}",
            }
        )
    except Exception:
        pass
