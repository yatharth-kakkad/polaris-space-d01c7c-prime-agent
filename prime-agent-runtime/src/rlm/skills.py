"""On-demand skill discovery and reading (`rlm.skills`).

Populated synchronously at kernel bootstrap from the session's model-visible
skill metadata. All methods are synchronous and run locally in the kernel.
"""

from __future__ import annotations

from builtins import list as _list
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_REGISTRY: dict[str, dict[str, Any]] = {}
_IMPORT_INDEX: dict[str, str] = {}


def _strip_frontmatter(content: str) -> str:
    normalized = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.startswith("---"):
        return normalized.strip()
    end_index = normalized.find("\n---", 3)
    if end_index == -1:
        return normalized.strip()
    yaml_block = normalized[4:end_index]
    if not yaml_block:
        return normalized.strip()
    return normalized[end_index + 4 :].strip()


def _summary(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": entry["name"],
        "type": entry["type"],
        "description": entry["description"],
        "python_import": entry["python_import"],
    }


def _lookup(name: str) -> dict[str, Any]:
    if not isinstance(name, str) or not name.strip():
        raise TypeError("skill name must be a non-empty str")
    key = name.strip()
    entry = _REGISTRY.get(key)
    if entry is None:
        mapped = _IMPORT_INDEX.get(key)
        if mapped is not None:
            entry = _REGISTRY.get(mapped)
    if entry is None:
        raise KeyError(
            f"Unknown skill {name!r}. Call rlm.skills.list() to see available skills."
        )
    return entry


def _register(entries: Sequence[Mapping[str, Any]]) -> None:
    """Replace the registered skill catalog (called at kernel bootstrap)."""
    _REGISTRY.clear()
    _IMPORT_INDEX.clear()
    for raw in entries:
        name = raw.get("name")
        if not isinstance(name, str) or not name:
            continue
        python_import = raw.get("python_import")
        if not isinstance(python_import, str) or not python_import:
            python_import = None
        skill_type = raw.get("type")
        if not isinstance(skill_type, str) or not skill_type:
            skill_type = "python" if python_import else "markdown"
        file_path = str(raw.get("file_path") or "")
        base_dir = str(raw.get("base_dir") or (str(Path(file_path).parent) if file_path else ""))
        entry = {
            "name": name,
            "type": skill_type,
            "description": str(raw.get("description") or ""),
            "python_import": python_import,
            "file_path": file_path,
            "base_dir": base_dir,
        }
        _REGISTRY[name] = entry
        if python_import:
            _IMPORT_INDEX[python_import] = name


def list() -> _list[dict[str, Any]]:
    """Return metadata summaries for all registered skills."""
    return [_summary(entry) for entry in _REGISTRY.values()]


def search(query: str) -> _list[dict[str, Any]]:
    """Case-insensitive search over skill names, imports, and descriptions."""
    if not isinstance(query, str):
        raise TypeError("query must be a str")
    needle = query.strip().lower()
    if not needle:
        return list()
    terms = needle.split()
    scored: _list[tuple[tuple[int, int, int, int], dict[str, Any]]] = []
    for idx, entry in enumerate(_REGISTRY.values()):
        name_l = entry["name"].lower()
        name_norm = name_l.replace("-", " ")
        import_l = (entry["python_import"] or "").lower()
        desc_l = entry["description"].lower()
        haystack = f"{name_l} {name_norm} {import_l} {desc_l}"
        if not all(term in haystack for term in terms):
            continue
        exact = 1 if (needle == name_l or needle == name_norm or needle == import_l) else 0
        in_name = 1 if (needle in name_l or needle in name_norm or needle in import_l) else 0
        name_hits = sum(1 for term in terms if term in name_l or term in import_l)
        scored.append(((exact, in_name, name_hits, -idx), entry))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [_summary(entry) for _, entry in scored]


def info(name: str) -> dict[str, Any]:
    """Return full metadata for one skill, including `file_path` and `base_dir`."""
    return dict(_lookup(name))


def read(name: str) -> str:
    """Read a skill's frontmatter-stripped SKILL.md with a `base_dir` note."""
    entry = _lookup(name)
    file_path = entry["file_path"]
    if not file_path:
        raise FileNotFoundError(f"Skill {entry['name']!r} has no SKILL.md file_path registered.")
    raw = Path(file_path).read_text(encoding="utf-8")
    body = _strip_frontmatter(raw)
    header = f"References are relative to {entry['base_dir']}."
    if body:
        return f"{header}\n\n{body}"
    return header


class _RLMSkillsNamespace:
    """On-demand skill registry namespace exposed as `rlm.skills`."""

    def _register(self, entries: Sequence[Mapping[str, Any]]) -> None:
        _register(entries)

    def list(self) -> _list[dict[str, Any]]:
        return list()

    def search(self, query: str) -> _list[dict[str, Any]]:
        return search(query)

    def info(self, name: str) -> dict[str, Any]:
        return info(name)

    def read(self, name: str) -> str:
        return read(name)


skills = _RLMSkillsNamespace()
