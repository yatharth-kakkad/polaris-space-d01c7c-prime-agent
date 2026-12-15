"""Unit tests for the native `rlm.skills` on-demand skill registry."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import rlm
from rlm import skills as skills_ns


class SkillsApiUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._root = Path(self._tmpdir.name)
        self._web_dir = self._root / "web-search"
        self._web_dir.mkdir()
        self._web_md = self._web_dir / "SKILL.md"
        self._web_md.write_text(
            "---\nname: web-search\ndescription: Search the public web.\n---\n\n# Web Search\nUse `websearch.run(q)`.",
            encoding="utf-8",
        )
        self._prot_dir = self._root / "protein-glass"
        self._prot_dir.mkdir()
        self._prot_md = self._prot_dir / "SKILL.md"
        self._prot_md.write_text(
            "\ufeff---\r\nname: protein-glass\r\ndescription: Render glass protein structures.\r\n---\r\nRun ChimeraX script `scripts/glass.cxc`.",
            encoding="utf-8",
        )
        self._entries = [
            {
                "name": "web-search",
                "type": "python",
                "description": "Search the public web.",
                "python_import": "websearch",
                "file_path": str(self._web_md),
                "base_dir": str(self._web_dir),
            },
            {
                "name": "protein-glass",
                "type": "markdown",
                "description": "Render glass protein structures.",
                "file_path": str(self._prot_md),
                "base_dir": str(self._prot_dir),
            },
        ]
        rlm.rlm.skills._register(self._entries)

    def tearDown(self) -> None:
        rlm.rlm.skills._register([])
        self._tmpdir.cleanup()

    def test_namespace_exposed_on_rlm_and_module(self) -> None:
        self.assertIs(rlm.skills, rlm.rlm.skills)
        self.assertIs(skills_ns, rlm.rlm.skills)

    def test_list_returns_compact_copies_in_order(self) -> None:
        listed = rlm.rlm.skills.list()
        self.assertEqual(
            listed,
            [
                {
                    "name": "web-search",
                    "type": "python",
                    "description": "Search the public web.",
                    "python_import": "websearch",
                },
                {
                    "name": "protein-glass",
                    "type": "markdown",
                    "description": "Render glass protein structures.",
                    "python_import": None,
                },
            ],
        )
        listed[0]["name"] = "mutated"
        self.assertEqual(rlm.rlm.skills.list()[0]["name"], "web-search")

    def test_search_matches_name_import_and_description(self) -> None:
        self.assertEqual([s["name"] for s in rlm.rlm.skills.search("websearch")], ["web-search"])
        self.assertEqual([s["name"] for s in rlm.rlm.skills.search("web search")], ["web-search"])
        self.assertEqual([s["name"] for s in rlm.rlm.skills.search("GLASS protein")], ["protein-glass"])
        self.assertEqual([s["name"] for s in rlm.rlm.skills.search("  ")], ["web-search", "protein-glass"])
        self.assertEqual(rlm.rlm.skills.search("nonexistent-xyz"), [])
        with self.assertRaises(TypeError):
            rlm.rlm.skills.search(123)  # type: ignore[arg-type]

    def test_info_returns_full_metadata_and_accepts_import_alias(self) -> None:
        meta = rlm.rlm.skills.info("web-search")
        self.assertEqual(
            meta,
            {
                "name": "web-search",
                "type": "python",
                "description": "Search the public web.",
                "python_import": "websearch",
                "file_path": str(self._web_md),
                "base_dir": str(self._web_dir),
            },
        )
        self.assertEqual(rlm.rlm.skills.info("websearch"), meta)
        with self.assertRaises(KeyError):
            rlm.rlm.skills.info("missing-skill")
        with self.assertRaises(TypeError):
            rlm.rlm.skills.info("")

    def test_read_strips_frontmatter_and_prepends_base_dir(self) -> None:
        body = rlm.rlm.skills.read("web-search")
        self.assertEqual(
            body,
            f"References are relative to {self._web_dir}.\n\n# Web Search\nUse `websearch.run(q)`.",
        )
        # BOM + CRLF frontmatter stripping
        prot = rlm.rlm.skills.read("protein-glass")
        self.assertEqual(
            prot,
            f"References are relative to {self._prot_dir}.\n\nRun ChimeraX script `scripts/glass.cxc`.",
        )

    def test_read_handles_no_frontmatter_empty_frontmatter_and_missing_file(self) -> None:
        plain_md = self._root / "plain.md"
        plain_md.write_text("Plain body without frontmatter.", encoding="utf-8")
        empty_fm_md = self._root / "empty-fm.md"
        empty_fm_md.write_text("---\n---\nBody after empty delimiters.", encoding="utf-8")
        rlm.rlm.skills._register(
            [
                {
                    "name": "plain",
                    "type": "markdown",
                    "description": "plain",
                    "file_path": str(plain_md),
                    "base_dir": str(self._root),
                },
                {
                    "name": "empty-fm",
                    "type": "markdown",
                    "description": "empty",
                    "file_path": str(empty_fm_md),
                    "base_dir": str(self._root),
                },
                {
                    "name": "gone",
                    "type": "markdown",
                    "description": "gone",
                    "file_path": str(self._root / "does-not-exist.md"),
                    "base_dir": str(self._root),
                },
            ]
        )
        self.assertEqual(
            rlm.rlm.skills.read("plain"),
            f"References are relative to {self._root}.\n\nPlain body without frontmatter.",
        )
        self.assertEqual(
            rlm.rlm.skills.read("empty-fm"),
            f"References are relative to {self._root}.\n\n---\n---\nBody after empty delimiters.",
        )
        with self.assertRaises(FileNotFoundError):
            rlm.rlm.skills.read("gone")


if __name__ == "__main__":
    unittest.main()
