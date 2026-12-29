"""Unit tests for SearXNG Unix-socket and URL support in the websearch skill."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

import websearch
from websearch import websearch as ws_mod


def _http_response(status: int, reason: str, body: bytes, extra_headers: dict[str, str] | None = None) -> bytes:
    headers = {
        "Content-Type": "application/json",
        "Content-Length": str(len(body)),
        "Connection": "close",
    }
    if extra_headers:
        headers.update(extra_headers)
    head = f"HTTP/1.1 {status} {reason}\r\n" + "".join(
        f"{k}: {v}\r\n" for k, v in headers.items()
    ) + "\r\n"
    return head.encode("ascii") + body


class _MockSearxngServer:
    """Minimal asyncio HTTP/1.1 server for Unix socket or loopback TCP tests."""

    def __init__(self, handler):
        self._handler = handler
        self.requests: list[dict] = []
        self._server: asyncio.AbstractServer | None = None

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
            lines = raw.decode("iso-8859-1").split("\r\n")
            method, target, _version = lines[0].split(" ", 2)
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    name, val = line.split(":", 1)
                    headers[name.strip().lower()] = val.strip()
            parts = urlsplit(target)
            req = {
                "method": method,
                "path": parts.path,
                "query": parse_qs(parts.query),
                "headers": headers,
            }
            self.requests.append(req)
            writer.write(self._handler(req))
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    async def start_unix(self, socket_path: str) -> None:
        self._server = await asyncio.start_unix_server(self._handle_client, path=socket_path)

    async def start_tcp(self) -> int:
        self._server = await asyncio.start_server(self._handle_client, host="127.0.0.1", port=0)
        sock = self._server.sockets[0]
        return int(sock.getsockname()[1])

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None


def _clean_env(agent_dir: Path, **overrides: str) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "PRIME_AGENT_SEARXNG_SOCKET",
            "PRIME_AGENT_SEARXNG_URL",
            "PRIME_AGENT_WEBSEARCH_PROVIDER",
            "PRIME_AGENT_WEBSEARCH_TIMEOUT",
            "PRIME_AGENT_WEBSEARCH_NUM_RESULTS",
            "SERPER_API_KEY",
            "YOU_API_KEY",
            "PRIME_AGENT_CODING_AGENT_DIR",
            "PI_CODING_AGENT_DIR",
        }
    }
    env["PRIME_AGENT_CODING_AGENT_DIR"] = str(agent_dir)
    env.update(overrides)
    return env


@unittest.skipUnless(hasattr(os, "getuid"), "Unix domain socket tests require POSIX")
class SearxngSocketTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        # Use /tmp so Unix socket paths stay well under the macOS 104-byte sun_path limit.
        self._tmpdir = tempfile.TemporaryDirectory(prefix="pa-ws-", dir="/tmp")
        self.root = Path(self._tmpdir.name)
        self.agent_dir = self.root / "agent"
        self.agent_dir.mkdir()

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    async def test_unix_socket_search_and_result_formatting(self) -> None:
        payload = {
            "query": "prime agent",
            "infoboxes": [
                {
                    "infobox": "Prime Agent",
                    "content": "Recursive agent harness.",
                    "attributes": [{"label": "Language", "value": "Rust"}],
                }
            ],
            "results": [
                {
                    "title": "Prime Agent Docs",
                    "url": "https://example.com/docs",
                    "content": "Documentation for Prime Agent.",
                },
                {
                    "title": "Second Result",
                    "url": "https://example.com/second",
                    "content": "Second snippet text.",
                },
                {
                    "title": "Third Result",
                    "url": "https://example.com/third",
                    "content": "Should be omitted when num_results=2.",
                },
            ],
        }
        server = _MockSearxngServer(
            lambda _req: _http_response(200, "OK", json.dumps(payload).encode("utf-8"))
        )
        sock_path = str(self.root / "searxng.sock")
        await server.start_unix(sock_path)
        try:
            with patch.dict(
                os.environ,
                _clean_env(self.agent_dir, PRIME_AGENT_SEARXNG_SOCKET=sock_path),
                clear=True,
            ):
                output = await websearch.run("prime agent", num_results=2)
        finally:
            await server.close()

        self.assertEqual(len(server.requests), 1)
        req = server.requests[0]
        self.assertEqual(req["method"], "GET")
        self.assertEqual(req["path"], "/search")
        self.assertEqual(req["query"], {"q": ["prime agent"], "format": ["json"]})
        self.assertEqual(req["headers"].get("accept"), "application/json")

        expected = (
            'Results for query "prime agent":\n\n'
            "Knowledge Graph: Prime Agent\n"
            "Recursive agent harness.\n"
            "Language: Rust\n\n---\n\n"
            "Result 0: Prime Agent Docs\n"
            "URL: https://example.com/docs\n"
            "Documentation for Prime Agent.\n\n---\n\n"
            "Result 1: Second Result\n"
            "URL: https://example.com/second\n"
            "Second snippet text."
        )
        self.assertEqual(output, expected)

    async def test_unix_socket_preview_uses_the_rendered_rows(self) -> None:
        payload = {
            "query": "prime agent",
            "number_of_results": 2,
            "answers": [],
            "corrections": [],
            "infoboxes": [],
            "suggestions": [],
            "unresponsive_engines": [],
            "results": [
                {
                    "title": "  First result  ",
                    "url": "https://example.org/first",
                    "content": "First snippet.",
                    "engine": "brave",
                    "engines": ["brave"],
                    "positions": [1],
                    "score": 1.0,
                    "parsed_url": ["https", "example.org", "/first", "", "", ""],
                    "template": "default.html",
                    "category": "general",
                },
                {
                    "title": "Second result",
                    "url": "http://example.org/second",
                    "content": "Second snippet.",
                },
            ],
        }
        server = _MockSearxngServer(
            lambda _req: _http_response(200, "OK", json.dumps(payload).encode("utf-8"))
        )
        sock_path = str(self.root / "preview.sock")
        await server.start_unix(sock_path)
        expected = (
            'Results for query "prime agent":\n\n'
            "Result 0: First result\nURL: https://example.org/first\nFirst snippet."
            "\n\n---\n\n"
            "Result 1: Second result\nURL: http://example.org/second\nSecond snippet."
        )
        preview = (
            'Results for query "prime agent":\n\n'
            "Result 0: First result\nURL: https://example.org/first"
            "\n\n---\n\n"
            "Result 1: Second result\nURL: http://example.org/second"
        )
        record = Mock()
        broken_record = Mock(side_effect=RuntimeError("observer failed"))
        try:
            with patch.dict(
                os.environ, _clean_env(self.agent_dir, PRIME_AGENT_SEARXNG_SOCKET=sock_path), clear=True
            ):
                with patch.dict(sys.modules, {"rlm.repl": None}):
                    without_hook = await websearch.run("prime agent")
                with patch.dict(sys.modules, {"rlm.repl": SimpleNamespace(_record_web_search=record)}):
                    output = await websearch.run("prime agent", max_output=len(expected))
                with patch.dict(sys.modules, {"rlm.repl": SimpleNamespace(_record_web_search=broken_record)}):
                    after_observer_failure = await websearch.run("prime agent")
        finally:
            await server.close()

        self.assertIs(type(output), str)
        self.assertEqual(without_hook, expected)
        self.assertEqual(output, expected)
        self.assertEqual(after_observer_failure, expected)
        record.assert_called_once_with(output, preview, 2)
        broken_record.assert_called_once_with(after_observer_failure, preview, 2)
        self.assertIs(record.call_args.args[0], output)
        self.assertEqual(len(server.requests), 3)

    async def test_unix_socket_preview_rejects_incomplete_or_ambiguous_sources(self) -> None:
        row = {"title": "A page", "url": "https://example.org/page", "content": "A snippet."}
        many = [dict(row, title=f"Page {index}") for index in range(21)]
        cases = [
            ("empty", {"results": []}, "q", {}),
            ("malformed results", {"results": "not a list"}, "q", {}),
            ("too many", {"results": many}, "q", {"num_results": 21}),
            ("dropped invalid row", {"results": [row, None]}, "q", {"num_results": 1}),
            ("diagnostic after limit", {"results": [row, dict(row, error="partial")]}, "q", {"num_results": 1}),
            ("empty title", {"results": [dict(row, title="")]}, "q", {}),
            ("multiline title", {"results": [dict(row, title="Page\nwarning")]}, "q", {}),
            ("missing URL", {"results": [dict(row, url="")]}, "q", {}),
            ("non-HTTP URL", {"results": [dict(row, url="ftp://example.org/page")]}, "q", {}),
            ("multiline URL", {"results": [dict(row, url="https://example.org/\nwarning")]}, "q", {}),
            ("multiline snippet", {"results": [dict(row, content="snippet\nwarning")]}, "q", {}),
            ("multiline query", {"results": [row]}, "q\nwarning", {}),
            ("infobox", {"results": [row], "infoboxes": [{"infobox": "Card"}]}, "q", {}),
            ("hidden infobox", {"results": [row], "infoboxes": [{}]}, "q", {}),
            ("people ask", {"results": [row], "peopleAlsoAsk": [{"question": "Why?"}]}, "q", {}),
            ("unknown diagnostic", {"results": [row], "warnings": ["partial"]}, "q", {}),
            ("partial engine", {"results": [row], "unresponsive_engines": [["brave", "timeout"]]}, "q", {}),
            ("row diagnostic", {"results": [dict(row, error="partial")]}, "q", {}),
            ("malformed metadata", {"results": [dict(row, engines="brave")]}, "q", {}),
            ("truncated output", {"results": [row]}, "q", {"max_output": 30}),
        ]
        current = {"payload": {}}
        server = _MockSearxngServer(
            lambda _req: current.get("response")
            or _http_response(200, "OK", json.dumps(current["payload"]).encode("utf-8"))
        )
        sock_path = str(self.root / "rejected.sock")
        await server.start_unix(sock_path)
        record = Mock()
        try:
            with patch.dict(
                os.environ, _clean_env(self.agent_dir, PRIME_AGENT_SEARXNG_SOCKET=sock_path), clear=True
            ):
                current["payload"] = {"results": [row, row]}
                with patch.dict(sys.modules, {"rlm.repl": SimpleNamespace(_record_web_search=record)}):
                    first = await websearch.run("q", num_results=1)
                record.assert_called_once_with(
                    first, 'Results for query "q":\n\nResult 0: A page\nURL: https://example.org/page', 1
                )
                record.reset_mock()
                current["payload"] = {"results": many[:20]}
                with patch.dict(sys.modules, {"rlm.repl": SimpleNamespace(_record_web_search=record)}):
                    complete = await websearch.run("q", num_results=20)
                self.assertEqual(record.call_args.args[0], complete)
                self.assertEqual(record.call_args.args[2], 20)
                for label, payload, query, kwargs in cases:
                    with self.subTest(case=label):
                        current["payload"] = payload
                        record.reset_mock()
                        with patch.dict(sys.modules, {"rlm.repl": None}):
                            without_hook = await websearch.run(query, **kwargs)
                        with patch.dict(sys.modules, {"rlm.repl": SimpleNamespace(_record_web_search=record)}):
                            output = await websearch.run(query, **kwargs)
                        self.assertIs(type(output), str)
                        self.assertEqual(output, without_hook)
                        record.assert_not_called()
                current["response"] = _http_response(500, "Internal Server Error", b"boom")
                record.reset_mock()
                with patch.dict(sys.modules, {"rlm.repl": SimpleNamespace(_record_web_search=record)}):
                    error = await websearch.run("q")
                self.assertIn("search error (500)", error)
                record.assert_not_called()
        finally:
            await server.close()

    async def test_http_providers_preview_only_clean_structured_results(self) -> None:
        import httpx

        cases = [
            (
                {"SERPER_API_KEY": "test-key"},
                {
                    "searchParameters": {"q": "q", "type": "search", "engine": "google", "num": 10},
                    "organic": [{"title": "Page", "link": "https://example.org/page", "snippet": "Snippet.", "position": 1}],
                    "credits": 1,
                },
            ),
            (
                {"PRIME_AGENT_WEBSEARCH_PROVIDER": "eco", "YOU_API_KEY": "test-key"},
                {"results": {"web": [{"title": "Page", "url": "https://example.org/page", "description": "Snippet."}]}},
            ),
        ]
        client = httpx.AsyncClient
        expected = 'Results for query "q":\n\nResult 0: Page\nURL: https://example.org/page\nSnippet.'
        preview = 'Results for query "q":\n\nResult 0: Page\nURL: https://example.org/page'
        for env, payload in cases:
            for diagnostic in ("none", "warning", "people"):
                with self.subTest(provider=env, diagnostic=diagnostic):
                    extra = {
                        "none": {},
                        "warning": {"warnings": ["partial"]},
                        "people": {"peopleAlsoAsk": [{"question": "Why?", "snippet": "Because."}]},
                    }[diagnostic]
                    response = dict(payload, **extra)
                    transport = httpx.MockTransport(lambda _req: httpx.Response(200, json=response))
                    record = Mock()
                    with (
                        patch.dict(os.environ, _clean_env(self.agent_dir, **env), clear=True),
                        patch.dict(sys.modules, {"rlm.repl": SimpleNamespace(_record_web_search=record)}),
                        patch.object(httpx, "AsyncClient", side_effect=lambda *a, **kw: client(*a, transport=transport, **kw)),
                    ):
                        output = await websearch.run("q")
                    self.assertIs(type(output), str)
                    expected_output = expected
                    if diagnostic == "people" and "SERPER_API_KEY" in env:
                        expected_output += "\n\n---\n\nPeople Also Ask:\nQ: Why?\nA: Because."
                    self.assertEqual(output, expected_output)
                    if diagnostic != "none":
                        record.assert_not_called()
                    else:
                        record.assert_called_once_with(output, preview, 1)

    async def test_unix_socket_empty_results_and_max_output(self) -> None:
        server = _MockSearxngServer(
            lambda _req: _http_response(200, "OK", json.dumps({"results": []}).encode("utf-8"))
        )
        sock_path = str(self.root / "empty.sock")
        await server.start_unix(sock_path)
        try:
            with patch.dict(
                os.environ,
                _clean_env(self.agent_dir, PRIME_AGENT_SEARXNG_SOCKET=sock_path),
                clear=True,
            ):
                empty = await websearch.run("nothing here")
                truncated = await websearch.run("nothing here", max_output=60)
        finally:
            await server.close()

        self.assertEqual(
            empty,
            'Results for query "nothing here":\n\nNo results returned for query: nothing here',
        )
        self.assertLessEqual(len(truncated), 60)
        self.assertIn("output truncated", truncated)

    async def test_settings_json_socket_used_when_env_unset_and_env_takes_precedence(self) -> None:
        settings_sock = str(self.root / "settings.sock")
        env_sock = str(self.root / "env.sock")

        settings_server = _MockSearxngServer(
            lambda _req: _http_response(
                200,
                "OK",
                json.dumps(
                    {"results": [{"title": "From Settings", "url": "https://s.example", "content": "ok"}]}
                ).encode("utf-8"),
            )
        )
        env_server = _MockSearxngServer(
            lambda _req: _http_response(
                200,
                "OK",
                json.dumps(
                    {"results": [{"title": "From Env", "url": "https://e.example", "content": "ok"}]}
                ).encode("utf-8"),
            )
        )
        await settings_server.start_unix(settings_sock)
        await env_server.start_unix(env_sock)
        (self.agent_dir / "settings.json").write_text(
            json.dumps({"websearch": {"searxngSocket": settings_sock}})
        )
        try:
            with patch.dict(os.environ, _clean_env(self.agent_dir), clear=True):
                from_settings = await websearch.run("hello")
            with patch.dict(
                os.environ,
                _clean_env(self.agent_dir, PRIME_AGENT_SEARXNG_SOCKET=env_sock),
                clear=True,
            ):
                from_env = await websearch.run("hello")
        finally:
            await settings_server.close()
            await env_server.close()

        self.assertIn("Result 0: From Settings", from_settings)
        self.assertIn("Result 0: From Env", from_env)
        self.assertEqual(len(settings_server.requests), 1)
        self.assertEqual(len(env_server.requests), 1)

    async def test_searxng_http_url_backend(self) -> None:
        server = _MockSearxngServer(
            lambda _req: _http_response(
                200,
                "OK",
                json.dumps(
                    {"results": [{"title": "Local HTTP", "url": "https://h.example", "content": "via tcp"}]}
                ).encode("utf-8"),
            )
        )
        port = await server.start_tcp()
        try:
            with patch.dict(
                os.environ,
                _clean_env(self.agent_dir, PRIME_AGENT_SEARXNG_URL=f"http://127.0.0.1:{port}/"),
                clear=True,
            ):
                output = await websearch.run("local tcp")
            with patch.dict(
                os.environ,
                _clean_env(self.agent_dir, PRIME_AGENT_SEARXNG_URL="file:///etc/passwd"),
                clear=True,
            ):
                bad_url = await websearch.run("bad")
        finally:
            await server.close()

        self.assertIn("Result 0: Local HTTP", output)
        self.assertEqual(server.requests[0]["query"], {"q": ["local tcp"], "format": ["json"]})
        self.assertIn("Error searching for 'bad': Invalid SearXNG URL", bad_url)

    async def test_socket_safety_rejects_non_socket_symlink_and_wrong_owner(self) -> None:
        regular_file = self.root / "not-a-socket"
        regular_file.write_text("hello")
        with patch.dict(
            os.environ,
            _clean_env(self.agent_dir, PRIME_AGENT_SEARXNG_SOCKET=str(regular_file)),
            clear=True,
        ):
            reg_out = await websearch.run("q")
        self.assertIn("not a Unix domain socket", reg_out)

        real_sock = self.root / "real.sock"
        server = _MockSearxngServer(
            lambda _req: _http_response(200, "OK", json.dumps({"results": []}).encode("utf-8"))
        )
        await server.start_unix(str(real_sock))
        link_sock = self.root / "link.sock"
        link_sock.symlink_to(real_sock)
        try:
            with patch.dict(
                os.environ,
                _clean_env(self.agent_dir, PRIME_AGENT_SEARXNG_SOCKET=str(link_sock)),
                clear=True,
            ):
                link_out = await websearch.run("q")
            self.assertIn("not a Unix domain socket", link_out)
            self.assertEqual(server.requests, [])

            fake_stat = SimpleNamespace(st_mode=stat.S_IFSOCK | 0o600, st_uid=os.getuid() + 1)
            with (
                patch.dict(
                    os.environ,
                    _clean_env(self.agent_dir, PRIME_AGENT_SEARXNG_SOCKET=str(real_sock)),
                    clear=True,
                ),
                patch.object(ws_mod.os, "lstat", return_value=fake_stat),
            ):
                owner_out = await websearch.run("q")
            self.assertIn("socket owner uid", owner_out)
            self.assertEqual(server.requests, [])
        finally:
            await server.close()

    async def test_graceful_errors_when_socket_unreachable_or_server_errors(self) -> None:
        missing = str(self.root / "does-not-exist.sock")
        with patch.dict(
            os.environ,
            _clean_env(self.agent_dir, PRIME_AGENT_SEARXNG_SOCKET=missing),
            clear=True,
        ):
            missing_out = await websearch.run("q")
        self.assertIn("Error searching for 'q': SearXNG socket is unreachable", missing_out)

        # Closed server leaves a stale socket inode (or ECONNREFUSED).
        stale_sock = str(self.root / "stale.sock")
        stale_server = _MockSearxngServer(lambda _req: _http_response(200, "OK", b"{}"))
        await stale_server.start_unix(stale_sock)
        await stale_server.close()
        with patch.dict(
            os.environ,
            _clean_env(self.agent_dir, PRIME_AGENT_SEARXNG_SOCKET=stale_sock),
            clear=True,
        ):
            stale_out = await websearch.run("q")
        self.assertIn("Error searching for 'q':", stale_out)

        # HTTP 500, invalid JSON, and 302 redirect all degrade cleanly.
        for label, response_bytes, expected_fragment in [
            ("500", _http_response(500, "Internal Server Error", b"boom"), "search error (500)"),
            ("badjson", _http_response(200, "OK", b"not-json"), "returned invalid JSON"),
            (
                "redirect",
                _http_response(302, "Found", b"", {"Location": "https://evil.example/"}),
                "search error (302)",
            ),
        ]:
            sock_path = str(self.root / f"{label}.sock")
            srv = _MockSearxngServer(lambda _req, resp=response_bytes: resp)
            await srv.start_unix(sock_path)
            try:
                with patch.dict(
                    os.environ,
                    _clean_env(self.agent_dir, PRIME_AGENT_SEARXNG_SOCKET=sock_path),
                    clear=True,
                ):
                    out = await websearch.run("q")
            finally:
                await srv.close()
            self.assertIn(expected_fragment, out, msg=f"case={label}, out={out!r}")

    async def test_default_behavior_untouched_when_unconfigured(self) -> None:
        with patch.dict(os.environ, _clean_env(self.agent_dir), clear=True):
            no_key_serper = await websearch.run("rust")
        self.assertIn("Web search is not set up yet: no Serper API key is configured.", no_key_serper)

        with patch.dict(
            os.environ,
            _clean_env(self.agent_dir, PRIME_AGENT_WEBSEARCH_PROVIDER="eco"),
            clear=True,
        ):
            no_key_eco = await websearch.run("rust")
        self.assertIn(
            "Web search is not set up yet: no You.com Eco API key is configured.", no_key_eco
        )

        mock_serper = AsyncMock(
            return_value=ws_mod._Rendered("Result 0: Serper Hit\nURL: https://serper.example", None)
        )
        with (
            patch.dict(
                os.environ,
                _clean_env(self.agent_dir, SERPER_API_KEY="test-key"),
                clear=True,
            ),
            patch.object(ws_mod, "_fetch_serper", mock_serper),
        ):
            serper_out = await websearch.run("rust", timeout=12, num_results=3)

        mock_serper.assert_awaited_once_with("rust", "test-key", timeout=12, num_results=3)
        self.assertEqual(
            serper_out,
            'Results for query "rust":\n\nResult 0: Serper Hit\nURL: https://serper.example',
        )


if __name__ == "__main__":
    unittest.main()
