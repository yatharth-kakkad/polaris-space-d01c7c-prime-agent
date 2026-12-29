import copy
import json
import os
import unittest
from unittest.mock import patch

from rlm._search import rg_mode, rg_summary


def _elapsed():
    return {"secs": 0, "nanos": 1000, "human": "0.000001s"}


def _stats(searches, searches_with_match, matched_lines, matches, bytes_searched):
    return {
        "elapsed": _elapsed(),
        "searches": searches,
        "searches_with_match": searches_with_match,
        "bytes_searched": bytes_searched,
        "bytes_printed": 100,
        "matched_lines": matched_lines,
        "matches": matches,
    }


def _events():
    one = {"text": "one.rs"}
    two = {"text": "two.py"}
    return [
        {"type": "begin", "data": {"path": one}},
        {"type": "match", "data": {
            "path": one,
            "lines": {"text": "needle and needle\n"},
            "line_number": 1,
            "absolute_offset": 0,
            "submatches": [
                {"match": {"text": "needle"}, "start": 0, "end": 6},
                {"match": {"text": "needle"}, "start": 11, "end": 17},
            ],
        }},
        {"type": "end", "data": {
            "path": one,
            "binary_offset": None,
            "stats": _stats(1, 1, 1, 2, 18),
        }},
        {"type": "begin", "data": {"path": two}},
        {"type": "match", "data": {
            "path": two,
            "lines": {"text": "needle λ\n"},
            "line_number": 1,
            "absolute_offset": 0,
            "submatches": [{"match": {"text": "needle"}, "start": 0, "end": 6}],
        }},
        {"type": "end", "data": {
            "path": two,
            "binary_offset": None,
            "stats": _stats(1, 1, 1, 1, 10),
        }},
        {"type": "summary", "data": {
            "elapsed_total": _elapsed(),
            "stats": _stats(2, 2, 2, 3, 28),
        }},
    ]


def _stream(events):
    return "".join(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n" for event in events)


class RipgrepModeTest(unittest.TestCase):
    def test_literal_direct_searches(self):
        commands = {
            "rg -n needle .": "lines",
            "rg -n -H needle search.txt": "lines",
            "rg -nH 'needle|other' .": "lines",
            "rg -n -- '-needle' .": "lines",
            "rg -n -e 'needle|other' -- search.txt": "lines",
            "rg -n --regexp='needle|other' --glob='*.rs' .": "lines",
            "/path/to/rg --no-config --line-number --with-filename -g '*.rs' 'fn main' ./src": "lines",
            'rg -n "\\d+" .': "lines",
            "rg --json -g '*.py' needle .": "json",
            "rg --json --no-config --sort path needle .": "json",
            "rg -nH --color never --no-heading needle src": "lines",
        }
        for command, expected in commands.items():
            with self.subTest(command=command):
                self.assertEqual(rg_mode(command, configured=False), expected)

    def test_shell_expansion_compound_commands_and_non_search_flags_are_rejected(self):
        commands = [
            "rg -n needle . | cat",
            "rg -n needle . || true",
            "rg -n needle .; echo done",
            "rg -n needle . > output",
            "rg -n needle . # comment",
            "rg -n needle .\ntrue",
            "RIPGREP_CONFIG_PATH=x rg -n needle .",
            "env rg -n needle .",
            "printf 'a:1:needle\\n'",
            "/path/to/fake-rg -n needle .",
            "rg -n $PATTERN .",
            'rg -n "$(echo needle)" .',
            "rg -n `echo needle` .",
            "rg -n needle *.rs",
            "rg -n needle -",
            "rg -n needle /dev/stdin",
            "rg -n needle /proc/self/fd/0",
            "rg -n --count needle .",
            "rg -n --max-count 1 needle .",
            "rg -n --max-columns 10 needle .",
            "rg -n --quiet needle .",
            "rg -n --no-messages needle .",
            "rg --json --context 2 needle .",
            "rg --json --sort --quiet needle .",
            "rg -n --color always needle .",
            "rg -n -g --max-count 1 needle .",
            "rg -n -e --quiet needle .",
            "rg needle .",
        ]
        for command in commands:
            with self.subTest(command=command):
                self.assertIsNone(rg_mode(command, configured=False))

    def test_child_config_snapshot_and_standalone_environment(self):
        self.assertIsNone(rg_mode("rg -n needle .", configured=True))
        self.assertEqual(rg_mode("rg --no-config -n needle .", configured=True), "lines")
        with patch.dict(os.environ, {"RIPGREP_CONFIG_PATH": "rg.conf"}):
            self.assertIsNone(rg_mode("rg -n needle ."))
            self.assertEqual(rg_mode("rg --no-config -n needle ."), "lines")
            self.assertEqual(rg_mode("rg -n needle .", configured=False), "lines")


class RipgrepSummaryTest(unittest.TestCase):
    def test_lines_count_rows_and_distinct_paths_and_keep_first_three(self):
        output = (
            "one.rs:2:needle: λ\n"
            "two.py:1:other needle\n"
            "two.py:3:third\n"
            "two.py:5:fourth\n"
        )
        self.assertEqual(
            rg_summary("lines", output),
            (4, 2, "one.rs:2:needle: λ\ntwo.py:1:other needle\ntwo.py:3:third"),
        )

    def test_lines_reject_ambiguous_or_unsafe_output(self):
        outputs = [
            "",
            "one.rs:1:needle",
            "one.rs:0:needle\n",
            "one.rs:01:needle\n",
            "one.rs:1:2:ambiguous\n",
            "one.rs:1:value:42:ambiguous\n",
            "12:3:could be single-file output\n",
            "one:part.rs:1:needle\n",
            "one.rs:1:needle\n\n",
            "one.rs:1:needle\nrg: Permission denied\n",
            "one.rs:1: binary file matches\n",
            "one.rs:1: Permission denied (os error 13)\n",
            "one.rs:1:\x1b[31mneedle\n",
            "one.rs:1:\tneedle\n",
            "one.rs:1:\u202eneedle\n",
            "one.rs:1:" + "x" * 12288 + "\n",
        ]
        for output in outputs:
            with self.subTest(output=repr(output[:100])):
                self.assertIsNone(rg_summary("lines", output))
        self.assertIsNone(rg_summary("other", "one.rs:1:needle\n"))

    def test_preview_is_utf8_bounded_without_losing_original_counts(self):
        output = "file.rs:1:" + "😀" * 1100 + "\nfile.rs:2:needle\n"
        result = rg_summary("lines", output)
        self.assertIsNotNone(result)
        self.assertEqual(result[:2], (2, 1))
        first, second = result[2].split("\n")
        self.assertLessEqual(len(first.encode("utf-8")), 1024)
        self.assertTrue(first.endswith("…"))
        self.assertEqual(second, "file.rs:2:needle")

    def test_json_counts_matched_lines_not_submatches(self):
        self.assertEqual(
            rg_summary("json", _stream(_events())),
            (2, 2, "one.rs:1:needle and needle\ntwo.py:1:needle λ"),
        )

    def test_json_rejects_partial_binary_byte_only_and_inconsistent_events(self):
        original = _events()
        variants = [original[:-1], original[:2] + original[3:], original + [original[-1]]]

        for index, field, value in [
            (2, "binary_offset", 5),
            (1, "path", {"bytes": "b25lLnJz"}),
            (1, "lines", {"bytes": "bmVlZGxl"}),
            (1, "line_number", 0),
            (1, "absolute_offset", -1),
        ]:
            events = copy.deepcopy(original)
            events[index]["data"][field] = value
            variants.append(events)

        events = copy.deepcopy(original)
        events[1]["data"]["submatches"][0]["match"] = {"bytes": "bmVlZGxl"}
        variants.append(events)
        events = copy.deepcopy(original)
        events[1]["data"]["submatches"][0]["end"] = 5
        variants.append(events)
        events = copy.deepcopy(original)
        events[2]["data"]["stats"]["matches"] = 1
        variants.append(events)
        events = copy.deepcopy(original)
        events[-1]["data"]["stats"]["matched_lines"] = 3
        variants.append(events)
        events = copy.deepcopy(original)
        events[4]["data"]["lines"]["text"] = "needle \x1b\n"
        variants.append(events)

        for events in variants:
            with self.subTest(events=events):
                self.assertIsNone(rg_summary("json", _stream(events)))
        stream = _stream(original)
        self.assertIsNone(rg_summary("json", stream[:-1]))
        self.assertIsNone(rg_summary("json", stream + "rg: Permission denied\n"))
        self.assertIsNone(rg_summary("json", stream.replace('"type":"begin"', '"type":"begin","type":"begin"', 1)))


if __name__ == "__main__":
    unittest.main()
