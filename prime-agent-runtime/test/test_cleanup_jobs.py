"""Exercise discovery and writer leases across real POSIX shell lifetimes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shlex
import shutil
import signal
import stat
import sys
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import rlm


@unittest.skipUnless(os.name == "posix", "saved shell cleanup requires POSIX descriptors")
class CleanupJobsTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        agent = root / "agent"
        agent.mkdir(mode=0o700)
        self.project = root / "project λ"
        self.project.mkdir()
        self.enterContext(chdir(self.project))
        self.store = agent / "build-outputs" / "v2"
        self.owned = self.store / "owned"
        self.observed = self.store / "observed"
        self.enterContext(patch.dict(os.environ, {
            "PRIME_AGENT_CODING_AGENT_DIR": str(agent), "RLM_SESSION_ID": "saved",
            "PRIME_AGENT_INTERNAL_ORPHAN_PROCESS_JOURNAL": str(root / "journal.jsonl"),
            "PRIME_AGENT_KERNEL_OWNER_PID": "", "PRIME_AGENT_BASH_COMMAND_PREFIX": "",
        }))
        for key in (
            "PRIME_BUILD_OUT", "CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR", "CDPATH", "ENV", "BASH_ENV",
        ):
            os.environ.pop(key, None)

    def observation(self, path):
        key = hashlib.sha256(f"saved\0{path}".encode()).hexdigest()
        file = self.observed / f"{key}.json"
        self.assertEqual(stat.S_IMODE(file.stat().st_mode), 0o600)
        return json.loads(file.read_bytes())

    def gate(self, name="gate"):
        os.mkfifo(name)
        fd = os.open(name, os.O_RDWR | os.O_NONBLOCK)
        self.addCleanup(os.close, fd)
        return fd

    async def wait_for(self, predicate):
        async with asyncio.timeout(10):
            while not predicate():
                await asyncio.sleep(0.01)

    async def stop(self, handle):
        if handle.running:
            handle.kill(signal.SIGKILL)
            await asyncio.wait_for(handle._wait_reaped(), timeout=10)

    @unittest.skipUnless(shutil.which("cargo"), "requires Cargo to create a real incremental cache")
    async def test_literal_nested_cargo_keeps_the_existing_new_cache_proof(self):
        inner = self.project / "inner λ"
        (inner / "src").mkdir(parents=True)
        (inner / "src/lib.rs").write_text("pub fn build() {}\n")
        (inner / "Cargo.toml").write_text(
            '[package]\nname = "cache-proof"\nversion = "0.1.0"\nedition = "2021"\n[workspace]\n'
        )
        with patch.dict(os.environ, CARGO_HOME=str(self.project / "cargo-home"), CARGO_INCREMENTAL="1"):
            result = await rlm.bash('cd "inner λ" && cargo check --offline --quiet -j 1')
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertFalse((self.store.parent / "v1/generated").exists())
        receipt, = (self.store / "generated").glob("*.json")
        self.assertEqual(json.loads(receipt.read_bytes())["project"], str(inner))
        row = self.observation(inner)
        self.assertEqual(json.loads(receipt.read_bytes())["jobId"], row["jobId"])
        self.assertRegex(row["jobId"], r"^[0-9a-f]{32}$")
        self.assertGreater(row["updatedAt"], 0)
        self.assertEqual(row, {
            "version": 2, "session": "saved", "jobId": row["jobId"], "project": str(self.project),
            "path": str(inner), "device": inner.stat().st_dev, "inode": inner.stat().st_ino,
            "kind": "project", "state": "finished", "updatedAt": row["updatedAt"],
            "pid": os.getpid(), "processStart": rlm.cleanup._kernel_start(os.getpid()),
        })

    async def test_reused_release_and_custom_destinations_remain_discovery_only(self):
        first, second = self.project / "first", self.project / "second"
        reused = first / "existing cache/release"
        reused.mkdir(parents=True)
        second.mkdir()
        (first / "Cargo.toml").touch()
        result = await rlm.bash(
            'cd first && export CARGO_TARGET_DIR="existing cache" && '
            'mkdir -p target/debug/incremental target/release && '
            'touch target/CACHEDIR.TAG target/debug/.cargo-lock "$CARGO_TARGET_DIR/release/new"; '
            'cd ../second && sh -c \'mkdir -p "$2" "$4" "${5#*=}"\' '
            'stage --target-dir "custom target" --out-dir pkg --outDir=bundle'
        )
        self.assertEqual((result.output, result.exit_code), ("", 0))
        expected = {
            reused: "release", reused.parent: "target", first / "target/release": "release",
            second / "custom target": "target", second / "pkg": "output", second / "bundle": "output",
        }
        rows = {path: self.observation(path) for path in expected}
        self.assertEqual({path: row["kind"] for path, row in rows.items()}, expected)
        self.assertEqual({row["jobId"] for row in rows.values()}, {self.observation(first)["jobId"]})
        self.assertFalse(self.owned.exists())
        self.assertFalse((self.store.parent / "v1/generated").exists())
        self.assertFalse((self.store / "generated").exists())

    async def test_dynamic_completion_cwd_and_redirected_output(self):
        inner = self.project / "nested"
        inner.mkdir()
        elsewhere = self.project / "external"
        elsewhere.mkdir()
        (inner / "target").symlink_to(elsewhere)
        with patch.dict(os.environ, {"DEST": str(inner)}):
            result = await rlm.bash(
                'cd "$DEST" && mkdir -p dist && printf exact; PWD=/; command() { :; }; '
                'if [ -n "${BASH_VERSION-}" ]; then readonly -f command; fi; false'
            )
        self.assertEqual((result.output, result.exit_code), ("exact", 1))
        row = self.observation(inner / "dist")
        self.assertEqual((row["kind"], row["state"]), ("output", "finished"))
        seen = {json.loads(p.read_bytes())["path"] for p in self.observed.glob("*.json")}
        self.assertFalse({str(elsewhere), str(inner / "target")} & seen)

    async def test_before_first_write_and_stale_completion(self):
        gate = self.gate()
        inner = self.project / "shared"
        inner.mkdir()
        first = rlm.bash("cd shared && read -r go < ../gate && mkdir -p target/release")
        self.addAsyncCleanup(self.stop, first)
        self.assertEqual(self.observation(inner)["state"], "running")
        self.assertFalse((inner / "target").exists())
        await rlm.bash("cd shared && mkdir -p target/release")
        latest = self.observation(inner)
        self.assertEqual(latest["state"], "finished")
        intent, = (self.store / "writers").glob("*.json")
        self.assertIn(str(inner), json.loads(intent.read_bytes())["paths"])
        os.write(gate, b"go\n")
        self.assertEqual((await first).exit_code, 0)
        self.assertFalse(intent.exists())
        self.assertEqual(self.observation(inner), latest)
        self.assertEqual(self.observation(inner / "target/release")["jobId"], latest["jobId"])

    async def test_managed_release_waits_for_the_background_writer(self):
        gate = self.gate()
        (self.project / "inner").mkdir()
        handle = rlm.bash(
            'cd inner && printf foreground; '
            '(read -r go < ../gate && printf late > "${PRIME_BUILD_OUT}/result") &'
        )
        self.addAsyncCleanup(self.stop, handle)
        result = await asyncio.wait_for(handle, timeout=10)
        self.assertEqual((result.output, result.exit_code), ("foreground", 0))
        owner, = self.owned.glob("*/owner.json")
        self.assertEqual(json.loads(owner.read_bytes())["state"], "active")
        # The second independent job must not inherit the first job's private lease.
        next_gate = self.gate("other")
        other = rlm.bash('read -r go < other && printf other > "$PRIME_BUILD_OUT/result"')
        self.addAsyncCleanup(self.stop, other)
        os.write(gate, b"go\n")
        await self.wait_for(lambda: json.loads(owner.read_bytes())["state"] != "active")
        self.assertEqual(json.loads(owner.read_bytes())["state"], "released")
        self.assertEqual((owner.parent / "sealed/result").read_bytes(), b"late")
        os.write(next_gate, b"go\n")
        self.assertEqual((await other).exit_code, 0)
        other_owner, = set(self.owned.glob("*/owner.json")) - {owner}
        self.assertEqual(json.loads(other_owner.read_bytes())["state"], "released")
        self.assertEqual((other_owner.parent / "sealed/result").read_bytes(), b"other")

    async def test_failure_of_an_earlier_background_writer_blocks_the_whole_job(self):
        first, second = self.gate(), self.gate("other")
        handle = rlm.bash(
            'printf foreground; '
            '(read -r go < gate && printf partial > "$PRIME_BUILD_OUT/result"; exit 7) & '
            '(read -r go < other && printf last > "$PRIME_BUILD_OUT/other") &'
        )
        self.addAsyncCleanup(self.stop, handle)
        result = await asyncio.wait_for(handle, timeout=10)
        self.assertEqual((result.output, result.exit_code), ("foreground", 0))
        owner, = self.owned.glob("*/owner.json")
        os.write(first, b"go\n")
        await self.wait_for((owner.parent / "data/result").exists)
        os.write(second, b"go\n")
        await self.wait_for(lambda: json.loads(owner.read_bytes())["state"] != "active")
        self.assertEqual(json.loads(owner.read_bytes())["state"], "blocked")
        self.assertEqual((owner.parent / "data/other").read_bytes(), b"last")
        self.assertEqual(handle.poll(), result)

    async def test_forced_group_reap_never_releases_output_or_relabels_foreground(self):
        self.gate()
        handle = rlm.bash('printf partial > "$PRIME_BUILD_OUT/result"; read -r go < gate & exit 0')
        self.addAsyncCleanup(self.stop, handle)
        result = await asyncio.wait_for(handle, timeout=10)
        self.assertEqual((result.exit_code, handle._stopped), (0, False))
        owner, = self.owned.glob("*/owner.json")
        self.assertEqual(json.loads(owner.read_bytes())["state"], "blocked")

    async def test_signal_handled_as_success_still_blocks_managed_output(self):
        self.gate()
        handle = rlm.bash('trap "exit 0" TERM; printf ready; read -r go < gate; touch "$PRIME_BUILD_OUT/end"')
        self.addAsyncCleanup(self.stop, handle)
        await self.wait_for(lambda: handle.output() == "ready")
        handle.kill()
        self.assertEqual((await asyncio.wait_for(handle, timeout=10)).exit_code, 0)
        owner, = self.owned.glob("*/owner.json")
        self.assertEqual(json.loads(owner.read_bytes())["state"], "blocked")

    async def test_failed_or_unlaunched_managed_output_is_blocked(self):
        result = await rlm.bash('printf partial > "$PRIME_BUILD_OUT/result"; exit 7')
        self.assertEqual((result.output, result.exit_code), ("", 7))
        with patch.dict(os.environ, PRIME_AGENT_KERNEL_OWNER_PID="invalid"):
            with self.assertRaisesRegex(RuntimeError, "journal"):
                rlm.bash('printf never > "$PRIME_BUILD_OUT/result"')
        owners = list(self.owned.glob("*/owner.json"))
        self.assertEqual([json.loads(p.read_bytes())["state"] for p in owners], ["blocked", "blocked"])
        self.assertEqual([p.read_bytes() for p in self.owned.glob("*/data/result")], [b"partial"])

    async def test_output_expansion_requires_a_nonempty_destination_before_launch(self):
        for session, path, persistent in (("", None, False), ("saved", "", False), ("saved", None, True)):
            with self.subTest(session=session, path=path, persistent=persistent), patch.dict(
                os.environ, RLM_SESSION_ID=session,
            ):
                if path is not None:
                    os.environ["PRIME_BUILD_OUT"] = path
                with self.assertRaisesRegex(RuntimeError, "PRIME_BUILD_OUT"):
                    await rlm.bash('printf "%s" "${PRIME_BUILD_OUT}/file" > ran', persistent=persistent)
                self.assertFalse((self.project / "ran").exists())

    async def test_noop_literal_and_caller_provided_output_never_create_owned_data(self):
        await rlm.bash('true')
        literal = await rlm.bash("printf '%s' '$PRIME_BUILD_OUT' # ${PRIME_BUILD_OUT}")
        self.assertEqual(literal.output, "$PRIME_BUILD_OUT")
        self.assertFalse(self.store.exists())
        with patch.dict(os.environ, PRIME_BUILD_OUT=str(self.project)):
            for persistent, suffix, expected in ((False, "", 0), (True, "; false", 1)):
                with self.subTest(persistent=persistent):
                    result = await rlm.bash('printf kept > "$PRIME_BUILD_OUT/result"' + suffix, persistent=persistent)
                    self.assertEqual(result.exit_code, expected)
                    self.assertEqual((self.project / "result").read_bytes(), b"kept")
                    row = self.observation(self.project)
                    self.assertEqual((row["kind"], row["state"]), ("output", "finished"))
        self.assertFalse(self.owned.exists())

    async def test_scratch_lease_reaches_both_shells_including_the_persistent_runner(self):
        gate = self.gate()
        worker = """
import os, sys
owner = os.stat(sys.argv[1])
for name in os.listdir('/dev/fd'):
    if not name.isdecimal() or int(name) < 10:
        continue
    try:
        if os.path.samestat(os.fstat(int(name)), owner):
            os.close(int(name))
            print('leased', flush=True)
            with open('gate') as gate:
                gate.readline()
            break
    except OSError:
        continue
else:
    raise SystemExit('missing owner lease')
"""
        for persistent in (False, True):
            with self.subTest(persistent=persistent):
                with self.assertRaises(PermissionError):
                    with rlm.cleanup.scratch("lease") as data:
                        command = "mkdir -p target/release && exec " + shlex.join(
                            [sys.executable, "-c", worker, str(data.parent)]
                        )
                        handle = rlm.bash(command, persistent=persistent)
                        self.addAsyncCleanup(self.stop, handle)
                        await self.wait_for(lambda: handle.output() or not handle.running)
                        self.assertEqual(handle.output(), "leased\n")
                        row = self.observation(self.project)
                        self.assertEqual((row["state"], row["pid"]), ("running", handle.pid if persistent else os.getpid()))
                owner = json.loads((data.parent / "owner.json").read_bytes())
                self.assertEqual((owner["state"], owner["reason"]), ("blocked", "writer_busy"))
                os.write(gate, b"go\n")
                self.assertEqual((await handle).exit_code, 0)
                self.assertEqual(self.observation(self.project / "target/release")["state"], "finished")
