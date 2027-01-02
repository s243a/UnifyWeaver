#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Offline adversarial tests; no SWI installation or real dumps required."""
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import circuit_fixture_pilot as p


def case(kind, name):
    state = {"tables": {"heap": [0, 1]}, "wires": {"fail": 0, "incomplete": 0, "done": 0}, "status": "ok"}
    row = {"name": name, "decls": {"tables": [{"name": "heap", "size": 2, "grid": [0, 3]}],
                                   "wires": [{"name": "fail", "grid": [0, 1]}]},
           "state0": state, "ops": [{"op": "affine", "out": "x", "bias": 0, "terms": [{"w": 1, "x": "fail"}]}],
           "expected": copy.deepcopy(state)}
    if kind != "m1":
        row.update(mode="step", max_steps=2, expected_trace=[copy.deepcopy(state)])
    return row


def names(kind):
    if kind == "m1":
        return sorted(p.DETERMINISTIC[kind]) + [f"random_{i}_op0" for i in range(1, 301)]
    if kind == "m2a":
        return sorted(p.DETERMINISTIC[kind]) + [f"step_random_k{k}_{i}_chain0" for k in (4, 8) for i in range(1, 81)]
    return (sorted(p.DETERMINISTIC[kind]) + [f"m2b_random_{i}" for i in range(1, 25)]
            + [f"m2c_random_{i}_pdl0" for i in range(1, 17)])


def write_rows(path, rows):
    path.write_bytes(b"".join((json.dumps(row) + "\n").encode() for row in rows))


class FixturePilot(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self, kind):
        path = self.root / (kind + ".jsonl")
        write_rows(path, [case(kind, n) for n in names(kind)])
        return path

    def manifest(self):
        provenance = {"source": {"tree": "tree-A"}, "toolchain": {"version": "SWI-A"},
                      "recipes": {"m1": {"seeds": [4411], "argv": ["swipl", "-q"]}}}
        m = {"provenance": copy.deepcopy(provenance), "setup_seconds": 1.0, "postcheck_seconds": 1.0,
             "fixtures": {}}
        for kind in p.SPECS:
            artifact = self.fixture(kind)
            err = self.root / (kind + ".stderr")
            err.write_bytes(b"")
            m["fixtures"][kind] = {"payload": p.fixture_summary(artifact, kind),
                                   "stderr": {"sha256": p.sha256(err), "bytes": 0},
                                   "dump_seconds": 1.0, "validation_seconds": 1.0}
        return m, provenance

    def pin(self, m):
        b = p.canonical(m)
        (self.root / "manifest.json").write_bytes(b)
        return b, hashlib.sha256(b).hexdigest()

    def check(self, m, provenance):
        b, pin = self.pin(m)
        return p.validate_artifacts(self.root, b, pin, provenance)

    def test_three_valid_rosters(self):
        for kind, count in (("m1", 333), ("m2a", 183), ("m2bc", 63)):
            f = self.fixture(kind)
            r = p.fixture_summary(f, kind)
            self.assertEqual(r["rows"], count)
            self.assertEqual(r["bytes"], f.stat().st_size)
            self.assertEqual(r["sha256"], p.sha256(f))

    def test_complete_manifest_passes(self):
        m, provenance = self.manifest()
        self.assertEqual(self.check(m, provenance), m)

    def test_stale_context_refused_even_with_repin(self):
        m, provenance = self.manifest()
        for k, changed in (("source", {"tree": "stale"}), ("toolchain", {"version": "other"}),
                           ("recipes", {"m1": {"seeds": [1], "argv": ["swipl", "-q"]}}),
                           ("recipes", {"m1": {"seeds": [4411], "argv": ["swipl", "-different"]}})):
            with self.subTest(k=k, changed=changed):
                altered = copy.deepcopy(m)
                altered["provenance"][k] = changed
                with self.assertRaisesRegex(p.Refusal, "mismatch"):
                    self.check(altered, provenance)

    def test_manifest_digest_mandatory_and_wrong_pin_refused(self):
        m, provenance = self.manifest()
        b, _ = self.pin(m)
        for wrong in ("", "f" * 64):
            with self.assertRaises(p.Refusal):
                p.validate_artifacts(self.root, b, wrong, provenance)

    def test_missing_extra_linked_artifact_refused(self):
        m, provenance = self.manifest()
        b, pin = self.pin(m)
        f = self.root / "m1.jsonl"
        saved = f.read_bytes()
        f.unlink()
        with self.assertRaisesRegex(p.Refusal, "roster"):
            p.validate_artifacts(self.root, b, pin, provenance)
        f.write_bytes(saved)
        extra = self.root / "extra.jsonl"
        extra.write_text("{}\n")
        with self.assertRaisesRegex(p.Refusal, "roster"):
            p.validate_artifacts(self.root, b, pin, provenance)
        extra.unlink(); f.unlink()
        f.symlink_to("m2a.jsonl")
        with self.assertRaisesRegex(p.Refusal, "linked"):
            p.validate_artifacts(self.root, b, pin, provenance)

    def test_tamper_refused_with_unchanged_receipt(self):
        m, provenance = self.manifest()
        b, pin = self.pin(m)
        f = self.root / "m1.jsonl"
        f.write_bytes(f.read_bytes().replace(b'"bias": 0', b'"bias": 1', 1))
        with self.assertRaisesRegex(p.Refusal, "digest/size"):
            p.validate_artifacts(self.root, b, pin, provenance)

    def test_repin_cannot_hide_schema_or_roster_error(self):
        m, provenance = self.manifest()
        f = self.root / "m1.jsonl"
        rows = [case("m1", n) for n in names("m1")]
        rows[0]["ops"][0]["op"] = "unsupported"
        write_rows(f, rows)
        m["fixtures"]["m1"]["payload"].update(bytes=f.stat().st_size, sha256=p.sha256(f))
        with self.assertRaisesRegex(p.Refusal, "primitive"):
            self.check(m, provenance)
        rows[0] = case("m1", names("m1")[0])
        rows[-1] = case("m1", "random_1_op1")  # different name, duplicate random ID, missing 300
        write_rows(f, rows)
        m["fixtures"]["m1"]["payload"].update(bytes=f.stat().st_size, sha256=p.sha256(f))
        with self.assertRaisesRegex(p.Refusal, "random roster"):
            self.check(m, provenance)

    def test_unknown_deterministic_case_cannot_replace_known_one(self):
        f = self.root / "m2a.jsonl"
        rows = [case("m2a", n) for n in names("m2a")]
        rows[0]["name"] = "replacement_unknown"
        write_rows(f, rows)
        with self.assertRaisesRegex(p.Refusal, "deterministic roster"):
            p.fixture_summary(f, "m2a")

    def test_truncated_duplicate_and_extra_rows_refused(self):
        f = self.root / "m1.jsonl"
        rows = [case("m1", n) for n in names("m1")]
        for bad in (rows[:-1], rows + [rows[-1]], rows[:-1] + [rows[0]]):
            write_rows(f, bad)
            with self.assertRaises(p.Refusal):
                p.fixture_summary(f, "m1")

    def test_nonfinite_and_duplicate_json_keys_refused(self):
        for raw in (b'{"x":NaN}', b'{"x":1e999}', b'{"x":0,"x":1}'):
            with self.assertRaises(p.Refusal):
                p.parse_json(raw)

    def test_bad_state_and_halted_direct_refused(self):
        row = case("m2a", "d0")
        del row["state0"]["wires"]["fail"]
        with self.assertRaisesRegex(p.Refusal, "state wires"):
            p.validate_case("m2a", row)
        row["state0"]["wires"]["fail"] = 0
        row["state0"]["wires"]["done"] = 1
        with self.assertRaisesRegex(p.Refusal, "direct-state"):
            p.validate_case("m2a", row)
        row["expected_direct"] = copy.deepcopy(row["state0"])
        p.validate_case("m2a", row)
        row["expected_direct"]["tables"]["heap"] = [1]
        with self.assertRaisesRegex(p.Refusal, "cells or size"):
            p.validate_case("m2a", row)

    def test_stderr_error_zero_exit_refused_and_timeout(self):
        out, err = self.root / "a", self.root / "a.err"
        with self.assertRaisesRegex(p.Refusal, "error diagnostic"):
            p.dump_one(self.root, [sys.executable, "-c", "import sys; print('ERROR: hidden failure', file=sys.stderr)"], out, err, None, [])
        with self.assertRaisesRegex(p.Refusal, "exited 7"):
            p.dump_one(self.root, [sys.executable, "-c", "raise SystemExit(7)"], self.root / "b", self.root / "b.err", None, [])
        with mock.patch.object(p, "MAX_SECONDS", 0.1):
            with self.assertRaises(subprocess.TimeoutExpired):
                p.dump_one(self.root, [sys.executable, "-c", "import time; time.sleep(30)"], self.root / "c", self.root / "c.err", None, [])

    def test_encoding_warning_refused_even_if_exit_zero(self):
        s = self.root / "encoding.stderr"
        s.write_bytes(b"Warning: Illegal multibyte Sequence\n")
        with self.assertRaisesRegex(p.Refusal, "encoding error"):
            p.check_stderr(s)

    def test_failed_generation_never_writes_manifest_or_overwrites(self):
        folder = self.root / "new"
        with mock.patch.object(p, "context", return_value={"recipes": {"m1": {"argv": ["swipl"]}}}), mock.patch.object(p, "dump_one", side_effect=p.Refusal("injected failure")):
            with self.assertRaisesRegex(p.Refusal, "injected"):
                p.generate(self.root / "repo", Path("/unused"), None, [], folder)
            self.assertFalse((folder / "manifest.json").exists())
            with self.assertRaisesRegex(p.Refusal, "already exists"):
                p.generate(self.root / "repo", Path("/unused"), None, [], folder)

    def git_repo(self):
        repo = self.root / "repo"
        repo.mkdir()
        def git(*args):
            subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
        git("init", "-q")
        (repo / "input.pl").write_text("good.\n")
        (repo / ".gitignore").write_text("ignored/\n")
        git("add", ".")
        git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
        return repo, git

    def test_actual_git_source_identity_checks_hidden_bytes_and_ignored_input(self):
        repo, git = self.git_repo()
        first = p.source_identity(repo)
        (repo / "ignored").mkdir()  # empty is recorded, allowed
        self.assertNotEqual(first["directory_roster_sha256"], p.source_identity(repo)["directory_roster_sha256"])
        (repo / "ignored/poison.pl").write_text("bad.\n")
        with self.assertRaisesRegex(p.Refusal, "unexpected source file"):
            p.source_identity(repo)
        (repo / "ignored/poison.pl").unlink()
        git("update-index", "--assume-unchanged", "input.pl")
        (repo / "input.pl").write_text("evil!\n")
        with self.assertRaisesRegex(p.Refusal, "source bytes"):
            p.source_identity(repo)

    def test_submodule_placeholders_only(self):
        repo, git = self.git_repo()
        commit = p.git(repo, "rev-parse", "HEAD").decode().strip()
        git("update-index", "--add", "--cacheinfo", f"160000,{commit},sub")
        git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", "commit", "-qm", "gitlink")
        (repo / "sub").mkdir()
        self.assertEqual(p.source_identity(repo)["empty_or_absent_gitlinks"], {"sub": commit})
        (repo / "sub/x").write_text("external")
        with self.assertRaises(p.Refusal):
            p.source_identity(repo)

    def test_seed_recipe_exact_argv_and_changed_seed(self):
        script = self.root / p.SPECS["m1"][0]
        script.parent.mkdir()
        script.write_text("set_random(seed(4411)).\n")
        recipe = p.recipe(self.root, Path("/tmp/swipl"), "m1")
        self.assertEqual(recipe["argv"], ["/tmp/swipl", "-q", "-g", "main", "-t", "halt", p.SPECS["m1"][0]])
        script.write_text("set_random(seed(4412)).\n")
        with self.assertRaisesRegex(p.Refusal, "seed recipe"):
            p.recipe(self.root, Path("/tmp/swipl"), "m1")

    def test_tool_digest_changes_and_isolated_environment(self):
        tool = self.root / "tool"
        tool.mkdir()
        (tool / "a").write_text("first")
        first = p.tool_directory_identity(tool)
        (tool / "a").write_text("second")
        self.assertNotEqual(first, p.tool_directory_identity(tool))
        with mock.patch.dict(os.environ, {"SWI_HOME_DIR": "poison", "LD_PRELOAD": "poison", "PYTHONPATH": "poison"}):
            env = p.isolated_env(self.root, None, [])
        self.assertFalse(set(env) & {"SWI_HOME_DIR", "LD_PRELOAD", "PYTHONPATH"})


if __name__ == "__main__":
    unittest.main()
