#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""No CI wiring: tests of the private parallel-shadow candidate only."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts/ci"))
import ci_plan
import ci_plan_proof_sidecars_shadow as candidate


class ProofSidecarsShadow(unittest.TestCase):
    def selected(self, *paths, **kw):
        with mock.patch.object(candidate, "externally_named", return_value=False):
            return set(candidate.plan([(p, "M", "100644") for p in paths], **kw)["selected"])

    def test_claims_only_the_audited_namespaces(self):
        for path in ("src/unifyweaver/targets/lean_sidecars.pl", "src/unifyweaver/targets/antt_sidecars.pl",
                     "src/unifyweaver/targets/lean_sidecar_assets/sum_to.lean.in",
                     "tests/lean_sidecar/inputs/sum_to.pl", "tests/antt_sidecar/sum_to_closed_form/Model.antt",
                     "tests/fixtures/antt/factorial_native/receipt.zip"):
            with self.subTest(path=path):
                self.assertEqual(self.selected(path), ci_plan.ALWAYS)

    def test_lookalikes_and_new_proof_target_remain_full(self):
        for path in ("src/unifyweaver/targets/lean_sidecars_extra.pl",
                     "src/unifyweaver/targets/lean_sidecar_assets_extra/x",
                     "tests/lean_sidecar_extra/x.pl", "tests/fixtures/antt_extra/x",
                     "src/unifyweaver/proof/source_contracts.pl"):
            with self.subTest(path=path):
                self.assertEqual(self.selected(path), ci_plan.EVERYTHING)

    def test_shared_unknown_and_candidate_itself_remain_full(self):
        for path in ("src/unifyweaver/targets/wam_target.pl", ".github/workflows/test.yml", "unknown/x.pl",
                     "scripts/ci/ci_plan_proof_sidecars_shadow.py"):
            self.assertEqual(self.selected("tests/lean_sidecar/x.lean", path), ci_plan.EVERYTHING)

    def test_original_status_mode_and_build_fallbacks_are_unchanged(self):
        for path, status, mode in (("tests/antt_sidecar/x.antt", "D", "100644"),
                                   ("tests/antt_sidecar/x.antt", "T", "100644"),
                                   ("tests/antt_sidecar/x.antt", "M", "120000"),
                                   ("tests/antt_sidecar/submodule", "M", "160000"),
                                   ("tests/antt_sidecar/.gitattributes", "A", "100644"),
                                   ("tests/lean_sidecar/conftest.py", "A", "100644")):
            with self.subTest(path=path, status=status, mode=mode):
                self.assertEqual(set(candidate.plan([(path,status,mode)])["selected"]), ci_plan.EVERYTHING)

    def test_existing_build_and_loader_files_force_full(self):
        for path in ("tests/lean_sidecar/conftest.py", "tests/antt_sidecar/init.pl",
                     "tests/fixtures/antt/factorial_native/.gitattributes",
                     "src/unifyweaver/targets/lean_sidecar_assets/lean-toolchain",
                     "tests/lean_sidecar/lakefile.lean", "tests/lean_sidecar/lake-manifest.json",
                     "tests/fixtures/antt/BUILD.bazel"):
            for status in ("M", "A"):
                with self.subTest(path=path, status=status):
                    with mock.patch.object(candidate, "externally_named", return_value=False) as scan:
                        got = candidate.plan([(path, status, "100644")])
                    self.assertEqual(set(got["selected"]), ci_plan.EVERYTHING)
                    self.assertIn("build or loader file", got["everything_because"][0])
                    scan.assert_not_called()

    def test_external_scan_is_per_plan_not_mutable_ref_cache(self):
        changes = [("tests/lean_sidecar/x.lean", "M", "100644"),
                   ("tests/antt_sidecar/y.antt", "M", "100644")]
        with mock.patch.object(candidate, "externally_named", side_effect=[False, True]) as scan:
            first = candidate.plan(changes, "HEAD")
            second = candidate.plan(changes, "HEAD")
        self.assertEqual(set(first["selected"]), ci_plan.ALWAYS)
        self.assertEqual(set(second["selected"]), ci_plan.EVERYTHING)
        self.assertEqual(scan.call_args_list, [mock.call("HEAD"), mock.call("HEAD")])

    def test_root_scan_from_subdirectory_and_reused_HEAD_across_repositories(self):
        # Real Git trees. Internal references and .md are deliberately excluded;
        # a root-level consumer must be detected even from a nested directory.
        previous = Path.cwd()
        try:
            with tempfile.TemporaryDirectory() as temp:
                for name, external in (("first", False), ("second", True)):
                    repo = Path(temp) / name
                    repo.mkdir()
                    def git(*args):
                        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
                    git("init", "-q")
                    (repo / "tests/lean_sidecar").mkdir(parents=True)
                    (repo / "tests/lean_sidecar/input.lean").write_text("lean_sidecars\n")
                    (repo / "README.md").write_text("lean_sidecars\n")
                    if external:
                        (repo / "consumer.pl").write_text("lean_sidecars\n")
                    git("add", ".")
                    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                        "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
                    os.chdir(repo / "tests/lean_sidecar")
                    self.assertIs(candidate.externally_named("HEAD"), external)
        finally:
            os.chdir(previous)

    def test_external_reference_selects_full(self):
        with mock.patch.object(candidate, "externally_named", return_value=True):
            got = candidate.plan([("tests/lean_sidecar/x.lean", "M", "100644")])
        self.assertEqual(set(got["selected"]), ci_plan.EVERYTHING)
        self.assertIn("named elsewhere", got["everything_because"][0])

    def test_external_scan_errors_fail_full(self):
        for p in (mock.Mock(returncode=0),mock.Mock(returncode=128)):
            with mock.patch.object(candidate.subprocess, "run", return_value=p):
                self.assertTrue(candidate.externally_named("HEAD"))
        with mock.patch.object(candidate.subprocess, "run", side_effect=OSError):
            self.assertTrue(candidate.externally_named("HEAD"))
        with mock.patch.object(candidate.subprocess, "run", return_value=mock.Mock(returncode=1)):
            self.assertFalse(candidate.externally_named("HEAD"))

    def test_empty_or_unreadable_diff_selects_full(self):
        for changes in (None, []):
            self.assertEqual(set(candidate.plan(changes)["selected"]), ci_plan.EVERYTHING)

    def test_main_manual_and_unknown_events_select_full(self):
        for event in ("push", "schedule", "workflow_dispatch", "unknown"):
            self.assertEqual(self.selected("tests/lean_sidecar/x.lean", event=event), ci_plan.EVERYTHING)

    def test_existing_rules_and_baseline_are_not_mutated(self):
        before = list(ci_plan.RULES)
        old = ci_plan.plan([("tests/lean_sidecar/x.lean", "M", "100644")])
        self.assertEqual(self.selected("templates/targets/rust_wam/state.rs.mustache"),
                         ci_plan.ALWAYS | {"kernels", "leg_python", "leg_rust"})
        self.assertEqual(self.selected("docs/proposals/x.md"), ci_plan.ALWAYS)
        self.assertEqual(ci_plan.RULES, before)
        self.assertEqual(ci_plan.plan([("tests/lean_sidecar/x.lean", "M", "100644")]), old)

    def test_current_audited_tree_has_no_external_literal_reference(self):
        self.assertFalse(candidate.externally_named("HEAD"))


if __name__ == "__main__":
    unittest.main()
